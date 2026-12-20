"""Pointer gestures, selection outlines and world-space transform handles.

The canvas always retains middle-button orbit, right-button pan and wheel zoom.
Editor tools consume only left gestures while the Edit workspace is active.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from edit_pick import project, row_near, screen_pick, shape_mask
from edit_transform import Adjustment
from edit_widgets import MODE_COLORS, TOOLS, TRANSFORMS
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPen, QPolygonF
from PySide6.QtWidgets import QApplication
from scipy.spatial.transform import Rotation
from volume_draw import draw_volume

AXES = ("#ff687c", "#a2dc68", "#62aaff")
CIRCLE = np.stack((np.cos(np.linspace(0, math.tau, 81)), np.sin(np.linspace(0, math.tau, 81))), 1)


def operation(modifiers, default):
    add = bool(modifiers & Qt.ShiftModifier)
    remove = bool(modifiers & Qt.ControlModifier)
    if add and remove:
        return "intersect"
    if add:
        return "add"
    if remove:
        return "remove"
    return default


def point(event):
    return event.position().toTuple()


def poly(positions):
    return QPolygonF([QPointF(float(x), float(y)) for x, y in positions])


class Interaction:
    def __init__(self, panel):
        self.panel = panel
        self.canvas = panel.canvas
        self.path = []
        self.cursor = None
        self.mode = "set"
        self.dragging = False
        self.axis = -1
        self.measurements = []
        self.last_click = None
        self.forget = QTimer(panel)
        self.forget.setSingleShot(True)
        self.forget.timeout.connect(self.forget_click)

    def forget_click(self):
        self.last_click = None

    def before_focus(self):
        """Undo just the first click of a double-click, preserving redo history.

        Qt sends press, release, double-click. Single clicks should still pick
        immediately, while refocusing should leave the previous selection alone.
        """
        self.cancel()
        doc = self.panel.doc
        if self.last_click and doc:
            after, prior, undo, redo = self.last_click
            if doc.state is after:

                def restore():
                    doc._install(prior)
                    doc.undo_stack, doc.redo_stack = undo, redo
                    return True

                self.panel.execute(restore)
        self.forget_click()

    @property
    def tool(self):
        return self.canvas.tool

    @property
    def size(self):
        return self.canvas.width(), self.canvas.height()

    def cancel(self):
        had = self.panel.volume_tool.cancel() or bool(self.path or self.dragging)
        if self.dragging and self.tool in TRANSFORMS and self.panel.doc:
            self.panel.doc.preview = Adjustment()
            self.canvas.redraw()
        self.dragging = False
        self.path = []
        self.axis = -1
        self.canvas.hud.update()
        return had

    def escape(self):
        if self.cancel():
            return True
        if self.panel.doc and self.panel.doc.preview.changed:
            self.panel.discard_preview()
            return True
        if self.tool == "volume":
            self.panel.volume_tool.exit()
            return True
        if self.panel.doc and self.panel.doc.selected_count:
            self.panel.command("none")
            return True
        return False

    def set_radius(self, steps):
        spin = self.panel.radius
        spin.setValue(
            round(spin.value() * 1.15**steps) if spin.value() >= 4 else spin.value() + steps
        )
        self.canvas.hud.update()

    def key(self, event):
        if not self.panel.available():
            return False
        mods = event.modifiers()
        key = event.key()
        if mods & Qt.AltModifier:
            return False
        if self.tool == "volume" and self.panel.volume_tool.key(key, mods):
            return True
        if self.path and self.tool == "polygon":
            if key == Qt.Key_Backspace:
                self.path.pop()
                self.canvas.hud.update()
                return True
            if key in (Qt.Key_Return, Qt.Key_Enter):
                self.complete()
                return True
        if key in (Qt.Key_BracketLeft, Qt.Key_BracketRight):
            self.set_radius(1 if key == Qt.Key_BracketRight else -1)
            return True
        if mods & Qt.ControlModifier:
            command = {
                Qt.Key_Z: "redo" if mods & Qt.ShiftModifier else "undo",
                Qt.Key_Y: "redo",
                Qt.Key_A: "all",
                Qt.Key_D: "none",
                Qt.Key_H: "hide",
            }.get(key)
            if not command:
                return False
        elif mods == Qt.ShiftModifier:
            if key == Qt.Key_B:
                self.panel.tools["sphereBrush"].click()
                return True
            command = "unlock" if key == Qt.Key_H else None
        elif mods == Qt.NoModifier:
            if key == Qt.Key_N:
                self.panel.xray.toggle()
                return True
            for name, (_, shortcut, _) in TOOLS.items():
                if len(shortcut) == 1 and key == ord(shortcut):
                    self.panel.tools[name].click()
                    return True
            command = {
                Qt.Key_I: "invert",
                Qt.Key_Delete: "delete",
                Qt.Key_Backspace: "delete",
                Qt.Key_H: "lock",
                Qt.Key_Return: "apply_transform",
                Qt.Key_Enter: "apply_transform",
            }.get(key)
        else:
            return False
        if command:
            if not event.isAutoRepeat() or command in ("undo", "redo"):
                self.panel.command(command)
            return True
        return False

    def press(self, event):
        self.forget_click()
        p = self.panel
        if (
            self.tool not in TOOLS
            or event.button() != Qt.LeftButton
            or event.modifiers() & Qt.AltModifier
        ):
            self.cancel()
            return False
        if not p.available():
            return True
        if not self.canvas.visible_cloud:
            self.canvas.message.emit("Show the splat in Scene Collection before editing.")
            return True
        if not p.finish_preview():
            return True
        pos = point(event)
        self.cursor = pos
        if self.tool == "volume":
            p.volume_tool.press(pos, event.modifiers())
            return True
        if self.tool == "measure":
            self.measure(pos)
            return True
        if self.tool == "polygon" and self.path:
            if len(self.path) >= 3 and math.dist(self.path[0], pos) < 8:
                self.complete()
            else:
                self.path.append(pos)
            self.canvas.hud.update()
            return True
        self.mode = operation(event.modifiers(), p.operation.currentData())
        if self.tool in TRANSFORMS:
            if not p.doc.target_count:
                self.canvas.message.emit(
                    "Show and unlock a layer, then select splats to transform."
                )
                return True
            self.anchor = p.pivot_point()
            self.handles = self.gizmo(self.anchor)
            self.axis = self.hit(pos, self.handles)
        self.path = [pos]
        self.dragging = self.tool != "polygon"
        self.canvas.hud.update()
        return True

    def measure(self, pos):
        p = self.panel
        ids = self.canvas.pick_ids(p.front.value() / 100.0)
        if ids is None:
            return
        row = row_near(ids, pos)
        if row < 0:
            self.canvas.message.emit("Pick a visible surface.")
            return
        if len(self.measurements) == 2 + p.measure_mode.currentIndex():
            self.measurements = []
        self.measurements.append(p.scene.cloud.centers[row].astype("f8"))
        p.update_length()
        self.canvas.hud.update()

    def move(self, event):
        self.cursor = point(event)
        if self.tool == "volume" and self.panel.available():
            return self.panel.volume_tool.move(self.cursor, event.buttons(), event.modifiers())
        if self.dragging and not event.buttons() & Qt.LeftButton:
            self.cancel()
        if not self.dragging:
            if self.tool in ("brush", "sphereBrush", "polygon"):
                if not self.path:
                    self.mode = operation(event.modifiers(), self.panel.operation.currentData())
                self.canvas.hud.update()
            return False
        pos = self.cursor
        if self.tool in TRANSFORMS:
            self.preview_transform(pos)
        elif (
            self.tool in ("lasso", "brush", "sphereBrush") and math.dist(self.path[-1], pos) >= 1.0
        ):
            self.path.append(pos)
        self.canvas.hud.update()
        return True

    def release(self, event):
        if event.button() != Qt.LeftButton:
            return False
        if self.tool == "volume":
            return self.panel.volume_tool.release(point(event), event.modifiers())
        if self.tool == "polygon" and self.path:
            return True
        if not self.dragging:
            return False
        self.dragging = False
        if self.tool in TRANSFORMS:
            self.preview_transform(point(event))
            self.panel.finish_preview()
            self.cancel()
        else:
            self.path.append(point(event))
            self.complete()
        return True

    def complete(self):
        p = self.panel
        doc = p.doc
        initial = doc.state
        click = (
            self.tool != "polygon"
            and self.path
            and all(math.dist(pt, self.path[0]) < 3 for pt in self.path)
        )
        if click:
            undo, redo = doc.undo_stack[:], doc.redo_stack[:]
        try:
            if self.tool in ("lasso", "polygon") and len(self.path) < 3:
                self.canvas.message.emit("Draw at least three corners.")
                return
            through = p.xray.isEnabled() and p.xray.isChecked()
            single = self.tool == "rect" and math.dist(self.path[0], self.path[-1]) < 3
            if (
                through
                and p.through_kind.currentIndex() == 1
                and self.tool != "sample"
                and not single
            ):
                stroke = shape_mask(self.tool, self.path, self.size, p.radius.value())
                mask = self.canvas.pick_ids(p.front.value() / 100.0, stroke)
                if mask is not None:
                    p.select(mask, self.mode)
                return
            ids = None
            if not through or self.tool == "sample" or single:
                ids = self.canvas.pick_ids(p.front.value() / 100.0)
                if ids is None:
                    return
            mask = screen_pick(
                p.nav,
                self.canvas.style,
                self.tool,
                self.path,
                self.size,
                ids,
                radius=p.radius.value(),
                tolerance=p.tolerance.value(),
                xray=through,
            )
            p.select(mask, self.mode)
        except (ValueError, MemoryError, RuntimeError, ArithmeticError) as exc:
            self.canvas.message.emit(str(exc) or "Not enough memory to select this area.")
        finally:
            if click and doc.state is not initial:
                self.last_click = (doc.state, initial, undo, redo)
                self.forget.start(QApplication.doubleClickInterval() + 50)
            self.cancel()

    def gizmo(self, anchor):
        nav = self.panel.nav
        center, depth, valid = project(nav, anchor[None, :], self.size)
        if not valid[0]:
            return None
        axes = nav.R[:2].T
        if self.tool == "rotate":
            shapes = [center[0] + CIRCLE @ axes[[(i + 1) % 3, (i + 2) % 3]] * 64 for i in range(3)]
        else:
            shapes = [np.stack((center[0], center[0] + vector * 83)) for vector in axes]
        return center[0], shapes, float(depth[0])

    def hit(self, pos, gizmo):
        if gizmo is None or self.tool == "scale":
            return -1
        center, shapes, _ = gizmo
        if math.dist(pos, center) < 11:
            return -1
        distances = []
        for shape in shapes:
            samples = np.linspace(shape[0], shape[-1], 32) if self.tool == "move" else shape
            distances.append(np.linalg.norm(samples - pos, axis=1).min())
        return int(np.argmin(distances)) if min(distances) < 10 else -1

    def preview_transform(self, pos):
        p = self.panel
        nav = p.nav
        delta = np.subtract(pos, self.path[0])
        center, _, distance = self.handles or (np.asarray(self.path[0]), None, nav.distance)
        change = Adjustment(pivot=tuple(self.anchor))
        if self.tool == "move":
            focal, _ = nav.lens(*self.size)
            shift = (delta / focal * distance) @ nav.R[:2]
            if self.axis >= 0:
                v = nav.R[:2, self.axis]
                shift = (
                    np.eye(3)[self.axis] * (delta @ v) * distance / (max(0.12, v @ v) * focal[1])
                )
            change = replace(change, shift=tuple(shift))
        elif self.tool == "scale":
            change = replace(
                change, scale=math.exp(float(np.clip((delta[0] - delta[1]) * 0.007, -5, 5)))
            )
        else:
            u, v = np.subtract(self.path[0], center), pos - center
            a = (
                math.atan2(u[0] * v[1] - u[1] * v[0], u @ v)
                if np.linalg.norm(u) > 10
                else delta[0] * 0.009
            )
            axis = nav.R[2]
            if self.axis >= 0:
                axis = np.eye(3)[self.axis]
                if axis @ nav.R[2] < 0:
                    a = -a
            angles = Rotation.from_rotvec(axis * a).as_euler("xyz", degrees=True)
            change = replace(change, angles=tuple(angles))
        p.doc.preview = change
        self.canvas.redraw(True)

    def draw(self, painter):
        p = self.panel
        if not p.available():
            return
        painter.save()
        try:
            if self.tool == "volume":
                draw_volume(painter, p.volume_tool, self.caption)
                return
            if self.measurements and self.tool == "measure":
                self.paint_measure(painter)
            if self.tool in TRANSFORMS and p.doc.target_count:
                self.paint_transform(painter)
            color = QColor(MODE_COLORS[self.mode])
            painter.setPen(QPen(color, 1.8))
            fill = QColor(color)
            fill.setAlpha(42)
            painter.setBrush(fill)
            if self.tool in ("brush", "sphereBrush") and self.cursor:
                r = p.radius.value()
                if len(self.path) > 1:
                    painter.setPen(QPen(fill, 2 * r, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                    painter.drawPolyline(poly(self.path))
                    painter.setPen(QPen(color, 1.8))
                painter.drawEllipse(QPointF(*self.cursor), r, r)
            elif self.path and self.cursor:
                if self.tool == "rect":
                    painter.drawRect(
                        QRectF(QPointF(*self.path[0]), QPointF(*self.cursor)).normalized()
                    )
                elif self.tool in ("lasso", "polygon"):
                    painter.drawPolygon(poly(self.path + [self.cursor]))
                    if self.tool == "polygon":
                        painter.setBrush(color)
                        for i, q in enumerate(self.path):
                            painter.drawEllipse(QPointF(*q), 5 if i == 0 else 3, 5 if i == 0 else 3)
        finally:
            painter.restore()

    def paint_transform(self, painter):
        p = self.panel
        anchor = p.pivot_point()
        change = p.doc.preview
        data = self.gizmo(anchor + change.shift)
        if not data:
            return
        center, shapes, _ = data
        if np.max(abs(center)) > 1e5:
            return
        painter.setBrush(Qt.NoBrush)
        for i, shape in enumerate(shapes):
            color = QColor("#ffffff" if i == self.axis else AXES[i])
            painter.setPen(QPen(color, 2.8))
            painter.drawPolyline(poly(shape))
            if self.tool != "rotate":
                end = QPointF(*shape[-1])
                painter.setBrush(color)
                if self.tool == "scale":
                    painter.drawRect(QRectF(end.x() - 4, end.y() - 4, 8, 8))
                else:
                    painter.drawEllipse(end, 4.0, 4.0)
                painter.drawText(end + QPointF(6, -6), "XYZ"[i])
                painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor("white"), 2))
        painter.setBrush(QColor("#263442"))
        painter.drawEllipse(QPointF(*center), 6.0, 6.0)
        if self.dragging:
            text = (
                "Scale  %.3f×" % change.scale
                if self.tool == "scale"
                else ("Move  " if self.tool == "move" else "Rotate  ")
                + "   ".join(
                    f"{v:.4g}" for v in (change.shift if self.tool == "move" else change.angles)
                )
            )
            self.caption(painter, text)

    def paint_measure(self, painter):
        pos, _, valid = project(self.panel.nav, np.array(self.measurements), self.size)
        painter.setPen(QPen(QColor("#ffbb66"), 2))
        if len(pos) == 2 and valid.all():
            painter.drawLine(QPointF(*pos[0]), QPointF(*pos[1]))
            if self.panel.measure_mode.currentIndex() == 0:
                self.caption(painter, self.panel.distance.text())
        if len(pos) == 3 and valid.all():
            painter.setBrush(QColor(255, 179, 86, 60))
            painter.drawPolygon(poly(pos))
        painter.setBrush(QColor("#263442"))
        for i, q in enumerate(pos):
            if valid[i]:
                painter.drawEllipse(QPointF(*q), 5.0, 5.0)
                painter.drawText(QPointF(*q) + QPointF(9, -7), str(i + 1))

    def caption(self, painter, text):
        w = painter.fontMetrics().horizontalAdvance(text) + 32
        bottom = 91 if self.tool == "volume" else 58
        box = QRectF((self.size[0] - w) / 2, self.size[1] - bottom, w, 31)
        painter.fillRect(box, QColor(18, 22, 29, 226))
        painter.setPen(QColor("white"))
        painter.drawText(box, Qt.AlignCenter, text)
