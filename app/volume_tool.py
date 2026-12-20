"""Coordinate the selection volume, its numeric fields and the viewport controls."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from edit_pick import row_near
from edit_volume import MAX_SIZE, MIN_SIZE, View, Volume, triple
from PySide6.QtCore import Qt, QTimer
from volume_gizmo import Drag, controls, hit

from ui import button, hbox, separator, tool, widget


class VolumeTool:
    """Preview the guide while dragging. Change selected rows only on request."""

    def __init__(self, panel):
        self.panel = panel
        self.canvas = panel.canvas
        self.mode = "move"
        self.drag = None
        self.hover = None
        self.initial = None
        self.current = Volume()
        self.return_tool = "rect"
        self.linking = False
        self.count_timer = QTimer(panel)
        self.count_timer.setSingleShot(True)
        self.count_timer.timeout.connect(self.update_count)
        self._make_dock()
        panel.volume_group.head.toggled.connect(self.toggle)
        for name, item in panel.volume_modes.items():
            item.clicked.connect(lambda checked=False, n=name: self.set_mode(n))
        for attr, fields in [
            ("center", panel.origin),
            ("size", panel.extent),
            ("angles", panel.volume_angles),
        ]:
            for index, field in enumerate(fields):
                field.valueChanged.connect(
                    lambda value, k=attr, i=index: self.read_field(k, i, value)
                )
        panel.diameter.valueChanged.connect(lambda value: self.read_field("diameter", None, value))
        panel.volume_kind.currentIndexChanged.connect(self.shape_changed)
        self.display(self.current)

    @property
    def active(self):
        return self.panel.active and self.canvas.tool == "volume"

    @property
    def preview(self):
        return self.current if self.active and self.panel.volume_preview.isChecked() else None

    def view(self):
        return View.capture(self.panel.nav, (self.canvas.width(), self.canvas.height()))

    def _make_dock(self):
        """Keep volume actions available in a maximized or short viewport."""
        self.dock = widget("VolumeDock", 39)
        self.dock.setParent(self.panel.viewport)
        row = hbox(self.dock, 3, (6, 4, 6, 4))
        self.shapes = []
        for i, (name, caption) in enumerate([("cube", "Box"), ("sphere", "Sphere")]):
            item = tool(
                name,
                caption + " selection volume",
                lambda k=i: self.set_shape(k),
                True,
                28,
                pixels=18,
                kind="VolumeTool",
            )
            self.shapes.append(item)
            row.addWidget(item)
        row.addWidget(separator())
        self.modes = {}
        for key, icon in [("move", "move"), ("resize", "scale"), ("rotate", "rotate")]:
            item = tool(
                icon,
                self.panel.volume_modes[key].toolTip(),
                lambda k=key: self.set_mode(k),
                True,
                28,
                pixels=18,
                kind="VolumeTool",
            )
            self.modes[key] = item
            row.addWidget(item)
        self.frame_button = tool(
            "focus",
            "Frame volume  ·  Orbit around the center of this shape",
            self.frame,
            False,
            28,
            pixels=18,
            kind="VolumeTool",
        )
        row.addWidget(self.frame_button)
        row.addWidget(separator())
        self.actions = {}
        for key, caption in [("volume", "Inside"), ("outside", "Outside")]:
            b = button(
                caption,
                lambda k=key: self.panel.command(k),
                kind="VolumeSelect",
                tip=self.panel.buttons[key].toolTip(),
            )
            b.setFixedSize(68, 27)
            self.actions[key] = b
            row.addWidget(b)
        self.dock.adjustSize()
        self.dock.hide()

    def arrange(self):
        viewport = self.panel.viewport
        self.dock.move(
            (viewport.width() - self.dock.width()) // 2, viewport.height() - self.dock.height() - 10
        )
        if self.active:
            self.update_title()

    def update_title(self):
        """Keep the current operation readable in the smallest workspace."""
        shape = "Sphere" if self.current.sphere else "Box"
        mode = self.panel.volume_modes[self.mode].text()
        self.panel.tool_name.setText(
            mode if self.panel.viewport.width() < 665 else f"{shape}   ·   {mode}"
        )

    def frame(self):
        """Bring the volume back on screen without moving it or changing a pose."""
        self.cancel()
        self.canvas.interacted.emit()
        self.hover = None
        nav = self.panel.nav
        volume = self.current
        radius = 0.5 * (volume.diameter if volume.sphere else np.linalg.norm(volume.size))
        nav.camera = -1
        nav.offset[:] = 0
        nav.target = np.array(volume.center)
        # Keep the containing sphere inside the shorter viewport dimension,
        # clear of the dock, even with a non-square calibrated pixel aspect.
        w, h = self.canvas.width(), self.canvas.height()
        focal, _ = nav.lens(w, h)
        tangent = min((w * 0.5 - 38) / focal[0], (h * 0.5 - 60) / focal[1])
        nav.distance = max(
            float(radius / math.sin(math.atan(max(tangent, 0.01)))), nav.radius * 2.0e-6
        )
        self.canvas.setFocus()
        self.canvas.redraw()

    def toggle(self, opened):
        """Opening the sidebar section also selects the correct mouse tool."""
        if self.linking or not self.panel.available():
            return
        if opened and not self.active:
            self.panel.tools["volume"].click()
        elif not opened and self.active:
            self.exit()

    def exit(self):
        self.panel.tools[self.return_tool].click()

    def engage(self, enabled):
        self.cancel()
        self.panel.xray.setVisible(not enabled)
        self.panel.volume_preview.setVisible(enabled)
        self.panel.tools["rotate"].setEnabled(True)
        self.linking = True
        try:
            self.panel.volume_group.set_open(enabled)
        finally:
            self.linking = False
        if not enabled:
            self.count_timer.stop()
            self.panel.volume_preview.setChecked(False)
            self.dock.hide()
            self.hover = None
            return
        self.panel.transform_group.set_open(False)
        if self.initial is None:
            self.display(self.at_pivot())
            self.initial = self.current
        self.sync()
        self.dock.show()
        self.dock.raise_()
        self.arrange()
        self.panel.jump.emit(self.panel.volume_group)

    def at_pivot(self):
        nav = self.panel.nav
        side = float(
            np.clip(0.8 * nav.distance * math.tan(math.radians(nav.fovy / 2)), MIN_SIZE, MAX_SIZE)
        )
        return Volume(
            center=triple(np.clip(nav.target, -MAX_SIZE, MAX_SIZE)),
            size=(side,) * 3,
            diameter=side,
            sphere=self.current.sphere,
        )

    def new_scene(self):
        self.initial = None
        self.mode = "move"
        self.current = Volume()
        self.return_tool = "rect"
        self.hover = None

    def sync(self):
        """Follow document history without adding entries for UI refreshes."""
        doc = self.panel.doc
        if doc is None:
            return
        self.display(doc.state.region or self.initial or self.at_pivot())
        for key in ("volume", "outside"):
            self.actions[key].setEnabled(bool(doc.target_count))
            self.panel.buttons[key].setEnabled(bool(doc.target_count))
        self.panel.buttons["fit_volume"].setEnabled(bool(doc.target_count))

    def set_mode(self, mode):
        self.cancel()
        if mode == "rotate" and self.current.sphere:
            return
        self.mode = mode
        self.hover = None
        self.refresh_controls()
        self.canvas.setFocus()
        self.canvas.hud.update()

    def set_shape(self, index):
        if index != self.panel.volume_kind.currentIndex():
            self.panel.volume_kind.setCurrentIndex(index)
        else:
            self.refresh_controls()
        self.canvas.setFocus()

    def shape_changed(self, index):
        if self.linking or not self.active:
            return
        self.cancel()
        self.commit(replace(self.current, sphere=index == 1))

    def refresh_controls(self):
        p = self.panel
        sphere = self.current.sphere
        if sphere and self.mode == "rotate":
            self.mode = "move"
        if self.active:
            p.tools["rotate"].setEnabled(not sphere)
        p.box_row.setVisible(not sphere)
        p.angle_row.setVisible(not sphere)
        p.sphere_row.setVisible(sphere)
        p.buttons["level_volume"].setVisible(not sphere)
        for i, item in enumerate(self.shapes):
            item.setChecked(i == int(sphere))
        for group in (p.volume_modes, self.modes):
            group["rotate"].setEnabled(not sphere)
            for key, item in group.items():
                item.setChecked(key == self.mode)
        if self.mode == "move":
            hint = "Click a surface to place. Drag the center or an arrow to move. Ctrl + drag changes depth."
        elif self.mode == "rotate":
            hint = "Drag a ring to turn the box. Shift snaps to 15°. The outer ring turns in the view plane."
        elif sphere:
            hint = "Drag a square on the rim to change the radius. The center stays fixed."
        else:
            hint = "Drag a face to resize or a corner to scale. Hold Shift on a face to keep the center fixed."
        p.volume_tip.setText(hint)
        if self.active:
            self.update_title()

    def display(self, region):
        """Show rounded fields without quantizing the underlying world-space guide."""
        p = self.panel
        self.linking = True
        try:
            p.volume_kind.setCurrentIndex(int(region.sphere))
            for fields, values in [
                (p.origin, region.center),
                (p.extent, region.size),
                (p.volume_angles, region.angles),
            ]:
                for field, value in zip(fields, values):
                    field.setValue(float(value))
            p.diameter.setValue(float(region.diameter))
            self.current = region
        finally:
            self.linking = False
        self.refresh_controls()
        self.changed()

    def read_field(self, attr, index, value):
        """Changing one axis must preserve the precision of untouched axes."""
        if self.linking or not self.active:
            return
        if index is not None:
            values = list(getattr(self.current, attr))
            values[index] = value
            value = tuple(values)
        self.commit(replace(self.current, **{attr: value}))

    def changed(self):
        if self.active:
            if not self.count_timer.isActive():
                self.count_timer.start(95)
            self.canvas.hud.update()
            if self.panel.volume_preview.isChecked():
                self.canvas.update()

    def update_count(self):
        p = self.panel
        if not self.active or not p.available():
            return
        doc = p.doc
        if self.drag and doc.state.cloud.count > 1_000_000:
            # Avoid stalling navigation on multi-million-row scans.
            p.volume_stats.setText("Release to count splats")
            return
        try:
            inside = self.current.inside(doc.state.cloud.centers)
            total = int(np.count_nonzero(doc.editable))
            n = int(np.count_nonzero(inside & doc.editable))
            p.volume_stats.setText(f"{n:,} inside    ·    {total - n:,} outside")
        except MemoryError:
            p.volume_stats.setText("Selection count unavailable")

    def commit(self, region):
        p = self.panel
        if not p.available() or not p.finish_preview():
            self.sync()
            return
        self.display(region)
        self.hover = None
        if self.current != (p.doc.state.region or self.initial):
            if not p.execute(lambda: p.doc.set_region(self.current)):
                self.sync()

    def command(self, name):
        p = self.panel
        if name == "place":
            self.commit(self.at_pivot())
        elif name == "level_volume":
            self.commit(replace(self.current, angles=(0.0, 0.0, 0.0)))
        elif name == "fit_volume":
            self.commit(self.current.fitted(p.doc.state.cloud.centers, p.doc.target))
        else:
            mask = self.current.inside(p.doc.state.cloud.centers)
            if name == "outside":
                np.logical_not(mask, out=mask)
            p.select(mask, p.operation.currentData())

    def key(self, key, mods):
        if mods == Qt.NoModifier and key in (Qt.Key_T, Qt.Key_U, Qt.Key_Y):
            self.set_mode({Qt.Key_T: "move", Qt.Key_U: "resize", Qt.Key_Y: "rotate"}[key])
            return True
        if mods == Qt.NoModifier and key == Qt.Key_X:
            self.exit()
            return True
        if key in (Qt.Key_Return, Qt.Key_Enter) and mods in (Qt.NoModifier, Qt.ShiftModifier):
            self.panel.command("outside" if mods == Qt.ShiftModifier else "volume")
            return True
        return False

    def press(self, pos, mods):
        self.drag = Drag(
            self.view(), self.current, self.mode, pos, depth=bool(mods & Qt.ControlModifier)
        )
        self.hover = self.drag.handle
        self.canvas.setCursor(Qt.ClosedHandCursor)
        self.canvas.hud.update()

    def cancel(self):
        if self.drag is None:
            return False
        initial = self.drag.initial
        self.drag = None
        self.hover = None
        self.display(initial)
        self.canvas.setCursor(Qt.CrossCursor)
        return True

    def hover_at(self, pos):
        h = hit(controls(self.view(), self.current, self.mode), np.asarray(pos))
        self.canvas.setCursor(Qt.OpenHandCursor if h else Qt.CrossCursor)
        if self.hover is not None or h is not None:
            self.hover = h
            self.canvas.hud.update()

    def move(self, pos, buttons, mods):
        if self.drag is None:
            if buttons == Qt.NoButton:
                self.hover_at(pos)
            else:
                self.clear_hover()
            return False
        if not buttons & Qt.LeftButton:
            self.cancel()
            return False
        self.display(self.drag.update(pos, shift=bool(mods & Qt.ShiftModifier)))
        return True

    def clear_hover(self):
        if self.hover is not None:
            self.hover = None
            self.canvas.hud.update()

    def place(self, pos, view):
        """Keep the center on the pointer ray at the picked Gaussian's depth."""
        ids = self.canvas.pick_ids(self.panel.front.value() / 100.0)
        if ids is None:
            return self.current
        row = row_near(ids, pos)
        if row < 0:
            self.canvas.message.emit("Click a visible surface or use At pivot.")
            return self.current
        z = view.camera(self.panel.scene.cloud.centers[row])[2]
        if z <= view.near:
            return self.current
        center = view.at_depth(pos, z)
        if np.any(np.abs(center) > MAX_SIZE):
            self.canvas.message.emit("Point outside the supported selection range.")
            return self.current
        return replace(self.current, center=triple(center))

    def release(self, pos, mods):
        if self.drag is None:
            return False
        drag = self.drag
        self.drag = None
        result = drag.update(pos, shift=bool(mods & Qt.ShiftModifier))
        if not drag.moved and drag.handle.kind == "place":
            result = self.place(pos, drag.view)
        self.commit(result)
        self.hover_at(pos)
        return True

    def resize_by(self, steps):
        self.cancel()
        self.commit(self.current.scaled(math.exp(float(np.clip(0.12 * steps, -5.0, 5.0)))))
