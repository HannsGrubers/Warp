"""Edit panel controller. Changes are reflected in the shared scene immediately."""

from __future__ import annotations

import math

import numpy as np
from edit_model import DELETED, HIDDEN, LOCKED, Document
from edit_pick import attribute, selected_by_filters
from edit_tools import Interaction
from edit_transform import Adjustment, alignment
from edit_widgets import TOOLS, TRANSFORMS, Controls
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QInputDialog, QMenu
from volume_tool import VolumeTool

from ui import action, icon


def vector(fields):
    return tuple(x.value() for x in fields)


def set_vector(fields, values):
    for field, value in zip(fields, values):
        field.setValue(float(value))


class EditPanel(Controls):
    changed = Signal(bool)
    volumeActive = Signal(bool)
    addRequested = Signal()
    modified = Signal()
    jump = Signal(object)

    def __init__(self, viewport):
        self.active = False
        self.previous = None
        self.last_tool = "rect"
        super().__init__(viewport)
        self.volume_tool = VolumeTool(self)
        self.interaction = Interaction(self)
        self.hist_key = None
        self.distance_timer = QTimer(self)
        self.distance_timer.setSingleShot(True)
        self.distance_timer.timeout.connect(self.populate_hist)
        self.canvas.changed.connect(self.view_changed)
        self.layer_popup = QMenu(self)
        self.layer_actions = {}
        for name, key in [
            ("Rename layer…", "rename"),
            ("Duplicate selection", "duplicate"),
            ("Separate selection", "separate"),
            ("Show only this layer", "solo"),
            ("Show all layers", "reveal_layers"),
            ("Merge visible layers", "merge"),
            ("Remove layer", "remove_layer"),
        ]:
            if key in ("solo", "merge"):
                self.layer_popup.addSeparator()
            self.layer_actions[key] = action(self.layer_popup, name, lambda k=key: self.command(k))
        self.transform_group.head.toggled.connect(self.update_target)
        self.transform_group.head.toggled.connect(self.open_model_transform)
        self.color_group.head.toggled.connect(self.update_target)
        self.bar.setEnabled(False)

    @property
    def nav(self):
        return self.canvas.nav

    def open_model_transform(self, opened):
        # The transform fields act on the model itself. A selection volume
        # has its own fields, and must never appear to share these controls.
        if opened and self.volume_tool.active:
            self.tools["move"].setChecked(True)
            self.canvas.set_tool("move")

    @property
    def scene(self):
        return self.nav.scene

    @property
    def doc(self):
        return self.scene.edits if self.scene else None

    def document(self):
        if not self.scene:
            raise ValueError("Open a splat to start editing.")
        if self.doc is None:
            self.scene.edits = Document.for_scene(self.scene)
        return self.doc

    @property
    def highlight_mode(self):
        if not self.active or not self.doc:
            return 0
        if self.protected.isChecked():
            return 2 if self.highlights.isChecked() else 3
        return int(self.highlights.isChecked())

    def available(self):
        return self.active and self.isEnabled() and self.doc is not None

    def engage(self, value):
        if value == self.active and self.previous is self.scene:
            return
        if self.active:
            self.interaction.cancel()
            self.interaction.forget_click()
            self.volume_tool.engage(False)
            self.canvas.edit_tools = None
            self.viewport.actions["orbit"].click()
        self.active = value and bool(self.scene)
        self.bar.setVisible(self.active)
        if self.previous is not self.scene:
            self.previous = self.scene
            self.volume_tool.new_scene()
            self.hist_key = None
            self.interaction.measurements = []
            self.reset_controls()
            self.last_tool = "rect"
            self.operation.setCurrentIndex(0)
            self.xray.setChecked(False)
        if self.active:
            self.document()
            self.canvas.edit_tools = self.interaction
            self.update_length()
            self.sync()
            # The edit toolbar is disabled while Inspect owns the viewport.
            # Enable it before dispatching the remembered tool's click.
            self.bar.setEnabled(self.isEnabled())
            self.tools[self.last_tool].click()
            self.canvas.setFocus()
        self.canvas.redraw()

    def set_busy(self, busy):
        self.setEnabled(not busy)
        self.bar.setEnabled(self.active and not busy)
        self.volume_tool.dock.setEnabled(not busy)
        if busy:
            self.interaction.cancel()

    def sync(self):
        doc = self.doc
        if not doc:
            return
        self.busy = True
        s = doc.state
        counts = np.bincount(s.membership[doc.visible], minlength=len(s.layers))
        self.layers.clear()
        for i, layer in enumerate(s.layers):
            prefix = f"{i + 1}   " if len(s.layers) > 1 else ""
            self.layers.addItem(prefix + layer.name)
            self.layers.setItemData(i, f"{layer.name}   ·   {counts[i]:,} visible", Qt.ToolTipRole)
        self.layers.setCurrentIndex(s.active)
        self.layers.setToolTip(doc.layer.name)
        self.buttons["eye"].setIcon(icon("eye" if doc.layer.visible else "noeye"))
        self.buttons["protect_layer"].setIcon(icon("lock" if doc.layer.locked else "unlock"))
        self.count.setText(f"{doc.selected_count:,} selected    /    {doc.visible_count:,} visible")
        rows = s.flags[s.membership == s.active]
        nlocked = np.count_nonzero(rows & LOCKED)
        hidden = np.count_nonzero(rows & HIDDEN)
        deleted = np.count_nonzero(rows & DELETED)
        details = [f"{counts[s.active]:,} visible" if doc.layer.visible else "Layer hidden"]
        if doc.layer.locked:
            details.append("Layer locked")
        for total, caption in ((nlocked, "locked"), (hidden, "hidden"), (deleted, "deleted")):
            if total:
                details.append(f"{total:,} {caption}")
        self.layer_note.setText("   ·   ".join(details))
        for command in ("delete", "lock", "hide", "isolate", "duplicate", "separate", "none"):
            self.buttons[command].setEnabled(bool(doc.selected_count))
        for key in ("duplicate", "separate"):
            self.layer_actions[key].setEnabled(bool(doc.selected_count))
        self.layer_actions["remove_layer"].setEnabled(
            len(s.layers) > 1 and not doc.layer.locked and not nlocked
        )
        self.layer_actions["solo"].setEnabled(len(s.layers) > 1)
        self.layer_actions["reveal_layers"].setEnabled(any(not layer.visible for layer in s.layers))
        visible = [layer for layer in s.layers if layer.visible]
        self.layer_actions["merge"].setEnabled(
            len(visible) > 1 and not any(layer.locked for layer in visible)
        )
        for command, total in [("show", hidden), ("restore", deleted), ("unlock", nlocked)]:
            self.buttons[command].setEnabled(
                bool(total and doc.layer.visible and not doc.layer.locked)
            )
        for command in ("all", "invert", "range", "filters", "volume", "frame"):
            self.buttons[command].setEnabled(bool(doc.target_count))
        self.busy = False
        if self.volume_tool.active:
            self.volume_tool.sync()
        self.update_target()
        self.populate_hist()

    def update_target(self, *args):
        if not self.doc or self.busy:
            return
        doc = self.doc
        scope = (
            f"{doc.selected_count:,} selected splats"
            if doc.selected_count
            else f"All {doc.target_count:,} editable splats on this layer"
        )
        for text in (self.scope, self.color_scope, self.measure_scope):
            text.setText(scope)
        self.update_length()
        for s in (self.transform_group, self.color_group):
            s.content.setEnabled(bool(doc.target_count))
        self.update_history()

    def update_history(self):
        if not self.doc:
            return
        d = self.doc
        preview = d.preview.changed
        for name, stack, shortcut in [
            ("undo", d.undo_stack, "Ctrl+Z"),
            ("redo", d.redo_stack, "Ctrl+Shift+Z"),
        ]:
            b = self.buttons[name]
            b.setEnabled(bool(stack) or (name == "undo" and preview))
            desc = stack[-1][0] if stack else ""
            if preview and name == "undo":
                desc = "preview"
            b.setToolTip(f"{name.title()} {desc}  ·  {shortcut}")
        for key in ("apply_transform", "apply_grade", "reset_transform", "reset_grade"):
            self.buttons[key].setEnabled(preview)
        self.modified.emit()

    def tool_options(self, *args):
        if self.busy:
            return
        mode = self.canvas.tool
        through = self.xray.isChecked() and mode in ("rect", "brush", "lasso", "polygon")
        self.through_row.setVisible(through)
        self.radius_row.setVisible(mode in ("brush", "sphereBrush"))
        self.tol_row.setVisible(mode in ("sample", "flood"))
        self.front_row.setVisible(
            self.markers.currentIndex() == 2
            or mode in ("sphereBrush", "measure", "flood", "sample")
            or (
                mode in ("rect", "brush", "lasso", "polygon")
                and (not through or self.through_kind.currentIndex() == 1)
            )
        )
        self.xray.setEnabled(mode in ("rect", "brush", "lasso", "polygon", "sample"))
        if mode in TOOLS:
            self.last_tool = mode
            title, _, hint = TOOLS[mode]
            self.tool_name.setText(title)
            self.guide.setText(hint)
        else:
            self.tool_name.setText(mode.title())
            self.guide.setText("Choose a selection tool above the viewport.")
        if hasattr(self, "interaction"):
            self.canvas.hud.update()
            self.canvas.update()

    def choose_tool(self, name):
        """T, Y, U and the transform icons must act on the same target."""
        if self.volume_tool.active:
            if name == "volume":
                self.volume_tool.exit()
                return
            if name in TRANSFORMS:
                self.tools["volume"].setChecked(True)
                self.volume_tool.set_mode("resize" if name == "scale" else name)
                return
        self.canvas.set_tool(name)

    def tool_changed(self, name):
        self.interaction.forget_click()
        self.interaction.cancel()
        self.finish_preview()
        previous = self.last_tool
        self.tool_options()
        self.volumeActive.emit(name == "volume")
        for command in TRANSFORMS:
            title, shortcut, hint = TOOLS[command]
            target = "selection volume" if name == "volume" else "splats"
            self.tools[command].setToolTip(
                f"{title} {target}  ·  {shortcut}" + ("" if name == "volume" else "\n" + hint)
            )
        if name == "volume" and previous != "volume":
            self.volume_tool.return_tool = previous if previous not in TRANSFORMS else "rect"
        self.volume_tool.engage(name == "volume")
        if name == "volume":
            return
        if name in TRANSFORMS:
            self.transform_group.set_open(True)
            self.jump.emit(self.transform_group)
        if name == "measure":
            self.measure_group.set_open(True)
            self.jump.emit(self.measure_group)
        elif name in TOOLS and name not in TRANSFORMS:
            self.select_group.set_open(True)
            self.jump.emit(self.select_group)

    def reset_controls(self):
        self.busy = True
        for name, item in self.fields.items():
            item.setValue(self.defaults[name])
        set_vector(self.angles, (0, 0, 0))
        set_vector(self.position, (0, 0, 0))
        self.scale.setValue(1.0)
        self.busy = False

    def pivot_point(self):
        if self.pivot.currentData() == "pivot":
            return self.nav.target.copy()
        if self.pivot.currentData() == "origin":
            return np.zeros(3)
        lo, hi = self.doc.target_bounds()
        return (hi + lo) * 0.5

    def preview(self, *args):
        if self.busy or not self.available() or not self.doc.target_count:
            return
        self.canvas.interacted.emit()
        vals = {k: v.value() for k, v in self.fields.items()}
        self.doc.preview = Adjustment(
            pivot=tuple(self.pivot_point()),
            shift=vector(self.position),
            angles=vector(self.angles),
            scale=self.scale.value(),
            size=vals["size"] / 100.0,
            tint=tuple(vals[c] / 100.0 for c in ("red", "green", "blue")),
            opacity=vals["opacity"] / 100.0,
            exposure=vals["exposure"],
            contrast=vals["contrast"] / 100.0,
            saturation=vals["saturation"] / 100.0,
        )
        self.update_history()
        self.canvas.redraw()

    def discard_preview(self):
        if self.doc:
            self.doc.preview = Adjustment()
        self.reset_controls()
        self.update_history()
        self.canvas.redraw()

    def commit_input(self):
        # Keyboard shortcuts can arrive before an active spin box loses focus.
        # Commit valid typed text so Ctrl+S and Ctrl+E include that last value.
        field = QApplication.focusWidget()
        if (
            self.active
            and not self.busy
            and isinstance(field, QAbstractSpinBox)
            and self.isAncestorOf(field)
        ):
            field.interpretText()

    def finish_preview(self):
        self.commit_input()
        if self.busy or not self.doc or not self.doc.preview.changed:
            return True
        return self.execute(lambda: self.doc.apply(self.doc.preview))

    def execute(self, operation):
        """Commit one history step. Roll back on allocation or validation failure."""
        doc = self.doc
        if doc is None:
            return False
        old = doc.state
        visible = doc.visible
        undo, redo = doc.undo_stack[:], doc.redo_stack[:]
        try:
            if not operation():
                return True
            if visible is doc.visible:
                # A guide-only history entry cannot change scene bounds,
                # export filters or GPU attributes, even on a huge layer.
                if self.volume_tool.active:
                    self.volume_tool.sync()
                self.update_history()
                return True
            refresh = self.scene.refresh_edits(not np.array_equal(visible, doc.visible))
        except (ValueError, MemoryError, ArithmeticError, RuntimeError) as exc:
            if doc.state is not old:
                doc._install(old)
                doc.undo_stack, doc.redo_stack = undo, redo
            self.canvas.message.emit(str(exc) or "Not enough memory for this operation.")
            return False
        if refresh:
            self.nav.radius = self.scene.radius
            self.interaction.measurements = []
            self.update_length()
        self.reset_controls()
        self.sync()
        self.changed.emit(refresh)
        self.canvas.redraw()
        return True

    def select(self, mask, operation):
        if self.available() and self.finish_preview():
            self.volume_preview.setChecked(False)
            self.execute(lambda: self.doc.select(mask, operation))

    def choose_layer(self, index):
        if not self.busy and index >= 0 and self.available() and self.finish_preview():
            self.execute(lambda: self.doc.change_layer(index))

    def frame_target(self):
        doc = self.doc
        lo, hi = doc.target_bounds()
        self.nav.target = (lo + hi) / 2
        radius = max(float(np.linalg.norm(hi - lo)) / 2, self.nav.radius * 0.002)
        aspect = self.canvas.width() / max(1, self.canvas.height())
        self.nav.distance = (
            1.08 * radius / math.sin(math.radians(self.nav.fovy / 2)) / min(1.0, aspect)
        )
        self.nav.camera = -1
        self.canvas.redraw()

    def command(self, name):
        if not self.available():
            return
        self.canvas.interacted.emit()
        d = self.doc
        if self.interaction.cancel() and name == "undo":
            return
        if name in ("reset_transform", "reset_grade") or (name == "undo" and d.preview.changed):
            self.discard_preview()
            return
        if not self.finish_preview():
            return
        if name.startswith("apply_"):
            return
        if name in ("undo", "redo"):
            self.execute(getattr(d, name))
        elif name in ("delete", "restore", "hide", "show", "isolate", "lock", "unlock"):
            self.execute(lambda: d.mark(name))
        elif name in ("duplicate", "separate"):
            self.execute(lambda: d.split(name == "duplicate"))
        elif name == "all":
            self.select(d.editable, "set")
        elif name == "none":
            self.select(np.zeros_like(d.selected), "set")
        elif name == "invert":
            self.select(~d.selected, "set")
        elif name == "filters":
            self.select(
                selected_by_filters(self.nav, self.canvas.style), self.operation.currentData()
            )
        elif name == "range":
            values = attribute(self.scene, self.nav, self.attr.currentText())
            lo, hi = sorted([self.low.value(), self.high.value()])
            self.select(
                (values >= lo - 5.0e-8) & (values <= hi + 5.0e-8), self.operation.currentData()
            )
        elif name == "frame" and d.target_count:
            self.frame_target()
        elif name == "add":
            self.addRequested.emit()
        elif name == "layer_menu":
            anchor = self.buttons[name]
            self.layer_popup.exec(anchor.mapToGlobal(anchor.rect().bottomLeft()))
        elif name == "rename":
            title, ok = QInputDialog.getText(self, "Rename layer", "Layer name", text=d.layer.name)
            if ok and title.strip():
                self.execute(lambda: d.change_layer(name=title))
        elif name == "eye":
            self.execute(lambda: d.change_layer(visible=not d.layer.visible))
        elif name == "protect_layer":
            self.execute(lambda: d.change_layer(locked=not d.layer.locked))
        elif name == "remove_layer":
            self.execute(d.remove_layer)
        elif name in ("solo", "reveal_layers"):
            self.execute(lambda: d.show_layers(name == "solo"))
        elif name == "merge":
            self.execute(d.merge)
        elif name in ("volume", "outside", "place", "fit_volume", "level_volume"):
            try:
                self.volume_tool.command(name)
            except (MemoryError, ValueError, ArithmeticError) as exc:
                self.canvas.message.emit(str(exc) or "Not enough memory to select this volume.")
        elif name == "clear_measure":
            self.interaction.measurements = []
            self.update_length()
            self.canvas.hud.update()
        elif name in ("calibrate", "align"):
            self.align_measurement(name)
        self.canvas.setFocus()

    def hist_range(self, *_):
        self.hist.bounds(self.low.value(), self.high.value())

    def pick_range(self, a, b):
        self.low.setValue(a)
        self.high.setValue(b)
        self.hist_range()

    def view_changed(self):
        if (
            self.active
            and self.data_group.head.isChecked()
            and self.attr.currentText() == "Distance"
        ):
            self.distance_timer.start(200)

    def populate_hist(self, *_):
        if self.busy or not self.doc or not self.data_group.head.isChecked():
            return
        # Selecting rows does not change the population. Keep the user's range
        # until the layer, model, chosen attribute or distance origin changes.
        state = self.doc.state
        name = self.attr.currentText()
        key = (
            state.revision,
            state.active,
            name,
            tuple(self.nav.C) if name == "Distance" else None,
        )
        if key == self.hist_key:
            return
        values = attribute(self.scene, self.nav, name)[self.doc.editable]
        self.hist.populate(values)
        self.pick_range(self.hist.left, self.hist.right)
        self.hist_key = key

    def measure_options(self, index):
        self.interaction.measurements = []
        self.known_row.setVisible(index == 0)
        self.buttons["calibrate"].setVisible(index == 0)
        self.to_grid.setVisible(index == 1)
        self.update_length()
        self.canvas.hud.update()

    def update_length(self):
        m = self.interaction.measurements
        plane = self.measure_mode.currentIndex() == 1
        distance = float(np.linalg.norm(m[0] - m[1])) if len(m) == 2 else 0.0
        text = "Pick two surfaces with Measure. Values are in scene units."
        if len(m) == 1:
            text = "Pick the second surface."
        if len(m) == 2:
            text = f"Distance    {distance:.6g} scene units"
        if plane:
            text = (
                "Pick three points on a flat surface.",
                "Pick a second point on the same surface.",
                "Pick a third point away from the line.",
                "The side facing you will point along the chosen axis.",
            )[len(m)]
        self.distance.setText(text)
        enabled = bool(self.doc and self.doc.target_count)
        self.buttons["align"].setEnabled(enabled and (len(m) == 3 if plane else distance > 1e-10))
        self.buttons["calibrate"].setEnabled(enabled and distance > 1e-10 and not plane)
        self.buttons["clear_measure"].setEnabled(bool(m))

    def align_measurement(self, command):
        points = self.interaction.measurements
        if len(points) != 2 + self.measure_mode.currentIndex() or not self.doc.target_count:
            return

        def commit():
            if command == "calibrate":
                a, b = points
                length = np.linalg.norm(b - a)
                if length < 1.0e-10:
                    return False
                adj = Adjustment(pivot=tuple(a), scale=self.known.value() / length)
            else:
                adj = alignment(
                    points, self.align_axis.currentIndex(), self.nav.C, self.to_grid.isChecked()
                )
            return self.doc.apply(adj)

        self.execute(commit)
