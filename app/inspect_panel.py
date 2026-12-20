"""Viewport adjustments and non-destructive spatial filtering."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QCheckBox, QGridLayout, QInputDialog, QListWidget, QWidget

from auto_train import REASONS
from ui import (
    BLUE,
    GREEN,
    ORANGE,
    VIOLET,
    Elide,
    Section,
    button,
    combo,
    label,
    number,
    pair,
    slider,
    tool,
    vbox,
    widget,
)


class TrainingSummary(QWidget):
    """Present the existing plain-text summary as compact, aligned property rows."""

    def __init__(self):
        super().__init__()
        self._text = ""
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 1, 0, 3)
        self.grid.setVerticalSpacing(3)
        self.grid.setHorizontalSpacing(9)
        self.grid.setColumnStretch(1, 1)

    def text(self):
        """Keep the plain-text representation available to readers and diagnostics."""
        return self._text

    @staticmethod
    def _columns(line):
        """Align known status lines without changing the underlying summary text."""
        key, separator, value = line.partition("   ·   ")
        if separator:
            return key, value
        if line in REASONS.values():
            return "Stop reason", line
        if line == "No extra background layer":
            return "Background", "No extra layer"
        if " learned   /   " in line:
            return "Layers", line.replace("   /   ", " / ")
        if " of " in line and line.endswith(" splats"):
            return "Splats", line.removesuffix(" splats").replace(" of ", " / ")
        if line.startswith("Last growth at step "):
            return "Last growth", line.removeprefix("Last growth at ")
        if " updates after step " in line:
            return "Updates", line.replace(" updates after ", " after ")
        if line.endswith(" redundant splats retired"):
            return "Retired splats", line.split(" ", 1)[0]
        if line.endswith(" slot reassignments"):
            return "Reassignments", line.split(" ", 1)[0]
        return None, line

    def setText(self, text):
        if self._text == text:
            return
        self._text = text
        self.setAccessibleDescription(text)
        while self.grid.count():
            old = self.grid.takeAt(0).widget()
            old.hide()
            old.deleteLater()

        # Preserve unknown lines, including older project messages. Longer values
        # wrap in their own column when the dock is narrow.
        for row, line in enumerate(text.splitlines()):
            key, value = self._columns(line)
            if row == 0 or not key:
                role = "StatLead" if row == 0 else "StatDetail"
                self.grid.addWidget(label(line, role, wrap=True), row, 0, 1, 2)
                continue
            self.grid.addWidget(label(key, "StatKey"), row, 0, Qt.AlignTop)
            role = (
                "StatSurface"
                if key == "Surface check" and value.endswith(" strengthened")
                else "StatValue"
            )
            data = label(value, role, wrap=True)
            data.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.grid.addWidget(data, row, 1)


class InspectPanel(QWidget):
    """Wire display-only settings and exportable geometry filters to the active camera."""

    filtersChanged = Signal()
    surfaceRequested = Signal()
    displayChanged = Signal()
    savedViewsChanged = Signal()

    def __init__(self, canvas):
        super().__init__()
        self.canvas = canvas
        self.busy = True
        self.stack = vbox(self, 5, (5, 5, 5, 5))
        self.stack.setAlignment(Qt.AlignTop)
        self.views_data = []
        self._build_registration()
        self._build_fit_summary()
        self._build_cleanup()
        self._build_isolation()
        self._build_display()
        self._build_overlays()
        self._build_crop()
        self._build_bookmarks()
        self.stack.addStretch(1)
        self.busy = False
        self.sync_scene()

    def _build_registration(self):
        """Present omissions and lens recovery from the project’s coverage report."""
        section = self.registration = Section("Reconstruction", "camera", GREEN)
        self.stack.addWidget(section)
        self.coverage = section.add(label("", "Info", wrap=True))
        self.summary = section.note("")
        self.omissions = section.add(label("", "Warning", wrap=True))

    def _build_fit_summary(self):
        """Expose the learned and estimated layer counts when the project records them."""
        section = self.fitInfo = Section("Training result", "train", BLUE)
        self.stack.addWidget(section)
        self.modelInfo = section.add(TrainingSummary())
        self.extension = combo([("Include", 1), ("Hide", 0), ("Highlight", 2)])
        self.extension.setAccessibleName("Estimated background")
        self.extensionRow = section.field(
            "Estimated",
            self.extension,
            "Include, hide or highlight background colors extended beyond the photographed directions.",
        )
        self.extension.currentIndexChanged.connect(self.update_filter)
        self.extensionNote = section.note(
            "Hide estimates to export only the learned splats. Highlight shows estimates in teal."
        )

    def _build_cleanup(self):
        """Connect the view-dependent haze controls separately from geometry filters."""
        section = self.cleanup = Section("Floaters", "sliders", ORANGE)
        self.stack.addWidget(section)
        self.quickView = combo([])
        self.quickRow = section.field(
            "Viewpoint",
            self.quickView,
            "Choose a saved angle. V compares the same camera with and without cleanup.",
        )
        self.quickView.activated.connect(self.open_view)
        self.clearView = QCheckBox("Clear view   ·   V")
        self.clearView.setToolTip("Compare with the original while the viewport has focus.")
        self.clarity = slider(1, 100, 85)
        self.clarityLabel = label("85%", "Field")
        self.clarityLabel.setFixedWidth(39)
        section.add(self.clearView)
        section.field("Strength", pair(self.clarity, self.clarityLabel))
        self.protect = section.add(QCheckBox("Protect recorded views"))
        self.protect.setChecked(True)
        self.protect.setToolTip(
            "Fade cleanup out near the capture path to preserve the original appearance."
        )
        self.protect.toggled.connect(self.change)
        self.highlight = section.add(QCheckBox("Highlight affected areas"))
        self.highlight.setToolTip(
            "Amber marks pixels where weight is transferred from a suspected floater to a supported surface."
        )
        self.highlight.toggled.connect(self.change)
        self.supportNote = section.note(
            "Preserve surfaces and reduce detached haze. Viewport and PNG only."
        )
        self.resetClean = section.add(button("Reset cleanup", self.reset_cleanup, "undo", "Flat"))
        self.clearView.toggled.connect(self.change)
        self.clarity.valueChanged.connect(self.change)

    def _build_isolation(self):
        """Keep surface filtering disabled until the current cloud has been scored."""
        section = self.isolate = Section("Isolate geometry  ·  export", "crop", VIOLET, False)
        self.stack.addWidget(section)
        self.surface = slider(0, 100, 0)
        self.surfaceLabel = label("Off", "Field")
        self.surfaceLabel.setFixedWidth(39)
        self.analyze = section.add(
            button("Find surfaces", self.surfaceRequested.emit, "crop", "Flat")
        )
        self.surfaceRow = section.field(
            "Surface only",
            pair(self.surface, self.surfaceLabel),
            "Raise to exclude more isolated or oversized splats. Zero restores all.",
        )
        self.surface.valueChanged.connect(self.update_filter)
        self.surfaceNote = section.note(
            "Separate 3D selection for export. Raising this slider can remove sky, surface detail and thin objects."
        )
        section.add(
            button("Restore all surfaces", lambda: self.surface.setValue(0), "undo", "Flat")
        )

    def _build_display(self):
        """Group shading, background and lens controls that affect the displayed camera."""
        section = self.display = Section("Viewport", "monitor", BLUE)
        self.stack.addWidget(section)
        self.shader = combo(["Gaussian splats", "Point centers", "Depth"])
        section.field("Shading", self.shader)
        self.fov = number(2.0, 150.0, 53.0, 1.0, "°", 1)
        section.field("Vertical FOV", self.fov)
        self.size = slider(10, 260, 100)
        self.sizeLabel = label("1.00×", "Field")
        self.sizeLabel.setFixedWidth(42)
        section.field("Splat size", pair(self.size, self.sizeLabel))
        self.exposure = slider(-50, 50, 0)
        self.exposureLabel = label("0 EV", "Field")
        self.exposureLabel.setFixedWidth(43)
        section.field("Exposure", pair(self.exposure, self.exposureLabel))
        self.directional = QCheckBox("View-dependent color")
        self.directional.setChecked(True)
        section.add(self.directional)
        self.captureTone = section.add(QCheckBox("Match recorded brightness"))
        self.captureTone.setToolTip(
            "Reverse the exposure adjustment for the selected recorded camera. Free views stay balanced."
        )
        self.captureTone.toggled.connect(self.change)
        self.bg = combo(
            [
                ("Charcoal", (0.168, 0.168, 0.168)),
                ("Black", (0.0, 0.0, 0.0)),
                ("Slate", (0.114, 0.149, 0.206)),
                ("Neutral gray", (0.5, 0.5, 0.5)),
                ("White", (1.0, 1.0, 1.0)),
            ]
        )
        section.field("Background", self.bg)
        self.interactive = combo([("Native", 1.0), ("75% moving", 0.75), ("50% moving", 0.5)])
        section.field(
            "Resolution",
            self.interactive,
            "Lower the resolution during navigation. Resting views always use native resolution.",
        )
        section.add(button("Reset display", self.reset_display, "undo", "Flat"))
        self.shader.currentIndexChanged.connect(self.change)
        self.bg.currentIndexChanged.connect(self.change)
        self.interactive.currentIndexChanged.connect(self.change)
        self.fov.valueChanged.connect(self.change_lens)
        self.directional.toggled.connect(self.change)
        self.size.valueChanged.connect(self.change)
        self.exposure.valueChanged.connect(self.change)

    def _build_overlays(self):
        section = self.overlay = Section("Overlays", "grid", GREEN)
        self.stack.addWidget(section)
        self.grid = QCheckBox("World grid")
        self.path = QCheckBox("Camera path")
        self.axes = QCheckBox("XYZ gizmo")
        self.caption = QCheckBox("View labels")
        self.frame = QCheckBox("Camera frame")
        self.cage = QCheckBox("Crop box")
        for control in (self.axes, self.caption, self.cage):
            control.setChecked(True)
        for ctrl in (self.grid, self.path, self.frame, self.axes, self.caption, self.cage):
            ctrl.toggled.connect(self.change)
        section.add(pair(self.axes, self.caption))
        section.add(pair(self.grid, self.path))
        section.add(pair(self.frame, self.cage))

    def _build_crop(self):
        """Build paired world-space bounds for each axis and a minimum opacity control."""
        section = self.crop = Section("Crop & opacity", "crop", ORANGE)
        self.stack.addWidget(section)
        self.enabled = QCheckBox("Limit splats to a box")
        section.add(self.enabled)
        self.bounds = []
        self.boundRows = []
        for name in "XYZ":
            v = []
            for k in range(2):
                x = number(-1e15, 1e15, 0, 0.01, "", 5)
                x.valueChanged.connect(self.update_filter)
                x.setToolTip(name + (" minimum" if not k else " maximum") + " in scene units")
                v.append(x)
            self.bounds.append(v)
            self.boundRows.append(section.field(name, pair(*v), width=19))
        self.boxHeader = section.add(
            pair(
                button("Fit 99.4%", self.tight_box, "focus"),
                button("Full extent", self.full_box, "max"),
            )
        )
        self.enabled.toggled.connect(self.update_filter)
        self.alpha = slider(0, 99, 0)
        self.alphaLabel = label("0%", "Field")
        self.alphaLabel.setFixedWidth(36)
        section.field("Min opacity", pair(self.alpha, self.alphaLabel))
        self.alpha.valueChanged.connect(self.update_filter)
        self.filtered = section.note("Only the viewport and selected exports are affected.")
        section.add(button("Clear filters", self.reset_filter, "undo", "Flat"))

    def _build_bookmarks(self):
        section = self.bookmark = Section("Saved views", "bookmark", VIOLET, False)
        self.stack.addWidget(section)
        self.views = QListWidget()
        self.views.setMinimumHeight(72)
        self.views.setMaximumHeight(104)
        self.views.itemDoubleClicked.connect(self.recall)
        section.add(self.views)
        section.add(
            pair(
                button("Add", self.add_view, "add"),
                button("Go to", self.recall, "camera"),
                tool("close", "Delete saved view", self.remove_view),
            )
        )

    def sync_training(self, scene, reset=False):
        """Expose layer choices only for a verified, separable estimated suffix."""
        stats = scene.info if scene else {}
        key = stats.get("trainer")
        self.fitInfo.setVisible(key in ("warpspeed", "brush"))
        n = scene.estimated if scene else 0
        with QSignalBlocker(self.extension):
            if reset or not n:
                self.extension.setCurrentIndex(0)
        self.canvas.style.background_mode = self.extension.currentData()
        self.extensionRow.setVisible(bool(n))
        self.extensionNote.setVisible(bool(n))
        if key in ("warpspeed", "brush"):
            step = int(stats.get("step", 0))
            text = (
                "Warpspeed" if key == "warpspeed" else "Brush"
            ) + f"   ·   {step:,} {'step' if step == 1 else 'steps'}"
            if stats.get("color_pass"):
                text += "   ·   Refined color"
            if stats.get("automatic"):
                limit = stats.get("requested")
                text += "\nAuto Train"
                if type(limit) is int:
                    text += f"   ·   Max {limit:,}"
                reason = stats.get("stop_reason")
                if isinstance(reason, str) and reason in REASONS:
                    text += f"\n{REASONS[reason]}"
                elif stats.get("status") == "fit":
                    text += "   ·   In progress"
            elif stats.get("training_mode") == "Custom":
                text += "\nCustom"
                if stats.get("stop_reason") == "manual":
                    text += "   ·   Finished on request"
            if n:
                text += f"\n{scene.cloud.count - n:,} learned   /   {n:,} estimated"
            elif key == "warpspeed":
                text += "\nNo extra background layer"
            if key == "warpspeed":
                from warpspeed.allocation import summary_lines

                for line in summary_lines(stats, scene.cloud.count):
                    text += "\n" + line
            tile = stats.get("spatial_training")
            if key == "warpspeed" and isinstance(tile, dict):
                if tile.get("tiled") is True:
                    text += "\nSpatial tiles   ·   Shared surfaces"
                    n = tile.get("max_active")
                    if type(n) is int and 0 < n <= 5_500_000:
                        text += f"\nPeak in one view   ·   {n:,}"
                    if tile.get("stream") is True:
                        text += "\nPhotos   ·   Four GPU slots"
                elif tile.get("tiled") is False:
                    text += "\nSpatial tiles   ·   Standard path"
            finish = stats.get("surface_finish")
            if key == "warpspeed" and isinstance(finish, dict):
                state = finish.get("state")
                changed = finish.get("strengthened")
                if (
                    state == "checked"
                    and type(changed) is int
                    and 0 <= changed <= scene.cloud.count
                ):
                    text += (
                        f"\nSurface check   ·   {changed:,} strengthened"
                        if changed
                        else "\nSurface check   ·   No change"
                    )
                elif state == "no_depth":
                    text += "\nSurface check   ·   No measured depth"
                elif state == "pending":
                    text += "\nSurface check   ·   From 4,000 steps"
            self.modelInfo.setText(text)

    def sync_scene(self):
        """Refresh controls without overwriting the incoming camera or display state."""
        c = self.canvas
        scene = c.nav.scene
        self.busy = True
        stats = scene.info if scene else {}
        self.sync_training(scene, True)
        self.cleanup.setEnabled(scene is not None)
        self.isolate.setEnabled(scene is not None)
        self.protect.setVisible(bool(scene and scene.cameras))
        self.surface.setValue(0)
        self.sync_surface(scene)
        self.registration.setVisible(bool(stats.get("input_views")))
        if stats.get("input_views"):
            planned = int(stats["input_views"])
            count = int(stats.get("views", 0))
            missing = planned - count
            support = int(stats.get("support_placed", 0))
            extra = int(stats.get("support_views", 0))
            lens = stats.get("lens", {})
            self.coverage.setText(
                f"{count:,} / {planned:,} training cameras   ·   {int(stats.get('recovered', 0)):,} recovered"
            )
            fx = float(lens.get("fx", 0))
            fy = float(lens.get("fy") or fx)
            focal = f"{fx:,.1f}" if fx == fy else f"{fx:,.1f} × {fy:,.1f}"
            text = f"{lens.get('origin', 'Lens')}   ·   {focal} px"
            external = stats.get("colmap")
            if isinstance(external, dict):
                self.coverage.setText(f"COLMAP   ·   {count:,} / {planned:,} fixed cameras")
                lenses = int(external.get("calibrations", 0))
                corrected = int(external.get("rectified_views", 0))
                links = int(stats.get("links", 0))
                label = "calibration" if lenses == 1 else "calibrations"
                text = f"{lenses:,} {label}   ·   {corrected:,} images rectified"
                text += (
                    f"\n{int(stats.get('points', 0)):,} seed points   ·   {links:,} measured links"
                )
                if not links:
                    text += "\nNo feature tracks. Geometry and color initialization only."
                elif external.get("views_without_links"):
                    text += (
                        f"\n{int(external['views_without_links']):,} views have no remaining links."
                    )
                if external.get("seed_mode") == "photo_matches":
                    text += "\nSeed built from photographs at fixed poses."
                if external.get("sampled_out"):
                    text += f"\n{int(external['sampled_out']):,} points omitted by seed budget."
                if any(external.get("world_offset", [])):
                    text += "\nLocal coordinates. Original offset saved with cameras."
            sphere = stats.get("panorama")
            if isinstance(sphere, dict):
                self.coverage.setText(
                    f"360°   ·   {sphere['positions']:,} positions   ·   {count:,} views"
                )
                text = (
                    f"{sphere['groups']:,} camera groups   ·   {sphere['revisits']:,} revisit links"
                )
                if sphere["operator"]["enabled"]:
                    text += (
                        f"\n{sphere['operator']['masked_pixels_fraction']:.1%} of pixels excluded"
                    )
                if sphere["empty_faces"]:
                    text += f"\n{sphere['empty_faces']:,} directions have no sparse marks."
            if extra:
                text += f"\n{support:,} / {extra:,} motion-only cameras placed"
            retry = stats.get("lens_recovery")
            if isinstance(retry, dict) and retry.get("accepted"):
                area = retry.get("area_median")
                if isinstance(area, (float, int)) and 0.0 < area <= 1.0:
                    method = (
                        "Wide-angle correction"
                        if retry.get("model") == "division"
                        else "Lens recovery"
                    )
                    text += f"\n{method}   ·   {area:.1%} median image area retained"
            if stats.get("exposure_balanced"):
                text += "   ·   Exposure balanced"
            self.summary.setText(text)
            self.omissions.setVisible(missing > 0)
            self.omissions.setText(
                f"{missing} excluded. See Export → View coverage for the frame list."
            )
        self.reset_display()
        start = stats.get("view_clarity", 0)
        if isinstance(start, (float, int)) and 0 < start <= 100:
            self.clearView.setChecked(True)
            self.clarity.setValue(int(start))
        self.grid.setChecked(c.style.grid)
        self.path.setChecked(False)
        self.frame.setChecked(False)
        self.captureTone.setVisible(bool(scene and scene.exposure_offsets is not None))
        self.directional.setEnabled(scene is not None and scene.cloud.degree > 0)
        self.directional.setChecked(scene is not None and scene.cloud.degree > 0)
        self.crop.setEnabled(bool(scene))
        self.bookmark.setEnabled(bool(scene))
        self.path.setEnabled(bool(scene and scene.cameras))
        self.frame.setEnabled(bool(scene and scene.cameras))
        self.set_views([])
        if scene:
            self.set_bounds(scene.low, scene.high)
        self.enabled.setChecked(False)
        self.alpha.setValue(0)
        self.busy = False
        self.update_filter()
        self.change()

    def set_views(self, items):
        """Populate both bookmark selectors in the same order."""
        self.views.clear()
        self.views_data = list(items)
        self.quickView.clear()
        self.quickView.addItem("Choose a saved view…")
        self.quickRow.setVisible(bool(self.views_data))
        for item in self.views_data:
            self.views.addItem(item["name"])
            self.quickView.addItem(item["name"])
        if items:
            self.views.setCurrentRow(len(items) - 1)

    def open_view(self, index):
        if not (0 < index <= len(self.views_data)):
            return
        self.views.setCurrentRow(index - 1)
        self.recall()
        self.quickView.setCurrentIndex(0)
        self.canvas.setFocus()

    def add_view(self, name=None):
        if not name:
            name, yes = QInputDialog.getText(
                self, "Save viewpoint", "View name", text=f"View {len(self.views_data) + 1:02d}"
            )
            if not yes or not name.strip():
                return
        self.set_views(
            self.views_data + [dict(name=name.strip()[:70], view=self.canvas.nav.state())]
        )
        self.savedViewsChanged.emit()

    def recall(self, *args):
        i = self.views.currentRow()
        if 0 <= i < len(self.views_data):
            self.canvas.interacted.emit()
            self.canvas.nav.restore(self.views_data[i]["view"])
            self.canvas.redraw()

    def remove_view(self):
        i = self.views.currentRow()
        if 0 <= i < len(self.views_data):
            self.set_views([d for j, d in enumerate(self.views_data) if i != j])
            self.savedViewsChanged.emit()

    def set_bounds(self, low, high):
        """Update the world-space box without triggering intermediate selection changes."""
        for i, values in enumerate(self.bounds):
            extent = max(1.0e-6, float(high[i] - low[i]))
            for j, c in enumerate(values):
                with QSignalBlocker(c):
                    c.setSingleStep(max(0.00001, extent * 0.01))
                    c.setValue(float((low, high)[j][i]) + (-1.0e-5 if j == 0 else 1.0e-5))

    def tight_box(self):
        scene = self.canvas.nav.scene
        if scene:
            self.set_bounds(scene.low, scene.high)
            self.update_filter()

    def full_box(self):
        scene = self.canvas.nav.scene
        if scene:
            k = scene.cloud.centers
            self.set_bounds(k.min(axis=0), k.max(axis=0))
            self.update_filter()

    def sync_surface(self, scene):
        ready = bool(scene and scene.scored)
        self.analyze.setVisible(not ready)
        self.analyze.setEnabled(bool(scene) and not ready)
        self.analyze.setText("Find surfaces")
        self.surfaceRow.setVisible(ready)
        self.surface.setEnabled(ready)
        if not ready:
            self.surface.setValue(0)
            self.canvas.style.surface_limit = 0.0

    def reset_cleanup(self):
        self.clearView.setChecked(False)
        self.highlight.setChecked(False)
        self.clarity.setValue(85)
        self.protect.setChecked(True)
        self.surface.setValue(0)
        self.change()
        self.update_filter()

    def reset_filter(self):
        self.alpha.setValue(0)
        self.enabled.setChecked(False)
        self.tight_box()
        self.update_filter()

    def update_filter(self, *unused):
        """Share the active geometry filter between the viewport and filtered exports."""
        if self.busy:
            return
        active = self.enabled.isChecked()
        style = self.canvas.style
        for row in self.boundRows + [self.boxHeader]:
            row.setVisible(active)
        style.background_mode = self.extension.currentData()
        self.alphaLabel.setText(str(self.alpha.value()) + "%")
        style.min_alpha = self.alpha.value() / 100.0
        from surface import limit

        amount = (
            self.surface.value() if self.canvas.nav.scene and self.canvas.nav.scene.scored else 0
        )
        self.surfaceLabel.setText(str(amount) + "%" if amount else "Off")
        style.surface_limit = limit(amount) if amount else 0.0
        if active:
            style.bounds = np.array(
                [[c.value() for c in pair] for pair in self.bounds], dtype="f4"
            ).T.copy()
        else:
            style.bounds = None
        if active and np.any(style.bounds[0] > style.bounds[1]):
            self.filtered.setText("Each minimum must be below its maximum.")
        elif style.background_mode == 0:
            self.filtered.setText(
                "Estimated background excluded. Export can save the visible subset."
            )
        elif style.surface_limit:
            self.filtered.setText("Surface filter active. Export can save the visible subset.")
        elif active or style.min_alpha:
            self.filtered.setText(
                "Filtering by center and opacity. Use Export to save the visible subset."
            )
        else:
            self.filtered.setText("All splats included. The source file stays unchanged.")
        self.canvas.redraw()
        self.filtersChanged.emit()

    def refresh_lens(self):
        with QSignalBlocker(self.fov):
            self.fov.setValue(self.canvas.nav.fovy)

    def change_lens(self, *args):
        """An edited field of view transitions from a recorded camera to a free view."""
        if not self.busy:
            self.canvas.interacted.emit()
            self.canvas.nav.fovy = self.fov.value()
            self.canvas.nav.camera = -1
            self.canvas.redraw()

    def change(self, *unused):
        """Update interactive shading and overlays without modifying the source cloud."""
        if self.busy:
            return
        style = self.canvas.style
        style.mode = self.shader.currentIndex()
        self.clearView.setEnabled(style.mode == 0)
        self.clarity.setEnabled(style.mode == 0 and self.clearView.isChecked())
        self.protect.setEnabled(self.clarity.isEnabled())
        style.protect = self.protect.isChecked()
        self.highlight.setEnabled(self.clarity.isEnabled())
        style.show_correction = self.highlight.isChecked() and self.clarity.isEnabled()
        self.clarityLabel.setText(f"{self.clarity.value()}%")
        style.clarity = (
            self.clarity.value() / 100.0 if self.clearView.isChecked() and style.mode == 0 else 0.0
        )
        style.radius = self.size.value() / 100
        style.exposure = self.exposure.value() / 10
        style.background = tuple(self.bg.currentData())
        style.directional = self.directional.isChecked()
        style.capture_tone = self.captureTone.isChecked()
        self.captureTone.setEnabled(style.mode == 0)
        style.grid = self.grid.isChecked()
        self.canvas.motion_scale = self.interactive.currentData()
        self.sizeLabel.setText(f"{style.radius:.2f}×")
        self.exposureLabel.setText(f"{style.exposure:+.1f}")
        hud = self.canvas.hud
        for key, control in (
            ("path", self.path),
            ("axes", self.axes),
            ("captions", self.caption),
            ("frame_gate", self.frame),
            ("show_crop", self.cage),
        ):
            setattr(hud, key, control.isChecked())
        self.displayChanged.emit()
        self.canvas.redraw()

    def reset_display(self):
        """Return to original rendering, then redraw once after re-enabling signals."""
        old = self.busy
        self.busy = True
        self.shader.setCurrentIndex(0)
        self.size.setValue(100)
        self.captureTone.setChecked(False)
        self.clearView.setChecked(False)
        self.highlight.setChecked(False)
        self.clarity.setValue(85)
        self.protect.setChecked(True)
        self.exposure.setValue(0)
        self.directional.setChecked(
            bool(self.canvas.nav.scene and self.canvas.nav.scene.cloud.degree)
        )
        self.bg.setCurrentIndex(0)
        self.interactive.setCurrentIndex(0)
        self.refresh_lens()
        self.busy = old
        self.change()


class ExportPanel(QWidget):
    """Enable only exports backed by the loaded scene and its associated files."""

    request = Signal(str)

    def __init__(self):
        """Group cloud, image and camera exports. A loaded scene determines availability."""
        super().__init__()
        self.scene = None
        self.stack = vbox(self, 5, (5, 5, 5, 5))
        self.stack.setAlignment(Qt.AlignTop)
        section = Section("Export splat", "export", ORANGE)
        self.stack.addWidget(section)
        self.title = section.add(Elide("Open a splat first", "Title"))
        self.summary = section.note()
        self.apply = QCheckBox("Apply active 3D filters")
        self.apply.setToolTip(
            "Includes hidden estimated splats, surface selection, crop and minimum opacity. Highlighting and Clear view are display effects."
        )
        self.displayNote = section.note(
            "Clear view appears in the viewport and PNG. Selection colors and edit guides are excluded from every export."
        )
        section.add(self.apply)
        self.selected_only = section.add(QCheckBox("Only selected splats"))
        self.selected_only.setToolTip(
            "Export the active selection intersected with any enabled 3D filters."
        )
        self.selected_only.toggled.connect(self.show_count)
        self.editNote = section.note(
            "Edits are included. Hidden and deleted splats stay out of both formats."
        )
        self.count = section.add(label("", "Info", wrap=True))
        self.ply = section.add(
            button("Export PLY", lambda: self.request.emit("ply"), "save", "Primary")
        )
        self.ply.setMinimumHeight(34)
        section.note(
            "Keeps all Gaussian parameters and directional color for editing or archiving."
        )
        section.add(separator_frame())
        self.splat = section.add(
            button("Export .splat", lambda: self.request.emit("splat"), "save")
        )
        self.splat.setMinimumHeight(32)
        self.compact = section.note(
            "Smaller file with base color, 8-bit rotation and opacity. Omits directional color."
        )
        section = self.data = Section("Cameras & reconstruction", "camera", GREEN)
        self.stack.addWidget(section)
        self.csv = section.add(
            button("Camera poses   ·   CSV", lambda: self.request.emit("csv"), "file")
        )
        self.coverage = section.add(
            button("View coverage   ·   CSV", lambda: self.request.emit("coverage"), "list")
        )
        self.npz = section.add(
            button("Camera arrays   ·   NPZ", lambda: self.request.emit("npz"), "file")
        )
        self.zip = section.add(
            button("Training dataset   ·   ZIP", lambda: self.request.emit("zip"), "archive")
        )
        self.dataNote = section.note(
            "Includes staged images and the sparse model used for training."
        )
        section = Section("Viewport image", "snapshot", BLUE)
        self.stack.addWidget(section)
        self.png = section.add(
            button("Save image   ·   PNG", lambda: self.request.emit("png"), "snapshot")
        )
        section.note(
            "Saves the current view, shading and background without the interface or camera guides."
        )
        section = Section("Files", "folder", VIOLET)
        self.stack.addWidget(section)
        self.folder = section.add(
            button("Open scene folder", lambda: self.request.emit("folder"), "folder")
        )
        self.last = section.add(Elide("", "Muted"))
        self.stack.addStretch(1)
        self.apply.toggled.connect(self.show_count)
        self.filtered = None
        self.set_scene(None)

    def set_scene(self, scene):
        """Check asset availability again for each newly opened model or checkpoint."""
        self.scene = scene
        self.filtered = None
        self.selected_filtered = None
        self.selected_only.setChecked(False)
        self.title.setText(scene.name if scene else "Open a splat first")
        self.summary.setText(
            (
                f"{scene.cloud.count:,} splats   ·   SH degree {scene.cloud.degree}"
                if scene
                else "Generate a scene or open an existing PLY or .splat file."
            )
        )
        self.folder.setEnabled(bool(scene))
        self.png.setEnabled(bool(scene))
        self.csv.setEnabled(
            bool(scene and scene.asset("camera_csv") and scene.asset("camera_csv").is_file())
        )
        self.coverage.setVisible(
            bool(scene and scene.asset("coverage_file") and scene.asset("coverage_file").is_file())
        )
        self.npz.setEnabled(
            bool(scene and scene.asset("cameras") and scene.asset("cameras").is_file())
        )
        self.zip.setEnabled(
            bool(
                scene
                and scene.cameras
                and scene.asset("dataset")
                and scene.asset("dataset").is_dir()
            )
        )
        if self.zip.isEnabledTo(self):
            self.dataNote.setText(
                "ZIP includes the staged images and the sparse model used for training."
            )
        elif self.csv.isEnabledTo(self):
            self.dataNote.setText(
                "This scene includes camera poses only. A generated project also includes the training dataset."
            )
        else:
            self.dataNote.setText("Open a Warp project to access the recovered camera data.")
        self.set_filter(None)

    def set_filter(self, count, selected_filtered=None):
        was_active = self.filtered is not None
        self.filtered = count
        self.selected_filtered = selected_filtered
        self.apply.setVisible(count is not None)
        if not was_active or count is None:
            self.apply.setChecked(count is not None)
        doc = self.scene.edits if self.scene else None
        n = doc.selected_count if doc else 0
        self.selected_only.setVisible(bool(n))
        self.selected_only.setText(f"Only selected splats ({n:,})")
        if not n:
            self.selected_only.setChecked(False)
        self.editNote.setVisible(bool(doc and (doc.state.revision or doc.path)))
        if self.scene:
            self.summary.setText(
                f"{self.scene.visible_count:,} visible splats   ·   SH degree {self.scene.cloud.degree}"
            )
        self.show_count()

    def show_count(self, *unused):
        """A null selection means all points. A zero count means the filter excluded every point."""
        scene = self.scene
        selected_count = (
            (
                self.filtered
                if self.filtered is not None and self.apply.isChecked()
                else scene.visible_count
            )
            if scene
            else 0
        )
        if scene and scene.edits and self.selected_only.isChecked():
            selected_count = (
                self.selected_filtered
                if self.apply.isChecked() and self.selected_filtered is not None
                else scene.edits.selected_count
            )
        self.ply.setEnabled(selected_count > 0)
        self.splat.setEnabled(selected_count > 0)
        self.count.setVisible(bool(scene))
        self.count.setText(
            f"{selected_count:,} to export   ·   {32 * selected_count / 1e6:.1f} MB as .splat"
            if selected_count
            else "Nothing to export. Check visibility and filters."
        )


def separator_frame():
    line = widget("Line")
    line.setFixedHeight(1)
    return line
