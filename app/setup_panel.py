"""Source selection, fixed-lens calibration, training and output preferences."""

from __future__ import annotations

import math
from pathlib import Path

from job_spec import build_job, video_views
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QLineEdit,
    QWidget,
)

from auto_train import earliest_stop
from fit_options import (
    AUTO_TRAIN,
    BRUSH_ENGINE,
    MAX_COLMAP_VIEWS,
    MAX_POINTS,
    MAX_STEPS,
    MIN_SAVE_INTERVAL,
    RECOVERY_NAMES,
    RECOVERY_OFF,
    RECOVERY_ORIGINAL,
    WARPSPEED,
    WARPSPEED_PRESETS,
    check_settings,
    gpu_budget_mib,
)
from studio_config import PRESETS, PROJECTS
from ui import (
    BLUE,
    GREEN,
    ORANGE,
    VIOLET,
    Elide,
    Section,
    WrappedText,
    button,
    combo,
    label,
    number,
    pair,
    tool,
    vbox,
)


class SetupPanel(QWidget):
    """Collect a scan request. The worker validates the resulting job independently."""

    choose = Signal(str)
    updated = Signal()
    previewChanged = Signal(float)

    def __init__(self):
        super().__init__()
        self.source = None
        self.destination = PROJECTS
        self.loading = True
        self.stack = vbox(self, 5, (5, 5, 5, 5))
        self.stack.setAlignment(Qt.AlignTop)
        self._build_source()
        self._build_camera()
        self._build_training()
        self._build_destination()
        self.change_engine()
        self.set_source(None)
        self.loading = False
        self.stack.addStretch(1)

    def _build_source(self):
        """Keep video timing and ordered-photo controls on one source panel."""
        section = self.inputs = Section("Source", "video", BLUE)
        self.stack.addWidget(section)
        self.select = button(
            "Video or photos",
            lambda: self.choose.emit("import"),
            "video",
            tip="Select one video or at least 12 overlapping photos.",
        )
        self.folder = button(
            "Folder",
            lambda: self.choose.emit("folder"),
            "folder",
            tip="Select a folder of ordered photos.",
        )
        section.add(pair(self.select, self.folder))
        self.importColmap = section.add(
            button(
                "Import COLMAP solve…",
                lambda: self.choose.emit("colmap"),
                "camera",
                "Flat",
                tip="Load a COLMAP or RealityScan export with fixed camera poses. Ctrl + Shift + M",
            )
        )
        self.reuse = section.add(
            button(
                "Use saved cameras…",
                lambda: self.choose.emit("reuse"),
                "history",
                "Flat",
                tip="Choose a .warp project from a previous scan. Reuse its verified cameras and images in a new project.",
            )
        )
        self.file = Elide("No source selected", "Info")
        self.clear = tool(
            "close",
            "Remove the current input",
            lambda: self.choose.emit("clear"),
            size=22,
            pixels=14,
        )
        self.fileRow = section.add(pair(self.file, self.clear))
        self.description = section.note("Drop a video or photo folder into the viewport to start.")
        self.title = QLineEdit()
        self.title.setPlaceholderText("Scene name")
        self.title.setMaxLength(48)
        self.titleRow = section.field("Scene", self.title)
        self.panorama = section.add(QCheckBox("Stitched 360° video   ·   Beta"))
        self.panorama.setToolTip(
            "Use a complete equirectangular 2:1 recording. Leave unchecked for an ordinary flat video."
        )
        self.panorama.toggled.connect(self._projection_changed)
        self.hideOperator = section.add(QCheckBox("Exclude camera operator and pole"))
        self.hideOperator.setToolTip(
            "Ignore likely camera-side foreground in tracking and training. The original pictures stay intact."
        )
        self.hideOperator.setChecked(True)
        self._prior_engine = None
        self.start = number(0, 100000, 0, 0.5, " s", 2)
        self.end = number(0, 100000, 1, 0.5, " s", 2)
        self.trimRow = section.field(
            "Start / end",
            pair(self.start, self.end),
            "Elapsed seconds in the source video. The end is exclusive.",
        )
        self.start.editingFinished.connect(lambda: self.previewChanged.emit(self.start.value()))
        self.frames = number(12, 2000, 120, 1)
        self.frameRow = section.field(
            "Views", self.frames, "Uniform samples in the selected time interval or photo list."
        )
        self.side = combo(
            [(f"{n:,} px", n) for n in (640, 960, 1280, 1600, 1920, 2048, 2560, 3200, 3840, 4096)]
        )
        self.side.setCurrentIndex(4)
        self.side.currentIndexChanged.connect(self.side_changed)
        self.sizeRow = section.field(
            "Long edge",
            self.side,
            "Images are downscaled to this size if larger. Smaller images keep their original dimensions.",
        )
        self.colmapPhotos = section.add(
            button(
                "Change photo folder…", lambda: self.choose.emit("colmap_photos"), "folder", "Flat"
            )
        )
        self.seedLimit = number(0, 2_000_000, 0, 10000)
        self.seedLimit.setSpecialValueText("Splat limit")
        self.seedLimit.setGroupSeparatorShown(True)
        self.seedLimitRow = section.field(
            "Seed limit",
            self.seedLimit,
            "Use at most this many imported points. Zero uses the training cap. "
            "Larger clouds are sampled deterministically before training.",
        )
        self.rebuildSeed = QCheckBox("Build seed from photos")
        self.rebuildSeed.setToolTip(
            "Match the photos and triangulate a new seed. Imported poses and lenses stay fixed."
        )
        section.add(self.rebuildSeed)
        self.colmapInfo = section.note()
        self.detail = section.note()
        self.adaptive = QCheckBox("Use extra frames for motion")
        self.adaptive.setChecked(True)
        self.adaptive.setToolTip(
            "Use intermediate video frames for camera recovery through fast motion. These extra observations stay out of training."
        )
        section.add(self.adaptive)
        self.checkPaths = button(
            "Review input order", lambda: self.choose.emit("order"), "list", "Flat"
        )
        section.add(self.checkPaths)

    def _build_camera(self):
        """Offer automatic, pixel and field-of-view calibration at the staged resolution."""
        section = self.lens = Section("Camera", "camera", GREEN)
        self.stack.addWidget(section)
        self.lens_mode = combo(
            [("Auto from matches", "auto"), ("Focal pixels", "manual"), ("Horizontal FOV", "fov")]
        )
        self.lensRow = section.field("Lens", self.lens_mode)
        self.lens_mode.currentIndexChanged.connect(self.modify)
        self.fx = number(1, 100000, 1650.0, 0.5, "", 2)
        self.fy = number(1, 100000, 1650.0, 0.5, "", 2)
        self.tied = QCheckBox("Same focal length on both axes")
        self.tied.setChecked(True)
        self.tied.toggled.connect(self.modify)
        self.fx.valueChanged.connect(self.adjust_fy)
        self.fxRow = section.field(
            "Focal X",
            self.fx,
            "Pixels at the staged image resolution, after rotation and resizing.",
        )
        self.fyRow = section.field("Focal Y", self.fy)
        section.add(self.tied)
        self.fov = number(2, 165, 54.0, 0.5, "°", 2)
        self.fov.valueChanged.connect(self.modify)
        self.fovRow = section.field(
            "Field of view", self.fov, "Horizontal field of view after rotation."
        )
        self.centered = QCheckBox("Center the principal point")
        self.centered.setChecked(True)
        self.centered.toggled.connect(self.modify)
        section.add(self.centered)
        self.px = number(0, 100000, 540, 0.5, "", 2)
        self.py = number(0, 100000, 960, 0.5, "", 2)
        self.principalRow = section.field(
            "Center X / Y",
            pair(self.px, self.py),
            "Measured in staged pixels. The top-left pixel center is (0.5, 0.5).",
        )
        self.lensInfo = section.note()
        self.strict = QCheckBox("Require every training view")
        self.strict.setToolTip(
            "Stop if any distinct requested training image is unplaced. Otherwise allow small, reported gaps only after geometry checks."
        )
        section.add(self.strict)
        self.strictInfo = section.note(
            "Small gaps are reported. At least 90% of the views must pass geometry checks."
        )
        self.strict.toggled.connect(self.modify)

    def _build_training(self):
        """Keep engine-specific settings and preset changes connected to the same job request."""
        section = self.training = Section("Training", "train", ORANGE)
        # Build this section after camera controls exist but display it immediately under Source.
        self.stack.insertWidget(1, section)
        self.trainer = combo([("Warpspeed  ·  CUDA", WARPSPEED), ("Brush  ·  0.3.0", BRUSH_ENGINE)])
        self.trainer.setAccessibleName("Training engine")
        section.field("Engine", self.trainer, "Choose the trainer. Both use the same camera solve.")
        self.profile = combo([])
        self.profile.setAccessibleName("Training profile")
        section.field(
            "Quality", self.profile, "Choose a preset, Auto Train or an exact Custom run."
        )
        self.steps = number(50, 100000, 6000, 250)
        self.steps.setGroupSeparatorShown(True)
        self.stepsRow = section.field(
            "Steps",
            self.steps,
            "Number of updates to fit the splat. Warpspeed applies a final color pass from step 4,000.",
        )
        self.cap = number(50000, MAX_POINTS, 600000, 50000)
        self.cap.setGroupSeparatorShown(True)
        section.field(
            "Splat limit", self.cap, "Maximum model size, including any estimated background."
        )
        # Independent from Auto Train. This checkbox must never change a step
        # count, a preset selection or what Brush receives.
        self.autoSplat = QCheckBox("Auto Splat")
        self.autoSplat.setAccessibleName("Auto Splat")
        self.autoSplat.setChecked(True)
        self.autoSplatRow = section.field(
            "",
            self.autoSplat,
            "Check which splats carry visible detail. Reuse weak slots, protect surface coverage "
            "and refine color on saves from step 4,000. Leave off for the original Warpspeed settings.",
        )
        from spatial_policy import MODE_NAMES

        self.spatial = combo([(label, k) for k, label in MODE_NAMES.items()])
        self.spatial.setAccessibleName("Spatial tiles")
        self.spatialRow = section.field(
            "Spatial tiles",
            self.spatial,
            "Automatic skips groups outside each camera on wider scans. Always tile enables this even on small scenes. "
            "Off checks every splat. Above two million, use Automatic or Always tile.",
        )
        self.recovery = combo([(text, key) for key, text in RECOVERY_NAMES.items()])
        self.recovery.setAccessibleName("Surface recovery")
        self.recoveryRow = section.field(
            "Recovery",
            self.recovery,
            "Bounded limits extra depth pressure around overlapping surfaces. Original depth keeps the usual depth weight. Off uses the prior Auto Splat schedule.",
        )
        self.protectSurfaces = QCheckBox("Protect thin surfaces")
        self.protectSurfaces.setAccessibleName("Protect thin surfaces")
        self.protectSurfaces.setChecked(True)
        self.protectionRow = section.field(
            "",
            self.protectSurfaces,
            "From step 4,000, strengthen thin material at export if several cameras see it and measured depths agree. "
            "This keeps splat positions and sizes fixed. Turn it off to preserve intentional transparency.",
        )
        self.resolution = combo(
            [(f"{n:,} px", n) for n in (640, 960, 1280, 1600, 1920, 2048, 2560, 3200, 3840, 4096)]
        )
        self.resRow = section.field(
            "Max size",
            self.resolution,
            "Maximum long edge during training. A lower value reduces memory requirements.",
        )
        self.degree = combo(
            [
                ("0   ·   Base color", 0),
                ("1   ·   Linear", 1),
                ("2   ·   Quadratic", 2),
                ("3   ·   Full", 3),
            ]
        )
        self.degreeRow = section.field(
            "SH degree",
            self.degree,
            "Degree of view-dependent color. Higher degrees use more memory.",
        )
        self.saveMode = combo([("Final only", True), ("Checkpoints", False)])
        self.saveMode.setAccessibleName("Save mode")
        self.saveRow = section.field(
            "Save mode",
            self.saveMode,
            "Final only skips intermediate saves and color passes. Checkpoints allow previews and preserve progress.",
        )
        self.interval = number(50, 10000, 500, 50, " steps")
        self.intervalRow = section.field(
            "Save every", self.interval, "The final step is always saved."
        )
        self.balance = QCheckBox("Balance exposure  ·  experimental")
        self.balance.setToolTip(
            "Neutralize brightness changes using shared landmarks. Training colors may differ from the source. Makes a new training copy and leaves input frames intact."
        )
        self.balance.toggled.connect(self.modify)
        section.add(self.balance)
        self.balanceInfo = section.note(
            "Uses more disk space. Can change the look of bright or dark views. The original input stays intact."
        )
        self.keep = QCheckBox("Keep every checkpoint")
        self.keep.setToolTip("Off keeps the two most recent completed saves.")
        self.keep.toggled.connect(self.refresh_storage)
        section.add(self.keep)
        self.trainingNote = section.add(WrappedText())
        self.budget = section.add(WrappedText())
        self.trainingIssue = section.add(label("", "Warning", wrap=True))
        self._profiles = {}
        # Remember the two editable Warpspeed modes separately. A user's
        # Auto ceiling should never become the length of a Custom run by accident.
        self._editable_profiles = {}
        self._was_automatic = False
        self._engine = None
        self.trainer.currentIndexChanged.connect(self.change_engine)
        self.saveMode.currentIndexChanged.connect(self.refresh_storage)
        self.autoSplat.toggled.connect(self.refresh_storage)
        self.protectSurfaces.toggled.connect(self.refresh_storage)
        self.spatial.currentIndexChanged.connect(self.refresh_storage)
        self.recovery.currentIndexChanged.connect(self.refresh_storage)
        self.frames.valueChanged.connect(self.refresh_storage)
        self.hideOperator.toggled.connect(self.refresh_storage)
        self.seedLimit.valueChanged.connect(self.refresh_storage)
        self.rebuildSeed.toggled.connect(self.refresh_storage)
        self.profile.currentTextChanged.connect(self.set_preset)
        for item in (self.steps, self.cap, self.interval):
            item.valueChanged.connect(self.adjust)
        for item in (self.degree, self.resolution):
            item.currentIndexChanged.connect(self.adjust)

    def _build_destination(self):
        section = self.output = Section("Project files", "folder", VIOLET)
        self.stack.addWidget(section)
        self.out = Elide(str(self.destination), "Field")
        section.add(pair(self.out, tool("folder", "Change output folder", self.choose_output)))
        section.note(
            "Each run creates a new folder with its scene, cameras, training input and logs."
        )

    def change_engine(self, *args):
        """Remember each trainer’s editable settings and restore them without firing presets.

        Qt emits value changes while controls are populated. Signal blockers
        prevent a switch from overwriting either saved profile as Custom.
        """
        current = self.trainer.currentData()
        if current == self._engine:
            return
        if self._engine is not None:
            self._profiles[self._engine] = (
                self.profile.currentText(),
                self.steps.value(),
                self.cap.value(),
                self.interval.value(),
                self.resolution.currentData(),
                self.degree.currentData(),
                self.keep.isChecked(),
            )
        self._engine = current
        is_warpspeed = current == WARPSPEED
        self.presets = WARPSPEED_PRESETS if is_warpspeed else PRESETS
        default = self.presets["Balanced"]
        name, steps, cap, interval, resolution, degree, keep = self._profiles.get(
            current,
            (
                "Balanced",
                default["steps"],
                default["cap"],
                default["interval"],
                default["resolution"],
                default["degree"],
                False,
            ),
        )
        with (
            QSignalBlocker(self.profile),
            QSignalBlocker(self.steps),
            QSignalBlocker(self.cap),
            QSignalBlocker(self.interval),
            QSignalBlocker(self.resolution),
            QSignalBlocker(self.degree),
            QSignalBlocker(self.keep),
        ):
            self.profile.clear()
            self.profile.addItems([*self.presets, "Custom"])
            self.profile.setCurrentText(name)
            self.steps.setRange(1 if is_warpspeed else 50, MAX_STEPS if is_warpspeed else 100000)
            self.steps.setSingleStep(500 if is_warpspeed else 250)
            self.steps.setValue(steps)
            self.cap.setMaximum(MAX_POINTS if is_warpspeed else 2000000)
            self.cap.setValue(cap)
            self.interval.setRange(
                MIN_SAVE_INTERVAL if is_warpspeed else 50, MAX_STEPS if is_warpspeed else 10000
            )
            self.interval.setSingleStep(500 if is_warpspeed else 50)
            self.interval.setValue(interval)
            self.resolution.setCurrentIndex(self.resolution.findData(resolution))
            self.degree.setCurrentIndex(self.degree.findData(degree))
            self.keep.setChecked(keep)
        self.resRow.setVisible(not is_warpspeed)
        self.degreeRow.setVisible(not is_warpspeed)
        self.saveRow.setVisible(is_warpspeed)
        self.autoSplatRow.setVisible(is_warpspeed)
        self.spatialRow.setVisible(is_warpspeed)
        self.protectionRow.setVisible(is_warpspeed)
        self.recoveryRow.setVisible(is_warpspeed)
        self.refresh_storage()
        self.updated.emit()

    def set_destination(self, path):
        self.destination = Path(path).resolve()
        self.out.setText(str(self.destination))
        self.updated.emit()

    def choose_output(self):
        path = QFileDialog.getExistingDirectory(
            self,
            "Choose where to save new projects",
            str(self.destination if self.destination.exists() else self.destination.parent),
        )
        if path:
            self.set_destination(path)

    def adjust(self, *args):
        if self.loading:
            return
        # Editing the ceiling, splat count or save interval must leave
        # Auto Train active. Editing a fixed preset means Custom.
        if self.profile.currentText() != AUTO_TRAIN:
            with QSignalBlocker(self.profile):
                self.profile.setCurrentText("Custom")
        if self._engine == WARPSPEED:
            self._editable_profiles[self.profile.currentText()] = dict(
                steps=self.steps.value(),
                cap=self.cap.value(),
                interval=self.interval.value(),
                degree=3,
                resolution=1920,
            )
        self.refresh_storage()

    def set_preset(self, name):
        """Apply the selected profile as a unit and refresh the storage estimate once."""
        preset = self.presets.get(name)
        if self._engine == WARPSPEED and name in self._editable_profiles:
            preset = self._editable_profiles[name]
        elif self._engine == WARPSPEED and name == "Custom" and self._was_automatic:
            preset = self.presets["Balanced"]
        if name == "Custom" or preset:
            with QSignalBlocker(self.profile):
                self.profile.setCurrentText(name)
        if preset:
            for control, field in (
                (self.steps, "steps"),
                (self.cap, "cap"),
                (self.interval, "interval"),
            ):
                with QSignalBlocker(control):
                    control.setValue(preset[field])
            for control, field in ((self.resolution, "resolution"), (self.degree, "degree")):
                with QSignalBlocker(control):
                    control.setCurrentIndex(control.findData(preset[field]))
        self.refresh_storage()

    def _memory_note(self, shape, count, *, masked=False):
        """Estimate full allocation. Only the trainer knows actual free VRAM and seed size."""
        from spatial_policy import LEGACY_LIMIT, MIN_SAVINGS, choose

        cap = self.cap.value()
        if self._engine == WARPSPEED and self.autoSplat.isChecked():
            mode = self.spatial.currentData()
            if mode == "force" or (mode == "auto" and cap > LEGACY_LIMIT):
                # Ask the training policy for a full-cap spatial allocation.
                # Passing force here only estimates the budget. It never changes a job.
                options = choose(
                    None,
                    shape,
                    count,
                    cap,
                    cap,
                    self.steps.value(),
                    requested="force",
                    checkpoint=not bool(self.saveMode.currentData()),
                    masked=masked,
                )
                amount = options["estimated_bytes"] / 1024**3
                return f"Spatial VRAM estimate at limit   ·   {amount:.1f} GiB"
            if mode == "auto" and cap >= MIN_SAVINGS and self.steps.value() > 1250:
                return "Warp checks VRAM after verifying the cameras."
        mib = gpu_budget_mib(shape, count, cap, masked=masked)
        return f"Estimated free VRAM needed   ·   {mib / 1024:.1f} GiB"

    def _protect_on_export(self):
        """Only saves with an appearance pass have the per-camera visibility data."""
        return (
            self.autoSplat.isChecked()
            and self.protectSurfaces.isChecked()
            and self.steps.value() >= 4000
        )

    def _colmap_summary(self):
        """Explain exactly which images and seed will be used before committing a job."""
        source = self.source
        count = self.frames.value()
        total = len(source.paths)
        width, height = source.size(self.side.currentData(), count)
        limit = self.seedLimit.value() or min(2_000_000, self.cap.value())
        text = f"{count:,} / {total:,} fixed poses   ·   {width:,} × {height:,} px"
        if count != total:
            text += "\nViews sampled evenly in image ID order."
        if self._engine == WARPSPEED:
            text += "\n" + self._memory_note((height, width), count)
        self.detail.setText(text)
        if self.rebuildSeed.isChecked():
            prefix = "No sparse points supplied. " if not source.meta["has_points"] else ""
            note = prefix + "Match photographs once to build new points. Camera poses stay fixed."
        elif source.meta["has_observations"]:
            note = "Use imported points and verify measured observations. Skip camera solving."
        else:
            note = "No measured tracks. Use the supplied 3D points and colors without depth constraints."
        self.colmapInfo.setText(note + f" Keep up to {limit:,} seed points.")

    def refresh_storage(self, *args):
        """Show the checkpoint disk estimate and flag incompatible settings before launch."""
        if not hasattr(self, "budget") or self._engine is None:
            return
        is_warpspeed = self._engine == WARPSPEED
        automatic = is_warpspeed and self.profile.currentText() == AUTO_TRAIN
        self._was_automatic = automatic
        step_label = "Max steps" if automatic else "Steps"
        title = self.stepsRow.layout().itemAt(0).widget()
        title.setText(step_label)
        self.steps.setAccessibleName(step_label)
        tip = (
            "Auto Train can finish early when improvement slows. Set the maximum here."
            if automatic
            else "Number of training updates. Type an exact value to use Custom."
        )
        title.setToolTip(tip)
        self.steps.setToolTip(tip)
        final_only = is_warpspeed and self.saveMode.currentData()
        self.intervalRow.setVisible(not final_only)
        self.keep.setVisible(not final_only)
        self.trainingNote.setVisible(is_warpspeed)
        # Disabling tiling must not silently shrink a large requested fit.
        # Keep an existing over-limit value visible until the user changes it.
        expanded = (
            is_warpspeed and self.autoSplat.isChecked() and self.spatial.currentData() != "off"
        )
        ceiling = MAX_POINTS if expanded else 2_000_000
        if self.cap.maximum() != ceiling and self.cap.value() <= ceiling:
            self.cap.setMaximum(ceiling)
        self.spatialRow.setEnabled(is_warpspeed and self.autoSplat.isChecked())
        self.recoveryRow.setEnabled(is_warpspeed and self.autoSplat.isChecked())
        self.protectionRow.setEnabled(
            is_warpspeed and self.autoSplat.isChecked() and self.steps.value() >= 4000
        )
        self.trainingIssue.hide()
        if self.source and self.source.kind == "colmap" and not self.loading:
            self._colmap_summary()
        if self._is_panorama() and not self.loading:
            self._panorama_summary()
        if is_warpspeed:
            try:
                count = self.validate_warpspeed()
            except ValueError as e:
                count = None
                self.trainingIssue.setText(str(e))
                self.trainingIssue.show()
            self.trainingNote.setText(self._length_note(count, final_only))
        # A Gaussian PLY stores eleven geometry/opacity floats plus three floats per SH basis.
        megabytes = 4 * (11 + 3 * (self.degree.currentData() + 1) ** 2) * self.cap.value() / 1e6
        checkpoints = 1 if final_only else math.ceil(self.steps.value() / self.interval.value())
        retain = checkpoints if self.keep.isChecked() else min(2, checkpoints)
        estimate = (
            f"{retain * megabytes:.0f} MB"
            if retain * megabytes < 1000
            else f"{retain * megabytes / 1000:.1f} GB"
        )
        self.budget.setText(
            f"Up to about {estimate} for {retain:,} saved PLY file{'s' if retain != 1 else ''} at the splat limit. Input and working files need extra space."
        )

    def _length_note(self, count, final_only):
        """Keep the chosen limit, stopping rule and photo coverage visible together."""
        mode = self.profile.currentText()
        steps = self.steps.value()
        if mode == AUTO_TRAIN:
            if steps <= earliest_stop(count or 0):
                note = "This limit is too short for an early stop. Warp will run to Max steps."
            else:
                note = "Checks progress every 500 steps. Stops when gains slow or at Max steps."
        elif mode == "Custom":
            note = f"Runs exactly {steps:,} {'step' if steps == 1 else 'steps'}. Auto Train is off."
        else:
            note = "Full color (SH 3). Edit Steps for Custom."
        note += (
            " Color refinement from 4,000."
            if steps >= 4000
            else " No color pass below 4,000 steps."
        )
        if count and steps < count:
            note += "\nShorter than one pass. Some cameras will not train."
        elif count and mode in ("Custom", AUTO_TRAIN):
            lead = "Up to about " if mode == AUTO_TRAIN else "About "
            passes = steps / count
            unit = "pass" if round(passes, 1) == 1.0 else "passes"
            note += f"\n{lead}{passes:,.1f} {unit} over {count:,} views."
        note += (
            "\nFinal only skips previews and checkpoints."
            if final_only
            else "\nSaved checkpoints appear in the viewport."
        )
        if self.autoSplat.isChecked():
            from warpspeed.allocation import LAST_GROWTH_STEP, Allocation

            enough = steps >= LAST_GROWTH_STEP and (
                Allocation(count or 1, self.cap.value()).can_adjust(steps)
            )
            note += (
                "\nAuto Splat adapts placement and refines detail."
                if enough
                else "\nStandard growth. Auto Splat can still refine detail."
            )
            if self.spatial.currentData() == "auto":
                note += "\nAutomatic tiling uses the camera overlap."
            elif self.spatial.currentData() == "force":
                note += "\nAlways tile can slow small scans."
            if self.recovery.currentData() != RECOVERY_OFF:
                from warpspeed.schedule import MIN_CHECK_VIEWS, removal_window

                horizon = min(steps, earliest_stop(count or 0)) if mode == AUTO_TRAIN else steps
                if count and count < MIN_CHECK_VIEWS:
                    note += "\nToo few views for a separate surface check."
                elif (
                    not count
                    or removal_window(count, horizon, adaptive=False, reached_cap=False) is None
                ):
                    note += "\nRecovery needs a full pass after removal."
                elif (
                    self.source
                    and self.source.kind == "colmap"
                    and not self.rebuildSeed.isChecked()
                    and not self.source.meta.get("has_observations")
                ):
                    note += "\nRecovery needs measured feature tracks."
                elif self.recovery.currentData() == RECOVERY_ORIGINAL:
                    note += "\nKeep the original depth weight for fine edges."
                else:
                    note += "\nProtect coverage after a verified group removal."
        return note

    def _is_panorama(self):
        return bool(self.source and self.source.kind == "video" and self.panorama.isChecked())

    def _panorama_summary(self):
        from panorama.capture import face_size

        side = face_size(self.source.meta["width"], self.side.currentData())
        views = 6 * self.frames.value()
        memory = self._memory_note((side, side), views, masked=self.hideOperator.isChecked())
        self.detail.setText(
            f"{views:,} views   ·   {side:,} × {side:,} px per face\n"
            f"{memory}\n"
            "Use a stitched, level panorama with a moving camera. Six directions share each position."
        )

    def _projection_changed(self, *args):
        """Keep the source count in panorama positions. Do not count face crops as motion."""
        if self.loading:
            return
        if self.source and self.source.kind == "video":
            m = self.source.meta
            active = self._is_panorama()
            maximum = 500 if active else 2000
            with QSignalBlocker(self.frames):
                self.frames.setMaximum(maximum)
                self.frames.setValue(video_views(m, active))
        self.modify()

    def _panorama_engine(self, active):
        if active and self._prior_engine is None:
            self._prior_engine = self.trainer.currentData()
            self.trainer.setCurrentIndex(self.trainer.findData(WARPSPEED))
        elif not active and self._prior_engine is not None:
            restore = self._prior_engine
            self._prior_engine = None
            self.trainer.setCurrentIndex(self.trainer.findData(restore))
        self.trainer.setEnabled(not active)
        self.trainer.setToolTip(
            "Stitched 360° input uses Warpspeed." if active else "Choose the trainer."
        )

    def validate_warpspeed(self):
        """Make the same checks as the worker using only data available before the solve."""
        if self._engine != WARPSPEED:
            return
        source = self.source
        view_count = shape = points = None
        if source:
            if source.kind == "reuse":
                view_count = len(source.paths)
                shape = [source.meta["height"], source.meta["width"]]
                points = source.meta["points"]
            elif self._is_panorama():
                from panorama.capture import face_size

                face = face_size(source.meta["width"], self.side.currentData())
                shape = [face, face]
                view_count = 6 * self.frames.value()
            elif source.kind == "colmap":
                view_count = self.frames.value()
                shape = source.size(self.side.currentData(), view_count)[::-1]
            else:
                shape = source.size(self.side.currentData())[::-1]
                view_count = self.frames.value()
        check_settings(
            dict(
                trainer=WARPSPEED,
                profile=self.profile.currentText(),
                kind=source.kind if source else None,
                imported_colmap=bool(source and source.meta.get("colmap")),
                panorama=self._is_panorama() or bool(source and source.meta.get("panorama")),
                steps=self.steps.value(),
                cap=self.cap.value(),
                auto_splat=self.autoSplat.isChecked(),
                spatial_mode=self.spatial.currentData() if self.autoSplat.isChecked() else "off",
                protect_surfaces=self._protect_on_export(),
                surface_recovery=self.recovery.currentData()
                if self.autoSplat.isChecked()
                else RECOVERY_OFF,
                degree=3,
                interval=self.interval.value(),
                final_only=self.saveMode.currentData(),
            ),
            shape,
            view_count,
            points,
        )
        return view_count

    def set_source(self, source):
        """Reset ranges, trim and lens defaults whenever the input changes."""
        self.loading = True
        self.source = source
        eligible = bool(
            source and source.kind == "video" and source.meta["width"] == 2 * source.meta["height"]
        )
        self.panorama.setVisible(eligible)
        self.panorama.setChecked(bool(eligible and source.meta.get("spherical")))
        self.hideOperator.setChecked(True)
        self.tied.setChecked(True)
        self.centered.setChecked(True)
        self.lens_mode.setCurrentIndex(0)
        self.side.setCurrentIndex(self.side.findData(1920))
        self.fileRow.setVisible(bool(source))
        self.titleRow.setVisible(bool(source))
        self.seedLimit.setValue(0)
        self.rebuildSeed.setChecked(False)
        if source:
            self.file.setText(source.title)
            self.title.setText(source.name)
            m = source.meta
            size = f"{m['width']:,} × {m['height']:,}"
            if source.kind == "reuse":
                self.description.setText(
                    f"Saved solve   ·   {len(source.paths):,} views   ·   {size}"
                )
            elif source.kind == "colmap":
                self.frames.setMaximum(min(MAX_COLMAP_VIEWS, len(source.paths)))
                self.frames.setValue(self.frames.maximum())
                self.rebuildSeed.setChecked(not m["has_points"])
                self.rebuildSeed.setEnabled(m["has_points"])
                self.colmapPhotos.setToolTip(m["photo_root"])
                models = ", ".join(m["models"])
                units = "lens" if m["calibration_count"] == 1 else "lenses"
                self.description.setText(
                    f"{len(source.paths):,} registered images   ·   {m['calibration_count']:,} {units}\n{models}"
                )
            elif source.kind == "video":
                self.frames.setMaximum(2000)
                self.start.setMaximum(m["duration"])
                self.start.setValue(0)
                self.end.setMaximum(math.ceil(m["duration"] * 100) / 100)
                self.end.setValue(self.end.maximum())
                self.frames.setValue(video_views(m))
                self.description.setText(
                    f"{size}   ·   {m['duration']:.1f} s   ·   {m['fps']:.2f} fps   ·   {m['codec'].upper()}"
                )
            else:
                self.frames.setMaximum(min(3000, len(source.paths)))
                self.frames.setValue(min(3000, len(source.paths)))
                self.description.setText(
                    f"{size}   ·   {len(source.paths):,} photos   ·   Natural order"
                )
        else:
            self.file.setText("No source selected")
            self.title.clear()
            self.description.setText("For best results, use one fixed lens and overlapping views.")
        self.loading = False
        if self._is_panorama():
            self._projection_changed()
        self.side_changed()
        self.updated.emit()

    def estimate(self):
        """Return a starting focal length in the displayed image’s pixel units."""
        if not self.source:
            return 0.0
        w, h = self.source.size(self.side.currentData())
        if self.lens_mode.currentData() == "fov":
            return w * 0.5 / math.tan(math.radians(self.fov.value()) * 0.5)
        focal = self.source.meta.get("focal_px")
        return focal * w / self.source.meta["width"] if focal else 1.2 * max(w, h)

    def side_changed(self, *args):
        if self.loading:
            return
        if self.source:
            w, h = self.source.size(self.side.currentData())
            value = self.estimate()
            self.fx.setValue(value)
            self.fy.setValue(value)
            self.px.setValue(w * 0.5)
            self.py.setValue(h * 0.5)
            with QSignalBlocker(self.fov):
                self.fov.setValue(math.degrees(math.atan(0.5 * w / value)) * 2)
        self.modify()

    def adjust_fy(self):
        if self.tied.isChecked():
            self.fy.setValue(self.fx.value())

    def modify(self, *args):
        """Keep source-specific controls hidden until they can influence a job."""
        if self.loading:
            return
        source = self.source
        self.refresh_storage()
        reused = bool(source and source.kind == "reuse")
        imported = bool(source and source.kind == "colmap")
        spherical = self._is_panorama()
        self._panorama_engine(spherical or bool(reused and source.meta.get("panorama")))
        self.hideOperator.setVisible(spherical)
        self.frameRow.layout().itemAt(0).widget().setText("Positions" if spherical else "Views")
        self.frames.setToolTip(
            "Capture times, each with six synchronized views."
            if spherical
            else "Uniformly spaced training views."
        )
        self.sizeRow.layout().itemAt(0).widget().setText("Face limit" if spherical else "Long edge")
        self.side.setToolTip(
            "Maximum pixels per perspective face. Actual size depends on panorama resolution and is capped at 1,920."
            if spherical
            else "Limit the longest edge of a training image."
        )
        custom = source is not None and not (reused or imported or spherical)
        self.trimRow.setVisible(bool(spherical or (custom and source.kind == "video")))
        self.adaptive.setVisible(bool(custom and source.kind == "video"))
        self.balance.setVisible(bool(custom and source.kind == "video"))
        self.balanceInfo.setVisible(
            bool(custom and source.kind == "video" and self.balance.isChecked())
        )
        self.strict.setVisible(custom)
        self.strictInfo.setVisible(custom and not self.strict.isChecked())
        self.frameRow.setVisible(custom or imported or spherical)
        self.sizeRow.setVisible(custom or imported or spherical)
        for control in (self.colmapPhotos, self.rebuildSeed, self.seedLimitRow, self.colmapInfo):
            control.setVisible(imported)
        self.checkPaths.setText("Review selected views" if imported else "Review input order")
        self.checkPaths.setVisible(bool(source and source.kind in ("photos", "colmap")))
        self.lens.setVisible(source is not None and not (reused or imported or spherical))
        self.detail.setVisible(bool(source))
        self.lensRow.setVisible(custom)
        if source is None:
            return
        if spherical:
            self._panorama_summary()
            self.updated.emit()
            return
        if imported:
            self.updated.emit()
            return
        if reused:
            self.detail.setText(
                f"{source.meta['points']:,} seed points. Cameras and photos are copied to a new project."
            )
            self.updated.emit()
            return
        w, h = source.size(self.side.currentData())
        self.detail.setText(f"Staged resolution    {w:,} × {h:,} px")
        manual = custom and self.lens_mode.currentData() == "manual"
        by_angle = custom and self.lens_mode.currentData() == "fov"
        self.fxRow.setVisible(manual)
        self.tied.setVisible(manual)
        self.fyRow.setVisible(manual and not self.tied.isChecked())
        self.fovRow.setVisible(by_angle)
        self.centered.setVisible(custom)
        self.principalRow.setVisible(custom and not self.centered.isChecked())
        self.adjust_fy()
        if manual:
            self.lensInfo.setText("Enter focal lengths at the staged resolution shown above.")
        elif by_angle:
            f = w * 0.5 / math.tan(math.radians(self.fov.value()) * 0.5)
            self.lensInfo.setText(f"Fixed focal length   ·   {f:,.2f} px")
        elif source.kind == "video" and self.centered.isChecked():
            self.lensInfo.setText(
                "Estimate the lens from matches. Wide-angle or per-frame corrections can trim the outer edges."
            )
        elif source.meta.get("focal_px"):
            self.lensInfo.setText(
                "Calibrate from matching views. If the evidence is weak, use a consistent EXIF estimate or an approximate focal length."
            )
        else:
            self.lensInfo.setText(
                f"Calibrate from matching views. If those disagree, the fallback is {self.estimate():,.1f} px."
            )
        self.updated.emit()

    def job(self):
        """Snapshot the request into JSON-compatible values for create_job.

        A null focal length requests match-based calibration. A null principal
        point means the default centered lens, which permits guarded recovery.
        A supplied principal point stays locked, even at the image center.
        """
        source = self.source
        if not source:
            raise ValueError("Import a video or at least 12 overlapping photos.")
        # A keyboard shortcut can launch the job before a spin box loses
        # focus. Commit the visible number, never a stale previous value.
        if self._engine == WARPSPEED:
            controls = [self.steps, self.cap]
            if not self.saveMode.currentData():
                controls.append(self.interval)
            for control in controls:
                if not control.hasAcceptableInput():
                    raise ValueError("Enter a valid whole number in the training settings.")
                control.interpretText()
        lens = self.lens_mode.currentData()
        manual = lens == "manual"
        custom_center = not self.centered.isChecked()
        return build_job(
            source,
            name=self.title.text(),
            mode="panorama" if self._is_panorama() else "auto",
            side=self.side.currentData(),
            frames=self.frames.value(),
            start=self.start.value(),
            end=self.end.value(),
            fx=self.fx.value() if manual else None,
            fy=(self.fx.value() if self.tied.isChecked() else self.fy.value()) if manual else None,
            fov=self.fov.value() if lens == "fov" else None,
            principal=[self.px.value(), self.py.value()] if custom_center else None,
            seed_limit=self.seedLimit.value(),
            rebuild_seed=self.rebuildSeed.isChecked(),
            hide_operator=self.hideOperator.isChecked(),
            adaptive=self.adaptive.isChecked(),
            strict=self.strict.isChecked(),
            balance=self.balance.isChecked(),
            training=dict(
                trainer=self._engine,
                profile=self.profile.currentText(),
                steps=self.steps.value(),
                cap=self.cap.value(),
                degree=self.degree.currentData(),
                resolution=self.resolution.currentData(),
                interval=self.interval.value(),
                final_only=bool(self.saveMode.currentData()),
                keep_all=self.keep.isChecked(),
                auto_splat=self.autoSplat.isChecked(),
                spatial_mode=self.spatial.currentData(),
                surface_recovery=self.recovery.currentData(),
                protect_surfaces=self._protect_on_export(),
            ),
        )
