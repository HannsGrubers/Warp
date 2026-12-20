"""Scene tree, source contact view and the job monitor."""

from __future__ import annotations

import os
import time

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QProgressBar,
    QSizePolicy,
    QWidget,
)

from studio_config import elapsed
from ui import (
    BLUE,
    GREEN,
    MUTE,
    ORANGE,
    TEXT,
    Elide,
    button,
    glyph,
    hbox,
    icon,
    label,
    pair,
    slider,
    tool,
    vbox,
    widget,
)


class SourceView(QWidget):
    """Preview one photo or video position while coalescing requests from the scrubber."""

    request = Signal(float)

    def __init__(self):
        """Coalesce scrub requests so rapid mouse movement cannot queue an entire video."""
        super().__init__()
        self.source = None
        self.image = None
        self.ready = True
        self.generation = False
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(320, 220)
        box = vbox(self, 6, (20, 12, 20, 14))
        bar = hbox(space=8)
        self.badge = label("SOURCE", "Badge")
        bar.addWidget(self.badge)
        self.title = Elide("", "Field")
        bar.addWidget(self.title, 1)
        self.value = label("", "Muted")
        bar.addWidget(self.value)
        box.addLayout(bar)
        box.addStretch()
        self.note = label("", "Note", wrap=True)
        self.note.setAlignment(Qt.AlignCenter)
        box.addWidget(self.note)
        self.scrub = slider(0, 10000, 0)
        self.scrub.setObjectName("SourceSlider")
        self.scrub.valueChanged.connect(self.changed)
        self.scrub_delay = QTimer(self)
        self.scrub_delay.setSingleShot(True)
        self.scrub_delay.timeout.connect(self.submit)
        box.addWidget(self.scrub)
        self.pending = None

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), QColor("#22252a"))
            w, h = self.width(), self.height()
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            if self.image and not self.image.isNull():
                size = self.image.size().scaled(
                    QSize(max(1, w - 54), max(1, h - 117)), Qt.KeepAspectRatio
                )
                a, b = size.width(), size.height()
                dest = QRectF((w - a) * 0.5, (h - b) * 0.5 - 11, a, b)
                painter.fillRect(dest.adjusted(-2, -2, 2, 2), QColor("#131519"))
                painter.drawImage(dest, self.image)
        finally:
            painter.end()

    def set_source(self, src):
        self.source = src
        self.image = src.poster
        self.scrub.blockSignals(True)
        self.scrub.setValue(0)
        self.scrub.blockSignals(False)
        self.title.setText(src.title)
        self.update_label()
        self.note.setText(self._source_note())
        self.update()

    def update_label(self):
        """Return a time in seconds for a video or a discrete index for still images."""
        if not self.source:
            return 0.0
        source = self.source
        fraction = self.scrub.value() / 10000.0
        if source.kind == "video":
            duration = source.meta["duration"]
            position = min(max(0, duration - 1 / max(1, source.meta["fps"])), fraction * duration)
            text = f"{position:.2f}  /  {duration:.2f} s"
        else:
            position = round(fraction * (len(source.paths) - 1))
            text = f"{position + 1:,}  /  {len(source.paths):,}"
        self.value.setText(text)
        return position

    def changed(self, *args):
        self.pending = self.update_label()
        self.scrub_delay.start(165)

    def submit(self):
        """Keep a single preview read in flight and retain the most recent pending position."""
        if self.pending is not None and self.ready:
            position = self.pending
            self.pending = None
            self.ready = False
            self.request.emit(float(position))

    def done(self, image):
        """Ignore stale pixels if the user has already scrubbed to another position."""
        if image is not None and self.pending is None:
            self.image = image
            self.update()
        self.ready = True
        if self.pending is not None:
            self.submit()

    def _source_note(self):
        notes = {
            "reuse": "Saved cameras and images   ·   Choose an engine, then Generate splat.",
            "colmap": "COLMAP   ·   Original photo preview. Training uses fixed poses and calibrated images.",
        }
        return notes.get(
            self.source.kind if self.source else "",
            "Review the source and adjust the settings before generating your splat.",
        )

    def set_running(self, running):
        self.badge.setText("SOURCE" if not running else "RECONSTRUCTING")
        self.note.setText(
            "The 3D viewport will open at the first complete checkpoint."
            if running
            else self._source_note()
        )
        self.scrub.setEnabled(not running)


class Outliner(QFrame):
    """Mirror model and camera visibility independently of the active properties tab."""

    toggleModel = Signal()
    toggleTrack = Signal()
    select = Signal(str)

    def __init__(self):
        """Display the current scene, splat data and camera path as independently selectable items."""
        super().__init__()
        self.setObjectName("Outliner")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        layout = vbox(self, 0)
        header = widget("Bar", 35)
        row = hbox(header, 7, (10, 0, 7, 0))
        row.addWidget(glyph("collection", TEXT, 16))
        row.addWidget(label("Scene Collection", "SectionTitle"))
        row.addStretch()
        self.collapse = tool(
            "collapse", "Collapse Scene Collection", self.toggle, size=24, color=MUTE, pixels=16
        )
        row.addWidget(self.collapse)
        layout.addWidget(header)
        self.area = widget()
        area = vbox(self.area, 0, (0, 2, 0, 5))
        top = widget("SceneRow", 26)
        scene_row = hbox(top, 6, (10, 0, 8, 0))
        scene_row.addWidget(glyph("folder", ORANGE, 16))
        self.scene = Elide("Scene", "TreeTitle")
        scene_row.addWidget(self.scene, 1)
        area.addWidget(top)

        def item(title, ic, color, action, selected):
            bar = widget("SceneRow" if selected else "", 27)
            if selected:
                self.modelRow = bar
            row = hbox(bar, 6, (28, 0, 7, 0))
            row.addWidget(glyph(ic, color, 16))
            name = button(title, lambda: self.select.emit(action), kind="Flat")
            name.setFixedHeight(23)
            row.addWidget(name)
            row.addStretch()
            count = label("—", "Count")
            row.addWidget(count)
            eye = tool("eye", "Toggle " + title.lower(), size=23, pixels=16)
            row.addWidget(eye)
            area.addWidget(bar)
            return count, eye

        self.splats, self.modelEye = item("Gaussian splat", "points", ORANGE, "inspect", True)
        self.cams, self.camEye = item("Cameras", "camera", GREEN, "cameras", False)
        self.camEye.clicked.connect(self.toggleTrack)
        self.modelEye.clicked.connect(self.toggleModel)
        self.camEye.setToolTip("Show or hide the camera path in the viewport")
        layout.addWidget(self.area)
        self.set_scene(None)

    def toggle(self):
        shown = self.area.isHidden()
        self.area.setVisible(shown)
        self.collapse.setIcon(icon("collapse" if shown else "expand", MUTE))
        self.collapse.setToolTip(("Collapse" if shown else "Expand") + " Scene Collection")
        self.collapse.setAccessibleName(self.collapse.toolTip())
        self.updateGeometry()

    def set_scene(self, scene):
        self.scene.setText(scene.name if scene else "Scene")
        # A blank workspace has no active model to highlight.
        role = "SelRow" if scene else "SceneRow"
        if self.modelRow.objectName() != role:
            self.modelRow.setObjectName(role)
            self.modelRow.style().unpolish(self.modelRow)
            self.modelRow.style().polish(self.modelRow)
            self.modelRow.update()
        self.splats.setText(f"{scene.cloud.count:,}" if scene else "—")
        self.cams.setText(f"{len(scene.playback):,}" if scene and scene.cameras else "—")
        self.modelEye.setEnabled(bool(scene))
        self.camEye.setEnabled(bool(scene and scene.cameras))
        self.eyes(bool(scene), False)

    def eyes(self, model, path):
        self.modelEye.setIcon(icon("eye" if model else "noeye", TEXT if model else MUTE))
        self.camEye.setIcon(icon("eye" if path else "noeye", TEXT if path else MUTE))


class Activity(QFrame):
    """Present stage, wall time and progress for one generation."""

    def __init__(self):
        """Keep the run controls visible while the reconstruction worker owns the job."""
        super().__init__()
        self.setObjectName("Activity")
        layout = vbox(self, 6, (9, 8, 9, 8))
        row = hbox(space=6)
        row.addWidget(glyph("clock", BLUE))
        self.title = Elide("Generating", "Title")
        row.addWidget(self.title, 1)
        self.clock = label("00:00", "Info")
        row.addWidget(self.clock)
        layout.addLayout(row)
        self.detail = Elide("Starting", "Note")
        layout.addWidget(self.detail)
        self.progress = QProgressBar()
        self.progress.setFixedHeight(6)
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        self.stop = button("Cancel", ico="stop", kind="Danger")
        self.finish = button("Finish now", ico="check")
        self.finish.setToolTip("Stop training and open the latest complete checkpoint.")
        self.log = tool("list", "Show the reconstruction log")
        layout.addWidget(pair(self.stop, self.finish, self.log))
        self.ticker = QTimer(self)
        self.ticker.timeout.connect(self.tick)
        self.hide()

    def start(self):
        self.t0 = time.perf_counter()
        self.ticker.start(500)
        self.tick()
        self.finish.setEnabled(False)
        self.stop.setEnabled(True)
        self.progress.setRange(0, 0)
        self.progress.setToolTip("")
        self.detail.setText("Starting the local worker")
        self.title.setText("Preparing")
        self.show()

    def tick(self):
        self.clock.setText(elapsed(time.perf_counter() - self.t0))

    def end(self):
        self.ticker.stop()
        self.hide()

    def record(self, record):
        """Interpret the worker’s structured events without parsing the displayed labels."""
        kind = record["event"]
        stage = record.get("stage")
        if kind == "stage":
            self.title.setText(
                dict(
                    starting="Starting",
                    prepare="Preparing input",
                    cameras="Solving cameras",
                    seed="Building seed",
                    balance="Balancing exposure",
                    verify="Checking geometry",
                    fit="Fitting splats",
                    complete="Saved",
                    failed="Stopped",
                    cancelled="Cancelled",
                ).get(stage, stage)
            )
            self.progress.setRange(0, 0)
        if record.get("trainer") == "warpspeed":
            self.title.setText(
                "Warpspeed   ·   Auto Train"
                if record.get("automatic")
                else "Warpspeed   ·   Training"
            )
        if kind in ("progress", "checkpoint"):
            self.progress.setRange(0, record["total"])
            self.progress.setValue(record["value"])
            if record.get("automatic"):
                self.progress.setToolTip(
                    f"{record['value']:,} steps of at most {record['total']:,}"
                )
            else:
                self.progress.setToolTip("")
        if record.get("finalizing"):
            self.finish.setEnabled(False)
        elif kind == "checkpoint" and record["value"] < record["total"]:
            self.finish.setEnabled(True)
        if kind in ("stage", "progress", "detail", "verified", "checkpoint", "warning"):
            self.detail.setText(record["text"])


class LogWindow(QDialog):
    """Show the local activity log and the folder for the current run."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Warp   |   Activity log")
        self.resize(795, 515)
        layout = vbox(self, 8, (12, 12, 12, 12))
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumBlockCount(4000)
        layout.addWidget(self.text, 1)
        self.folder = None
        self.openBtn = button("Open run folder", self.open_folder, "folder")
        self.openBtn.setEnabled(False)
        row = hbox()
        row.addWidget(self.openBtn)
        row.addStretch()
        row.addWidget(button("Close", self.hide))
        layout.addLayout(row)

    def set_folder(self, path):
        self.folder = path
        self.openBtn.setEnabled(path is not None and path.is_dir())

    def open_folder(self):
        if self.folder and self.folder.is_dir():
            os.startfile(str(self.folder))

    def append(self, line):
        self.text.appendPlainText(line)


class OrderWindow(QDialog):
    """Preview the ordered photo list before the worker stages it."""

    def __init__(self, parent, files, indices=None, image_ids=None):
        super().__init__(parent)
        self.setWindowTitle(
            "COLMAP   |   Selected views" if indices is not None else "Photos   |   Capture order"
        )
        self.resize(600, 500)
        layout = vbox(self, 8, (12, 12, 12, 12))
        layout.addWidget(
            label(
                f"{len(indices):,} of {len(files):,} views in COLMAP image ID order. Hover for the full photo path."
                if indices is not None
                else "Photos are sorted by folder and filename, including numbers. Rename files before import to change this order.",
                "Note",
                wrap=True,
            )
        )
        listing = QListWidget()
        rows = indices if indices is not None else range(len(files))
        for number, index in enumerate(rows, 1):
            path = files[index]
            marker = f"ID {image_ids[index]}" if image_ids is not None else f"{number:04d}"
            entry = QListWidgetItem(f"{marker}    {path.name}")
            entry.setToolTip(str(path))
            listing.addItem(entry)
        layout.addWidget(listing, 1)
        layout.addWidget(button("Close", self.accept))
