"""Coordinate Warp’s desktop workspace on the Qt main thread.

Follow a scan from prepare_source → generate → job_record → job_finished →
model_request → finish_ui. Read tasks.py for the process boundary and worker.py
for the actual reconstruction. Only Qt callbacks touch widgets or the GL context.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np
from edit_session import EditSession
from editor import EditPanel
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QInputDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
)

from auto_train import REASONS
from dialogs import EXPORT_FORMATS, choose_export_path, show_about, show_shortcuts
from exports import file_tag, write_export
from fit_options import BRUSH_ENGINE, WARPSPEED, auto_train
from gpu import clarity_weight
from inspect_panel import ExportPanel, InspectPanel
from panels import Activity, LogWindow, OrderWindow, Outliner, SourceView
from scene import load_scene, selection, shape_key
from setup_panel import SetupPanel
from source import ImportChoice, preview, probe_input, saved_cameras
from studio_config import (
    BASE,
    MODEL_EXTS,
    PROJECT_EXTS,
    PROJECT_NAMES,
    PROJECTS,
    ROOT,
    VERSION,
    create_job,
    elapsed,
    human,
    json_read,
    json_write,
    project_file,
    project_info,
)
from tasks import Generation, Tasks
from timeline import Timeline, thumbnails
from ui import (
    BLUE,
    GREEN,
    ORANGE,
    TEXT,
    VIOLET,
    Elide,
    action,
    button,
    glyph,
    hbox,
    icon,
    label,
    scroll,
    separator,
    tool,
    vbox,
    widget,
)
from viewport import Viewport

VIDEO_TYPES = "*.mp4 *.mov *.m4v *.mkv *.avi *.webm *.mts *.m2ts *.mpg *.mpeg *.wmv"
IMAGE_TYPES = "*.jpg *.jpeg *.jpe *.jfif *.png *.bmp *.tif *.tiff *.webp *.avif"
JOB_TYPES = "*.warp *.warpedit *.ply *.splat"
VIEW_FILES = PROJECT_EXTS | MODEL_EXTS | {".warpedit"}
PREFS = BASE / "Settings/preferences.json"


class Studio(QMainWindow):
    """Own the current source, scene and job, each with its own lifetime.

    A scan preview can exist without a reconstruction. During training the source stays
    available while completed checkpoints replace the scene. Diagnostic mode suppresses
    preferences and modal error reports so the same flow can run in a test.
    """

    fileOpened = Signal(object)
    taskDone = Signal(object)
    saved = Signal(str)
    notice = Signal(str)

    def __init__(self, diagnostic=False):
        """Restore local preferences, build the widget tree and then connect callbacks."""
        super().__init__()
        self.diagnostic = diagnostic
        self.settings = {}
        if not diagnostic and PREFS.is_file():
            try:
                self.settings = json_read(PREFS)
                if not isinstance(self.settings, dict):
                    self.settings = {}
            except Exception:
                pass
        self.setWindowTitle(f"Warp {VERSION}")
        self.setAcceptDrops(True)
        self.tasks = Tasks(self)
        self.log = LogWindow(self)
        self.log.append("Warp " + VERSION + "   |   Local session")
        self.scene = None
        self.generation = None
        self.loading = False
        self.probing = False
        self.exporting = False
        self.close_when_done = False
        # Callbacks compare these counters before installing results. A slow thumbnail or
        # source probe must never replace the content of a newer request.
        self._scene_id = 0
        self._thumb_id = 0
        self._src_id = 0
        self._preview_loading = False
        self._pending_model = None
        self._job_folder = None
        self._overlay = False
        self.selected_out = None
        self.errors = []
        self.gpu_name = ""
        self.active_tab = 0
        self.make_window()
        self.edit_session = EditSession(self)
        self.make_menus()
        self.bind()
        self.inspector.sync_scene()
        self.filter_timer = QTimer(self)
        self.filter_timer.setSingleShot(True)
        self.filter_timer.timeout.connect(self.compute_filter)
        self.inspector.filtersChanged.connect(self.filter_changed)
        self.set_tab(0)
        self.sync_buttons()
        self.setup.trainer.setCurrentIndex(1 if self.settings.get("trainer") == BRUSH_ENGINE else 0)
        self.setup.saveMode.setCurrentIndex(1 if self.settings.get("checkpoints") is True else 0)
        # A new workspace opens on the tested Auto Splat + Bounded path.
        # Keep an explicit previous opt-out and ignore malformed settings.
        self.setup.autoSplat.setChecked(self.settings.get("auto_splat", True) is True)
        self.viewport.upright_action.setChecked(
            self.settings.get("keep_orbit_upright") is not False
        )
        self.setup.protectSurfaces.setChecked(self.settings.get("protect_surfaces", True) is True)
        saved_recovery = self.settings.get("surface_recovery")
        if isinstance(saved_recovery, str):
            index = self.setup.recovery.findData(saved_recovery)
            if index >= 0:
                self.setup.recovery.setCurrentIndex(index)
        choice = self.settings.get("spatial_mode", "auto")
        if choice in ("auto", "force", "off"):
            self.setup.spatial.setCurrentIndex(self.setup.spatial.findData(choice))
        saved_dir = self.settings.get("projects")
        if isinstance(saved_dir, str) and Path(saved_dir).is_dir():
            self.setup.set_destination(saved_dir)
        self.setMinimumSize(968, 598)
        available = QApplication.primaryScreen().availableGeometry()
        self.resize(
            min(1760, max(968, round(available.width() * 0.9))),
            min(1070, max(598, round(available.height() * 0.89))),
        )
        self.split.setSizes([max(460, self.width() - 364), 364])
        self.move(available.center() - self.rect().center())
        self.log.append("Projects   " + str(self.setup.destination))

    # Workspace layout and signal wiring

    def make_window(self):
        """Build the viewport before the inspector so its controls can bind to the live canvas."""
        root = widget("Main")
        self.setCentralWidget(root)
        main = vbox(root, 2, (2, 0, 2, 0))
        self._build_header(main)
        self.split = QSplitter(Qt.Horizontal)
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(4)
        main.addWidget(self.split, 1)
        self._build_canvas()
        self._build_properties()
        self._build_status(main)

    def _build_header(self, main):
        """Build the persistent menus and the workspace tabs."""
        self.header = widget("Top", 41)
        main.addWidget(self.header)
        bar = hbox(self.header, 3, (8, 0, 10, 0))
        mark = tool("mark", "About Warp", self.about, size=29, pixels=25)
        bar.addWidget(mark)
        bar.addSpacing(2)
        self.menus = {}
        for title in ("File", "View", "Run", "Help"):
            menu_button = button(title, kind="Menu")
            menu = QMenu(menu_button)
            menu_button.setMenu(menu)
            bar.addWidget(menu_button)
            self.menus[title] = menu
        bar.addSpacing(8)
        bar.addWidget(separator())
        bar.addSpacing(8)
        self.tabs = QButtonGroup(self)
        self.tabrow = []
        for index, title in enumerate(("Reconstruct", "Inspect", "Edit", "Export")):
            tab = button(title, lambda j=index: self.set_tab(j), kind="Tab")
            tab.setCheckable(True)
            tab.setFixedHeight(33)
            self.tabs.addButton(tab, index)
            self.tabrow.append(tab)
            bar.addWidget(tab, 0, Qt.AlignBottom)
        bar.addStretch()
        self.topOpen = button("Open splat", lambda: self.command("open"), "folder", "Flat")
        self.topImport = button("New scan", lambda: self.command("import"), "add")
        bar.addWidget(self.topOpen)
        bar.addSpacing(6)
        bar.addWidget(self.topImport)

    def _build_canvas(self):
        """Keep source previews and reconstructed views in a single stacked workspace."""
        left = widget("Main")
        left.setMinimumWidth(532)
        self.split.addWidget(left)
        self.workspace = vbox(left, 3)
        self.vbar = widget("Bar", 35)
        self.workspace.addWidget(self.vbar)
        toolbar = hbox(self.vbar, 3, (10, 0, 6, 0))
        self.viewIcon = glyph("cube", TEXT, 18)
        toolbar.addWidget(self.viewIcon)
        toolbar.addSpacing(3)
        self.viewTitle = label("3D Viewport", "Field")
        toolbar.addWidget(self.viewTitle)
        toolbar.addSpacing(6)
        toolbar.addWidget(separator())
        self.home = tool("home", "Reset view  ·  Home", lambda: self.canvas.home())
        self.fit = tool("focus", "Frame entire scene  ·  Period", lambda: self.canvas.frame())
        toolbar.addWidget(self.home)
        toolbar.addWidget(self.fit)
        self.viewInfo = Elide("", "Muted")
        toolbar.addWidget(self.viewInfo, 1)
        self.capture = tool("snapshot", "Save viewport image", lambda: self.command("snapshot"))
        self.showGrid = tool("grid", "World grid  ·  G", lambda: self.inspector.grid.toggle(), True)
        self.showCam = tool("camera", "Camera path  ·  C", self.toggle_cameras, True)
        self.showFrame = tool(
            "crop", "Toggle camera framing guide", lambda: self.inspector.frame.toggle(), True
        )
        for item in (self.capture, self.showGrid, self.showCam, self.showFrame):
            toolbar.addWidget(item)
        toolbar.addSpacing(3)
        toolbar.addWidget(separator())
        toolbar.addSpacing(3)
        self.modes = QButtonGroup(self)
        self.shading = []
        for index, (name, tip) in enumerate(
            (("light", "Gaussian splats"), ("points", "Point centers"), ("depth", "Depth shading"))
        ):
            mode_button = tool(
                name,
                tip,
                lambda j=index: self.inspector.shader.setCurrentIndex(j),
                True,
                26,
                TEXT,
                18,
            )
            self.modes.addButton(mode_button, index)
            self.shading.append(mode_button)
            toolbar.addWidget(mode_button)
        toolbar.addSpacing(4)
        self.maximize = tool("max", "Maximize viewport  ·  Ctrl + Space", self.full_view)
        toolbar.addWidget(self.maximize)
        self.center = QStackedWidget()
        self.center.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.viewport = Viewport()
        self.canvas = self.viewport.canvas
        self.poster = SourceView()
        self.center.addWidget(self.viewport)
        self.center.addWidget(self.poster)
        self.workspace.addWidget(self.center, 1)
        self.timeline = Timeline()
        self.workspace.addWidget(self.timeline)

    def _build_properties(self):
        """Give each tab its own scroll position and share the progress area below them."""
        self.right = widget("Main")
        self.right.setMinimumWidth(326)
        self.right.setMaximumWidth(540)
        self.split.addWidget(self.right)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 0)
        dock = vbox(self.right, 3)
        self.outliner = Outliner()
        dock.addWidget(self.outliner)
        properties = widget("Dock")
        dock.addWidget(properties, 1)
        pane = vbox(properties, 0)
        title_row = widget("Bar", 35)
        title_layout = hbox(title_row, 7, (10, 0, 7, 0))
        self.propIcon = glyph("sliders", VIOLET, 17)
        title_layout.addWidget(self.propIcon)
        self.sectionTitle = label("Reconstruction", "Title")
        title_layout.addWidget(self.sectionTitle)
        title_layout.addStretch()
        self.propBadge = label("WARP", "Badge")
        title_layout.addWidget(self.propBadge)
        pane.addWidget(title_row)
        self.groups = QStackedWidget()
        self.groups.setMinimumHeight(75)
        self.setup = SetupPanel()
        self.inspector = InspectPanel(self.canvas)
        self.editor = EditPanel(self.viewport)
        self.workspace.insertWidget(1, self.editor.bar)
        self.export = ExportPanel()
        self.pages = []
        for content in (self.setup, self.inspector, self.editor, self.export):
            page = scroll(content)
            page.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
            self.groups.addWidget(page)
            self.pages.append(page)
        pane.addWidget(self.groups, 1)
        bottom = widget("Bottom")
        controls = vbox(bottom, 6, (8, 8, 8, 8))
        self.activity = Activity()
        controls.addWidget(self.activity)
        self.runAction = button("Generate splat", self.generate, "train", "Primary")
        self.runAction.setFixedHeight(36)
        self.runAction.setToolTip(
            "Solve cameras and train a new Gaussian splat in its own project folder.   F12"
        )
        self.editSave = button("Save edit as…", lambda: self.edit_session.save(), "save", "Primary")
        self.editSave.setFixedHeight(36)
        self.exportAction = button("Export", lambda: self.set_tab(3), "export")
        self.exportAction.setFixedHeight(36)
        row = hbox(space=6)
        row.addWidget(self.runAction, 2)
        row.addWidget(self.editSave, 2)
        row.addWidget(self.exportAction, 1)
        self.actionsRow = widget()
        self.actionsRow.setLayout(row)
        controls.addWidget(self.actionsRow)
        pane.addWidget(bottom)

    def _build_status(self, main):
        self.status = widget("Status", 27)
        main.addWidget(self.status)
        line = hbox(self.status, 8, (5, 0, 11, 0))
        self.logButton = tool("list", "Show activity log", self.show_log, size=22, pixels=15)
        line.addWidget(self.logButton)
        self.statusText = Elide("Ready", "Field")
        line.addWidget(self.statusText, 1)
        self.hint = label(
            "Drag to orbit    ·    Shift + drag to pan    ·    Scroll to zoom    ·    Double-click to focus",
            "Muted",
        )
        line.addWidget(self.hint)
        line.addSpacing(10)
        self.chip = label("", "Muted")
        line.addWidget(self.chip)
        line.addWidget(separator())
        line.addWidget(label("Warp  " + VERSION, "Version"))

    def make_menus(self):
        """Expose accelerators through the same handlers used by the visible controls."""
        file_menu = self.menus["File"]
        self.importAction = action(
            file_menu, "Import video or photos…", lambda: self.command("import"), "video", "Ctrl+I"
        )
        self.folderAction = action(
            file_menu,
            "Import photo folder…",
            lambda: self.command("folder"),
            "folder",
            "Ctrl+Shift+I",
        )
        self.colmapAction = action(
            file_menu, "Import COLMAP solve…", self.choose_colmap, "camera", "Ctrl+Shift+M"
        )
        self.reuseAction = action(file_menu, "Use saved cameras…", self.choose_reuse, "camera")
        self.openAction = action(
            file_menu, "Open project or splat…", lambda: self.command("open"), "cube", "Ctrl+O"
        )
        self.recent = file_menu.addMenu("Open recent")
        self.recent.aboutToShow.connect(self.populate_recent)
        self.newAction = action(file_menu, "Clear workspace", self.new, "file", "Ctrl+N")
        file_menu.addSeparator()
        self.saveEdit = action(file_menu, "Save edit", self.edit_session.save, "save", "Ctrl+S")
        self.saveEditAs = action(
            file_menu, "Save edit as…", lambda: self.edit_session.save(save_as=True), "copy"
        )
        self.saveAction = action(
            file_menu, "Export splat…", lambda: self.set_tab(3), "export", "Ctrl+E"
        )
        self.savePly = action(
            file_menu, "Save PLY as…", lambda: self.export_file("ply"), "save", "Ctrl+Shift+S"
        )
        self.savePng = action(
            file_menu,
            "Save viewport image…",
            lambda: self.export_file("png"),
            "snapshot",
            "Ctrl+Shift+P",
        )
        self.showFolder = action(
            file_menu, "Open project folder", lambda: self.export_file("folder"), "folder"
        )
        file_menu.addSeparator()
        action(file_menu, "Quit", self.close, None, "Alt+F4")
        view_menu = self.menus["View"]
        action(view_menu, "Reset view", self.canvas.home, "home", "Home")
        action(view_menu, "Frame scene", self.canvas.frame, "max", ".")
        action(view_menu, "Focus under cursor", self.canvas.focus_at, "focus", "F")
        view_menu.addAction(self.viewport.upright_action)
        view_menu.addAction(self.viewport.level_action)
        action(view_menu, "Look from the opposite side", self.opposite, "orbit", "Ctrl+6")
        action(view_menu, "Toggle clear view     V", self.toggle_clarity, "sliders")
        action(view_menu, "Viewport settings", lambda: self.set_tab(1), "sliders")
        action(view_menu, "Save current viewpoint", self.add_view, "bookmark", "Ctrl+B")
        action(view_menu, "Maximize viewport", self.full_view, "max", "Ctrl+Space")
        view_menu.addSeparator()
        action(view_menu, "World grid", self.inspector.grid.toggle, "grid", "G")
        action(view_menu, "Camera path", self.toggle_cameras, "camera", "C")
        action(view_menu, "Play or pause track", self.timeline.toggle_play, "play", "Space")
        action(view_menu, "Previous camera", lambda: self.timeline.step(-1), "prev", "Left")
        action(view_menu, "Next camera", lambda: self.timeline.step(1), "next", "Right")
        # Keep single-letter shortcuts local to the canvas so typing in a field stays safe.
        for item in view_menu.actions():
            if not item.shortcut().isEmpty() and not item.shortcut().toString().startswith("Ctrl+"):
                item.setShortcutContext(Qt.WidgetShortcut)
                self.canvas.addAction(item)
        self.menus["View"].aboutToShow.connect(self.focus_canvas)
        run_menu = self.menus["Run"]
        self.retrainAction = action(run_menu, "Retrain open project", self.retrain, "camera")
        self.generateAction = action(run_menu, "Generate splat", self.generate, "train", "F12")
        self.finishAction = action(
            run_menu, "Finish at saved checkpoint", self.finish_early, "check"
        )
        self.cancelAction = action(run_menu, "Cancel generation", self.cancel_job, "stop")
        run_menu.addSeparator()
        action(run_menu, "View activity log", self.show_log, "list", "Ctrl+L")
        action(run_menu, "Choose project location…", self.setup.choose_output, "folder")
        action(run_menu, "Open projects folder", self.reveal_projects, "open")
        run_menu.addSeparator()
        action(run_menu, "MCP workflows…", self.open_workflows, "sliders")
        help_menu = self.menus["Help"]
        action(
            help_menu, "Quick start", lambda: self.show_document("Quick start.html"), "open", "F1"
        )
        action(help_menu, "Navigation & shortcuts", self.shortcuts, "info")
        action(
            help_menu,
            "Third-party notices",
            lambda: self.show_document("notices/index.html"),
            "file",
        )
        action(help_menu, "About Warp", self.about, "mark")
        self.escape = QShortcut(QKeySequence("Esc"), self, activated=self.escape_action)

    def bind(self):
        """Connect panels only after both ends exist. Generation supplies its own per-job signals."""
        self.canvas.opened.connect(self.on_gpu)
        self.canvas.failed.connect(self.on_graphics_error)
        self.canvas.changed.connect(self.on_view)
        self.canvas.interacted.connect(self.timeline.stop)
        self.canvas.keyCommand.connect(self.command)
        self.timeline.goto.connect(self.canvas.go)
        self.viewport.choose.connect(self.command)
        self.poster.request.connect(self.update_source_poster)
        self.setup.choose.connect(self.command)
        self.setup.updated.connect(self.sync_buttons)
        self.setup.previewChanged.connect(self.source_time)
        self.inspector.displayChanged.connect(self.on_display)
        self.inspector.surfaceRequested.connect(self.find_surfaces)
        self.inspector.savedViewsChanged.connect(self.store_views)
        self.export.request.connect(self.export_file)
        self.outliner.toggleModel.connect(self.toggle_model)
        self.outliner.toggleTrack.connect(self.toggle_cameras)
        self.outliner.select.connect(self.command)
        self.activity.stop.clicked.connect(self.cancel_job)
        self.activity.finish.clicked.connect(self.finish_early)
        self.activity.log.clicked.connect(self.show_log)
        self.center.currentChanged.connect(self.center_changed)
        self.split.splitterMoved.connect(self.resize_labels)

    # Window state and navigation

    def showEvent(self, e):
        super().showEvent(e)
        try:
            dark = ctypes.c_int(1)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(int(self.winId())), 20, ctypes.byref(dark), 4
            )
        except Exception:
            pass

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if hasattr(self, "hint"):
            self.resize_labels()
        if hasattr(self, "edit_session") and self.editor.active:
            self.edit_session.keep_tool_visible(e.oldSize().height())

    def resize_labels(self, *unused):
        self.hint.setVisible(self.width() >= 1310)
        self.chip.setVisible(self.width() >= 1150)

    def center_changed(self, *unused):
        in_viewport = self.center.currentWidget() is self.viewport
        self.viewTitle.setText("3D Viewport" if in_viewport else "Source Preview")
        self.viewIcon.setPixmap(icon("cube" if in_viewport else "picture").pixmap(18, 18))
        self.hint.setText(
            "Drag to orbit    ·    Shift + drag to pan    ·    Scroll to zoom    ·    Double-click to focus"
            if in_viewport
            else "Drag the slider to review the source"
        )
        self.sync_buttons()

    def set_tab(self, index):
        if index == 2 and (not self.scene or not self.can_open()):
            self.tabrow[self.active_tab].setChecked(True)
            return
        if self.editor.active and index != 2 and not self.editor.finish_preview():
            self.tabrow[self.active_tab].setChecked(True)
            return
        if self._overlay:
            self.full_view()
        self.active_tab = index
        self.tabrow[index].setChecked(True)
        self.groups.setCurrentIndex(index)
        self.sectionTitle.setText(
            ("Reconstruction", "Viewport properties", "Splat editor", "Export")[index]
        )
        self.propBadge.setText(("WARP", "3D", "EDIT", "FILES")[index])
        self.propIcon.setPixmap(
            icon(
                ("sliders", "monitor", "edit", "export")[index],
                (BLUE, GREEN, ORANGE, ORANGE)[index],
            ).pixmap(17, 17)
        )
        self.editor.engage(index == 2)
        self.edit_session.title()
        self.hint.setText(
            self.edit_session.hint(self.editor.volume_tool.active)
            if index == 2
            else "Drag to orbit    ·    Shift + drag to pan    ·    Scroll to zoom    ·    Double-click to focus"
            if self.center.currentWidget() is self.viewport
            else "Drag the slider to review the source"
        )
        self.sync_buttons()
        if index == 2:
            self.timeline.stop()
            self.focus_canvas()

    def focus_canvas(self):
        if self.center.currentWidget() is self.viewport:
            self.canvas.setFocus()

    def full_view(self):
        self._overlay = not self._overlay
        for panel in (self.right, self.header):
            panel.setVisible(not self._overlay)
        self.timeline.setVisible(bool(self.scene and self.scene.cameras) and not self._overlay)
        self.maximize.setIcon(icon("min" if self._overlay else "max"))
        self.maximize.setToolTip(
            "Restore workspace  ·  Esc" if self._overlay else "Maximize viewport  ·  Ctrl + Space"
        )
        self.focus_canvas()

    def escape_action(self):
        if self.editor.active and self.editor.interaction.escape():
            return
        if self._overlay:
            self.full_view()
        elif self.timeline.timer.isActive():
            self.timeline.stop()
        else:
            self.viewport.actions["orbit"].click()

    def status_msg(self, text, toast=False):
        self.statusText.setText(text.splitlines()[0] if text else "")
        self.notice.emit(text)
        if toast and self.center.currentWidget() is self.viewport:
            self.viewport.message(text)

    def show_log(self):
        self.log.show()
        self.log.raise_()
        self.log.activateWindow()

    def report_error(self, title, detail="", trace=""):
        """Offer a Brush retry only if the failed Warpspeed job already has a dataset."""
        self.errors.append((title, detail))
        self.log.append("\n" + title + "\n" + detail + "\n" + trace)
        self.status_msg(title, True)
        if self.diagnostic:
            print("ERROR", title, detail, trace, file=sys.stderr, flush=True)
            return
        msg = QMessageBox(QMessageBox.Warning, title, title, QMessageBox.Ok, self)
        msg.setTextFormat(Qt.PlainText)
        msg.setInformativeText(detail[:1200])
        if trace:
            msg.setDetailedText(trace)
        show = msg.addButton("Activity log", QMessageBox.ActionRole)
        retry = None
        if (
            title == "Generation stopped"
            and getattr(self, "_use_warpspeed", False)
            and self._job_folder
        ):
            try:
                path = self._job_folder / "project.warp"
                if json_read(path).get("dataset"):
                    retry = msg.addButton("Set up Brush retry", QMessageBox.ActionRole)
            except (ValueError, OSError):
                pass
        msg.exec()
        if msg.clickedButton() == show:
            self.show_log()
        elif retry is not None and msg.clickedButton() == retry:
            self.setup.trainer.setCurrentIndex(self.setup.trainer.findData(BRUSH_ENGINE))
            self.prepare_source([path], reuse=True)

    def on_gpu(self, name):
        self.gpu_name = name.split("/")[0]
        self.chip.setText(self.gpu_name)
        self.log.append("OpenGL   " + name)

    def on_graphics_error(self, info):
        self.log.append(info)
        QTimer.singleShot(
            0,
            lambda: self.report_error(
                "Viewport initialization failed",
                "A working OpenGL 4.3 or newer driver is needed for 3D viewing. Check the graphics driver.",
                info,
            ),
        )

    def sync_buttons(self, *unused):
        """Derive action availability from current state after each asynchronous transition."""
        running = self.generation is not None
        busy = running or self.probing or self.loading or self.exporting
        has_source = self.setup.source is not None
        has_scene = bool(self.scene)
        has_cameras = bool(self.scene and self.scene.cameras)
        in_viewport = self.center.currentWidget() is self.viewport
        for item in (
            self.importAction,
            self.openAction,
            self.reuseAction,
            self.colmapAction,
            self.folderAction,
            self.topImport,
            self.topOpen,
            self.newAction,
            self.recent,
        ):
            item.setEnabled(not busy)
        self.retrainAction.setEnabled(
            not busy and has_scene and bool(self.scene.info.get("dataset"))
        )
        self.runAction.setEnabled(not busy)
        trainer = "Warpspeed" if self.setup.trainer.currentData() == WARPSPEED else "Brush"
        reusable = bool(not has_source and has_scene and self.scene.info.get("dataset"))
        self.runAction.setText(
            "Generate splat" if has_source else "Retrain project" if reusable else "Import scan"
        )
        self.runAction.setToolTip(
            f"Train with {trainer} in a new project folder.   F12"
            if has_source
            else "Choose a video or an ordered photo sequence."
        )
        if self.active_tab == 0:
            self.propBadge.setText(trainer.upper())
        if reusable:
            self.runAction.setToolTip(
                "Reuse the verified cameras and images in a new project. Review the settings before starting."
            )
        self.runAction.setIcon(icon("train" if has_source or reusable else "add"))
        self.generateAction.setEnabled(not busy and has_source)
        self.setup.setEnabled(not busy)
        self.cancelAction.setEnabled(running and not self.generation.cancelled)
        self.finishAction.setEnabled(
            running
            and self.activity.finish.isEnabled()
            and not self.generation.cancelled
            and not self._finishing
        )
        self.export.setEnabled(not busy)
        if running:
            self.inspector.analyze.setEnabled(False)
        elif (
            self.scene
            and not self.scene.scored
            and self.inspector.analyze.text() == "Find surfaces"
        ):
            self.inspector.analyze.setEnabled(True)
        for item in (
            self.saveAction,
            self.savePly,
            self.savePng,
            self.showFolder,
            self.exportAction,
        ):
            item.setEnabled(has_scene and not busy)
        self.capture.setEnabled(has_scene and not busy and self.canvas.visible_cloud)
        self.tabrow[2].setEnabled(has_scene and not busy)
        self.tabrow[2].setToolTip("Edit the open splat" if has_scene else "Open a splat to edit it")
        self.editor.set_busy(busy)
        for control in (self.editSave, self.saveEdit, self.saveEditAs):
            control.setEnabled(has_scene and not busy)
        self.viewport.level_action.setEnabled(has_scene and in_viewport)
        for item in (self.showCam, self.showFrame):
            item.setEnabled(has_cameras)
        for item in [self.home, self.fit, self.showGrid, *self.shading]:
            item.setEnabled(in_viewport)
        self.actionsRow.setVisible(not running)
        self.exportAction.setVisible(self.active_tab != 3)
        self.editSave.setVisible(self.active_tab == 2)
        self.runAction.setVisible(self.active_tab not in (2, 3) or not has_scene)
        if self.active_tab == 3 and has_scene and not running:
            self.actionsRow.hide()
        if self.generation and self._overlay:
            self.maximize.setToolTip("Restore workspace to see progress  ·  Esc")

    # Display corrections and export selection

    def check_support(self):
        """Compute Clear view evidence once per scene, leaving the original visible until ready."""
        scene = self.scene
        note = self.inspector.supportNote
        if scene is None or not self.canvas.style.clarity:
            note.setText("Preserve surfaces and reduce detached haze. Viewport and PNG only.")
            return
        if scene.continuity is not None:
            note.setText(
                "Amber shows how much foreground weight was reduced. PNG includes this overlay."
                if self.canvas.style.show_correction
                else "Surface protection active. Uncertain areas keep their original appearance."
            )
            return
        note.setText("Checking 3D neighbors… Original view shown until ready.")
        if scene.checking_support:
            return
        scene.checking_support = True
        from continuity import evidence

        version = scene.analysis_version

        def finish(data):
            if scene is not self.scene or version != scene.analysis_version:
                return
            scene.checking_support = False
            scene.continuity = data
            self.check_support()
            self.canvas.redraw()

        def failed(detail, trace):
            if scene is not self.scene or version != scene.analysis_version:
                return
            scene.checking_support = False
            self.inspector.clearView.setChecked(False)
            note.setText("Support check unavailable. Original view restored.")
            self.log.append(trace)
            self.status_msg("Clear view unavailable. " + detail)

        self.tasks.post(scene.analysis_job(lambda cloud, _: evidence(cloud)), finish, failed)

    def on_display(self):
        self.check_support()
        i = self.canvas.style.mode
        self.shading[i].setChecked(True)
        self.showGrid.setChecked(self.inspector.grid.isChecked())
        self.showCam.setChecked(self.inspector.path.isChecked())
        self.showFrame.setChecked(self.inspector.frame.isChecked())
        self.outliner.eyes(self.canvas.visible_cloud, self.inspector.path.isChecked())

    def on_view(self):
        """Keep playback position, camera number and effective haze suppression in sync."""
        self.inspector.refresh_lens()
        camera_index = self.canvas.nav.camera
        if self.scene:
            if (
                camera_index != self.timeline.track.index
                or camera_index == -1
                or self.timeline.title.s == "Free view"
            ):
                self.timeline.set_index(camera_index)
            strength = clarity_weight(self.canvas.nav, self.canvas.style)
            status = (
                (f"   |   Clear {strength:.0%}" if strength > 0.004 else "   |   Protected")
                if self.canvas.style.clarity
                else ""
            )
            if self.canvas.style.clarity and self.scene.continuity is None:
                status = "   |   Checking surfaces…"
            elif self.canvas.style.surface_limit:
                status += "   |   3D filter"
            self.viewInfo.setText(
                f"{self.scene.visible_count:,} splats   |   SH {self.scene.cloud.degree}" + status
            )
        else:
            self.viewInfo.setText("")

    def toggle_model(self):
        if self.scene:
            self.canvas.visible_cloud = not self.canvas.visible_cloud
            self.canvas.redraw()
            self.on_display()
            self.sync_buttons()

    def opposite(self):
        if self.scene:
            self.timeline.stop()
            self.canvas.nav.opposite()
            self.canvas.redraw()

    def toggle_cameras(self):
        if self.scene and self.scene.cameras:
            self.inspector.path.toggle()
        else:
            self.showCam.setChecked(False)

    def toggle_clarity(self):
        if self.scene and self.canvas.style.mode == 0:
            self.inspector.clearView.toggle()
            self.status_msg("V compares Clear view with the original.  ·  Viewport and PNG")

    def find_surfaces(self):
        """Fill the selectable geometry scores separately from the viewport-only haze correction."""
        scene = self.scene
        if scene is None or scene.scored or self.generation is not None:
            return
        from surface import estimate

        button = self.inspector.analyze
        if not button.isEnabled():
            return
        button.setEnabled(False)
        button.setText("Checking surface support…")
        version = scene.analysis_version

        def finish(score):
            if scene is not self.scene or version != scene.analysis_version:
                return
            scene.geometry[:, 11] = score
            scene.scored = True
            self.inspector.sync_surface(scene)
            self.inspector.sync_training(scene)
            self.inspector.surface.setValue(0)
            self.compute_filter()
            self.status_msg(
                "Geometry selection ready. Raise Surface only to isolate the scan for export."
            )

        def failure(detail, trace):
            if scene is not self.scene or version != scene.analysis_version:
                return
            self.inspector.sync_surface(scene)
            self.inspector.sync_training(scene)
            self.report_error("Could not estimate surfaces", detail, trace)

        self.tasks.post(
            scene.analysis_job(
                lambda cloud, alpha: estimate(cloud.centers, cloud.log_scales, alpha)
            ),
            finish,
            failure,
        )

    def filter_changed(self):
        self.filter_timer.start(100)

    def compute_filter(self):
        """Keep the visible selection count consistent with the indices that export will use."""
        if self.scene:
            style = self.canvas.style
            if (
                style.bounds is not None
                or style.min_alpha
                or style.surface_limit
                or (style.background_mode == 0 and self.scene.estimated)
            ):
                indices = selection(
                    self.scene,
                    style.bounds,
                    style.min_alpha,
                    style.surface_limit,
                    style.background_mode == 0,
                )
                doc = self.scene.edits
                selected = (
                    int(np.count_nonzero(doc.selected[indices]))
                    if doc and doc.selected_count
                    else None
                )
                self.export.set_filter(len(indices), selected)
                self.outliner.splats.setText(f"{len(indices):,}")
            else:
                self.export.set_filter(None)
                self.outliner.splats.setText(f"{self.scene.visible_count:,}")

    # Commands, media intake and source preview

    def command(self, key):
        """Route named widget commands and key bindings to one set of handlers."""
        mapping = {
            "import": self.choose_media,
            "folder": self.choose_folder,
            "open": self.choose_model,
            "reuse": self.choose_reuse,
            "colmap": self.choose_colmap,
            "colmap_photos": self.choose_colmap_photos,
            "clear": self.clear_input,
            "order": self.order_dialog,
            "inspect": lambda: self.set_tab(1),
            "export": lambda: self.set_tab(3),
            "cameras": self.toggle_cameras,
            "clarity": self.toggle_clarity,
            "snapshot": lambda: self.export_file("png"),
            "grid": self.inspector.grid.toggle,
            "path": self.toggle_cameras,
            "home": self.canvas.home,
            "frame": self.canvas.frame,
            "focus": self.canvas.focus_at,
            "play": self.timeline.toggle_play,
            "prev": lambda: self.timeline.step(-1),
            "next": lambda: self.timeline.step(1),
        }
        if key in mapping:
            mapping[key]()

    def start(self, args=()):
        """Open an explicit input or the most recent available project."""
        if not self.canvas.isValid() and not self.canvas.broken and self.canvas.isVisible():
            self.canvas.broken = "The system could not create an OpenGL context."
            self.canvas.failed.emit(self.canvas.broken)
        if args:
            self.import_paths(args)
        else:
            last = self.settings.get("last")
            if (
                isinstance(last, str)
                and Path(last).is_file()
                and Path(last).suffix.lower() in PROJECT_EXTS | {".warpedit"}
            ):
                self.open_scene(last)
        self.focus_canvas()

    def starting_folder(self):
        last = self.settings.get("input_dir")
        return last if isinstance(last, str) and Path(last).is_dir() else str(BASE)

    def choose_colmap(self):
        """Accept either the export root or the directory holding a single model."""
        if not self.can_open():
            return
        selected = QFileDialog.getExistingDirectory(
            self,
            "Select a COLMAP export folder or sparse component",
            self.settings.get("colmap_dir", self.starting_folder()),
        )
        if selected:
            self.prepare_source([Path(selected)], colmap=True)

    def choose_colmap_photos(self):
        """Allow an explicit photo directory even if the initial lookup succeeded."""
        source = self.setup.source
        if self.can_open() and source and source.kind == "colmap":
            path = QFileDialog.getExistingDirectory(
                self, "Choose the calibrated photographs", source.meta["photo_root"]
            )
            if path:
                self.prepare_source(
                    [Path(source.meta["model"])], colmap=True, photo_root=Path(path)
                )

    def _resolve_colmap_choice(self, request):
        """Resolve disconnected models or missing photos without guessing a component."""
        self.sync_buttons()
        if request.components:
            if self.diagnostic:
                self.report_error("Choose a COLMAP component", "Select one sparse model folder.")
                return
            choices = {f"{p.parent.name}   ·   {p.name}": p for p in request.components}
            label, accepted = QInputDialog.getItem(
                self,
                "Choose a COLMAP component",
                "These models have separate coordinate systems. Import one model.",
                list(choices),
                0,
                False,
            )
            if accepted:
                self.prepare_source([choices[label]], colmap=True)
                return
        elif request.photo_problem:
            if self.diagnostic:
                self.report_error("Choose the calibrated photographs", request.photo_problem)
                return
            QMessageBox.information(self, "Locate COLMAP photos", request.photo_problem)
            path = QFileDialog.getExistingDirectory(
                self,
                "Choose the photo root used by images.bin or images.txt",
                str(request.selection.parent),
            )
            if path:
                self.prepare_source([request.selection], colmap=True, photo_root=Path(path))
                return
        self.status_msg("COLMAP import cancelled.")

    def choose_reuse(self):
        if not self.can_open():
            return
        last = self.settings.get(
            "retrain_dir", self.settings.get("open_dir", str(self.setup.destination))
        )
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a solved project to retrain", str(last), "Warp projects (*.warp)"
        )
        if path:
            self.prepare_source([Path(path)], reuse=True)

    def retrain(self):
        if self.can_open() and self.scene and self.scene.info.get("dataset"):
            self.prepare_source([self.scene.path], reuse=True)

    def choose_media(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Choose one video or an ordered photo sequence",
            self.starting_folder(),
            f"Video or photos ({VIDEO_TYPES} {IMAGE_TYPES});;Video ({VIDEO_TYPES});;Photos ({IMAGE_TYPES});;All files (*)",
        )
        if files:
            self.import_paths(files)

    def choose_folder(self):
        path = QFileDialog.getExistingDirectory(
            self, "Choose a folder with at least 12 photos", self.starting_folder()
        )
        if path:
            self.import_paths([path])

    def choose_model(self):
        initial = self.settings.get("open_dir", str(PROJECTS if PROJECTS.is_dir() else BASE))
        f, _ = QFileDialog.getOpenFileName(
            self,
            "Open a Warp scene or splat",
            initial,
            f"Projects and splats ({JOB_TYPES});;Warp edit (*.warpedit);;Warp projects (*.warp);;Gaussian PLY (*.ply);;Compact splat (*.splat)",
        )
        if f:
            self.import_paths([f])

    def dragEnterEvent(self, event):
        if (
            self.can_open()
            and event.mimeData().hasUrls()
            and all(url.isLocalFile() for url in event.mimeData().urls())
        ):
            event.acceptProposedAction()

    def dropEvent(self, event):
        files = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if files and self.can_open():
            event.acceptProposedAction()
            self.import_paths(files)

    def can_open(self):
        return not (self.generation or self.probing or self.loading or self.exporting)

    def import_paths(self, files):
        if not self.can_open():
            self.status_msg("Wait until the active job finishes before importing more files.", True)
            return
        paths = [Path(p).expanduser().resolve() for p in files]
        if len(paths) == 1:
            p = paths[0]
            if p.is_dir() and project_file(p).is_file():
                p = project_file(p)
            if p.suffix.lower() in VIEW_FILES and not p.is_dir():
                self.open_scene(p)
                return
        self.prepare_source(paths)

    def prepare_source(self, paths, preserve=False, reuse=False, *, colmap=False, photo_root=None):
        """Probe a new scan or saved dataset off-thread. A newer import invalidates the callback."""
        if not preserve and not self.edit_session.leave(
            lambda: self.prepare_source(
                paths, preserve, reuse, colmap=colmap, photo_root=photo_root
            )
        ):
            return
        self._src_id += 1
        stamp = self._src_id
        self.probing = True
        self.sync_buttons()
        if not preserve:
            self.status_msg("Reading scan metadata…")

        def ready(src):
            if stamp != self._src_id:
                return
            self.probing = False
            if isinstance(src, ImportChoice):
                self._resolve_colmap_choice(src)
                return
            self.setup.set_source(src)
            self.poster.set_source(src)
            if reuse:
                self.settings["retrain_dir"] = str(Path(src.meta["project"]).parent)
            elif src.kind == "colmap":
                self.settings["colmap_dir"] = str(Path(src.meta["model"]).parent)
                self.log.append("Fixed COLMAP poses   " + src.meta["model"])
                self.log.append("Calibrated photographs   " + src.meta["photo_root"])
            else:
                self.settings["input_dir"] = str(src.paths[0].parent)
            if not preserve:
                self.display_scene(None)
                self.center.setCurrentWidget(self.poster)
                self.set_tab(0)
                self.pages[0].verticalScrollBar().setValue(0)
                self.status_msg("Ready to generate   ·   " + src.title)
            self.sync_buttons()
            self.log.append("Source   " + str(src.paths[0]))

        def failed(detail, trace):
            if stamp != self._src_id:
                return
            self.probing = False
            self.sync_buttons()
            if not preserve:
                self.report_error("Could not import this scan", detail, trace)
            else:
                self.log.append(trace)

        def probe():
            if reuse:
                return saved_cameras(paths[0])
            return probe_input(paths, colmap=colmap, photo_root=photo_root)

        self.tasks.post(probe, ready, failed)

    def source_time(self, seconds):
        source = self.setup.source
        if source and source.kind == "video" and self.center.currentWidget() is self.poster:
            self.poster.scrub.setValue(
                round(10000.0 * seconds / max(0.001, source.meta["duration"]))
            )

    def update_source_poster(self, seconds):
        source = self.setup.source
        stamp = self._src_id
        if not source:
            self.poster.done(None)
            return

        def failed(detail, trace):
            self.log.append(detail)
            self.poster.done(None)

        self.tasks.post(
            lambda: preview(source, seconds),
            lambda image: self.poster.done(image if self._src_id == stamp else None),
            failed,
        )

    def order_dialog(self):
        src = self.setup.source
        if src and src.kind in ("photos", "colmap"):
            indices = None
            if src.kind == "colmap":
                from colmap_import.discovery import selection_indices

                indices = selection_indices(len(src.paths), self.setup.frames.value())
            dlg = OrderWindow(self, src.paths, indices, src.meta.get("image_ids"))
            dlg.exec()
            dlg.deleteLater()

    def clear_input(self):
        self._src_id += 1
        self.setup.set_source(None)
        self.poster.source = None
        self.poster.image = None
        self.poster.pending = None
        if not self.scene:
            self.center.setCurrentWidget(self.viewport)
        self.sync_buttons()

    def new(self):
        if self.can_open() and self.edit_session.leave(self.new):
            self.clear_input()
            self.display_scene(None)
            self.settings.pop("last", None)
            self.set_tab(0)
            self.status_msg("Workspace cleared. Saved projects are unchanged.")

    # Project loading and scene changes

    def open_scene(self, path):
        """Resolve a project or loose cloud in the worker pool, then install it on the UI thread."""
        if not self.can_open():
            return
        if not self.edit_session.leave(lambda: self.open_scene(path)):
            return
        scene_path = Path(path).resolve()
        self._scene_id += 1
        stamp = self._scene_id
        self.loading = True
        self.viewport.set_busy(True)
        self.sync_buttons()
        self.status_msg("Opening " + scene_path.name + "…")

        def loaded(scene):
            if stamp != self._scene_id:
                return
            self.loading = False
            self.clear_input()
            self.viewport.set_busy(False)
            self.display_scene(scene)
            self.settings["open_dir"] = str(scene_path.parent)
            self.remember(scene_path)
            self.set_tab(2 if scene.edits else 1)
            self.status_msg("Opened   ·   " + scene.name)
            self.fileOpened.emit(scene)

        def error(detail, trace):
            if stamp != self._scene_id:
                return
            self.loading = False
            self.viewport.set_busy(False)
            self.sync_buttons()
            if self.settings.get("last") == str(scene_path):
                self.settings.pop("last", None)
            self.report_error("Unable to open " + scene_path.name, detail, trace)

        self.tasks.post(lambda: load_scene(scene_path), loaded, error)

    def display_scene(self, scene, preserve=False):
        """Refresh the panels and viewport together. Preserve navigation across previews of one job."""
        if self.editor.active:
            self.editor.engage(False)
        self.editor.previous = None
        self.scene = scene
        # Loose PLY and splat files have no camera track. Match the saved view to their centers.
        if scene and not scene.cameras and not scene.edits:
            key = shape_key(scene.cloud.centers)
            view = self.settings.get("export_views", {}).get(key)
            if self.validate_view(view):
                scene.initial_view = view
        if scene:
            from scene import restore_opening_view

            restore_opening_view(scene)
        self.center.setCurrentWidget(self.viewport)
        self.outliner.set_scene(scene)
        self.export.set_scene(scene)
        self.timeline.set_cameras(
            scene.playback if scene else None, scene.home if scene else 0, preserve
        )
        self.canvas.set_scene(scene, preserve)
        if preserve:
            self.inspector.sync_surface(scene)
            self.inspector.sync_training(scene)
        if not preserve:
            self.inspector.sync_scene()
            self._thumb_id += 1
        if self._overlay:
            self.timeline.hide()
        if scene:
            self.setWindowTitle(f"{scene.name}   —   Warp {VERSION}")
            self.log.append(
                f"{scene.cloud.count:,} splats   |   SH {scene.cloud.degree}   |   {scene.cloud.path}"
            )
            if not preserve:
                self.inspector.set_views(self.views_for(scene))
                stamp = self._thumb_id
                if scene.cameras:
                    cameras = scene.playback

                    def show_thumbs(images):
                        if stamp == self._thumb_id:
                            self.timeline.set_thumbnails(images)

                    self.tasks.post(
                        lambda: thumbnails(cameras), show_thumbs, lambda e, t: self.log.append(e)
                    )
            if scene.warning:
                self.log.append(scene.warning)
                self.viewport.message(scene.warning)
        else:
            self.setWindowTitle(f"Warp {VERSION}")
        self.on_display()
        self.on_view()
        self.sync_buttons()
        self.focus_canvas()
        self.compute_filter()

    # Preferences, recent projects and saved viewpoints

    def remember(self, path):
        recent = [str(path)]
        recent.extend(
            item
            for item in self.settings.get("recent", [])
            if isinstance(item, str) and item != str(path)
        )
        self.settings["recent"] = recent[:12]
        if path.suffix.lower() in PROJECT_EXTS | {".warpedit"}:
            self.settings["last"] = str(path)
        self.write_settings()

    def populate_recent(self):
        self.recent.clear()
        for path in self.settings.get("recent", []):
            if isinstance(path, str) and Path(path).is_file():
                p = Path(path)
                title = p.parent.name if p.name in PROJECT_NAMES else p.name
                recent_action = action(
                    self.recent, title.replace("&", "&&"), lambda p=p: self.open_scene(p), "file"
                )
                recent_action.setToolTip(str(p))
        if not self.recent.actions():
            self.recent.addAction("No recent files").setEnabled(False)

    @staticmethod
    def validate_view(view):
        from scene import validate_view

        return validate_view(view)

    def views_for(self, scene):
        """Use local bookmarks first and skip camera indices missing from this project."""
        items = self.settings.get("views", {}).get(
            str(scene.path), scene.info.get("saved_views", [])
        )
        if not isinstance(items, list):
            return []
        valid = []
        for item in items:
            try:
                state = item["view"]
                if not isinstance(item["name"], str):
                    continue
                if not self.validate_view(state):
                    continue
                if int(state["camera"]) >= 0 and (
                    not scene.cameras or int(state["camera"]) >= len(scene.playback)
                ):
                    continue
                valid.append(item)
            except (ValueError, TypeError, KeyError):
                pass
        return valid[:256]

    def store_views(self):
        if self.scene:
            self.settings.setdefault("views", {})[str(self.scene.path)] = self.inspector.views_data
            self.write_settings()

    def write_settings(self):
        if self.diagnostic:
            return
        self.settings["projects"] = str(self.setup.destination)
        self.settings["trainer"] = self.setup.trainer.currentData()
        self.settings["checkpoints"] = not bool(self.setup.saveMode.currentData())
        self.settings["auto_splat"] = self.setup.autoSplat.isChecked()
        self.settings["keep_orbit_upright"] = self.canvas.nav.keep_upright
        self.settings["surface_recovery"] = self.setup.recovery.currentData()
        self.settings["spatial_mode"] = self.setup.spatial.currentData()
        self.settings["protect_surfaces"] = self.setup.protectSurfaces.isChecked()
        try:
            json_write(PREFS, self.settings)
        except OSError as exc:
            self.log.append("Could not save preferences. " + str(exc))

    def add_view(self):
        if self.scene:
            self.set_tab(1)
            self.inspector.bookmark.set_open()
            self.inspector.add_view()
            self.pages[1].ensureWidgetVisible(self.inspector.views)
        else:
            self.status_msg("Open a splat to save viewpoints.", True)

    # Generation, preview queue and termination

    def generate(self):
        """Freeze panel values in a fresh job folder before giving the worker ownership."""
        if not self.can_open():
            return
        if not self.setup.source:
            if self.scene and self.scene.info.get("dataset"):
                self.retrain()
            else:
                self.choose_media()
            return
        if not self.edit_session.leave(self.generate):
            return
        try:
            spec = self.setup.job()
            folder = create_job(self.setup.destination, spec)
        except Exception as e:
            self.report_error("Cannot start reconstruction", str(e))
            return
        self.write_settings()
        self.timeline.stop()
        self._scene_id += 1
        self._job_folder = folder
        self.log.set_folder(folder)
        self.log.append("\nRun   " + str(folder))
        self.log.append("Trainer   " + self.setup.trainer.currentText())
        self._use_warpspeed = spec["trainer"] == WARPSPEED
        if self._use_warpspeed:
            budget = "up to " if auto_train(spec) else ""
            self.log.append(f"{spec['profile']}   ·   {budget}{spec['steps']:,} steps")
        self.finishAction.setText(
            "Save and finish" if self._use_warpspeed else "Finish at saved checkpoint"
        )
        self.activity.finish.setToolTip(
            "Save the current fit and stop."
            if self._use_warpspeed
            else "Finish at the latest saved step."
        )
        self.activity.start()
        runner = Generation(self, folder)
        self.generation = runner
        self._pending_model = None
        self._preview_loading = False
        self._finishing = False
        self._terminal = None
        self._last_model = ""
        self.display_scene(None)
        self.center.setCurrentWidget(self.poster)
        self.poster.set_running(True)
        if spec.get("final_only"):
            self.poster.note.setText(
                f"Auto Train   ·   Up to {spec['steps']:,} steps. The viewport opens when the fit finishes."
                if auto_train(spec)
                else "Final only   ·   The 3D viewport opens when training finishes. Use Finish now to save early."
            )
        self.set_tab(0)
        self.sync_buttons()
        self.status_msg("Starting " + ("Warpspeed" if self._use_warpspeed else "Brush") + "…")
        runner.event.connect(self.job_record)
        runner.finished.connect(self.job_finished)
        runner.start()

    def job_record(self, record):
        """Consume one worker event. A terminal record may precede process exit."""
        if self.generation is None:
            return
        event = record["event"]
        text = record.get("text", "")
        if event == "started":
            text = f"{text}   ·   process {record['pid']}"
        self.log.append(f"{elapsed(record.get('elapsed', 0))}   {text}")
        self.activity.record(record)
        if (
            event == "progress"
            and record.get("trainer") == WARPSPEED
            and 0 < record["value"] < record["total"]
            and not (self._finishing or self.generation.cancelled or record.get("finalizing"))
        ):
            self.activity.finish.setEnabled(True)
            self.finishAction.setEnabled(True)
        if (
            event == "progress"
            and record.get("trainer") == WARPSPEED
            and (record["value"] >= record["total"] or record.get("finalizing"))
        ):
            self.activity.finish.setEnabled(False)
            self.finishAction.setEnabled(False)
        if self.generation.cancelled or self._finishing:
            self.activity.finish.setEnabled(False)
            self.finishAction.setEnabled(False)
        if event in ("detail", "stage", "warning", "progress", "checkpoint", "verified"):
            self.status_msg(text)
        if event == "verified":
            self.outliner.cams.setText(str(record["views"]))
            self.outliner.scene.setText(self.setup.title.text())
        if event == "checkpoint":
            self.sync_buttons()
            if self._finishing or self.generation.cancelled:
                self.activity.finish.setEnabled(False)
            if (
                not self.generation.cancelled
                and not record.get("finalizing")
                and record["value"] < record["total"]
            ):
                self.model_request(record["model"], False)
        if event in ("complete", "error", "cancelled"):
            self._terminal = record

    def job_finished(self):
        """After the worker exits, queue the final scene or close out a failed or cancelled job."""
        if not self.generation:
            return
        terminal = (
            self._terminal
            or self.generation.terminal
            or dict(event="error", text="Worker stopped.")
        )
        self._terminal = terminal
        self.activity.finish.setEnabled(False)
        self.activity.stop.setEnabled(False)
        self.poster.set_running(False)
        if terminal["event"] == "complete":
            self.status_msg("Opening the final model…")
            self.activity.title.setText("Opening splat")
            self.activity.detail.setText("Loading the final checkpoint")
            try:
                final = project_info(self._job_folder / "project.warp")["model"]
            except Exception as e:
                self._terminal = dict(event="error", text=str(e))
                self.finish_ui()
                return
            self.model_request(final, True)
        else:
            self._pending_model = None
            self.finish_ui()

    def model_request(self, model, final):
        """Allow one checkpoint load in flight and retain only the newest pending request.

        Each read follows project.warp to its latest committed model. The requested name
        identifies the notification, but the writer may have advanced while we were loading.
        A failed preview can be skipped. Failure to load the final result must be reported.
        """
        # Final notifications arrive last, so they replace any intermediate preview waiting here.
        if self._preview_loading:
            self._pending_model = (model, final)
            return
        self._preview_loading = True
        path = self._job_folder / "project.warp"
        stamp = self._scene_id

        def next_model():
            pending = self._pending_model
            self._pending_model = None
            if pending:
                self.model_request(*pending)

        def loaded(scene):
            if stamp != self._scene_id:
                return
            self._preview_loading = False
            if self.generation is None or (self.generation.cancelled and not final):
                return
            keep = bool(self.scene and self.scene.path == path)
            self.display_scene(scene, keep)
            self._last_model = scene.info["model"]
            if final:
                self.remember(path)
                self.finish_ui()
                self.fileOpened.emit(scene)
            else:
                next_model()

        def failed(detail, trace):
            if stamp != self._scene_id:
                return
            self._preview_loading = False
            self.log.append(trace)
            if self.generation is None:
                return
            if final:
                self._terminal = dict(
                    event="error",
                    text="Training finished but the final scene could not be opened. " + detail,
                )
                self.finish_ui()
            else:
                next_model()

        self.tasks.post(lambda: load_scene(path), loaded, failed)

    def finish_ui(self):
        """Release the job once, after either a terminal error or the last successful scene load."""
        terminal = self._terminal
        runner = self.generation
        if runner is None:
            return
        self.generation = None
        runner.deleteLater()
        self.activity.end()
        self.sync_buttons()
        if self.close_when_done:
            self.close_when_done = False
            QTimer.singleShot(0, self.close)
            return
        if terminal["event"] == "complete" and self.scene:
            self.set_tab(1)
            step = self.scene.info.get("step", 0)
            registered = self.scene.info.get("views", 0)
            seconds = self.scene.info.get("seconds", 0)
            requested = int(self.scene.info.get("input_views", registered))
            count = (
                f"{registered:,} of {requested:,}" if requested != registered else f"{registered:,}"
            )
            label = f"{count} cameras"
            if self.scene.panorama_track:
                label = (
                    f"{len(self.scene.playback):,} panorama positions   ·   {registered:,} views"
                )
            reason = terminal.get("stop_reason")
            message = "Saved"
            if self.scene.info.get("automatic") and reason in REASONS:
                message = f"Auto Train   ·   {REASONS[reason]}"
            self.status_msg(
                f"{message}   ·   {label}   ·   {step:,} {'step' if step == 1 else 'steps'}   ·   {elapsed(seconds)}",
                True,
            )
            self.focus_canvas()
        elif terminal["event"] == "cancelled":
            self.status_msg("Cancelled. Completed checkpoints remain in the run folder.", True)
        else:
            self.report_error(
                "Generation stopped",
                terminal.get("text", "") + "\n\nRun folder\n" + str(self._job_folder),
            )
        self.taskDone.emit(terminal)

    def cancel_job(self, confirmed=False):
        """Request a cooperative stop and retain any complete checkpoints."""
        r = self.generation
        if r is None or r.cancelled or not r.isRunning():
            return
        if not confirmed:
            result = QMessageBox.question(
                self,
                "Stop generation?",
                "Stop this run? Completed checkpoints and logs will stay in the project folder.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if result != QMessageBox.Yes:
                return
        if r is not self.generation or not r.isRunning():
            return
        r.cancel()
        self.activity.stop.setEnabled(False)
        self.activity.finish.setEnabled(False)
        self.activity.detail.setText("Stopping the worker…")
        self.sync_buttons()
        QTimer.singleShot(2500, lambda: r.force_stop() if self.generation is r else None)

    def finish_early(self):
        if self.generation and self.activity.finish.isEnabled():
            self._finishing = True
            self.generation.finish_early()
            self.activity.finish.setEnabled(False)
            self.finishAction.setEnabled(False)
            self.activity.detail.setText(
                "Saving the current fit…"
                if self._use_warpspeed
                else "Finishing at the latest saved step…"
            )

    # Export, help and shutdown

    def export_file(self, kind, destination=None):
        """Capture the chosen view and filters on the UI thread, then write the file in the pool."""
        if not self.scene or not self.can_open():
            self.status_msg("Open a completed scene before exporting.", True)
            return
        scene = self.scene
        if not self.editor.finish_preview():
            return
        if kind == "folder":
            os.startfile(str(scene.path.parent))
            return
        if kind == "png" and self.canvas.style.clarity and self.scene.continuity is None:
            self.status_msg(
                "Checking surfaces. Wait until Clear view is ready or press V for the original.",
                True,
            )
            return
        # A save can arrive before the debounced selection count has refreshed.
        if self.filter_timer.isActive():
            self.filter_timer.stop()
            self.compute_filter()
        format_name, suffix = EXPORT_FORMATS[kind]
        if destination is None:
            destination = choose_export_path(
                self,
                self.settings,
                scene.name + " edited"
                if scene.edits
                and (scene.edits.state.revision or scene.edits.path)
                and kind in ("ply", "splat")
                else scene.name,
                format_name,
                suffix,
                "csv" if kind == "coverage" else kind,
            )
            if destination is None:
                return
        path = Path(destination).absolute()
        try:
            # Carry the identity of the approved destination into the writer. It rechecks
            # before replacing an existing file.
            tag = file_tag(path)
            if tag:
                if self.diagnostic:
                    raise FileExistsError(path)
                answer = QMessageBox.question(
                    self,
                    "Replace existing file?",
                    f"{path.name} already exists. Replace this file?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if answer != QMessageBox.Yes:
                    return
            use_filters = kind in ("ply", "splat") and self.export.apply.isChecked()
            bounds = (
                self.canvas.style.bounds.copy()
                if use_filters and self.canvas.style.bounds is not None
                else None
            )
            alpha = self.canvas.style.min_alpha if use_filters else 0.0
            surface = self.canvas.style.surface_limit if use_filters else 0.0
            exclude_estimated = use_filters and self.canvas.style.background_mode == 0
            selected_only = kind in ("ply", "splat") and self.export.selected_only.isChecked()
            image = self.canvas.snapshot() if kind == "png" else None
            view = self.canvas.nav.state()
        except Exception as e:
            self.report_error("Cannot export " + format_name, str(e))
            return
        self.status_msg("Saving " + path.name + "…")
        self.exporting = True
        self.sync_buttons()

        def done(dest):
            self.exporting = False
            if kind in ("ply", "splat"):
                key = shape_key(
                    scene.cloud.centers,
                    selection(scene, bounds, alpha, surface, exclude_estimated, selected_only),
                )
                previous = self.settings.setdefault("export_views", {})
                previous.pop(key, None)
                previous[key] = view
                self.settings["export_views"] = dict(list(previous.items())[-64:])
                self.write_settings()
            self.settings["export_dir"] = str(dest.parent)
            self.selected_out = dest
            self.export.last.setText(str(dest))
            self.sync_buttons()
            self.status_msg(f"Exported   ·   {dest.name}   ·   {human(dest.stat().st_size)}", True)
            self.log.append("Export   " + str(dest))
            self.saved.emit(str(dest))

        def failed(detail, trace):
            self.exporting = False
            self.sync_buttons()
            self.report_error("Could not export " + format_name, detail, trace)

        self.tasks.post(
            lambda: write_export(
                scene,
                kind,
                path,
                tag,
                bounds,
                alpha,
                image,
                surface,
                exclude_estimated,
                selected_only,
            ),
            done,
            failed,
        )

    def reveal_projects(self):
        try:
            self.setup.destination.mkdir(exist_ok=True, parents=True)
            os.startfile(str(self.setup.destination))
        except OSError as exc:
            self.report_error("Cannot open projects folder", str(exc))

    def show_document(self, relative):
        path = ROOT / relative
        if not path.is_file() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.report_error("Could not open local document", str(path))

    def shortcuts(self):
        show_shortcuts(self)

    def open_workflows(self):
        from mcp_dialog import WorkflowDialog

        WorkflowDialog(self).open()

    def about(self):
        show_about(self, self.gpu_name, lambda: self.show_document("notices/index.html"))

    def closeEvent(self, event):
        """Let an active job stop cleanly. Drain outstanding tasks before Qt disposes of widgets."""
        if self.generation:
            event.ignore()
            if self.close_when_done:
                return
            if not self.generation.isRunning():
                self.close_when_done = True
                return
            answer = QMessageBox.question(
                self,
                "Close Warp?",
                "Stop generation and exit? Completed checkpoints are kept.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer == QMessageBox.Yes:
                self.close_when_done = True
                if self.generation:
                    self.cancel_job(True)
                else:
                    QTimer.singleShot(0, self.close)
            return
        if self.exporting:
            self.status_msg("Wait for the active export to finish before closing.", True)
            event.ignore()
            return
        if not self.edit_session.leave(self.close):
            event.ignore()
            return
        self.write_settings()
        self.timeline.stop()
        self._scene_id += 1
        self._src_id += 1
        self._thumb_id += 1
        self.log.close()
        self.tasks.pool.clear()
        self.tasks.pool.waitForDone()
        event.accept()
