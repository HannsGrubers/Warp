"""Small modal dialogs. Keep widget construction separate from scan and job state."""

from pathlib import Path

from PySide6.QtWidgets import QDialog, QFileDialog, QTabWidget, QWidget

from studio_config import BASE, FULL_NAME, VERSION
from ui import button, glyph, hbox, label, scroll, vbox

EXPORT_FORMATS = {
    "ply": ("Gaussian PLY", ""),
    "splat": ("Compact splat", ""),
    "csv": ("Camera poses", " - cameras"),
    "npz": ("Camera arrays", " - cameras"),
    "png": ("Viewport image", " - view"),
    "zip": ("Training dataset", " - dataset"),
    "coverage": ("View coverage", " - coverage"),
}


def choose_export_path(parent_window, settings, scene_name, label_text, suffix, extension):
    """Suggest a free name. The caller confirms overwrites after the user edits it."""
    parent = Path(settings.get("export_dir", str(BASE / "Exports")))
    if not parent.is_dir():
        if not parent.is_relative_to(BASE):
            parent = BASE / "Exports"
        try:
            parent.mkdir(exist_ok=True, parents=True)
        except OSError:
            parent = BASE
    stem = (
        "".join(c if c not in r'<>:"/\|?*' and ord(c) > 31 else "_" for c in scene_name).strip(
            " ."
        )[:88]
        or "Scene"
    )
    initial = parent / (stem + suffix + "." + extension)
    if initial.exists():
        for number in range(2, 10000):
            candidate = parent / f"{stem}{suffix} ({number}).{extension}"
            if not candidate.exists():
                initial = candidate
                break
    name, _ = QFileDialog.getSaveFileName(
        parent_window,
        "Save " + label_text,
        str(initial),
        label_text + f" (*.{extension})",
        options=QFileDialog.DontConfirmOverwrite,
    )
    if not name:
        return
    destination = Path(name)
    if not destination.suffix:
        destination = destination.with_suffix("." + extension)
    return destination


def show_shortcuts(parent):
    """Show the current interaction reference without changing focus bindings."""
    dialog = QDialog(parent)
    dialog.setWindowTitle("Warp shortcuts")
    layout = vbox(dialog, 12, (16, 16, 16, 16))
    tabs = QTabWidget()
    tabs.setObjectName("HelpTabs")
    layout.addWidget(tabs)
    navigation = (
        ("Orbit", "Middle drag, or left drag with Orbit active."),
        ("Level horizon", "L in the viewport. Use Roll to tilt deliberately."),
        ("Pan", "Right drag, or Shift + drag with Orbit active."),
        ("Dolly", "Wheel, or Ctrl + drag with Orbit active."),
        ("Field of view", "Ctrl + wheel"),
        ("Set pivot", "Double-click a surface or press F"),
        ("Walk", "W / A / S / D, Q down, E up. Shift moves faster."),
        ("View along axis", "Click an axis end, or press 1, 3, 7. Ctrl reverses."),
        ("Reset / frame", "Home  /  Period"),
        ("Camera track", "Space to play or pause. Left and Right to step."),
        ("Toggle clear view", "V in the viewport"),
        ("Toggle overlays", "G for grid, C for camera path"),
        ("Save viewpoint", "Ctrl + B"),
        ("Save editable splat", "Ctrl + S"),
        ("Maximize viewport", "Ctrl + Space. Esc restores."),
        ("Import / open", "Ctrl + I  /  Ctrl + O"),
        ("Import COLMAP solve", "Ctrl + Shift + M"),
        ("Generate splat", "F12"),
        ("Export / save PLY", "Ctrl + E  /  Ctrl + Shift + S"),
        ("Save PNG", "Ctrl + Shift + P"),
        ("Activity log", "Ctrl + L"),
    )
    editing = (
        ("Start editing", "Open a splat and choose Edit. Click the viewport for keys."),
        ("Orbit while editing", "Middle drag or Alt + left drag. Right drag pans."),
        ("Rectangle", "R to draw a box. Click once to pick one splat."),
        ("Lasso / polygon", "J / P. Enter closes a polygon. Backspace removes a point."),
        ("Brush / 3D brush", "B / Shift + B. Use [ and ] or Alt + wheel for radius."),
        ("Color / flood", "K for similar base colors. O for a connected patch."),
        ("3D selection", "X opens a box or sphere. In Move, click a surface to place it."),
        ("Volume handles", "T moves, U resizes, Y turns a box. Alt + wheel scales."),
        ("Volume depth", "Ctrl + drag in Move. Shift centers a resize or snaps a turn."),
        ("Inside / outside", "Enter / Shift + Enter. I inverts. Esc exits the tool."),
        ("Selection modes", "Shift adds, Ctrl subtracts, both intersect."),
        ("X-ray", "N to reach through surfaces. Choose centers or footprints."),
        ("All / none / invert", "Ctrl + A / Ctrl + D / I. Applies to the active layer."),
        ("Protect / unlock", "H locks the selection. Shift + H unlocks the layer’s splats."),
        ("Hide / delete", "Ctrl + H / Delete. Use Reveal or Restore deleted to recover."),
        ("Transform splats", "Outside the volume tool, T moves, Y rotates and U scales."),
        ("Measure & align", "M. Choose two points for a line or three for a plane."),
        ("Apply / cancel", "Enter / Esc. Switching tools applies the preview."),
        ("Undo / redo", "Ctrl + Z / Ctrl + Shift + Z or Ctrl + Y."),
        ("Save an edit", "Ctrl + S keeps layers, visibility, locks and recoverable deletions."),
        ("Export", "Ctrl + E. Choose PLY or SPLAT and optionally only the selection."),
    )
    for name, items in (("Navigation and files", navigation), ("Splat editor", editing)):
        page = QWidget()
        table = vbox(page, 7, (14, 12, 14, 12))
        for title, text in items:
            row = hbox(space=16)
            key_label = label(title, "Info")
            key_label.setFixedWidth(143)
            row.addWidget(key_label)
            row.addWidget(label(text, wrap=True), 1)
            table.addLayout(row)
        table.addStretch()
        tabs.addTab(scroll(page), name)
    tabs.setCurrentIndex(1 if parent.active_tab == 2 else 0)
    dialog.resize(min(660, parent.width() - 20), min(662, parent.height() - 36))
    layout.addWidget(button("Close", dialog.accept))
    dialog.exec()
    dialog.deleteLater()


def show_about(parent, gpu_name, show_notices):
    """Report the active renderer and provide access to the packaged notices."""
    dialog = QDialog(parent)
    dialog.setWindowTitle("About Warp")
    dialog.setFixedWidth(418)
    layout = vbox(dialog, 12, (22, 22, 22, 22))
    line = hbox(space=11)
    line.addWidget(glyph("mark", size=51))
    line.addWidget(label("Warp", "Welcome"))
    line.addStretch()
    line.addWidget(label(VERSION, "Badge"))
    layout.addLayout(line)
    layout.addWidget(label(FULL_NAME, "Field", wrap=True))
    layout.addWidget(
        label(
            "A local workspace for reconstructing scans, editing Gaussian splats and inspecting recovered cameras.",
            "Field",
            wrap=True,
        )
    )
    layout.addWidget(
        label(
            "Cameras    Warp camera solver\nFeatures    COLMAP 4.2.1\nTraining     Warpspeed (CUDA) / Brush 0.3.0\nViewport   "
            + (gpu_name or "OpenGL 4.3"),
            "Muted",
            wrap=True,
        )
    )
    layout.addWidget(
        label(
            "Experimental fixed-lens reconstruction. Camera scale is relative unless you establish a metric reference.",
            "Note",
            wrap=True,
        )
    )
    layout.addWidget(button("Third-party notices", show_notices, "file"))
    layout.addWidget(button("Close", dialog.accept, kind="Primary"))
    dialog.exec()
    dialog.deleteLater()
