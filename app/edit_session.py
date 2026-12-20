"""Manage editor files and transitions without changing reconstruction inputs."""

from __future__ import annotations

from pathlib import Path

from edit_file import save_document
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog, QMessageBox

from exports import file_tag
from splat_io import read_cloud
from studio_config import BASE, VERSION


class EditSession:
    """File actions shared by the Edit workspace, File menu and close handler."""

    def __init__(self, studio):
        self.studio = studio
        self.panel = studio.editor
        self.panel.addRequested.connect(self.add_layer)
        self.panel.changed.connect(self.changed)
        self.panel.modified.connect(self.title)
        self.panel.jump.connect(self.show_group)
        self.panel.volumeActive.connect(lambda volume: studio.hint.setText(self.hint(volume)))

    @staticmethod
    def hint(volume):
        if volume:
            return "Alt + wheel resizes   ·   Enter selects inside   ·   Shift + Enter selects outside   ·   Esc exits"
        return (
            "Middle drag to orbit   ·   Shift adds   ·   Ctrl subtracts   ·   X opens 3D selection"
        )

    def show_group(self, group):
        # Qt queues the layout change when a section expands. Scroll only once
        # the new height is known, keeping the heading visible in short windows.
        def reveal():
            if self.panel.active and group.isVisible():
                area = self.studio.pages[2]
                top = group.y()
                bottom = top + group.height()
                bar = area.verticalScrollBar()
                if bar.value() == 0 and group is self.panel.select_group:
                    return
                if top < bar.value() or bottom > bar.value() + area.viewport().height():
                    bar.setValue(top - 5)

        QTimer.singleShot(0, reveal)

    def keep_tool_visible(self, old_height):
        """Keep a visible transform or measurement panel in reach after a resize."""
        area = self.studio.pages[2]
        if self.studio.height() >= old_height:
            return
        offset = area.verticalScrollBar().value()
        tool = self.studio.canvas.tool
        group = {"measure": self.panel.measure_group, "volume": self.panel.volume_group}.get(
            tool, self.panel.transform_group
        )
        if (
            tool not in ("measure", "volume", "move", "scale", "rotate")
            or not group.head.isChecked()
        ):
            return
        old_bottom = offset + area.viewport().height() + old_height - self.studio.height()
        if offset <= group.y() < old_bottom:
            self.show_group(group)

    def title(self):
        w = self.studio
        doc = w.scene.edits if w.scene else None
        dirty = bool(doc and doc.dirty)
        # Keep the usual workspace label quiet. Reserve its accent for an
        # actual unsaved edit, including when returning from another tab.
        marked = w.active_tab == 2 and dirty
        if bool(w.propBadge.property("unsaved")) != marked:
            w.propBadge.setProperty("unsaved", marked)
            w.propBadge.style().unpolish(w.propBadge)
            w.propBadge.style().polish(w.propBadge)
            w.propBadge.update()
        if not w.scene:
            return
        name = doc.path.stem if doc and doc.path else w.scene.name
        w.setWindowTitle(f"{name}{' *' if dirty else ''}   —   Warp {VERSION}")
        if w.active_tab == 2:
            w.propBadge.setText("UNSAVED" if dirty else "EDIT")
            w.editSave.setText("Save edit" if doc and doc.path else "Save edit as…")

    def changed(self, geometry):
        w = self.studio
        if geometry:
            w.inspector.sync_surface(w.scene)
            w.inspector.sync_training(w.scene)
            if not w.inspector.enabled.isChecked():
                w.inspector.set_bounds(w.scene.low, w.scene.high)
            w.inspector.directional.setEnabled(w.scene.cloud.degree > 0)
            w.check_support()
        self.title()
        w.compute_filter()
        w.sync_buttons()

    def leave(self, again):
        """Resume a requested action after an asynchronous save only on success."""
        self.panel.commit_input()
        w = self.studio
        doc = self.panel.doc
        if not doc or not doc.dirty:
            return True
        if w.diagnostic:
            return False
        answer = QMessageBox.question(
            w,
            "Unsaved edits",
            "Save your editable splat before leaving?\n\nOnly a Warp edit keeps layers, locks and recoverable deletions.",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )
        if answer == QMessageBox.Save:
            self.save(after=again)
        return answer == QMessageBox.Discard

    def add_layer(self, path=None):
        w = self.studio
        if not w.can_open() or not self.panel.available():
            return
        if not self.panel.finish_preview():
            return
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                w,
                "Add a splat layer",
                w.settings.get("open_dir", str(BASE)),
                "Splat layers (*.ply *.splat)",
            )
            if not path:
                return
        path = Path(path).resolve()
        original = w.scene
        w.loading = True
        w.sync_buttons()
        w.status_msg("Reading layer   ·   " + path.name)

        def done(cloud):
            w.loading = False
            w.sync_buttons()
            if w.scene is not original:
                return
            if self.panel.execute(lambda: original.edits.add(cloud)):
                w.settings["open_dir"] = str(path.parent)
                w.status_msg(
                    "Added " + path.name + "   ·   Press period to frame the visible layers.", True
                )

        def failed(detail, trace):
            w.loading = False
            w.sync_buttons()
            w.report_error("Could not add layer", detail, trace)

        w.tasks.post(lambda: read_cloud(path), done, failed)

    def save(self, destination=None, *, save_as=False, after=None):
        w = self.studio
        if not w.can_open() or not w.scene:
            return
        if not self.panel.finish_preview():
            return
        doc = self.panel.document()
        scene = w.scene
        if destination is None and doc.path and not save_as:
            destination = doc.path
        if destination is None:
            directory = Path(
                w.settings.get("edit_dir", w.settings.get("export_dir", scene.path.parent))
            )
            if not directory.is_dir():
                directory = BASE
            name = (
                doc.path.stem
                if doc.path
                else scene.path.stem
                if not scene.cameras
                else scene.path.parent.name
            )
            path, _ = QFileDialog.getSaveFileName(
                w,
                "Save editable splat",
                str(directory / (name + " edit.warpedit")),
                "Warp edit (*.warpedit)",
                options=QFileDialog.DontConfirmOverwrite,
            )
            if not path:
                return
            destination = path
        path = Path(destination).absolute()
        if not path.suffix:
            path = path.with_suffix(".warpedit")
        try:
            if path.suffix.lower() != ".warpedit":
                raise ValueError("Choose a .warpedit name.")
            tag = file_tag(path)
            if tag is not None and (save_as or doc.path != path or tag != doc.disk_tag):
                if w.diagnostic:
                    raise FileExistsError(path)
                if (
                    QMessageBox.question(
                        w,
                        "Replace edit document?",
                        f"Replace {path.name}?",
                        QMessageBox.Yes | QMessageBox.No,
                        QMessageBox.No,
                    )
                    != QMessageBox.Yes
                ):
                    return
            view = w.canvas.nav.state()
            view["camera"] = -1
            up = w.canvas.nav.up.copy()
            views = list(w.inspector.views_data)
        except (OSError, ValueError) as exc:
            w.report_error("Cannot save edits", str(exc))
            return
        w.timeline.stop()
        w.exporting = True
        w.sync_buttons()
        w.status_msg("Saving editable splat   ·   " + path.name)

        def done(result):
            w.exporting = False
            doc.saved = doc.state.revision
            doc.path = path.resolve()
            doc.disk_tag = file_tag(path)
            w.settings["edit_dir"] = str(path.parent)
            w.remember(path)
            self.title()
            w.sync_buttons()
            w.status_msg("Saved edit   ·   " + path.name, True)
            w.saved.emit(str(path))
            if after is not None:
                QTimer.singleShot(0, after)

        def failed(detail, trace):
            w.exporting = False
            w.sync_buttons()
            w.report_error("Could not save edits", detail, trace)

        w.tasks.post(lambda: save_document(scene, path, tag, view, views, up), done, failed)
