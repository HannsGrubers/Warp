"""Desktop controls for the optional local MCP profile.

Studio never imports the SDK. Its status and lifecycle commands run in separate
windowless processes and cannot block navigation on the Qt thread.
"""

from __future__ import annotations

import json
import os
import subprocess
import time

from automation.policy import Problem, profile_file, provision, read_profile, registration
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QLineEdit
from shiboken6 import isValid

from studio_config import APP, BASE, PYTHON
from ui import WrappedText, button, glyph, hbox, label, pair, separator, vbox


def control(mode):
    return [str(PYTHON), "-B", "-u", str(APP / "warp_mcp.py"), mode, "--profile", "local"]


def status():
    process = subprocess.run(
        control("--mcp-status"),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
        timeout=12,
        cwd=APP,
    )
    if not process.returncode:
        return "Running"
    if b"HOST_VERSION" in process.stderr:
        return "Restart required"
    if b"HOST_UNAVAILABLE" in process.stderr:
        return "Stopped"
    raise RuntimeError("Check the profile paths and installed runtime.")


def manage(action):
    if action == "create":
        provision("local")
    elif action == "start":
        child = subprocess.Popen(
            control("--job-host"),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
            cwd=APP,
            close_fds=True,
        )
        for _ in range(24):
            time.sleep(0.25)
            if child.poll() is not None:
                break
            if (read_profile("local").state / "local.host.json").is_file():
                break
    elif action == "stop":
        child = subprocess.run(
            control("--stop-job-host"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
            timeout=14,
            cwd=APP,
        )
        if child.returncode:
            if b"BUSY" in child.stderr:
                raise RuntimeError("Finish or cancel active jobs before stopping the host.")
            raise RuntimeError("Unable to stop the local host. Check its status.")
        for _ in range(30):
            if not (read_profile("local").state / "local.host.json").exists():
                break
            time.sleep(0.1)
    return status()


class WorkflowDialog(QDialog):
    """Optional setup for people who configure a client from the desktop."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Warp · MCP workflows")
        self.setFixedWidth(530)
        self.studio = parent
        self.setAttribute(Qt.WA_DeleteOnClose)
        layout = vbox(self, 11, (19, 18, 19, 17))
        heading = hbox(space=10)
        heading.addWidget(glyph("mark", size=28))
        heading.addWidget(label("MCP workflows", "Title"))
        heading.addStretch()
        self.indicator = label("Local", "Info")
        heading.addWidget(self.indicator)
        layout.addLayout(heading)
        layout.addWidget(
            label(
                "Connect a local MCP client to generate or convert splats without a Warp window. Jobs can continue after you close the client or Studio.",
                "Field",
                wrap=True,
            )
        )
        layout.addWidget(separator(False))
        self.paths = []
        for name in ("Input", "Output"):
            row = hbox(space=8)
            title = label(name, "Muted")
            title.setFixedWidth(50)
            row.addWidget(title)
            field = QLineEdit()
            field.setReadOnly(True)
            field.setAccessibleName(name + " folder")
            row.addWidget(field, 1)
            self.paths.append(field)
            row.addWidget(button("Open", lambda f=field: self.open_folder(f), "folder", "Flat"))
            layout.addLayout(row)
        self.refresh_paths()
        self.note = WrappedText()
        self.note.setText(
            "The local profile grants access to these folders. Keep private captures outside the input folder."
        )
        layout.addWidget(self.note)
        self.start = button("Start host", lambda: self.request("start"), "play", "Primary")
        self.stop = button("Stop host", lambda: self.request("stop"), "stop")
        self.refresh = button("Refresh", lambda: self.request("status"), "history")
        self.create = button(
            "Create local profile", lambda: self.request("create"), "add", "Primary"
        )
        layout.addWidget(self.create)
        layout.addWidget(pair(self.start, self.stop, self.refresh))
        layout.addWidget(label("Client connection", "Title"))
        self.command = QLineEdit(str(BASE / "Warp.exe"))
        self.command.setAccessibleName("MCP server command")
        self.command.setReadOnly(True)
        self.command.setCursorPosition(0)
        self.command.setToolTip(self.command.text())
        layout.addWidget(self.command)
        layout.addWidget(label("Arguments     --mcp  --profile  local", "Info"))
        self.copy = button("Copy client JSON", self.copy_config, "copy")
        layout.addWidget(
            pair(self.copy, button("Open profile folder", self.open_profiles, "folder"))
        )
        layout.addWidget(
            label(
                "Start the host first if your client stops its child processes on exit. Disconnect clients before stopping the host. Existing projects remain separate.",
                "Note",
                wrap=True,
            )
        )
        layout.addWidget(separator(False))
        layout.addWidget(
            pair(
                button(
                    "Setup guide", lambda: parent.show_document("docs/MCP.html"), "info", "Flat"
                ),
                button("Close", self.reject),
            )
        )
        for b in self.findChildren(type(self.start)):
            b.setAutoDefault(False)
        self.set_state("No profile")
        if profile_file("local").is_file():
            self.request("status")

    def refresh_paths(self):
        self.folders = {}
        if profile_file("local").is_file():
            try:
                profile = read_profile("local")
                self.folders = {
                    0: profile.inputs.get("captures"),
                    1: profile.outputs.get("results"),
                }
            except (Problem, OSError, ValueError, RuntimeError, TypeError):
                self.folders = {}
        for i, field in enumerate(self.paths):
            default = BASE / "Automation" / "local" / ("Inbox" if i == 0 else "Results")
            path = self.folders.get(i) if self.folders else default
            field.setText(str(path) if path else "Custom aliases in profile")
            field.setCursorPosition(len(field.text()))
            field.setToolTip(field.text())

    def open_folder(self, field):
        path = self.folders.get(self.paths.index(field))
        if path and path.is_dir():
            os.startfile(str(path))
        else:
            self.note.setText("Create the profile or check the custom folder aliases.")

    def open_profiles(self):
        folder = profile_file("local").parent
        if folder.is_dir():
            os.startfile(str(folder))
        else:
            self.note.setText("Create the local profile first.")

    def copy_config(self):
        QApplication.clipboard().setText(json.dumps(registration(), ensure_ascii=False, indent=2))
        self.note.setText(
            "Copied the local command and arguments. Paste them into your trusted MCP client."
        )

    def set_state(self, state):
        self.indicator.setText(state)
        exists = profile_file("local").is_file()
        self.create.setVisible(not exists)
        self.start.setVisible(exists)
        self.stop.setVisible(exists)
        self.refresh.setVisible(exists)
        self.start.setEnabled(state == "Stopped")
        self.stop.setEnabled(state in ("Running", "Restart required"))
        self.refresh.setEnabled(exists)
        self.copy.setEnabled(exists)
        self.create.setEnabled(True)
        self.refresh_paths()

    def request(self, mode):
        self.indicator.setText("Checking…" if mode == "status" else "Working…")
        for b in (self.start, self.stop, self.create, self.refresh, self.copy):
            b.setEnabled(False)

        def done(state):
            if not isValid(self):
                return
            self.set_state(state)
            self.note.setText(
                "Ready for local workflows. Copy the client configuration below."
                if state == "Running"
                else "Start the local host before connecting. Only configured folders are available."
            )

        def failed(detail, trace):
            if not isValid(self):
                return
            self.set_state("Check profile")
            self.note.setText(detail)

        self.studio.tasks.post(lambda: manage(mode), done, failed)
