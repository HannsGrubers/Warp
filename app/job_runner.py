"""Qt-free supervision of one Warp worker and exclusive admission to its GPU.

A worker always watches the actual owner, either Studio or the headless host.
The transient MCP adapter never owns its stdout or its process lifetime.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import time
import traceback
from collections import deque
from contextlib import contextmanager
from ctypes import wintypes as wt
from pathlib import Path

from studio_config import APP, PYTHON, json_read, json_write


def _created(kernel, handle):
    """Use the native FILETIME to distinguish a recycled process identifier."""
    values = [wt.FILETIME() for _ in range(4)]
    kernel.GetProcessTimes.argtypes = [wt.HANDLE] + [ctypes.POINTER(wt.FILETIME)] * 4
    if not kernel.GetProcessTimes(handle, *(ctypes.byref(v) for v in values)):
        raise ctypes.WinError(ctypes.get_last_error())
    return str((values[0].dwHighDateTime << 32) + values[0].dwLowDateTime)


def identity(process):
    return dict(
        worker_pid=process.pid,
        worker_created=_created(
            ctypes.WinDLL("kernel32", use_last_error=True), int(process._handle)
        ),
    )


def previous_worker_exited(record):
    """Wait for containment to finish on host restart. Never kill by stored PID."""
    if not record.get("worker_pid") or not record.get("worker_created"):
        return True
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    kernel.OpenProcess.restype = wt.HANDLE
    kernel.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    handle = kernel.OpenProcess(0x00100000 | 0x1000, False, record["worker_pid"])
    if not handle:
        # ERROR_INVALID_PARAMETER means no such process. Access denied is
        # inconclusive and must never justify signaling another process.
        return ctypes.get_last_error() == 87
    try:
        if _created(kernel, handle) != record["worker_created"]:
            return True
        return kernel.WaitForSingleObject(handle, 5000) == 0
    finally:
        kernel.CloseHandle(handle)


@contextmanager
def gpu_slot():
    """Use one cross-process lane for Warp's current single-device training path."""
    if os.name != "nt":
        yield True
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wt.BOOL, wt.LPCWSTR]
    kernel.CreateMutexW.restype = wt.HANDLE
    kernel.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    kernel.WaitForSingleObject.restype = wt.DWORD
    kernel.CloseHandle.argtypes = kernel.ReleaseMutex.argtypes = [wt.HANDLE]
    handle = kernel.CreateMutexW(None, False, r"Global\Warp.Reconstruction.GPU0")
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    acquired = False
    try:
        result = kernel.WaitForSingleObject(handle, 0)
        acquired = result in (0, 128)
        if not acquired and result != 258:
            raise ctypes.WinError(ctypes.get_last_error())
        yield acquired
    finally:
        if acquired:
            kernel.ReleaseMutex(handle)
        kernel.CloseHandle(handle)


class WorkerRun:
    """Drain an owned worker's event stream continuously, even without a client."""

    def __init__(self, folder, emit, spawned=None):
        self.emit = emit
        self.spawned = spawned
        self.folder = Path(folder)
        self.proc = None
        self.cancelled = False
        self.start_at = time.perf_counter()
        self.terminal = None
        # The complete stream goes to worker.log. A long manual run only needs
        # its final lines in memory to explain an unexpected process exit.
        self.output = deque(maxlen=4)
        self.return_code = None

    def run(self):
        """Drain the child pipe throughout the job and always surface a terminal event."""
        try:
            args = [
                str(PYTHON),
                "-B",
                "-u",
                str(APP / "worker.py"),
                str(self.folder),
                str(os.getpid()),
            ]
            env = dict(
                os.environ,
                PYTHONDONTWRITEBYTECODE="1",
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                PYTHONIOENCODING="utf-8",
            )
            for key in (
                "QT_PLUGIN_PATH",
                "QT_QPA_PLATFORM_PLUGIN_PATH",
                "PYTHONHOME",
                "PYTHONPATH",
            ):
                env.pop(key, None)
            child = subprocess.Popen(
                args,
                cwd=self.folder,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env=env,
            )
            self.proc = child
            if self.spawned:
                self.spawned(child)
            with child.stdout as stdout, (self.folder / "worker.log").open("wb") as log:
                for raw in stdout:
                    log.write(raw)
                    log.flush()
                    text = raw.decode("utf8", "replace").rstrip()
                    try:
                        record = json.loads(text)
                        if not isinstance(record, dict) or "event" not in record:
                            raise ValueError()
                    except ValueError:
                        record = dict(
                            event="log", text=text, elapsed=time.perf_counter() - self.start_at
                        )
                    self.output.append(text)
                    if record["event"] in ("cancelled", "error", "complete"):
                        self.terminal = record
                    self.emit(record)
            self.return_code = child.wait()
        except Exception:
            self.output.append(traceback.format_exc())
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait()
        # A killed or crashed worker cannot send its final event. Preserve the last saved checkpoint.
        if self.terminal is None:
            if self.cancelled:
                self.terminal = dict(event="cancelled", text="Generation cancelled.")
                path = self.folder / "project.warp"
                if path.is_file():
                    try:
                        state = json_read(path)
                        state["status"] = "cancelled"
                        json_write(path, state)
                    except (OSError, ValueError):
                        pass
            else:
                self.terminal = dict(
                    event="error",
                    text="The reconstruction worker closed unexpectedly.\n"
                    + "\n".join(self.output)[-900:],
                )
            self.emit(self.terminal)

    def finish_early(self):
        """Ask for a usable checkpoint. The trainer decides the next safe boundary."""
        (self.folder / "finish.request").touch()

    def cancel(self):
        """Signal cooperative cancellation before resorting to process termination."""
        self.cancelled = True
        try:
            (self.folder / "cancel.request").touch()
        except OSError:
            self.force_stop()

    def force_stop(self):
        """Terminate a still-running child only after an explicit cancellation request."""
        child = self.proc
        if self.cancelled and child is not None and child.poll() is None:
            child.terminate()
