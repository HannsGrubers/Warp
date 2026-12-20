"""Queue disk and CPU work without blocking the GUI, and supervise one owned worker."""

from __future__ import annotations

import itertools
import traceback

from job_runner import WorkerRun, gpu_slot
from PySide6.QtCore import QObject, QRunnable, QThread, QThreadPool, Signal, Slot


class Returner(QObject):
    """Deliver a worker result through Qt so the receiving slot runs on the GUI thread."""

    result = Signal(object)


class Task(QRunnable):
    """Short background work item. Retain its callback key until completion."""

    def __init__(self, key, work, out):
        super().__init__()
        self.key = key
        self.work = work
        self.out = out

    def run(self):
        """Report either a value or an exception with traceback through the same signal."""
        try:
            value = (self.key, True, self.work())
        except Exception as exc:
            value = (self.key, False, (str(exc) or type(exc).__name__, traceback.format_exc()))
        self.out.result.emit(value)


class Tasks(QObject):
    """Own short-lived imports, preview reads and exports. Generation has a separate thread."""

    def __init__(self, parent):
        super().__init__(parent)
        self.next = itertools.count()
        self.inflight = {}
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(3)
        self.bus = Returner(self)
        self.bus.result.connect(self.done)

    def post(self, work, success, failure):
        """Store callbacks on the receiver before starting the runnable."""
        task_id = next(self.next)
        self.inflight[task_id] = (success, failure)
        self.pool.start(Task(task_id, work, self.bus))

    @Slot(object)
    def done(self, result):
        """Use the task key to deliver the result even if work finished out of order."""
        key, ok, data = result
        success, failure = self.inflight.pop(key)
        if ok:
            success(data)
        else:
            failure(*data)


class Generation(QThread):
    """Qt bridge for the same supervisor that automation uses."""

    event = Signal(object)

    def __init__(self, parent, folder):
        super().__init__(parent)
        self.runner = WorkerRun(folder, self.event.emit)

    @property
    def cancelled(self):
        return self.runner.cancelled

    @property
    def terminal(self):
        return self.runner.terminal

    def run(self):
        try:
            with gpu_slot() as acquired:
                if not acquired:
                    raise RuntimeError(
                        "The GPU is running another Warp reconstruction. Wait for it to finish or cancel that job."
                    )
                self.runner.run()
        except Exception as exc:
            self.runner.terminal = dict(event="error", text=str(exc))
            self.event.emit(self.runner.terminal)

    def finish_early(self):
        self.runner.finish_early()

    def cancel(self):
        self.runner.cancel()

    def force_stop(self):
        self.runner.force_stop()
