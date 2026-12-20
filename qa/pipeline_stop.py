"""Cancel a video job at two boundaries and verify the launched child processes exit.

Run with the packaged Python and a solvable, ordinary landscape or portrait video.
The caller supplies an empty output directory. No existing projects are opened.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
from ctypes import wintypes as wt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from workspace import close_window, isolated_home, open_window, prepare_video, wait_for


def worker_exited(pid: int) -> bool:
    """Wait only on the exact process ID reported by this job. Never signal it."""
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    api.OpenProcess.restype = wt.HANDLE
    api.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    api.WaitForSingleObject.restype = wt.DWORD
    api.CloseHandle.argtypes = [wt.HANDLE]
    handle = api.OpenProcess(0x00100000, False, pid)
    if not handle:
        # ERROR_INVALID_PARAMETER means no such process exists.
        if ctypes.get_last_error() == 87:
            return True
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return api.WaitForSingleObject(handle, 5000) == 0
    finally:
        api.CloseHandle(handle)


def launched(file: Path):
    if not file.is_file():
        return []
    # A concurrent writer may have only partially emitted the last JSON line.
    complete = file.read_bytes().split(b"\n")[:-1]
    return [evt for line in complete if (evt := json.loads(line))["event"] == "started"]


def check(app, window, video, boundary):
    job = prepare_video(app, window, video, 240, None)
    assert job["mode"] == "auto" and job["final_only"]
    window.generate()
    root = window._job_folder
    file = root / "logs/events.jsonl"

    def reached():
        return window.generation is None or any(x["text"] == boundary for x in launched(file))

    wait_for(app, window, reached, boundary, 180)
    assert window.generation is not None
    start = next(e for e in launched(file) if e["text"] == boundary)
    assert start["stage"] == ("prepare" if boundary == "features_1" else "cameras")
    window.cancel_job(confirmed=True)
    wait_for(app, window, lambda: window.generation is None, "cancel", 25)
    info = json.loads((root / "project.warp").read_text(encoding="utf8"))
    assert info["status"] == "cancelled", info["status"]
    assert not list((root / "models").glob("*.ply"))
    assert not (root / "scene/verified.json").exists()
    children = launched(file)
    assert all(worker_exited(x["pid"]) for x in children)
    return dict(phase=boundary, child_count=len(children), status=info["status"], all_exited=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("video", type=Path)
    cli.add_argument("output", type=Path)
    options = cli.parse_args()
    home = isolated_home(options.output)
    app, window = open_window()
    try:
        results = []
        for key in ("features_1", "warpspeed"):
            result = check(app, window, options.video, key)
            results.append(result)
            print(result, flush=True)
    finally:
        close_window(app, window)
    (home / "cancellation.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
