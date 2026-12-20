"""Paths, project format and shared quality presets for the launcher, UI and workers."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

VERSION = "1.15.2"
APP = Path(__file__).resolve().parent
ROOT = APP.parent
BASE = Path(os.environ.get("WARP_HOME", str(ROOT))).resolve()
PROJECTS = BASE / "Projects"
ASSETS = ROOT / "assets"
TOOLS = ROOT / "tools"
PYTHON = ROOT / "runtime" / "python.exe"
if not PYTHON.is_file():
    PYTHON = Path(sys.executable).with_name("python.exe")
SOLVER = APP / "solver"
BRUSH = TOOLS / "brush_app.exe"
COLMAP = TOOLS / "colmap/bin/colmap.exe"
VIDEO_EXTS = {
    ".mp4",
    ".mov",
    ".m4v",
    ".mkv",
    ".avi",
    ".webm",
    ".mts",
    ".m2ts",
    ".mpg",
    ".mpeg",
    ".wmv",
}
MODEL_EXTS = {".ply", ".splat"}
PROJECT_EXTS = {".warp"}
MAGIC = "Warp scene"
SCENE_FORMATS = (MAGIC,)
FULL_NAME = "Warp Aligns and Reconstructs Places"
PROJECT_NAMES = ("project.warp",)


def project_file(folder):
    """Resolve the project record for a dropped folder."""
    return folder / PROJECT_NAMES[0]


PRESETS = {
    "Preview": dict(steps=1000, cap=200000, resolution=1280, degree=2, interval=250),
    "Balanced": dict(steps=6000, cap=600000, resolution=1920, degree=3, interval=500),
    "Fine": dict(steps=12000, cap=600000, resolution=1920, degree=3, interval=250),
}


def json_read(path):
    """Read a project record, allowing an optional UTF-8 byte order mark."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


# A checkpoint notification can cause the preview to read project.warp just as
# the worker publishes its final status. Windows may deny a replace while a
# reader holds the old file open. Bound the extra wait to 630 ms in total.
_REPLACE_DELAYS = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32)
_WINDOWS_LOCK_ERRORS = {5, 32, 33}  # Access denied, sharing violation, lock violation.


def _publish_record(temporary, path):
    """Retry a transient sharing conflict without opening or truncating the destination."""
    for delay in _REPLACE_DELAYS:
        try:
            os.replace(temporary, path)
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in _WINDOWS_LOCK_ERRORS:
                raise
            time.sleep(delay)
    # Let the final exception reach the worker. Its previous record is still intact.
    os.replace(temporary, path)


def json_write(path, obj):
    """Flush a complete sibling file and atomically replace the visible record on the same volume."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".update-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        _publish_record(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def create_job(parent, job):
    """Reserve a unique timestamped directory and snapshot the submitted settings."""
    parent = Path(parent).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now()
    label = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", job["name"]).strip(" .")[:48] or "Scene"
    stem = label + "  " + stamp.strftime("%Y-%m-%d  %H%M%S")
    for attempt in range(1000):
        folder = parent / (stem if not attempt else f"{stem} ({attempt})")
        try:
            folder.mkdir()
            break
        except FileExistsError:
            pass
    else:
        raise FileExistsError("Please choose a different project location.")
    job = dict(
        job, name=label, version=VERSION, created=stamp.astimezone().isoformat(timespec="seconds")
    )
    json_write(folder / "job.json", job)
    return folder


def local_member(project, relative):
    """Projects can only refer to files in their directory tree. No executable commands."""
    folder = Path(project).resolve().parent
    if (
        not isinstance(relative, str)
        or not relative
        or ":" in relative
        or relative.startswith(("\\", "/"))
    ):
        raise ValueError("Invalid scene file path.")
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder):
        raise ValueError("A project file must stay in its scene folder.")
    return path


def project_info(path):
    """Open a completed Warp scene and check every referenced member path."""
    path = Path(path).resolve()
    if path.stat().st_size > 2_000_000:
        raise ValueError("The project record is unexpectedly large.")
    obj = json_read(path)
    if (
        not isinstance(obj, dict)
        or obj.get("format") not in SCENE_FORMATS
        or obj.get("schema") != 1
    ):
        raise ValueError("Choose a supported Warp project.")
    for k in (
        "model",
        "cameras",
        "camera_csv",
        "images",
        "dataset",
        "coverage_file",
        "panorama_path",
        "previews",
    ):
        if obj.get(k):
            local_member(path, obj[k])
    if not obj.get("model"):
        raise ValueError("No complete splat has been saved for this project yet.")
    return obj


def elapsed(seconds):
    """Format a duration for the status bar, truncating fractional seconds."""
    t = int(max(seconds, 0))
    return (
        f"{t // 3600:d}:{t // 60 % 60:02d}:{t % 60:02d}"
        if t >= 3600
        else f"{t // 60:02d}:{t % 60:02d}"
    )


def human(n):
    """Show a file size in powers of 1,024 for UI estimates."""
    n = float(n)
    for suffix in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or suffix == "TB":
            return f"{n:.1f} {suffix}"
        n /= 1024
