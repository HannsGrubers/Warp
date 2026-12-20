"""Assemble the Windows runtime from exact upstream archives using the standard library.

The build uses the same lock as the installed application. The executable
contains Warp, a private Python interpreter and this installer. Other binaries
come from their publishers and are never copied from a developer's machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from zipfile import ZipFile

LOCK = Path(__file__).with_name("runtime.lock.json")
HOSTS = {"www.python.org", "github.com", "files.pythonhosted.org"}
DESTINATIONS = {
    "python": "runtime",
    "tool": "tools",
    "app": "runtime/Lib/site-packages",
    "gpu": "gpu",
    "mcp": "runtime/mcp",
}
# Only the desktop and image modules used by the application are installed.
QT_MODULES = {"Core", "Gui", "Widgets", "OpenGL", "OpenGLWidgets", "Svg", "Network", "DBus"}
QT_FILES = {f"Qt6{name}.dll" for name in QT_MODULES} | {f"Qt{name}.pyd" for name in QT_MODULES}
QT_PLUGINS = {"platforms", "imageformats", "iconengines", "styles"}
WIN32 = {
    "win32/_win32sysloader.pyd",
    "win32/win32api.pyd",
    "win32/win32file.pyd",
    "win32/win32job.pyd",
    "win32/win32pipe.pyd",
    "win32/win32security.pyd",
    "win32/win32crypt.pyd",
    "win32/win32event.pyd",
    "win32/win32process.pyd",
    "win32/lib/pywintypes.py",
    "win32/lib/win32con.py",
    "win32/lib/win32timezone.py",
    "pywin32_system32/pywintypes312.dll",
}


def packages():
    """Use only the release lock. No package manager or dependency resolution runs at startup."""
    rows = json.loads(LOCK.read_text("utf-8"))
    seen = set()
    for row in rows:
        url = urlsplit(row["url"])
        name = url.path.rsplit("/", 1)[-1]
        if (
            url.scheme != "https"
            or url.netloc not in HOSTS
            or url.query
            or url.fragment
            or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.+-]*\.(?:zip|whl)", name)
            or name.casefold() in seen
            or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"])
            or row["group"] not in DESTINATIONS
            or not 0 < row["bytes"] < 1024**3
        ):
            raise ValueError(f"Invalid dependency entry for {row['name']}")
        seen.add(name.casefold())
        row["filename"] = name
    return rows


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified(path, entry):
    return (
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == entry["bytes"]
        and sha(path) == entry["sha256"]
    )


class Progress:
    """Serialize coarse progress updates from parallel downloads for the Windows launcher."""

    def __init__(self, rows):
        self.total = sum(p["bytes"] for p in rows)
        self.received = {}
        self.last = -1
        self.lock = threading.Lock()

    def update(self, entry, size):
        with self.lock:
            self.received[entry["name"]] = size
            percent = int(sum(self.received.values()) * 80 / self.total)
            if percent > self.last:
                self.last = percent
                print(
                    f"{percent} Preparing packages  {sum(self.received.values()) // 2**20} / {self.total // 2**20} MiB",
                    flush=True,
                )


def fetch(entry, cache, offline, progress):
    """A partial download is never installed or treated as a verified cache hit."""
    target = cache / entry["filename"]
    size = entry["bytes"]
    if verified(target, entry):
        progress.update(entry, size)
        return target
    if offline:
        raise ValueError(f"Missing or damaged offline package {target.name}")
    cache.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            req = urllib.request.Request(entry["url"], headers={"User-Agent": "Warp-Windows-Setup"})
            with tempfile.TemporaryDirectory(dir=cache) as scratch:
                tmp = Path(scratch) / "download"
                with urllib.request.urlopen(req, timeout=90) as response, tmp.open("xb") as output:
                    if urlsplit(response.geturl()).scheme != "https":
                        raise ValueError("An insecure download redirect was refused")
                    while block := response.read(1024 * 512):
                        if output.tell() + len(block) > size:
                            raise ValueError(f"Unexpected download size for {target.name}")
                        output.write(block)
                        progress.update(entry, output.tell())
                if not verified(tmp, entry):
                    raise OSError(f"Size or SHA-256 mismatch for {target.name}")
                os.replace(tmp, target)
                return target
        except OSError as exc:
            if attempt == 2:
                raise OSError(
                    f"Could not download {target.name} from {urlsplit(entry['url']).netloc}. {exc}"
                ) from exc
            time.sleep(2**attempt)
    raise RuntimeError("Download attempts exhausted")


def obtain(rows, cache, offline=False):
    """Do not start extraction until every requested archive has passed verification."""
    progress = Progress(rows)
    with ThreadPoolExecutor(max_workers=5) as pool:
        return list(pool.map(lambda row: fetch(row, cache, offline, progress), rows))


def safe_member(name):
    """Treat archive paths as relative POSIX paths and reject Windows path tricks."""
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe archive path {name!r}")
    for part in path.parts:
        if part in (".", "..") or part != part.rstrip(" .") or Path(part).is_reserved():
            raise ValueError(f"Unsafe member {name!r}")
    return path


def include_qt(path):
    if path.parts[0] != "PySide6":
        return False
    if len(path.parts) == 2:
        return (
            path.suffix == ".py"
            or path.name in QT_FILES
            or path.name in ("pyside6.abi3.dll", "qt.conf")
            or path.name.startswith(("vcruntime", "msvcp", "concrt"))
        )
    if path.parts[1] == "plugins":
        return path.parts[2] in QT_PLUGINS and path.name != "qpdf.dll"
    return path.parts[1] == "support"


def member(entry, name):
    """Return a destination within one dependency group, or None for unused components."""
    p = safe_member(name)
    group, package = entry["group"], entry["name"]
    if group == "python":
        # The application supplies its own isolated module search path.
        return None if name == "python312._pth" else p
    if group == "tool":
        if package == "brush_app":
            return p if name == "brush_app.exe" else None
        if package == "colmap" and p.parent.as_posix() == "bin":
            if name == "bin/colmap.exe" or (
                p.suffix == ".dll" and p.name != "onnxruntime_providers_cuda.dll"
            ):
                return PurePosixPath("colmap") / p
        return None
    if p.parts[0].endswith(".dist-info"):
        return (
            p
            if p.name in {"METADATA", "WHEEL", "top_level.txt", "entry_points.txt"}
            or "licenses" in p.parts
            or p.name.lower().startswith(("license", "copying", "notice"))
            else None
        )
    if {"tests", "test", "testing_data", "__pycache__", ".metadata"}.intersection(p.parts):
        return None
    if p.suffix.lower() in {".lib", ".pdb", ".pyc", ".pyi", ".exp", ".exe", ".pth", ".whl"}:
        return None
    if group == "gpu":
        # CuPy invokes NVRTC on demand. Keep extensionless C++ headers, too.
        if p.name.endswith(".alt.dll"):
            return None
        if p.parent.as_posix() == "nvidia/cuda_nvrtc/bin":
            return PurePosixPath("nvidia/cuda_runtime/bin") / p.name
        return p
    if package == "pywin32":
        return p if name in WIN32 else None
    if package == "PySide6_Essentials":
        return p if include_qt(p) else None
    if p.suffix == ".h" or p.parts[0].endswith((".data", "-stubs")):
        return None
    return p


def install_archive(entry, source, target):
    """Read the hash and the archive from the same handle. Never run a wheel's setup code."""
    root = (target / DESTINATIONS[entry["group"]]).resolve()
    if not root.is_relative_to(target.resolve()):
        raise ValueError("Package destination escapes the application")
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
            raise ValueError(f"Package changed before installation: {source.name}")
        stream.seek(0)
        with ZipFile(stream) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                path = member(entry, info.filename)
                if path is None:
                    continue
                dest = root / path
                if not dest.resolve().is_relative_to(root):
                    raise ValueError("Unsafe extraction path")
                dest.parent.mkdir(exist_ok=True, parents=True)
                if dest.exists():
                    # Namespace packages occasionally supply the same empty initializer.
                    if (
                        not dest.is_file()
                        or dest.stat().st_size != info.file_size
                        or z.read(info) != dest.read_bytes()
                    ):
                        raise ValueError(f"Conflicting package files for {path}")
                    continue
                with z.open(info) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out, 1024 * 256)


def install(target, cache, offline):
    rows = [e for e in packages() if e["group"] != "python"]
    sources = obtain(rows, cache, offline)
    for i, (entry, archive) in enumerate(zip(rows, sources, strict=True)):
        print(f"{80 + i * 19 // len(rows)} Installing {entry['name']}", flush=True)
        install_archive(entry, archive, target)
    for name in (
        "tools/brush_app.exe",
        "tools/colmap/bin/colmap.exe",
        "gpu/nvidia/cuda_runtime/bin/cudart64_12.dll",
        "gpu/nvidia/cuda_runtime/bin/nvrtc64_120_0.dll",
        "gpu/nvidia/cuda_runtime/bin/nvrtc-builtins64_129.dll",
    ):
        if not (target / name).is_file():
            raise RuntimeError(f"Missing required runtime file {name}")
    print("100 Runtime installed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    try:
        install(LOCK.parent, args.cache, args.offline)
    except Exception as exc:
        print(str(exc), file=sys.stderr, flush=True)
        raise SystemExit(1) from None
