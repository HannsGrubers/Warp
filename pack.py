"""Compile the Windows x64 application and its pose worker from a source checkout.

Only Python 3.12 and the Windows .NET Framework compiler are required to
build. The launcher carries the application, model, notices and Python. All
other packages are obtained separately from their original distributors.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from app.solver.engine.build import ensure
from app.studio_config import VERSION
from dev import runtime

ROOT = Path(__file__).resolve().parent
DEV = ROOT / "dev"
BUILD = ROOT / "build"
RELEASE = ROOT / "Release"
WORKER = "app/solver/engine/WarpPoseWorker.exe"
MODEL = "app/panorama/human_segmentation_pphumanseg_2023mar.onnx"
MODEL_SHA = "552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24"
DOCUMENTS = {"LICENSE", "Quick start.html", "docs/MCP.html"}
GROUPS = {
    "app": {".py", ".cs", ".cu", ".cuh", ".txt"},
    "assets": {".svg", ".ico", ".comp", ".qss", ".vert", ".frag"},
    "notices": {"", ".html", ".rst", ".md", ".txt", ".apache", ".bsd"},
}
REQUIRED = {
    "app/studio.py",
    "app/worker.py",
    "app/warp_mcp.py",
    "app/train_warpspeed.py",
    "app/solver/general.py",
    "app/solver/verify_export.py",
    "app/solver/warp_align/wide_lens.py",
    "app/solver/warp_align/division.py",
    "app/solver/warp_align/video_lens.py",
    "app/solver/engine/build.sha256",
    WORKER,
    MODEL,
    "app/panorama/PP-HumanSeg-LICENSE.txt",
    "docs/MCP.html",
    "notices/index.html",
    "assets/Warp.ico",
    "assets/mark.svg",
    "assets/project.comp",
    "runtime/python.exe",
    "runtime/pythonw.exe",
    "runtime/python312.zip",
    "runtime/License.txt",
    "runtime.py",
    "runtime.lock.json",
} | DOCUMENTS


def check_versions():
    """Keep the application, assembly and Windows manifest on the same release."""
    if os.name != "nt" or sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
        raise RuntimeError("Build on Windows using 64-bit CPython 3.12.")
    version = VERSION + ".0"
    code = (DEV / "Launcher.cs").read_text(encoding="utf8")
    for field in ("AssemblyVersion", "AssemblyFileVersion"):
        if f'{field}("{version}")' not in code:
            raise ValueError(f"Check {field} against {version}")
    identity = ElementTree.parse(DEV / "Warp.manifest").find("{*}assemblyIdentity")
    if identity is None or identity.get("version") != version:
        raise ValueError("Manifest version differs from the app")
    if runtime.sha(ROOT / MODEL) != MODEL_SHA:
        raise ValueError("The bundled human segmentation model changed")


def inputs():
    """Only include known source trees, sample-free assets and two generated worker files."""
    for name in sorted(DOCUMENTS | {MODEL, WORKER, "app/solver/engine/build.sha256"}):
        yield name, ROOT / name
    for directory, suffixes in GROUPS.items():
        for path in sorted((ROOT / directory).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            rel = path.relative_to(ROOT)
            if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                continue
            yield rel.as_posix(), path
    for name in ("runtime.py", "runtime.lock.json"):
        yield name, DEV / name


def stage(target, cache, offline):
    target.mkdir(parents=True)
    for name, src in inputs():
        if src.is_symlink() or not src.resolve().is_relative_to(ROOT):
            raise ValueError(f"Invalid source {src.name}")
        out = target / name
        out.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as stream, out.open("xb") as output:
            shutil.copyfileobj(stream, output)
    rows = [entry for entry in runtime.packages() if entry["group"] == "python"]
    if len(rows) != 1:
        raise ValueError("Expected one embeddable Python package")
    (archive,) = runtime.obtain(rows, cache, offline)
    runtime.install_archive(rows[0], archive, target)
    (target / "runtime/python312._pth").write_text(
        "python312.zip\n.\nLib/site-packages\n../app\n../app/solver\nimport site\n",
        encoding="ascii",
    )
    (target / "runtime/qt.conf").write_text(
        "[Paths]\nPrefix=Lib/site-packages/PySide6\nPlugins=plugins\n", encoding="ascii"
    )


def archive(folder, destination):
    """Check the exact embedded member list before compiling the executable."""
    with zipfile.ZipFile(
        destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=7
    ) as bundle:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(folder).as_posix())
    with zipfile.ZipFile(destination) as check:
        paths = {name.casefold() for name in check.namelist()}
        missing = sorted(name for name in REQUIRED if name.casefold() not in paths)
        if missing or check.testzip() or len(paths) != len(check.namelist()):
            raise ValueError(f"Incomplete or ambiguous archive. Missing {missing}")
    return len(paths)


def compile_launcher(out, asset):
    """Compile a GUI subsystem executable. Also forward stdio when launched as an MCP server."""
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    if not compiler.is_file():
        raise FileNotFoundError("The .NET Framework x64 C# compiler is unavailable.")
    digest = runtime.sha(asset)
    network_size = sum(e["bytes"] for e in runtime.packages() if e["group"] != "python")
    description = out.parent / "Payload.cs"
    description.write_text(
        'internal static class Payload { public const string Sha="' + digest + '"; '
        f"public const int DownloadMiB={(network_size + (1 << 20) - 1) // (1 << 20)}; }}\n",
        encoding="ascii",
    )
    subprocess.run(
        [
            str(compiler),
            "/nologo",
            "/platform:x64",
            "/target:winexe",
            "/optimize+",
            "/codepage:65001",
            "/r:System.IO.Compression.dll",
            "/r:System.Drawing.dll",
            "/r:System.Windows.Forms.dll",
            "/win32manifest:" + str(DEV / "Warp.manifest"),
            "/win32icon:" + str(ROOT / "assets/Warp.ico"),
            "/out:" + str(out),
            "/define:BUNDLE",
            "/resource:" + str(asset) + ",WarpPayload",
            str(DEV / "Launcher.cs"),
            str(description),
        ],
        cwd=ROOT,
        check=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
        env=dict(os.environ, TEMP=str(out.parent), TMP=str(out.parent)),
    )
    with out.open("rb") as stream:
        stream.seek(60)
        stream.seek(struct.unpack("<I", stream.read(4))[0])
        header = stream.read(96)
        if header[:6] != b"PE\x00\x00\x64\x86" or header[92:94] != b"\x02\x00":
            raise ValueError("Expected a 64-bit Windows GUI executable")
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--packages",
        type=Path,
        default=BUILD / "packages",
        help="Directory for verified upstream archives.",
    )
    parser.add_argument(
        "--fetch", action="store_true", help="Also prepare all optional offline installation files."
    )
    parser.add_argument(
        "--offline", action="store_true", help="Fail if any required archive is missing or invalid."
    )
    args = parser.parse_args()
    check_versions()
    cache = args.packages.resolve()
    if args.fetch:
        runtime.obtain(runtime.packages(), cache, args.offline)
    ensure(force=True)
    BUILD.mkdir(exist_ok=True)
    RELEASE.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        folder = Path(tmp)
        stage(folder / "payload", cache, args.offline)
        payload = folder / "components.zip"
        files = archive(folder / "payload", payload)
        exe = folder / "Warp.exe"
        digest = compile_launcher(exe, payload)
        package = dict(
            exe=exe.name,
            version=VERSION,
            files=files,
            bytes=exe.stat().st_size,
            sha256=runtime.sha(exe),
            payload_sha256=digest,
            runtime=f"Warp Runtime/{VERSION}-" + digest[:12],
        )
        checksum = folder / "Warp.exe.sha256"
        checksum.write_text(package["sha256"] + "  Warp.exe\n", encoding="ascii", newline="\n")
        (folder / "package.json").write_text(json.dumps(package, indent=2) + "\n", encoding="utf8")
        for item in (exe, checksum):
            item.replace(RELEASE / item.name)
        for item in (payload, folder / "package.json"):
            item.replace(BUILD / item.name)
    print(json.dumps(package, indent=2))


if __name__ == "__main__":
    main()
