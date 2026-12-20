"""Compile the Windows x64 worker using the .NET Framework compiler."""

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "PoseWorker.cs"
EXE = HERE / "WarpPoseWorker.exe"
STAMP = HERE / "build.sha256"


def digest(path):
    """Hash the complete source or executable for the compilation stamp."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure(force=False):
    """Reuse a matching source/binary pair or compile to a temporary directory before replacing it."""
    if not force and EXE.is_file() and STAMP.is_file():
        if STAMP.read_text().split() == [digest(SOURCE), digest(EXE)]:
            return EXE
    compiler = (
        Path(os.environ.get("WINDIR", "C:/Windows"))
        / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    )
    if not compiler.is_file():
        raise FileNotFoundError(f"Missing .NET Framework 64-bit compiler at {compiler}")
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        product = Path(tmp) / EXE.name
        cmd = [
            str(compiler),
            "/nologo",
            "/target:exe",
            "/optimize+",
            "/unsafe+",
            "/platform:x64",
            "/checked-",
            "/out:" + str(product),
            str(SOURCE),
        ]
        build = subprocess.run(
            cmd,
            cwd=HERE,
            creationflags=subprocess.CREATE_NO_WINDOW,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, TMP=tmp, TEMP=tmp),
        )
        if build.returncode:
            raise RuntimeError(build.stdout.decode("utf8", errors="replace"))
        os.replace(product, EXE)
    STAMP.write_text(digest(SOURCE) + "\n" + digest(EXE) + "\n", encoding="ascii")
    return EXE


if __name__ == "__main__":
    print(ensure(force=True))
