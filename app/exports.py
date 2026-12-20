"""Safe one-file exports. Overwrites require an explicit Save As decision."""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
from pathlib import Path

from scene import selection
from splat_io import export_cloud


def file_tag(path):
    """Identify the selected destination so a concurrent replacement can be detected."""
    if path.is_symlink():
        raise ValueError("Choose a regular file, not a symbolic link.")
    if path.exists():
        if not path.is_file():
            raise ValueError("Choose a file name.")
        stat = path.stat()
        return (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return None


def publish(path, tag, write):
    """Write into a private directory on the same disk, then commit the complete output."""
    dst = Path(path)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".warp-export-") as folder:
        temp = Path(folder) / dst.name
        write(temp)
        if not temp.is_file() or temp.stat().st_size == 0:
            raise RuntimeError("The export did not finish.")
        if file_tag(dst) != tag:
            raise FileExistsError("The selected destination changed. Please save again.")
        if tag is None:
            os.rename(temp, dst)
        else:
            os.replace(temp, dst)
    return dst


def zip_data(scene, target):
    """Archive the exact verified binary model and the images referenced by its cameras."""
    root = scene.asset("dataset")
    if not root or not scene.cameras:
        raise ValueError("This scene has no training dataset.")
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for part in [
            Path("sparse/0") / f for f in ("cameras.bin", "images.bin", "points3D.bin")
        ] + [Path("images") / name for name in scene.cameras.names]:
            src = root / part
            if not src.resolve().is_relative_to(root.resolve()) or not src.is_file():
                raise FileNotFoundError("Missing dataset file " + str(part))
            archive.write(src, part.as_posix())


def write_export(
    scene,
    kind,
    path,
    tag=None,
    bounds=None,
    threshold=0.0,
    image=None,
    surface_limit=0.0,
    exclude_estimated=False,
    selected_only=False,
):
    """Select the writer for the requested format and publish only after a complete write."""
    dest = Path(path)
    if not dest.name or ":" in dest.name or dest.is_reserved():
        raise ValueError("Choose a regular local file.")
    ext = "csv" if kind == "coverage" else kind
    if dest.suffix.lower() != "." + ext:
        raise ValueError("The extension must be ." + ext)
    originals = [
        scene.path,
        scene.cloud.path,
        scene.asset("camera_csv"),
        scene.asset("cameras"),
        scene.asset("coverage_file"),
        scene.asset("panorama_path"),
    ]
    doc = getattr(scene, "edits", None)
    if doc:
        originals.extend(doc.sources)
        originals.append(doc.path)
    if dest.resolve() in (p.resolve() for p in originals if p is not None):
        raise ValueError("Choose a new name to preserve the original scene files.")

    def write(temp):
        if kind in ("ply", "splat"):
            indices = selection(
                scene, bounds, threshold, surface_limit, exclude_estimated, selected_only
            )
            export_cloud(scene.cloud, temp, indices)
        elif kind in ("csv", "npz", "coverage"):
            src = scene.asset(
                {"csv": "camera_csv", "npz": "cameras", "coverage": "coverage_file"}[kind]
            )
            if not src or not src.is_file():
                raise ValueError("No camera file is available in this project.")
            shutil.copyfile(src, temp)
        elif kind == "zip":
            zip_data(scene, temp)
        elif kind == "png":
            if image is None or not image.save(str(temp), "PNG"):
                raise OSError("The PNG could not be saved.")
        else:
            raise ValueError("Unknown export type.")

    return publish(dest, tag, write)
