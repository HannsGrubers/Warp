"""Read a Warp solve without trusting file names or modifying its project.
Only the required data members are copied, then the normal independent verifier runs again.
"""

import shutil
from pathlib import Path

from studio_config import PROJECT_EXTS, SCENE_FORMATS, json_read, json_write, local_member


def validated(project):
    """Resolve and validate the original dataset before offering a retraining job.

    Check all metadata and constrain each asset to the project. Verification
    after copying separately checks image hashes and reciprocal observations.
    """
    path = Path(project).resolve(strict=True)
    if path.suffix.lower() not in PROJECT_EXTS or path.stat().st_size > 2_000_000:
        raise ValueError("Select a saved .warp project.")
    record = json_read(path)
    if (
        not isinstance(record, dict)
        or record.get("format") not in SCENE_FORMATS
        or record.get("schema") != 1
    ):
        raise ValueError("This is not a supported Warp project.")
    dataset_path = record.get("dataset")
    if not dataset_path:
        raise ValueError(
            "This file contains no training dataset. Choose the project from the original scan folder with images and tracks."
        )
    root = local_member(path, dataset_path)
    if root.name != "input" or root.parent == path.parent:
        raise ValueError("Choose a project with its original verified scene folder.")
    base = root.parent

    def member(name):
        """Look up a required file relative to the selected scene or balanced dataset."""
        target = local_member(path, (base.relative_to(path.parent) / name).as_posix())
        if not target.is_relative_to(base) or not target.is_file():
            raise ValueError(
                f"Cannot reuse this solve. Restore the original {name} beside the camera data."
            )
        return target

    manifest_path = member("images.json")
    if manifest_path.stat().st_size > 4_000_000:
        raise ValueError("Training image manifest is too large.")
    photos = json_read(manifest_path)
    verify = json_read(member("verified.json"))
    names = photos["names"]
    view_count = len(names)
    if (
        not 12 <= view_count <= 3000
        or view_count != verify["images"]
        or view_count != len(photos["hashes"])
    ):
        raise ValueError("The saved training image list is incomplete.")
    if (
        any(
            not isinstance(x, str)
            or not x
            or Path(x).name != x
            or ":" in x
            or x in (".", "..")
            or Path(x).suffix.lower() not in (".jpg", ".jpeg", ".png")
            for x in names
        )
        or len(set(map(str.casefold, names))) != view_count
    ):
        raise ValueError("Invalid or duplicate training image name.")
    height, width = photos["shape"]
    if not all(isinstance(a, int) and 120 <= a <= 4096 for a in [height, width]):
        raise ValueError("Unsupported camera resolution.")
    parts = {
        name: member(name)
        for name in [
            "images.json",
            "cameras.npz",
            "cameras.csv",
            "seed.npz",
            "matches/tracks.npz",
            "input/sparse/0/cameras.bin",
            "input/sparse/0/images.bin",
            "input/sparse/0/points3D.bin",
        ]
    }
    panorama = record.get("panorama")
    if panorama:
        if not isinstance(panorama, dict) or panorama.get("positions", 0) * 6 != view_count:
            raise ValueError("Invalid panorama position count.")
        for key in ("panorama.npz", "panorama.json", "panorama-solve.json"):
            parts[key] = member(key)
        for i in range(view_count // 6):
            key = f"panorama-previews/position_{i:04d}.jpg"
            parts[key] = member(key)
    if photos.get("exclusions") is not None:
        if not panorama or verify.get("exclusions") != photos["exclusions"].get("sha256"):
            raise ValueError("Missing or inconsistent panorama mask verification.")
        parts["exclusions.bin"] = member("exclusions.bin")
    elif verify.get("exclusions"):
        raise ValueError("The saved cameras are missing their exclusion masks.")
    for key in [
        "seed.json",
        "colmap.json",
        "timing.json",
        "coverage.csv",
        "exposure.json",
        "poses/video_lens.json",
        "poses/video_lens.npz",
    ]:
        if (base / key).is_file():
            parts[key] = member(key)
    for key, field in [("coverage.csv", "coverage_file"), ("exposure.json", "exposure_report")]:
        if record.get(field) and key not in parts:
            q = local_member(path, record[field])
            if q.is_file() and q.name == key:
                parts[key] = q
    if base.name == "balanced":
        for key in ["poses/video_lens.json", "poses/video_lens.npz"]:
            q = local_member(path, "scene/" + key)
            if q.is_file():
                parts[key] = q
    images = [member("input/images/" + name) for name in names]
    return path, record, parts, images, photos, verify


def reuse(project, folder, progress, check):
    """Copy the required files into an empty job. Preserve the original verification for comparison."""
    path, record, parts, images, photos, original = validated(project)
    size = sum(f.stat().st_size for f in list(parts.values()) + images)
    if shutil.disk_usage(folder.parent).free < size + 1_000_000_000:
        raise RuntimeError("Choose a location with more space for the copied images and splats.")
    folder.mkdir()

    def copy(name, src):
        check()
        destination = folder / name
        destination.parent.mkdir(exist_ok=True, parents=True)
        with src.open("rb") as a, destination.open("xb") as b:
            shutil.copyfileobj(a, b, length=1024 * 1024)

    for name, src in parts.items():
        copy(name, src)
    for i, (file, name) in enumerate(zip(images, photos["names"])):
        copy("input/images/" + name, file)
        progress(i + 1, len(images), f"Copying saved views   ·   {i + 1:,} of {len(images):,}")
    keep = (
        "input_views",
        "support_views",
        "support_placed",
        "recovered",
        "excluded",
        "home",
        "lens",
        "colmap",
        "exposure_balanced",
        "panorama",
    )
    info = {k: record[k] for k in keep if k in record}
    for k, p in [("coverage_file", "coverage.csv"), ("exposure_report", "exposure.json")]:
        if p in parts:
            info[k] = "scene/" + p
    if "panorama.npz" in parts:
        info.update(panorama_path="scene/panorama.npz", previews="scene/panorama-previews")
    if "poses/video_lens.json" in parts and isinstance(record.get("lens_recovery"), dict):
        info["lens_recovery"] = dict(record["lens_recovery"], report="scene/poses/video_lens.json")
    info["reused_cameras"] = True
    json_write(
        folder.parent / "source.json",
        dict(
            kind="reuse",
            project=str(path),
            views=len(images),
            bytes=size,
            sparse=original.get("hashes", {}),
        ),
    )
    return info, original
