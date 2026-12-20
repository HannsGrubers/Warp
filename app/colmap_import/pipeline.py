"""Convert an external solve into the same verified dataset consumed by Warp's trainers.

Only the optional photo-seed route needs the feature tool. No route calls the
camera solver, a mapper, bundle adjustment or calibration estimation.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from threadpoolctl import threadpool_limits

from studio_config import json_write
from warp_align import exporter
from warp_align.support import table, write

from .discovery import inspect_model, output_size, selection_indices
from .geometry import MIN_LANDMARKS, Poses, from_matches, import_points
from .optics import prepare_lens, stage_images
from .records import read_points


@dataclass(frozen=True)
class Options:
    """The user controls the sampling and point budget. None means all registered cameras."""

    views: int | None = None
    long_edge: int = 1920
    max_points: int = 600_000
    rebuild: bool = False
    signature: str | None = None


def _match_photos(executable, folder, names, progress, check):
    """Measure tracks only. Reuse Warp's pair scheduler, then stop before camera estimation."""
    from concurrent.futures import ThreadPoolExecutor

    from warp_align import guardian, matching, preview, schedule

    if not executable or not Path(executable).is_file():
        raise ValueError(
            "No supplied seed. Building points from photos requires the bundled COLMAP feature tool."
        )
    bank = folder / "observations"
    bank.mkdir()
    photos = folder / "input/images"
    check()
    progress(0, 3, "Fixed cameras   ·   Measuring photo features")
    with ThreadPoolExecutor(6) as pool:
        scouts = list(pool.map(preview.thumbnail, [photos / name for name in names]))
    schedule.schedule(bank / "features.db", names, bank, scouts=scouts)
    matching.detect(executable, bank, photos)
    check()
    guardian.guard(executable, bank, photos, names)
    progress(1, 3, "Fixed cameras   ·   Matching photo details")
    matching.match(executable, bank)
    check()
    progress(2, 3, "Fixed cameras   ·   Building measured tracks")
    tracks, _ = matching.form(bank, names)
    return tracks


def _write_seed(folder, names, size, poses, seed):
    """Preserve source IDs separately from compact zero-based observation rows."""
    (folder / "matches").mkdir()
    np.savez(
        folder / "matches/tracks.npz",
        track=seed.tracks,
        view=seed.views,
        xy=seed.xy,
        names=names,
    )
    status = np.zeros(len(seed.xyz), dtype="u1")
    accepted = np.ones(len(seed.tracks), dtype=bool)
    fields = {"colmap_point_id": seed.original_ids} if seed.report["source"] == "supplied" else {}
    np.savez(
        folder / "seed.npz",
        xyz=seed.xyz,
        color=seed.rgb,
        err=seed.errors,
        why=status,
        accepted=accepted,
        **fields,
    )
    counts = exporter.export(
        (seed.xyz, seed.rgb, seed.errors, accepted, status),
        folder / "input",
        names,
        (seed.tracks, seed.views, seed.xy),
        (poses.focal[:, 0], poses.principal, poses.centers, poses.rotations),
        size[::-1],
        poses.focal[:, 1],
    )
    write(folder / "seed.json", counts)
    return counts


def _write_cameras(folder, poses, model, rows, names):
    """Keep an explicit route back to original IDs, even when names need safe staging aliases."""
    provenance = dict(
        colmap_image_id=np.asarray([model.images[i].id for i in rows], dtype="i8"),
        colmap_camera_id=np.asarray([model.images[i].camera_id for i in rows], dtype="i8"),
        world_offset=poses.offset,
    )
    # save_poses indexes names by the input row before selection, not the image ID.
    aliases = [""] * len(model.images)
    for original, name in zip(rows, names, strict=True):
        aliases[original] = name
    exporter.save_poses(
        folder / "cameras",
        aliases,
        (poses.focal[:, 0], poses.principal, poses.centers, poses.rotations),
        np.asarray(rows),
        poses.focal[:, 1],
        provenance=provenance,
    )


def _write_report(folder, model, poses, seed, rows, names, counts, seconds):
    """Record every selection and all coordinate changes alongside the reusable dataset."""
    selected = dict(zip(rows, range(len(rows)), strict=True))
    coverage = []
    for original, view in enumerate(model.images):
        retained = original in selected
        index = selected.get(original)
        # Keep exact names in colmap.json. Escape spreadsheet formula prefixes
        # in the downloadable coverage table, even on names from other machines.
        original_name = view.name
        if original_name.lstrip().startswith(("=", "+", "-", "@")):
            original_name = "'" + original_name
        coverage.append(
            dict(
                name=names[index] if retained else "",
                original_name=original_name,
                colmap_image_id=view.id,
                colmap_camera_id=view.camera_id,
                requested=retained,
                placed=True,
                recovered=False,
                used_for_training=retained,
                seed_observations=counts["per_view"][index] if retained else 0,
                status="imported" if retained else "omitted by view limit",
            )
        )
    table(folder / "coverage.csv", coverage)
    summary = dict(
        encoding=model.file.suffix[1:],
        registered=len(model.images),
        selected=len(rows),
        calibrations=len({model.images[i].camera_id for i in rows}),
        lens_models=sorted({lens.source.model for lens in poses.lenses}),
        rectified_views=sum(lens.corrected for lens in poses.lenses),
        seed_mode=seed.report["source"],
        untracked_points=seed.report["untracked_points"],
        rejected_points=seed.report["rejected_points"],
        views_without_links=sum(count == 0 for count in counts["per_view"]),
        sampled_out=seed.report["sampled_out"],
        world_offset=poses.offset.tolist(),
        report="scene/colmap.json",
    )
    cameras = [
        dict(
            image_id=model.images[row].id,
            camera_id=model.images[row].camera_id,
            original_name=model.images[row].name,
            staged_name=name,
            qvec=model.images[row].quaternion,
            tvec=model.images[row].translation,
            pinhole=lens.final.tolist(),
            rectified=lens.corrected,
        )
        for row, name, lens in zip(rows, names, poses.lenses, strict=True)
    ]
    report = dict(
        schema=1,
        summary=summary,
        seed=seed.report,
        seconds=seconds,
        model_signature=model.signature,
        camera_refinement=False,
        original_cameras=[asdict(model.cameras[i]) for i in sorted(model.cameras)],
        views=cameras,
    )
    json_write(folder / "colmap.json", report)
    json_write(
        folder / "timing.json",
        dict(
            mode="colmap",
            wall=seconds,
            complete=True,
            has_seed=True,
            n=len(model.images),
            placed=len(rows),
            points=len(seed.xyz),
            observations=len(seed.tracks),
            camera_solve=False,
        ),
    )
    return summary


def prepare(
    selection: Path,
    photo_root: Path | None,
    folder: Path,
    options: Options,
    *,
    feature_tool: Path | None = None,
    progress=lambda current, total, message: None,
    check=lambda: None,
):
    """Write a fresh import. The supervisor runs verify_export before publishing the dataset."""
    start = time.monotonic()
    if folder.exists():
        raise FileExistsError(f"Choose a new COLMAP output directory. {folder} already exists.")
    if not MIN_LANDMARKS <= options.max_points <= 2_000_000:
        raise ValueError(f"Choose a seed budget of {MIN_LANDMARKS} to 2,000,000 points.")
    check()
    progress(0, 1, "Reading the COLMAP export")
    model = inspect_model(selection, photo_root, preview=False)
    if options.signature and options.signature != model.signature:
        raise ValueError("The COLMAP model or its photographs changed. Import the solve again.")
    rows = selection_indices(len(model.images), options.views)
    if len(rows) < 12:
        raise ValueError("Select at least 12 registered views for training.")
    dimensions = model.dimensions()
    size = output_size([dimensions[index] for index in rows], options.long_edge)
    if min(size) < 120:
        raise ValueError("The common training raster is too small. Check the photo dimensions.")
    selected = [model.images[index] for index in rows]
    photos = [model.photos[index] for index in rows]
    used = {image.camera_id for image in selected}
    lens_by_id = {key: prepare_lens(model.cameras[key], size) for key in sorted(used)}
    poses = Poses.from_images(selected, [lens_by_id[image.camera_id] for image in selected])
    folder.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(folder).free < 1_000_000_000 + sum(path.stat().st_size for path in photos):
        raise ValueError(
            "Choose a drive with enough space for a copy of the calibrated photographs."
        )

    cv.setNumThreads(1)
    rebuild = options.rebuild or model.point_file is None
    if not rebuild:
        progress(0, 1, "Checking supplied points and image links")
        cloud = read_points(model.point_file, check)
        with threadpool_limits(limits=1):
            seed = import_points(model, poses, rows, cloud, options.max_points, check)
        del cloud

    image_folder = folder / "input/images"
    names, hashes = stage_images(photos, poses.lenses, image_folder, progress, check)
    check()
    model.check_unchanged()
    json_write(folder / "images.json", dict(names=names, hashes=hashes, shape=list(size[::-1])))
    _write_cameras(folder, poses, model, rows, names)
    if rebuild:
        tracks = _match_photos(feature_tool, folder, names, progress, check)
        progress(0, 1, "Triangulating at the imported camera poses")
        with threadpool_limits(limits=2):
            seed = from_matches(poses, tracks, image_folder, names, options.max_points)

    check()
    progress(0, 1, "Writing the fixed cameras and 3D seed")
    counts = _write_seed(folder, names, size, poses, seed)
    summary = _write_report(
        folder, model, poses, seed, rows, names, counts, time.monotonic() - start
    )
    check()
    progress(1, 1, f"Imported {len(rows):,} cameras   ·   {len(seed.xyz):,} sparse points")
    return summary, names
