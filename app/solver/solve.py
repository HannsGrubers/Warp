# Start the wall clock and configure thread limits before importing native libraries.
# ruff: noqa: E402
"""Fixed-calibration camera solver for ordered photographs."""

import time

BOOT = time.perf_counter()
import os

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import shutil
import sys
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import cv2 as cv
import numpy as np
from threadpoolctl import threadpool_limits

from warp_align import (
    agreement,
    exporter,
    guardian,
    health,
    matching,
    pipeline,
    preview,
    reciprocal,
    refinement,
    schedule,
)
from warp_align.support import load, sha, stamp, table, write

STEPS = [
    64.0,
    48.0,
    32.0,
    24.0,
    16.0,
    12.0,
    8.0,
    6.0,
    5.0,
    4.0,
    3.0,
    2.5,
    2.0,
    2.0,
    1.6,
    1.6,
    1.5,
    1.5,
]


def parse():
    """Read the calibrated images, optional exclusion mask and execution mode."""
    ap = argparse.ArgumentParser(
        description="Recover fixed-lens camera poses and a sparse seed from ordered, overlapping photographs."
    )
    ap.add_argument(
        "--images",
        required=True,
        type=Path,
        help="folder containing unrotated square-pixel JPEG/PNGs in lexical order",
    )
    ap.add_argument("--out", required=True, type=Path, help="fresh output folder")
    ap.add_argument(
        "--fx",
        type=float,
        required=True,
        help="horizontal focal length in pixels at input resolution",
    )
    ap.add_argument("--fy", type=float, help="vertical focal length in pixels, defaults to fx")
    ap.add_argument(
        "--pp",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        help="principal point, top-left pixel center is (0.5,0.5)",
    )
    ap.add_argument(
        "--colmap",
        type=Path,
        default=shutil.which("colmap.exe"),
        help="feature extractor and pair matching executable",
    )
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument(
        "--python-only", action="store_true", help="Use the original NumPy optimization backend"
    )
    ap.add_argument("--poses-only", action="store_true")
    ap.add_argument(
        "--frame-list",
        type=Path,
        help="optional JSON input list with names and hashes",
    )
    ap.add_argument("--reserve", type=Path, help="optional pixel exclusion mask")
    args = ap.parse_args()
    if args.fx <= 0 or (args.fy is not None and args.fy <= 0):
        ap.error("A positive focal length is required")
    if args.workers < 1:
        ap.error("Use a positive worker count")
    if args.colmap is None or not args.colmap.is_file():
        ap.error("Cannot find the matching executable. Set --colmap.")
    if args.out.exists():
        ap.error("Output path already exists. Use a new folder to preserve earlier data.")
    return args


def photos(options, root):
    """Build the exact anchor image set, validate shape and hashes, and preserve ordering."""
    spec = load(options.frame_list) if options.frame_list else {}
    src = options.images
    names = spec.get("names") or sorted(
        [
            item.name
            for item in src.iterdir()
            if item.is_file() and item.suffix.lower() in (".png", ".jpg", ".jpeg")
        ]
    )
    assert all(Path(n).name == n and n not in (".", "..") for n in names)

    def copy(pair):
        shutil.copyfile(src / pair[0], root / pair[1])

    staged = (
        names
        if all(n.isascii() and not any(ch.isspace() for ch in n) for n in names)
        else ["image_%06d" % i + Path(n).suffix.lower() for i, n in enumerate(names)]
    )
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(copy, zip(names, staged)))
    if staged != names:
        table(
            options.out / "image_map.csv",
            [dict(original=o, staged=n) for o, n in zip(names, staged)],
        )
    names = staged
    if len(names) < 12:
        raise ValueError("The angular estimator needs at least 12 overlapping views")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate image name")

    def inspect(name):
        im = cv.imread(str(root / name), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        if im is None:
            raise ValueError("Unreadable image " + name)
        return im.shape[:2], sha(root / name)

    with ThreadPoolExecutor(8) as pool:
        shapes, hashes = zip(*pool.map(inspect, names))
    if len(set(shapes)) != 1:
        raise ValueError("All frames must have the same resolution")
    if spec.get("hashes"):
        assert list(hashes) == spec["hashes"]
    write(options.out / "images.json", dict(names=names, hashes=hashes, shape=shapes[0]))
    return names, shapes[0]


class SolverHooks(NamedTuple):
    """Allow batch schedulers to provide their own image and feature readers."""

    photos: Callable = photos
    detect: Callable = matching.detect
    match: Callable = matching.match
    form: Callable = matching.form
    quarantine: Callable = matching.quarantine
    schedule: Callable = schedule.schedule
    merge: Callable = pipeline.merge
    recover: Callable = agreement.recover
    spread_select: Callable = agreement.spread_select
    global_adjustment: Callable = agreement.global_adjustment
    polish: Callable = refinement.polish
    save_poses: Callable = exporter.save_poses
    triangulate: Callable = exporter.triangulate
    export: Callable = exporter.export


class RunLog:
    """Write a fresh timing record even if a stage exits through an exception."""

    def __init__(self, output, begin):
        self.output = output
        self.begin = begin
        self.values = dict(
            start=stamp(),
            argv=sys.argv,
            stages={"startup": time.perf_counter() - begin},
            complete=False,
            has_seed=False,
        )

    def flush(self):
        self.values["wall"] = time.perf_counter() - self.begin
        write(self.output / "timing.json", self.values)

    def stage(self, key, operation, *args, **kwargs):
        started = time.perf_counter()
        try:
            return operation(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - started
            self.values["stages"][key] = elapsed
            print(key, round(elapsed, 3), flush=True)
            self.flush()


def _measure(options, names, shape, hooks, progress):
    """Schedule pairs from thumbnails while the feature extractor finishes its last batch."""
    bank = options.out / "matches"
    images = options.out / "input/images"
    stage = progress.stage
    log = progress.values
    # Use the deterministic CPU detector at VGA and below. Full size frames
    # retain streamed GPU extraction with a concentration check per batch.
    detector = "cpu" if int(shape[0]) * int(shape[1]) <= 640 * 480 else "gpu"
    log.update(detector=detector, matcher="gpu")

    def shortlist():
        started = time.perf_counter()
        if getattr(options, "scouts", None) is not None:
            scouts = [options.scouts[n] for n in names]
        else:
            with ThreadPoolExecutor(8) as pool:
                scouts = list(pool.map(preview.thumbnail, [images / n for n in names]))
        preview_end = time.perf_counter()
        proposal = hooks.schedule(bank / "features.db", names, bank, scouts=scouts)
        write(
            bank / "prefetch.json",
            dict(
                wall=time.perf_counter() - started,
                load=preview_end - started,
                proposals=time.perf_counter() - preview_end,
            ),
        )
        return proposal

    with ThreadPoolExecutor(1) as preview_job:
        worker = preview_job.submit(shortlist)
        if getattr(options, "scouts", None) is None:
            stage("features", hooks.detect, options.colmap, bank, images, detector)
            stage(
                "sensor_guard",
                guardian.guard,
                options.colmap,
                bank,
                images,
                names,
                gpu_retries=0 if detector == "cpu" else 2,
                cpu_fallback=detector == "gpu",
            )
        else:
            stage("features", hooks.detect, options.colmap, bank, images)
        pairs = stage("schedule", worker.result)
    log.update(pairs=pairs["pairs"], all_pairs=pairs["possible"])
    stage("matching", hooks.match, options.colmap, bank)
    full, extra = stage("components", hooks.form, bank, names)
    return full, extra


def _solve_cameras(options, names, shape, full, extra, hooks, progress):
    """Fit angular groups, refine in pixels and seed only a complete, consistent path."""
    stage = progress.stage
    log = progress.values
    output = options.out
    root = output / "input"
    images = root / "images"
    pose_dir = output / "poses"
    if not options.python_only:
        from engine import core as native
    angular_step = hooks.global_adjustment if options.python_only else native.global_adjustment
    pixel_step = hooks.polish if options.python_only else native.polish
    fx = options.fx
    fy = fx if options.fy is None else options.fy
    principal = np.array(options.pp if options.pp else [shape[1] / 2, shape[0] / 2], float)
    view_count = len(names)
    track_ids, views, xy = full
    if options.reserve:
        use, info = stage(
            "quarantine", hooks.quarantine, options.reserve, track_ids, views, xy, view_count
        )
        track_ids = track_ids[use]
        views = views[use]
        xy = xy[use]
        write(pose_dir / "exclusion.json", info)
    # Equalize pixel aspect for fitting only. Export real pixel coordinates.
    square_pixels = (xy - principal) * [1.0, fx / fy] + principal if fy != fx else xy
    np.savez(pose_dir / "used.npz", track=track_ids, view=views, xy=xy)

    def initial():
        _, joint, _ = hooks.merge(
            None,
            track_ids,
            views,
            square_pixels,
            view_count,
            fx,
            principal,
            pose_dir,
            options.workers,
            names,
        )
        return (fx, principal, *joint)

    merged = stage("angular_groups", initial)
    calibration, recovered = stage(
        "missing_camera_check", hooks.recover, merged, track_ids, views, square_pixels
    )
    write(pose_dir / "recovery.json", recovered)
    valid = np.isfinite(calibration[2]).all(1)
    placed_ids = np.flatnonzero(valid)
    log.update(placed=len(placed_ids), n=view_count, missing=np.flatnonzero(~valid))
    progress.flush()
    if len(placed_ids) < 12:
        raise ValueError("Fewer than 12 cameras placed.")
    placed_observations = valid[views]
    track_ids = track_ids[placed_observations]
    square_pixels = square_pixels[placed_observations]
    views = np.searchsorted(placed_ids, views[placed_observations])
    calibration = fx, principal, calibration[2][placed_ids], calibration[3][placed_ids]
    selected_tracks, points, angular_ids, angular_views, angular_pixels = stage(
        "sample", hooks.spread_select, track_ids, views, square_pixels, calibration
    )
    if np.bincount(angular_views, minlength=len(placed_ids)).min() < 8:
        raise ValueError("Insufficient per-camera support for adjustment.")
    np.save(pose_dir / "angular_tracks.npy", selected_tracks)
    adjusted, trace = stage(
        "angular_fit",
        angular_step,
        calibration,
        points,
        angular_ids,
        angular_views,
        angular_pixels,
        STEPS,
    )
    angular_trace = trace
    write(pose_dir / "angular_fit.json", trace)
    hooks.save_poses(pose_dir / "angular", names, adjusted, placed_ids, fy)
    log["base_wall"] = time.perf_counter() - progress.begin
    spatial_ids, points, pixel_ids, pixel_views, observations = stage(
        "spatial_sample",
        reciprocal.sample,
        track_ids,
        views,
        square_pixels,
        adjusted,
        placed_ids,
        view_count,
        extra,
        options.reserve,
        fy,
        pose_dir,
        int(full[0][-1]) + 1,
    )
    np.save(pose_dir / "spatial_tracks.npy", spatial_ids)
    result, trace = stage(
        "pixel_fit", pixel_step, adjusted, points, pixel_ids, pixel_views, observations
    )
    if not options.python_only:
        write(pose_dir / "engine.json", native.timings())
    write(pose_dir / "polish.json", trace)
    signal = stage(
        "consistency", health.inspect, result, track_ids, views, square_pixels, angular_trace
    )
    write(pose_dir / "health.json", signal)
    log["consistent"] = signal["ok"]
    stage("pose_export", hooks.save_poses, output / "cameras", names, result, placed_ids, fy)
    log.update(
        camera_wall=time.perf_counter() - progress.begin,
        complete=len(placed_ids) == view_count,
        angular_tracks=len(selected_tracks),
        pixel_tracks=len(spatial_ids),
        pixel_observations=len(pixel_views),
    )
    progress.flush()
    if len(placed_ids) != view_count:
        print("Partial result, all missing frames are recorded. No seed export.", flush=True)
        return
    if not signal["ok"]:
        print("Consistency warning. See poses/health.json. No seed export.", flush=True)
        return
    if not options.poses_only:
        model = stage("triangulate", hooks.triangulate, full, result, fy, images, names, output)
        counts = stage("seed_export", hooks.export, model, root, names, full, result, shape, fy)
        write(output / "seed.json", counts)
        log.update(
            has_seed=True, points=counts["points"], median_coverage=counts["median_coverage"]
        )


def run(options, *, hooks=SolverHooks(), begin=BOOT):
    """Run fixed-lens camera recovery and optional seed export in a new directory."""
    cv.setNumThreads(1)
    output = options.out
    output.mkdir(parents=True)
    bank = output / "matches"
    pose_dir = output / "poses"
    root = output / "input"
    images = root / "images"
    for folder in [bank, pose_dir, images]:
        folder.mkdir(parents=True)
    progress = RunLog(output, begin)
    stage = progress.stage
    log = progress.values
    try:
        names, shape = stage(
            "staging_and_checks",
            hooks.photos,
            options,
            images,
        )
        log["n"] = len(names)
        full, extra = _measure(options, names, shape, hooks, progress)
        with threadpool_limits(limits=2):
            _solve_cameras(options, names, shape, full, extra, hooks, progress)
        progress.flush()
        print(
            "Complete" if log["complete"] else "Partial",
            output.resolve(),
            round(log["wall"], 3),
            flush=True,
        )
        return log
    except Exception as exc:
        log.update(error=str(exc))
        progress.flush()
        (output / "error.txt").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    log = run(parse())
    if not log["complete"]:
        raise SystemExit(2)
    if not log["consistent"]:
        raise SystemExit(3)
