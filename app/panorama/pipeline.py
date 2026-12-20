"""Native 360° input. Keep projecting, tracking and fitting separate for timing."""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2 as cv
from threadpoolctl import threadpool_limits

from fit_options import check_settings
from solver.warp_align.support import write

from .capture import stage, timeline
from .dataset import seed
from .path import recover
from .revisits import close_loops
from .tracks import track


def reconstruct(video: Path, scene: Path, job, progress):
    """Build a complete, reciprocal pinhole dataset, never a partial camera path."""
    start = time.perf_counter()
    if scene.exists():
        raise ValueError("Choose a new project folder for the panorama solve.")
    if job.get("mode") != "panorama" or job["kind"] != "video" or not 320 <= job["side"] <= 4096:
        raise ValueError("Invalid 360° input settings.")
    selection = timeline(video, job["start"], job["end"], job["frames"])
    check_settings(job, count=6 * len(selection[1]))
    cv.setNumThreads(1)
    # Three independent groups can be solved at once. Bound inner parallelism
    # so nested LAPACK and native workers do not saturate the whole desktop.
    os.environ.setdefault("WARP_WORKERS", "4")
    rig, manifest, info = stage(
        video, scene, selection, job["side"], job["hide_operator"], progress
    )
    check_settings(job, manifest["shape"], len(manifest["names"]))
    before_track = time.perf_counter()
    bank, tracking = track(scene, rig, manifest, progress)
    info["tracking_s"] = time.perf_counter() - before_track
    info["tracks"] = tracking
    with threadpool_limits(limits=2):
        c, r, path = recover(bank, info["positions"], progress)
        info["solve_s"] = path["pose_s"]
        before_returns = time.perf_counter()
        returns = dict(nominated=0, verified=0, applied=0, joined=0)
        if len(path["groups"]) > 1:
            progress(0, 1, "Checking revisited areas")
            bank, c, r, returns = close_loops(scene, manifest["names"], rig, bank, c, r)
            progress(1, 1, "Checking revisited areas")
        info["revisits_s"] = time.perf_counter() - before_returns
        info["groups"] = len(path["groups"])
        info["revisits"] = returns["applied"]
        write(scene / "panorama-solve.json", dict(path=path, revisits=returns))
        progress(0, 1, "Triangulating static scene points")
        report = seed(scene, rig, manifest, bank, c, r, info, job["cap"])
        info["seed_s"] = report["seed_s"]
        info["empty_faces"] = report["empty_faces"]
    info["total_s"] = time.perf_counter() - start
    write(scene / "panorama.json", info)
    progress(1, 1, "Prepared 360° views")
    return info
