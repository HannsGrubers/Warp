"""Array conventions shared by the Warpspeed loader, GPU model and PLY writer."""

from pathlib import Path

import cv2 as cv
import numpy as np

from splat_io import Cloud
from studio_config import json_read as get

cv.setNumThreads(1)
KERNEL_DIR = Path(__file__).resolve().parent


def photos(scene):
    """Return the verified order. Alphabetical sorting would break camera indices."""
    return [scene / "input/images" / s for s in get(scene / "images.json")["names"]]


def norm(x):
    """Compute one Euclidean length per row along the final dimension."""
    return np.linalg.norm(x, axis=-1)


def unit(x):
    """Normalize rows while leaving a zero vector at zero."""
    return x / np.maximum(norm(x)[..., None], 1.0e-15)


def cameras(scene):
    """Pack center, rotation rows and fx, fy, cx, cy. pp may be shared or per view."""
    with np.load(scene / "cameras.npz") as calibration:
        return np.ascontiguousarray(
            np.column_stack(
                [
                    calibration["C"],
                    calibration["R"].reshape(-1, 9),
                    calibration["f"],
                    calibration["fy"],
                    np.broadcast_to(calibration["pp"], (len(calibration["C"]), 2)),
                ]
            ),
            "f4",
        )


def ascloud(points, sh, degree=3):
    """Convert 12-float point rows and 48 SH planes to the shared Cloud layout."""
    assert points.shape == (sh.shape[1], 12) and sh.shape[0] == 48
    return Cloud(
        points[:, :3],
        points[:, 4:7],
        points[:, 8:12],
        points[:, 3],
        sh.T.copy().reshape(-1, 16, 3),
        degree,
        Path("generated.ply"),
    )


def camera_pack(camera, world=1.0):
    """Append the scene-relative near plane and scene scale expected by CUDA."""
    return np.ascontiguousarray(np.r_[camera, world * 1.0e-5, world], "f4")


def restricted(seed_key, count):
    """Withhold landmark IDs from ongoing guidance only. They still initialize the fit."""
    # One seeded draw per accepted landmark. Observations of one ID stay together.
    return np.random.default_rng(seed_key).random(count) < 0.20


def scene_scale(points):
    """Approximate a robust world radius using the median distance to the median point."""
    sample = points[:: max(1, len(points) // 65536), :3]
    return float(np.median(norm(sample - np.median(sample, axis=0))))
