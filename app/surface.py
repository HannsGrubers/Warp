"""Fixed geometry filter for portable exports. No dependence on frame number, color, gravity or region.

Nearest-neighbor evidence comes from the smaller, more opaque centers.
This can omit sky or thin and sparsely sampled surfaces. It never changes
the original cloud or any image, and can be switched off.
"""

from __future__ import annotations

import numpy as np


def estimate(centers, scales, alpha):
    """Return per-Gaussian dimensionless scores. Larger means less surface support."""
    count = len(centers)
    if count < 64:
        return np.zeros(count, "f4")
    from scipy.spatial import cKDTree

    # Geometric mean of the largest two standard deviations. Weight an
    # extreme needle's long axis as well. Log values stay bounded.
    radii = np.sort(np.asarray(scales, dtype="f4").clip(-30.0, 30.0), axis=1)
    log_radius = np.maximum(0.5 * (radii[:, 1] + radii[:, 2]), radii[:, 2] - 1.38)
    sample = log_radius[:: max(1, count // 120000)]
    sample_opacity = alpha[:: max(1, count // 120000)]
    core = (
        sample[sample_opacity >= 0.16]
        if np.count_nonzero(sample_opacity >= 0.16) > len(sample_opacity) * 0.12
        else sample
    )
    pivot = np.exp(float(np.median(core)))
    relative_radius = np.exp(log_radius) / pivot
    mark = (alpha >= 0.13) & (relative_radius < 2.5)
    if mark.sum() < max(count * 0.03, 48):
        mark = relative_radius < 2.5
    reference_centers = centers[mark]
    if len(reference_centers) < 48:
        return np.zeros(count, "f4")
    # Bound memory for large outside files. Reference order is randomized
    # deterministically when sampling, independent of the camera or screenshot.
    ratio = min(1.0, 800000.0 / len(reference_centers))
    if ratio < 1.0:
        reference_centers = reference_centers[
            np.random.default_rng(357).choice(len(reference_centers), 800000, replace=False)
        ]
    tree = cKDTree(reference_centers, leafsize=24)
    distances = np.empty(count, "f4")
    for start in range(0, count, 100000):
        rows = slice(start, min(count, start + 100000))
        distances[rows] = tree.query(centers[rows], k=[7], workers=4)[0][:, 0]
    typical = max(float(np.median(distances[mark])), pivot * 0.8)
    distance = distances / typical
    # Nearby dense surfaces can carry somewhat larger patches. Far isolated
    # centers need stronger support. Genuine small structures are protected.
    score = np.maximum(relative_radius / (1.0 + 0.4 * np.exp(-0.45 * distance)), 0.70 * distance)
    return np.clip(score, 0.0, 1.0e5).astype("f4")


def limit(amount):
    """Threshold for 0 (all) through 100 (tight)."""
    return float("inf") if amount <= 0 else float(30.0 * np.exp(-0.023 * min(amount, 100.0)))
