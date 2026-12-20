"""Fixed focal estimation from training matches. No scene or device lookup.

With a shared, centered square-pixel lens, K.T @ F @ K must have two equal
nonzero singular values. Combine many sufficiently constrained pairs and
reject broad or split optima. The estimator never decides camera placement.
"""

from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np

from .patches import frame_data
from .support import norm


def choose_pairs(support):
    """Sample overlapping pairs across several frame distances to balance support and motion."""
    n = len(support)
    pairs = []
    for i in np.unique(np.linspace(0, n - 2, min(n - 1, 145)).round().astype(int)):
        for a, b in ((i + 1, i + 3), (i + 3, i + 8), (i + 8, i + 25), (i + 25, n)):
            possible = np.flatnonzero(support[i, a:b] >= 90)
            if not len(possible):
                continue
            j = a + max(possible, key=lambda k: support[i, k + a] ** 0.35 * (a + k - i) ** 0.45)
            pairs.append((int(i), int(j)))
    return pairs


def pair_geometry(pair, rows, pp, side):
    """Return a robust, normalized rank-two fundamental matrix for a well-constrained pair."""
    source_view, target_view = pair
    source_tracks, source_pixels = rows[source_view]
    target_tracks, target_pixels = rows[target_view]
    _, source_rows, target_rows = np.intersect1d(
        source_tracks, target_tracks, assume_unique=True, return_indices=True
    )
    if len(source_rows) > 1400:
        keep = np.linspace(0, len(source_rows) - 1, 1400, dtype=int)
        source_rows, target_rows = source_rows[keep], target_rows[keep]
    source, target = source_pixels[source_rows], target_pixels[target_rows]
    motion = float(np.median(norm(source - target)))
    if motion < side * 0.019:
        return
    try:
        initial_fundamental, valid = cv.findFundamentalMat(
            source, target, cv.USAC_MAGSAC, 1.8, 0.999, 1400
        )
        if initial_fundamental is None or initial_fundamental.shape != (3, 3):
            return
        used = valid.ravel() > 0
        if used.sum() < 70:
            return
        source_homogeneous = (source[used] - pp) / side
        target_homogeneous = (target[used] - pp) / side
        source_homogeneous = np.c_[source_homogeneous, np.ones(len(source_homogeneous))]
        target_homogeneous = np.c_[target_homogeneous, np.ones(len(target_homogeneous))]
        design = (target_homogeneous[:, :, None] * source_homogeneous[:, None, :]).reshape(-1, 9)
        normalizer = np.array([[side, 0.0, pp[0]], [0.0, side, pp[1]], [0.0, 0.0, 1.0]])
        fundamental = normalizer.T @ initial_fundamental @ normalizer
        for cutoff in (2.5, 1.5, 0.8):
            target_lines = source_homogeneous @ fundamental.T
            source_lines = target_homogeneous @ fundamental
            gap = np.sum(target_lines * target_homogeneous, axis=1)
            denominator = (target_lines[:, :2] ** 2 + source_lines[:, :2] ** 2).sum(1)
            weight = 1.0 / np.sqrt(np.maximum(denominator + (gap * side / cutoff) ** 2, 1e-15))
            weighted_design = design * weight[:, None]
            eigenvalues, eigenvectors = np.linalg.eigh(weighted_design.T @ weighted_design)
            fundamental = eigenvectors[:, 0].reshape(3, 3)
            # Enforce rank two by dropping only the smallest singular value.
            left, singular_values, right_t = np.linalg.svd(fundamental)
            fundamental = (left[:, :2] * singular_values[:2]) @ right_t[:2, :]
        separation = np.sqrt(max(0.0, eigenvalues[1]) / max(eigenvalues[0], 1.0e-15))
        if not np.isfinite(fundamental).all() or separation < 3.0:
            return
        return fundamental, source_view, target_view
    except (cv.error, np.linalg.LinAlgError, ValueError):
        return


def estimate(track_ids, views, pixels, shape, view_count, pp, prior):
    """Return the focal in pixels and the evidence used for the automatic decision."""
    side = max(shape)
    support, rows = frame_data(track_ids, views, pixels, view_count)
    pairs = choose_pairs(support)
    with ThreadPoolExecutor(8) as pool:
        good = [
            r
            for r in pool.map(lambda pair: pair_geometry(pair, rows, pp, side), pairs)
            if r is not None
        ]
    report = dict(
        prior=float(prior),
        attempted=len(pairs),
        conditioned=len(good),
        accepted=False,
        focal=float(prior),
    )
    if len(good) < max(8, min(18, view_count)):
        report["reason"] = "Too few non-degenerate matches to calibrate the lens"
        return float(prior), report
    images = len(set(k for _, i, j in good for k in (i, j)))
    fundamentals = np.array([d[0] for d in good])
    # Search in units of the long image dimension. Return focal length in pixels.
    grid = np.geomspace(0.32, 2.4, 201)
    diagonal = np.column_stack((grid, grid, np.ones_like(grid)))
    essential = diagonal[None, :, :, None] * fundamentals[:, None] * diagonal[None, :, None, :]
    gram = essential @ essential.transpose(0, 1, 3, 2)
    # Disparity of the two non-zero eigenvalues, independent of F's scale.
    error = np.sqrt(
        np.maximum(
            0.0,
            2.0
            * np.sum(gram * gram, axis=(2, 3))
            / np.maximum(1e-25, np.trace(gram, axis1=2, axis2=3) ** 2)
            - 1.0,
        )
    )
    cost = np.log(error + 0.002).mean(0)
    j = int(np.argmin(cost))
    individual = grid[np.argmin(error, axis=1)]
    agreement = float(np.mean(abs(np.log(individual / grid[j])) < 0.12))
    spread = abs(np.log(grid / grid[j])) > 0.14
    # Require a distinct optimum even if many pairs voted for similar focal lengths.
    contrast = float(cost[spread].min() - cost[j])
    measured = float(side * grid[j])
    report.update(
        views=images,
        agreement=agreement,
        contrast=contrast,
        candidate=measured,
        pair_percentiles=(side * np.percentile(individual, [10, 25, 50, 75, 90])).tolist(),
    )
    if (
        j < 5
        or j > len(grid) - 6
        or images < min(view_count, 8)
        or agreement < 0.38
        or contrast < 0.065
    ):
        report["reason"] = "The matched views do not agree on a single focal length"
        return float(prior), report
    report.update(focal=measured, accepted=True)
    return measured, report
