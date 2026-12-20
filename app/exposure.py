"""Estimate relative, bounded per-frame exposure on training tracks only.

A rank-one radiometric approximation in a smooth log-odds tone coordinate.
No calibration frames, other model, test observations or renders are read.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits


def coord(a):
    """Map image intensity to a bounded logit coordinate for additive exposure offsets."""
    z = np.clip(a / 255.0, 0.001, 0.999)
    return np.log(z / (1 - z))


def tone_table(b):
    """Make one monotonic eight-bit lookup table per view with fixed black and white endpoints."""
    # Inverse logit curve. Leaves 0 and 255 fixed. Apply the same curve to
    # each channel so neutral surfaces stay neutral and endpoints cannot clip.
    x = np.arange(256, dtype=float)
    k = np.exp(np.atleast_1d(b))[:, None]
    return np.rint(255 * (k * x) / (255 + (k - 1) * x)).clip(0, 255).astype("u1")


def _measure(folder, names, tracks, views, pixels, good):
    """Read grayscale intensities at accepted feature positions, grouped by image."""
    ids = np.flatnonzero(good)
    groups = np.split(
        ids[np.argsort(views[ids], kind="stable")],
        np.bincount(views[ids], minlength=len(names)).cumsum()[:-1],
    )
    luma = np.zeros(len(views), "f")

    def sample(i):
        ii = groups[i]
        path = folder / names[i]
        frame = cv.imdecode(np.frombuffer(path.read_bytes(), "u1"), cv.IMREAD_GRAYSCALE)
        if frame is None:
            raise ValueError("Unreadable frame " + path.name)
        small = cv.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)
        small = cv.GaussianBlur(small, (5, 5), 1.15)
        for pos in range(0, len(ii), 24000):
            idx = ii[pos : pos + 24000]
            uv = (0.5 * pixels[idx] - 0.5).astype("f").reshape(-1, 1, 2)
            luma[idx] = cv.remap(small, uv, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)[
                :, 0
            ]

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(sample, range(len(names))))
    return luma


def _stats(values, weights):
    """Summarize absolute residuals over a selected subset."""
    return dict(
        zip(
            ("p50", "p90", "p99"),
            np.percentile(np.abs(values[weights]), [50, 90, 99]).astype(float).tolist(),
        )
    )


def _fit(tracks, views, luma, view_count):
    """Eliminate one brightness per landmark and solve one regularized offset per view."""
    ok = (luma > 15.0) & (luma < 235.0)
    ok &= np.bincount(tracks[ok], minlength=tracks[-1] + 1)[tracks] >= 3
    # An entire track is assigned to a single partition. Track ids are stable.
    rng = np.random.default_rng(600042)
    check = rng.random(tracks[-1] + 1) < 0.2
    valid = ok & check[tracks]
    fit = ok & ~check[tracks]
    track_count = int(tracks[-1]) + 1
    train = np.flatnonzero(fit)
    fit_tracks, fit_views = tracks[train], views[train]
    fit_luma = coord(luma[train].astype("f8"))
    validation = np.flatnonzero(valid)
    check_tracks, check_views = tracks[validation], views[validation]
    check_luma = coord(luma[validation].astype("f8"))
    if len(validation) < 64 or np.min(np.bincount(fit_views, minlength=view_count)) < 25:
        raise ValueError("Insufficient photometric support.")
    trace = []
    weights = np.ones(len(fit_tracks), "f8")
    delta = np.zeros(view_count)

    def group_center(q, x):
        cnt = np.bincount(q, minlength=track_count)
        return (np.bincount(q, x, minlength=track_count) / np.maximum(1, cnt))[q]

    def validation_score(d):
        """Measure within-track spread on a disjoint set of tracks, including long-range links."""
        corrected_check = check_luma + d[check_views]
        residual = corrected_check - group_center(check_tracks, corrected_check)
        starts = np.r_[0, np.flatnonzero(np.diff(check_tracks)) + 1]
        spans = np.maximum.reduceat(check_views, starts) - np.minimum.reduceat(check_views, starts)
        far = np.zeros(track_count, bool)
        far[check_tracks[starts]] = spans >= max(10, view_count // 8)
        is_long = far[check_tracks]
        return dict(
            all=_stats(residual, np.ones(len(check_views), bool)),
            long=_stats(residual, is_long) if is_long.any() else None,
            n_long=int(is_long.sum()),
        )

    before = validation_score(delta)
    for width in [0.28, 0.20, 0.16, 0.14, 0.13]:
        track_weight = np.bincount(fit_tracks, weights, minlength=track_count)
        center = np.bincount(fit_tracks, weights * fit_luma, minlength=track_count) / np.maximum(
            1.0e-10, track_weight
        )
        incidence = csr_matrix(
            (weights / np.sqrt(track_weight[fit_tracks]), (fit_views, fit_tracks)),
            shape=(view_count, track_count),
        )
        normal_matrix = (
            np.diag(np.bincount(fit_views, weights, minlength=view_count))
            - (incidence @ incidence.T).toarray()
        )
        rhs = -np.bincount(
            fit_views, weights * (fit_luma - center[fit_tracks]), minlength=view_count
        )
        # Weak absolute and sequence priors. A tiny gauge prior fixes all components.
        view_rows = np.arange(view_count)
        normal_matrix[view_rows, view_rows] += 1.25
        normal_matrix[view_rows[1:], view_rows[1:]] += 6.0
        normal_matrix[view_rows[:-1], view_rows[:-1]] += 6.0
        normal_matrix[view_rows[1:], view_rows[:-1]] -= 6.0
        normal_matrix[view_rows[:-1], view_rows[1:]] -= 6.0
        delta = solve(normal_matrix, rhs, assume_a="pos", check_finite=False)
        corrected = fit_luma + delta[fit_views]
        track_mean = np.bincount(
            fit_tracks, weights * corrected, minlength=track_count
        ) / np.maximum(1.0e-10, track_weight)
        res = corrected - track_mean[fit_tracks]
        trace.append(float(np.median(np.abs(res))))
        weights = 1.0 / (1.0 + (res / width) ** 2)
    delta -= np.median(delta)
    delta = 1.24 * np.tanh(delta / 1.24)
    after = validation_score(delta)
    if before["all"]["p50"] < 1.0e-6:
        raise ValueError("Negligible exposure differences.")
    report = dict(
        n_images=view_count,
        train_tracks=int(np.count_nonzero(np.bincount(fit_tracks))),
        check_tracks=int(np.count_nonzero(np.bincount(check_tracks))),
        train_samples=len(train),
        check_samples=len(validation),
        range=np.percentile(delta, [0, 10, 50, 90, 100]).tolist(),
        iterations=trace,
        before=before,
        after=after,
        reduction=float(1.0 - after["all"]["p50"] / before["all"]["p50"]),
    )
    return delta, report


def estimate(src):
    """Estimate a correction from the verified seed and report held-out agreement."""
    start = time.perf_counter()
    with np.load(src / "matches/tracks.npz") as matches, np.load(src / "seed.npz") as seed:
        names = matches["names"].tolist()
        tracks = matches["track"]
        views = matches["view"]
        pixels = matches["xy"]
        keep = seed["accepted"] & (seed["err"] < 2.25)
    luma = _measure(src / "input/images", names, tracks, views, pixels, keep)
    measured = time.perf_counter()
    with threadpool_limits(limits=2, user_api="blas"):
        delta, report = _fit(tracks, views, luma, len(names))
    report.update(
        measure_s=measured - start,
        fit_s=time.perf_counter() - measured,
        seconds=time.perf_counter() - start,
    )
    return delta, report
