"""Cheap image-only quality checks in the exported camera convention."""

import numpy as np

from .support import norm, unit


def inspect(cal, track_ids, views, pixels, trace, *, to_sensor=None):
    """Triangulate from each track's endpoints and predict its middle observation.

    Use twice the principal point norm as a penalty for invalid geometry. This is a consistency
    check on the solved views. Callers can also supply separate, reserved tracks.
    For a non-pinhole sensor, intersect the straight rays as usual and optionally
    compare both predictions and observations back in original sensor pixels.
    """
    focal, principal, centers, rotations = cal
    _, starts, counts = np.unique(track_ids, return_index=True, return_counts=True)
    usable = counts >= 3
    starts = starts[usable]
    counts = counts[usable]
    horizon = np.maximum(12, round(len(centers) * 0.10))
    if not len(counts):
        return dict(ok=False, reason="no complete tracks")
    # One prediction per eligible track, independent of its observation count.
    probes = np.c_[starts, starts + counts - 1, starts + counts // 2]
    first_view, last_view, middle_view = views[probes].T

    def ray(j, i):
        return unit(
            np.einsum(
                "ni,nij->nj",
                np.c_[(pixels[probes[:, j]] - principal) / focal, np.ones(len(i))],
                rotations[i],
            )
        )

    first_ray = ray(0, first_view)
    last_ray = ray(1, last_view)
    base = centers[last_view] - centers[first_view]

    def dot(m, n):
        return np.einsum("ni,ni->n", m, n)

    cosine = dot(first_ray, last_ray)
    # For nearly parallel rays the intersection is poorly conditioned.
    denominator = 1 - cosine * cosine
    first_projection = dot(first_ray, base)
    last_projection = dot(last_ray, base)
    first_distance = (first_projection - cosine * last_projection) / np.maximum(
        denominator, 1.0e-14
    )
    last_distance = (cosine * first_projection - last_projection) / np.maximum(denominator, 1.0e-14)
    midpoint = 0.5 * (
        centers[first_view]
        + centers[last_view]
        + first_ray * first_distance[:, None]
        + last_ray * last_distance[:, None]
    )
    predicted = np.einsum("nij,nj->ni", rotations[middle_view], midpoint - centers[middle_view])
    valid = (
        (denominator > 1.0e-14) & (first_distance > 0) & (last_distance > 0) & (predicted[:, 2] > 0)
    )
    projected = predicted[:, :2] * focal / np.maximum(predicted[:, 2, None], 1.0e-12) + principal
    observed = pixels[probes[:, 2]]
    if to_sensor is not None:
        projected, observed = to_sensor(projected), to_sensor(observed)
    errors = norm(projected - observed)
    valid &= np.isfinite(errors)
    errors[~valid] = 2 * norm(principal)
    # A long track spans at least 12 frames or 10% of the scan, whichever is larger.
    long_track = (last_view - first_view) >= horizon
    last = trace[-1]
    change = 1.0 - float(last["after"]) / max(1.0e-12, float(last["before"]))
    long_median = np.median(errors[long_track]) if long_track.sum() else None
    checks = dict(
        unsettled=change > 0.01 and float(last["p90"]) > 2.5,
        long_failed=bool(long_track.sum() >= 100 and long_median > 3.0),
        large_fraction=bool(len(errors) >= 200 and np.mean(errors > 5.0) > 0.18),
    )
    return dict(
        ok=not any(checks.values()),
        flags=checks,
        tracks=len(errors),
        horizon=int(horizon),
        long_count=int(long_track.sum()),
        long_median=long_median,
        prediction_p90=float(np.percentile(errors, 90)),
        long_p90=float(np.percentile(errors[long_track], 90)) if long_track.any() else None,
        over5=np.mean(errors > 5.0),
        change=change,
        p90=float(last["p90"]),
        zero_to_negative=int((~valid).sum()),
    )
