"""Probe proposed removals on a fixed set of training rays before modifying model state.

A protection bit means at least one sampled ray still needs that Gaussian.
Votes use a logical OR so camera or thread order cannot cancel a request.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np

from .engine import cp, sync

FIELDS = 16


def view_indices(n: int, panorama: bool, count: int, phase=0.5):
    """Spread the samples over time and cycle panorama headings as a unit."""
    stride = 6 if panorama else 1
    if n < 1 or n % stride or count < 1 or not 0 <= phase < 1:
        raise ValueError("Invalid sample layout")
    count = min(count, n)
    positions = n // stride
    # Include every view exactly once in the small-camera case. Otherwise
    # adjacent panorama headings sample nearby, usually different positions.
    if count == n:
        return np.arange(n, dtype=np.int32)
    times = np.floor((np.arange(count) + phase) * positions / count).astype(np.int32)
    return times * stride + (np.arange(count, dtype=np.int32) % stride)


def offset(j):
    # Cycle both sample coordinates for every heading in a panorama.
    q = (j + j // 6) % 4
    return q & 1, q >> 1


def launch(fun, m, depth, blocked, remove, keep, totals, dx, dy, limits, debug=None):
    """Plan a single ray per 2x2 cell. Projection belongs to the caller."""
    h, w = depth.shape[:2]
    i = np.int32
    fun(
        m.tiles,
        (64,),
        (
            m.projected,
            m.sort_keys,
            m.tile_ranges,
            i(m.width),
            i(m.height),
            depth,
            i(w),
            i(h),
            blocked if blocked is not None else cp.uint64(0),
            remove,
            keep if keep is not None else cp.uint64(0),
            i(dx),
            i(dy),
            *(np.float32(t) for t in limits),
            totals,
            debug if debug is not None else cp.uint64(0),
        ),
    )


def summary(raw):
    """Express all one-sided losses in percentage points."""
    if not np.isfinite(raw).all() or (raw < 0).any() or raw.ndim != 2 or raw.shape[1] != FIELDS:
        raise ValueError("Invalid surface evidence")
    summed = raw.sum(0, dtype="f8")

    def percentage(col, n=0):
        return 100 * float(summed[col]) / max(1.0, float(summed[n]))

    return dict(
        rays=int(summed[0]),
        measured=int(summed[1]),
        measured_views=int((raw[:, 1] >= 16).sum()),
        view_count=len(raw),
        measured_share=percentage(1),
        measured_before=percentage(2, 1),
        measured_bound=percentage(3, 1),
        proxy_rays=int(summed[4]),
        proxy_before=percentage(5, 4),
        proxy_bound=percentage(6, 4),
        opening=percentage(7),
        opening_bound=percentage(8),
        new_holes=percentage(9),
        depth_risk=percentage(10, 1),
        proxy_risk=percentage(11, 4),
        gap_risk=percentage(12),
        requests=int(summed[13]),
        breaches=int(summed[14]),
        remaining_holes=int(summed[15]),
    )


def inspect(fit, proposed, limits, views, *, phase=0.5, protect=True, explicit=None):
    """Leave the proposed mask unchanged until every camera has voted."""
    model = fit.model
    if model.count != len(proposed) or proposed.dtype != np.uint8:
        raise ValueError("Mask shape differs from the active model")
    if not np.isfinite(limits).all() or np.min(limits) < 0 or np.max(limits) > 1:
        raise ValueError("Invalid transmission limit")
    sync()
    start = perf_counter()
    indices = (
        view_indices(len(fit.cameras), fit.panorama, views, phase) if explicit is None else explicit
    )
    n = model.count
    hidden = cp.asarray(proposed)
    retained = cp.zeros(n, "u4") if protect else None
    reduction = cp.zeros((len(indices), FIELDS), "i8")
    h, w = fit.images.shape[1:3]
    kernel = model.kernel("guard_surface")
    for j, cam in enumerate(indices):
        model.project(fit.cameras[cam], w, h, 3)
        blocked = model.exclusions.get(cam)
        dx, dy = offset(j)
        launch(
            kernel,
            model,
            fit.depths[cam],
            blocked.pixel if blocked is not None else None,
            hidden,
            retained,
            reduction[j],
            dx,
            dy,
            limits,
        )
    raw = reduction.get().astype("f8") * (2.0**-24)
    result = summary(raw)
    flags = retained.get() if protect else np.zeros(n, dtype="u4")
    if np.any((flags != 0) & (proposed == 0)):
        raise RuntimeError("Invalid restoration index")
    result.update(
        retained=int(np.count_nonzero(flags)),
        from_depth=int(np.count_nonzero(flags & 1)),
        from_proxy=int(np.count_nonzero(flags & 2)),
        cameras=indices.tolist(),
        limits=list(limits),
        seconds=perf_counter() - start,
    )
    return flags, result
