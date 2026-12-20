"""Bound growth by angular support in training-camera space. Leave the distant initializer untouched."""

from time import perf_counter as now

import numpy as np
from scipy.spatial import cKDTree

from .device import cp
from .engine import grid, int32, sync


def footprint(model, cameras, seed_count, mode):
    """Cap world-space standard deviations using the nearest training camera.

    The guide carries this limit through later optimization and splits.
    The trainable backdrop starts after the measured seed rows and is left alone.
    """
    start = now()
    centers = model.points[:seed_count].get()[:, :3]
    local_radius = model.guide[:seed_count].get()[:, 8].astype("f8")
    distance = cKDTree(cameras[:, :3]).query(centers, 1, workers=5)[0]
    distance = np.maximum(distance, model.world * 0.0003)
    # Numerical widths are one standard deviation. No bound comes from test-camera positions.
    max_fraction = 0.05
    min_fraction = 0.018
    if mode == "narrow":
        min_fraction = 0.012
        max_fraction = 0.032
    if mode == "open":
        min_fraction = 0.030
        max_fraction = 0.078
    limit = np.minimum(
        max_fraction * distance, np.maximum(min_fraction * distance, local_radius * 3.6)
    )
    limit = np.maximum(limit, 1.0e-5 * model.world)
    # Keep the guide limit linear and clamp the stored widths in log space.
    model.kernel("bound_scales")(
        grid(seed_count),
        (256,),
        (model.points, model.guide, cp.asarray(limit, dtype="f4"), int32(seed_count)),
    )
    sync()
    return dict(
        before=int((local_radius > limit).sum()),
        count=seed_count,
        min_fraction=min_fraction,
        max_fraction=max_fraction,
        limited_rate=int((local_radius * 3.6 > limit).sum()),
        seconds=now() - start,
    )
