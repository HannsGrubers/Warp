"""Closed-form residual fitting in the existing spherical harmonic basis.
No stored test frames or camera-specific display state.
"""

from time import perf_counter as now

import numpy as np

from .device import cp
from .engine import float32, grid, int32, sync
from .engine import module as training_module


def module():
    """Use the training module's projection and SH basis for the color pass."""
    return training_module()


def collect(model, cameras, images, stride=1, *, detail=False, review=None):
    """Build one weighted linear system per splat using the current geometry.

    Measure clipped RGB error on each 8 by 8 patch. Auto Splat also
    preserves differences within the patch. Both paths accumulate a
    single weighted correction using the same visibility derivative.
    """
    kernels = module()
    patch_residual = kernels.get_function("detail_residual" if detail else "patch_residual")
    collect_color = kernels.get_function("collect_color")
    if review is not None and stride != 1:
        raise ValueError("Surface review requires the complete training camera list.")
    visibility = kernels.get_function("color_visibility" if review is None else "layer_visibility")
    fields = 4 if review is None else review.adjoint_fields
    adjoint = cp.empty((model.count, fields), dtype=cp.int64)
    votes = cp.uint64(0) if review is None else review.votes
    # 186 planes = 136 lower-triangle entries + 48 RHS entries + weight + view count.
    data = cp.zeros((186, model.count), "f4")
    height, width = images.shape[1:3]
    for view in range(0, len(cameras), stride):
        extra = ()
        if review is None:
            model.forward(cameras[view], width, height)
        else:
            depths = review.depths[view]
            model.forward(cameras[view], width, height, depths=depths, layers=review.through)
            extra = (
                model.prediction,
                review.through,
                depths,
                int32(depths.shape[1]),
                int32(depths.shape[0]),
            )
        mask = model.exclusions.get(view)
        patch_residual(
            ((width + 7) // 8, (height + 7) // 8),
            (64,),
            (
                model.prediction,
                images[view],
                int32(width),
                int32(height),
                model.pixel_gradient,
                mask.pixel if mask is not None else cp.uint64(0),
            ),
        )
        if mask is not None:
            from .exclusions import hide

            hide(model, mask, model.pixel_gradient)
        # Only rows with a nonempty projected footprint can receive a
        # contribution. The collect kernel consumes exactly those same IDs.
        if model.atlas is not None and model.active < 0.5 * model.count:
            if model.active:
                model.kernel("clear_rows")(
                    grid(model.active),
                    (256,),
                    (adjoint, model.visit, int32(model.active), int32(fields // 2)),
                )
        else:
            adjoint.fill(0)
        visibility(
            model.tiles,
            (256,),
            (
                model.projected,
                model.sort_keys,
                model.tile_ranges,
                int32(width),
                int32(height),
                model.last_hit,
                model.pixel_gradient,
                adjoint,
            )
            + extra,
        )
        collect_color(
            grid(max(1, model.active)),
            (256,),
            (
                model.points,
                model.camera_params,
                adjoint,
                int32(model.count),
                data,
                int32(model.active),
                model.visit,
                model.projected,
                int32(width),
                int32(height),
                votes,
            ),
        )
        if view + stride < len(cameras) and hasattr(images, "prefetch"):
            images.prefetch(view + stride)
    return data


def solve(data, reg=0.0025, limit=0.80):
    """Solve for 16 RGB basis corrections per splat. Optionally cap their joint norm."""
    count = data.shape[1]
    kernels = module()
    solve_color = kernels.get_function("solve_color")
    delta = cp.zeros((48, count), "f4")
    # A warp solves one 16 by 16 system. Four warps share each block.
    solve_color(((count + 3) // 4,), (32, 4), (data, int32(count), float32(reg), delta))
    if limit > 0:
        kernels.get_function("clamp_color")(
            grid(count), (256,), (delta, int32(count), float32(limit))
        )
    return delta


def check_color(delta, observations):
    """Keep the finite-value gate, view threshold and RMS without on-demand reductions."""
    count = delta.shape[1]
    norms = cp.empty(count, dtype=cp.float32)
    module().get_function("color_norms")(grid(count), (256,), (delta, int32(count), norms))
    square = norms.get()
    if not np.isfinite(square).all():
        raise ValueError("Non-finite final color coefficients.")
    return float(np.sqrt(square.mean(dtype=np.float64) / 48)), int(
        np.count_nonzero(observations.get() >= 3)
    )


def correction(
    model, cameras, images, stride=1, reg=0.0025, limit=0.80, *, detail=False, review=None
):
    """Fit detached SH corrections without changing optimizer state.

    With detail enabled, the fine and broad gains are already included in
    the right-hand sides. Apply the norm limit to their joint solution.
    """
    start = now()
    data = collect(model, cameras, images, stride, detail=detail, review=review)
    sync()
    aggregation_seconds = now() - start
    delta = solve(data, reg, limit)
    rms, valid = check_color(delta, data[185])
    log = dict(
        total_s=now() - start,
        aggregation_s=aggregation_seconds,
        views=len(cameras[::stride]),
        valid=valid,
        rms=rms,
        reg=reg,
        limit=limit,
        detail=detail,
    )
    return delta, log
