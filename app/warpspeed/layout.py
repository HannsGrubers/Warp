"""Reorder the live set for locality or compact it using one shared row mapping.

All live state changes order together. Camera data, projected splats and tile
lists stay out of the permutation because they are overwritten on the next view.
"""

from __future__ import annotations

import numpy as np

from .device import cp


def copy_planes(destination, source):
    """Transfer a rectangular prefix of matching float32 planes on the current stream."""
    assert source.ndim == destination.ndim == 2
    assert source.dtype == destination.dtype == np.float32
    assert source.shape == destination.shape
    height, width = source.shape
    if not height or not width:
        return
    assert source.strides[1] == destination.strides[1] == 4
    cp.cuda.runtime.memcpy2DAsync(
        destination.data.ptr,
        destination.strides[0],
        source.data.ptr,
        source.strides[0],
        width * 4,
        height,
        cp.cuda.runtime.memcpyDeviceToDevice,
        cp.cuda.get_current_stream().ptr,
    )


def spatial_order(model):
    """Use a Morton permutation to reduce scattered reads and writes for each view."""
    n = model.count
    if n < 1024:
        return
    blocks = ((n + 255) // 256,)
    order = cp.empty(n, dtype=cp.uint64)
    model.kernel("morton_keys")(
        blocks,
        (256,),
        (
            model.points,
            np.int32(n),
            *model.origin,
            np.float32(1.0 / model.world),
            order,
        ),
    )
    order.sort()
    gather_rows(model, order)


def compact(model, landmarks, strength):
    """Retire redundant rows before the first exchange. Keep all state aligned."""
    from .retirement import survivors

    live = model.count
    keep, report = survivors(
        model.split_stats[:live].get(), model.ancestor[:live].get(), landmarks, strength
    )
    if keep is not None:
        gather_rows(model, cp.asarray(keep))
        model.count = len(keep)
    return report


def gather_rows(model, order):
    """Apply a Morton permutation or an increasing list of surviving row IDs."""
    if model.atlas is not None:
        model.atlas.invalidate()
    n = len(order)
    blocks = ((n + 255) // 256,)
    # Geometry was consumed before the topology change. Its 12-float
    # projection buffer can carry one row array or 12 color planes at a time.
    # The next view always reprojects. No extra per-growth SH-sized buffer.
    scratch = model.projected[:n].reshape(12, n)
    gather = model.kernel("gather_rows")
    for array in (
        model.points,
        model.guide,
        model.geometry_mean,
        model.geometry_second_moment,
        model.split_stats,
        model.ancestor,
    ):
        columns = array.shape[1] if array.ndim == 2 else 1
        assert array.flags.c_contiguous and array.itemsize == 4
        gather(
            blocks,
            (256,),
            (
                order,
                array,
                np.int32(n),
                np.int32(columns),
                np.int32(1),
                np.int32(model.capacity),
                scratch,
            ),
        )
        array.data.copy_from_device_async(scratch.data, n * columns * 4)
    for array in (model.sh, model.sh_mean, model.sh_second_moment):
        for first in range(0, 48, 12):
            group = array[first : first + 12]
            gather(
                blocks,
                (256,),
                (
                    order,
                    group,
                    np.int32(n),
                    np.int32(1),
                    np.int32(12),
                    np.int32(model.capacity),
                    scratch,
                ),
            )
            copy_planes(group[:, :n], scratch)
