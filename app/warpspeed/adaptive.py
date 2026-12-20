"""Move weak splats to visible detail without increasing the row count."""

from .device import cp
from .engine import float32, grid, int32


def migrate(
    model,
    point_count,
    ratio=0.055,
    threshold=0.55,
    protect=False,
    *,
    learner=None,
    step=0,
):
    """Rank disjoint parent and replacement lists from the last observation window.

    The kernel excludes distant bootstrap splats and uses the original peak-mass
    threshold. Reset statistics even if the active set has no suitable donors.
    """
    # Optional support protection. Keep the strongest member of every
    # measured family, even if the entire family falls below the threshold.
    model.restore_order()
    best = cp.uint64(0)
    if protect:
        best = cp.zeros(point_count, dtype=cp.float32)
        model.kernel("lineage_mass")(
            grid(model.count),
            (256,),
            (
                model.split_stats,
                model.ancestor,
                int32(model.count),
                int32(point_count),
                best,
            ),
        )
    parents = cp.empty(model.count, dtype=cp.uint64)
    slots = cp.empty_like(parents)
    counts = cp.zeros(2, dtype=cp.int32)
    model.kernel("rank_reuse")(
        grid(model.count),
        (256,),
        (
            model.split_stats,
            model.ancestor,
            int32(model.count),
            int32(point_count),
            float32(threshold),
            best,
            parents,
            slots,
            counts,
        ),
    )
    eligible, available = counts.get()
    count = min(int(model.count * ratio), int(eligible), int(available))
    if count:
        parents.sort()
        slots.sort()
        guard = learner.integrity if learner is not None else None
        if guard is not None:
            slots, count = guard.donors(learner, step, slots, count)
        if count:
            model.split_ranked(parents, slots, count)
    model.split_stats.fill(0.0)
    return count
