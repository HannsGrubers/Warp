"""Budget a final-only run without keeping unused Adam state through the color solve."""

from __future__ import annotations

from .device import cp
from .engine import sync


def release_training(learner):
    """Only call once, with training finished. Interim checkpoints cannot do this."""
    sync()
    m = learner.model
    if hasattr(m, "finished"):
        raise RuntimeError("The optimizer has already been released.")
    m.finished = True
    pool = cp.get_default_memory_pool()
    before = pool.used_bytes()
    m.last_writers = None
    for field in (
        "guide",
        "geometry_mean",
        "geometry_second_moment",
        "sh_mean",
        "sh_second_moment",
        "split_stats",
        "sums",
        "loss_terms",
        "secondary_loss",
    ):
        if hasattr(m, field):
            setattr(m, field, None)
    # The protected export still needs the measured depths and the ancestry
    # separating learned background rows from real landmarks.
    if not learner.protect_surfaces:
        m.ancestor = None
        learner.depths = None
    sync()
    after = pool.used_bytes()
    # Drop unused CuPy blocks before the large contiguous allocation.
    pool.free_all_blocks()
    return dict(before=before, after=after, released=before - after)
