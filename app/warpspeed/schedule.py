"""Plan the single additional deletion from the actual training budget.

These decisions are CPU-only. The estimator, UI and tests can use them
without initializing CUDA. Step indices start at one. A window (start, end]
contains only stable rows and ends at a camera-shuffle boundary.
"""

from __future__ import annotations

from math import ceil

from .allocation import LAST_GROWTH_STEP, LAST_REUSE_STEP, MIN_REUSE_INTERVAL

# Six views with measured depth, plus twelve different verification views.
MIN_CHECK_VIEWS = 18


def removal_window(
    views: int, horizon: int, *, adaptive: bool, reached_cap: bool
) -> tuple[int, int] | None:
    """Reserve one full camera pass after the proposed removal.

    A long job uses the same initial growth and observation windows as
    Balanced. For shorter budgets, move the check earlier if there is room.
    In an especially large scan we can observe a partial pass after growth,
    but must protect every row that received no observations.
    """
    if views < MIN_CHECK_VIEWS:
        return None
    warm = 3700 if adaptive or reached_cap else 1550
    start = ceil(warm / views) * views
    if adaptive:
        first = ceil(LAST_GROWTH_STEP / views) * views
        period = ceil(MIN_REUSE_INTERVAL / views) * views
        start = max(start, first + period)
    if start + views >= horizon:
        start = ceil(LAST_GROWTH_STEP / views) * views
    end = start + views
    if end + views > horizon:
        end = ((horizon - views) // views) * views
        start = max(LAST_GROWTH_STEP, end - views)
    if end - start < min(512, views):
        return None
    return start, end


def exchange_step(step: int, views: int, horizon: int) -> int | None:
    """One optional donor exchange, also followed by a complete pass."""
    exchange = step + ceil(MIN_REUSE_INTERVAL / views) * views
    return exchange if exchange <= LAST_REUSE_STEP and exchange + views <= horizon else None
