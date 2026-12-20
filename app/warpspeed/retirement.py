"""Find redundant rows after a complete pass through the training images.

This decision runs at most once per fit. Keep it independent of the GPU so the
ranking, exclusions and budget can be checked on small, hand-built examples.
"""

from __future__ import annotations

import numpy as np

# Both budgets are ceilings. At partial overlap the policy scales both down.
MAX_RETIRED_FRACTION = 0.17
MAX_REMOVED_MASS = 0.005
MAX_PEAK_MASS = 1.8


def survivors(
    stats: np.ndarray, ancestry: np.ndarray, landmarks: int, strength: float
) -> tuple[np.ndarray | None, dict]:
    """Return increasing row IDs to keep, or None when compaction has no work.

    For each splat the last three statistics are contributing updates, total
    visible mass and maximum visible mass in a single view. Mass is the sum of
    alpha times the remaining transmittance over all affected pixels. It counts
    visible pixel equivalents, including fractional contributions.
    """
    count = len(ancestry)
    if (
        ancestry.shape != (count,)
        or stats.shape != (count, 4)
        or not np.issubdtype(ancestry.dtype, np.integer)
        or landmarks <= 0
        or not 0 <= strength <= 1
        or (ancestry < 0).any()
        or not np.isfinite(stats).all()
        or (stats[:, 1:] < 0).any()
    ):
        raise ValueError("Invalid evidence for splat retirement.")

    updates, mass, peak = stats[:, 1:].T
    measured = ancestry < landmarks
    best = np.zeros(landmarks, dtype=mass.dtype)
    np.maximum.at(best, ancestry[measured], mass[measured])

    # Never retire a trainable backdrop. Preserve the strongest remaining
    # representative of every measured point, including all ties at zero.
    eligible = measured & (peak < MAX_PEAK_MASS)
    eligible[measured] &= mass[measured] < best[ancestry[measured]]
    choices = np.flatnonzero(eligible)

    # Rare close views are valuable, as are faint contributions repeated
    # across many cameras. The same proxy orders donors in rank_reuse.
    cost = 0.70 * peak[choices] + 0.30 * mass[choices] / np.sqrt(np.maximum(updates[choices], 1.0))
    ranked = choices[np.argsort(cost, kind="stable")]
    spent = np.cumsum(mass[ranked], dtype=np.float64)
    total = float(mass.sum(dtype=np.float64))
    allowance = total * MAX_REMOVED_MASS * strength
    limit = int(count * MAX_RETIRED_FRACTION * strength)
    removed = min(limit, int(np.searchsorted(spent, allowance, side="right"))) if total else 0
    report = dict(
        before=count,
        eligible=len(choices),
        removed=removed,
        remaining=count - removed,
        strength=strength,
        relative_mass=0.0,
    )
    if removed == 0:
        return None, report

    keep = np.ones(count, dtype=bool)
    keep[ranked[:removed]] = False
    report["relative_mass"] = float(spent[removed - 1] / total)
    return np.flatnonzero(keep).astype(np.uint64), report
