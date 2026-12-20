"""Pure CPU choice, run once per fit after collecting one complete permutation."""

from __future__ import annotations

import numpy as np


def retirement_order(stats, ancestry, landmarks):
    """Return low-value row IDs in increasing retirement order.

    During this observation pass, the first and last fields store cumulative
    and peak omission cost. Preserve rare but important viewpoints.
    The sort is stable, including zero observations and ties.
    """
    n = len(ancestry)
    if (
        not n
        or stats.shape != (n, 4)
        or ancestry.shape != (n,)
        or landmarks <= 0
        or not np.issubdtype(ancestry.dtype, np.integer)
        or np.any(ancestry < 0)
        or not np.isfinite(stats).all()
        or np.any(stats < 0)
    ):
        raise ValueError("Invalid removal observations")
    total, _, mass, peak = stats.T
    # Visible mass provides a counterweight in low-contrast areas.
    score = np.power(total + 2.0 * peak, 0.68) * np.power(np.maximum(mass, 0.01), 0.32)
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite omission score")
    keep = ancestry >= landmarks
    measured = np.flatnonzero(~keep)
    top = np.full(landmarks, -np.inf, dtype=score.dtype)
    np.maximum.at(top, ancestry[measured], score[measured])
    ties = measured[score[measured] == top[ancestry[measured]]]
    # Preserve one representative per measured point, even among ties.
    chosen = np.full(landmarks, n, dtype="i4")
    np.minimum.at(chosen, ancestry[ties], ties)
    keep[chosen[chosen < n]] = True
    candidates = np.flatnonzero(~keep)
    return candidates[np.argsort(score[candidates], kind="stable")], int(keep.sum()), score
