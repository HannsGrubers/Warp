"""Pre-publication safety screen using training images only.

All limits apply to the temporary model before recovery. They are engineering
proxies. The independent after-training tests determine whether a cut succeeded.
"""

from __future__ import annotations

# Pixel and edge terms use RGB in [0,1]. Opacity limits are percentage points.
LIMITS = dict(
    db=1.60,
    tail=2.60,
    color_change=0.00035,
    contrast=0.0055,
    contrast_tail=0.011,
    changed_edges=2.50,
    new_holes=0.055,
    hole_tail=0.13,
)


def decide(trial, requested):
    trial["limits"] = LIMITS.copy()
    selection = 0
    if trial["usable"] < 12:
        trial["stop"] = "insufficient usable cameras"
        return 0
    for row in trial["choices"]:
        if row["removed"] > requested:
            break
        risks = [field for field, maximum in LIMITS.items() if not row[field] <= maximum]
        if risks:
            trial["stop"] = risks
            break
        selection = row["removed"]
    return int(selection)
