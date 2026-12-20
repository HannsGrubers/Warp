"""Keep surface support during the remaining updates of a checked fit.

A successful late removal leaves overlapping splats with fewer neighbors to
cover the same material. The ordinary learner can keep shrinking those rows
even though their combined support was checked just before removal. Enter the
recovery phase once. The usual optimizer, camera stream and appearance solve
remain in charge for the rest of the run.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from fit_options import RECOVERY_BOUNDED, RECOVERY_ORIGINAL

if TYPE_CHECKING:
    from .strategy import Learner

# The depth channel already rewards visible mass near a measured return
# and penalizes obstruction in front. Increase that existing term together
# with its visibility derivative. It is zero where there is no depth guide.
DEPTH_GAIN = 3.0

# These control different effects. WIDTH_GAIN scales Adam's learned log-width
# update. SHRINK_GAIN scales the additional constant log-width decay applied
# at each supported observation. A width rate change alone leaves that
# second pressure operating at full strength.
WIDTH_GAIN = 0.70
SHRINK_GAIN = 0.60

# Let a surviving row reposition and turn, with a smaller step. Scale the
# proximal pull to the original guide by the same amount. Color, Adam history,
# camera order, the hard scale limits and the fixed logit decay stay unchanged.
GEOMETRY_GAIN = 0.85

# This separate loss sees only unmeasured rays with transmission above 0.20.
# It cannot identify a surface on its own. Use this modest weight only after
# the measured multi-view check. Existing masks still zero invalid gradients.
COVERAGE_GAIN = 2.0


def adjusted(parameters: dict[str, float]) -> dict[str, float]:
    """Return a new mapping so the run log still describes the pre-cut fit."""
    return {
        **parameters,
        "weight": parameters["weight"] * DEPTH_GAIN,
        "width": parameters["width"] * WIDTH_GAIN,
        "decay": parameters["decay"] * SHRINK_GAIN,
        "motion": parameters["motion"] * GEOMETRY_GAIN,
        "orient": parameters["orient"] * GEOMETRY_GAIN,
        "opa": parameters["opa"] * GEOMETRY_GAIN,
        "lock": parameters["lock"] * GEOMETRY_GAIN,
    }


def bounded_weight(
    base: float, requested: float, mean_confidence: float, surface: float, gap: float
) -> float:
    """Limit aggregate added guidance without touching the trained baseline.

    For each grid cell the additional near-return coefficient cannot exceed
    confidence * surface * (new - base). The agreement factor is in [0, 1].
    Average over all cells including missing ones. For a fully open ray the
    unmeasured derivative is gap * (1 - 0.20), using the native threshold.
    """
    if not math.isfinite(mean_confidence) or not 0.0 < mean_confidence <= 1.0:
        return base
    if surface <= 0.0 or gap <= 0.0 or requested <= base:
        return base
    allowance = (1.0 - 0.20) * gap
    return min(requested, base + allowance / (surface * mean_confidence))


def begin_recovery(learner: Learner, step: int, total_steps: int) -> bool:
    """Start after the verified gather. A vetoed or empty decision does nothing."""
    if (
        learner.recovery_mode not in (RECOVERY_BOUNDED, RECOVERY_ORIGINAL)
        or learner.retirement is None
    ):
        raise RuntimeError("Enable checked surface recovery before training.")
    previous = learner.log["recovery"]
    if previous["active"]:
        return False
    policy = learner.retirement
    if policy.last != step or not policy.report or policy.report[-1]["step"] != step:
        raise RuntimeError("No matching retirement decision.")
    action = policy.report[-1]
    if not action["removed"]:
        previous.update(state="preserved", step=step)
        return False
    # The learner also supports early contractions and donor exchanges.
    # Only an approved late deletion is allowed to change the update rule.
    if learner.integrity is None or not learner.integrity.events:
        raise RuntimeError("Missing surface check.")
    event = learner.integrity.events[-1]
    if (
        event["kind"] != "late"
        or event["step"] != step
        or event["status"] != "ok"
        or event["removed"] != action["removed"]
        or learner.model.count != action["live"] - action["removed"]
    ):
        raise RuntimeError("The checked and applied removals differ.")
    if total_steps - step < len(learner.cameras) or not learner.setup.get("guide_obs"):
        raise RuntimeError("A surface group was removed without time or observations for recovery.")

    updated = adjusted(learner.parameters)
    mean_confidence = float(learner.setup.get("mean_weight", 0.0))
    bounded = learner.recovery_mode == RECOVERY_BOUNDED
    base = learner.parameters["weight"]
    requested = updated["weight"] if bounded else base
    # Original depth is the tested no-boost control. The earlier gradient
    # stays in use, including its behavior at partially occluded pixels.
    updated["weight"] = bounded_weight(
        base, requested, mean_confidence, learner.parameters["surface"], learner.coverage_weight
    )
    if bounded:
        learner.model.depth_floor = base
        learner.model.inverse_reward = 1.0 / learner.parameters["surface"]
    learner.parameters = updated
    learner.coverage_weight *= COVERAGE_GAIN
    previous.update(
        state="active",
        active=True,
        after=step,
        first=step + 1,
        planned_end=total_steps,
        removed=action["removed"],
        params=updated.copy(),
        min_depth_weight=base,
        agreement=bounded,
        requested_depth_weight=requested,
        mean_confidence=mean_confidence,
        coverage=learner.coverage_weight,
    )
    return True


def checkpoint_summary(learner: Learner, step: int) -> dict:
    """Report only work already done, even for early finishes and partial saves."""
    log = learner.log["recovery"]
    decision = learner.retirement.report
    action = decision[-1] if decision else {}
    at = action.get("step", 0)
    removed = action.get("removed", 0)
    updates = step - at if removed else 0
    if removed:
        if not log["active"] or updates < 0:
            raise RuntimeError("Invalid recovery checkpoint.")
        log.update(through=step, updates=updates)
    return dict(
        mode=learner.recovery_mode,
        status="ready" if removed and not updates else log["state"],
        decision=at,
        proposed=action.get("photo_choice", 0),
        removed=removed,
        updates=updates,
        depth_weight=learner.parameters["weight"] if removed else None,
    )
