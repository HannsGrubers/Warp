"""Auto Splat's decision rule. All observations come from normal training.

Keep the arithmetic here independent of CUDA and Qt. The learner supplies
the measurements, applies the decisions and records them with each fit.
"""

from __future__ import annotations

import math

from fit_options import RECOVERY_BOUNDED, RECOVERY_NAMES, RECOVERY_OFF, RECOVERY_ORIGINAL

GROWTH_INTERVAL = 125
LAST_GROWTH_STEP = 1250
GROWTH_FRACTION = 0.205
MIN_REUSE_INTERVAL = 450
LAST_REUSE_STEP = 4300

# Retain regular splitting for areas that are only seen occasionally. At
# high overlap, hold back part of the final growth request. The
# retirement pass and the subsequent exchanges use complete camera windows.
MIN_OVERLAP = 1 / 3
STRONG_OVERLAP = 0.60
FAINT_PEAK = 0.15
FAINT_FRACTION = 0.02
FINAL_SPLIT_MIN = 0.035
EXCHANGE_FRACTION = 0.065
MAX_EXCHANGES = 6
MAX_TILE_RATIO = 1.15


def reserve_slots(cap: int, landmarks: int, *, panorama: bool) -> int:
    """Upper-bound addressable rows, keeping the user's logical cap intact.

    A perspective fit can add up to 8% trainable background, then at most
    ten 20.5% expansions. The export-only layer takes at most 1% of cap.
    Round the SH plane stride up for GPU memory alignment. Panorama seeding
    depends on the requested capacity, so leave its full allocation alone.
    """
    if not 0 < landmarks <= cap:
        raise ValueError("The seed must fit inside the splat limit.")
    if panorama:
        return cap
    rows = landmarks + round(landmarks * 0.08)
    for _ in range(LAST_GROWTH_STEP // GROWTH_INTERVAL):
        rows += int(rows * GROWTH_FRACTION)
    upper = rows + cap // 100
    return min(cap, (upper + 255) // 256 * 256)


class Allocation:
    """Trade some final growth for better placement when training views overlap.

    The first nine growth rounds are untouched. Near the tenth, check whether
    a large fraction of the model updates in each view and weak rows exist.
    Count work over complete, equal-length passes through all cameras.
    """

    def __init__(self, views: int, physical: int):
        self.start = math.ceil(LAST_GROWTH_STEP / views) * views
        self.period = math.ceil(MIN_REUSE_INTERVAL / views) * views
        self.end = LAST_REUSE_STEP
        self.strength = 0.0
        self.work = 0
        self.reference = 0
        self.rounds = 0
        self.report = dict(reserved=physical, reason="initial", withheld=0, recycled=0, windows=[])

    def can_adjust(self, total_steps: int) -> bool:
        # Keep a full observation window after the last possible exchange.
        self.end = min(LAST_REUSE_STEP, total_steps - self.period)
        if self.start + self.period > self.end:
            self.report["reason"] = "short"
            return False
        return True

    def final_growth(self, live: int, overlap: float, faint: float) -> int:
        """Return a growth request. The split kernel still checks each parent."""
        if not 0 <= overlap <= 1 or not 0 <= faint <= 1:
            raise ValueError("Invalid splat visibility measurement.")
        repeated = max(0.0, min(1.0, (overlap - MIN_OVERLAP) / (STRONG_OVERLAP - MIN_OVERLAP)))
        self.strength = repeated * min(1.0, faint / FAINT_FRACTION)
        if int(live * EXCHANGE_FRACTION * self.strength) == 0:
            self.strength = 0.0
        fraction = GROWTH_FRACTION - self.strength * (GROWTH_FRACTION - FINAL_SPLIT_MIN)
        wanted = int(fraction * live)
        self.report.update(
            overlap=overlap,
            faint=faint,
            reason="adaptive" if self.strength else "coverage",
            withheld=int(GROWTH_FRACTION * live) - wanted,
        )
        return wanted

    def observe(self, step: int, pairs: int) -> float | None:
        """Return None while collecting, zero to reset, or a permitted fraction.

        The first complete pass is the work reference. No additional renders or
        device readbacks are required. A high-cost window skips the exchange.
        This controls future decisions, not a hard bound on GPU milliseconds.
        """
        if step > self.end or self.rounds >= MAX_EXCHANGES or step < self.start:
            return None
        if step == self.start:
            return 0.0
        self.work += pairs
        if (step - self.start) % self.period:
            return None
        if not self.reference:
            self.reference = self.work
        permitted = self.reference > 0 and self.work <= self.reference * MAX_TILE_RATIO
        self.report["windows"].append(dict(step=step, pairs=self.work, allowed=permitted, moved=0))
        self.work = 0
        if permitted:
            self.rounds += 1
            return EXCHANGE_FRACTION * self.strength
        return 0.0

    def record(self, moved: int):
        self.report["windows"][-1]["moved"] = int(moved)
        self.report["recycled"] += int(moved)


def check_recovery(data, step, saved, retired, expected):
    """Accept a small, typed recovery record. Return the number removed at the late check."""
    error = "Invalid surface recovery report."
    if data is None:
        if expected != RECOVERY_OFF:
            raise ValueError(error)
        return 0
    if (
        not isinstance(data, dict)
        or expected not in (RECOVERY_BOUNDED, RECOVERY_ORIGINAL)
        or data.get("mode") != expected
    ):
        raise ValueError(error)
    for key in ("decision", "proposed", "removed", "updates"):
        if type(data.get(key)) is not int or data[key] < 0:
            raise ValueError(error)
    at, proposed, removed, updates = (
        data[k] for k in ("decision", "proposed", "removed", "updates")
    )
    status = data.get("status")
    if at and not LAST_GROWTH_STEP < at <= step:
        raise ValueError(error)
    if not removed:
        if at:
            if status != "preserved" or proposed > (saved + 1) // 2:
                raise ValueError(error)
        elif status not in ("pending", "short", "few_views", "no_depth") or proposed:
            raise ValueError(error)
        if updates or data.get("depth_weight") is not None:
            raise ValueError(error)
        return 0
    weight = data.get("depth_weight")
    if (
        not at
        or removed > retired
        or not removed <= proposed <= (saved + removed + 1) // 2
        or updates != step - at
        or status != ("active" if updates else "ready")
        or type(weight) not in (float, int)
        or not 0.48 <= weight <= 1.44
        or (expected == RECOVERY_ORIGINAL and weight != 0.48)
    ):
        raise ValueError(error)
    return removed


def validate_summary(
    report, step: int, saved: int, cap: int, enabled: bool, recovery=RECOVERY_OFF
) -> None:
    """Validate a child's short checkpoint report before persisting it."""
    error = "Invalid splat allocation report."
    if not isinstance(report, dict):
        raise ValueError(error)
    reasons = ("initial", "adaptive", "coverage", "short", "full") if enabled else ("manual",)
    if report.get("mode") not in reasons:
        raise ValueError(error)
    for name in ("reserved", "recycled", "skipped"):
        if type(report.get(name)) is not int or report[name] < 0:
            raise ValueError(error)
    if not saved <= report["reserved"] <= cap:
        raise ValueError(error)
    if not enabled and report["reserved"] != cap:
        raise ValueError(error)
    for key in ("last_growth", "first_full"):
        at = report.get(key)
        if at is not None and not (type(at) is int and 1 <= at <= step):
            raise ValueError(error)
    last = report.get("last_growth")
    if last and (last % GROWTH_INTERVAL or last > LAST_GROWTH_STEP):
        raise ValueError(error)
    retired = report.get("retired", 0)
    if type(retired) is not int or not 0 <= retired <= cap - saved:
        raise ValueError(error)
    if not enabled and recovery != RECOVERY_OFF:
        raise ValueError(error)
    late = check_recovery(report.get("surface"), step, saved, retired, recovery)
    # The earlier contraction can only happen below cap on adaptive jobs.
    # A checked late cut may reduce a previously full model.
    if saved + retired > report["reserved"] or (retired > late and report["mode"] != "adaptive"):
        raise ValueError(error)
    if report.get("first_full") is not None and saved + late != cap:
        raise ValueError(error)
    if report["mode"] == "full" and report.get("first_full") is None:
        raise ValueError(error)
    if report["mode"] == "adaptive" and step < LAST_GROWTH_STEP:
        raise ValueError(error)


def summary_lines(info, saved):
    """Show useful final counts. Older projects have no allocation details."""
    cap = info.get("cap")
    data = info.get("allocation")
    if type(cap) is not int or cap < saved or not isinstance(data, dict):
        return []
    enabled = info.get("auto_splat") is True
    try:
        validate_summary(
            data, int(info["step"]), saved, cap, enabled, info.get("surface_recovery", RECOVERY_OFF)
        )
    except (ValueError, TypeError, KeyError, OverflowError):
        # A project file can be external. Do not display arbitrary log fields.
        return []
    lines = [f"{saved:,} of {cap:,} splats"]
    if enabled and data["mode"] != "full":
        reason = {
            "initial": "Standard early growth",
            "short": "Limited camera passes",
            "full": "Splat limit reached",
            "coverage": "Standard growth for coverage",
            "adaptive": "Adjusted growth",
        }[data["mode"]]
        lines.append(f"Auto Splat   ·   {reason}")
    full = data.get("first_full")
    last = data.get("last_growth")
    if full:
        prefix = "Auto Splat   ·   " if enabled and data["mode"] == "full" else ""
        lines.append(f"{prefix}Limit reached at step {full:,}")
    elif last:
        lines.append(f"Last growth at step {last:,}")
    if data.get("retired"):
        lines.append(f"{data['retired']:,} redundant splats retired")
    if data["recycled"]:
        lines.append(f"{data['recycled']:,} slot reassignments")
    surface = data.get("surface")
    if surface:
        lines.append(recovery_text(surface, finished=bool(info.get("stop_reason"))))
    return lines


def recovery_text(surface, *, finished=False):
    """Describe decisions from validated fields, without echoing untrusted log text."""
    mode = RECOVERY_NAMES[surface["mode"]]
    status = surface["status"]
    if status == "active":
        message = f"{surface['updates']:,} updates after step {surface['decision']:,}"
        if surface["mode"] == RECOVERY_BOUNDED:
            message += f"\nDepth weight   ·   0.48 to {surface['depth_weight']:.2f}"
    else:
        message = {
            "ready": "Saved at removal" if finished else "Starts next step",
            "pending": "Ended before check" if finished else "Awaiting surface check",
            "preserved": "No late removal approved",
            "short": "Too few steps for a full recovery pass",
            "few_views": "Too few views for separate checks",
            "no_depth": "No reliable depth observations",
        }[status]
    return f"Recovery   ·   {mode}\n{message}"
