"""Decide when a Warpspeed fit has stopped making material progress.

This part has no CUDA or Qt imports. The training child and the supervisor
can arrive at the same decision from the same stream of measurements.
The thresholds describe gains over adjacent windows at two time scales.
"""

from __future__ import annotations

import math
from collections import deque
from statistics import fmean

PERIOD = 500
WINDOW = 4
LONG_WINDOW = 8
PATIENCE = 3
MIN_VIEWS = 6
MIN_PASSES = 3
# Improvement over the 2,000 updates separating window centers.
MIN_PSNR_GAIN = 0.10  # dB
MIN_EDGE_GAIN = 0.50  # percent reduction in luma-gradient error
MIN_COVERAGE_GAIN = 0.10  # percentage points fewer low-opacity pixels
DIP_ALLOWANCE = 0.15  # wait for an ordinary view if the last check was unusually weak

REASONS = {
    "steps": "Requested steps reached",
    "plateau": "Improvement slowed",
    "limit": "Step limit reached",
    "manual": "Finished on request",
}


def earliest_stop(view_count):
    """A short ceiling is still honored, even before useful monitoring is possible."""
    first = (2 * WINDOW + PATIENCE - 1) * PERIOD
    return max(first, math.ceil(MIN_PASSES * view_count / PERIOD) * PERIOD)


def robust_mean(values):
    """Trim symmetric outliers so one hard view cannot drive a decision alone."""
    ordered = sorted(values)
    skip = len(ordered) // 8
    return fmean(ordered[skip : len(ordered) - skip])


def trend(history):
    """Compare each camera to itself first, then summarize across cameras."""
    size = len(history) // 2
    # Both horizons report equivalent gains per 2,000 steps. A short
    # plateau cannot hide an improvement sustained over the longer window.
    scale = WINDOW / size
    psnr, edges, coverage = [], [], []
    for rows in zip(*history, strict=True):
        old, recent = rows[:size], rows[size:]
        psnr.append(fmean(x["psnr"] for x in recent) - fmean(x["psnr"] for x in old))
        start = fmean(x["edge"] for x in old)
        # Subpixel flat regions have little measurable contrast. A small
        # denominator floor keeps numerical noise from looking like detail.
        edges.append(100.0 * (start - fmean(x["edge"] for x in recent)) / max(start, 0.1 / 255))
        coverage.append(100.0 * (fmean(x["low"] for x in old) - fmean(x["low"] for x in recent)))
    return {
        "gain_db": scale * robust_mean(psnr),
        "edge_gain_pct": scale * robust_mean(edges),
        "coverage_gain_pp": scale * fmean(coverage),
    }


def still_improving(change):
    return (
        change["gain_db"] >= MIN_PSNR_GAIN
        or change["edge_gain_pct"] >= MIN_EDGE_GAIN
        or change["coverage_gain_pp"] >= MIN_COVERAGE_GAIN
    )


class Monitor:
    """Bounded-memory decision record for an explicitly automatic job."""

    def __init__(self, view_count, limit):
        self.view_count = view_count
        self.limit = limit
        self.minimum = earliest_stop(view_count)
        self.checks = 0
        self.quiet = 0
        self.history = deque(maxlen=2 * LONG_WINDOW)
        self.panel = None
        self.stopped = False
        self.enabled = limit > self.minimum

    def due(self, step):
        return self.enabled and not self.stopped and 0 < step < self.limit and step % PERIOD == 0

    def observe(self, step, samples):
        """Consume exactly one complete panel. Never infer a stop from missing data."""
        if type(step) is not int or not self.due(step) or step != (self.checks + 1) * PERIOD:
            raise ValueError("Auto Train received an unexpected step.")
        if not isinstance(samples, list) or len(samples) > min(24, self.view_count):
            raise ValueError("Invalid Auto Train panel.")
        ids = tuple(row["view"] for row in samples)
        if len(set(ids)) != len(ids) or any(
            type(i) is not int or not 0 <= i < self.view_count for i in ids
        ):
            raise ValueError("Invalid Auto Train camera index.")
        if self.panel is not None and ids != self.panel:
            raise ValueError("Auto Train camera selection changed during fitting.")
        for row in samples:
            if not (
                type(row["n"]) is int
                and row["n"] >= 64
                and -1.0e-5 <= row["psnr"] <= 121
                and 0 <= row["edge"] <= 2.001
                and 0 <= row["low"] <= 1
            ):
                raise ValueError("Invalid Auto Train measurement.")

        self.panel = ids
        self.checks += 1
        result = dict(step=step, checks=self.checks, views=len(ids), quiet=0, stop=False)
        if len(ids) < MIN_VIEWS:
            # Heavy masks leave too little evidence. Finish at the user's
            # limit instead of treating absent pixels as a perfect fit.
            self.enabled = False
            return dict(result, state="insufficient")
        self.history.append(tuple(dict(x) for x in samples))
        current = fmean(x["psnr"] for x in samples)
        result.update(
            psnr=current,
            edge=fmean(x["edge"] for x in samples),
            low=fmean(x["low"] for x in samples),
        )
        if len(self.history) < 2 * WINDOW:
            return dict(result, state="measuring")

        recent = list(self.history)
        change = trend(recent[-2 * WINDOW :])
        broad = trend(recent[len(recent) % 2 :])
        result.update(change, sustained=broad)
        improving = still_improving(change) or still_improving(broad)
        self.quiet = 0 if improving else self.quiet + 1
        result["quiet"] = self.quiet
        if step < self.minimum:
            return dict(result, state="covering")
        if improving:
            return dict(result, state="improving")
        if self.quiet < PATIENCE:
            return dict(result, state="checking")
        # Avoid ending on one downward spike. Bound that deferral so a
        # steadily deteriorating fit cannot keep extending itself.
        ordinary = fmean(v["psnr"] for rows in recent[-WINDOW:] for v in rows)
        if current + DIP_ALLOWANCE < ordinary and self.quiet < 2 * PATIENCE:
            return dict(result, state="dip")
        self.stopped = True
        return dict(result, state="plateau", stop=True)


def verify_stop(step, limit, reason, monitor, manual_requested):
    """Require evidence of every early exit before treating its PLY as a final model.

    A normal intermediate checkpoint has no stop reason. A late click during
    export cannot retroactively turn that checkpoint into a completed run.
    """
    if step == limit:
        valid = reason == ("limit" if monitor is not None else "steps")
    elif reason == "manual":
        valid = manual_requested
    elif monitor is not None and monitor.stopped:
        valid = reason == "plateau" and step == monitor.checks * PERIOD
    else:
        valid = reason is None
    if not valid or not 0 < step <= limit:
        raise ValueError("Training ended without a verified stop condition.")


def progress_text(summary):
    """Use a short explanation in the live panel. Detailed values stay in the log."""
    state = summary["state"]
    if state == "insufficient":
        return "Too few unmasked views. Continuing to Max steps."
    if state == "measuring":
        return f"Measuring progress on {summary['views']} views"
    if state == "covering":
        return "Completing the initial camera passes"
    if state == "plateau":
        return "Improvement slowed. Saving this fit."
    if state == "dip":
        return "Checking a temporary drop in quality"
    if state == "improving":
        return "Still improving"
    return f"Small gains on {summary['quiet']} of {PATIENCE} checks"
