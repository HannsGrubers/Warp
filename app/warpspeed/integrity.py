"""Protect geometry before mutating a proposed set of rows.

Use the same limits for every scene. Early contraction, late retirement and
donor reassignment all check the group before any row is changed.
"""

from __future__ import annotations

from math import ceil
from time import perf_counter

import numpy as np

from .engine import cp
from .layout import gather_rows
from .retirement import survivors
from .surface import inspect


class Integrity:
    """Own the decision log. Never keep references to a learner or camera images."""

    def __init__(self):
        # Maximum sampled losses in the measured layer, inferred layer
        # and total opacity. The independent panel has separate limits.
        self.limits = (0.025, 0.12, 0.08)
        self.events = []
        self.early_vote = None

    def check(self, learner, step, kind, ids):
        """Keep only proposed IDs that survived every applicable veto."""
        if not len(ids):
            return ids
        if not learner.setup.get("guide_obs"):
            # A point-only import can have plausible colors but no usable
            # multi-camera depth supervision. Keep all proposed rows.
            return ids[:0]
        model = learner.model
        start = perf_counter()
        n = len(learner.cameras)
        mask = np.zeros(model.count, dtype="u1")
        mask[ids] = 1
        if kind == "exchange" and self.early_vote is not None:
            early_step, saved = self.early_vote
            self.early_vote = None
            if early_step == step:
                # The base learner can recycle slots immediately after its
                # first contraction. Those two decisions must not cancel.
                mask[saved] = 0
        last = kind == "late"
        count = min(384, max(48, ceil(n / 8))) if last else (24 if kind == "exchange" else 36)
        if last:
            count = min(count, max(1, n - 12))
        phase = 0.5 if last else (len(self.events) * 0.38196601125 + 0.2) % 1.0
        flags, raw = inspect(learner, mask, self.limits, count, phase=phase)
        event = dict(
            kind=kind,
            step=step,
            live=model.count,
            proposed=len(ids),
            requested=int(mask.sum()),
            screen=raw,
            probes=raw["view_count"],
        )
        mask[flags != 0] = 0
        reason = self.evidence(raw)
        if last and not reason and mask.any():
            seen = np.asarray(raw["cameras"])
            others = np.setdiff1d(np.arange(n, dtype=np.int32), seen)
            if len(others) < 12:
                reason = "Insufficient distinct cameras for a cross-check"
            else:
                # Verify the retained set on a separate slice of the path.
                # The learner cannot see any reserved depth labels here.
                check = others[
                    np.rint(np.linspace(0, len(others) - 1, min(24, len(others)))).astype("i4")
                ]
                _, verification = inspect(
                    learner, mask, self.limits, len(check), explicit=check, protect=False
                )
                event.update(verification=verification, probes=len(seen) + len(check))
                reason = self.verify(verification)
        if reason:
            mask.fill(0)
        retained = ids[mask[ids] != 0]
        event.update(removed=len(retained), status=reason or "ok", seconds=perf_counter() - start)
        self.events.append(event)
        return retained

    @staticmethod
    def evidence(stats):
        if stats["breaches"] or stats["remaining_holes"]:
            return "Unresolved optical constraint"
        if stats["measured_views"] < 6 or stats["measured"] < 512:
            return "Too little measured depth"
        return ""

    @staticmethod
    def verify(stats):
        if stats["measured_views"] < 6 or stats["measured"] < 512:
            return "Too little verification depth"
        if stats["measured_before"] > 0.25:
            return "Measured layer"
        if stats["proxy_before"] > 0.50:
            return "Inferred layer"
        if stats["opening"] > 0.10:
            return "Lost opacity"
        if stats["new_holes"] > 0.055:
            return "New holes"
        return ""

    def contract(self, learner, step, strength):
        """Check the original learner's early reduction at its original time."""
        model = learner.model
        live = model.count
        keep, report = survivors(
            model.split_stats[:live].get(),
            model.ancestor[:live].get(),
            learner.setup["landmarks"],
            strength,
        )
        if keep is None:
            return report
        candidates = np.ones(live, bool)
        candidates[keep] = False
        ids = self.check(learner, step, "early", np.flatnonzero(candidates))
        active = np.ones(live, bool)
        active[ids] = False
        self.early_vote = (step, np.flatnonzero(candidates[active]))
        if len(ids):
            weight = model.split_stats[:live, 2].get().astype("f8")
            report["relative_mass"] = float(weight[ids].sum() / max(weight.sum(), 1.0e-8))
            gather_rows(model, cp.asarray(np.flatnonzero(active).astype("u8")))
            model.count = live - len(ids)
        else:
            report["relative_mass"] = 0.0
        return dict(report, removed=len(ids), remaining=model.count)

    def donors(self, learner, step, slots, n):
        """Audit donor disappearance before the native split kernel reuses them."""
        values = slots[:n].get().astype("u4", copy=False)
        ids = self.check(learner, step, "exchange", values)
        return cp.asarray(ids, dtype="u8"), len(ids)
