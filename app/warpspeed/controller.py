"""Measure the effect of removing splats as a group, then compact once.

Only the stable observation window reuses the sensitivity statistic for
omission costs. After compaction the existing split logic owns it again.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np

from .adaptive import migrate
from .allocation import LAST_GROWTH_STEP
from .decision import decide
from .device import cp
from .engine import sync
from .layout import gather_rows
from .panel import test as test_cuts
from .rank import retirement_order
from .schedule import MIN_CHECK_VIEWS, exchange_step, removal_window


class Retirement:
    """One policy per fit, with no intervention when evidence is insufficient."""

    def __init__(self, horizon: int):
        self.horizon = horizon
        self.first = None
        self.last = None
        self.recovery = None
        self.report = []

    def plan(self, learner):
        views = len(learner.cameras)
        window = removal_window(
            views,
            self.horizon,
            adaptive=bool(learner.allocation.strength),
            reached_cap=learner.first_full is not None,
        )
        if not learner.setup.get("guide_obs"):
            learner.log["recovery"]["state"] = "no_depth"
        elif views < MIN_CHECK_VIEWS:
            learner.log["recovery"]["state"] = "few_views"
        elif window is None:
            learner.log["recovery"]["state"] = "short"
        else:
            self.first, self.last = window

    def before(self, learner, step):
        if self.first is not None and step == self.first + 1:
            learner.model.split_stats.fill(0.0)
            learner.model.pricing = True

    def after(self, learner, step):
        if step == LAST_GROWTH_STEP:
            self.plan(learner)
        if self.first is None or step <= self.first:
            learner._reuse_if_due(step)
        elif step == self.last:
            self.report.append(self.compact(learner, step))
            learner.model.pricing = False
            learner.model.split_stats.fill(0.0)
            if self.report[-1]["removed"]:
                self.recovery = exchange_step(step, len(learner.cameras), self.horizon)
        elif step == self.recovery:
            moved = migrate(
                learner.model,
                learner.setup["landmarks"],
                ratio=0.04,
                threshold=3.0,
                protect=True,
                learner=learner,
                step=step,
            )
            learner.log["reuse"].append([step, moved])

    def compact(self, learner, step):
        """Screen the ranked proposal, check the survivors and gather all live state together."""
        model = learner.model
        model.restore_order()
        live = model.count
        extra = learner.log["completion"]["count"]
        total = live + extra
        sync()
        start = perf_counter()
        stats = model.split_stats[:live].get()
        ancestry = model.ancestor[:live].get()
        order, protected, score = retirement_order(stats, ancestry, learner.setup["landmarks"])
        observations = step - self.first
        skipped = 0
        if observations < len(learner.cameras):
            observed = stats[order, 1] > 0
            skipped = int(np.count_nonzero(~observed))
            order = order[observed]
            protected += skipped

        # No model is mutated until both the RGB panel and the optical
        # guard have approved the actual group. Offer at most half the rows.
        bound = total - total // 2
        trial = test_cuts(learner, order)
        requested = decide(trial, min(len(order), bound))
        removed = learner.integrity.check(learner, step, "late", order[:requested])
        k = len(removed)
        if k:
            keep = np.ones(live, dtype=bool)
            keep[removed] = False
            survivors = np.flatnonzero(keep).astype(np.uint64)
            if len(survivors) != live - k or not len(survivors):
                raise RuntimeError("Invalid surface removal indices.")
            gather_rows(model, cp.asarray(survivors))
            model.count = len(survivors)
        sync()

        def proportion(values):
            return float(
                values[removed].sum(dtype=np.float64) / max(values.sum(dtype=np.float64), 1.0e-8)
            )

        return dict(
            mode="automatic",
            step=step,
            live=live,
            estimated=extra,
            protected=protected,
            target=total - bound,
            removed=k,
            photo_choice=requested,
            left=total - k,
            budget_limited=bound > len(order),
            observations=observations,
            never_observed_protected=skipped,
            training_views=len(learner.cameras),
            extra_views=len(trial["panel"]),
            mass_fraction=proportion(stats[:, 2]),
            score_fraction=proportion(score),
            additional_s=perf_counter() - start,
            trial=trial,
        )
