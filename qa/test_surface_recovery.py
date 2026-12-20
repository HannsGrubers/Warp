"""Exercise the shipped scheduler, phase transition and saved metadata."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from auto_train import earliest_stop
from fit_options import WARPSPEED, check_settings, surface_recovery
from warpspeed.allocation import LAST_GROWTH_STEP, summary_lines, validate_summary
from warpspeed.controller import Retirement
from warpspeed.decision import LIMITS, decide
from warpspeed.integrity import Integrity
from warpspeed.recovery import begin_recovery, bounded_weight, checkpoint_summary
from warpspeed.schedule import exchange_step, removal_window
from warpspeed.surface import view_indices


def learner(mode="bounded", confidence=0.5):
    base = dict(
        weight=0.48,
        lock=0.12,
        motion=2.25,
        orient=2.15,
        surface=0.27,
        width=3.1,
        decay=0.0016,
        opa=1.65,
        color=0.8,
    )
    action = dict(step=3000, live=1000, removed=100, photo_choice=150)
    return SimpleNamespace(
        recovery_mode=mode,
        retirement=SimpleNamespace(last=3000, report=[action]),
        integrity=SimpleNamespace(events=[dict(action, kind="late", status="ok")]),
        model=SimpleNamespace(count=900, depth_floor=0.0, inverse_reward=0.0),
        coverage_weight=0.012,
        parameters=base,
        cameras=range(500),
        log=dict(params=base, recovery=dict(active=False, state="pending", mode=mode)),
        setup=dict(guide_obs=1000, mean_weight=confidence),
    )


class Planning(unittest.TestCase):
    def test_balanced_decisions_match_tested_windows(self):
        for n, adaptive, full, expected in (
            (471, True, False, (3768, 4239)),
            (500, False, True, (4000, 4500)),
            (480, False, False, (1920, 2400)),
            (2724, False, False, (1250, 2724)),
            (3000, False, False, (1250, 3000)),
        ):
            self.assertEqual(removal_window(n, 6000, adaptive=adaptive, reached_cap=full), expected)

    def test_every_supported_size_has_time_or_abstains(self):
        for n in range(12, 3001):
            for steps in (
                1,
                1000,
                1250,
                1999,
                4000,
                earliest_stop(n),
                6000,
                6001,
                30000,
                2147483647,
            ):
                for adaptive in (False, True):
                    w = removal_window(n, steps, adaptive=adaptive, reached_cap=False)
                    if w is None:
                        continue
                    start, end = w
                    self.assertGreaterEqual(n, 18)
                    self.assertGreaterEqual(start, LAST_GROWTH_STEP)
                    self.assertGreaterEqual(end - start, min(n, 512))
                    self.assertLessEqual(end - start, n)
                    self.assertEqual(end % n, 0)
                    self.assertLessEqual(end + n, steps)
                    more = exchange_step(end, n, steps)
                    if more is not None:
                        self.assertGreaterEqual(more - end, n)
                        self.assertLessEqual(more + n, steps)

    def test_short_and_long_custom_runs(self):
        for n, steps in ((12, 10000), (350, 1250), (3000, 5999)):
            self.assertIsNone(removal_window(n, steps, adaptive=False, reached_cap=False))
        self.assertIsNotNone(removal_window(3000, 30000, adaptive=False, reached_cap=False))
        self.assertIsNone(exchange_step(2400, 480, 3300))


class RemovalGuards(unittest.TestCase):
    def test_no_depth_and_few_views_are_not_approved(self):
        for n, obs, reason in [(14, 500, "few_views"), (80, 0, "no_depth"), (500, 500, "short")]:
            m = learner()
            m.cameras = range(n)
            m.setup["guide_obs"] = obs
            m.allocation = SimpleNamespace(strength=1)
            m.first_full = None
            r = Retirement(1600)
            r.plan(m)
            self.assertIsNone(r.last)
            self.assertEqual(m.log["recovery"]["state"], reason)
            if not obs:
                self.assertEqual(Integrity().check(m, 1250, "exchange", np.array([7])).size, 0)

    def test_color_screen_stops_at_first_failure(self):
        zero = {k: 0.0 for k in LIMITS}
        for field, bound in LIMITS.items():
            for out_of_range in (bound + 0.001, float("nan")):
                trial = dict(
                    usable=12,
                    choices=[
                        dict(zero, removed=2),
                        dict(zero, removed=4) | {field: out_of_range},
                        dict(zero, removed=6),
                    ],
                )
                self.assertEqual(decide(trial, 6), 2)
                self.assertIn(field, trial["stop"])
        self.assertEqual(decide(dict(usable=11, choices=[dict(zero, removed=2)]), 6), 0)

    def test_late_guard_refuses_residual_risk(self):
        m = learner()
        m.panorama = False
        m.cameras = range(18)
        # Six views vote first. Only survivors can reach the disjoint twelve.
        for change in (
            {},
            {"new_holes": 0.056},
            {"opening": 0.11},
            {"proxy_before": 0.51},
            {"measured_before": 0.26},
            {"measured": 511},
            {"measured_views": 5},
        ):
            panels = []

            def inspect(fit, mask, limits, count, *, phase=0.5, explicit=None, protect=True):
                flags = np.zeros_like(mask)
                views = explicit if explicit is not None else view_indices(18, False, count, phase)
                panels.append(set(views))
                result = dict(
                    cameras=views.tolist(),
                    view_count=len(views),
                    breaches=0,
                    remaining_holes=0,
                    measured_views=len(views),
                    measured=600,
                    opening=0.0,
                    proxy_before=0.0,
                    measured_before=0.0,
                    new_holes=0.0,
                )
                if protect:
                    flags[7] = 1
                else:
                    self.assertEqual(np.flatnonzero(mask).tolist(), [11, 15])
                    result.update(change)
                return flags, result

            guard = Integrity()
            with patch("warpspeed.integrity.inspect", inspect):
                removed = guard.check(m, 3000, "late", np.array([7, 11, 15]))
            self.assertEqual(removed.tolist(), [] if change else [11, 15])
            self.assertEqual([len(p) for p in panels], [6, 12])
            self.assertFalse(panels[0] & panels[1])
            self.assertEqual(m.model.count, 900)

    def test_same_step_exchange_cannot_reuse_a_protected_row(self):
        m = learner()
        guard = Integrity()
        guard.early_vote = (2210, np.array([2, 4]))
        evidence = dict(
            cameras=[], view_count=24, breaches=0, remaining_holes=0, measured_views=8, measured=512
        )
        with patch("warpspeed.integrity.inspect", return_value=(np.zeros(900), evidence)):
            donors = guard.check(m, 2210, "exchange", np.array([2, 3, 4, 5]))
        self.assertEqual(donors.tolist(), [3, 5])
        self.assertIsNone(guard.early_vote)


class SurfaceTransition(unittest.TestCase):
    def test_policy_and_legacy_jobs(self):
        job = dict(trainer=WARPSPEED, steps=6000, cap=600000, final_only=True, degree=3)
        self.assertEqual(surface_recovery(job), "off")
        self.assertEqual(surface_recovery(job | dict(auto_splat=True)), "off")
        for mode in ("bounded", "original", "off"):
            check_settings(job | dict(surface_recovery=mode, auto_splat=True))
        for bad in ("fixed", "always", None, [], False, {}, 1):
            with self.assertRaises(ValueError):
                check_settings(job | dict(surface_recovery=bad, auto_splat=True))
        for bad in (job, dict(trainer="brush")):
            with self.assertRaises(ValueError):
                check_settings(bad | dict(surface_recovery="bounded"))

    def test_bound_and_exact_control(self):
        for c in (0.0, -1.0, 1.1, float("nan"), float("inf")):
            self.assertEqual(bounded_weight(0.48, 1.44, c, 0.27, 0.012), 0.48)
        for c in (0.00001, 0.1, 0.5, 1.0):
            m = learner(confidence=c)
            self.assertTrue(begin_recovery(m, 3000, 6000))
            expected = min(1.44, 0.48 + 0.0096 / (0.27 * c))
            self.assertAlmostEqual(m.parameters["weight"], expected)
            self.assertEqual(m.model.depth_floor, 0.48)
            self.assertAlmostEqual(m.model.inverse_reward, 1.0 / 0.27)
            self.assertEqual(m.log["params"]["weight"], 0.48)
            self.assertFalse(begin_recovery(m, 3000, 6000))
            self.assertEqual(m.coverage_weight, 0.024)
            self.assertEqual(m.parameters["color"], 0.8)
            self.assertEqual(m.parameters["width"], 3.1 * 0.7)
        m = learner("original")
        begin_recovery(m, 3000, 9000)
        self.assertEqual(m.parameters["weight"], 0.48)
        self.assertEqual(m.model.inverse_reward, 0.0)
        self.assertEqual(m.coverage_weight, 0.024)
        self.assertEqual(m.parameters["decay"], 0.0016 * 0.6)

    def test_denied_cut_leaves_parameters_alone(self):
        m = learner()
        m.retirement.report[0]["removed"] = 0
        self.assertFalse(begin_recovery(m, 3000, 6000))
        self.assertIs(m.parameters, m.log["params"])
        self.assertEqual(m.coverage_weight, 0.012)
        self.assertEqual(checkpoint_summary(m, 6000)["status"], "preserved")

    def test_mismatched_trigger_is_rejected(self):
        for field, value in (("kind", "early"), ("status", "veto"), ("removed", 5), ("step", 3001)):
            m = learner()
            m.integrity.events[0][field] = value
            with self.assertRaises(RuntimeError):
                begin_recovery(m, 3000, 6000)
            self.assertIs(m.parameters, m.log["params"])

    def test_full_cap_then_retirement_and_manual_stop(self):
        m = learner()
        begin_recovery(m, 3000, 6000)
        allocation = dict(
            mode="full",
            reserved=1000,
            first_full=500,
            last_growth=500,
            recycled=1,
            skipped=0,
            retired=100,
        )
        for step in (3000, 3017, 6000):
            snapshot = checkpoint_summary(m, step)
            self.assertEqual(snapshot["updates"], step - 3000)
            self.assertEqual(snapshot["status"], "ready" if step == 3000 else "active")
            self.assertEqual(m.log["recovery"]["through"], step)
            data = allocation | dict(surface=snapshot)
            validate_summary(data, step, 900, 1000, True, "bounded")
            view = dict(
                allocation=data, auto_splat=True, step=step, cap=1000, surface_recovery="bounded"
            )
            self.assertIn("Bounded", " ".join(summary_lines(view, 900)))
            for change in (
                dict(removed=101),
                dict(mode="original"),
                dict(updates=step),
                dict(depth_weight=float("nan")),
                dict(proposed=501),
                dict(status="<html>"),
                dict(decision=True),
            ):
                forged = data | dict(surface=snapshot | change)
                with self.assertRaises(ValueError):
                    validate_summary(forged, step, 900, 1000, True, "bounded")
                self.assertFalse(summary_lines(view | dict(allocation=forged), 900))
        with self.assertRaises(ValueError):
            validate_summary(allocation, 6000, 900, 1000, True, "bounded")


if __name__ == "__main__":
    unittest.main(verbosity=2)
