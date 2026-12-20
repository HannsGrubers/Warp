"""Exercise the CPU decision, validation and completion rules with synthetic readings."""

from __future__ import annotations

import math
import unittest

from auto_train import LONG_WINDOW, PATIENCE, PERIOD, Monitor, earliest_stop, verify_stop
from fit_options import (
    AUTO_TRAIN,
    MAX_STEPS,
    WARPSPEED,
    WARPSPEED_PRESETS,
    auto_train,
    check_settings,
)


def readings(quality=30.0, edge=0.01, low=0.1, count=12):
    return [dict(view=i, n=512, psnr=quality + i * 0.01, edge=edge, low=low) for i in range(count)]


def feed(monitor, limit, sampler):
    history = []
    for n in range(1, limit + 1):
        step = n * PERIOD
        if monitor.due(step):
            history.append(monitor.observe(step, sampler(n)))
    return history


class TrainingModes(unittest.TestCase):
    def setUp(self):
        self.job = dict(
            WARPSPEED_PRESETS["Balanced"], trainer=WARPSPEED, mode="auto", final_only=True
        )

    def test_auto_lens_is_independent_of_training(self):
        self.assertFalse(auto_train(self.job))
        self.assertFalse(auto_train(dict(self.job, profile="Custom")))
        self.assertTrue(auto_train(dict(self.job, mode="reuse", profile=AUTO_TRAIN)))
        self.assertFalse(auto_train(dict(self.job, trainer="brush", profile=AUTO_TRAIN)))

    def test_exact_custom_count(self):
        for steps in (1, 35, 250, 499, 501, 6001, 29137, 30000, 100001, MAX_STEPS):
            check_settings(self.job | dict(profile="Custom", steps=steps), count=471)
        for invalid in (0, -1, True, "9000", 12500.5, MAX_STEPS + 1, None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                check_settings(self.job | dict(steps=invalid))

    def test_non_round_save_intervals(self):
        for interval in (500, 523, 10203, MAX_STEPS):
            check_settings(dict(self.job, steps=30233, interval=interval, final_only=False))
        for invalid in (1, 499, 500.5, MAX_STEPS + 1):
            with self.assertRaises(ValueError):
                check_settings(dict(self.job, final_only=False, interval=invalid))

    def test_explicit_short_custom_does_not_raise_import_cap(self):
        for kind in ("colmap", "panorama"):
            base = dict(self.job, kind=kind, mode=kind, steps=201)
            check_settings(dict(base, profile="Custom"), count=2400)
            with self.assertRaises(ValueError):
                check_settings(dict(base, profile=AUTO_TRAIN), count=2400)
            with self.assertRaises(ValueError):
                check_settings(dict(base, profile="Custom"), count=3001)

    def test_stop_contract_prevents_accidental_short_saves(self):
        verify_stop(6001, 6001, "steps", None, False)
        verify_stop(523, 6001, None, None, False)
        verify_stop(525, 6001, "manual", None, True)
        for bad in ("plateau", "limit", "manual", "steps"):
            with self.assertRaises(ValueError):
                verify_stop(4000, 6001, bad, None, False)
        auto = Monitor(471, 30000)
        verify_stop(30000, 30000, "limit", auto, False)
        with self.assertRaises(ValueError):
            verify_stop(5500, 30000, "plateau", auto, False)
        final = feed(auto, 20, lambda _: readings())[-1]["step"]
        verify_stop(final, 30000, "plateau", auto, False)
        verify_stop(final, 30000, "manual", auto, True)
        for step in (final + PERIOD, final - 1):
            with self.assertRaises(ValueError):
                verify_stop(step, 30000, "plateau", auto, False)


class Convergence(unittest.TestCase):
    def test_flat_data_stops_after_patience(self):
        m = Monitor(24, 30000)
        history = feed(m, 60, lambda _: readings())
        self.assertTrue(m.stopped)
        self.assertEqual(history[-1]["step"], earliest_stop(24))
        self.assertEqual(history[-1]["quiet"], PATIENCE)
        self.assertFalse(any(x["stop"] for x in history[:-1]))
        self.assertFalse(m.due(history[-1]["step"] + PERIOD))

    def test_large_panorama_must_get_three_passes(self):
        m = Monitor(2724, 30000)
        result = feed(m, 60, lambda _: readings())
        self.assertEqual(result[-1]["step"], 8500)
        self.assertEqual(result[-1]["state"], "plateau")
        self.assertIn("covering", [x["state"] for x in result])

    def test_ceiling_is_always_terminal(self):
        m = Monitor(36, 15003)
        series = feed(m, 50, lambda n: readings(22 + n * 0.15))
        self.assertFalse(m.stopped)
        self.assertEqual(series[-1]["step"], 15000)
        self.assertFalse(m.due(15003))
        self.assertFalse(m.due(15500))
        self.assertFalse(Monitor(36, earliest_stop(36)).enabled)

    def test_score_improvement_alone_keeps_training(self):
        m = Monitor(471, 30000)
        series = feed(m, 50, lambda n: readings(22 + n * 0.1))
        self.assertEqual(series[-1]["state"], "improving")
        self.assertFalse(m.stopped)
        self.assertEqual(len(m.history), 2 * LONG_WINDOW)

    def test_edge_and_coverage_can_each_extend_a_run(self):
        for sampler in (
            lambda n: readings(edge=0.025 * (0.99**n)),
            lambda n: readings(low=0.21 - 0.002 * n),
        ):
            m = Monitor(471, 30000)
            result = feed(m, 35, sampler)
            self.assertEqual(result[-1]["state"], "improving")
            self.assertFalse(m.stopped)

    def test_short_plateau_does_not_hide_longer_trend(self):
        m = Monitor(471, 30000)
        history = feed(m, 24, lambda n: readings(22 + 0.30 * min(n, 15)))
        self.assertLess(history[-1]["gain_db"], 0.01)
        self.assertGreater(history[-1]["sustained"]["gain_db"], 0.1)
        self.assertFalse(m.stopped)

    def test_delay_one_weak_reading(self):
        m = Monitor(12, 30000)
        end = earliest_stop(12) // PERIOD
        history = feed(m, end + 3, lambda n: readings(28 if n == end else 30))
        self.assertEqual(history[end - 1]["state"], "dip")
        self.assertTrue(history[-1]["stop"])
        self.assertGreater(history[-1]["step"], end * PERIOD)

    def test_one_outlier_is_trimmed(self):
        m = Monitor(30, 30000)

        def odd(n):
            batch = readings()
            batch[0]["psnr"] += n
            return batch

        self.assertTrue(feed(m, 15, odd)[-1]["stop"])

    def test_heavily_masked_data_never_proves_convergence(self):
        m = Monitor(48, 30000)
        record = m.observe(500, readings(count=5))
        self.assertEqual(record["state"], "insufficient")
        self.assertFalse(m.due(1000))
        self.assertFalse(m.stopped)

    def test_invalid_samples_are_never_reported_as_progress(self):
        for name, value in (
            ("psnr", math.nan),
            ("edge", math.inf),
            ("low", -0.1),
            ("view", 1),
            ("view", 12),
            ("n", 2),
        ):
            m = Monitor(12, 30000)
            data = readings()
            data[0][name] = value
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                m.observe(PERIOD, data)

    def test_out_of_order_measurements_and_changed_views_are_rejected(self):
        m = Monitor(12, 30000)
        m.observe(PERIOD, readings())
        for step, items in (
            (500, readings()),
            (750, readings()),
            (1500, readings()),
            (1000, readings(count=11)),
        ):
            with self.assertRaises(ValueError):
                m.observe(step, items)

    def test_aligned_replay_reproduces_decision(self):
        first, second = Monitor(471, 30000), Monitor(471, 30000)

        def signal(i):
            return readings(23 + math.log(1 + min(i, 24)))

        self.assertEqual(feed(first, 60, signal), feed(second, 60, signal))
        self.assertTrue(first.stopped)


if __name__ == "__main__":
    unittest.main(verbosity=2)
