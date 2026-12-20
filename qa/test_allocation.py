"""Release checks for the splat budget and its independence from the step policy."""

import unittest
from unittest.mock import Mock, patch

from fit_options import MAX_POINTS, WARPSPEED_PRESETS, auto_splat, auto_train, check_settings
from warpspeed.allocation import (
    GROWTH_FRACTION,
    MAX_EXCHANGES,
    Allocation,
    reserve_slots,
    summary_lines,
    validate_summary,
)


class BudgetTests(unittest.TestCase):
    def test_contract_and_original_default(self):
        job = dict(WARPSPEED_PRESETS["Balanced"], trainer="warpspeed", final_only=True)
        self.assertEqual(MAX_POINTS, 5_500_000)
        self.assertFalse(auto_splat(job))
        self.assertFalse(auto_train(job))
        self.assertEqual(job["cap"], 600_000)
        for cap in [50000, 1_048_576, 1_048_577, 2_000_000]:
            check_settings(job | dict(cap=cap, auto_splat=True), points=47000)
        for edits in [
            dict(cap=49999),
            dict(cap=MAX_POINTS + 1),
            dict(cap=2_000_001),
            dict(cap=MAX_POINTS, auto_splat=True, spatial_mode="off"),
            dict(cap=MAX_POINTS + 1, auto_splat=True, spatial_mode="auto"),
            dict(cap=MAX_POINTS, auto_splat=True, spatial_mode="unrecognized"),
            dict(protect_surfaces=True),
            dict(protect_surfaces=1),
            dict(cap=50000.1),
            dict(auto_splat=1),
            dict(auto_splat="yes"),
            dict(trainer="brush", auto_splat=True),
        ]:
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                check_settings(job | edits)
        for mode in ("auto", "force"):
            check_settings(
                job
                | dict(cap=MAX_POINTS, auto_splat=True, spatial_mode=mode, protect_surfaces=True)
            )
        for flag in (True, False):
            for mode in ("Custom", "Auto Train", "Balanced"):
                spec = job | dict(profile=mode, auto_splat=flag)
                self.assertEqual(auto_splat(spec), flag)
                self.assertEqual(auto_train(spec), mode == "Auto Train")

    def test_temperature_uses_the_driver_or_original_fallback(self):
        from warpspeed import telemetry

        fallback = Mock(return_value=[6400, 71.5, 20.0])
        with patch.object(telemetry, "_reader", return_value=lambda: 84.0) as sensor:
            self.assertEqual(telemetry.temperature("gpu0", fallback), 84.0)
            sensor.assert_called_once_with("gpu0")
            fallback.assert_not_called()
        for unavailable in (None, lambda: None, Mock(side_effect=OSError("driver"))):
            with patch.object(telemetry, "_reader", return_value=unavailable):
                self.assertEqual(telemetry.temperature("gpu0", fallback), 71.5)
        self.assertEqual(telemetry.temperature("", fallback), 71.5)
        self.assertEqual(fallback.call_count, 4)

    def test_storage_bound_preserves_growth_and_export(self):
        for cap in [50000, 600000, 1048577, 2000000, 5500000]:
            for seeds in [32, 1024, 47305, cap - 1, cap]:
                peak = seeds + round(seeds * 0.08)
                for _ in range(10):
                    peak += int(peak * 0.205)
                allocated = reserve_slots(cap, seeds, panorama=False)
                self.assertLessEqual(allocated, cap)
                self.assertGreaterEqual(allocated, min(cap, peak + cap // 100))
                self.assertEqual(reserve_slots(cap, seeds, panorama=True), cap)
        self.assertLess(reserve_slots(600000, 65323, panorama=False), 500000)
        for invalid in [0, 600001]:
            with self.assertRaises(ValueError):
                reserve_slots(600000, invalid, panorama=False)

    def test_observation_windows_are_complete_camera_passes(self):
        for size in (12, 110, 200, 471, 500, 840, 1500, 2724):
            rule = Allocation(size, 600000)
            self.assertEqual(rule.period % size, 0)
            self.assertEqual(rule.start % size, 0)
            self.assertGreaterEqual(rule.start, 1250)
            self.assertGreaterEqual(rule.period, 450)
            self.assertFalse(rule.can_adjust(rule.start + 2 * rule.period - 1))
        self.assertFalse(Allocation(2724, 600000).can_adjust(30_000))
        self.assertTrue(Allocation(471, 600000).can_adjust(6000))

    def test_under_observed_or_no_weak_rows_keep_standard_plan(self):
        for overlap, faint in ((0.17, 0.3), (0.85, 0.0), (0.0, 1.0)):
            r = Allocation(200, 600000)
            r.can_adjust(6000)
            self.assertEqual(r.final_growth(10000, overlap, faint), int(GROWTH_FRACTION * 10000))
            self.assertEqual(r.strength, 0.0)
            self.assertEqual(r.report["reason"], "coverage")
        r = Allocation(200, 600000)
        low = r.final_growth(10000, 0.4, 0.01)
        high = r.final_growth(10000, 0.65, 0.04)
        self.assertLess(high, low)
        self.assertGreater(high, 0)
        with self.assertRaises(ValueError):
            r.final_growth(1000, 1.02, 0.4)

    def test_a_busy_pass_skips_reuse_and_cannot_expand_the_budget(self):
        r = Allocation(500, 460000)
        self.assertTrue(r.can_adjust(30000))
        r.final_growth(350000, 0.7, 0.04)
        self.assertIsNone(r.observe(1499, 4))
        self.assertEqual(r.observe(1500, 32), 0.0)
        for event, work in enumerate((100, 116, 101, 114, 120), 1):
            for t in range(1, r.period + 1):
                response = r.observe(r.start + (event - 1) * r.period + t, work)
                if t != r.period:
                    self.assertIsNone(response)
            if event in (1, 3, 4):
                self.assertAlmostEqual(response, 0.065)
                r.record(20)
            else:
                self.assertEqual(response, 0.0)
        self.assertEqual(r.rounds, 3)
        self.assertEqual(r.report["recycled"], 60)
        self.assertEqual(len(r.report["windows"]), 5)
        self.assertEqual(r.reference, 50000)
        self.assertIsNone(r.observe(9000, 10))

    def test_six_approved_windows_close_the_budget(self):
        r = Allocation(471, 460000)
        self.assertTrue(r.can_adjust(6000))
        r.final_growth(350000, 0.7, 0.04)
        events = []
        for step in range(1, 6001):
            fraction = r.observe(step, 100)
            if fraction:
                self.assertAlmostEqual(fraction, 0.065)
                events.append(step)
                r.record(100)
        self.assertEqual(events, [1884, 2355, 2826, 3297, 3768, 4239])
        self.assertEqual(r.rounds, MAX_EXCHANGES)
        self.assertEqual(r.report["recycled"], 600)

    def test_empty_pass_never_recycles(self):
        r = Allocation(500, 600000)
        r.can_adjust(6000)
        r.final_growth(500, 0.64, 0.03)
        for step in range(1500, 2001):
            self.assertFalse(r.observe(step, 0))
        self.assertEqual(r.rounds, 0)

    def test_project_report_can_be_omitted_only_on_an_older_job(self):
        stat = dict(
            mode="adaptive",
            reserved=500000,
            first_full=None,
            last_growth=1250,
            recycled=6000,
            skipped=2,
        )
        info = dict(step=6000, cap=600000, auto_splat=True, allocation=stat)
        validate_summary(stat, 6000, 420000, 600000, True)
        self.assertIn("Auto Splat", " ".join(summary_lines(info, 420000)))
        self.assertEqual(summary_lines({}, 600), [])
        for changes in [
            dict(mode="manual"),
            dict(recycled=-1),
            dict(skipped=True),
            dict(last_growth=1700),
            dict(last_growth=1249),
            dict(first_full=1500),
            dict(mode="random"),
            dict(reserved=700000),
            dict(reserved=350000),
        ]:
            invalid = stat | changes
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_summary(invalid, 6000, 420000, 600000, True)
            self.assertEqual(summary_lines(info | dict(allocation=invalid), 420000), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
