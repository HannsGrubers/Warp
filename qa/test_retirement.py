"""Exercise the one-time allocation decision without consulting CUDA or scan data."""

import unittest

import numpy as np

from warpspeed.allocation import summary_lines, validate_summary
from warpspeed.retirement import (
    MAX_PEAK_MASS,
    MAX_REMOVED_MASS,
    MAX_RETIRED_FRACTION,
    survivors,
)


class RetirementTests(unittest.TestCase):
    def setUp(self):
        # Ten children per measured point. The first in each family is strong.
        self.ids = np.arange(1000, dtype=np.int32) % 100
        self.stats = np.empty((1000, 4), dtype=np.float32)
        self.stats[:] = (1, 12, 0.001, 0.001)
        self.stats[:100] = (12, 24, 12, 4)

    def decide(self, strength=1.0):
        return survivors(self.stats, self.ids, 100, strength)

    def test_protect_background_close_views_and_tied_representatives(self):
        self.ids[100:110] = 900
        self.stats[110:120, 2:] = self.stats[10:20, 2:]
        self.stats[120:130, 2:] = MAX_PEAK_MASS
        # Force every eligible slot to be taken by making most rows ineligible.
        self.ids[165:] = 100
        keep, report = self.decide()
        np.testing.assert_array_equal(keep, np.r_[0:130, 165:1000])
        self.assertEqual(report["removed"], 35)
        self.assertLessEqual(report["relative_mass"], MAX_REMOVED_MASS)
        self.assertEqual(set(self.ids[keep]), set(self.ids))

    def test_count_budget_and_order(self):
        for strength in (0.25, 0.75, 1.0):
            keep, report = self.decide(strength)
            self.assertEqual(keep.dtype, np.uint64)
            self.assertTrue(np.all(keep[1:] > keep[:-1]))
            maximum = int(1000 * MAX_RETIRED_FRACTION * strength)
            self.assertEqual(report["removed"], maximum)
            self.assertEqual(report["remaining"], len(keep))
            np.testing.assert_array_equal(keep, np.r_[0:100, 100 + maximum : 1000])
            self.assertLessEqual(report["relative_mass"], strength * MAX_REMOVED_MASS)

    def test_many_small_contributions_hit_the_mass_budget(self):
        self.stats[100:, 2:] = (0.5, 0.05)
        keep, report = self.decide()
        total = self.stats[:, 2].sum(dtype=np.float64)
        self.assertLess(report["removed"], 1000 * MAX_RETIRED_FRACTION)
        self.assertAlmostEqual(report["relative_mass"], 0.5 * report["removed"] / total)
        self.assertLessEqual(report["relative_mass"], MAX_REMOVED_MASS)
        self.assertGreater(0.5 * (report["removed"] + 1), total * MAX_REMOVED_MASS)
        self.assertIn(0, keep)

    def test_empty_window_zero_strength_and_one_row_per_family_are_noops(self):
        self.assertIsNone(self.decide(0.0)[0])
        self.assertIsNone(survivors(self.stats[:100], self.ids[:100], 100, 1.0)[0])
        self.stats.fill(0.0)
        self.assertIsNone(self.decide()[0])

    def test_invalid_evidence_cannot_change_the_model(self):
        for value in (-1.0, float("nan"), float("inf")):
            self.stats[-1, 2] = value
            with self.assertRaises(ValueError):
                self.decide()
        self.stats.fill(0.0)
        self.ids[-1] = -1
        with self.assertRaises(ValueError):
            self.decide()
        self.ids[-1] = 1
        with self.assertRaises(ValueError):
            self.decide(1.01)

    def test_summary_stays_compatible_and_rejects_overclaims(self):
        data = dict(
            mode="adaptive",
            reserved=1100,
            last_growth=1250,
            first_full=None,
            recycled=60,
            skipped=0,
        )
        validate_summary(data, 3000, 900, 1200, True)
        info = dict(cap=1200, step=3000, auto_splat=True, allocation=data | dict(retired=100))
        self.assertIn("100 redundant splats retired", " ".join(summary_lines(info, 900)))
        for wrong in (-1, True, 0.5, 201, 301):
            with self.assertRaises(ValueError):
                validate_summary(data | dict(retired=wrong), 3000, 900, 1200, True)
        with self.assertRaises(ValueError):
            validate_summary(data | dict(retired=1, mode="coverage"), 3000, 900, 1200, True)


if __name__ == "__main__":
    unittest.main()
