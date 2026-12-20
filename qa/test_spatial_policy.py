"""CPU checks for selection of a spatial layout, memory budgeting and old jobs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from spatial_policy import choose, memory_cap

from fit_options import (
    WARPSPEED_PRESETS,
    check_settings,
    protect_surfaces,
    validate_surface_finish,
)


class SpatialSelection(unittest.TestCase):
    def test_small_and_very_short_scans_do_not_open_the_dataset(self):
        for n, steps in ((240_000, 6000), (600_000, 1250)):
            route = choose(None, (480, 640), 100, 600_000, n, steps)
            self.assertFalse(route["tiled"])
            self.assertIsNone(route["visible_fraction"])
        self.assertTrue(choose(None, (480, 640), 100, 600_000, 240_000, 6000, "force")["tiled"])

    def test_equal_size_different_camera_overlap(self):
        with tempfile.TemporaryDirectory() as scratch:
            base = Path(scratch)
            n = 85
            np.savez(
                base / "cameras.npz",
                C=np.zeros((n, 3)),
                R=np.broadcast_to(np.eye(3), (n, 3, 3)),
                f=np.full(n, 460.0),
                fy=np.full(n, 470.0),
                pp=np.array([320.0, 240.0]),
            )
            for inside in (1.0, 0.85, 0.30):
                points = np.zeros((8000, 3))
                points[:, 2] = 2
                points[int(inside * len(points)) :, 0] = 4
                np.savez(base / "seed.npz", xyz=points, why=np.zeros(len(points), "u1"))
                pick = choose(base, (480, 640), n, 600_000, 600_000, 6000)
                self.assertAlmostEqual(inside, pick["visible_fraction"], places=3)
                self.assertEqual(pick["tiled"], inside < 0.55)
                self.assertFalse(
                    choose(base, (480, 640), n, 600_000, 600_000, 6000, "off")["tiled"]
                )

    def test_wide_and_memory_constrained_jobs(self):
        values = dict(
            scene=None, shape=(648, 864), views=1657, limit=5500000, slots=5500000, steps=6000
        )
        trial = choose(**values)
        self.assertTrue(trial["tiled"] and trial["stream"])
        for field in ("masked", "checkpoint"):
            other = choose(**values, **{field: True})
            self.assertGreater(other["estimated_bytes"], trial["estimated_bytes"])
        expected = memory_cap(5500000, 648 * 864, 1657, stream=True)
        self.assertEqual(expected, trial["estimated_bytes"])
        values.update(limit=3000000, slots=3000000)
        self.assertFalse(choose(**values)["stream"])
        self.assertTrue(choose(**values, free=8 * 1024**3)["stream"])
        with self.assertRaises(ValueError):
            choose(**values, requested="off")
        with self.assertRaises(ValueError):
            choose(**(values | {"limit": 5_500_001}))

    def test_job_compatibility_and_invalid_records(self):
        job = dict(WARPSPEED_PRESETS["Balanced"], trainer="warpspeed", final_only=True)
        check_settings(job)
        self.assertFalse(protect_surfaces(job))
        for feature in ({"spatial_mode": "auto"}, {"protect_surfaces": True}):
            with self.assertRaises(ValueError):
                check_settings(job | feature)
            check_settings(job | feature | {"auto_splat": True})
        validate_surface_finish(dict(state="pending", strengthened=0, vetoed=0), 3000, 100)
        valid = dict(state="checked", strengthened=20, vetoed=15)
        validate_surface_finish(valid, 4000, 100)
        for bad in [
            None,
            [],
            valid | dict(strengthened=True),
            valid | dict(strengthened=86),
            valid | dict(vetoed=-1),
            valid | dict(state="no_depth"),
            valid | dict(state="pending"),
        ]:
            with self.assertRaises(ValueError):
                validate_surface_finish(bad, 4000, 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
