"""Independent CPU references for the CUDA measurements and streamed view order."""

from __future__ import annotations

import itertools
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from warpspeed.probe import Probe, summarize, view_panel


def setUpModule():
    # A separate process ensures the CuPy and driver cache settings do not
    # follow a developer back into Studio or conflict with an active scan.
    import studio_config

    scratch = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(scratch.cleanup)
    home = patch.object(studio_config, "BASE", Path(scratch.name))
    home.start()
    unittest.addModuleCleanup(home.stop)
    env = patch.dict(os.environ, {"CUDA_CACHE_DISABLE": "1"})
    env.start()
    unittest.addModuleCleanup(env.stop)


class Selection(unittest.TestCase):
    def test_spread_and_count(self):
        for n in [12, 23, 24, 25, 100, 347, 600, 2101, 3000]:
            pick = view_panel(n, False)
            self.assertEqual(len(pick), min(24, n))
            self.assertEqual(pick, tuple(sorted(set(pick))))
            self.assertLess(max(pick), n)
            self.assertGreaterEqual(min(pick), 0)
        with self.assertRaises(ValueError):
            view_panel(0, False)

    def test_all_panorama_directions_including_up_and_down(self):
        for n in (12, 18, 24, 30, 36, 72, 480, 2724, 3000):
            panel = view_panel(n, True)
            self.assertLess(max(panel), n)
            self.assertEqual(len(set(panel)), min(n, 24))
            self.assertEqual(set(view % 6 for view in panel), set(range(6)))
        with self.assertRaises(ValueError):
            view_panel(32, True)

    def test_camera_order_matches_previous_algorithm(self):
        from fit_options import MAX_STEPS
        from warpspeed.train import camera_order, order_for

        for n, total in ((12, 1), (13, 12001), (471, 6000), (2724, 30000)):
            rng = np.random.default_rng(42)
            previous = np.concatenate([rng.permutation(n) for _ in range(math.ceil(total / n))])[
                :total
            ]
            np.testing.assert_array_equal(previous, order_for(n, total))
            prefix = list(itertools.islice(camera_order(n, MAX_STEPS), total))
            np.testing.assert_array_equal(previous, prefix)
        with self.assertRaises(ValueError):
            list(camera_order(0, 12))

    def test_empty_and_nonfinite_readings(self):
        x = np.zeros((2, 3, 4), "f4")
        self.assertEqual(summarize([0, 1], x), [])
        x[0, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            summarize([0, 1], x)


class PixelCheck(unittest.TestCase):
    def test_rgb_edges_masks_and_partial_blocks(self):
        from warpspeed.device import cp

        random = np.random.default_rng(903)
        h, w = 171, 293
        pred = random.uniform(-0.3, 1.5, size=(h, w, 4)).astype("f4")
        image = random.integers(0, 256, size=(h, w, 3), dtype="u1")
        excluded = random.random((h, w)) < 0.17
        # Force a blocked right neighbor and a blocked lower neighbor, with
        # the associated centers unmasked.
        excluded[1:5, 1:8] = False
        excluded[1, 2] = True
        excluded[2, 5] = True
        indices = np.mgrid[: h // 4, : w // 4] * 4 + 1
        y, x = indices
        eligible = ~(excluded[y, x] | excluded[y + 1, x] | excluded[y, x + 1])
        rendered = cp.asarray(pred)
        bits = cp.asarray(np.packbits(excluded, bitorder="little"))
        model = SimpleNamespace(
            forward=lambda *a, **kw: rendered,
            exclusions={
                1: SimpleNamespace(pixel=bits),
                2: SimpleNamespace(pixel=cp.full(bits.size, 255, "u1")),
            },
        )
        source = SimpleNamespace(
            model=model, cameras=range(3), images=cp.asarray(np.stack([image] * 3))
        )
        rows = Probe(source, False).measure(source)
        self.assertEqual([r["view"] for r in rows], [0, 1])
        residual = np.clip(pred[:, :, :3], 0, 1).astype("f8") - image / 255.0
        gray = residual @ np.array([0.299, 0.587, 0.114])
        edges = (np.abs(gray[y, x] - gray[y + 1, x]) + np.abs(gray[y, x] - gray[y, x + 1])) * 0.5
        sq = (residual[y, x] ** 2).mean(axis=2)
        for row, valid in zip(rows, (np.ones_like(eligible), eligible), strict=True):
            self.assertEqual(row["n"], int(valid.sum()))
            self.assertAlmostEqual(row["psnr"], -10 * math.log10(sq[valid].mean()), places=5)
            self.assertAlmostEqual(row["edge"], float(edges[valid].mean()), places=6)
            self.assertAlmostEqual(row["low"], float((pred[y, x, 3][valid] < 0.5).mean()), places=7)

    def test_read_only_check_does_not_train(self):
        from warpspeed.device import cp
        from warpspeed.engine import Model

        points = np.zeros((4, 12), dtype="f4")
        points[:, 2] = [1.0, 1.5, 1.8, 2.0]
        points[:, 4:7] = -3.0
        points[:, 8] = 1.0
        model = Model(points, np.zeros((48, 4), "f4"), cap=9, world=1.0)
        model.training(np.zeros_like(points))
        cam = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 150, 150, 80, 60], "f4")
        source = SimpleNamespace(
            model=model, cameras=[cam], images=cp.zeros((1, 120, 160, 3), "u1")
        )
        fields = (
            "points",
            "sh",
            "guide",
            "ancestor",
            "geometry_mean",
            "geometry_second_moment",
            "sh_mean",
            "sh_second_moment",
            "split_stats",
        )
        before = {key: getattr(model, key).get() for key in fields}
        probe = Probe(source, False)
        self.assertEqual(probe.measure(source), probe.measure(source))
        self.assertEqual(model.count, 4)
        for key in fields:
            np.testing.assert_array_equal(before[key], getattr(model, key).get(), err_msg=key)


if __name__ == "__main__":
    unittest.main(verbosity=2)
