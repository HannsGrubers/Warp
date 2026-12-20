"""Check the CUDA paths for compaction, recycled children and final color."""

import unittest

import numpy as np

from warpspeed.engine import Model, cp, module
from warpspeed.layout import gather_rows


def new_model(count=19):
    points = np.zeros((count, 12), dtype="f4")
    points[:, 2] = 3
    points[:, 4:7] = np.log([2, 1, 0.25])
    points[:, 8] = 1
    m = Model(points, np.zeros((48, count), dtype="f4"), cap=37, world=5.0)
    m.training(points.copy())
    return m


class EfficiencyGpuTests(unittest.TestCase):
    def test_shortened_permutation_with_spare_capacity(self):
        # Some source IDs exceed the new length. Every state buffer needs
        # the same original row, even the SH moments with a physical stride.
        m = new_model()
        rows = (
            m.points,
            m.guide,
            m.geometry_mean,
            m.geometry_second_moment,
            m.split_stats,
            m.ancestor,
        )
        planes = (m.sh, m.sh_mean, m.sh_second_moment)
        rng = np.random.default_rng(744)
        for a in rows + planes:
            a[:] = cp.asarray(rng.integers(0, 100000, size=a.shape).astype(a.dtype))
        keep = np.array([0, 4, 5, 8, 12, 17, 18], dtype=np.uint64)
        row_refs = [a.get()[keep] for a in rows]
        sh_refs = [a.get()[:, keep] for a in planes]
        gather_rows(m, cp.asarray(keep))
        for a, expected in zip(rows, row_refs, strict=True):
            np.testing.assert_array_equal(a[: len(keep)].get(), expected)
        for a, expected in zip(planes, sh_refs, strict=True):
            np.testing.assert_array_equal(a[:, : len(keep)].get(), expected)

    def test_manual_and_early_growth_keep_original_child_shape(self):
        for enabled, recycled in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(enabled=enabled, recycled=recycled):
                m = new_model()
                m.compact_pairs = enabled
                destination = 3 if recycled else m.count
                dst = cp.asarray([destination], dtype="u8") if recycled else None
                m.split_ranked(cp.asarray([1], dtype="u8"), dst, 1)
                left, right = m.points.get()[[1, destination]]
                improved = enabled and recycled
                expected = (
                    [2 * 0.59, 0.86, 0.25 * 0.86]
                    if improved
                    else np.array([2, 1, 0.25]) * np.exp([-0.34, -0.09, -0.09])
                )
                np.testing.assert_allclose(np.exp(left[4:7]), expected, rtol=1.0e-6)
                np.testing.assert_allclose(left[4:7], right[4:7])
                self.assertAlmostEqual(float(left[0]), -2 * (0.59 if improved else 0.56), places=5)
                self.assertAlmostEqual(float(right[0]), -float(left[0]), places=6)
                self.assertAlmostEqual(
                    1 / (1 + np.exp(-float(left[3]))), 0.5 * (0.89 if improved else 0.73), places=5
                )
                self.assertEqual(int(m.ancestor.get()[destination]), 1)

    def test_one_measured_representative_survives_each_exchange(self):
        from warpspeed.adaptive import migrate

        # 0, 1, 2 are strong parents. 3 is the only representative of
        # landmark 3. 4 and 5 share an ancestor, and 6 is the backdrop.
        model = new_model(7)
        model.ancestor[:7] = cp.asarray([0, 1, 2, 3, 4, 4, 6], dtype="i4")
        stats = np.asarray(
            [
                [14, 5, 20, 5],
                [12, 6, 21, 6],
                [7, 8, 35, 7],
                [0, 1, 0.01, 0.01],
                [0, 3, 0.3, 0.1],
                [0, 3, 0.2, 0.08],
                [0, 1, 0.01, 0.01],
            ],
            dtype="f4",
        )
        model.split_stats[:7] = cp.asarray(stats)
        self.assertEqual(migrate(model, 5, ratio=1.0, threshold=3.0, protect=True), 1)
        ancestry = model.ancestor.get()[:7]
        self.assertEqual(ancestry[3], 3)
        self.assertEqual(ancestry[4], 4)
        self.assertIn(ancestry[5], [0, 1, 2])
        self.assertEqual(ancestry[6], 6)
        self.assertFalse(model.split_stats.get().any())

    def test_color_matches_a_masked_host_reference_including_partial_blocks(self):
        h, w = 13, 19
        rng = np.random.default_rng(5)
        pred = rng.uniform(-0.2, 1.3, (h, w, 4)).astype("f4")
        rgb = rng.integers(0, 256, (h, w, 3), dtype="u1")
        mask = rng.random((h, w)) < 0.3
        mask[:8, :8] = True
        packed = cp.asarray(np.packbits(mask, bitorder="little"))
        residual = np.clip(rgb.astype("f4") / 255.0 - pred[:, :, :3], -0.32, 0.32)
        for k in ("patch_residual", "detail_residual"):
            want = np.zeros_like(pred)
            for y in range(0, h, 8):
                for x in range(0, w, 8):
                    region = np.s_[y : y + 8, x : x + 8]
                    observed = ~mask[region]
                    if not observed.any():
                        continue
                    block = residual[region][observed]
                    mean = block.mean(0)
                    estimate = (
                        mean if k == "patch_residual" else 1.25 * mean + 3.75 * (block - mean)
                    )
                    want[region][observed, :3] = estimate
            target = cp.full_like(cp.asarray(pred), np.nan)
            module().get_function(k)(
                ((w + 7) // 8, (h + 7) // 8),
                (64,),
                (cp.asarray(pred), cp.asarray(rgb), np.int32(w), np.int32(h), target, packed),
            )
            np.testing.assert_allclose(target.get(), want, atol=2.0e-6)


if __name__ == "__main__":
    unittest.main()
