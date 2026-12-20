"""Cross-check physical reordering, stable arithmetic, the wide key and the export guard.

These tests use deliberately overlapping synthetic surfaces and equal-depth
ties. None of them need a recording, previous project or an outside dataset.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from warpspeed.atlas import Atlas
from warpspeed.engine import Model, cp, grid
from warpspeed.export_surface import SurfaceReview
from warpspeed.radiance import collect


def camera(offset=0.0, *, width=128, height=128):
    return np.r_[
        offset, 0.0, 0.0, np.eye(3).ravel(), 96, 96, width / 2 + 0.5, height / 2 + 0.5
    ].astype("f")


def scene(count=256, *, grouped=False):
    rng = np.random.default_rng(91)
    positions = np.zeros((count, 12), "f")
    positions[:, :2] = rng.uniform(-1.2, 1.2, (count, 2))
    positions[:, 2] = rng.choice([1.5, 2.0, 2.0, 3.0], count)
    positions[:, 3] = rng.uniform(-1.0, 0.8, count)
    positions[:, 4:7] = np.log(0.045)
    positions[:, 8] = 1.0
    # Put some centers outside the frame. Their large footprints still matter.
    positions[0, :3] = [1.40, 0, 2.0]
    positions[0, 4:7] = np.log(0.19)
    sh = rng.uniform(-0.2, 0.2, (48, count)).astype("f4")
    m = Model(positions, sh, cap=count + 48, world=1.0)
    guides = np.zeros((count, 12), "f")
    guides[:, :3] = positions[:, :3]
    guides[:, 8] = 0.04
    m.training(guides)
    if grouped:
        m.atlas = Atlas(m)
        m.atlas.begin(m, 1)
    return m


def layer_scene():
    points = np.zeros((2, 12), "f")
    points[:, 2] = [2.0, 4.0]
    points[:, 3] = [np.log(0.60 / 0.40), np.log(0.98 / 0.02)]
    points[:, 4:7] = np.log(np.array([[0.042], [0.11]]))
    points[:, 8] = 1.0
    sh = np.zeros((48, 2), "f")
    sh[0] = [0.7, -0.7]
    model = Model(points, sh, world=1.0)
    model.training(np.zeros_like(points))
    images = cp.zeros((4, 128, 128, 3), "u1")
    depth = cp.zeros((4, 1, 1, 2), "f4")
    depth[:, :, :, 0] = 0.5
    depth[:, :, :, 1] = 1.0
    obj = SimpleNamespace(depths=depth, setup={"landmarks": 2}, images=images, model=model)
    return obj


class SpatialStorage(unittest.TestCase):
    def test_order_and_state_with_ties_growth_motion_and_empty_views(self):
        dense, tiled = scene(777), scene(777, grouped=True)
        self.assertFalse(np.array_equal(tiled.atlas.reverse[:777].get(), np.arange(777)))
        target = cp.asarray(np.random.default_rng(22).integers(0, 255, (129, 173, 3), dtype="u1"))
        depth = cp.asarray(np.tile(np.float32([0.5, 0.7]), (22, 29, 1)))
        for step, offset in enumerate((0.0, 0.4, 2.25, -366.0, 0.0, 0.3, -0.9, 0.0), 1):
            pose = camera(offset, width=173, height=129)
            tiled.atlas.begin(tiled, step)
            for m in (dense, tiled):
                m.pricing = step in (2, 6)
                m.step(pose, target, depth, weight=0.48, surface=0.27, decay=0.0016)
            np.testing.assert_array_equal(tiled.prediction.get(), dense.prediction.get())
            np.testing.assert_array_equal(tiled.tile_ranges.get(), dense.tile_ranges.get())
            if offset == -366.0:
                self.assertEqual(tiled.active, 0)
            # Rendering or saving an intermediate view must not reset row history.
            if step == 3:
                for a, b in zip(
                    tiled.export_rows(tiled.sh[:, : tiled.count]), dense.cpu(), strict=True
                ):
                    np.testing.assert_array_equal(a, b)
            if step in (2, 5):
                self.assertEqual(tiled.grow(16), dense.grow(16))
        self.assertGreater(dense.count, 777)
        tiled.restore_order()
        for field in (
            "points",
            "sh",
            "guide",
            "geometry_mean",
            "geometry_second_moment",
            "sh_mean",
            "sh_second_moment",
            "split_stats",
            "ancestor",
        ):
            with self.subTest(field=field):
                np.testing.assert_array_equal(
                    getattr(dense, field).get(), getattr(tiled, field).get()
                )

    def test_identical_replays_and_unrepresentable_partials(self):
        m = scene(700, grouped=True)
        img = cp.full((128, 128, 3), 140, "u1")
        reference = None
        for _ in range(6):
            m.forward(camera(), 128, 128)
            derivatives = m.backward(m.objective(img))
            if reference is None:
                reference = derivatives.get()
            np.testing.assert_array_equal(reference, derivatives.get())
        self.assertGreater(np.count_nonzero(reference), 100)
        m.forward(camera(), 128, 128)
        with self.assertRaises(FloatingPointError):
            m.backward(cp.full_like(m.prediction, 1.0e7))

    def test_all_screen_bits_and_high_logical_ids(self):
        # Exercise high logical addresses without storing full 5.5-million-row
        # optimizer arrays. Duplicate projected depth must break ties by logical ID.
        m = scene()
        ids = np.array([5499999, 0, 2**21, 2**22 + 3, 2**21 - 1, 7, 2**22 - 1], "u8")
        n = len(ids)
        projected = cp.zeros((n, 12), "f4")
        z = np.array([2, 2, 2, 0.5, 3, 0.5, 1], "f4")
        projected[:, 2] = cp.asarray(z)
        boxes = cp.asarray(np.tile([127, 127, 65537, -1], (n, 1)), "i4")
        span = cp.asarray([[0, n]], "i4")
        prefix = cp.arange(1, n + 1, dtype="i4") * ((1 << 22) + 1)
        offsets = cp.asarray([(n << 39) + n], "u8")
        active = cp.empty(n, "i4")
        pairs = cp.empty(n, "u8")
        order = cp.asarray(ids)
        # Incoming rows are physically contiguous. Depth ties use the packed low word.
        near = np.uint32(int(np.float32(1.0e-5).view("u4")) >> 2)
        params = (
            projected,
            boxes,
            np.int32(128),
            pairs,
            cp.uint64(0),
            span,
            prefix,
            offsets,
            active,
            np.int32(23),
            order,
            near,
            m.numerical_error,
        )
        emit = m.kernel("emit_pages")
        emit((1,), (128,), params)
        m.verify_updates()
        pairs.sort()
        sorted_ids = np.lexsort((ids, z.view("u4") >> 2))
        raw = pairs.get()
        np.testing.assert_array_equal(raw >> 50, np.full(n, 16383))
        np.testing.assert_array_equal(raw & ((1 << 23) - 1), ids[sorted_ids])
        np.testing.assert_array_equal(
            ((raw >> 23) & ((1 << 27) - 1)) + near, z[sorted_ids].view("u4") >> 2
        )
        inv = cp.zeros(5500000, "i4")
        inv[order] = cp.arange(n, dtype="i4")
        bounds = cp.zeros((16384, 2), "i4")
        m.kernel("ranges")(
            grid(n), (256,), (pairs, np.int32(n), bounds, np.int32(23), inv, np.int32(50))
        )
        np.testing.assert_array_equal(pairs.get().astype("u4"), sorted_ids)
        np.testing.assert_array_equal(bounds[-1].get(), [0, n])
        # Reject, never alias, a span wider than the representable interval.
        projected[:, 2] = np.float32(1.0e30)
        emit((1,), (128,), params)
        with self.assertRaisesRegex(ValueError, "depth"):
            m.verify_updates()


class ThinSurfaceTests(unittest.TestCase):
    def test_an_opaque_background_does_not_hide_front_loss(self):
        fit = layer_scene()
        m = fit.model
        through = cp.empty((128, 128), "f4")
        ordinary = m.forward(camera(), 128, 128).get()
        inspected = m.forward(camera(), 128, 128, depths=fit.depths[0], layers=through).get()
        np.testing.assert_array_equal(ordinary, inspected)
        self.assertAlmostEqual(float(through[64, 64]), 0.4, places=5)
        self.assertLess(inspected[64, 64, 3], 0.01)
        # A missing guide may locate a layer but cannot validate it by itself.
        m.forward(camera(), 128, 128, layers=through)
        self.assertAlmostEqual(float(through[64, 64]), 0.4, places=5)
        fit.depths.fill(0)
        review = SurfaceReview(fit)
        collect(m, [camera(x) for x in (-0.02, 0, 0.01, 0.04)], fit.images, review=review)
        changed, report = review.finish(m, m.sh.copy())
        self.assertEqual(report["strengthened"], 0)
        np.testing.assert_array_equal(changed.get(), m.points[:, 3].get())

    def test_only_well_supported_material_can_be_adjusted(self):
        fit = layer_scene()
        m = fit.model
        review = SurfaceReview(fit)
        collect(m, [camera(x) for x in (-0.02, 0, 0.015, 0.025)], fit.images, review=review)
        before = m.cpu()
        colors = m.sh.copy()
        adjusted, report = review.finish(m, colors)
        self.assertEqual(report["strengthened"], 1)
        self.assertGreater(float(adjusted[0]), float(m.points[0, 3]))
        self.assertLessEqual(float(adjusted[0] - m.points[0, 3]), 0.320001)
        self.assertEqual(float(adjusted[1]), float(m.points[1, 3]))
        for a, b in zip(before, m.cpu(), strict=True):
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            review.finish(m, m.sh)

    def test_background_variation_limits_the_color_change(self):
        """Equal mean background color, first constant, then alternating black and white."""
        fit = layer_scene()
        m = fit.model
        review = SurfaceReview(fit)
        before = m.points[:, 3].get()
        logits = []
        # Two black and two white votes produce mean RGB 0.5 and per-channel
        # variance 0.25. Four gray views have the same mean and zero variance.
        for power in (3.0, 6.0):
            review.votes[0] = cp.asarray([2, 4, 0, 4, 4, 4, 0, 2, 2, 2, power], "f")
            changed, summary = review.finish(m, m.sh.copy())
            self.assertEqual(summary["strengthened"], 1)
            logits.append(float(changed[0]))
        start = float(m.points[0, 3])
        self.assertAlmostEqual(logits[0] - start, 0.32, places=5)
        self.assertLess(logits[1], logits[0])
        self.assertGreater(logits[1], start)
        alpha = 1 / (1 + np.exp(-np.array(logits)))
        self.assertAlmostEqual((alpha[1] - 0.6) * 0.5, 1 / 255, places=6)
        np.testing.assert_array_equal(m.points[:, 3].get(), before)

    def test_masked_views_cast_no_coverage_votes(self):
        from warpspeed.exclusions import ViewMask, pack

        fit = layer_scene()
        m = fit.model
        mask = pack(np.ones((128, 128), dtype="u1"))
        m.exclusions = {i: ViewMask(mask, None, None, None) for i in (0, 1)}
        review = SurfaceReview(fit)
        collect(m, [camera(x) for x in (-0.04, -0.02, 0.02, 0.04)], fit.images, review=review)
        self.assertLessEqual(float(review.votes[0, 4]), 2)
        self.assertLessEqual(float(review.votes[0, 5]), 2)
        adjusted, summary = review.finish(m, m.sh.copy())
        self.assertEqual(summary["strengthened"], 0)
        np.testing.assert_array_equal(adjusted.get(), m.points[:, 3].get())

    def test_conflicts_large_footprints_and_inferred_rows_are_vetoed(self):
        fit = layer_scene()
        m = fit.model
        ok = [0.4, 2.0, 0.1, 3.0, 3.0, 2.0, 0.0, 0.2, 0.3, 0.4, 0.15]
        for index, value in ((1, 0.1), (4, 2.0), (5, 1.0), (6, 1.0)):
            review = SurfaceReview(fit)
            votes = ok.copy()
            votes[index] = value
            review.votes[0] = cp.asarray(votes, "f")
            _, report = review.finish(m, m.sh.copy())
            self.assertEqual(report["strengthened"], 0)
        review = SurfaceReview(fit)
        review.votes[0] = cp.asarray(ok, "f")
        m.ancestor[0] = 2
        _, report = review.finish(m, m.sh.copy())
        self.assertEqual(report["strengthened"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
