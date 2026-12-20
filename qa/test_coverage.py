"""Numerical tests for the unmeasured-ray coverage cost in Auto Splat."""

import unittest

import numpy as np

from warpspeed.engine import Model, cp
from warpspeed.exclusions import ViewMask, pack
from warpspeed.scales import enable

W = 32
H = 33
CAMERA = np.array(
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 32.0, 32.0, 16.0, 16.0], "f4"
)


class GapTests(unittest.TestCase):
    def setUp(self):
        p = np.zeros((1, 12), dtype="f4")
        p[0, 2] = 1.0
        p[0, 4:7] = -2.45
        p[0, 8] = 1.0
        self.m = Model(p, np.zeros((48, 1), "f4"), world=1.0)
        enable(self.m)
        self.target = cp.zeros((H, W, 3), dtype="u1")

    def test_transmission_matches_opacity(self):
        model = self.m
        opacity = model.forward(CAMERA, W, H, surface=-1.0).get()[:, :, 3]
        model.gap_weight = 0.012
        remain = model.forward(CAMERA, W, H).get()[:, :, 3]
        np.testing.assert_allclose(remain + opacity, 1.0, atol=1.0e-6)
        grad = model.objective(self.target).get()[:, :, 3]
        np.testing.assert_allclose(grad, 0.012 * np.maximum(0.0, remain - 0.20), atol=2.0e-6)
        model.gap_weight = 0.0
        self.assertFalse(model.objective(self.target).get()[:, :, 3].any())

    def test_measured_depth_wins(self):
        m = self.m
        g = cp.asarray([[[0.97, 0.80]]], dtype="f4")
        m.gap_weight = 0.0
        m.forward(CAMERA, W, H, depths=g)
        reference = m.objective(self.target, weight=0.48).get()
        m.gap_weight = 0.012
        m.forward(CAMERA, W, H, depths=g)
        current = m.objective(self.target, weight=0.48).get()
        np.testing.assert_array_equal(reference, current)
        np.testing.assert_allclose(current[:, :, 3], 0.48 * 0.80, atol=1.0e-6)

    def test_logit_gradient(self):
        m = self.m
        m.gap_weight = 0.012
        m.forward(CAMERA, W, H)
        grad = m.objective(self.target)
        # Restrict to one covered pixel, away from raster cutoffs. Compare
        # only the coverage derivative with a central finite difference.
        center = grad[16, 16, 3].get().item()
        grad.fill(0.0)
        grad[16, 16, 3] = center
        derivative = m.backward(grad).get()[0, 3]

        def sample(q):
            m.points[0, 3] = q
            t = float(m.forward(CAMERA, W, H).get()[16, 16, 3])
            return 0.5 * 0.012 * max(0.0, t - 0.2) ** 2

        numeric = (sample(0.005) - sample(-0.005)) / 0.01
        self.assertLess(derivative, 0.0)
        self.assertAlmostEqual(float(derivative), numeric, delta=1.0e-6)

    def test_masked_rays_cannot_close_gaps(self):
        m = self.m
        m.gap_weight = 0.012
        m.forward(CAMERA, W, H)
        full = pack(np.ones((H, W), dtype="u1"))
        reduced = pack(np.ones((H // 2, W // 2), dtype="u1"))
        mask = ViewMask(full, full, reduced, reduced)
        grad = m.objective(self.target, mask=mask)
        result = m.backward(grad, mask)
        self.assertFalse(result.get().any())


if __name__ == "__main__":
    unittest.main()
