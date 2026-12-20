"""Exercise viewport navigation with no reconstruction, rendering or project writes."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import numpy as np

from scene import Navigation, look, orbit_up, rot


def bank(view):
    """Signed camera roll relative to the horizon. The camera's Y row points down."""
    return math.atan2(view.R[0] @ view.up, -view.R[1] @ view.up)


class OrbitTests(unittest.TestCase):
    def setUp(self):
        self.nav = Navigation()
        self.nav.target = np.array([7.0, 0.9, -2.0])
        self.nav.distance = 4.2
        self.nav.camera = 2
        self.nav.offset = np.array([0.21, -0.037])
        self.nav.pixel_aspect = 1.13

    def assert_frame(self, nav):
        np.testing.assert_allclose(nav.R @ nav.R.T, np.eye(3), atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(nav.R), 1.0, places=10)
        self.assertAlmostEqual(np.linalg.norm(nav.C - nav.target), nav.distance, places=10)

    def test_closed_drag_does_not_bank(self):
        n = self.nav
        initial = n.R.copy()
        for _ in range(40):
            for dx, dy in ((0.8, 0), (0, 0.55), (-0.8, 0), (0, -0.55)):
                n.orbit(dx, dy)
                self.assertAlmostEqual(bank(n), 0.0, places=10)
        np.testing.assert_allclose(n.R, initial, atol=1e-10)
        self.assertEqual(n.camera, -1)

    def test_horizontal_keeps_elevation_and_full_circle(self):
        n = self.nav
        before = n.R.copy()
        for _ in range(72):
            n.orbit(math.tau / 72, 0)
            self.assertAlmostEqual(n.R[2] @ n.up, before[2] @ n.up)
            self.assertAlmostEqual(bank(n), 0.0)
        np.testing.assert_allclose(n.R, before, atol=1e-12)

    def test_pitch_stops_and_reverses_immediately(self):
        n = self.nav
        for sign in (-1, 1):
            n.orbit(0, sign * 100.0)
            for _ in range(10):
                n.orbit(1.3, sign * 0.3)
                self.assertAlmostEqual(n.R[2] @ n.up, sign * math.sin(math.radians(89)))
                self.assertLess(n.R[1] @ n.up, 0.0)
                self.assertAlmostEqual(bank(n), 0.0, places=10)
                self.assert_frame(n)
            n.orbit(0, -sign * 0.2)
            self.assertAlmostEqual(n.R[2] @ n.up, sign * math.sin(n.PITCH_LIMIT - 0.2))

    def test_axial_views_start_at_exact_poles(self):
        n = self.nav
        for sign in (-1, 1):
            n.axis(2, sign)
            self.assertEqual(n.R[2] @ n.up, -sign)
            before = n.R.copy()
            n.level_horizon()
            np.testing.assert_array_equal(n.R, before)
            n.orbit(0, sign * 0.1)
            self.assert_frame(n)
            np.testing.assert_allclose(n.R[0], before[0], atol=1e-10)
            self.assertAlmostEqual(bank(n), 0.0)

    def test_camera_roll_does_not_snap_or_accumulate(self):
        n = self.nav
        n.roll(0.3)
        original = n.R.copy()
        tilt = bank(n)
        n.orbit(1e-5, 0)
        self.assertLess(np.linalg.norm(n.R - original), 2e-5)
        for dx, dy in np.random.default_rng(43).normal(0, 0.15, (1500, 2)):
            n.orbit(dx, dy)
            self.assertAlmostEqual(bank(n), tilt, places=9)
        self.assert_frame(n)

    def test_level_preserves_pivot_position_lens_and_direction(self):
        n = self.nav
        n.roll(1.6)
        n.orbit(0.6, 0.4)
        n.pan(22, -31, 600)
        n.dolly(2)
        state = n.state()
        eye = n.C
        forward = n.R[2].copy()
        n.level_horizon()
        self.assertAlmostEqual(bank(n), 0.0)
        np.testing.assert_array_equal(n.C, eye)
        np.testing.assert_array_equal(n.R[2], forward)
        for key in ("target", "distance", "offset", "aspect", "fovy"):
            self.assertEqual(n.state()[key], state[key])
        n.restore(state)
        self.assertEqual(n.state(), state)

    def test_free_orbit_and_reset(self):
        n = self.nav
        n.keep_upright = False
        n.reset()
        self.assertFalse(n.keep_upright)
        start = n.R.copy()
        n.orbit(0.54, 2.7)
        expected = rot([1.0, 0.0, 0.0], -2.7) @ rot([0.0, 1.0, 0.0], 0.54) @ start
        np.testing.assert_allclose(n.R, expected, atol=1e-12)

    def test_opposite_is_exact_at_any_elevation(self):
        n = self.nav
        n.orbit(0.28, 1.25)
        before = n.R.copy()
        eye = n.C
        n.opposite()
        np.testing.assert_allclose(n.C, 2 * n.target - eye, atol=1e-12)
        self.assertAlmostEqual(bank(n), 0.0)
        n.opposite()
        np.testing.assert_array_equal(n.R, before)

    def test_empty_motion_keeps_calibrated_view(self):
        state = self.nav.state()
        self.nav.orbit(0.0, 0.0)
        self.assertEqual(self.nav.state(), state)

    def test_standalone_uses_opening_orientation(self):
        n = self.nav
        opening = rot([0.0, 0.0, 1.0], 1.3)
        cloud = SimpleNamespace(
            upright=np.array([0.0, -1.0, 0.0]),
            cameras=None,
            initial_view=None,
            center=np.zeros(3),
            radius=1.0,
            suggested=(opening, 3.0),
        )
        n.reset(cloud)
        np.testing.assert_allclose(n.up, -opening[1])
        n.orbit(0.54, 0.1)
        self.assertAlmostEqual(bank(n), 0.0)
        cloud.initial_view = n.state()
        n.reset(cloud)
        np.testing.assert_allclose(n.up, -n.R[1])

    def test_downward_sweep_estimates_up_in_any_coordinates(self):
        up = np.array([0.0, -1.0, 0.0])
        world = rot([1.0, 2.0, -1.0], 2.1)
        cameras = []
        for angle in np.linspace(-1.3, 1.3, 101):
            forward = rot(up, angle) @ np.array([0.0, 0.8, 0.6])
            cameras.append(look(forward, up) @ world.T)
        cameras = np.stack(cameras)
        saved = cameras.copy()
        np.testing.assert_allclose(orbit_up(cameras), world @ up, atol=1e-10)
        np.testing.assert_array_equal(cameras, saved)
        cameras[::10] = rot([0, 0, 1], 0.8) @ cameras[::10]
        self.assertGreater(orbit_up(cameras) @ (world @ up), 0.999)

    def test_narrow_sweep_falls_back_to_image_top(self):
        R = rot([1.0, -1.0, 2.0], 1.43)
        for count in (1, 200):
            estimate = orbit_up(np.repeat(R[None], count, axis=0))
            np.testing.assert_allclose(estimate, -R[1], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
