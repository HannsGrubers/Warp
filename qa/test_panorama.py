"""Deterministic spherical-camera regressions. No external videos or training required."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
from threadpoolctl import threadpool_limits

from fit_options import check_settings
from panorama import masks, operator
from panorama.capture import face_size
from panorama.path import recover, template, windows
from panorama.projection import FACE_ROT, Rig, axis, rig_camera, sphere_rays, unit
from panorama.revisits import _merge
from panorama.tracks import Bank
from solver.warp_align.support import norm


class PanoramaTests(unittest.TestCase):
    def test_angular_coverage_and_conventions(self):
        rig = Rig(576)
        rays = sphere_rays(512, 256).reshape(-1, 3)
        hit = np.zeros(len(rays), int)
        for i, r in enumerate(FACE_ROT):
            local = rays @ r.T
            px = rig.focal * local[:, :2] / np.maximum(local[:, 2:], 1e-8) + rig.principal
            mask = (local[:, 2] > 0) & np.all((px >= 0) & (px < rig.side), axis=1)
            np.testing.assert_allclose(rig.unproject(px[mask], i), rays[mask], atol=1e-6)
            hit += mask
        self.assertEqual(hit.min(), 1)
        self.assertGreater(hit.max(), 1)
        centers = np.arange(15, dtype=float).reshape(-1, 3)
        rotations = np.stack([axis(y * 46) for y in range(5)])
        c, r = rig_camera(centers, rotations)
        np.testing.assert_array_equal(c, np.repeat(centers, 6, axis=0))
        np.testing.assert_allclose(r[::6], rotations)
        np.testing.assert_allclose(np.linalg.det(r), 1.0)

    def test_pole_and_cube_edges(self):
        # A single world direction hits both front and right at longitude 45°.
        # Moving the panorama seam by +90° moves its mask to front and left.
        side = 160
        ray = axis(45, 15)[2]
        disk, _ = operator.disk_rays()
        selection = np.uint8(disk @ ray > np.cos(np.radians(8.0)))
        with tempfile.TemporaryDirectory() as t:
            scene = Path(t)
            report = masks.write(scene, [selection, selection], side, [0.0, 90.0])
            data = masks.read(
                scene, dict(shape=[side, side], names=list(range(12)), exclusions=report)
            )
            found = np.flatnonzero(data.any(1))
            self.assertEqual(found.tolist(), [0, 1, 6, 9])
        # Longitude wraps at the rear without splitting the exclusion.
        sphere = sphere_rays(360, 180)
        rear = np.uint8(disk @ axis(180, 55)[2] > 0.99)
        projected = operator.project(rear, operator.disk_map(sphere))
        self.assertTrue(projected[:, 0].any() and projected[:, -1].any())
        self.assertFalse(projected[:, 180].any())

    def test_raised_silhouette_needs_a_real_connection_to_the_mount(self):
        """A low camera can see its carrier's head well above the horizon."""
        detector = operator.Detector()
        mask = np.zeros_like(detector.radius, dtype="u1")
        center = int(operator.CENTER)
        tip = center + int(136 * operator.SCALE)
        cv.line(mask, (center, center + int(25 * operator.SCALE)), (center, tip), 1, 7)
        cv.circle(mask, (center, tip), 12, 1, -1)
        cv.circle(mask, (center + 95, center - 74), 17, 1, -1)
        # A detached passer-by with no support near the mount stays outside.
        attached = detector.attached(mask, 0)
        self.assertTrue(attached[tip, center])
        self.assertFalse(attached[center - 74, center + 95])

    def test_temporal_link_needs_an_anchor_and_a_current_outline(self):
        """An elevated person must connect to the camera at another time."""
        detector = operator.Detector()
        n = int(operator.CENTER)
        lifted = np.zeros_like(detector.radius, dtype="u1")
        cv.line(lifted, (n, n - 60), (n, n - 154), 1, 18)
        seated = lifted.copy()
        cv.line(seated, (n, n - 16), (n, n - 74), 1, 10)
        empty = np.zeros_like(lifted)

        def linked(frames):
            return detector.link_nearby(frames, [detector.attached(m, 0.0) for m in frames])

        self.assertFalse(any(part.any() for part in linked([lifted, lifted, lifted])))
        masks = linked([lifted, lifted, seated, lifted, empty, lifted])
        self.assertEqual([bool(x.any()) for x in masks], [True, True, True, True, False, False])
        # The recovered outline did not inherit the missing part of the pole.
        self.assertEqual(int(masks[0][n - 20, n]), 0)

    def test_static_matte_requires_time_and_full_width(self):
        sample = np.full((12, 384, 768, 3), 126, "u1")
        sample[:2, -50:] = 10
        self.assertEqual(operator.bottom_matte(sample), 0)
        sample[:, -50:, :690] = 10
        self.assertEqual(operator.bottom_matte(sample), 0)
        sample[:, -50:] = 10
        self.assertTrue(23.0 < operator.bottom_matte(sample) < 25.0)

    def test_no_spherical_teleport_across_a_cut(self):
        starts = np.repeat([0, 12], 160)
        with self.assertRaisesRegex(ValueError, "overlap"):
            windows(starts, starts + 11, 24)

    def test_pure_rotation_carries_no_depth(self):
        points = unit(np.random.default_rng(43).normal(size=(140, 3)))
        directions = np.stack([points @ axis(angle).T for angle in range(0, 60, 3)])
        with self.assertRaisesRegex(ValueError, "parallax"):
            template(directions, True)

    def test_distant_ids_cannot_duplicate_exposures(self):
        ids = np.repeat(np.arange(3, dtype="i4"), 5)
        times = np.r_[0:5, 3:8, 10:15].astype("i4")
        n = len(ids)
        bank = Bank(ids, times, np.zeros((n, 2)), np.zeros(n, "i4"), np.ones((n, 3)))
        augmented, merges = _merge(bank, [dict(npts=3, pairs=[[0, 2], [0, 1], [1, 2]])])
        self.assertEqual(merges, 1)
        self.assertEqual(len(set(zip(augmented.track, augmented.time, strict=True))), n)
        self.assertEqual(len(np.unique(augmented.track)), 2)

    def test_full_3d_handoff_without_a_complete_track(self):
        """A known curved translation and yaw with staggered track births and deaths."""
        rng = np.random.default_rng(26)
        positions = 42
        t = np.linspace(-1.0, 1.0, positions)
        c = np.column_stack((t, 0.08 * np.sin(t * 4), t**2 * 0.42))
        r = np.stack([axis(58 * u, 4 * u) for u in t])
        n = 2100
        xyz = unit(rng.normal(size=(n, 3))) * rng.uniform(2.0, 6.0, (n, 1))
        start = rng.integers(-8, positions - 7, size=n)
        stop = np.minimum(start + 23, positions)
        start = np.maximum(start, 0)
        times = np.concatenate([np.arange(u, v) for u, v in zip(start, stop, strict=True)]).astype(
            "i4"
        )
        labels = np.repeat(np.arange(n, dtype="i4"), stop - start)
        ray = np.einsum("nij,nj->ni", r[times], unit(xyz[labels] - c[times]))
        bank = Bank(labels, times, np.zeros((len(times), 2)), np.zeros(len(times), "i4"), ray)
        with threadpool_limits(limits=1):
            estimate, orientation, report = recover(bank, positions, lambda *_: None)
        self.assertEqual(report["whole"], 0)
        self.assertGreater(len(report["groups"]), 2)
        normalized = (c - c.mean(0)) @ r[0].T / np.median(norm(c - c.mean(0)))
        self.assertLess(float(norm(estimate - normalized).max()), 0.01)
        self.assertLess(float(abs(orientation - r @ r[0].T).max()), 0.003)

    def test_budgets(self):
        self.assertEqual(face_size(3840, 1920), 1152)
        self.assertEqual(face_size(1920, 1280), 576)
        self.assertEqual(face_size(7680, 4096), 1920)
        job = dict(
            kind="video",
            mode="panorama",
            trainer="warpspeed",
            steps=6000,
            degree=3,
            cap=600000,
            final_only=True,
        )
        check_settings(job, count=3000)
        check_settings(job | dict(kind="reuse", mode="reuse", panorama=True), count=3000)
        for settings, n in [
            (job, 3006),
            (job | dict(steps=1000), 2000),
            (job | dict(trainer="brush"), 120),
        ]:
            with self.assertRaises(ValueError):
                check_settings(settings, count=n)


if __name__ == "__main__":
    os.environ.setdefault("WARP_WORKERS", "3")
    cv.setNumThreads(1)
    unittest.main()
