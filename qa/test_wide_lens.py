"""Generated camera, projection, and failure-path tests for automatic video calibration.

The synthetic scene is defined directly in 3D. No known camera parameters from
a real scan, saved poses, video frames or GPU training are needed.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import general
import numpy as np
from scipy.spatial.transform import Rotation

from warp_align import video_lens, wide_lens
from warp_align.division import Division


def synthetic_tracks(k, noise=0.35):
    """Simulate a translating and rotating camera crossing a scene with substantial depth."""
    rng = np.random.default_rng(51)
    center = np.array([640.0, 360.0])
    focal = 715.0
    points = rng.uniform([-6, -3.8, 3], [6, 3.8, 9], size=(2200, 3))
    observations = []
    for i, t in enumerate(np.linspace(-1, 1, 20)):
        angle = np.array([0.09 * np.sin(4 * t), -0.35 * t, 0.08 * np.sin(6 * t)])
        rotation = Rotation.from_rotvec(angle).as_matrix()
        offset = [2.6 * t, 0.4 * np.sin(6 * t), 0.5 * np.cos(4 * t)]
        camera = (points - offset) @ rotation
        pixels = focal * camera[:, :2] / camera[:, 2:]
        if k:
            # Solve the radial quadratic for measured radius using normalized rays.
            r = np.linalg.norm(pixels, axis=1) / max(center)
            pixels *= ((1 - np.sqrt(1 - 4 * k * r * r)) / (2 * k * r * r))[:, None]
        pixels += rng.normal(0, noise, pixels.shape)
        use = np.all(np.abs(pixels) < center - 1, axis=1)
        observations.append(np.c_[np.flatnonzero(use), np.full(use.sum(), i), pixels[use] + center])
    obs = np.vstack(observations)
    ids = obs[:, 0].astype(int)
    obs = obs[np.bincount(ids)[ids] >= 3]
    obs = obs[np.argsort(obs[:, 0], kind="stable")]
    track = np.unique(obs[:, 0], return_inverse=True)[1].astype("i4")
    return (track, obs[:, 1].astype("i4"), obs[:, 2:]), center, focal


class ProjectionTests(unittest.TestCase):
    def test_maps_and_feature_locations_agree_on_both_axes(self):
        for shape in ((360, 640), (640, 360), (357, 357)):
            with self.subTest(shape=shape):
                center = np.array(shape[::-1]) / 2
                model = Division(center, -0.24)
                scale, report = model.layout()
                self.assertGreater(report["area_fraction"], 0.80)
                self.assertLess(report["inverse_error_px"], 1e-6)
                if shape[0] != shape[1]:
                    self.assertNotEqual(scale[0], scale[1])
                x, y, margin = video_lens.checked_map(shape, *model.image_map(shape, scale))
                self.assertGreater(margin, 0.99)
                raw = np.stack([x, y], axis=-1).astype("f8") + 0.5
                virtual = center + (model.straighten(raw) - center) * scale
                expected = np.indices(shape, dtype="f8")[::-1].transpose(1, 2, 0) + 0.5
                np.testing.assert_allclose(virtual, expected, rtol=0, atol=0.0002)
                np.testing.assert_allclose(model.sensor(model.straighten(raw)), raw, atol=1e-9)

    def test_unsafe_lenses_and_bad_maps_are_rejected(self):
        for k in (0.1, -0.55, np.nan):
            with self.assertRaises(ValueError):
                Division(np.array([100, 100]), k)
        lens = Division(np.array([100, 100]), -0.26)
        with self.assertRaises(ValueError):
            lens.image_map((240, 200), np.ones(2))
        for x in (np.nan, -1.0, 10.0):
            with self.assertRaises(ValueError):
                video_lens.checked_map((10, 10), np.array([x]), np.array([2.0]))

    def test_old_per_frame_model_still_has_an_identity_map(self):
        model = video_lens.Recovery(
            (120.0, np.array([80.0, 60.0])),
            (),
            np.array([0]),
            np.array([[120.0, 120.0, 80.0, 60.0, 0.0, 0.0]]),
            np.eye(3)[None],
            {},
        )
        x, y, margin = model.mapper((120, 160))(0)
        rows, cols = np.indices((120, 160))
        np.testing.assert_allclose(x, cols, atol=1e-6)
        np.testing.assert_allclose(y, rows, atol=1e-6)
        self.assertGreaterEqual(margin, -1e-5)


class EvidenceTests(unittest.TestCase):
    def test_recovers_distortion_from_unlabeled_camera_tracks(self):
        bank, center, focal = synthetic_tracks(-0.22)
        original = bank[2].copy()
        report = {}
        p = wide_lens.propose(bank, (720, 1280), 20, center, 1536.0, report)
        self.assertAlmostEqual(p.model.k, -0.22, delta=0.02)
        self.assertAlmostEqual(p.focal, focal, delta=0.04 * focal)
        self.assertGreaterEqual(report["reserved_pairs"]["tracks"], 200)
        self.assertLessEqual(len(report["coefficients"]), 19)
        # Every measurement of a reserved ID was absent from the fit.
        check = wide_lens.select(bank, p.reserved)
        self.assertEqual(len(p.fit[0]) + len(check[0]), len(bank[0]))
        np.testing.assert_array_equal(p.fit[1], bank[1][~p.reserved[bank[0]]])
        np.testing.assert_array_equal(original, bank[2])
        np.testing.assert_allclose(
            p.model.sensor(p.fit[2]), original[~p.reserved[bank[0]]], atol=1e-8
        )

    def test_disagreeing_reserved_tracks_veto_the_same_fit(self):
        bank, center, _ = synthetic_tracks(-0.22)
        reserved = video_lens.checks(bank[0])
        rows = reserved[bank[0]]
        bank[2][rows] = np.random.default_rng(302).uniform([1, 1], [1279, 719], (rows.sum(), 2))
        log = {}
        with self.assertRaisesRegex(ValueError, "Reserved matches"):
            wide_lens.propose(bank, (720, 1280), 20, center, 1536.0, log)
        self.assertAlmostEqual(log["division_k"], -0.22, delta=0.02)

    def test_pinhole_and_stationary_pairs_do_not_trigger_a_warp(self):
        bank, center, _ = synthetic_tracks(0)
        with self.assertRaisesRegex(ValueError, "No interior"):
            wide_lens.propose(bank, (720, 1280), 20, center, 1536.0, {})
        bank[2][:] = center
        with self.assertRaisesRegex(ValueError, "motion across"):
            wide_lens.propose(bank, (720, 1280), 20, center, 1536.0, {})

    def test_sensor_audit_penalizes_an_invalid_prediction(self):
        # Parallel rays cannot intersect. A sensor map must not turn this
        # invalid geometry into a correct prediction at the center.
        center = np.array([320.0, 180.0])
        lens = Division(center, -0.19)
        cal = (360.0, center, np.zeros((4, 3)), np.tile(np.eye(3), (4, 1, 1)))
        bank = (np.repeat(np.arange(210), 4), np.tile(np.arange(4), 210), np.tile(center, (840, 1)))
        trace = [dict(before=1, after=1, p90=0)]
        use = np.ones(4, bool)
        checks = video_lens.inspect_all(cal, bank, use, use, trace, to_sensor=lens.sensor)
        self.assertFalse(checks["all"]["ok"])
        self.assertEqual(checks["training"]["zero_to_negative"], 210)
        self.assertEqual(checks["all"]["over5"], 1.0)


class RoutingTests(unittest.TestCase):
    def test_manual_center_photos_and_noncentered_video_bypass_recovery(self):
        args = SimpleNamespace(estimate_lens=True, pp=[320.0, 180.0], locked_center=False)
        scan = SimpleNamespace(args=args, manifest=dict(kind="video", shape=[360, 640]))
        self.assertTrue(general._auto_video(scan))
        for option in (dict(estimate_lens=False), dict(locked_center=True), dict(pp=[309, 181])):
            with patch.dict(vars(args), option):
                self.assertFalse(general._auto_video(scan))
        scan.manifest["kind"] = "photos"
        self.assertFalse(general._auto_video(scan))

    def test_rejected_trial_falls_back_once_and_preserves_original_failure(self):
        for short in (True, False):
            with self.subTest(short=short), tempfile.TemporaryDirectory() as path:
                out = Path(path)
                (out / "poses").mkdir()
                options = SimpleNamespace(estimate_lens=True, pp=[320.0, 180.0], fx=768.0, out=out)
                manifest = dict(kind="video", shape=[360, 640])
                initial = dict(
                    accepted=not short,
                    conditioned=24,
                    candidate=209.0,
                    pair_percentiles=[209.0] * 5,
                )
                original = object(), object(), object()

                def stage(_label, func, *args, **kwargs):
                    return func(*args, **kwargs)

                with (
                    patch.object(general.calibration, "estimate", return_value=(768.0, initial)),
                    patch.object(
                        wide_lens, "propose", side_effect=ValueError("unsupported")
                    ) as probe,
                    patch.object(
                        general, "_fixed_lens", side_effect=ValueError("first failure")
                    ) as solve,
                    patch.object(general, "_export_training_set") as export,
                    self.assertRaisesRegex(ValueError, "first failure"),
                ):
                    general.reconstruct(
                        options, stage, manifest, [], None, original, {}, lambda: None
                    )
                probe.assert_called_once()
                solve.assert_called_once()
                self.assertIs(solve.call_args.args[1], original)
                self.assertIs(solve.call_args.args[2], initial)
                export.assert_not_called()
                self.assertTrue((out / "poses/wide_lens.json").exists())

    def test_ordinary_success_skips_the_extra_lens_search(self):
        options = SimpleNamespace(estimate_lens=True, pp=[320.0, 180.0], fx=768.0)
        manifest = dict(kind="video", shape=[360, 640])
        initial = dict(accepted=True, conditioned=32)
        result = (object(), 420.0, object(), [], {}, [], {})
        with (
            patch.object(general.calibration, "estimate", return_value=(420.0, initial)),
            patch.object(general, "_fixed_lens", return_value=result),
            patch.object(general, "_check_lens", return_value=(result[0], 420.0, (), None)),
            patch.object(general, "_try_wide") as wide,
            patch.object(general, "_export_training_set") as export,
        ):
            general.reconstruct(
                options, lambda _, func, *a: func(*a), manifest, [], None, (), {}, lambda: None
            )
        wide.assert_not_called()
        export.assert_called_once()


if __name__ == "__main__":
    unittest.main()
