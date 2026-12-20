"""Regression coverage for calibration batches and GPU photo staging."""

import unittest

import numpy as np


class LargeSurveyTests(unittest.TestCase):
    def test_nonuniform_tracks_cross_batch_boundaries(self):
        """Shared and per-observation calibration must triangulate identically."""
        from warp_align import seed

        rng = np.random.default_rng(2217)
        n = 56171
        lengths = rng.integers(3, 9, n)
        tracks = np.repeat(np.arange(n), lengths)
        idx = np.arange(len(tracks))
        views = (idx + tracks) % 17
        centers = np.column_stack(
            [np.linspace(-0.5, 0.5, 17), rng.uniform(-0.15, 0.15, 17), rng.uniform(-0.1, 0.1, 17)]
        )
        rotations = np.broadcast_to(np.eye(3), (17, 3, 3))
        xyz = rng.uniform([-0.7, -0.6, 2.5], [0.7, 0.6, 4.0], (n, 3))
        v = xyz[tracks] - centers[views]
        norm = v[:, :2] / v[:, 2:]
        for focal, principal in (
            (630.0, np.array([360.0, 240.0])),
            (rng.uniform(520, 860, (17, 2))[views], rng.uniform(210, 370, (17, 2))[views]),
            (np.array([680.0, 700.0]), rng.uniform(235, 315, (17, 2))[views]),
        ):
            xyz_cam = focal, principal, centers, rotations
            uv = norm * focal + principal
            batch = seed.intersect(tracks, views, uv, xyz_cam)
            one = seed._intersect(tracks, views, uv, xyz_cam)
            for a, b in zip(batch, one, strict=True):
                np.testing.assert_array_equal(a, b)
            assert np.max(np.abs(batch[0] - xyz)) < 1.0e-7 and np.all(batch[-1] == 0)

    def test_random_access_photo_cache(self):
        """Preloading cannot overwrite the image a device operation still reads."""
        from warpspeed.device import cp
        from warpspeed.photo_cache import PhotoCache

        rng = np.random.default_rng(271)
        host = rng.integers(0, 256, (53, 145, 213, 3), dtype="u1")
        data = PhotoCache(host)
        order = np.r_[
            rng.integers(0, 53, 420), np.arange(53), np.zeros(12, int), np.arange(53)[::-1]
        ]
        out = cp.empty((len(order), *host.shape[1:]), dtype="u1")
        for j, i in enumerate(order):
            x = data[i]
            if j + 1 < len(order):
                data.prefetch(order[j + 1])
            out[j] = x
            if j % 7 == 0:
                # Simulate extra guard and evaluation calls, without using
                # the old GPU pointer beyond the current image's lifetime.
                for k in range(7):
                    data.prefetch((j + 3 * k) % len(host))
                other = data[(j + 7) % len(host)].get()
                assert np.array_equal(other, host[(j + 7) % len(host)])
        assert np.array_equal(out.get(), host[order])
        rep = data.report()
        assert rep["slots"] == 4
        for i in (-1, 53):
            try:
                data[i]
            except IndexError:
                continue
            raise AssertionError("Accepted unknown image")


if __name__ == "__main__":
    unittest.main(verbosity=2)
