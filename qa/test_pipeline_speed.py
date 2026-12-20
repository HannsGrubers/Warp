"""Exercise the overlap and exact work rejection paths on generated inputs.

Use the staged or packaged Python. Nothing in this suite opens a real scan.
The CPU handoff tests simulate a single writer, the CUDA test uses the actual
training kernels in a disposable profile.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from warp_align import detection, seed
from warp_align.detection import VideoDetector


class Detection(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)
        self.bank = self.folder / "scene" / "observations"
        self.bank.mkdir(parents=True)
        self.receiver = Mock()
        self.receiver.poll.return_value = None
        self.calls = []
        self.check = Mock()
        self.stop = Mock()
        self.detector = VideoDetector(
            self.folder, Path("unused.exe"), self.launch, self.check, self.stop
        )

    def launch(self, label, command):
        """Pretend the child is busy until explicitly released or waited on."""
        if self.calls:
            self.assertEqual(self.calls[-1][1].poll(), 0, "two concurrent database writers")
        listing = Path(command[command.index("--image_list_path") + 1])
        names = listing.read_text(encoding="utf-8").splitlines()
        self.assertIn(6144, command)
        child = Mock()
        child.poll.return_value = None

        def done(timeout):
            child.poll.return_value = 0

        child.wait.side_effect = done
        self.calls.append((names, child))
        return child, None

    def publish(self, start, end):
        for i in range(start, end):
            self.detector.committed(f"frame_{i:06}.jpg", str(i))

    def manifest(self):
        return dict(
            names=[n for n, _ in self.detector.frames], hashes=[d for _, d in self.detector.frames]
        )

    def create_database(self, source, *, matched=False):
        path = self.detector.folder / "features.db"
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE images(image_id INTEGER PRIMARY KEY, name TEXT)")
            db.executemany("INSERT INTO images(name) VALUES(?)", [(n,) for n in source["names"]])
            db.execute("CREATE TABLE matches(pair_id INTEGER)")
            db.execute("CREATE TABLE two_view_geometries(pair_id INTEGER)")
            if matched:
                db.execute("INSERT INTO matches VALUES(1)")
            db.commit()
        return path

    def test_one_writer_ordered_and_complete(self):
        self.publish(0, 74)
        self.assertEqual(len(self.calls), 1)
        self.calls[0][1].poll.return_value = 0
        self.publish(74, 181)
        self.assertEqual(len(self.calls), 2)
        source = self.manifest()
        self.assertTrue(self.detector.seal(source))
        self.assertEqual(self.detector.drain(self.receiver), detection.READY)
        self.assertEqual([name for rows, _ in self.calls for name in rows], source["names"])
        self.assertTrue(all(child.poll() == 0 for _, child in self.calls))
        self.assertEqual(len(self.calls), 3)
        self.create_database(source)
        self.assertTrue(detection.adopt(self.bank, source, detection.READY))
        self.assertTrue((self.bank / "features.db").is_file())

    def test_complete_permutation_uses_names(self):
        self.publish(0, 48)
        source = self.manifest()
        self.detector.seal(source)
        signal = self.detector.drain(self.receiver)
        self.create_database({"names": list(reversed(source["names"]))})
        self.assertTrue(detection.adopt(self.bank, source, signal))

    def test_repeated_name_rejected_even_when_count_is_right(self):
        self.publish(0, 48)
        source = self.manifest()
        self.detector.seal(source)
        signal = self.detector.drain(self.receiver)
        names = source["names"].copy()
        names[17] = names[5]
        self.create_database({"names": names})
        self.assertFalse(detection.adopt(self.bank, source, signal))

    def test_pair_columns_and_schedule_follow_capture_order(self):
        from warp_align.matching import _capture_pairs

        # Capture order is DB 6, 9, 2. The second key is stored as 2 -> 6.
        offsets = {6: 0, 9: 21, 2: 57}
        base = 2147483647
        links = np.array([[2, 11], [4, 1], [8, 5]], dtype="<u4")
        raw = [
            (2 * base + 9, 0, None),
            (2 * base + 6, 3, links.tobytes()),
            (6 * base + 9, 3, links.tobytes()),
        ]
        result = _capture_pairs(raw, offsets)
        self.assertEqual([r[-2:] for r in result], [(6, 9), (6, 2), (9, 2)])
        self.assertEqual(result[1][0], 2 * base + 6)
        np.testing.assert_array_equal(
            np.frombuffer(result[1][2], "<u4").reshape(-1, 2), [[1, 4], [5, 8], [11, 2]]
        )
        self.assertEqual(result[0][2], links.tobytes())
        self.assertIsNone(result[2][2])

    def test_no_partial_or_stale_handoff(self):
        self.publish(0, 48)
        source = self.manifest()
        self.assertTrue(self.detector.seal(source))
        signal = self.detector.drain(self.receiver)
        self.create_database(source)
        source["hashes"][-1] = "changed"
        self.assertFalse(detection.adopt(self.bank, source, signal))
        self.assertFalse(detection.adopt(self.bank, source, detection.RETRY))
        with self.assertRaises(RuntimeError):
            detection.adopt(self.bank, source, b"")
        self.assertFalse((self.bank / "features.db").exists())

    def test_preexisting_matches_cannot_be_adopted(self):
        self.publish(0, 85)
        source = self.manifest()
        self.detector.seal(source)
        signal = self.detector.drain(self.receiver)
        self.create_database(source, matched=True)
        self.assertFalse(detection.adopt(self.bank, source, signal))

    def test_missing_frame_does_not_enter_matching(self):
        self.publish(0, 70)
        source = self.manifest()
        self.detector.seal(source)
        signal = self.detector.drain(self.receiver)
        self.create_database(dict(names=source["names"][:-1]))
        self.assertFalse(detection.adopt(self.bank, source, signal))

    def test_unavailable_detector_requests_fresh_extraction(self):
        self.publish(0, 31)
        self.calls[0][1].poll.return_value = 3
        self.detector.seal(self.manifest())
        self.assertEqual(self.detector.drain(self.receiver), detection.RETRY)
        self.assertEqual(len(self.calls), 1)

    def test_cancel_reaps_writer(self):
        self.publish(0, 56)
        self.detector.seal(self.manifest())
        child = self.calls[0][1]
        child.wait.side_effect = subprocess.TimeoutExpired("feature_extractor", 0.10)
        self.stop.side_effect = lambda c: setattr(c.poll, "return_value", -1)
        self.check.side_effect = [None, InterruptedError("cancel")]
        with self.assertRaises(InterruptedError):
            try:
                self.detector.drain(self.receiver)
            finally:
                self.detector.close()
        self.stop.assert_called_once_with(child)
        self.assertIsNone(self.detector.child)

    def test_empty_and_tiny_inputs_use_regular_route(self):
        self.publish(0, 6)
        self.assertFalse(self.detector.seal(self.manifest()))
        self.assertFalse(self.calls)
        self.assertFalse(detection.eligible((480, 640)))
        self.assertTrue(detection.eligible((720, 1280)))


class Triangulation(unittest.TestCase):
    def test_parallax_including_rejected_rays(self):
        rng = np.random.default_rng(36)
        counts = np.array([3, 20, 5, 230, 31, 6, 422, 7])
        base = counts.cumsum() - counts
        keep = rng.random(counts.sum()) > 0.13
        keep[:3] = False
        rays = rng.standard_normal((len(keep), 3))
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        result = seed._minimum_cosine(rays, keep, base, counts)
        expected = []
        for first, n in zip(base, counts):
            selected = rays[first : first + n][keep[first : first + n]]
            expected.append(np.min(selected @ selected.T, initial=1.0))
        np.testing.assert_allclose(result, expected, atol=1.0e-14, rtol=0.0)

    def test_complete_tracks_straddle_chunk_boundary(self):
        n = 24500
        count = 5
        centers = np.zeros((count, 3))
        centers[:, 0] = np.linspace(-0.3, 0.3, count)
        rotations = np.repeat(np.eye(3)[None], count, axis=0)
        pp = np.array([640.0, 360.0])
        rng = np.random.default_rng(6)
        xyz = rng.uniform([-0.5, -0.3, 1.5], [0.5, 0.3, 4.0], (n, 3))
        # Nonuniform track lengths force partial row offsets at 64000.
        reps = np.full(n, count)
        reps[5] = 3
        ids = np.repeat(np.arange(n), reps)
        views = np.delete(np.tile(np.arange(count), n), [28, 29])
        rays = xyz[ids] - centers[views]
        xy = rays[:, :2] * (945.0 / rays[:, 2:]) + pp
        xy[::133, 0] += 7.0
        args = (ids, views, xy, (945.0, pp, centers, rotations))
        serial = seed._intersect(*args)
        parallel = seed.intersect(*args)
        for a, b in zip(serial, parallel, strict=True):
            np.testing.assert_array_equal(a, b)


class Coverage(unittest.TestCase):
    def test_warp_rejection_matches_exhaustive_pixel_test(self):
        """Any lane with nonzero alpha must be present in the common candidate mask."""
        import studio_config

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(studio_config, "BASE", Path(tmp)),
            patch.dict(os.environ, {"CUDA_CACHE_DISABLE": "1"}),
        ):
            from warpspeed.data import KERNEL_DIR
            from warpspeed.device import cp

            # Put one batch in each Z plane. All groups use the first tile
            # in the image so we can target exact pixel and quadrant edges.
            source = (
                (KERNEL_DIR / "kernels.cu").read_text(encoding="utf8")
                + r"""
extern "C" __global__ void exhaustive(const ProjectedSplat* splats, int* counts) {
    int tid=threadIdx.x;
    int n=32*blockIdx.z;
    int limit=1+(blockIdx.z%32);
    unsigned bits=candidates(splats+n,0,limit);
    float x=tileX(tid)+.5f, y=tileY(tid)+.5f;
    int missed=0, rejected=0, hits=0;
    for(int i=0;i<limit;++i){
        float a,b;
        bool hit=evaluateAlpha(splats[n+i],x,y,a,b)>=MIN_ALPHA;
        bool reject=(bits & (1u<<i))==0;
        missed+=hit&&reject;
        rejected+=reject;
        hits+=hit;
    }
    if(missed) atomicAdd(counts,missed);
    atomicAdd(counts+1,rejected);
    atomicAdd(counts+2,hits);
}
"""
            )
            test = cp.RawModule(
                code=source, options=("--std=c++17", "--use_fast_math")
            ).get_function("exhaustive")
            rng = np.random.default_rng(28)
            blocks = 4096
            n = blocks * 32
            radii = np.exp(rng.uniform(-0.55, 5.5, size=(2, n))).astype("f")
            t = rng.uniform(-np.pi, np.pi, size=n).astype("f")
            ca, sa = np.cos(t), np.sin(t)
            a, b = radii**2
            xx, yy = a * ca * ca + b * sa * sa, a * sa * sa + b * ca * ca
            xy = (a - b) * sa * ca
            det = xx * yy - xy**2
            data = np.zeros((n, 12), "f4")
            data[:, :2] = rng.uniform(-36.0, 51.0, size=(n, 2))
            data[::7, :2] = rng.integers(-2, 18, size=(len(data[::7]), 2)) + 0.5
            data[:, 2] = 1.0
            data[:, 3] = rng.uniform(0.004, 0.998, n)
            data[:, 4:7] = np.stack([yy, -xy, xx], axis=1) / det[:, None]
            data[:, 11] = 2 * np.log(data[:, 3] * 255)
            data[:, 7] = np.where(det > 0.001 * xx * yy, data[:, 11] * 1.0075 + 0.01, -1.0)
            stats = cp.zeros(3, dtype=np.int32)
            test((1, 1, blocks), (256,), (cp.asarray(data), stats))
            missed, rejected, hits = stats.get()
            self.assertEqual(missed, 0)
            self.assertGreater(rejected, 1_000_000)
            self.assertGreater(hits, 100_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
