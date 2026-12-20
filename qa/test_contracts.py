"""Fast, generated regression cases. Run with the staged or extracted Python interpreter.

Each test uses synthetic arrays and temporary files. No recordings, user settings,
CUDA training, real camera solving or network access are needed.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from general import training_coverage
from scipy.sparse import csc_matrix
from scipy.spatial.transform import Rotation

import studio_config
import video_sampling as sampling
from exports import file_tag, publish
from fit_options import MAX_POINTS, WARPSPEED_PRESETS, check_settings
from splat_io import export_cloud, is_complete_ply, read_cloud
from studio_config import (
    create_job,
    json_read,
    json_write,
    local_member,
    project_file,
    project_info,
)
from warp_align import seed, video_lens
from warpspeed.data import ascloud, camera_pack, cameras


class TempFiles(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)


class FrameTests(TempFiles):
    def test_helpers_never_replace_training_times(self):
        primary = [(0, 0.0), (20, 2.0), (50, 5.0)]
        observed, wanted = sampling.schedule(primary, {"fps": 10}, {"pts": np.arange(51)})
        self.assertEqual([sample for sample in observed if sample[0] in wanted], primary)
        self.assertGreater(len(observed), len(primary))
        self.assertEqual(sampling.schedule(primary, {}, {}, False)[0], primary)

    def test_duplicate_training_frame_wins_over_helper(self):
        metadata = {"rotation": 0, "time_base": "1/30"}
        image = np.full((32, 32, 3), 80, np.uint8)
        with ThreadPoolExecutor(2) as pool:
            writer = sampling._OrderedWriter(pool, "scan.mp4", self.folder, metadata, "pts")
            writer.push(image, (5, 1 / 6), False)
            writer.push(image, (6, 1 / 5), True)
            writer.push(image, (7, 7 / 30), True)
            writer.push(image + 20, (8, 8 / 30), False)
            records, names, hashes = writer.finish()
        self.assertEqual([row["pts"] for row in records], [6, 8])
        self.assertEqual(names, ["frame_000001.jpg"])
        self.assertEqual(len(set(hashes)), 2)
        self.assertEqual(len(writer.conflicts), 1)
        self.assertEqual(
            sorted(p.name for p in self.folder.iterdir()), [r["name"] for r in records]
        )

    def test_decode_fallback_continues_after_last_success(self):
        samples = [(1, 0.1), (3, 0.3), (5, 0.5)]
        requests = []
        used, failures = [], []

        def decoder(path, metadata, remaining, mode, *, hardware, seek):
            requests.append(list(remaining))
            for sample in remaining:
                yield np.zeros((8, 12, 3), np.uint8), sample
                if seek:
                    raise sampling._VideoReadError("synthetic interrupted seek")

        with (
            patch.object(sampling, "_decode_selected", decoder),
            patch.object(sampling, "_pixels", lambda frame, shape, size: frame),
        ):
            stream = sampling._decoded_samples(
                "scan", {"rotation": 0, "codec": "raw"}, samples, "pts", (12, 8), used, failures
            )
            self.assertEqual([sample for _, sample in stream], samples)
        self.assertEqual(requests, [samples, samples[1:]])
        self.assertEqual(used, ["software", "software_linear"])
        self.assertEqual(len(failures), 1)


class CameraTests(TempFiles):
    def test_training_gap_ignores_helpers(self):
        primary = np.arange(80) % 2 == 0
        placed = np.ones(80, bool)
        placed[[4, 6, 8]] = False
        report = training_coverage(primary, placed, False)
        self.assertEqual((report["placed"], report["max_gap"]), (37, 3))
        self.assertFalse(report["coverage_ok"])
        placed[8] = True
        self.assertTrue(training_coverage(primary, placed, False)["coverage_ok"])
        self.assertFalse(training_coverage(primary, placed, True)["coverage_ok"])

    def test_seed_rejects_small_parallax(self):
        centers = np.array([[-0.2, 0, 0], [0, 0, 0], [0.2, 0, 0]])
        rotations = np.repeat(np.eye(3)[None], 3, axis=0)
        principal = np.array([320, 240])
        truth = np.array([[0.15, 0.1, 2.0], [0.15, 0.1, 300.0]])
        views = np.tile(np.arange(3), 2)
        tracks = np.repeat(np.arange(2), 3)
        relative = truth[tracks] - centers[views]
        pixels = relative[:, :2] * 500 / relative[:, 2:] + principal
        fit = seed.intersect(tracks, views, pixels, (500, principal, centers, rotations))
        np.testing.assert_allclose(fit[0][0], truth[0], atol=1e-8)
        np.testing.assert_array_equal(fit[-1], [0, 3])

    def test_camera_row_order_and_units(self):
        rotation = Rotation.from_rotvec([0.24, -0.12, 0.04]).as_matrix()
        np.savez(
            self.folder / "cameras.npz",
            C=[[1, 2, 3]],
            R=rotation[None],
            f=[620],
            fy=[625],
            pp=[320, 240],
        )
        packed = camera_pack(cameras(self.folder)[0], world=4)
        self.assertEqual(packed.dtype, np.float32)
        np.testing.assert_array_equal(packed[:3], [1, 2, 3])
        np.testing.assert_allclose(packed[3:12].reshape(3, 3), rotation)
        np.testing.assert_allclose(packed[12:], [620, 625, 320, 240, 0.00004, 4])

    def test_projection_derivatives(self):
        """Check all six pose and five sensor columns against symmetric finite differences."""
        lens = np.array([[820, 530, 955, -0.025, 0.007]])
        rotation = Rotation.from_rotvec([-0.1, 0.2, -0.05]).as_matrix()
        point = np.array([0.4, -0.25, 3.1])
        xyz = (rotation @ point)[None]
        _, point_jacobian, camera_jacobian = video_lens.jacobian(
            xyz, rotation[None], lens, np.zeros((1, 2))
        )

        def predict(delta):
            turn = Rotation.from_rotvec(delta[:3]).as_matrix()
            offset = point - delta[3:6]
            return video_lens.project((turn @ rotation @ offset)[None], lens + delta[6:])[0]

        epsilon = np.eye(11) * 1e-6
        numeric = np.array([(predict(d) - predict(-d)) / 2e-6 for d in epsilon]).T
        np.testing.assert_allclose(camera_jacobian[0], numeric, atol=2e-6)
        np.testing.assert_allclose(point_jacobian[0], -numeric[:, 3:6], atol=2e-6)

    def test_dense_and_sparse_camera_systems_agree(self):
        rng = np.random.default_rng(5403)
        cross = rng.normal(0, 0.015, (44, 5))
        product = csc_matrix(cross @ cross.T)
        diagonal = np.repeat(np.eye(11)[None], 4, axis=0)
        arguments = product, diagonal, np.arange(5) * 0.5, np.arange(5) + 0.1
        dense = video_lens._dense_system(*arguments)
        sparse = video_lens.sparse_system(*arguments)
        np.testing.assert_allclose(dense, sparse.toarray(), atol=1e-12)
        rhs = rng.normal(size=44)
        expected = video_lens._solve_reduced(dense, rhs.copy(), False)
        actual = video_lens._solve_reduced(sparse, rhs, True)
        np.testing.assert_allclose(actual, expected, atol=1e-10)


class ProjectTests(TempFiles):
    def test_open_project_does_not_rewrite_it(self):
        path = self.folder / "project.warp"
        json_write(path, dict(format="Warp scene", trainer="warpspeed", schema=1, model="a.ply"))
        raw = path.read_bytes()
        self.assertEqual(project_file(self.folder), path)
        self.assertEqual(project_info(path)["trainer"], "warpspeed")
        self.assertEqual(path.read_bytes(), raw)

    def test_job_folders_are_distinct(self):
        spec = dict(name="my<scan>", trainer="warpspeed")
        first, second = (create_job(self.folder, spec) for _ in range(2))
        self.assertNotEqual(first, second)
        self.assertEqual(json_read(first / "job.json")["name"], "my_scan_")
        self.assertNotIn("version", spec)

    def test_project_member_must_stay_local(self):
        path = self.folder / "project.warp"
        for invalid in ("../file.ply", "/wrong", "D:/wrong", "C:stream", ""):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                local_member(path, invalid)
        self.assertEqual(local_member(path, "models/a.ply"), self.folder / "models/a.ply")

    @unittest.skipUnless(os.name == "nt", "Windows file sharing")
    def test_preview_reader_can_finish_during_metadata_commit(self):
        """Hold a real Windows reader until the first attempted replacement fails."""
        path = self.folder / "project.warp"
        json_write(path, {"step": 500})
        with path.open("rb") as reader, patch.object(studio_config, "time") as clock:

            def release_reader(delay):
                self.assertTrue(reader.readable())
                self.assertEqual(json_read(path), {"step": 500})
                reader.close()

            clock.sleep.side_effect = release_reader
            json_write(path, {"step": 525})
            clock.sleep.assert_called_once()
        self.assertEqual(json_read(path), {"step": 525})
        self.assertEqual(list(self.folder.iterdir()), [path])

    @unittest.skipUnless(os.name == "nt", "Windows file sharing")
    def test_held_lock_stops_after_the_budget_and_preserves_old_record(self):
        path = self.folder / "project.warp"
        json_write(path, {"step": 500})
        before = path.read_bytes()
        with path.open("rb"), patch.object(studio_config, "time") as clock:
            with self.assertRaises(PermissionError):
                json_write(path, {"step": 525})
            self.assertEqual(clock.sleep.call_count, 6)
            self.assertAlmostEqual(sum(call.args[0] for call in clock.sleep.call_args_list), 0.63)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(self.folder.iterdir()), [path])

    def test_unrelated_write_errors_are_immediate(self):
        path = self.folder / "project.warp"
        with (
            patch.object(studio_config.os, "replace", side_effect=FileNotFoundError()) as replace,
            patch.object(studio_config, "time") as clock,
        ):
            with self.assertRaises(FileNotFoundError):
                json_write(path, {"step": 500})
            replace.assert_called_once()
            clock.sleep.assert_not_called()
        self.assertFalse(list(self.folder.iterdir()))

    def test_changed_destination_is_preserved(self):
        destination = self.folder / "saved.ply"
        destination.write_bytes(b"original")
        approval = file_tag(destination)

        def concurrent_write(staged):
            staged.write_bytes(b"candidate")
            destination.write_bytes(b"changed after confirmation")

        with self.assertRaises(FileExistsError):
            publish(destination, approval, concurrent_write)
        self.assertEqual(destination.read_bytes(), b"changed after confirmation")
        self.assertEqual(list(self.folder.iterdir()), [destination])

    def test_partial_ply_is_not_a_checkpoint(self):
        points = np.zeros((2, 12), dtype="f4")
        points[:, 8] = 1
        points[1, 0] = 1
        sh = np.arange(96, dtype="f4").reshape(48, 2) * 0.001
        cloud = ascloud(points, sh)
        path = export_cloud(cloud, self.folder / "result.ply")
        self.assertTrue(is_complete_ply(path))
        reopened = read_cloud(path)
        np.testing.assert_array_equal(reopened.centers, points[:, :3])
        self.assertEqual(reopened.degree, 3)
        path.write_bytes(path.read_bytes()[:-1])
        self.assertFalse(is_complete_ply(path))

    def test_training_limits_and_final_only_interval(self):
        job = dict(WARPSPEED_PRESETS["Balanced"], trainer="warpspeed", final_only=True)
        check_settings(job, (1080, 1920), 600, 32)
        for invalid in (
            dict(cap=MAX_POINTS + 1),
            dict(degree=2),
            dict(steps=0),
            dict(steps=6000.5),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                check_settings(job | invalid)
        with self.assertRaises(ValueError):
            check_settings(job, count=601)
        with self.assertRaises(ValueError):
            check_settings(job, points=job["cap"] + 1)
        check_settings(job | dict(interval=1))
        with self.assertRaises(ValueError):
            check_settings(job | dict(interval=1, final_only=False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
