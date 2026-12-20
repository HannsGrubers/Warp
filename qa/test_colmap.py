"""Generated COLMAP integration tests. No downloaded datasets or GPU are required.

Run with the staged Python. The fixture uses independently projected coordinates,
gaps in image IDs, an unmatched feature, two calibrated lenses and real files.
"""

from __future__ import annotations

import csv
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image as Photo
from scipy.spatial.transform import Rotation
from verify_export import audit

from colmap_import import discovery, optics, records
from colmap_import.pipeline import Options, prepare
from fit_options import WARPSPEED_PRESETS, check_settings
from scene import Cameras
from source import ImportChoice, probe_input
from warpspeed.data import cameras
from warpspeed.evidence import build


def write_fixture(root: Path, *, count=12, untracked=False, offset=None, mixed=False):
    """Create a small calibrated scene in the standard text layout.

    Each photo has an unassigned feature in slot zero. The first landmark can
    have no track and the next just two observations. Remaining points appear
    once per camera, except for a second orientation in image zero.
    """
    folder = root / "sparse/0"
    photos = root / "images"
    folder.mkdir(parents=True)
    photos.mkdir(parents=True)
    origin = np.zeros(3) if offset is None else offset
    random = np.random.default_rng(1314)
    xyz = random.uniform([-0.65, -0.45, 3.4], [0.65, 0.45, 4.8], size=(64, 3))
    ids = [2**57 + 7 * i for i in range(len(xyz))]
    colors = random.integers(1, 255, (len(xyz), 3))
    (folder / "cameras.txt").write_text(
        "# Two cameras, different dimensions and optical centers\n"
        "21 PINHOLE 320 240 250 265 159 118\n"
        "93 OPENCV 640 480 517 484 321 243 0.03 -0.001 0.0002 -0.0001\n",
        encoding="utf-8-sig",
    )
    image_rows = []
    links = [[] for _ in ids]
    centers = []
    for index in range(count):
        image_id = index * 19
        odd = index % 2
        camera_id = 93 if odd else 21
        center = np.array([(index / count - 0.5) * 1.5, 0.0, 0.0])
        centers.append(center + origin)
        rotation = Rotation.from_rotvec([0.01, center[0] * 0.11, 0.02])
        translation = -(rotation.as_matrix() @ (center + origin))
        quaternion = rotation.as_quat(scalar_first=True)
        if odd:
            quaternion *= -1
        path = Path("Camera B" if odd else "Camera A") / f"café {index // 2}.png"
        target = photos / path
        target.parent.mkdir(exist_ok=True)
        size = (640, 480) if odd else (320, 240)
        Photo.new("RGB", size, (index % 256, 75, 120)).save(target)
        name = str(path) if odd else path.as_posix()
        row = " ".join(map(str, [image_id, *quaternion, *translation, camera_id, name]))
        features = []
        if not untracked:
            intrinsic = (
                [[517, 0, 321], [0, 484, 243], [0, 0, 1]]
                if odd
                else [[250, 0, 159], [0, 265, 118], [0, 0, 1]]
            )
            distortion = [0.03, -0.001, 0.0002, -0.0001] if odd else [0.0] * 4
            pixels, _ = cv.projectPoints(
                xyz,
                rotation.as_rotvec(),
                -rotation.as_matrix() @ center,
                np.asarray(intrinsic, float),
                np.asarray(distortion),
            )
            features.append("12 17 -1")
            for i, (x, y) in enumerate(pixels.reshape(-1, 2)):
                if mixed and (i == 0 or (i == 1 and index >= 2)):
                    continue
                links[i].extend([image_id, len(features)])
                features.append(f"{x} {y} {ids[i]}")
                if index == 0 and i == 5:
                    # This extra keypoint is valid but worse. It must not inflate support.
                    links[i].extend([image_id, len(features)])
                    features.append(f"{x + 0.6} {y} {ids[i]}")
        image_rows.append(row + "\n" + " ".join(features) + "\n")
    (folder / "images.txt").write_text(
        "# Deliberately unsorted\n" + "".join(reversed(image_rows)), encoding="utf-8"
    )
    points = [
        " ".join(map(str, [ids[i], *(p + origin), *colors[i], 0.0, *links[i]]))
        for i, p in enumerate(xyz)
    ]
    (folder / "points3D.txt").write_text("\n".join(points) + "\n", encoding="utf-8")
    return np.asarray(centers), xyz + origin, colors


class TestDirectory(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "manual solve"
        self.model = self.dataset / "sparse/0"
        self.output = self.root / "result"


class ConversionTests(TestDirectory):
    def test_text_binary_round_trip_and_per_view_calibration(self):
        expected, xyz, rgb = write_fixture(self.dataset)
        source = discovery.inspect_model(self.dataset)
        self.assertEqual(source.images[0].id, 0)
        self.assertEqual(source.images[-1].id, 209)
        self.assertEqual(source.lens_models, ["OPENCV", "PINHOLE"])
        self.assertIsNone(source.images[0].features)
        with patch(
            "colmap_import.pipeline._match_photos", side_effect=AssertionError("unexpected matcher")
        ):
            summary, names = prepare(
                self.dataset, None, self.output, Options(signature=source.signature)
            )
        self.assertEqual(len(names), 12)
        self.assertEqual(summary["rectified_views"], 6)
        verified = audit(self.output)
        self.assertEqual(verified["links"], 64 * 12)
        self.assertLess(verified["worst_px"], 1e-6)
        report = json.loads((self.output / "colmap.json").read_text())
        self.assertEqual(report["seed"]["duplicate_observations"], 1)
        self.assertFalse(report["camera_refinement"])
        with np.load(self.output / "seed.npz") as seed:
            np.testing.assert_array_equal(seed["xyz"], xyz)
            np.testing.assert_array_equal(seed["color"], rgb)
            self.assertEqual(int(seed["colmap_point_id"][1]), 2**57 + 7)
        poses = Cameras.load(self.output / "cameras.npz", (240, 320))
        np.testing.assert_allclose(poses.centers, expected, atol=1e-12)
        self.assertEqual(poses.principal.shape, (12, 2))
        np.testing.assert_allclose(poses.principal[:2], [[159, 118], [160.5, 121.5]])
        packed = cameras(self.output)
        np.testing.assert_allclose(packed[:, 14:16], poses.principal)
        second = self.root / "binary"
        prepare(self.output / "input", None, second, Options())
        self.assertEqual(audit(second)["links"], verified["links"])
        np.testing.assert_allclose(cameras(second), packed, atol=1e-6)

    def test_flat_text_no_tracks_does_not_manufacture_observations(self):
        write_fixture(self.dataset, untracked=True)
        for table in self.model.glob("*.txt"):
            shutil.copy2(table, self.dataset / table.name)
        with patch(
            "colmap_import.pipeline._match_photos", side_effect=AssertionError("unexpected matcher")
        ):
            summary, _ = prepare(self.dataset, None, self.output, Options())
        self.assertEqual(summary["untracked_points"], 64)
        report = audit(self.output)
        self.assertIsNone(report["worst_px"])
        self.assertEqual(report["links"], 0)
        _, _, guide, depth, stats = build(self.output)
        self.assertTrue(np.isfinite(guide).all())
        self.assertFalse(guide[:, 3].any())
        self.assertFalse(depth.any())
        self.assertEqual(stats["guide_obs"], 0)

    def test_mixed_track_lengths_are_kept_separate(self):
        write_fixture(self.dataset, mixed=True)
        prepare(self.dataset, None, self.output, Options())
        self.assertEqual(audit(self.output)["links"], 62 * 12 + 2)
        _, _, guide, _, stats = build(self.output)
        self.assertEqual(stats["untracked_points"], 1)
        self.assertEqual(stats["records"], 62 * 12 + 2)
        self.assertFalse(guide[:2, 3].any())
        self.assertTrue(guide[2:, 3].any())

    def test_known_large_world_coordinates_are_reversible(self):
        expected, xyz, _ = write_fixture(
            self.dataset, offset=np.array([470000.0, 5500000.0, 113.0])
        )
        prepare(self.dataset, None, self.output, Options())
        audit(self.output)
        with (
            np.load(self.output / "cameras.npz") as cams,
            np.load(self.output / "seed.npz") as points,
        ):
            self.assertGreater(np.linalg.norm(cams["world_offset"]), 1e6)
            self.assertLess(abs(cams["C"]).max(), 1)
            np.testing.assert_allclose(
                cams["C"] + cams["world_offset"], expected, rtol=0, atol=1.0e-7
            )
            np.testing.assert_allclose(
                points["xyz"] + cams["world_offset"], xyz, rtol=0, atol=1.0e-8
            )

    def test_budget_selects_points_and_whole_views_deterministically(self):
        write_fixture(self.dataset, count=15)
        opts = Options(views=12, long_edge=240, max_points=40)
        first, _ = prepare(self.dataset, None, self.output, opts)
        again = self.root / "repeat"
        prepare(self.dataset, None, again, opts)
        self.assertEqual(first["sampled_out"], 24)
        self.assertEqual(audit(self.output)["hashes"], audit(again)["hashes"])
        with (self.output / "coverage.csv").open(newline="", encoding="utf8") as f:
            coverage = list(csv.DictReader(f))
        self.assertEqual(len(coverage), 15)
        self.assertEqual(sum(r["used_for_training"] == "True" for r in coverage), 12)
        self.assertEqual(coverage[-1]["colmap_image_id"], str(14 * 19))
        self.assertEqual(json.loads((self.output / "images.json").read_text())["shape"], [180, 240])

    def test_camera_only_preview_and_rebuild_switch(self):
        write_fixture(self.dataset, untracked=True)
        (self.model / "points3D.txt").write_text("# points omitted\n")
        src = probe_input([self.dataset])
        self.assertEqual(src.kind, "colmap")
        self.assertFalse(src.meta["has_points"])
        with patch(
            "colmap_import.pipeline._match_photos", side_effect=RuntimeError("called fixed matcher")
        ):
            with self.assertRaisesRegex(RuntimeError, "called fixed matcher"):
                prepare(self.dataset, None, self.output, Options())

    def test_extended_view_budget_is_specific_to_imported_solves(self):
        job = dict(WARPSPEED_PRESETS["Balanced"], trainer="warpspeed")
        with self.assertRaises(ValueError):
            check_settings(job, count=601)
        check_settings(job | dict(kind="colmap"), count=3000)
        check_settings(job | dict(kind="reuse", imported_colmap=True), count=3000)
        with self.assertRaises(ValueError):
            check_settings(job | dict(kind="colmap"), count=3001)
        with self.assertRaises(ValueError):
            check_settings(job | dict(kind="colmap", steps=500), count=601)

    def test_compatible_pinhole_jpegs_keep_the_exact_original_bytes(self):
        """Use a complete calibrated image pair and check the original files after staging."""
        photo = self.root / "capture.jpg"
        Photo.new("RGB", (640, 480), (15, 70, 120)).save(photo, quality=98)
        original = photo.read_bytes()
        lens = optics.prepare_lens(
            records.Camera(3, "PINHOLE", 640, 480, (500, 515, 320, 240)), (640, 480)
        )
        names, _ = optics.stage_images([photo], [lens], self.output, lambda *_: None, lambda: None)
        self.assertEqual((self.output / names[0]).read_bytes(), original)
        self.assertEqual(photo.read_bytes(), original)

    def test_rejects_post_import_edits_to_the_saved_camera_authority(self):
        write_fixture(self.dataset, untracked=True)
        prepare(self.dataset, None, self.output, Options())
        path = self.output / "colmap.json"
        record = json.loads(path.read_text(encoding="utf8"))
        record["views"][0]["tvec"][1] += 0.5
        path.write_text(json.dumps(record), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "orientation changed"):
            audit(self.output)

    def test_user_can_request_rebuilding_even_when_a_cloud_is_available(self):
        write_fixture(self.dataset)
        with patch("colmap_import.pipeline._match_photos", side_effect=RuntimeError("new tracks")):
            with self.assertRaisesRegex(RuntimeError, "new tracks"):
                prepare(self.dataset, None, self.output, Options(rebuild=True))

    def test_pose_only_without_spacer_lines_and_partial_pair(self):
        write_fixture(self.dataset, untracked=True)
        path = self.model / "images.txt"
        raw = path.read_text(encoding="utf8")
        path.write_text(raw.replace("\n\n", "\n"), encoding="utf8")
        self.assertEqual(len(discovery.inspect_model(self.dataset).images), 12)
        path.write_text(raw.replace("\n\n", "\n1.5 3\n", 1), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "2D observation"):
            discovery.inspect_model(self.dataset)

    def test_staged_names_and_hashes_are_guarded_if_photos_change_during_import(self):
        write_fixture(self.dataset)
        changed = False

        def mutate(current, total, message):
            nonlocal changed
            if current and not changed:
                path = next((self.dataset / "images").rglob("*.png"))
                with path.open("ab") as stream:
                    stream.write(b"edited")
                changed = True

        with self.assertRaisesRegex(ValueError, "changed during import"):
            prepare(self.dataset, None, self.output, Options(), progress=mutate)
        self.assertFalse((self.output / "verified.json").exists())

    def test_unlinked_binary_round_trip_has_empty_pixel_rows(self):
        write_fixture(self.dataset, untracked=True)
        prepare(self.dataset, None, self.output, Options())
        files = self.output / "input/sparse/0"
        # Prefer binary when both representations exist. Selecting text explicitly
        # must still go to that encoding.
        for name in ("images.txt", "cameras.txt", "points3D.txt"):
            shutil.copy2(self.model / name, files / name)
        self.assertEqual(discovery.select_file(files).suffix, ".bin")
        self.assertEqual(discovery.select_file(files / "cameras.txt").suffix, ".txt")
        model = discovery.inspect_model(files, preview=False)
        self.assertTrue(all(len(image.features) == 0 for image in model.images))
        self.assertFalse(records.read_points(model.point_file).links.size)
        second = self.root / "untracked"
        prepare(files, None, second, Options())
        self.assertEqual(audit(second)["links"], 0)


class InputValidationTests(TestDirectory):
    def test_multiple_components_require_explicit_selection(self):
        write_fixture(self.dataset)
        shutil.copytree(self.model, self.model.parent / "9")
        self.assertIsInstance(probe_input([self.dataset]), ImportChoice)
        with self.assertRaisesRegex(ValueError, "Multiple COLMAP"):
            discovery.inspect_model(self.dataset)
        self.assertEqual(len(discovery.inspect_model(self.model / "images.txt").photos), 12)

    def test_missing_images_and_wrong_size_prompt_for_relink(self):
        write_fixture(self.dataset)
        images = self.dataset / "images"
        moved = self.root / "separate"
        images.rename(moved)
        result = probe_input([self.model])
        self.assertIsInstance(result, ImportChoice)
        self.assertIn("12 of 12", result.photo_problem)
        self.assertEqual(probe_input([self.model], photo_root=moved).kind, "colmap")
        Photo.new("RGB", (120, 160)).save(next(moved.rglob("*.png")))
        with self.assertRaisesRegex(discovery.PhotoLocationError, "expects"):
            discovery.inspect_model(self.model, moved)

    def test_camera_and_image_tables_must_match(self):
        write_fixture(self.dataset)
        path = self.model / "images.txt"
        raw = path.read_text(encoding="utf8")
        path.write_text(raw.replace(" 21 Camera", " 1000 Camera", 1), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "CAMERA_ID"):
            discovery.inspect_model(self.dataset)

    def test_rejects_unsafe_names_before_resolving_them(self):
        for name in (
            "../p.jpg",
            r"C:\photo.jpg",
            r"\\server\share\p.png",
            "x:stream.jpg",
            "nul.jpg",
            "folder/../photo.jpg",
            "folder /ok.jpg",
            "x.bin",
            "/pic.png",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                discovery._relative_photo(name)

    def test_damaged_reverse_link_is_an_error(self):
        write_fixture(self.dataset)
        path = self.model / "points3D.txt"
        raw = path.read_text()
        path.write_text(raw.replace(" 0 1 19 1", " 0 2 19 1", 1))
        with self.assertRaisesRegex(ValueError, "reciprocal"):
            prepare(self.dataset, None, self.output, Options())
        self.assertFalse((self.output / "verified.json").exists())

    def test_mutated_model_cannot_replace_a_preview_silently(self):
        write_fixture(self.dataset)
        initial = discovery.inspect_model(self.dataset)
        with (self.model / "cameras.txt").open("a") as file:
            file.write("# Different revision\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            prepare(self.dataset, None, self.output, Options(signature=initial.signature))
        self.assertFalse(self.output.exists())

    def test_malformed_text_and_binary_models_fail_closed(self):
        for line in [
            "2 NATIVE_360 100 100 100 50 50",
            "3 PINHOLE 100 100 nan 47 43 44",
            "4 PINHOLE 100 100 83 25 43",
            "2 SIMPLE_RADIAL 180 200 -2 44 43 0.01",
        ]:
            file = self.root / "cameras.txt"
            file.write_text(line)
            with self.subTest(line=line), self.assertRaises(ValueError):
                records.read_cameras(file)
        file = self.root / "cameras.bin"
        file.write_bytes(struct.pack("<QIiQQ", 1, 1, 1, 1920, 1080))
        with self.assertRaisesRegex(ValueError, "Truncated"):
            records.read_cameras(file)
        file.write_bytes(struct.pack("<Q", 2**62))
        with self.assertRaisesRegex(ValueError, "Too many"):
            records.read_cameras(file)

    def test_invalid_pose_and_unmatched_duplicate_name(self):
        write_fixture(self.dataset, untracked=True)
        path = self.model / "images.txt"
        raw = path.read_text(encoding="utf8")
        lines = raw.splitlines()
        parts = lines[1].split(maxsplit=9)
        parts[1:5] = ["0"] * 4
        lines[1] = " ".join(parts)
        path.write_text("\n".join(lines), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "quaternion"):
            discovery.inspect_model(self.dataset)
        path.write_text(raw.replace("café 5.png", "café 4.png"), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "same relative"):
            discovery.inspect_model(self.dataset)

    def test_corrupt_binary_observation_table_is_rejected(self):
        path = self.root / "images.bin"
        prefix = struct.pack("<QI7dI", 1, 0, 1, 0, 0, 0, 0, 0, 0, 5)
        path.write_bytes(prefix + b"test.png\0" + struct.pack("<Q", 1234))
        cam = {5: records.Camera(5, "SIMPLE_PINHOLE", 256, 256, (222, 128, 128))}
        for preview in (False, True):
            with self.assertRaisesRegex(ValueError, "Truncated"):
                records.read_images(path, cam, preview=preview)

    def test_mixed_text_binary_tables_raise_an_actionable_error(self):
        write_fixture(self.dataset)
        (self.model / "points3D.txt").rename(self.model / "points3D.bin")
        with self.assertRaisesRegex(ValueError, "Mixed COLMAP"):
            discovery.inspect_model(self.dataset)

    def test_a_track_cannot_claim_an_out_of_range_feature(self):
        write_fixture(self.dataset)
        path = self.model / "points3D.txt"
        data = path.read_text().replace(" 0 1 19 1", " 0 99999 19 1", 1)
        path.write_text(data)
        with self.assertRaisesRegex(ValueError, "POINT2D_IDX"):
            prepare(self.dataset, None, self.output, Options())

    def test_nonfinite_and_duplicate_point_data_are_rejected(self):
        path = self.root / "points3D.txt"
        for contents, reason in (
            ("37 nan 1 4 0 0 0 0\n", "Non-finite"),
            ("10 0 1 3 0 0 0 0\n10 0 1 5 1 1 1 0\n", "Duplicate"),
            ("3 1 1 1 0 0 0 0 42\n", "Invalid point"),
        ):
            path.write_text(contents)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                records.read_points(path)

    def test_import_never_reuses_a_destination(self):
        self.output.mkdir()
        marker = self.output / "private-file"
        marker.write_text("sentinel")
        with self.assertRaises(FileExistsError):
            prepare(self.dataset, None, self.output, Options())
        self.assertEqual(marker.read_text(), "sentinel")


class LensTests(unittest.TestCase):
    def test_decoder_reduction_handles_odd_dimensions_and_mixed_scales(self):
        rng = np.random.default_rng(4)
        for width, height in ((641, 481), (640, 480), (1280, 960), (2560, 1920)):
            pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
            ok, data = cv.imencode(".jpg", pixels)
            self.assertTrue(ok)
            frame = optics._decode(data.tobytes(), (width, height), (320, 240), True, "test.jpg")
            self.assertEqual(frame.shape, (240, 320, 3))

    def test_every_supported_lens_preserves_measured_rays(self):
        """Independently project a grid through each source lens, then check the staged rays."""
        for _, (name, count) in records.MODELS.items():
            with self.subTest(model=name):
                fitted_focal = not (name.startswith("SIMPLE_") or name.startswith("RADIAL"))
                params = ([451, 448] if fitted_focal else [451]) + [317.5, 242.0]
                terms = count - len(params)
                params += [0.04, -0.003, 0.001, 0.001, 0.002, 0.001, 0.0001, 0.0001][:terms]
                source = records.Camera(5, name, 640, 480, tuple(params))
                lens = optics.prepare_lens(source, (432, 320))
                fx, fy, cx, cy = lens.final
                rays = np.array([[-0.4, -0.2], [0.1, 0.3], [0.3, -0.1], [0.0, 0.0]])
                matrix = np.array(
                    [[451.0, 0, 317.5], [0, 448.0 if fitted_focal else 451.0, 242.0], [0, 0, 1]]
                )
                if name.endswith("_FISHEYE"):
                    projected = cv.fisheye.distortPoints(rays[:, None, :], matrix, lens.distortion)
                else:
                    projected, _ = cv.projectPoints(
                        np.column_stack([rays, np.ones(4)]),
                        np.zeros(3),
                        np.zeros(3),
                        matrix,
                        lens.distortion,
                    )
                self.assertEqual(lens.fisheye, name.endswith("_FISHEYE"))
                np.testing.assert_allclose(
                    lens.pixels(projected.reshape(-1, 2)),
                    rays * [fx, fy] + [cx, cy],
                    rtol=0,
                    atol=1.0e-4,
                )
                if lens.corrected:
                    map_x, map_y = lens.maps()
                    # Map a staged pixel center back through the source and forward again.
                    points = np.array([[67, 93], [181, 205], [266, 142]])
                    x, y = points.T
                    source_xy = (np.c_[map_x[y, x], map_y[y, x]] + 0.5) / lens.scale
                    np.testing.assert_allclose(lens.pixels(source_xy), points + 0.5, atol=1.0e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
