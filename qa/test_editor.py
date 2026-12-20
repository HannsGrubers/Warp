"""Deterministic editor tests. Use small numeric arrays and private temp files.

No camera reconstruction, training, UI or GPU is required. For end-to-end
viewport checks see the manual verification steps in docs/Editor.md.
"""

from __future__ import annotations

import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from edit_file import MAGIC, MAX_HEADER, load_document, save_document
from edit_model import DELETED, ESTIMATED, HIDDEN, LOCKED, Document
from edit_pick import row_near, screen_pick, volume
from edit_transform import C0, Adjustment, alignment, basis, rotate_basis
from scipy.spatial.transform import Rotation

from exports import file_tag, write_export
from scene import Cameras, Navigation, Scene, cloud_bounds, selection, viewer_geometry
from splat_io import Cloud, read_cloud


def example(folder, n=32, degree=3):
    rng = np.random.default_rng(19)
    points = rng.uniform(-0.7, 0.7, (n, 3)).astype("f4")
    quats = rng.normal(size=(n, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    coeff = rng.normal(0, 0.07, (n, 16, 3)).astype("f4")
    coeff[:, (degree + 1) ** 2 :] = 0
    cloud = Cloud(
        points,
        np.full((n, 3), -2, "f4"),
        quats.astype("f4"),
        np.linspace(-4, 4, n, dtype="f4"),
        coeff,
        degree,
        folder / "sample.ply",
    )
    (center, radius, low, high), _ = cloud_bounds(cloud)
    scene = Scene(
        folder / "source.warp",
        "Example",
        cloud,
        None,
        {"estimated_splats": 2, "learned_splats": n - 2},
        center,
        radius,
        low,
        high,
        np.array([0.0, 0.0, 1.0]),
        viewer_geometry(cloud),
    )
    scene.edits = Document.for_scene(scene)
    return scene


class Editor(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.scene = example(self.folder)
        self.doc = self.scene.edits
        self.path = self.folder / "Scan.warpedit"
        self.nav = Navigation()
        self.nav.reset(self.scene)
        self.rows = np.arange(self.scene.cloud.count)
        self.mask = self.rows % 2 == 0

    def save(self):
        save_document(self.scene, self.path, None, self.nav.state(), [])

    def test_selection_is_undoable_without_dirtying(self):
        d = self.doc
        d.select(self.mask)
        d.select(self.rows < 10, "add")
        self.assertEqual(d.selected_count, 21)
        d.select(self.rows < 8, "remove")
        d.select(self.rows < 12, "intersect")
        np.testing.assert_array_equal(np.flatnonzero(d.selected), [8, 9, 10])
        self.assertFalse(d.dirty)
        d.undo()
        self.assertEqual(d.selected_count, 13)
        d.redo()
        self.assertEqual(d.selected_count, 3)
        self.assertIs(self.scene.cloud, d.state.cloud)
        with self.assertRaises(ValueError):
            d.select([True])

    def test_edit_visibility_locks_and_recovery(self):
        d = self.doc
        d.select(self.rows < 4)
        d.mark("lock")
        d.select(self.rows < 8)
        self.assertEqual(d.selected_count, 4)
        d.mark("hide")
        d.select(self.rows < 12)
        d.mark("delete")
        self.assertEqual(d.visible_count, 24)
        self.assertEqual(d.target_count, 20)
        d.select(self.rows < 15)
        d.mark("isolate")
        self.assertEqual(d.visible_count, 7)
        d.mark("show")
        self.assertEqual(d.visible_count, 28)
        d.mark("restore")
        d.mark("unlock")
        self.assertEqual(d.visible_count, len(self.rows))
        self.assertTrue(d.editable.all())
        self.assertTrue(d.dirty)
        np.testing.assert_array_equal(d.state.flags & (LOCKED | HIDDEN | DELETED), 0)

    def test_layer_membership_and_history(self):
        d = self.doc
        d.select(self.mask)
        d.split()
        d.change_layer(name="Separate")
        d.change_layer(locked=True)
        self.assertEqual(d.target_count, 0)
        with self.assertRaises(ValueError):
            d.remove_layer()
        with self.assertRaises(ValueError):
            d.merge()
        d.change_layer(locked=False)
        d.show_layers(solo=True)
        self.assertEqual(d.visible_count, 16)
        d.show_layers()
        self.assertEqual(d.visible_count, 32)
        d.select(d.editable)
        with self.assertRaises(ValueError):
            d.split()
        d.split(True)
        self.assertEqual(d.visible_count, 48)
        self.assertEqual(d.estimated_count, 3)
        self.assertTrue(d.state.flags[-1] & ESTIMATED)
        state = d.state
        d.remove_layer()
        d.undo()
        self.assertIs(d.state, state)
        d.merge()
        self.assertEqual(len(d.state.layers), 1)
        self.assertFalse(d.redo())
        with self.assertRaises(ValueError):
            d.remove_layer()

    def test_mixed_degrees_and_source_guard(self):
        d = self.doc
        other = example(self.folder / "other", degree=0)
        d.add(other.cloud)
        self.assertEqual(d.state.cloud.degree, 3)
        self.assertTrue(d.state.cloud.sh[32:, 1:].sum() == 0)
        self.scene.refresh_edits()
        with self.assertRaisesRegex(ValueError, "original"):
            write_export(self.scene, "ply", other.cloud.path)
        with self.assertRaisesRegex(ValueError, "original"):
            write_export(self.scene, "ply", self.scene.cloud.path)

    def test_undo_budget_and_branch(self):
        d = self.doc
        d.HISTORY_COUNT = 3
        for i in range(9):
            d.select(self.rows <= i)
        self.assertEqual(len(d.undo_stack), 3)
        d.mark("delete")
        d.saved = d.state.revision
        self.assertFalse(d.dirty)
        d.undo()
        self.assertTrue(d.dirty)
        d.mark("hide")
        self.assertNotEqual(d.saved, d.state.revision)
        self.assertFalse(d.redo())
        self.assertTrue(d.dirty)

    def test_transform_geometry_covariance_and_directional_color(self):
        cloud = self.scene.cloud
        adj = Adjustment(
            pivot=(0.3, 0.2, -1.0),
            shift=(1.0, 2.0, 3.0),
            angles=(35.0, 71.0, -18.0),
            scale=1.75,
            size=0.6,
            exposure=0.5,
            opacity=0.6,
            contrast=1.1,
            saturation=0.4,
            tint=(0.9, 1.0, 0.8),
        )
        ids = self.rows[self.mask]
        updated = adj.apply(cloud, ids)
        r = adj.rotation
        xyz = (cloud.centers[ids] - adj.pivot) @ r.T * adj.scale + adj.pivot + adj.shift
        np.testing.assert_allclose(updated.centers[ids], xyz, atol=5e-7)
        np.testing.assert_allclose(
            np.exp(updated.log_scales[ids]), np.exp(-2) * 1.75 * 0.6, atol=1e-6
        )

        def matrix(c):
            return Rotation.from_quat(c.rotations[ids][:, [1, 2, 3, 0]]).as_matrix()

        np.testing.assert_allclose(matrix(updated), r @ matrix(cloud), atol=1e-6)
        d = np.eye(3)
        grade, offset = adj.color()
        expected = (basis(d @ r, 3) @ cloud.sh[ids] + 0.5) @ grade.T + offset
        actual = basis(d, 3) @ updated.sh[ids] + 0.5
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        np.testing.assert_allclose(
            1 / (1 + np.exp(-updated.logits[ids])),
            0.6 / (1 + np.exp(-cloud.logits[ids])),
            atol=1e-6,
        )
        for key in ("centers", "sh", "logits", "log_scales", "rotations"):
            np.testing.assert_array_equal(
                getattr(cloud, key)[~self.mask], getattr(updated, key)[~self.mask]
            )

    def test_rotation_per_band_and_identity(self):
        rng = np.random.default_rng(9)
        directions = rng.normal(size=(100, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        r = Rotation.from_rotvec([0.45, -1.7, 2.0]).as_matrix()
        for degree in range(4):
            b = basis(directions, degree)
            np.testing.assert_allclose(
                b @ rotate_basis(r, degree), basis(directions @ r, degree), atol=2.0e-7
            )
            self.assertTrue((b[:, 0] == C0).all())
        self.assertIs(Adjustment().apply(self.scene.cloud, self.rows), self.scene.cloud)

    def test_line_and_plane_registration(self):
        a, b, c = np.array([[2.0, 1.0, 1.0], [2.0, 4.0, 1.0], [3.0, 2.0, 7.0]])
        eye = np.array([8.0, 9.0, 10.0])
        line = alignment([a, b], 0, eye)
        np.testing.assert_allclose(line.rotation @ (b - a), [3, 0, 0], atol=1.0e-8)
        plane = alignment([a, b, c], 2, eye, place=True)
        xyz = (np.array([a, b, c]) - a) @ plane.rotation.T + a + plane.shift
        np.testing.assert_allclose(xyz[:, 2], 0.0, atol=1.0e-8)
        self.assertGreater((plane.rotation @ (eye - a))[2], 0.0)
        with self.assertRaises(ValueError):
            alignment([a, b, a + b - a], 1, eye)
        with self.assertRaises(ValueError):
            alignment([a, a], 1, eye)

    def test_grade_preserves_surface_analysis(self):
        s = self.scene
        s.scored = True
        geom = s.geometry
        self.doc.apply(Adjustment(exposure=0.3))
        self.assertFalse(s.refresh_edits())
        self.assertTrue(s.scored)
        self.assertIs(s.geometry, geom)
        self.assertEqual(s.model_version, 1)
        self.doc.apply(Adjustment(size=1.1))
        self.assertTrue(s.refresh_edits())
        self.assertFalse(s.scored)
        self.assertEqual(s.analysis_version, 1)

    def test_frozen_analysis_uses_only_visible_rows(self):
        d = self.doc
        d.select(self.mask)
        d.mark("hide")
        self.scene.refresh_edits(True)

        def compute(cloud, a):
            self.assertEqual(cloud.count, 16)
            return np.column_stack([cloud.centers[:, 0], a])

        worker = self.scene.analysis_job(compute)
        d.undo()
        self.scene.refresh_edits(True)
        result = worker()
        np.testing.assert_array_equal(result[self.mask], 0)
        np.testing.assert_array_equal(
            result[~self.mask], self.scene.geometry[~self.mask][:, [0, 3]]
        )

    def test_recoverable_edit_file_and_filtered_exports(self):
        d = self.doc
        d.select(self.rows > 28)
        d.mark("delete")
        d.select(self.rows < 3)
        d.mark("lock")
        d.select(self.mask)
        d.split()
        d.apply(Adjustment(exposure=-0.7))
        self.scene.refresh_edits()
        self.save()
        second = load_document(self.path)
        self.assertEqual(second.edits.state.layers, d.state.layers)
        for x, y in zip(second.edits.state.buffers(), d.state.buffers()):
            np.testing.assert_array_equal(x, y)
        self.assertFalse(second.edits.dirty)
        second.edits.change_layer(0)
        second.edits.mark("restore")
        self.assertEqual(second.visible_count, 32)
        ids = selection(self.scene, None, 0.5, selected_only=True)
        dest = self.folder / "crop.ply"
        write_export(self.scene, "ply", dest, threshold=0.5, selected_only=True)
        export = read_cloud(dest)
        np.testing.assert_array_equal(export.sh, self.scene.cloud.sh[ids])
        np.testing.assert_array_equal(export.centers, self.scene.cloud.centers[ids])

    def test_cutoffs_and_estimated_rows_after_duplicate(self):
        d = self.doc
        d.select(self.rows > 21)
        d.split(True)
        self.scene.refresh_edits()
        ids = selection(self.scene, None, 0, exclude_estimated=True)
        self.assertEqual(len(ids), 38)
        self.assertFalse((d.state.flags[ids] & ESTIMATED).any())
        d.change_layer(visible=False)
        self.scene.refresh_edits(True)
        self.assertEqual(len(selection(self.scene, None, 0)), 32)
        with self.assertRaises(ValueError):
            selection(self.scene, None, 0, selected_only=True)

    def test_camera_track_and_file_integrity(self):
        self.scene.cameras = Cameras(
            np.zeros((2, 3)),
            np.stack([np.eye(3)] * 2),
            np.full((2, 2), 300.0),
            np.array([20.0, 30.0]),
            ["first", "second"],
            (60, 40),
            None,
        )
        self.save()
        good = self.path.read_bytes()
        loaded = load_document(self.path)
        np.testing.assert_allclose(loaded.cameras.principal, [[20.0, 30.0], [20.0, 30.0]])
        self.assertIsNone(loaded.cameras.photos)
        for broken in (
            good[:-1],
            good + b"!",
            good[:55],
            good[:-1] + bytes([good[-1] ^ 1]),
            MAGIC + struct.pack("<I", MAX_HEADER + 1),
        ):
            self.path.write_bytes(broken)
            with self.assertRaises(ValueError):
                load_document(self.path)
        # Even a recomputed checksum cannot authorize an invalid layer index.
        changed = bytearray(good[:-32])
        changed[-2 * 16 * 8 - 1] = 250
        self.path.write_bytes(changed + hashlib.sha256(changed).digest())
        with self.assertRaisesRegex(ValueError, "layer membership"):
            load_document(self.path)

    def test_conflict_and_pending_change_do_not_overwrite(self):
        self.save()
        previous = file_tag(self.path)
        self.path.write_bytes(b"other editor")
        with self.assertRaises(FileExistsError):
            save_document(self.scene, self.path, previous, self.nav.state(), [])
        self.doc.preview = Adjustment(size=2.0)
        with self.assertRaises(ValueError):
            save_document(self.scene, self.path, file_tag(self.path), self.nav.state(), [])
        self.assertEqual(self.path.read_bytes(), b"other editor")

    def test_projected_selection_and_volume(self):
        self.nav.target = np.zeros(3)
        self.nav.R = np.eye(3)
        self.nav.distance = 4.0
        style = SimpleNamespace(bounds=None, min_alpha=0, surface_limit=0, background_mode=1)
        ids = np.full((100, 100), -1, "i4")
        ids[49:54, 49:54] = 10
        ids[51, 51] = 23
        self.assertEqual(row_near(ids, (51, 51)), 23)
        options = dict(radius=5, tolerance=10, xray=False)
        rect = screen_pick(
            self.nav, style, "rect", [(40, 40), (60, 60)], (100, 100), ids, **options
        )
        np.testing.assert_array_equal(np.flatnonzero(rect), [10, 23])
        options["xray"] = True
        all_rows = screen_pick(
            self.nav, style, "rect", [(0, 0), (99, 99)], (100, 100), None, **options
        )
        self.assertTrue(all_rows.all())
        xyz = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 2.0]])
        np.testing.assert_array_equal(volume(xyz, [0, 0, 0], [2, 2, 2], False), [True, True, False])
        np.testing.assert_array_equal(volume(xyz, [0, 0, 0], [2], True), [True, False, False])


if __name__ == "__main__":
    unittest.main()
