"""Projection, manipulation and persistence checks for Warp's 3D selection tool.

No camera solve, training job or OpenGL context is required. Numerical references
use independent analytical transforms and reconstructed pixel rays.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from edit_file import load_document, save_document
from edit_model import Document
from edit_volume import MAX_SIZE, MIN_SIZE, View, Volume
from scipy.spatial.transform import Rotation
from volume_gizmo import Drag, controls, hit, sphere_outline, wire

from scene import Navigation, Scene, cloud_bounds, viewer_geometry
from splat_io import Cloud


def example():
    rng = np.random.default_rng(10)
    n = 513
    cloud = Cloud(
        rng.normal(size=(n, 3)).astype("f4"),
        np.zeros((n, 3), "f4"),
        np.tile(np.array([1, 0, 0, 0], "f4"), (n, 1)),
        np.zeros(n, "f4"),
        np.zeros((n, 16, 3), "f4"),
        0,
        Path("scan.ply"),
    )
    (center, radius, low, high), _ = cloud_bounds(cloud)
    scene = Scene(
        cloud.path,
        "Scan",
        cloud,
        None,
        {},
        center,
        radius,
        low,
        high,
        np.array([0.0, 0.0, 1.0]),
        viewer_geometry(cloud),
    )
    scene.edits = Document.for_scene(scene)
    return scene


class VolumeTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(909)
        self.view = View(
            np.array([0.8, 0.3, 0.5]),
            Rotation.from_euler("xyz", [0.2, 0.1, -0.4]).as_matrix(),
            np.array([702.0, 593.0]),
            np.array([410.0, 290.0]),
            0.0001,
            (900, 600),
        )
        center = self.view.at_depth((456.0, 271.0), 5.2)
        self.box = Volume(tuple(center), (1.8, 1.4, 0.95), (18.0, 27.0, -21.0), 1.56)
        self.sphere = replace(self.box, sphere=True)

    def test_inside_tracks_rotated_box_including_boundary(self):
        # More than two work blocks exposes row-offset mistakes.
        local = self.rng.uniform(-1, 1, (140001, 3))
        local[:8] = np.array(
            [[i, j, k] for i in (-1.0, 1.0) for j in (-1.0, 1.0) for k in (-1.0, 1.0)]
        )
        local[8:] *= 1.3
        world = (
            Rotation.from_euler("xyz", self.box.angles, degrees=True).apply(
                local * self.box.size * 0.5
            )
            + self.box.center
        )
        np.testing.assert_array_equal(self.box.inside(world), np.max(abs(local), axis=1) <= 1.0)
        self.assertTrue(self.box.inside(self.box.vertices()).all())

    def test_sphere_is_independent_of_rotation(self):
        xyz = self.rng.uniform(-1, 1, (100000, 3)) + self.box.center
        check = np.linalg.norm(xyz - self.box.center, axis=1) <= self.sphere.diameter / 2
        np.testing.assert_array_equal(self.sphere.inside(xyz), check)
        np.testing.assert_array_equal(replace(self.sphere, angles=(0, 0, 0)).inside(xyz), check)
        self.assertIs(self.sphere.turned(np.array([0.0, 1.0, 0.0]), 0.33), self.sphere)

    def test_fit_keeps_all_points_including_outliers(self):
        centers = self.rng.normal(size=(132000, 3)).astype("f4")
        centers[65536] = [232.0, -30.0, 4.0]
        for volume in (self.box, self.sphere):
            for mask in [np.arange(len(centers)) % 5 != 0, np.arange(len(centers)) == 49]:
                fit = volume.fitted(centers, mask)
                self.assertTrue(fit.inside(centers)[mask].all())
                self.assertEqual(fit.angles, volume.angles)
            with self.assertRaises(ValueError):
                volume.fitted(centers, np.zeros(len(centers), bool))

    def test_plane_motion_matches_screen_displacement(self):
        c = np.array(self.box.center)
        start = self.view.project(c)
        drag = Drag(self.view, self.box, "move", start)
        self.assertEqual(drag.handle.kind, "center")
        self.assertIs(drag.update(start + 1), self.box)
        final = start + np.array([63.0, -28.0])
        d = drag.update(final)
        np.testing.assert_allclose(self.view.project(d.center), final, atol=1.0e-10)
        self.assertAlmostEqual(self.view.camera(d.center)[2], 5.2)
        self.assertEqual(d.size, self.box.size)
        self.assertEqual(d.angles, self.box.angles)

    def test_depth_drag_preserves_pixel(self):
        start = self.view.project(self.box.center)
        drag = Drag(self.view, self.box, "move", start, depth=True)
        result = drag.update(start + [30, 77])
        np.testing.assert_allclose(self.view.project(result.center), start, atol=1.0e-10)
        self.assertGreater(self.view.camera(result.center)[2], 5.2)

    def test_axes_follow_asymmetric_camera_lens(self):
        for h in controls(self.view, self.box, "move"):
            if h.kind != "arrow":
                continue
            axis = self.box.rotation[:, h.axis]
            delta = self.view.project(self.box.center + axis * 0.5) - self.view.project(
                self.box.center
            )
            drag = Drag(self.view, self.box, "move", h.pixel)
            self.assertEqual(h.axis, drag.handle.axis)
            moved = drag.update(h.pixel + delta)
            np.testing.assert_allclose(moved.center, self.box.center + axis * 0.5, atol=1.0e-10)

    def test_face_drag_and_symmetric_resize(self):
        faces = [h for h in controls(self.view, self.box, "resize") if h.kind == "face"]
        self.assertEqual(len(faces), 6)
        for h in faces:
            axis = self.box.rotation[:, h.axis] * h.side
            opposite = self.box.center - axis * self.box.size[h.axis] / 2
            drag = Drag(self.view, self.box, "resize", h.pixel)
            dest = self.view.project(h.world + axis * 0.3)
            moved = drag.update(dest)
            self.assertAlmostEqual(moved.size[h.axis] - self.box.size[h.axis], 0.3)
            np.testing.assert_allclose(
                moved.center - axis * moved.size[h.axis] / 2, opposite, atol=1.0e-10
            )
            symmetric = drag.update(dest, True)
            self.assertEqual(symmetric.center, self.box.center)
            self.assertAlmostEqual(symmetric.size[h.axis] - self.box.size[h.axis], 0.6)

    def test_corner_drag_preserves_proportions_and_center(self):
        corners = [h for h in controls(self.view, self.box, "resize") if h.kind == "corner"]
        self.assertEqual(len(corners), 8)
        for h in corners:
            drag = Drag(self.view, self.box, "resize", h.pixel)
            goal = self.box.center + 1.23 * (h.world - self.box.center)
            new = drag.update(self.view.project(goal))
            np.testing.assert_allclose(np.array(new.size) / self.box.size, 1.23, atol=1.0e-8)
            self.assertEqual(self.box.center, new.center)

    def test_sphere_radius_perspective_and_handle(self):
        c = np.array(self.sphere.center)
        r = self.sphere.diameter / 2
        silhouette = sphere_outline(self.view, self.sphere)
        np.testing.assert_allclose(np.linalg.norm(silhouette - c, axis=1), r, atol=1.0e-10)
        np.testing.assert_allclose(
            ((silhouette - c) * (silhouette - self.view.eye)).sum(1), 0.0, atol=1.0e-10
        )
        for i, h in enumerate(controls(self.view, self.sphere, "resize")):
            drag = Drag(self.view, self.sphere, "resize", h.pixel)
            bigger = replace(self.sphere, diameter=2.3)
            point = sphere_outline(self.view, bigger)[12 * i]
            result = drag.update(self.view.project(point))
            self.assertAlmostEqual(result.diameter, bigger.diameter)
            self.assertEqual(result.center, self.sphere.center)

    def test_rotation_about_local_axes_and_screen(self):
        handles = controls(self.view, self.box, "rotate")
        for h in handles:
            i = next(i for i, p in enumerate(h.path[:-1]) if hit(handles, p) is h)
            drag = Drag(self.view, self.box, "rotate", h.path[i])
            dest = h.path[(i + 10) % 96]
            result = drag.update(dest, True)
            self.assertEqual(result.center, self.box.center)
            self.assertEqual(result.size, self.box.size)
            axis = self.view.rows[2] if h.kind == "turn" else self.box.rotation[:, h.axis]
            rotation = Rotation.from_rotvec(axis * math.radians(30)).as_matrix()
            np.testing.assert_allclose(result.rotation, rotation @ self.box.rotation, atol=2.0e-10)

    def test_clipping_and_extreme_camera_positions(self):
        for v in self.box, self.sphere:
            for z in [-2.0, 0.0, 0.2, 5.0, 1.0e5]:
                shape = replace(v, center=tuple(self.view.at_depth((400.0, 300.0), z)))
                front, back = wire(self.view, shape)
                for lines in (front, back):
                    if len(lines):
                        self.assertTrue(np.isfinite(lines).all())
                        self.assertTrue((lines >= -2.001).all())
                        self.assertTrue((lines <= np.asarray(self.view.size) + 2.001).all())
                if z <= 0:
                    self.assertFalse(controls(self.view, shape, "move"))

    def test_clamp_without_reflection(self):
        for k in range(3):
            self.assertAlmostEqual(self.box.face(k, -1, -1.0e10).size[k], MIN_SIZE)
            self.assertAlmostEqual(self.box.face(k, 1, 1.0e10).size[k], MAX_SIZE)
        self.assertAlmostEqual(min(self.box.scaled(-10).size), MIN_SIZE)
        self.assertAlmostEqual(max(self.box.scaled(1.0e18).size), MAX_SIZE)
        self.assertAlmostEqual(self.sphere.scaled(0).diameter, MIN_SIZE)

    def test_undo_retains_row_buffers_and_selection(self):
        scene = example()
        d = scene.edits
        d.select(np.arange(scene.cloud.count) % 3 == 0)
        flags = d.gpu_flags
        selection = d.selected
        self.assertTrue(d.set_region(self.box))
        self.assertFalse(d.set_region(self.box))
        d.set_region(self.sphere)
        self.assertFalse(d.dirty)
        d.undo()
        self.assertEqual(d.state.region, self.box)
        self.assertIs(d.gpu_flags, flags)
        self.assertIs(d.selected, selection)
        d.redo()
        self.assertEqual(d.state.region, self.sphere)
        self.assertIs(d.state.cloud, scene.cloud)

    def test_volume_metadata_round_trip_and_old_document(self):
        scene = example()
        nav = Navigation()
        nav.reset(scene)
        with tempfile.TemporaryDirectory() as tmp:
            for i, volume in enumerate((None, self.box, self.sphere)):
                scene.edits.set_region(volume)
                path = Path(tmp) / f"file{i}.warpedit"
                save_document(scene, path, None, nav.state(), [])
                loaded = load_document(path)
                self.assertEqual(loaded.edits.state.region, volume)
                np.testing.assert_array_equal(loaded.cloud.centers, scene.cloud.centers)
                self.assertFalse(loaded.edits.dirty)

    def test_bad_volume_metadata(self):
        record = json.loads(json.dumps(asdict(self.box)))
        for key, value in [
            ("diameter", 0),
            ("center", [1.0, 2.0, float("nan")]),
            ("angles", [45]),
            ("sphere", 1),
            ("size", [1.0, 0.0, 2.0]),
            ("size", ["1", 12, 2]),
            ("center", [1.0e18, 2.0, 3.0]),
        ]:
            with self.assertRaises(ValueError):
                Volume.from_record({**record, key: value})


if __name__ == "__main__":
    unittest.main()
