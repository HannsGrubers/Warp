"""Geometry shared by 3D selection, its wireframe and pointer handles.

All lengths are full dimensions in scene units. A box stores XYZ Euler angles
in degrees like Warp's Transform panel. With row vectors, world to box is
(points - center) @ rotation. Drawing uses its transpose.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

MIN_SIZE = 1.0e-6
MAX_SIZE = 1.0e9
AXES = np.eye(3)
CORNERS = np.array([[1.0 if i & (1 << j) else -1.0 for j in range(3)] for i in range(8)])
EDGES = np.array([(i, i ^ (1 << j)) for i in range(8) for j in range(3) if not i & (1 << j)])
CIRCLE = np.column_stack(
    (np.cos(np.linspace(0, math.tau, 97)), np.sin(np.linspace(0, math.tau, 97)))
)


def triple(values):
    return tuple(map(float, values))


def contains(centers, center, dimensions, sphere, rotation=None):
    """Test every center, including boundary points, in bounded working memory."""
    result = np.empty(len(centers), bool)
    origin = np.asarray(center, dtype="f8")
    half = np.asarray(dimensions, dtype="f8") * 0.5
    # Roundoff in a rotated point followed by its inverse can otherwise eject
    # points that are exactly on a face. This tolerance is in scene units.
    tol = 16 * np.finfo(float).eps * max(float(np.max(np.abs(origin))), float(half.max()), 1.0)
    for start in range(0, len(result), 65536):
        block = slice(start, start + 65536)
        delta = centers[block] - origin
        if sphere:
            result[block] = np.einsum("ij,ij->i", delta, delta) <= (half[0] + tol) ** 2
        else:
            if rotation is not None:
                delta = delta @ rotation
            result[block] = np.all(np.abs(delta) <= half + tol, axis=1)
    return result


@dataclass(frozen=True)
class Volume:
    """A selection aid. Editing one never transforms model or camera arrays."""

    center: tuple = (0.0, 0.0, 0.0)
    size: tuple = (1.0, 1.0, 1.0)
    angles: tuple = (0.0, 0.0, 0.0)
    diameter: float = 1.0
    sphere: bool = False

    @classmethod
    def from_record(cls, record):
        """Accept only the bounded numeric representation used by the widgets."""

        def numeric(n):
            return type(n) in (float, int) and math.isfinite(n)

        if not isinstance(record, dict) or type(record.get("sphere")) is not bool:
            raise ValueError("Invalid selection volume.")
        for name, lo, hi in (
            ("center", -MAX_SIZE, MAX_SIZE),
            ("size", MIN_SIZE, MAX_SIZE),
            ("angles", -360.0, 360.0),
        ):
            row = record.get(name)
            if (
                not isinstance(row, list)
                or len(row) != 3
                or not all(numeric(x) and lo <= x <= hi for x in row)
            ):
                raise ValueError("Invalid selection volume " + name + ".")
        diameter = record.get("diameter")
        if not numeric(diameter) or not MIN_SIZE <= diameter <= MAX_SIZE:
            raise ValueError("Invalid selection sphere diameter.")
        return cls(
            triple(record["center"]),
            triple(record["size"]),
            triple(record["angles"]),
            float(diameter),
            record["sphere"],
        )

    @property
    def rotation(self):
        return Rotation.from_euler("xyz", self.angles, degrees=True).as_matrix()

    def inside(self, centers):
        dims = (self.diameter,) if self.sphere else self.size
        return contains(
            centers,
            self.center,
            dims,
            self.sphere,
            self.rotation if not self.sphere and any(self.angles) else None,
        )

    def vertices(self):
        return self.center + (CORNERS * (np.asarray(self.size) * 0.5)) @ self.rotation.T

    def translated(self, displacement):
        return replace(
            self,
            center=triple(np.clip(self.center + np.asarray(displacement), -MAX_SIZE, MAX_SIZE)),
        )

    def scaled(self, factor):
        """Limit the factor as a whole, keeping box proportions intact."""
        if self.sphere:
            return replace(
                self, diameter=float(np.clip(self.diameter * factor, MIN_SIZE, MAX_SIZE))
            )
        factor = np.clip(factor, MIN_SIZE / min(self.size), MAX_SIZE / max(self.size))
        # A multiply by the limiting ratio can overshoot by one ULP. Match
        # the exact widget and file limits even after repeated scaling.
        return replace(
            self, size=triple(np.clip(np.asarray(self.size) * factor, MIN_SIZE, MAX_SIZE))
        )

    def face(self, axis, side, travel, symmetric=False):
        """Move one box face along its outward normal. Anchor the opposite face."""
        dimensions = list(self.size)
        change = travel * (2 if symmetric else 1)
        dimensions[axis] = float(np.clip(self.size[axis] + change, MIN_SIZE, MAX_SIZE))
        result = replace(self, size=tuple(dimensions))
        if symmetric:
            return result
        actual = dimensions[axis] - self.size[axis]
        return result.translated(0.5 * actual * side * self.rotation[:, axis])

    def turned(self, axis, radians):
        """Rotate about a world-space unit vector while preserving the center."""
        if self.sphere or radians == 0:
            return self
        turn = Rotation.from_rotvec(np.asarray(axis) * radians)
        reference = Rotation.from_euler("xyz", self.angles, degrees=True)
        with warnings.catch_warnings():
            # At a pole there are many equivalent triples. SciPy returns a
            # valid one and warns that the final angle was set to zero.
            warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
            angles = (turn * reference).as_euler("xyz", degrees=True)
        return replace(self, angles=triple(angles))

    def fitted(self, centers, mask):
        """Enclose every requested point, retaining a box's current orientation."""
        if not mask.any():
            raise ValueError("Select an editable layer to fit the volume.")
        rot = AXES if self.sphere else self.rotation
        lo = np.full(3, np.inf)
        hi = -lo
        for start in range(0, len(centers), 65536):
            block = slice(start, start + 65536)
            xyz = centers[block][mask[block]]
            if not len(xyz):
                continue
            local = xyz @ rot
            lo = np.minimum(lo, local.min(0))
            hi = np.maximum(hi, local.max(0))
        center = ((lo + hi) / 2) @ rot.T
        extent = hi - lo
        if self.sphere:
            # A sphere fit uses the furthest actual point, not an empty box corner.
            radius2 = 0.0
            for start in range(0, len(centers), 65536):
                block = slice(start, start + 65536)
                delta = centers[block][mask[block]] - center
                radius2 = max(radius2, np.einsum("ij,ij->i", delta, delta).max(initial=0.0))
            extent = np.array([2 * math.sqrt(radius2)])
        # Allow rounding to the six decimals shown in the property fields.
        extent += max(4.0e-6, np.max(abs(center)) * 1.0e-14)
        if np.any(np.abs(center) > MAX_SIZE) or np.any(extent > MAX_SIZE):
            raise ValueError("That target is outside the supported volume range.")
        if self.sphere:
            return replace(self, center=triple(center), diameter=float(extent[0]))
        return replace(self, center=triple(center), size=triple(extent))


@dataclass(frozen=True)
class View:
    """Snapshot a drag's projection in logical pixels, including lens offsets."""

    eye: np.ndarray
    rows: np.ndarray
    focal: np.ndarray
    principal: np.ndarray
    near: float
    size: tuple

    @classmethod
    def capture(cls, nav, size):
        focal, principal = nav.lens(*size)
        return cls(
            nav.C.copy(),
            nav.R.copy(),
            focal,
            principal,
            max(nav.radius * 1.0e-6, nav.distance * 0.0002, 1.0e-12),
            size,
        )

    def camera(self, xyz):
        return (np.asarray(xyz) - self.eye) @ self.rows.T

    def pixel(self, cam):
        return self.principal + cam[..., :2] * self.focal / np.maximum(cam[..., 2:], self.near)

    def project(self, world):
        return self.pixel(self.camera(world))

    def ray(self, pixel):
        return self.rows[2] + ((np.asarray(pixel) - self.principal) / self.focal) @ self.rows[:2]

    def at_depth(self, pixel, depth):
        return self.eye + self.ray(pixel) * depth

    def shift(self, delta, depth):
        return (np.asarray(delta) / self.focal * depth) @ self.rows[:2]

    def tangent(self, world, axis):
        """Screen-space derivative in pixels per world unit along a given axis."""
        cam = self.camera(world)
        direction = self.rows @ axis
        z = max(cam[2], self.near)
        return self.focal * (direction[:2] - direction[2] * cam[:2] / z) / z

    def travel(self, world, axis, delta):
        """Invert the perspective displacement along a line through the handle."""
        tangent = self.tangent(world, axis)
        z = max(self.near, self.camera(world)[2])
        if np.linalg.norm(tangent) < 0.06 * self.focal[1] / z:
            # A line aimed straight at the eye projects to a point. Give an
            # almost end-on handle a stable vertical depth control.
            return float(-delta[1] * z / self.focal[1])
        step = float(delta @ tangent / (tangent @ tangent))
        return step / max(0.05, 1.0 - step * (self.rows[2] @ axis) / z)

    def lines(self, edges):
        """Clip wire segments against the near plane and the viewport.

        A selection box may straddle the camera. Clipping the endpoints before
        drawing prevents disappearing edges and huge Qt painter coordinates.
        """
        pair = self.camera(edges)
        pair = pair[np.max(pair[:, :, 2], axis=1) >= self.near]
        for side in (0, 1):
            outside = pair[:, side, 2] < self.near
            a = pair[outside, side]
            diff = pair[outside, 1 - side] - a
            pair[outside, side] = a + diff * ((self.near - a[:, 2]) / diff[:, 2])[:, None]
        pix = self.pixel(pair)
        p = pix[:, 0]
        v = pix[:, 1] - p
        lo = np.zeros(len(p))
        hi = np.ones(len(p))
        for i, dim in enumerate(self.size):
            parallel = np.abs(v[:, i]) < 1.0e-10
            hi[parallel & ((p[:, i] < -2) | (p[:, i] > dim + 2))] = -1.0
            slope = np.where(parallel, 1.0, v[:, i])
            a = (-2 - p[:, i]) / slope
            b = (dim + 2 - p[:, i]) / slope
            lo = np.where(parallel, lo, np.maximum(lo, np.minimum(a, b)))
            hi = np.where(parallel, hi, np.minimum(hi, np.maximum(a, b)))
        valid = lo <= hi
        return np.stack((p + v * lo[:, None], p + v * hi[:, None]), axis=1)[valid]
