"""Geometric and appearance edits to the native 3DGS representation.

World transforms act on position, covariance and view-dependent color. The GL
preview uses the same pivot, color matrix and inverse viewing direction. We
only construct new arrays on Apply or on release of a transform handle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from splat_io import Cloud

C0 = 0.28209479177387814


def basis(directions, degree):
    """Real SH bases in the viewer's [DC, 1, 2, 3] coefficient order."""
    x, y, z = directions.T
    xx, yy, zz = x * x, y * y, z * z
    result = [np.full_like(x, C0)]
    if degree >= 1:
        result += [-0.4886025119 * y, 0.4886025119 * z, -0.4886025119 * x]
    if degree >= 2:
        result += [
            1.0925484306 * x * y,
            -1.0925484306 * y * z,
            0.3153915653 * (2 * zz - xx - yy),
            -1.0925484306 * x * z,
            0.5462742153 * (xx - yy),
        ]
    if degree >= 3:
        result += [
            -0.5900435899 * y * (3 * xx - yy),
            2.8906114426 * x * y * z,
            -0.4570457995 * y * (4 * zz - xx - yy),
            0.3731763326 * z * (2 * zz - 3 * xx - 3 * yy),
            -0.4570457995 * x * (4 * zz - xx - yy),
            1.4453057213 * z * (xx - yy),
            -0.5900435899 * x * (xx - 3 * yy),
        ]
    return np.stack(result, axis=1)


def rotate_basis(rotation, degree):
    """Return M such that Y(d) M = Y(R⁻¹ d), independently for each band.

    This small, overdetermined basis change is calculated just once per edit.
    The sampled functions have the same finite degree before and after a turn.
    Keeping bands separate prevents any DC or inter-band leakage.
    """
    i = np.arange(48) + 0.5
    z = 1 - 2 * i / len(i)
    r = np.sqrt(1 - z * z)
    phi = i * (math.pi * (3 - math.sqrt(5)))
    directions = np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=1)
    dst = basis(directions, degree)
    src = basis(directions @ rotation, degree)
    matrix = np.eye(dst.shape[1])
    for level in range(1, degree + 1):
        band = slice(level**2, (level + 1) ** 2)
        matrix[band, band] = np.linalg.lstsq(dst[:, band], src[:, band], rcond=None)[0]
    return matrix.astype("f4")


def alignment(points, axis, eye, place=False):
    """Align a segment, or the camera-facing side of a plane, to a world axis.

    A plane through the first pick can optionally be translated to the origin
    along that axis. For example, +Z with Place enabled levels a floor at z=0.
    """
    a, b = points[:2]
    source = b - a
    if np.linalg.norm(source) < 1.0e-10:
        raise ValueError("Pick two different points.")
    if len(points) == 3:
        edge = points[2] - a
        normal = np.cross(source, edge)
        if np.linalg.norm(normal) <= 0.01 * np.linalg.norm(source) * np.linalg.norm(edge):
            raise ValueError("Pick three points forming a wider triangle.")
        source = normal if normal @ (eye - a) >= 0 else -normal
    source = source / np.linalg.norm(source)
    target = np.eye(3)[axis % 3] * (1 if axis < 3 else -1)
    spin, _ = Rotation.align_vectors(target, source)
    shift = -target * (a @ target) if place and len(points) == 3 else np.zeros(3)
    return Adjustment(
        pivot=tuple(a), shift=tuple(shift), angles=tuple(spin.as_euler("xyz", degrees=True))
    )


@dataclass(frozen=True)
class Adjustment:
    """Parameters stored in world units, degrees, multipliers and stops."""

    pivot: tuple = (0.0, 0.0, 0.0)
    shift: tuple = (0.0, 0.0, 0.0)
    angles: tuple = (0.0, 0.0, 0.0)
    scale: float = 1.0
    size: float = 1.0
    opacity: float = 1.0
    exposure: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    tint: tuple = (1.0, 1.0, 1.0)

    @property
    def spatial(self):
        return self.scale != 1 or any(self.shift) or any(self.angles)

    @property
    def grading(self):
        return (
            self.exposure != 0
            or self.saturation != 1
            or self.contrast != 1
            or self.tint != (1.0, 1.0, 1.0)
        )

    @property
    def changed(self):
        return self.spatial or self.grading or self.size != 1 or self.opacity != 1

    @property
    def rotation(self):
        return Rotation.from_euler("xyz", self.angles, degrees=True).as_matrix()

    def color(self):
        """Return a single affine grade on RGB before display exposure."""
        gray = np.array([0.2126, 0.7152, 0.0722])
        mix = self.saturation * np.eye(3) + (1 - self.saturation) * gray[None, :]
        matrix = 2.0**self.exposure * self.contrast * np.asarray(self.tint)[:, None] * mix
        offset = np.full(3, 0.5 * (1.0 - self.contrast))
        return matrix, offset

    def apply(self, cloud: Cloud, indices):
        """Share untouched arrays and write selected rows in bounded blocks."""
        if not self.changed or not len(indices):
            return cloud
        if self.scale <= 0 or self.size <= 0 or self.opacity < 0:
            raise ValueError("Scale and size must be positive and opacity cannot be negative.")
        rotate = any(self.angles)
        matrix = self.rotation
        pivot = np.asarray(self.pivot)
        shift = np.asarray(self.shift)
        grade, bias = self.color()
        color = self.grading or (rotate and cloud.degree)
        bands = (cloud.degree + 1) ** 2
        if rotate:
            shrot = rotate_basis(matrix, cloud.degree)
            spin = Rotation.from_matrix(matrix)
        resize = self.size * self.scale != 1
        # Replacing the Cloud also clears its original-file fast copy token.
        out = replace(
            cloud,
            centers=cloud.centers.copy() if self.spatial else cloud.centers,
            log_scales=cloud.log_scales.copy() if resize else cloud.log_scales,
            rotations=cloud.rotations.copy() if rotate else cloud.rotations,
            logits=cloud.logits.copy() if self.opacity != 1 else cloud.logits,
            sh=cloud.sh.copy() if color else cloud.sh,
        )
        for start in range(0, len(indices), 32768):
            ids = indices[start : start + 32768]
            if self.spatial:
                xyz = (cloud.centers[ids] - pivot) @ matrix.T * self.scale + pivot + shift
                if not np.isfinite(xyz).all() or np.abs(xyz).max() > 1e18:
                    raise ValueError("Move the selection closer to the origin.")
                out.centers[ids] = xyz
            if rotate:
                local = Rotation.from_quat(cloud.rotations[ids][:, [1, 2, 3, 0]])
                out.rotations[ids] = (spin * local).as_quat()[:, [3, 0, 1, 2]]
            if resize:
                widths = cloud.log_scales[ids] + math.log(self.size * self.scale)
                if not np.isfinite(widths).all() or np.abs(widths).max() > 80:
                    raise ValueError("Choose a less extreme scale.")
                out.log_scales[ids] = widths
            if self.opacity != 1:
                alpha = 1 / (1 + np.exp(-np.clip(cloud.logits[ids].astype("f8"), -60, 60)))
                alpha = np.clip(alpha * self.opacity, 1e-7, 1 - 1e-7)
                out.logits[ids] = np.log(alpha) - np.log1p(-alpha)
            if color:
                coeff = cloud.sh[ids, :bands]
                if rotate:
                    coeff = shrot @ coeff
                if self.grading:
                    # The stored DC is centered at 0.5 and scaled by Y00.
                    coeff = coeff @ grade.T
                    coeff[:, 0] += (grade @ np.full(3, 0.5) + bias - 0.5) / C0
                if not np.isfinite(coeff).all() or np.abs(coeff).max() > 1e18:
                    raise ValueError("Reduce the color adjustment.")
                out.sh[ids, :bands] = coeff
        return out
