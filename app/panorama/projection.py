"""Map between a stitched panorama and six calibrated perspective views.

World-to-camera rotations have right, down and forward rows. An observation
belongs to a real exposure first and a perspective face second. All six
projections from one exposure have exactly the same optical center.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2 as cv
import numpy as np

FACES = ("front", "right", "back", "left", "up", "down")
FOV = 100.0
# Use a fixed angular unit for the solver even if we choose a smaller training raster.
RADIAN_PIXELS = 3840.0 / (2 * math.pi)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-15)


def axis(yaw=0.0, pitch=0.0):
    """A rotation matrix where pitch is positive looking downward."""
    yaw, pitch = np.deg2rad([yaw, pitch])
    right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    forward = np.array([np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)])
    return np.stack([right, np.cross(forward, right), forward])


FACE_ROT = np.round(
    np.stack([axis(), axis(90), axis(180), axis(-90), axis(0, -90), axis(0, 90)]), 12
)


def perspective_rays(width, height, fov):
    """Build local rays for a rectilinear camera specified by horizontal field of view."""
    f = width * 0.5 / np.tan(np.deg2rad(0.5 * fov))
    y, x = np.mgrid[:height, :width].astype("f4")
    return unit(
        np.stack([(x + 0.5 - width / 2) / f, (y + 0.5 - height / 2) / f, np.ones_like(x)], axis=2)
    )


def sphere_rays(width, height):
    """Unproject equirectangular pixels to directions on a unit sphere."""
    u = ((np.arange(width, dtype="f4") + 0.5) / width - 0.5) * (2 * np.pi)
    v = ((np.arange(height, dtype="f4") + 0.5) / height - 0.5) * np.pi
    return np.stack(
        [
            np.cos(v)[:, None] * np.sin(u),
            np.broadcast_to(np.sin(v)[:, None], (height, width)),
            np.cos(v)[:, None] * np.cos(u),
        ],
        axis=2,
    )


def sample_map(rays, width, height):
    """OpenCV lookup coordinates for a pano extended across both poles by two rows."""
    u = ((np.arctan2(rays[..., 0], rays[..., 2]) / (2 * np.pi) + 0.5) * width - 0.5).astype("f4")
    v = ((np.arcsin(rays[..., 1].clip(-1, 1)) / np.pi + 0.5) * height - 0.5 + 2).astype("f4")
    return cv.convertMaps(u, v, cv.CV_16SC2)


def wrap_poles(image):
    """Crossing a pole also shifts longitude by a half turn."""
    half = image.shape[1] // 2
    return np.concatenate((np.roll(image[1::-1], half, 1), image, np.roll(image[:-3:-1], half, 1)))


def sample(padded, mapping):
    return cv.remap(padded, *mapping, cv.INTER_CUBIC, borderMode=cv.BORDER_WRAP)


def rig_camera(centers, rotations):
    """Convert one pose per exposure into six cameras sharing a center."""
    c = np.repeat(centers, 6, axis=0)
    r = (FACE_ROT[None] @ rotations[:, None]).reshape(-1, 3, 3)
    return c, r


@dataclass(frozen=True)
class Rig:
    """One horizontal FOV, one square sensor and no lens distortion per face."""

    side: int

    @property
    def principal(self):
        return np.full(2, self.side * 0.5)

    @property
    def focal(self):
        return self.side * 0.5 / math.tan(math.radians(FOV * 0.5))

    def unproject(self, xy, face):
        local = np.column_stack(((xy - self.principal) / self.focal, np.ones(len(xy))))
        return unit(local @ FACE_ROT[face])

    def maps(self, width, height):
        ray = perspective_rays(self.side, self.side, FOV)
        return [sample_map(ray @ r.astype("f4"), width, height) for r in FACE_ROT]

    def name(self, tick, face):
        return f"t{tick:08d}_{face}_{FACES[face]}.jpg"
