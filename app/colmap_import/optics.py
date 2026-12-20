"""Prepare matched photographs and pinhole intrinsics in one pixel convention.

COLMAP locates the first pixel center at (0.5, 0.5). OpenCV uses (0, 0).
Convert only at the remapping boundary. Resizing a COLMAP coordinate is a
plain multiplication, including for a principal point away from image center.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image as Photo

from .records import Camera


def _matrix(lens):
    """Return an OpenCV intrinsic matrix with its first pixel center at the origin."""
    fx, fy, cx, cy = lens
    return np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]], dtype="f8")


def _parameters(camera):
    """Expand the supported COLMAP models into a pinhole and OpenCV-ordered coefficients."""
    if camera.model.startswith(("SIMPLE_", "RADIAL")):
        focal, cx, cy, *coefficients = camera.params
        intrinsics = (focal, focal, cx, cy)
    else:
        fx, fy, cx, cy, *coefficients = camera.params
        intrinsics = (fx, fy, cx, cy)
    fisheye = camera.model.endswith("_FISHEYE")
    # Equidistant fisheye projection still needs mapping with zero coefficients.
    if not any(coefficients) and not fisheye:
        coefficients = []
    elif len(coefficients) < 4:
        coefficients.extend([0.0] * (4 - len(coefficients)))
    return np.array(intrinsics), np.array(coefficients, dtype="f8"), fisheye


@dataclass(frozen=True)
class Lens:
    """A calibrated sensor and the exact mapping used to train each of its images."""

    source: Camera
    size: tuple[int, int]
    scale: np.ndarray
    scaled: np.ndarray
    final: np.ndarray
    distortion: np.ndarray
    fisheye: bool

    @property
    def corrected(self):
        return bool(len(self.distortion))

    def pixels(self, xy):
        """Use the inverse of the image sampler to map measured source observations."""
        scaled = xy * self.scale
        if not self.corrected or not len(xy):
            return scaled
        observed = np.ascontiguousarray(scaled - 0.5, dtype="f8").reshape(-1, 1, 2)
        source = _matrix(self.scaled)
        target = _matrix(self.final)
        if self.fisheye:
            mapped = cv.fisheye.undistortPoints(observed, source, self.distortion, P=target)
        else:
            mapped = cv.undistortPoints(
                observed,
                source,
                self.distortion,
                P=target,
                criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 25, 1e-9),
            )
        return mapped.reshape(-1, 2) + 0.5

    def maps(self):
        """Build destination-to-source lookup tables. No extrinsic rotation is applied."""
        build = cv.fisheye.initUndistortRectifyMap if self.fisheye else cv.initUndistortRectifyMap
        maps = build(
            _matrix(self.scaled),
            self.distortion,
            np.eye(3),
            _matrix(self.final),
            self.size,
            cv.CV_32FC1,
        )
        # Test the actual dense array, including the interior. Replicated border
        # pixels should only be needed for subpixel interpolation at the edge.
        for axis, extent in zip(maps, self.size, strict=True):
            if not np.isfinite(axis).all() or axis.min() < -0.51 or axis.max() > extent - 0.49:
                raise ValueError(
                    f"Invalid remap for CAMERA_ID {self.source.id}. Export undistorted images."
                )
        return maps


def _rectified_lens(scaled, distortion, fisheye, size, camera_id):
    """Find a safe central rectangle while retaining the original optical axis.

    A sampled grid tests both field coverage and orientation. Increase both
    focal lengths together until the mapping stays inside the photograph
    without folding. A later dense check guards the edges between samples.
    """
    width, height = size
    yy, xx = np.mgrid[0 : height - 1 : 41j, 0 : width - 1 : 41j]
    samples = np.stack((xx, yy), axis=-1)
    source = _matrix(scaled)
    normalized = (samples - source[:2, 2]) / scaled[:2]

    def fits(zoom):
        rays = normalized.reshape(-1, 2) / zoom
        if fisheye:
            mapped = cv.fisheye.distortPoints(rays.reshape(-1, 1, 2), source, distortion)
        else:
            world = np.column_stack([rays, np.ones(len(rays))])
            mapped, _ = cv.projectPoints(world, np.zeros(3), np.zeros(3), source, distortion)
        grid = mapped.reshape(samples.shape)
        if not np.isfinite(grid).all() or (grid < 0).any() or (grid > np.asarray(size) - 1).any():
            return False
        dx = np.diff(grid, axis=1)[:-1]
        dy = np.diff(grid, axis=0)[:, :-1]
        determinant = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
        return bool(np.min(determinant) > 1.0e-6)

    if fits(1.0):
        return scaled.copy()
    lower, upper = 1.0, 1.25
    while upper < 4.0 and not fits(upper):
        lower, upper = upper, min(4.0, upper * 1.5)
    if not fits(upper):
        raise ValueError(
            f"Cannot form a valid pinhole for CAMERA_ID {camera_id}. "
            "Export an undistorted COLMAP dataset with matching photographs."
        )
    for _ in range(18):
        trial = (lower + upper) * 0.5
        if fits(trial):
            upper = trial
        else:
            lower = trial
    result = scaled.copy()
    result[:2] *= upper * 1.0001
    return result


def prepare_lens(camera: Camera, size: tuple[int, int]) -> Lens:
    """Only pixel coordinates change. The image, marks and pinhole use the same scales."""
    base, distortion, fisheye = _parameters(camera)
    scale = np.array(size) / [camera.width, camera.height]
    scaled = base * np.tile(scale, 2)
    final = scaled.copy()
    if len(distortion):
        final = _rectified_lens(scaled, distortion, fisheye, size, camera.id)
    return Lens(camera, size, scale, scaled, final, distortion, fisheye)


def _decode(payload, original, size, jpeg, filename):
    """Decode JPEG blocks close to the training size without changing the sampling origin.

    A partial MCU at the image boundary can round up a decoder dimension. Only
    request an integer reduction when both axes divide exactly. The projection
    still uses the ratio of final size to the original calibration.
    """
    mode = cv.IMREAD_COLOR
    expected = original
    if jpeg:
        for divisor, flag in (
            (8, cv.IMREAD_REDUCED_COLOR_8),
            (4, cv.IMREAD_REDUCED_COLOR_4),
            (2, cv.IMREAD_REDUCED_COLOR_2),
        ):
            if all(
                axis % divisor == 0 and axis // divisor >= target
                for axis, target in zip(original, size, strict=True)
            ):
                expected = tuple(axis // divisor for axis in original)
                mode = flag
                break
    frame = cv.imdecode(np.frombuffer(payload, "u1"), mode | cv.IMREAD_IGNORE_ORIENTATION)
    if frame is None or frame.shape[:2] != expected[::-1]:
        raise ValueError(f"Could not decode the calibrated pixels for {filename}.")
    if size != expected:
        frame = cv.resize(frame, size, interpolation=cv.INTER_AREA)
    return frame


def stage_images(photos: list[Path], lenses: list[Lens], folder: Path, progress, check):
    """Stage bounded batches in model order. Never allow an external name to choose a destination."""
    folder.mkdir(exist_ok=False, parents=True)
    by_id = {lens.source.id: lens for lens in lenses}
    largest = max(camera.source.width * camera.source.height for camera in lenses)
    workers = max(1, min(5, 110_000_000 // largest))

    # A typical single-camera sequence reuses its maps for every image.
    # Bound storage even on scans that calibrated a new lens for every exposure.
    @lru_cache(maxsize=2)
    def maps(camera_id):
        return by_id[camera_id].maps()

    def convert(index):
        photo, lens = photos[index], lenses[index]
        original = (lens.source.width, lens.source.height)
        with Photo.open(photo) as source:
            if source.size != original:
                raise ValueError(f"Photo dimensions changed during import for {photo.name}.")
            copy = (
                lens.size == original
                and not lens.corrected
                and source.format in ("JPEG", "PNG")
                and source.mode == "RGB"
                and source.getexif().get(274, 1) == 1
            )
            extension = ".png" if source.format == "PNG" else ".jpg"
            jpeg = source.format == "JPEG"
        payload = photo.read_bytes()
        frame = _decode(payload, original, lens.size, jpeg, photo.name)
        if not copy:
            if lens.corrected:
                frame = cv.remap(
                    frame, *maps(lens.source.id), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
                )
            extension = ".jpg"
            ok, encoded = cv.imencode(
                extension,
                frame,
                [
                    cv.IMWRITE_JPEG_QUALITY,
                    97,
                    cv.IMWRITE_JPEG_SAMPLING_FACTOR,
                    cv.IMWRITE_JPEG_SAMPLING_FACTOR_444,
                ],
            )
            if not ok:
                raise ValueError(f"Could not stage {photo.name}.")
            payload = encoded.tobytes()

        name = f"view_{index:06d}{extension}"
        with (folder / name).open("xb") as out:
            out.write(payload)
        return name, hashlib.sha256(payload).hexdigest()

    names, hashes = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(photos), workers):
            check()
            end = min(start + workers, len(photos))
            for name, digest in pool.map(convert, range(start, end)):
                names.append(name)
                hashes.append(digest)
            progress(
                end, len(photos), f"Preparing calibrated images   ·   {end:,} of {len(photos):,}"
            )
    return names, hashes
