"""Read the three COLMAP sparse tables, in little-endian binary or UTF-8 text.

File IDs are keys, never indices. Only POINT2D_IDX is a zero-based offset into
an image's feature list. Preserve unmatched entries until both directions of
the observation graph have been checked. See https://colmap.github.io/format.html.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Model ID and number of doubles after WIDTH and HEIGHT. Unknown binary
# models cannot be skipped because the camera record has no size field.
MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
}
PARAMETERS = dict(MODELS.values())
NO_POINT = 2**64 - 1
MAX_ID = 2**31 - 1
MAX_VIEWS = 100_000
MAX_POINTS = 10_000_000
MAX_FEATURES = 40_000_000
MAX_LINE = 64 * 1024 * 1024
MAX_NAME = 32767
FEATURE = np.dtype([("xy", "<f8", 2), ("point", "<u8")])
POINT = np.dtype(
    [("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("error", "<f8"), ("count", "<u8")]
)
POINT_HEADER = struct.Struct("<Q3d3BdQ")
assert POINT.itemsize == POINT_HEADER.size == 51


@dataclass(frozen=True)
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: tuple[float, ...]


@dataclass(frozen=True)
class Image:
    id: int
    camera_id: int
    name: str
    quaternion: tuple[float, ...]
    translation: tuple[float, ...]
    count: int
    features: np.ndarray | None  # Omitted during the lightweight preview.


@dataclass(frozen=True)
class Points:
    rows: np.ndarray
    links: np.ndarray  # (IMAGE_ID, POINT2D_IDX) pairs, grouped in point-file order.


def _unsupported(model):
    raise ValueError(
        f"Unsupported COLMAP lens {model}. Export undistorted PINHOLE cameras "
        "and the corresponding undistorted images."
    )


def _read(stream, size):
    block = stream.read(size)
    if len(block) != size:
        raise ValueError(f"Truncated {Path(stream.name).name} near byte {stream.tell():,}.")
    return block


def _count(stream, limit, label):
    count = struct.unpack("<Q", _read(stream, 8))[0]
    if count > limit:
        raise ValueError(f"Too many {label} in {Path(stream.name).name} ({count:,}).")
    return count


def _finish(stream):
    if stream.read(1):
        raise ValueError(f"Unexpected trailing data in {Path(stream.name).name}.")


def _lines(path, keep_empty=False):
    """A blank second line in images.txt is meaningful, especially for RealityScan."""
    with path.open("r", encoding="utf-8-sig") as stream:
        number = 0
        while line := stream.readline(MAX_LINE + 1):
            number += 1
            if len(line) > MAX_LINE:
                raise ValueError(f"Excessively long record in {path.name} at line {number}.")
            line = line.strip()
            if not line.startswith("#") and (line or keep_empty):
                yield number, line


def _binary_cameras(path):
    with path.open("rb") as stream:
        for _ in range(_count(stream, MAX_VIEWS, "cameras")):
            key, code, width, height = struct.unpack("<IiQQ", _read(stream, 24))
            if code not in MODELS:
                _unsupported(f"ID {code}")
            model, size = MODELS[code]
            params = struct.unpack(f"<{size}d", _read(stream, 8 * size))
            yield Camera(key, model, width, height, params)
        _finish(stream)


def _text_cameras(path):
    for number, line in _lines(path):
        try:
            key, model, width, height, *params = line.split()
            yield Camera(
                int(key), model.upper(), int(width), int(height), tuple(map(float, params))
            )
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"Malformed {path.name} line {number}.") from exc


def read_cameras(path: Path) -> dict[int, Camera]:
    entries = _binary_cameras(path) if path.suffix.lower() == ".bin" else _text_cameras(path)
    result = {}
    for camera in entries:
        if camera.model not in PARAMETERS:
            _unsupported(camera.model)
        if camera.id in result or not 0 <= camera.id <= MAX_ID:
            raise ValueError(f"Duplicate or invalid CAMERA_ID {camera.id}.")
        if min(camera.width, camera.height) <= 0 or max(camera.width, camera.height) > 32766:
            raise ValueError(f"Invalid image size on CAMERA_ID {camera.id}.")
        if camera.width * camera.height > 160_000_000:
            raise ValueError("Use a smaller calibrated image export (at most 160 megapixels).")
        if len(camera.params) != PARAMETERS[camera.model] or not all(
            map(math.isfinite, camera.params)
        ):
            raise ValueError(f"Invalid {camera.model} parameters on CAMERA_ID {camera.id}.")
        focal_count = (
            1 if camera.model.startswith("SIMPLE_") or camera.model.startswith("RADIAL") else 2
        )
        if min(camera.params[:focal_count]) <= 0:
            raise ValueError(f"Focal lengths must be positive on CAMERA_ID {camera.id}.")
        result[camera.id] = camera
        if len(result) > MAX_VIEWS:
            raise ValueError("Camera table is too large.")
    if not result:
        raise ValueError(f"No calibrated cameras in {path.name}.")
    return result


def _binary_name(stream):
    name = bytearray()
    while (value := _read(stream, 1)) != b"\0":
        name += value
        if len(name) > MAX_NAME:
            raise ValueError("Overlong image name in images.bin.")
    return name.decode("utf-8")


def _binary_images(path, preview):
    file_size = path.stat().st_size
    remaining = MAX_FEATURES
    with path.open("rb") as stream:
        for _ in range(_count(stream, MAX_VIEWS, "registered images")):
            pose = struct.unpack("<I7dI", _read(stream, 64))
            name = _binary_name(stream)
            count = _count(stream, min(remaining, 2_000_000), "feature rows")
            remaining -= count
            size = count * FEATURE.itemsize
            if size > file_size - stream.tell():
                raise ValueError(f"Truncated images.bin at {name}.")
            features = None
            if preview:
                stream.seek(size, 1)
            else:
                features = np.frombuffer(_read(stream, size), FEATURE)
            yield Image(pose[0], pose[-1], name, pose[1:5], pose[5:8], count, features)
        _finish(stream)


def _text_features(fields):
    """Parse IDs as integers, including values above the exact range of float64."""
    values = np.empty(len(fields) // 3, FEATURE)
    values["xy"][:, 0] = fields[::3]
    values["xy"][:, 1] = fields[1::3]
    values["point"] = [NO_POINT if key == "-1" else int(key) for key in fields[2::3]]
    return values


def _text_images(path, preview):
    lines = iter(_lines(path, keep_empty=True))
    pending = None
    remaining = MAX_FEATURES
    while True:
        item = pending or next(lines, None)
        pending = None
        if item is None:
            break
        number, line = item
        if not line:
            continue
        # Only split the numeric prefix. A legitimate photo path can contain spaces.
        header = line.split(maxsplit=9)
        if len(header) != 10:
            raise ValueError(f"Expected an image pose on {path.name} line {number}.")
        try:
            image_id, camera_id = int(header[0]), int(header[8])
            quaternion = tuple(map(float, header[1:5]))
            translation = tuple(map(float, header[5:8]))
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid camera pose on {path.name} line {number}.") from exc

        row = next(lines, (number + 1, ""))
        # Some pose-only exporters omit even the blank observation line.
        maybe_pose = row[1].split(maxsplit=9) if len(row[1]) < MAX_NAME + 512 else []
        if len(maybe_pose) == 10 and Path(maybe_pose[9]).suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".jfif",
            ".jpe",
            ".png",
            ".tif",
            ".tiff",
            ".bmp",
            ".webp",
        }:
            pending = row
            fields = []
        else:
            fields = row[1].split()
        count = len(fields) // 3
        if len(fields) % 3 or count > min(remaining, 2_000_000):
            raise ValueError(f"Invalid 2D observation list on {path.name} line {row[0]}.")
        remaining -= count
        try:
            features = None if preview else _text_features(fields)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid 2D observation on {path.name} line {row[0]}.") from exc
        yield Image(image_id, camera_id, header[9], quaternion, translation, count, features)


def read_images(path: Path, cameras: dict[int, Camera], *, preview=False) -> list[Image]:
    """Sort by numeric IMAGE_ID for a stable mapping across text and binary exports."""
    entries = (
        _binary_images(path, preview)
        if path.suffix.lower() == ".bin"
        else _text_images(path, preview)
    )
    images = {}
    for image in entries:
        if image.id in images or not 0 <= image.id <= MAX_ID:
            raise ValueError(f"Duplicate or invalid IMAGE_ID {image.id}.")
        if image.camera_id not in cameras:
            raise ValueError(f"{image.name} refers to absent CAMERA_ID {image.camera_id}.")
        magnitude = math.hypot(*image.quaternion)
        if not 0.99 <= magnitude <= 1.01 or not all(map(math.isfinite, image.translation)):
            raise ValueError(f"Invalid COLMAP quaternion or translation for {image.name}.")
        if not image.name or len(image.name) > MAX_NAME:
            raise ValueError(f"Missing or overlong photo path in {path.name}.")
        if image.features is not None and not np.isfinite(image.features["xy"]).all():
            raise ValueError(f"Non-finite image observations in {image.name}.")
        images[image.id] = image
        if len(images) > MAX_VIEWS:
            raise ValueError("Registered image table is too large.")
    if not images:
        raise ValueError("No registered images in the selected COLMAP model.")
    return sorted(images.values(), key=lambda image: image.id)


def has_points(path: Path | None) -> bool:
    """A missing or explicitly empty points table denotes a camera-only model."""
    if path is None:
        return False
    if path.suffix.lower() == ".txt":
        return next(_lines(path), None) is not None
    with path.open("rb") as stream:
        count = _count(stream, MAX_POINTS, "3D points")
        if not count:
            _finish(stream)
        return bool(count)


def _text_points(path):
    for number, line in _lines(path):
        fields = line.split()
        if len(fields) < 8 or len(fields) % 2 or len(fields) > 8 + 2 * MAX_VIEWS:
            raise ValueError(f"Invalid point or track on {path.name} line {number}.")
        try:
            count = (len(fields) - 8) // 2
            head = POINT_HEADER.pack(
                int(fields[0]),
                *map(float, fields[1:4]),
                *map(int, fields[4:7]),
                float(fields[7]),
                count,
            )
            links = struct.pack(f"<{2 * count}I", *map(int, fields[8:])) if count else b""
        except (ValueError, OverflowError, struct.error) as exc:
            raise ValueError(f"Invalid point fields on {path.name} line {number}.") from exc
        yield head, links


def _binary_points(path):
    with path.open("rb") as stream:
        count = _count(stream, MAX_POINTS, "3D points")
        if count * POINT.itemsize > path.stat().st_size - stream.tell():
            raise ValueError("Truncated points3D.bin.")
        for _ in range(count):
            header = _read(stream, POINT.itemsize)
            length = struct.unpack_from("<Q", header, POINT.itemsize - 8)[0]
            if length > MAX_VIEWS:
                raise ValueError("A 3D track exceeds the maximum number of registered views.")
            yield header, _read(stream, 8 * length)
        _finish(stream)


def read_points(path: Path, check=lambda: None) -> Points:
    """Collect packed, variable-length records without allocating one Python object per point."""
    entries = _binary_points(path) if path.suffix.lower() == ".bin" else _text_points(path)
    headers, links = bytearray(), bytearray()
    for index, (head, pairs) in enumerate(entries):
        if index % 8192 == 0:
            check()
        if index >= MAX_POINTS or len(links) + len(pairs) > MAX_FEATURES * 8:
            raise ValueError("Sparse model exceeds the point or observation budget.")
        headers.extend(head)
        links.extend(pairs)
    rows = np.frombuffer(headers, POINT)
    if not np.isfinite(rows["xyz"]).all() or not np.isfinite(rows["error"]).all():
        raise ValueError("Non-finite coordinates or error in points3D.")
    if np.any(rows["id"] == NO_POINT) or len(np.unique(rows["id"])) != len(rows):
        raise ValueError("Duplicate or reserved POINT3D_ID in points3D.")
    return Points(rows, np.frombuffer(links, "<u4").reshape(-1, 2))
