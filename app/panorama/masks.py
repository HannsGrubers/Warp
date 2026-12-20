"""Compact, hash-checked per-view exclusions shared by tracking and CUDA training."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np

from .operator import face_maps, project

FILENAME = "exclusions.bin"
FORMAT = "bitmask-little-v1"


def write(scene: Path, masks, side: int, shifts):
    """A one bit denotes an excluded sample. The last byte of each view is padded."""
    mappings = face_maps(side)
    counts = []
    digest = hashlib.sha256()
    with (scene / FILENAME).open("xb") as file:
        for disk, angle in zip(masks, shifts, strict=True):
            if angle:
                center = tuple((s - 1) * 0.5 for s in disk.shape[::-1])
                transform = cv.getRotationMatrix2D(center, angle, 1.0)
                disk = cv.warpAffine(disk, transform, disk.shape[::-1], flags=cv.INTER_NEAREST)
            for mapping in mappings:
                ignored = project(disk, mapping)
                bits = np.packbits(ignored, bitorder="little")
                digest.update(bits)
                file.write(bits)
                counts.append(int(ignored.sum()))
    return dict(format=FORMAT, sha256=digest.hexdigest(), excluded=counts)


def read(scene: Path, manifest):
    """Validate before decoding. A missing required mask must never disable masking."""
    path = scene / FILENAME
    record = manifest.get("exclusions")
    if record is None:
        if path.exists():
            raise ValueError("Unexpected exclusions without a corresponding mask record.")
        return None
    height, width = manifest["shape"]
    count = len(manifest["names"])
    stride = (height * width + 7) // 8
    if (
        record.get("format") != FORMAT
        or len(record.get("excluded", ())) != count
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != count * stride
    ):
        raise ValueError("The saved exclusion masks are missing or incomplete.")
    packed = np.fromfile(path, dtype=np.uint8).reshape(count, stride)
    if hashlib.sha256(packed).hexdigest() != record.get("sha256"):
        raise ValueError("A saved exclusion mask has changed since camera solving.")
    return packed


def unpack(bits, shape):
    return np.unpackbits(bits, count=shape[0] * shape[1], bitorder="little").reshape(shape)
