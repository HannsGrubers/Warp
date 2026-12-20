"""Self-contained .warpedit files with bounded, non-executable records.

A small JSON header is followed by tightly packed little-endian arrays and
a SHA-256 checksum. No paths are followed on load. All layers, including
hidden and deleted rows, survive saving. In-memory undo history is local
to the open session. Export to PLY or SPLAT to flatten visible layers.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import asdict
from pathlib import Path

import numpy as np
from edit_model import (
    DELETED,
    ESTIMATED,
    HIDDEN,
    LOCKED,
    MAX_LAYERS,
    SELECTED,
    Document,
    Layer,
    State,
)
from edit_volume import Volume

from exports import file_tag, publish
from scene import Cameras, Scene, cloud_bounds, unit, viewer_geometry
from splat_io import _MAX_VERTICES, Cloud, _validate

MAGIC = b"WARPEDIT\x01"
MAX_HEADER = 2 * 1024 * 1024
MAX_CAMERAS = 100000


def save_document(scene, path, tag, view, views, up=None):
    """Write a complete snapshot, then atomically publish at the approved path."""
    path = Path(path).absolute()
    doc = scene.edits
    if path.suffix.lower() != ".warpedit" or doc is None or path.is_reserved() or ":" in path.name:
        raise ValueError("Choose a .warpedit file.")
    if path.resolve() in doc.sources and path.resolve() != doc.path:
        raise ValueError("Choose a new file to preserve the original scan.")
    state = doc.state
    if doc.preview.changed:
        raise ValueError("Apply or cancel the pending change before saving.")
    c = state.cloud
    _validate(c)
    track = scene.playback
    meta = dict(
        count=c.count,
        degree=int(c.degree),
        layers=[asdict(a) for a in state.layers],
        active=state.active,
        view=view,
        views=views,
        up=(scene.upright if up is None else up).tolist(),
        cameras=len(track) if track else 0,
        shape=list(track.shape) if track else None,
    )
    if state.region is not None:
        meta["volume"] = asdict(state.region)
    validate_header(meta)
    header = json.dumps(meta, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
    if len(header) > MAX_HEADER:
        raise ValueError("The saved views and layer names exceed the document header limit.")

    def write(temp):
        digest = hashlib.sha256()
        with temp.open("xb") as stream:

            def emit(data):
                digest.update(data)
                stream.write(data)

            emit(MAGIC + struct.pack("<I", len(header)) + header)
            for a in (c.centers, c.log_scales, c.rotations, c.logits, c.sh):
                emit(memoryview(np.ascontiguousarray(a, dtype="<f4")).cast("B"))
            emit(memoryview(np.ascontiguousarray(state.flags, dtype="u1")).cast("B"))
            emit(memoryview(np.ascontiguousarray(state.membership, dtype="<u2")).cast("B"))
            if track:
                pp = np.broadcast_to(track.principal, (len(track), 2))
                table = np.column_stack(
                    (track.centers, track.rotation.reshape(-1, 9), track.focal, pp)
                )
                emit(memoryview(np.ascontiguousarray(table, dtype="<f8")).cast("B"))
            stream.write(digest.digest())

    return publish(path, tag, write)


def validate_header(info):
    if not isinstance(info, dict):
        raise ValueError("Invalid edit document header.")
    count, degree, cams = info["count"], info["degree"], info["cameras"]
    if any(type(x) is not int for x in (count, degree, cams)) or not (
        1 <= count <= _MAX_VERTICES and 0 <= degree <= 3 and 0 <= cams <= MAX_CAMERAS
    ):
        raise ValueError("The document has invalid dimensions.")
    if cams:
        shape = info["shape"]
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or not all(type(x) is int and 0 < x < 1000000 for x in shape)
        ):
            raise ValueError("Invalid camera dimensions.")
    layers = info["layers"]
    if not isinstance(layers, list) or not (1 <= len(layers) <= MAX_LAYERS):
        raise ValueError("Invalid layer list.")
    for layer in layers:
        if (
            not isinstance(layer, dict)
            or not isinstance(layer["name"], str)
            or not 0 < len(layer["name"]) <= 100
            or any(type(layer[key]) is not bool for key in ("visible", "locked"))
        ):
            raise ValueError("Invalid layer.")
    if type(info["active"]) is not int or not 0 <= info["active"] < len(layers):
        raise ValueError("Invalid active layer.")
    up = np.asarray(info["up"], dtype="f8")
    if up.shape != (3,) or not 0.99 < np.linalg.norm(up) < 1.01:
        raise ValueError("Invalid scene vertical.")
    if not isinstance(info["views"], list) or len(info["views"]) > 256:
        raise ValueError("Invalid saved views.")
    return count, degree, cams


def load_document(path):
    """Load only known array types after checking exact on-disk length."""
    path = Path(path).resolve()
    original_tag = file_tag(path)
    try:
        with path.open("rb") as stream:
            start = stream.read(len(MAGIC) + 4)
            if not start.startswith(MAGIC) or len(start) != len(MAGIC) + 4:
                raise ValueError("Choose a supported Warp edit document.")
            length = struct.unpack("<I", start[-4:])[0]
            if length > MAX_HEADER:
                raise ValueError("The document header is too large.")
            header = stream.read(length)
            info = json.loads(header)
            n, degree, cams = validate_header(info)
            # 59 float32s per Gaussian, one flags byte and one uint16 layer.
            if path.stat().st_size != len(start) + length + n * (59 * 4 + 3) + cams * 16 * 8 + 32:
                raise ValueError("The edit document size is incorrect.")
            digest = hashlib.sha256(start + header)

            def take(shape, dtype="<f4"):
                a = np.empty(shape, dtype=dtype)
                buf = memoryview(a).cast("B")
                if stream.readinto(buf) != a.nbytes:
                    raise ValueError("The document is incomplete.")
                digest.update(buf)
                return a

            cloud = Cloud(
                take((n, 3)), take((n, 3)), take((n, 4)), take(n), take((n, 16, 3)), degree, path
            )
            flags = take(n, "u1")
            groups = take(n, "<u2")
            camera_rows = take((cams, 16), "<f8") if cams else None
            if stream.read(33) != digest.digest():
                raise ValueError("Edit checksum failed. Use an intact copy.")
        _validate(cloud)
        if (
            np.any(np.abs((cloud.rotations**2).sum(1) - 1) > 0.002)
            or np.max(np.abs(cloud.centers)) > 1e18
        ):
            raise ValueError("Invalid Gaussian rotation or position.")
        if np.any(
            flags & (255 - (DELETED | HIDDEN | LOCKED | SELECTED | ESTIMATED))
        ) or groups.max() >= len(info["layers"]):
            raise ValueError("Invalid layer membership or editing flags.")
        layers = tuple(Layer(**values) for values in info["layers"])
        # Pre-gizmo documents have no volume field and still open as usual.
        region = Volume.from_record(info["volume"]) if "volume" in info else None
        doc = Document(State(cloud, flags, groups, layers, info["active"], region=region), path)
        doc.disk_tag = original_tag
        cameras = None
        if cams:
            r = camera_rows[:, 3:12].reshape(-1, 3, 3)
            if (
                not np.isfinite(camera_rows).all()
                or (camera_rows[:, 12:14] <= 0).any()
                or np.max(abs(r @ r.transpose(0, 2, 1) - np.eye(3))) > 0.002
                or np.min(np.linalg.det(r)) < 0.998
            ):
                raise ValueError("Invalid camera rows in the document.")
            cameras = Cameras(
                camera_rows[:, :3],
                r,
                camera_rows[:, 12:14],
                camera_rows[:, 14:16],
                [f"Camera {i + 1}" for i in range(cams)],
                tuple(info["shape"]),
                None,
            )
        (center, radius, low, high), _ = cloud_bounds(cloud, doc.visible)
        meta = {"opening_view": info["view"], "saved_views": info["views"]}
        scene = Scene(
            path,
            path.stem,
            cloud,
            cameras,
            meta,
            center,
            radius,
            low,
            high,
            unit(info["up"]),
            viewer_geometry(cloud),
            edits=doc,
        )
        if cameras:
            scene.path_radius = float(
                np.percentile(
                    np.linalg.norm(cameras.centers - np.median(cameras.centers, 0), axis=1), 75
                )
            )
        return scene
    except (TypeError, KeyError, OverflowError, RecursionError, struct.error) as exc:
        raise ValueError("Invalid Warp edit document.") from exc
