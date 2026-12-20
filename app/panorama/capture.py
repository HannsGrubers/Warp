"""Decode requested presentation times and construct the six synchronized views."""

from __future__ import annotations

import hashlib
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from intake import _presentation_samples, probe_video
from solver.warp_align.support import write
from video_sampling import _decoded_samples

from . import masks, operator
from .heading import Heading
from .projection import FACES, FOV, Rig, perspective_rays, sample, sample_map, wrap_poles


def face_size(width: int, limit: int) -> int:
    """Keep near-native equator detail for 100° faces, honoring the training limit."""
    return min(1920, limit, max(320, 32 * round(0.30 * width / 32)))


def timeline(path: Path, start: float, end: float, count: int):
    meta = probe_video(path)
    if meta["width"] != 2 * meta["height"]:
        raise ValueError("Choose a stitched 2:1 equirectangular video for 360° mode.")
    if not 12 <= count <= 500:
        raise ValueError("Select 12–500 panorama positions.")
    if not (0 <= start < end <= meta["duration"] + 0.1):
        raise ValueError("Choose a time interval inside the video.")
    samples, mode = _presentation_samples(path, meta, start, end, count)
    if len(samples) != count:
        raise ValueError("The selected interval contains too few distinct video frames.")
    return meta, samples, mode


def stage(path, scene, selection, limit, hide, progress):
    """Projection and JPEG encoding share a bounded queue. Only thumbnails persist in RAM."""
    meta, samples, mode = selection
    n = len(samples)
    rig = Rig(face_size(meta["width"], limit))
    folder = scene / "input/images"
    folder.mkdir(parents=True, exist_ok=False)
    previews = scene / "panorama-previews"
    previews.mkdir()
    preview_map = sample_map(perspective_rays(192, 108, 92.0), *operator.THUMB)
    used = []
    fallback = []
    # Decode at native size unless the requested faces would throw most pixels away.
    width = min(meta["width"], max(1280, 4 * rig.side))
    size = width, width // 2
    mapping = rig.maps(*size)
    names = [rig.name(i, k) for i in range(n) for k in range(6)]
    pending = deque()
    heading = Heading()
    shifts = []
    hashes = []
    thumbs = []
    settings = [
        cv.IMWRITE_JPEG_QUALITY,
        97,
        cv.IMWRITE_JPEG_SAMPLING_FACTOR,
        cv.IMWRITE_JPEG_SAMPLING_FACTOR_444,
    ]

    def encode(i, k, frame):
        crop = sample(frame, mapping[k])
        ok, buf = cv.imencode(".jpg", crop, settings)
        if not ok:
            raise ValueError("Cannot encode a 360° training view.")
        with (folder / names[i * 6 + k]).open("xb") as stream:
            stream.write(buf)
        return hashlib.sha256(buf).hexdigest()

    started = time.perf_counter()
    with ThreadPoolExecutor(6) as pool:
        frames = _decoded_samples(path, meta, samples, mode, size, used, fallback)
        for i, (picture, target) in enumerate(frames):
            if target != samples[i]:
                raise ValueError("A panorama timestamp changed during decode.")
            thumb = cv.resize(picture, operator.THUMB, interpolation=cv.INTER_AREA)
            if hide:
                thumbs.append(thumb)
            ok, preview = cv.imencode(".jpg", sample(wrap_poles(thumb), preview_map))
            if not ok:
                raise ValueError("Could not create panorama preview.")
            (previews / f"position_{i:04d}.jpg").write_bytes(preview.tobytes())
            shift = heading.observe(thumb, width)
            shifts.append(shift * 360.0 / width)
            padded = wrap_poles(np.roll(picture, -shift, axis=1) if shift else picture)
            for k in range(6):
                if len(pending) >= 12:
                    hashes.append(pending.popleft().result())
                pending.append(pool.submit(encode, i, k, padded))
            if i % 5 == 0:
                progress(i + 1, n, "Projecting 360° video")
        hashes.extend(job.result() for job in pending)
    if len(hashes) != len(names):
        raise ValueError("Could not decode all requested panorama frames.")
    manifest = dict(names=names, hashes=hashes, shape=[rig.side, rig.side])
    captured = time.perf_counter()
    extra = {"enabled": False}
    if hide:
        disks, details = operator.detect(thumbs, progress)
        manifest["exclusions"] = masks.write(scene, disks, rig.side, shifts)
        ignored = np.array(manifest["exclusions"]["excluded"]) / (rig.side**2)
        extra = dict(
            enabled=True,
            **details,
            masked_pixels_fraction=float(ignored.mean()),
            views_with_exclusions=int((ignored > 0).sum()),
        )
    info = dict(
        positions=n,
        longitude_degrees=shifts,
        faces=FACES,
        field=FOV,
        side=rig.side,
        source_size=[meta["width"], meta["height"]],
        time_base=meta["time_base"],
        selection=mode,
        decoder=used,
        fallback=fallback,
        timestamps=[dict(tick=int(tick), seconds=float(seconds)) for tick, seconds in samples],
        operator=extra,
        extract_s=captured - started,
        operator_s=time.perf_counter() - captured,
    )
    write(scene / "images.json", manifest)
    write(scene / "panorama.json", info)
    return rig, manifest, info
