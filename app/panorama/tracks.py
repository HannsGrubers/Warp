"""Short calibrated tracks on the tangent images, grouped by landmark and time.

Coordinates in the tracker are integer-centered OpenCV pixels. The stored
measurements use the half-integer pixel centers of the pinhole exporter.
Every time index refers to a whole panorama, never to an individual face.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from . import masks
from .projection import FACES, Rig


@dataclass
class Bank:
    track: np.ndarray
    time: np.ndarray
    xy: np.ndarray
    face: np.ndarray
    rays: np.ndarray

    @property
    def view(self):
        return 6 * self.time + self.face

    @classmethod
    def build(cls, rig, track, stamp, xy, face):
        vectors = np.empty((len(track), 3), dtype=np.float64)
        for k in range(6):
            rows = face == k
            vectors[rows] = rig.unproject(xy[rows], k)
        return cls(track, stamp, xy, face, vectors)

    def write(self, path, names):
        path.parent.mkdir(exist_ok=True)
        np.savez(path, track=self.track, view=self.view, xy=self.xy, names=names)

    @classmethod
    def load(cls, rig, path):
        with np.load(path, allow_pickle=False) as file:
            view = file["view"]
            return cls.build(rig, file["track"], view // 6, file["xy"], view % 6)


def _corners(gray, occupied, available, valid, spacing):
    usable = valid.copy()
    for u, v in np.rint(occupied).astype(int):
        cv.circle(usable, (u, v), spacing, 0, -1)
    found = cv.goodFeaturesToTrack(gray, available, 0.003, spacing, mask=usable, blockSize=5)
    if found is None:
        return np.empty((0, 2), dtype="f4")
    return found[:, 0, :]


def _advance(left, right, pixels, valid):
    options = dict(
        winSize=(19, 19),
        maxLevel=3,
        criteria=(cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_COUNT, 17, 0.018),
        minEigThreshold=0.00007,
    )
    forward, ok, err = cv.calcOpticalFlowPyrLK(left, right, pixels, None, **options)
    back, alive, reverse = cv.calcOpticalFlowPyrLK(right, left, forward, None, **options)
    n = valid.shape[0]
    inside = (forward.min(1) > 11) & (forward.max(1) < n - 12)
    x, y = np.rint(np.where(inside[:, None], forward, 0)).astype(int).T
    keep = (
        inside
        & (valid[y, x] > 0)
        & (ok[:, 0] > 0)
        & (alive[:, 0] > 0)
        & (err[:, 0] < 22)
        & (reverse[:, 0] < 22)
        & (np.linalg.norm(pixels - back, axis=1) < 0.65)
    )
    return forward[keep], keep


def track_face(scene, rig, names, excluded, face):
    n = rig.side
    live = np.empty((0, 2), dtype="f4")
    keys = np.empty(0, dtype="i4")
    issued = 0
    stamps = []
    labels = []
    coords = []
    maximum = min(3200, max(900, n * n // 285))
    previous = None
    margin = np.zeros((n, n), "u1")
    margin[14:-14, 14:-14] = 255
    for t, filename in enumerate(names[face::6]):
        raw = (scene / "input/images" / filename).read_bytes()
        image = cv.imdecode(np.frombuffer(raw, "u1"), cv.IMREAD_GRAYSCALE)
        if image is None or image.shape != margin.shape:
            raise ValueError(f"Invalid training face {filename}")
        valid = margin
        if excluded is not None and np.any(excluded[6 * t + face]):
            # Guard the flow patch and color interpolation around moving foreground.
            blocked = masks.unpack(excluded[6 * t + face], image.shape)
            valid = margin.copy()
            valid[cv.dilate(blocked, np.ones((19, 19), "u1")) != 0] = 0
        if len(live):
            live, survived = _advance(previous, image, live, valid)
            keys = keys[survived]
        if len(live) < maximum * 0.88 or (len(live) < maximum and t % 5 == 0):
            add = _corners(image, live, maximum - len(live), valid, 7)
            live = np.concatenate((live, add))
            keys = np.r_[keys, np.arange(issued, issued + len(add), dtype="i4")]
            issued += len(add)
        stamps.append(np.full(len(live), t, dtype="i4"))
        labels.append(keys)
        coords.append(live + 0.5)
        previous = image

    ids = np.concatenate(labels)
    counts = np.bincount(ids)
    order = np.argsort(ids, kind="stable")
    rows = order[counts[ids[order]] >= 4]
    tracks = np.searchsorted(np.flatnonzero(counts >= 4), ids[rows]).astype("i4")
    return (
        tracks,
        np.concatenate(stamps)[rows],
        np.concatenate(coords)[rows],
        np.full(len(rows), face, "i4"),
    )


def track(scene, rig: Rig, manifest, progress):
    names = manifest["names"]
    excluded = masks.read(scene, manifest)
    groups = [None] * 6
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = {pool.submit(track_face, scene, rig, names, excluded, f): f for f in range(6)}
        for i, job in enumerate(as_completed(jobs)):
            groups[jobs[job]] = job.result()
            progress(i + 1, 6, "Tracking overlapping 360° views")
    offset = 0
    stats = {}
    for name, group in zip(FACES, groups, strict=True):
        ids = group[0]
        lengths = np.bincount(ids)
        ids += offset
        offset += len(lengths)
        stats[name] = dict(
            tracks=len(lengths), marks=len(ids), complete=int((lengths == len(names) // 6).sum())
        )
    if not offset:
        raise ValueError("No persistent features. Check motion, lighting and panorama stitching.")
    arrays = [np.concatenate(items) for items in zip(*groups, strict=True)]
    bank = Bank.build(rig, *arrays)
    stats = dict(tracks=offset, observations=len(bank.time), faces=stats)
    return bank, stats
