"""Find a person and support near the bottom of a level 360° capture.

Work in a small azimuthal disk centered on the downward pole. The operator
can pass across the panorama seam or through a cube corner without splitting
into unrelated detections. Geometry, seed colors and both trainer scales
consume projections of the same disk. No colors are painted into the photos.
"""

from __future__ import annotations

import hashlib
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from .projection import FACE_ROT, FOV, axis, perspective_rays, sample_map, wrap_poles

WEIGHTS = Path(__file__).with_name("human_segmentation_pphumanseg_2023mar.onnx")
SHA = "552d8a984054e59b5d773d24b9b12022b22046ceb2bbc4c9aaeaceb36a9ddf24"
CROP = 192
PITCH = 44.0
FIELD = 105.0
EDGE = 416
CENTER = EDGE * 0.5 - 0.5
SCALE = EDGE / 312.0  # pixels per degree measured from straight down
THUMB = (768, 384)


def disk_rays():
    """Azimuthal equidistant projection. Up in the disk points to the panorama front."""
    y, x = np.mgrid[:EDGE, :EDGE].astype("f4") - CENTER
    r = np.hypot(x, y)
    a = np.deg2rad(r / SCALE)
    z = np.sin(a) / r
    return np.stack((x * z, np.cos(a), -y * z), axis=2), r / SCALE


def disk_map(rays):
    """Map unit directions into the operator disk, safe at both poles."""
    x, down, z = np.moveaxis(rays, -1, 0)
    dist = np.hypot(x, z)
    radial = np.degrees(np.arctan2(dist, down))
    k = radial * SCALE / np.maximum(dist, 1.0e-7)
    u = np.where(radial > 155.0, -1, CENTER + x * k)
    v = np.where(radial > 155.0, -1, CENTER - z * k)
    return cv.convertMaps(u.astype("f4"), v.astype("f4"), cv.CV_16SC2, nninterpolation=True)


def face_maps(side):
    local = perspective_rays(side, side, FOV)
    return [disk_map(local @ r.astype("f4")) for r in FACE_ROT]


def project(mask, mapping):
    return cv.remap(mask, *mapping, cv.INTER_NEAREST)


def kernel(radius):
    n = 2 * int(round(radius * SCALE)) + 1
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (n, n))


def bottom_matte(frames):
    """Measure a constant, near-black strip already supplied by some camera exports.

    Require it to be nearly flat across the full longitude and across time.
    A naturally dark area in just one picture must not become a mask.
    """
    sample = np.array(
        [
            cv.cvtColor(f, cv.COLOR_BGR2GRAY)[::-1][: THUMB[1] // 3]
            for f in frames[:: max(1, len(frames) // 17)]
        ]
    )
    flat = (sample.mean(2) < 30) & (sample.std(2) < 1.8)
    intervals = np.cumprod(flat.mean(0) > 0.92).sum()
    return float((intervals + 2) * 180 / THUMB[1]) if intervals >= 6 else 0.0


class Detector:
    """Run the local OpenCV Zoo PP-HumanSeg network on level perspective inputs."""

    def __init__(self):
        if not WEIGHTS.is_file() or hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA:
            raise ValueError(
                "Missing or changed operator segmentation weights. Restore Warp's model files."
            )
        self.workers = threading.local()
        disk, self.radius = disk_rays()
        self.directions = disk
        self.lookup = sample_map(disk, *THUMB)
        crops = perspective_rays(CROP, CROP, FIELD)
        self.crops = crops
        self.views = []
        focal = CROP * 0.5 / math.tan(math.radians(FIELD / 2))
        support = np.zeros(self.radius.shape, "f4")
        for yaw in range(0, 360, 60):
            rotation = axis(yaw, PITCH).astype("f4")
            take = sample_map(crops @ rotation, *THUMB)
            rays = disk @ rotation.T
            uv = rays[:, :, :2] / np.maximum(rays[:, :, 2:], 1.0e-6) * focal + CROP * 0.5 - 0.5
            edge = np.min(np.minimum(uv, CROP - 1 - uv), axis=-1)
            weight = np.clip(edge / 16.0, 0, 1) * np.maximum(rays[:, :, 2], 0) ** 2
            uv[weight == 0] = -1
            back = cv.convertMaps(uv.astype("f4"), None, cv.CV_16SC2)
            self.views.append((take, back, weight))
            support += weight
        self.normalizer = np.maximum(support, 0.12)

    def detect(self, frame):
        if not hasattr(self.workers, "net"):
            self.workers.net = cv.dnn.readNetFromONNX(str(WEIGHTS))
        net = self.workers.net
        source = wrap_poles(frame)
        total = np.zeros_like(self.radius)
        peaks = np.zeros_like(self.radius)
        for take, back, weight in self.views:
            view = cv.remap(source, *take, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)
            net.setInput(
                cv.dnn.blobFromImage(view, 1 / 127.5, (CROP, CROP), (127.5,) * 3, swapRB=True)
            )
            person = net.forward()[0, 1]
            score = cv.remap(person, *back, cv.INTER_LINEAR)
            total += score * weight
            np.maximum(peaks, score * (weight > 0.28), out=peaks)
        # An operator cut in half at a face boundary can be visible to one crop only.
        present = (total / self.normalizer > 0.38) | (
            (peaks > 0.90) & (total / self.normalizer > 0.16)
        )
        # If a nearby person reaches the horizon, check the upper silhouette
        # through a single additional upright lens centered on that person.
        # A low-mounted stick can put the operator's head above all six crops.
        if np.count_nonzero(present & (self.radius > 81)) > 24:
            body = self.attached(present.astype("u1"), 0)
            if not body.any():
                # A nearby silhouette above the mount can seed this *search*.
                # It still needs an attached detection in a neighboring frame.
                body = self.attached(present.astype("u1"), 0, nearby=True)
            rim = body.astype(bool) & (self.radius > 74)
            if rim.sum() > 22:
                v = self.directions[rim].mean(axis=0)
                if math.hypot(v[0], v[2]) > 0.4:
                    yaw = math.degrees(math.atan2(v[0], v[2]))
                    rotation = axis(yaw, -10.0).astype("f4")
                    take = sample_map(self.crops @ rotation, *THUMB)
                    view = cv.remap(source, *take, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)
                    net.setInput(
                        cv.dnn.blobFromImage(
                            view, 1 / 127.5, (CROP, CROP), (127.5,) * 3, swapRB=True
                        )
                    )
                    score = net.forward()[0, 1]
                    q = self.directions @ rotation.T
                    xy = (
                        q[:, :, :2]
                        / np.maximum(q[:, :, 2:], 1.0e-6)
                        * (CROP * 0.5 / math.tan(math.radians(FIELD / 2)))
                        + CROP * 0.5
                        - 0.5
                    )
                    outer = (self.radius > 63) & (self.radius < 150) & (q[:, :, 2] > 0.62)
                    xy[~outer] = -1
                    top = cv.remap(score, xy.astype("f4"), None, cv.INTER_LINEAR) > 0.48
                    # Keep only the upper component connected to the original person.
                    _, labels = cv.connectedComponents(np.uint8(top))
                    valid = np.unique(labels[rim])
                    present |= np.isin(labels, valid[valid > 0])
        return np.uint8(present)

    def attached(self, mask, base, *, nearby=False):
        """Retain only components near the support axis, with a bounded angular area."""
        mask = mask.copy()
        mask[(self.radius < base) | (self.radius > 150)] = 0
        closed = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel(2.5))
        count, labels, stats, _ = cv.connectedComponentsWithStats(closed)
        out = np.zeros_like(mask)
        for j in range(1, count):
            size = stats[j, cv.CC_STAT_AREA]
            if not 90 <= size <= 12500:
                continue
            region = labels == j
            distance = self.radius[region]
            if distance.min() > max(30.0, base + 6.0):
                if not nearby or distance.min() > 54 or size < 950 or np.ptp(distance) < 42:
                    continue
            # When a stick is lowered, the upper silhouette can be well above
            # the horizon. Keep it only if the same component extends down to
            # the mount with substantial support, then require temporal agreement.
            if np.median(distance) > 80.0 and (
                np.ptp(distance) < 60.0
                or np.count_nonzero(distance < (65.0 if nearby else 47.0)) < 60
            ):
                continue
            out[region] = 1
        return out

    def persistent_mount(self, frames, base):
        """Recover dark parts of a fixed mount that join a pre-existing matte.

        These clips can show just a sliver of a lens housing or a head. Require
        attachment to the matte and repeated occupancy in the camera frame.
        """
        if not base:
            return np.zeros(self.radius.shape, "u1")
        samples = []
        for picture in frames[:: max(1, len(frames) // 24)]:
            gray = cv.cvtColor(picture, cv.COLOR_BGR2GRAY)
            disk = cv.remap(
                wrap_poles(gray), *self.lookup, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP
            )
            samples.append(disk < 43)
        stable = (np.mean(samples, axis=0) > 0.68) & (self.radius <= base + 23)
        count, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(stable))
        index = labels[int(CENTER), int(CENTER)]
        if index == 0:
            return np.zeros_like(labels, dtype="u1")
        return cv.dilate(np.uint8(labels == index), kernel(2.0))

    def support_edge(self, frame, body):
        """Find a narrow, near-radial object emerging from the operator.

        A pole usually contributes several almost parallel edges. Measure them on
        the polar disk so the panorama wrap and the nadir cannot break a line.
        Require both a second edge and agreement with the identified body.
        """
        y, x = np.nonzero(body)
        if len(x) < 180:
            return None
        delta = np.stack((x - CENTER, y - CENTER), axis=1)
        near = np.linalg.norm(delta, axis=1)
        mid = delta[(near > 35) & (near < 110)]
        if len(mid) < 100:
            return None
        towards = np.mean(mid, axis=0)
        if np.linalg.norm(towards) < 14:
            return None
        towards /= np.linalg.norm(towards)
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        disk = cv.remap(wrap_poles(gray), *self.lookup, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)
        lines = cv.createLineSegmentDetector().detect(disk)[0]
        if lines is None:
            return None
        lines = lines.reshape(-1, 2, 2) - CENTER
        starts, ends = lines.transpose(1, 0, 2)
        length = np.linalg.norm(ends - starts, axis=1)
        d = (ends - starts) / np.maximum(length[:, None], 1e-5)
        d *= np.sign((d * starts).sum(1) + (d * ends).sum(1))[:, None]
        n = np.stack((-d[:, 1], d[:, 0]), axis=1)
        offset = (starts * n).sum(1)
        projection = (lines * d[:, None]).sum(2)
        lo, hi = projection.min(1), projection.max(1)
        align = d @ towards
        use = (
            (length > 16)
            & (lo < 65)
            & (hi > 42)
            & (lo > -15)
            & (np.abs(offset) < 29)
            & (align > 0.58)
        )
        d, n, lo, hi, length, offset, align = [
            a[use] for a in (d, n, lo, hi, length, offset, align)
        ]
        if not len(d):
            return None
        # Compare lines at a shared radius so a slight taper is permitted.
        ref = d * 60 + n * offset[:, None]
        separation = ref @ n.T - offset[None, :]
        parallel = (d @ d.T) > 0.960
        close = (np.abs(separation) < 21) & parallel
        support = close @ length
        score = (
            (support + 0.6 * length) * np.clip(align, 0, 1) ** 2 / (1 + np.maximum(0, lo - 32) / 18)
        )
        j = int(np.argmax(score))
        if support[j] < 47 or (score[j] < 50 and support[j] < 75):
            return None
        chosen = close[j]
        direction = np.average(d[chosen], axis=0, weights=length[chosen])
        direction /= np.linalg.norm(direction)
        normal = np.array([-direction[1], direction[0]])
        offsets = ref[chosen] @ normal
        center = (np.max(offsets) + np.min(offsets)) * 0.5 * normal
        # Estimate the extent from the contiguous tube and the hand, allowing
        # for a short gap where the pole has the same color as the background.
        side = np.abs((delta - center) @ normal)
        reach = (delta - center) @ direction
        end = max(hi[chosen].max(), np.percentile(reach[side < 21], 98) if (side < 21).any() else 0)
        return center, direction, float(np.clip(end + 9, 52, 124)), float(score[j])

    def link_nearby(self, raw, possible):
        """Follow a camera dip using current picture evidence in both time directions.

        A person in the distance is never a starting point. During a brief grip
        change the pole can lift clear of the bottom. Recover only a large
        silhouette that overlaps the tracked subject in the adjacent image.
        No image inherits the previous mask itself.
        """
        for _ in range(6):
            changed = False
            updated = possible.copy()
            for i, original in enumerate(possible):
                if original.any():
                    continue
                previous = possible[max(0, i - 1) : i] + possible[i + 1 : i + 2]
                if not previous or not any(item.any() for item in previous):
                    continue
                proposal = self.attached(raw[i], 0, nearby=True)
                if not proposal.any():
                    continue
                guide = cv.dilate(np.maximum.reduce(previous), kernel(12))
                count, regions, stats, _ = cv.connectedComponentsWithStats(proposal)
                votes = np.bincount(regions[guide != 0], minlength=count)
                selected = votes > np.maximum(150, 0.36 * stats[:, cv.CC_STAT_AREA])
                selected[0] = False
                if selected.any():
                    updated[i] = selected[regions].astype("u1")
                    changed = True
            possible = updated
            if not changed:
                break
        return possible

    def finish(self, raw, base, mount, frames):
        """Check temporal support before growing a compact margin for hands and pole."""
        possible = [self.attached(item, base) for item in raw]
        if not base:
            possible = self.link_nearby(raw, possible)
        # A baked-in bottom matte tends to fool person models into following
        # dark floor edges. A fixed, attached mount is a stronger observation.
        fixed = base > 0 and np.any((self.radius > base + 5) & (mount != 0))
        edges = [
            self.support_edge(frame, body) if not fixed else None
            for frame, body in zip(frames, possible, strict=True)
        ]
        coverage = []
        output = []
        for i, current in enumerate(possible):
            near = possible[max(0, i - 1) : i] + possible[i + 1 : i + 2]
            if near:
                confirmed = cv.dilate(np.maximum.reduce(near), kernel(12))
                if fixed:
                    current = current & confirmed
                else:
                    # Vote on whole components. A rotating selfie stick can
                    # move a hand farther than its width in a single interval.
                    count, labels, stats, _ = cv.connectedComponentsWithStats(current)
                    votes = np.bincount(labels[confirmed > 0], minlength=count)
                    consistent = votes > np.maximum(24, stats[:, cv.CC_STAT_AREA] * 0.16)
                    consistent[0] = False
                    current = consistent[labels].astype("u1")
            if fixed:
                anchor = cv.dilate(np.uint8((mount > 0) & (self.radius > base + 4)), kernel(8))
                # Suppress unrelated blobs on the far side of a black matte.
                count, labels = cv.connectedComponents(current)
                ids = np.unique(labels[anchor > 0])
                current = np.uint8(np.isin(labels, ids[ids != 0]))
            body = cv.dilate(current, kernel(4.5))
            edge = edges[i]
            nearby = [item for item in edges[max(i - 2, 0) : i] + edges[i + 1 : i + 3] if item]
            if edge is None and 0 < i < len(edges) - 1 and edges[i - 1] and edges[i + 1]:
                a, b = edges[i - 1], edges[i + 1]
                if a[1] @ b[1] > 0.68:
                    d = a[1] + b[1]
                    edge = ((a[0] + b[0]) * 0.5, d / np.linalg.norm(d), (a[2] + b[2]) * 0.5, 0.0)
            if edge and any(e[1] @ edge[1] > 0.45 for e in nearby):
                origin, direction, length, _ = edge
                if length > 63:
                    # A cast shadow can have a convincing human silhouette.
                    # When the pole gives a stable heading, retain pavement on
                    # the opposite side of the camera for other views to see.
                    y, x = np.nonzero(body)
                    v = np.stack((x - CENTER, y - CENTER), axis=1)
                    behind = (v @ direction) < 0.32 * np.linalg.norm(v, axis=1) - 15
                    body[y[behind], x[behind]] = 0
                # A rotating arm normally changes heading faster than range.
                length = max(length, np.median([o[2] for o in nearby]))
                p = tuple(np.rint(CENTER + origin).astype(int))
                tip = tuple(np.rint(CENTER + origin + direction * length).astype(int))
                cv.line(body, p, tip, 1, 22)
                cv.circle(body, p, 14, 1, -1)
            # A stick often has weak color contrast. Bridge only the narrow gap
            # from a detected near-nadir body to the support axis.
            if current.any():
                y, x = np.nonzero(current)
                nearest = np.argmin(self.radius[y, x])
                if self.radius[y[nearest], x[nearest]] < 30:
                    cv.line(
                        body,
                        (int(CENTER), int(CENTER)),
                        (int(x[nearest]), int(y[nearest])),
                        1,
                        max(3, int(7 * SCALE)),
                    )
            body |= mount
            body[self.radius < base] = 1
            coverage.append(float(np.mean(body)))
            output.append(body)
        return output, coverage


def detect(frames, progress=None):
    detector = Detector()
    base = bottom_matte(frames)
    mount = detector.persistent_mount(frames, base)
    raw = []
    if base > 0 and np.any((detector.radius > base + 5) & (mount > 0)):
        if progress:
            progress(0, len(frames), "Checking the masked base of the 360° camera")
        # For a fixed, pre-matted rig, learn whether a stable silhouette already
        # explains the operator. A few moving shadows on the floor should not
        # trigger a new region. Fall back to the full scan for a visible body.
        probes = frames[:: max(1, len(frames) // 20)]
        outer = detector.radius > base + 19
        anchor = cv.dilate(np.uint8((mount > 0) & (detector.radius > base + 4)), kernel(8))
        excess = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for item in pool.map(detector.detect, probes):
                _, labels = cv.connectedComponents(detector.attached(item, base))
                ids = np.unique(labels[anchor > 0])
                region = np.isin(labels, ids[ids > 0])
                excess.append(np.sum(region & outer))
        if np.median(excess) < 80:
            mount = cv.dilate(mount, kernel(1.75))
            mount[detector.radius < base] = 1
            if progress:
                progress(len(frames), len(frames), "Excluding the fixed camera mount")
            return [mount] * len(frames), dict(
                matte_degrees=base,
                network=SHA,
                detected=len(frames),
                fixed_mount=True,
                probes=len(probes),
            )
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i, result in enumerate(pool.map(detector.detect, frames)):
            raw.append(result)
            if progress and (i % 10 == 0 or i == len(frames) - 1):
                progress(i + 1, len(frames), "Looking for the camera operator")
    masks, areas = detector.finish(raw, base, mount, frames)
    return masks, dict(matte_degrees=base, network=SHA, detected=sum(a > 0 for a in areas))
