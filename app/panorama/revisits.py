"""Connect independent visits to the same place without assuming a return time.

The angular solution gives approximate orientations. Reproject a sparse set of
training frames into a common upright strip, then compare the appearance at
*existing* tracked landmarks. A high image correlation only nominates a pair.
Two-way descriptor agreement, a robust 3D similarity and angular spread must
all agree before the pair can pull on the camera path.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from solver.warp_align import join
from solver.warp_align.support import norm, unit

from .projection import FACE_ROT, RADIAN_PIXELS, sphere_rays
from .tracks import Bank

WIDTH = 1152
HEIGHT = 256
BORDER = 40


@dataclass
class Anchor:
    index: int
    thumbnail: np.ndarray
    landmarks: np.ndarray
    bearings: np.ndarray
    features: np.ndarray | None


def _strip(scene, names, rig, t, rotation, world):
    """Bring the six faces into one frame. Sample the central latitude band only."""
    ray = world @ rotation.T.astype("f4")
    k = np.argmax(ray @ FACE_ROT[:, 2].T.astype("f4"), axis=2)
    tiles = []
    uv = np.empty((*k.shape, 2), "f4")
    for face, relative in enumerate(FACE_ROT):
        target = k == face
        if not target.any():
            continue
        q = ray[target] @ relative.T.astype("f4")
        path = scene / "input/images" / names[t * 6 + face]
        im = cv.imdecode(np.frombuffer(path.read_bytes(), "u1"), cv.IMREAD_GRAYSCALE)
        offset = np.array([0, len(tiles) * rig.side], "f4")
        uv[target] = q[:, :2] / q[:, 2:] * rig.focal + rig.side * 0.5 - 0.5 + offset
        tiles.append(im)
    return cv.remap(np.vstack(tiles), uv, None, cv.INTER_LINEAR)


def _anchors(scene, names, rig, bank, c, r, errors, spread, stride):
    valid = (errors < 3.0) & (spread[bank.track] > 0.04)
    rows = np.flatnonzero(valid)
    grouped = np.split(
        rows[np.argsort(bank.time[rows], kind="stable")],
        np.bincount(bank.time[rows], minlength=len(c)).cumsum()[:-1],
    )
    world = sphere_rays(WIDTH, WIDTH // 2)[(WIDTH // 2 - HEIGHT) // 2 : (WIDTH // 2 + HEIGHT) // 2]

    def make(t):
        im = _strip(scene, names, rig, t, r[t], world)
        # A low-resolution retrieval descriptor cannot by itself establish a revisit.
        thumbnail = cv.resize(im, (36, 8), interpolation=cv.INTER_AREA).astype("f4")
        thumbnail -= np.mean(thumbnail)
        thumbnail /= np.maximum(1.0, np.linalg.norm(thumbnail))
        ix = grouped[t]
        direction = bank.rays[ix] @ r[t]
        x = (
            (np.arctan2(direction[:, 0], direction[:, 2]) / (2 * np.pi) + 0.5) * WIDTH
            + BORDER
            - 0.5
        )
        y = np.arcsin(direction[:, 1].clip(-1, 1)) * WIDTH / (2 * np.pi) + HEIGHT * 0.5 - 0.5
        use = np.flatnonzero((y > 20) & (y < HEIGHT - 20))
        if len(use) > 800:
            use = np.sort(np.random.default_rng(t).choice(use, 800, replace=False))
        descriptors = None
        if len(use) >= 20:
            wrapped = cv.copyMakeBorder(im, 0, 0, BORDER, BORDER, cv.BORDER_WRAP)
            kp = [cv.KeyPoint(float(x[i]), float(y[i]), 4.0, 0.0) for i in use]
            _, desc = cv.SIFT_create().compute(wrapped, kp)
            descriptors = np.sqrt(desc / np.maximum(1.0, desc.sum(1)[:, None]))
        return Anchor(t, thumbnail.ravel(), bank.track[ix[use]], direction[use], descriptors)

    with ThreadPoolExecutor(4) as workers:
        indices = sorted(set(range(0, len(c), stride)) | {len(c) - 1})
        return list(workers.map(make, indices))


def candidates(anchors):
    """Rank visually similar, temporally distant pairs. Suppress adjacent duplicates."""
    images = np.stack([a.thumbnail for a in anchors])
    times = np.array([a.index for a in anchors])
    similarity = images @ images.T
    similarity[np.abs(times[:, None] - times) < 22] = -1.0
    proposals = set()
    for i, row in enumerate(similarity):
        for j in np.argsort(-row)[:3]:
            if row[j] > 0.56:
                proposals.add(tuple(sorted((i, int(j)))))
    ordered = sorted(proposals, key=lambda pair: (-similarity[pair], pair))
    found = []
    for i, j in ordered:
        if any(abs(u - i) + abs(v - j) < 3 for u, v in found):
            continue
        found.append((i, j))
        if len(found) >= len(anchors):
            break
    return found


def _correspondence(a, b):
    if a.features is None or b.features is None:
        return None
    matcher = cv.BFMatcher(cv.NORM_L2)
    forward = matcher.knnMatch(a.features, b.features, k=2)
    reverse = matcher.knnMatch(b.features, a.features, k=2)
    mutual = [
        (m.queryIdx, m.trainIdx)
        for m, n in forward
        if m.distance < 0.80 * n.distance
        and reverse[m.trainIdx][0].trainIdx == m.queryIdx
        and reverse[m.trainIdx][0].distance < 0.86 * reverse[m.trainIdx][1].distance
    ]
    if len(mutual) < 14:
        return None
    i, j = np.array(mutual).T
    use = (a.landmarks[i] != b.landmarks[j]) & (
        np.sum(a.bearings[i] * b.bearings[j], axis=1) > 0.70
    )
    return i[use], j[use]


def confirm(a, b, c, xyz):
    """Test candidate similarities with forward and reverse bearing residuals."""
    match = _correspondence(a, b)
    if match is None or len(match[0]) < 14:
        return
    i, j = match
    left, right = a.landmarks[i], b.landmarks[j]
    x, y = xyz[left], xyz[right]
    ray_a, ray_b = a.bearings[i], b.bearings[j]
    da = np.maximum(norm(x - c[a.index]), 1e-6)
    db = np.maximum(norm(y - c[b.index]), 1e-6)
    rng = np.random.default_rng(4096 * a.index + b.index)
    samples = np.argsort(rng.random((100, len(x))), axis=1)[:, :3]
    rotations, scales, translations, _, _ = join.fit(
        x[samples], y[samples], np.ones_like(samples, dtype=float)
    )
    mapped = (y @ rotations.transpose(0, 2, 1)) * scales[:, None, None] + translations[:, None]
    distance = norm(mapped - x) / da
    scores = (1 / (1 + (distance / 0.045) ** 2)).sum(1)
    q, s, t = (v[np.argmax(scores)] for v in (rotations, scales, translations))
    for cutoff in (0.10, 0.055, 0.03, 0.015):
        err = norm(y @ q.T * s + t - x) / da
        weights = 1.0 / (1.0 + (err / cutoff) ** 2)
        q, s, t, mid_a, mid_b = join.fit(x, y, weights / np.maximum(0.1, da) ** 2)
    if not 0.45 < s < 2.2 or np.linalg.norm(Rotation.from_matrix(q).as_rotvec()) > 0.42:
        return
    angular_a = norm(unit(y @ q.T * s + t - c[a.index]) - ray_a)
    angular_b = norm(unit((x - t) @ q / s - c[b.index]) - ray_b)
    use = (
        (angular_a < 0.018)
        & (angular_b < 0.018)
        & (norm(y @ q.T * s + t - x) < 0.06 * np.minimum(da, db * s))
    )
    number = int(np.sum(use))
    if number < 13 or number < 0.34 * len(x):
        return
    if norm(np.mean(ray_a[use], axis=0)) > 0.85:
        return
    return dict(
        i=a.index,
        j=b.index,
        Q=q,
        s=s,
        t=t,
        a=mid_a,
        b=mid_b,
        weight=float(min(number / 20.0, 4.0)),
        npts=number,
        pairs=np.stack([left[use], right[use]], axis=1),
        median_angle=float(np.median(angular_a[use]) * RADIAN_PIXELS),
    )


def discover(scene, names, rig, bank, centers, rotations, points, errors, spread):
    anchors = _anchors(scene, names, rig, bank, centers, rotations, errors, spread, 4)
    proposals = candidates(anchors)
    with ThreadPoolExecutor(4) as workers:

        def one(pair):
            i, j = pair
            return confirm(anchors[i], anchors[j], centers, points)

        links = [link for link in workers.map(one, proposals) if link is not None]
    return links, len(proposals)


def _merge(bank, links):
    """Connect observations without giving any landmark two rows at the same time."""
    lengths = np.bincount(bank.track)
    starts = bank.time[lengths.cumsum() - lengths]
    parent = np.arange(len(lengths))
    used = {}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return int(k)

    def visits(k):
        if k not in used:
            # The original per-face flow tracks are consecutive. Once joined,
            # a compact bit set describes even disconnected time intervals.
            used[k] = ((1 << int(lengths[k])) - 1) << int(starts[k])
        return used[k]

    joins = 0
    for link in sorted(links, key=lambda e: -e["npts"]):
        for left, right in link["pairs"]:
            a, b = root(int(left)), root(int(right))
            if a == b or visits(a) & visits(b):
                continue
            used[a] |= used[b]
            parent[b] = a
            joins += 1
    if not joins:
        return bank, 0
    while not np.array_equal(parent, parent[parent]):
        parent = parent[parent]
    keys = np.cumsum(parent == np.arange(len(parent))) - 1
    ids = keys[parent[bank.track]].astype("i4")
    order = np.lexsort((bank.time, ids))
    return Bank(
        ids[order], bank.time[order], bank.xy[order], bank.face[order], bank.rays[order]
    ), joins


def _distribute(centers, links):
    """Spread corrections over the path, preserving adjacent motion in local units."""
    n = len(centers)
    identity = np.tile(np.eye(3), (n, 1, 1)), np.ones(n), np.zeros((n, 3))
    # A common midpoint penalizes change to the local baseline. It does not
    # pin the camera to the origin, or force two visits to occupy one eye.
    midpoints = (centers[:-1] + centers[1:]) * 0.5
    chain = [
        dict(i=k, j=k + 1, Q=np.eye(3), s=1.0, a=mid, b=mid, weight=4.0)
        for k, mid in enumerate(midpoints)
    ]
    correction, _, energy = join.synchronize(identity, chain + links, 0)
    return correction, energy[n - 1 :]


def close_loops(scene, names, rig, bank, c, r):
    """Correct well-supported loops and jointly adjust the longer feature tracks."""
    from .adjust import refine, select_support, triangulate

    xyz, errors, spread = triangulate(bank.track, bank.time, bank.rays, c, r, [8.0, 4.0, 2.0, 1.0])
    links, count = discover(scene, names, rig, bank, c, r, xyz, errors, spread)
    stats = dict(nominated=count, verified=len(links), applied=0, joined=0)
    if len(links) < 2:
        return bank, c, r, stats
    changes, energy = _distribute(c, links)
    clean = [edge for edge, e in zip(links, energy, strict=True) if e <= 3.0]
    if len(clean) < 2:
        return bank, c, r, stats
    if len(clean) != len(links):
        changes, energy = _distribute(c, clean)
    q, scales, t = changes
    initial = (q @ c[:, :, None])[:, :, 0] * scales[:, None] + t
    rotation = r @ q.transpose(0, 2, 1)
    if not np.isfinite(initial).all() or np.max(np.abs(np.diff(np.log(scales)))) > 0.08:
        stats["reason"] = "Inconsistent loop scale"
        return bank, c, r, stats
    merged, joined = _merge(bank, clean)
    if joined < 24:
        return bank, c, r, stats
    trial = initial
    for cut, schedule in [(12.0, [6.0, 4.0, 2.7, 1.8, 1.3]), (4.0, [1.2, 0.9, 0.8, 0.7, 0.65])]:
        x, e, spread = triangulate(
            merged.track, merged.time, merged.rays, trial, rotation, [9, 5, 3, 2, 1.5]
        )
        support = select_support(
            merged.track, merged.time, merged.rays, x, e, spread, cut, max(12000, 112 * len(c))
        )
        trial, rotation, log = refine(trial, rotation, support, schedule)
    # A loop is optional. Keep the previously connected solution if it trades
    # continuity or widespread local agreement for a small set of links.
    _, post, _ = triangulate(
        bank.track, bank.time, bank.rays, trial, rotation, [8.0, 4.0, 2.0, 1.0]
    )
    before = np.bincount(bank.time[errors < 4.0], minlength=len(c))
    after = np.bincount(bank.time[post < 4.0], minlength=len(c))
    ratio = norm(np.diff(trial, axis=0)) / np.maximum(norm(np.diff(c, axis=0)), 1e-8)
    if (
        after.sum() < 0.95 * before.sum()
        or (after < 0.65 * before).any()
        or np.ptp(np.percentile(ratio, [1, 99])) > 1.0
    ):
        stats["reason"] = "Loop constraints lost local support"
        return bank, c, r, stats
    origin = np.mean(trial, axis=0)
    world = rotation[0].copy()
    trial = (trial - origin) @ world.T / np.median(norm(trial - origin))
    rotation = rotation @ world.T
    stats.update(
        applied=len(clean),
        joined=joined,
        log=log,
        local_supported=[int(before.sum()), int(after.sum())],
        links=[dict(a=k["i"], b=k["j"], matches=k["npts"], scale=k["s"]) for k in clean],
    )
    return merged, trial, rotation, stats
