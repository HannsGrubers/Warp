"""Solve short sections of a moving spherical camera and remove their relative gauges.

The same feature IDs can hand the path from one room to another. A feature
need only survive a short window. All cameras are subsequently adjusted in
one joint angular system, including the cameras inside every overlap.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from solver.warp_align import angles, join, patches
from solver.warp_align.support import norm, unit

from .adjust import refine, select_support, triangulate
from .projection import RADIAN_PIXELS


def windows(first, last, count):
    """Retain the single-group shortcut when the scan really has long common tracks."""
    whole = np.count_nonzero((first == 0) & (last == count - 1))
    if count <= 80 and whole >= 96:
        return [(0, count)]
    result = []
    begin = 0
    while begin < count:
        end = min(begin + 16, count)
        while end > begin + 5 and np.count_nonzero((first <= begin) & (last >= end - 1)) < 96:
            end -= 1
        if np.count_nonzero((first <= begin) & (last >= end - 1)) < 24:
            raise ValueError(
                f"Lost 360° overlap near position {begin + 1}. Try more positions or shorten the interval."
            )
        result.append((begin, end))
        if end == count:
            break
        begin += max(1, (end - begin) // 2)
        begin = min(begin, count - 5)
    return result


def template(rays, extensive):
    """Fit landmark distances from angular chords. Bearings on the rear hemisphere are valid."""
    # Rapid changes in a tracked direction can indicate a sliding match.
    jerk = np.percentile(norm(np.diff(rays, n=2, axis=0)), 95, axis=0)
    valid = jerk <= np.percentile(jerk, 89)
    marks = angles.pick(rays[0], valid, min(56 if extensive else 44, int(valid.sum())))
    directions = rays[:, marks]
    visible = np.ones(directions.shape[:2], bool)
    edges = angles.links(directions, visible)
    # Relative rotation leaves all within-exposure chord lengths unchanged.
    # Do not turn a stationary panorama pan into an arbitrary translation.
    observed = edges[2]
    variation = np.percentile(np.ptp(observed, axis=0), 75)
    if not np.isfinite(variation) or variation < 0.0015:
        raise ValueError("No measurable parallax. Move the 360° camera through the scene.")
    guesses = [np.ones(len(marks))]
    if extensive:
        depth = angles.radial_mode(directions, visible)
        guesses.extend([1 / (1 + 0.18 * depth), 1 / (1 - 0.18 * depth)])
    trials = [angles.fit_template(directions, visible, edges, g, angles.SCALES) for g in guesses]
    _, points, centers, _ = min(trials, key=lambda item: item[0])
    rotations = patches.orientations(points, centers, directions, visible)
    error = norm(unit(points[None] - centers[:, None]) @ rotations.transpose(0, 2, 1) - directions)
    if not np.isfinite(error).all():
        raise ValueError("Cannot find a finite camera path in the panorama.")
    return centers, rotations, np.median(error, axis=1) * RADIAN_PIXELS


def local_grid(bank, offsets, first, last, begin, end):
    # The optical-flow bank is consecutive and sorted within ID. No test
    # pictures or empty face directions are ever synthesized to bridge a gap.
    complete = np.flatnonzero((first <= begin) & (last >= end - 1))
    index = (offsets[complete] + begin - first[complete])[:, None] + np.arange(end - begin)
    return bank.rays[index.T]


def block(bank, offsets, first, last, span):
    """Triangulate partial tracks as overlap witnesses in the local scale."""
    a, b = span
    grid = local_grid(bank, offsets, first, last, a, b)
    c, r, err = template(grid, False)
    ids = np.flatnonzero((np.minimum(last + 1, b) - np.maximum(first, a)) >= 4)
    begin = np.maximum(a - first[ids], 0)
    length = np.minimum(last[ids] + 1, b) - np.maximum(first[ids], a)
    track = np.repeat(np.arange(len(ids), dtype="i4"), length)
    order = np.arange(len(track)) + np.repeat(
        offsets[ids] + begin - (np.cumsum(length) - length), length
    )
    t = bank.time[order] - a
    rays = bank.rays[order]
    pts, errors, spread = triangulate(track, t, rays, c, r, [10.0, 5.0, 2.5])
    # Refine with more than the small set of directions used for initialization.
    support = select_support(track, t, rays, pts, errors, spread, 12.0, 720)
    c, r, history = refine(c, r, support, [6.0, 3.0, 1.8, 1.2])
    pts, errors, spread = triangulate(track, t, rays, c, r, [6.0, 2.5, 1.4])
    ok = errors < 4.0
    accepted = np.bincount(track[ok], minlength=len(ids))
    keep = (accepted >= np.maximum(3, 0.70 * length)) & (spread > 0.022) & (norm(pts) < 12.0)
    if keep.sum() < 24:
        raise ValueError(f"Weak parallax near panorama {a + 1}. Include sideways motion.")
    weight = (accepted[keep] / length[keep]) * np.minimum(1, spread[keep] * 5)
    final = history[-1]["error_px"]
    return dict(
        cam=np.arange(a, b),
        C=c,
        R=r,
        X=pts[keep],
        ids=ids[keep],
        quality=1 / (0.25 + final[0]),
        weight=weight,
        err=err,
        stats=dict(
            first=a,
            last=b - 1,
            complete=grid.shape[1],
            witnesses=int(keep.sum()),
            template_px=float(np.median(err)),
            local_px=final,
        ),
    )


def bridges(components, spans, first, last, count):
    """Suggest smaller groups across weak joins, bounded by the original time span.

    A camera may already occur in two disconnected groups. Merely sharing
    its index is insufficient. A new group must independently pass the same
    landmark and rotation checks as any original group.
    """
    old = set(spans)
    candidates = set()
    parts = sorted(components, key=lambda p: p["cameras"][0])
    for left, right in zip(parts, parts[1:]):
        boundary = int(right["cameras"][0])
        end = int(left["cameras"][-1]) + 1
        if boundary > end + 2:
            continue
        for center in (boundary - 2, boundary, boundary + 2, (boundary + end) // 2):
            for size in (6, 8, 10):
                a = max(0, min(count - size, center - size // 2))
                b = a + size
                if (a, b) in old or b > count:
                    continue
                if np.count_nonzero((first <= a) & (last >= b - 1)) >= 48:
                    candidates.add((a, b))
    # Bound the cost even for a damaged clip with many cuts.
    return sorted(candidates)[: min(32, 2 * len(spans))]


def connected(groups, count):
    """Never omit physical positions. Discard only redundant, isolated estimates."""
    links = join.edges(groups, count)
    components = join.connectivity(groups, links)
    if len(components) > 1 and len(components[0]["cameras"]) == count:
        groups = [groups[i] for i in components[0]["patches"]]
        links = join.edges(groups, count)
        components = join.connectivity(groups, links)
    return groups, links, components


def initialize(bank, count, progress):
    lengths = np.bincount(bank.track)
    offsets = lengths.cumsum() - lengths
    first = bank.time[offsets]
    last = bank.time[offsets + lengths - 1]
    if not np.array_equal(last - first + 1, lengths):
        raise ValueError(
            "Expected one contiguous observation per exposure in the local track bank."
        )
    spans = windows(first, last, count)
    stats = dict(whole=int(np.sum(lengths == count)), groups=[], links=[])
    if len(spans) == 1:
        rays = local_grid(bank, offsets, first, last, 0, count)
        c, r, err = template(rays, True)
        stats["groups"].append(
            dict(first=0, last=count - 1, complete=rays.shape[1], template_px=np.median(err))
        )
        return c, r, stats

    def solve(part):
        return block(bank, offsets, first, last, part)

    groups = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, group in enumerate(pool.map(solve, spans)):
            groups.append(group)
            progress(i + 1, len(spans), "Solving overlapping panorama groups")
    groups, links, components = connected(groups, count)
    stats["bridge_attempts"] = 0
    if len(components) > 1:
        retry = bridges(components, spans, first, last, count)
        stats["bridge_attempts"] = len(retry)

        def try_bridge(part):
            try:
                return solve(part)
            except (ValueError, np.linalg.LinAlgError):
                # A rejected optional bridge is never a substitute for geometry.
                return None

        with ThreadPoolExecutor(max_workers=3) as pool:
            for i, group in enumerate(pool.map(try_bridge, retry)):
                if group is not None:
                    groups.append(group)
                progress(i + 1, len(retry), "Checking weak 360° overlaps")
        groups, links, components = connected(groups, count)
    stats["groups"] = [g["stats"] for g in groups]
    if len(components) > 1:
        locations = [int(group["cameras"][0]) + 1 for group in components]
        raise ValueError(
            f"Disconnected 360° groups starting at positions {sorted(locations)}. Increase overlap."
        )
    base, root, _ = join.tree(groups, links)
    transforms, _, energy = join.synchronize(base, links, root)
    c, r, report = join.fuse(groups, transforms, count)
    if not np.isfinite(c).all() or not np.isfinite(r).all():
        raise ValueError("A 360° position could not be recovered. Increase overlap.")
    stats.update(
        scale_range=[transforms[1].min(), transforms[1].max()],
        links=[
            {key: link[key] for key in ("i", "j", "ncam", "npts", "inliers", "med", "s")}
            for link in links
        ],
        max_disagreement=max(v["disagreement"] for v in report),
        link_energy=np.percentile(energy, [50, 90, 100]),
    )
    return c, r, stats


def recover(bank, count, progress):
    start = time.perf_counter()
    centers, rotations, stats = initialize(bank, count, progress)
    stats["initial_s"] = time.perf_counter() - start
    # Every shared exposure is now one variable in one frame, not two
    # independently refined cameras whose paths merely touch at the seam.
    for label, cut, maximum, scales in (
        (
            "broad",
            16.0,
            max(4600, 48 * count),
            [12.0, 8.0, 6.0, 4.0, 3.0, 2.25, 1.75, 1.4, 1.25, 1.1],
        ),
        ("fine", 4.0, max(12000, 110 * count), [2.0, 1.5, 1.1, 0.9, 0.8, 0.7, 0.65, 0.65]),
    ):
        phase = time.perf_counter()
        progress(1 if label == "broad" else 2, 2, "Adjusting the complete camera path")
        pts, errors, spread = triangulate(
            bank.track, bank.time, bank.rays, centers, rotations, [12, 6, 3, 2, 1.5]
        )
        support = select_support(
            bank.track, bank.time, bank.rays, pts, errors, spread, cut, maximum
        )
        centers, rotations, log = refine(centers, rotations, support, scales)
        stats[label] = dict(
            seconds=time.perf_counter() - phase,
            tracks=len(support[0]),
            observations=len(support[1]),
            per_camera_min=np.bincount(support[2], minlength=count).min(),
            log=log,
        )
    centers -= np.mean(centers, axis=0)
    radius = float(np.median(norm(centers)))
    if not np.isfinite(radius) or radius < 1e-6:
        raise ValueError(
            "No reliable translation. Walk with the 360° camera instead of spinning in place."
        )
    base = rotations[0].copy()
    centers = centers @ base.T / radius
    rotations = rotations @ base.T
    step = norm(np.diff(centers, axis=0))
    stats["steps"] = np.percentile(step, [0, 5, 50, 95, 100])
    stats["pose_s"] = time.perf_counter() - start
    return centers, rotations, stats
