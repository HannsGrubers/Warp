"""Triangulate the sparse seed only after the training cameras have been selected."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np


def intersect(track, view, uv, cam):
    """Return points, per-observation errors and flags, and per-track acceptance data.

    Each contiguous track must have at least two observations. Rejection codes
    in seed.npz are ordered by positive depth (1), reprojection support (2)
    and parallax (3). A zero code means the track supplied an initial point.
    """
    # Tracks are contiguous and independent. Splitting at a track boundary
    # preserves reduction order inside each track, including on long revisits.
    if len(track) <= 120_000:
        return _intersect(track, view, uv, cam)
    starts = np.searchsorted(track, track[::64_000])
    cuts = np.append(np.unique(starts), len(track))

    def piece(bounds):
        first, end = bounds
        ids = track[first:end]
        # Camera centers and rotations are indexed by the global view ID.
        # The COLMAP importer expands focal lengths and principal points
        # to observations. Slice those exactly as we slice the measured UVs.
        # A shared scalar or pair still broadcasts over every observation.
        focal, principal, centers, rotations = cam

        def part(value):
            if np.ndim(value) == 2 and len(value) == len(track):
                return value[first:end]
            return value

        local = (part(focal), part(principal), centers, rotations)
        return _intersect(ids - ids[0], view[first:end], uv[first:end], local)

    with ThreadPoolExecutor(max_workers=5) as pool:
        chunks = list(pool.map(piece, zip(cuts[:-1], cuts[1:])))
    return tuple(np.concatenate(rows) for rows in zip(*chunks))


def _intersect(track, view, uv, cam):
    """Fit one contiguous span. Track indices in the span start at zero."""
    focal, principal, centers, rotations = cam
    count = np.bincount(track)
    starts = np.cumsum(count) - count
    assert (count >= 2).all()

    def group(x):
        return np.add.reduceat(x, starts, axis=0)

    ray = np.einsum(
        "ni,nij->nj", np.c_[(uv - principal) / focal, np.ones(len(uv))], rotations[view]
    )
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    # I minus the outer product of the unit ray projects onto its perpendicular plane.
    perpendicular = np.eye(3) - ray[:, :, None] * ray[:, None, :]
    projected_center = np.einsum("nij,nj->ni", perpendicular, centers[view])
    weights = np.ones(len(uv))
    # All thresholds in pixels or angles. Per-track weight normalization makes
    # the small diagonal stabilization independent of the choice of world units.
    for cutoff in (12.0, 6.0, 3.0, 2.0, 2.0, 2.0):
        normal_matrix = group(perpendicular * weights[:, None, None])
        rhs = group(projected_center * weights[:, None])
        points = np.linalg.solve(normal_matrix + np.eye(3) * 1e-12, rhs[:, :, None])[:, :, 0]
        in_camera = np.einsum("nij,nj->ni", rotations[view], points[track] - centers[view])
        depth = in_camera[:, 2]
        front = (depth > 0) & np.isfinite(depth)
        reprojected = in_camera[:, :2] * focal / np.where(front, depth, 1)[:, None] + principal
        errors = np.linalg.norm(reprojected - uv, axis=1)
        errors[~front] = np.inf
        weights = np.where(
            front, 1 / ((1 + (errors / cutoff) ** 2) * np.where(front, depth, 1) ** 2), 0
        )
        weights /= np.maximum(group(weights)[track], 1e-30)
    inlier = front & (errors <= 3.0)
    front_count = group(front.astype(np.int32))
    inlier_count = group(inlier.astype(np.int32))
    # Maximum angle between any two retained sight lines to the fitted point.
    line = points[track] - centers[view]
    line /= np.maximum(np.linalg.norm(line, axis=1, keepdims=True), 1e-30)
    cosine = _minimum_cosine(line, inlier, starts, count)
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    # At least three and at least 60 percent of the observations must agree.
    required = np.maximum(3, (3 * count + 4) // 5)
    why = np.select(
        [front_count < required, inlier_count < required, angle < 1.5], [1, 2, 3], default=0
    ).astype("u1")
    return points, errors, inlier, angle, inlier_count, why


def _minimum_cosine(lines, inlier, starts, count):
    """Test all accepted pairs. Batch one endpoint against all preceding rays.

    An exceptionally long track used to add one Python call per pair for
    every other track. The scratch arrays below are bounded even then.
    """
    best = np.ones(len(count))
    for j in range(1, int(count.max())):
        eligible = np.flatnonzero(count > j)
        ids = eligible[inlier[starts[eligible] + j]]
        size = max(1, 64_000 // j)
        offsets = np.arange(j)
        for first in range(0, len(ids), size):
            group = ids[first : first + size]
            row = starts[group]
            earlier = row[:, None] + offsets
            pair = np.einsum("ik,ijk->ij", lines[row + j], lines[earlier])
            minimum = np.min(pair, axis=1, where=inlier[earlier], initial=1.0)
            best[group] = np.minimum(best[group], minimum)
    return best


def median_rgb(ids, rgb, size):
    """Take a channel-wise median for each track, batching tracks of equal length."""
    # Group same-length tracks together for a true per-channel median.
    counts = np.bincount(ids, minlength=size)
    starts = counts.cumsum() - counts
    color = np.zeros((len(counts), 3), np.uint8)
    for track_length in np.unique(counts[counts > 0]):
        subset = np.flatnonzero(counts == track_length)
        pixels = rgb[starts[subset, None] + np.arange(track_length)]
        color[subset] = np.rint(np.median(pixels, axis=1)).astype("u1")
    return color
