"""A local spherical front end for Warp's angular camera solver.

Refine all exposures in one angular system. Six observations at the same
instant share a single pose, so overlapping faces cannot create depth.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg.lapack import dposv
from scipy.spatial.transform import Rotation

from solver.engine import core

from .projection import RADIAN_PIXELS, unit


def triangulate(track_ids, views, rays, centers, rotations, cutoffs):
    """Intersect unit bearings in world coordinates, robust to a drifting track endpoint.

    Weight by inverse squared range so a measurement has its natural angular
    leverage. Behind-the-eye checks are along the actual bearing, not global Z.
    """
    lengths = np.bincount(track_ids)
    offsets = np.r_[0, lengths.cumsum()]
    points = np.empty((len(lengths), 3))
    errors = np.empty(len(views))
    spread = np.empty(len(lengths))
    for first in range(0, len(lengths), 7000):
        last = min(first + 7000, len(lengths))
        region = slice(offsets[first], offsets[last])
        ids = track_ids[region] - first
        starts = offsets[first:last] - offsets[first]
        v = views[region]
        world_rays = np.einsum("ni,nij->nj", rays[region], rotations[v])
        origins = centers[v]
        weights = np.ones(len(ids))
        projector = np.eye(3) - world_rays[:, :, None] * world_rays[:, None, :]
        rhs = np.einsum("nij,nj->ni", projector, origins)

        def total(x, starts=starts):
            return np.add.reduceat(x, starts, axis=0)

        for cutoff in cutoffs:
            mat = total(projector * weights[:, None, None])
            b = total(rhs * weights[:, None])
            xyz = np.linalg.solve(mat + np.eye(3) * 1.0e-12, b[:, :, None])[:, :, 0]
            delta = xyz[ids] - origins
            distance = np.maximum(np.linalg.norm(delta, axis=1), 1.0e-9)
            predicted = delta / distance[:, None]
            err = np.linalg.norm(predicted - world_rays, axis=1) * RADIAN_PIXELS
            weights = (1 / (1 + (err / cutoff) ** 2)) / distance**2
            weights /= np.maximum(total(weights)[ids], 1.0e-25)
        points[first:last] = xyz
        errors[region] = err
        # Twice the rms chord span measures the variation around a track's mean direction.
        mean = unit(total(world_rays))
        spread[first:last] = 2 * np.sqrt(
            total(np.sum((world_rays - mean[ids]) ** 2, axis=1)) / lengths[first:last]
        )
    return points, errors, spread


def select_support(tracks, views, rays, points, errors, spread, cut, limit):
    """Bound work per track. Select ID sets before reducing observation rows."""
    lengths = np.bincount(tracks)
    valid = errors < cut
    hits = np.bincount(tracks[valid], minlength=len(lengths))
    candidates = np.flatnonzero((hits >= np.maximum(5, 0.62 * lengths)) & (spread > 0.009))
    if len(candidates) < 80:
        raise ValueError(f"Only {len(candidates)} useful landmarks")
    rng = np.random.default_rng(137)
    if len(candidates) > limit:
        weights = np.sqrt(hits[candidates]) * np.clip(spread[candidates] ** 0.25, 0.25, 1)
        candidates = np.sort(
            rng.choice(candidates, size=limit, replace=False, p=weights / weights.sum())
        )
    keep = np.zeros(len(lengths), bool)
    keep[candidates] = True
    rows = np.flatnonzero(valid & keep[tracks])
    # Long tracks cover the sweep, but an unbounded dense block costs O(n²).
    local = np.searchsorted(candidates, tracks[rows])
    count = hits[candidates]
    start = count.cumsum() - count
    ordinal = np.arange(len(rows)) - start[local]
    thin = np.minimum(count, 18)
    retained = (ordinal * thin[local] // count[local]) != (
        (ordinal + 1) * thin[local] // count[local]
    )
    order = rows[retained]
    return points[candidates], local[retained].astype("i4"), views[order], rays[order]


def refine(centers, rotations, support, scales):
    """Drive Warp 1.7's angular NORMAL / BACK / ERROR operations using one pose per panorama."""
    xyz, tracks, views, rays = support
    if np.bincount(views, minlength=len(centers)).min() < 24:
        raise ValueError("Insufficient distributed support")
    calibration = (RADIAN_PIXELS, np.zeros(2), centers, rotations)
    placeholder = np.zeros((len(views), 2))
    core._validate(calibration, xyz, tracks, views, placeholder)
    bridge = core._Channel(calibration, xyz, tracks, views, placeholder, "angular", bearings=rays)
    damping = 3.0e-4
    log = []
    try:
        for scale in scales:
            bridge.command(f"NORMAL {scale**2:.17g} {damping:.17g}")
            _, step, info = dposv(
                bridge.schur_matrix, bridge.rhs, lower=0, overwrite_a=1, overwrite_b=1
            )
            if info or not np.isfinite(step).all():
                raise ValueError("Ill-conditioned rig adjustment")
            if not np.shares_memory(step, bridge.rhs):
                bridge.rhs[:] = step
            bridge.command("BACK")
            pose_step = step.reshape(-1, 6)
            before = np.log1p(bridge.squared_errors / scale**2).sum()
            for factor in (1.0, 0.5, 0.25, 0.125):
                test_centers = centers + factor * pose_step[:, 3:]
                test_rotations = (
                    Rotation.from_rotvec(factor * pose_step[:, :3]).as_matrix() @ rotations
                )
                test_xyz = xyz + factor * bridge.point_steps
                bridge.store(test_centers, test_rotations, test_xyz)
                bridge.command("ERROR")
                after = np.log1p(bridge.squared_errors / scale**2).sum()
                if after < before:
                    centers, rotations, xyz = test_centers, test_rotations, test_xyz
                    damping = max(1.0e-8, damping * 0.36)
                    break
            else:
                bridge.store(centers, rotations, xyz)
                bridge.command("ERROR")
                damping = min(1.0, damping * 8)
            log.append(
                dict(
                    scale=scale,
                    error_px=np.sqrt(np.percentile(bridge.squared_errors, [50, 90])).tolist(),
                )
            )
    finally:
        bridge.close()
    return centers, rotations, log
