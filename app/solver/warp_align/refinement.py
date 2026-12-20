"""One bounded, fixed-lens pixel adjustment on all geometry-qualified observations."""

import numpy as np
from scipy.linalg import solve
from scipy.sparse import bsr_matrix
from scipy.spatial.transform import Rotation

from .join import skew
from .support import norm, proper


def project(points, track_ids, views, calibration):
    """Project indexed world points and also return signed optical-axis depth."""
    focal, principal, centers, rotations = calibration
    camera_points = np.einsum("nij,nj->ni", rotations[views], points[track_ids] - centers[views])
    return principal + focal * camera_points[:, :2] / np.maximum(
        1.0e-12, camera_points[:, 2:]
    ), camera_points[:, 2]


def distribute(track_ids, views, pixels, cal, cut=4.0, min_angle=1.5, *, audit_support=False):
    """Select geometrically supported landmarks for the fixed-lens pixel adjustment."""
    # Fixed support rule uses real pixel error on the normalized sensor.
    focal, principal, centers, rotations = cal
    keys, starts, point_ids, count = np.unique(
        track_ids, return_index=True, return_inverse=True, return_counts=True
    )

    def group(x):
        return np.add.reduceat(x, starts, axis=0)

    rays = np.einsum(
        "ni,nij->nj", np.c_[(pixels - principal) / focal, np.ones(len(views))], rotations[views]
    )
    rays /= norm(rays)[:, None]
    perpendicular = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    projected_centers = (perpendicular @ centers[views, :, None])[:, :, 0]
    weights = np.ones(len(views))
    # Five reweightings followed by a solve, applying the final correction.
    for width in [12.0, 6.0, 3.0, 2.0, 2.0, None]:
        points = np.linalg.solve(
            group(weights[:, None, None] * perpendicular) + 1e-12 * np.eye(3),
            group(weights[:, None] * projected_centers)[:, :, None],
        )[:, :, 0]
        uv, depths = project(points, point_ids, views, cal)
        errors = norm(uv - pixels)
        good = (depths > 0.0) & np.isfinite(errors)
        if width:
            weights = np.where(
                good,
                1.0 / np.maximum(depths * depths, 1.0e-16) / (1.0 + (errors / width) ** 2),
                0.0,
            )
            weights /= np.maximum(group(weights)[point_ids], 1.0e-30)
    inside = (errors <= cut) & good
    keep = group(inside.astype("i4")) >= np.maximum(3, (3 * count + 4) // 5)
    # Exact maximum permitted sight line angle, with early removal of passing tracks.
    dirs = points[point_ids] - centers[views]
    dirs /= np.maximum(1.0e-14, norm(dirs)[:, None])
    enough = np.zeros(len(keys), bool)
    target = np.cos(np.deg2rad(min_angle))
    for j in range(1, int(count.max())):
        row = np.flatnonzero((count > j) & keep & ~enough)
        if not len(row):
            break
        q = starts[row] + j
        for col in range(j):
            r = starts[row] + col
            enough[row] |= (
                inside[r] & inside[q] & (np.einsum("ij,ij->i", dirs[q], dirs[r]) <= target)
            )
    keep &= enough
    used = inside & keep[point_ids]
    unique = keys[keep]
    compact_ids = np.cumsum(keep, dtype=np.int32)[point_ids[used]] - 1
    if not audit_support and np.bincount(views[used], minlength=len(centers)).min() < 8:
        raise ValueError("Insufficient per-camera spatial support")
    return unique, points[keep], compact_ids, views[used], pixels[used]


def linearize(points, centers, rotations, track_ids, views, focal, principal, xy):
    """Return residuals, point derivatives and six pose derivatives at each observation."""
    camera_points = np.einsum("nij,nj->ni", rotations[views], points[track_ids] - centers[views])
    depths = camera_points[:, 2]
    if depths.min() <= 0:
        raise ValueError("Invalid depth during polish")
    normalized = camera_points[:, :2] / depths[:, None]
    residual = focal * normalized + principal - xy
    projection_jacobian = np.zeros((len(track_ids), 2, 3))
    projection_jacobian[:, 0, 0] = projection_jacobian[:, 1, 1] = 1.0
    projection_jacobian[:, :, 2] = -normalized
    projection_jacobian *= focal / depths[:, None, None]
    world_jacobian = projection_jacobian @ rotations[views]
    camera_jacobian = np.concatenate(
        [projection_jacobian @ (-skew(camera_points)), -world_jacobian], 2
    )
    return residual, world_jacobian, camera_jacobian


def polish(cal, points, track_ids, views, xy):
    """Reference pixel solve for the fixed-intrinsics path, with a damped Schur complement."""
    focal, principal, centers, rotations = cal
    anchor = centers.copy()
    order = np.argsort(views, kind="stable")
    camera_count = len(centers)
    offsets = np.r_[0, np.bincount(views, minlength=camera_count).cumsum()].astype(np.int32)
    column_ids = track_ids[order].astype(np.int32)
    if np.diff(offsets).min() < 8:
        raise ValueError("Insufficient spatial support for refinement")
    start = np.r_[0, np.flatnonzero(np.diff(track_ids)) + 1]

    def group(values):
        return np.add.reduceat(values, start, axis=0)

    def camera(values):
        return np.add.reduceat(values[order], offsets[:-1], axis=0)

    def blocks(values):
        return bsr_matrix(
            (np.ascontiguousarray(values[order]), column_ids, offsets),
            shape=(6 * camera_count, 3 * len(points)),
        )

    def error(test_centers, test_rotations, test_points):
        camera_points = np.einsum(
            "nij,nj->ni", test_rotations[views], test_points[track_ids] - test_centers[views]
        )
        if camera_points[:, 2].min() <= 0:
            return float("inf")
        residual = focal * camera_points[:, :2] / camera_points[:, 2, None] + principal - xy
        return np.sum(np.log1p((residual * residual).sum(1) / cutoff**2))

    trace = []
    for cutoff in (1.0e4,) * 12:
        residuals, point_jacobian, camera_jacobian = linearize(
            points, centers, rotations, track_ids, views, focal, principal, xy
        )
        squared_error = (residuals * residuals).sum(1)
        before = np.log1p(squared_error / cutoff**2).sum()
        weight = 1 / (1 + squared_error / cutoff**2)
        weighted_cameras = camera_jacobian.transpose(0, 2, 1) * weight[:, None, None]
        weighted_points = point_jacobian.transpose(0, 2, 1) * weight[:, None, None]
        camera_blocks = camera(weighted_cameras @ camera_jacobian)
        point_blocks = group(weighted_points @ point_jacobian)
        coupling = weighted_cameras @ point_jacobian
        point_rhs = group(np.einsum("nij,nj->ni", weighted_points, residuals))
        camera_rhs = camera(np.einsum("nij,nj->ni", weighted_cameras, residuals))
        for diagonal_blocks in (camera_blocks, point_blocks):
            diagonal_blocks += (
                np.eye(diagonal_blocks.shape[1])
                * 1.0e-7
                * np.maximum(1.0e-8, diagonal_blocks.diagonal(axis1=1, axis2=2))[:, None, :]
            )
        point_inverse = np.linalg.inv(point_blocks)
        cross_matrix = blocks(coupling)
        elimination = blocks(coupling @ point_inverse[track_ids])
        reduced = -(elimination @ cross_matrix.T).toarray()
        reduced.reshape(camera_count, 6, camera_count, 6)[
            np.arange(camera_count), :, np.arange(camera_count), :
        ] += camera_blocks
        camera_step = solve(
            reduced,
            elimination @ point_rhs.ravel() - camera_rhs.ravel(),
            assume_a="pos",
            check_finite=False,
        )
        point_step = -np.einsum(
            "nij,nj->ni", point_inverse, point_rhs + (cross_matrix.T @ camera_step).reshape(-1, 3)
        )
        camera_step = camera_step.reshape(camera_count, 6)
        accepted = False
        for factor in [1.0, 0.5, 0.25, 0.125]:
            trial_centers = centers + factor * camera_step[:, 3:]
            trial_rotations = (
                Rotation.from_rotvec(factor * camera_step[:, :3]).as_matrix() @ rotations
            )
            trial_points = points + point_step * factor
            after = error(trial_centers, trial_rotations, trial_points)
            if after < before:
                centers, rotations, points = trial_centers, trial_rotations, trial_points
                accepted = True
                break
        trace.append(
            dict(
                scale=cutoff,
                accepted=accepted,
                before=before,
                after=min(after, before),
                median=np.sqrt(np.median(squared_error)),
                p90=np.sqrt(np.percentile(squared_error, 90)),
            )
        )
    centered = centers - centers.mean(0)
    reference = anchor - anchor.mean(0)
    alignment = proper(reference.T @ centered)
    scale = np.sum((centered @ alignment.T) * reference) / np.sum(centered * centered)
    return (
        focal,
        principal,
        scale * centered @ alignment.T + anchor.mean(0),
        rotations @ alignment.T,
    ), trace
