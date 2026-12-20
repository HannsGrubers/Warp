"""Fixed-intrinsic all-camera agreement on the viewing sphere.
This stage is an angular bundle adjustment. Its effect is reported separately."""

import numpy as np
from scipy.linalg import solve
from scipy.sparse import bsr_matrix
from scipy.spatial.transform import Rotation

from .join import skew
from .patches import angles, heights, local_rays, orientations
from .support import norm, proper, unit


def recover(cal, track_ids, views, xy):
    """Place missing cameras against one frozen set of landmarks from the accepted groups."""
    # Only cameras absent from every accepted group are eligible. A missing
    # camera gets one attempt against the already merged 3D landmarks, never
    # against the output of another missing camera.
    focal, principal, original_centers, original_rotations = cal
    centers = original_centers.copy()
    rotations = original_rotations.copy()
    valid = np.isfinite(centers).all(1)
    stats = []
    if valid.all():
        return cal, stats
    known = valid[views]
    k, i, count = np.unique(track_ids[known], return_inverse=True, return_counts=True)
    keep = count >= 3
    known_rows = np.where(known)[0][keep[i]]
    ids = np.unique(track_ids[known_rows], return_inverse=True)[1]
    points, residuals, _, first = local_rays(
        ids, views[known_rows], xy[known_rows], centers, rotations, focal, principal
    )
    rms = np.sqrt(np.add.reduceat(np.minimum(residuals, 10) ** 2, first) / count[keep])
    marks = k[keep]
    for missing_id in np.flatnonzero(~valid):
        use = np.flatnonzero(views == missing_id)
        matches, j, b = np.intersect1d(
            track_ids[use], marks, return_indices=True, assume_unique=True
        )
        ok = rms[b] < 3
        near = points[b[ok]]
        images = xy[use[j[ok]]]
        matches = matches[ok]
        entry = dict(camera=int(missing_id), marks=len(near), accepted=False)
        stats.append(entry)
        if len(near) < 56:
            continue
        rays = heights.bearings(images[None], np.array([focal]), principal)
        directions, visible = angles.decode(
            heights.height_packet(
                images[None], np.ones(rays.shape[:2], bool), np.array([focal]), principal
            )
        )
        chosen = angles.pick(directions[0], visible[0], 56)
        world = near[chosen]
        refs = original_centers[valid]
        dirs = unit(world[None] - refs[:, None])
        edges = angles.links(dirs, np.ones(dirs.shape[:2], bool))
        candidate_center = angles.locate(
            world, refs, directions[:, chosen], visible[:, chosen], edges
        )
        candidate_rotation = orientations(
            world, candidate_center, rays[:, chosen], visible[:, chosen]
        )
        error = np.median(
            focal * norm(unit(near - candidate_center) @ candidate_rotation[0].T - rays[0])
        )
        entry.update(check_px=float(error), accepted=bool(error < 15))
        if error < 15:
            centers[missing_id] = candidate_center[0]
            rotations[missing_id] = candidate_rotation[0]
    return (focal, principal, centers, rotations), stats


def spread_select(track_ids, views, xy, cal, limit=8800):
    """Balance rare links, long tracks and local coverage under a fixed landmark budget."""
    # Balanced sampling by image cells, capped angular spread and track length.
    # Give priority to rare links between groups with very different visibility.
    focal, principal, centers, rotations = cal
    keys, start, inverse, count = np.unique(
        track_ids, return_index=True, return_inverse=True, return_counts=True
    )
    ray = unit(
        np.einsum(
            "ni,nij->nj", np.c_[(xy - principal) / focal, np.ones(len(track_ids))], rotations[views]
        )
    )
    swing = np.maximum.reduceat(norm(ray - ray[start][inverse]), start)
    eligible = (swing > 0.02) & (swing < 1.7) & (count >= 3)
    # A small intersection of the seen-feature sets means a link has few substitutes.
    from scipy.sparse import csr_matrix

    incidence = csr_matrix(
        (np.ones(len(views), np.int32), (views, inverse)), shape=(len(centers), len(keys))
    )
    support = (incidence @ incidence.T).toarray()
    tail = start + count - 1
    span = support[views[start], views[tail]]
    strength = np.sqrt(np.minimum(swing, 0.31)) * np.log1p(np.minimum(count, 12))
    cell = (views * 8 + np.clip((xy[:, 1] // 240).astype(int), 0, 7)) * 5 + np.clip(
        (xy[:, 0] // 216).astype(int), 0, 4
    )

    def pick(allowed, quota):
        ix = np.where(allowed[inverse])[0]
        if not len(ix) or quota <= 0:
            return np.empty(0, int)
        order = ix[np.lexsort((inverse[ix], -strength[inverse[ix]], cell[ix]))]
        base = np.arange(len(order))
        rank = base - np.maximum.accumulate(
            np.where(np.r_[True, np.diff(cell[order]) != 0], base, 0)
        )
        order = order[np.lexsort((inverse[order], -strength[inverse[order]], rank))]
        return inverse[order][np.sort(np.unique(inverse[order], return_index=True)[1])[:quota]]

    rare = eligible & (span <= 150)
    selected = pick(rare, min(1200, limit)) if rare.any() else np.empty(0, int)
    across = eligible & (~rare) & ((views[tail] - views[start]) >= 15)
    other = eligible & (~rare) & (~across)
    long_tracks = (
        pick(across, min(2900, limit - len(selected))) if across.any() else np.empty(0, int)
    )
    idx = np.sort(
        np.r_[selected, long_tracks, pick(other, limit - len(selected) - len(long_tracks))]
    )
    if not len(idx):
        raise ValueError("No usable parallax for the angular adjustment")
    samples_per_track = np.minimum(count[idx], 16)
    per = np.repeat(idx, samples_per_track)
    offset = np.arange(len(per)) - np.repeat(
        samples_per_track.cumsum() - samples_per_track, samples_per_track
    )
    observation_rows = start[per] + np.rint(
        offset * (count[per] - 1) / np.repeat(samples_per_track - 1, samples_per_track)
    ).astype(int)
    ids = np.repeat(np.arange(len(samples_per_track)), samples_per_track)
    points, err, _, first = local_rays(
        ids, views[observation_rows], xy[observation_rows], centers, rotations, focal, principal
    )
    stable = np.add.reduceat((err < 110).astype(int), first) >= 3
    keep = stable[ids]
    return (
        keys[idx[stable]],
        points[stable],
        (np.cumsum(stable) - 1)[ids[keep]],
        views[observation_rows][keep],
        xy[observation_rows][keep],
    )


def global_adjustment(cal, points, track_ids, views, xy, scales):
    """Reference angular adjustment in Python. Use it to check the native Schur solve."""
    # Minimize f times the chord between observed and predicted unit rays.
    # Eliminate the independent landmark increments before solving camera motion.
    focal, principal, centers, rotations = cal
    rays = unit(np.c_[(xy - principal) / focal, np.ones(len(track_ids))])
    order = np.argsort(views, kind="stable")
    camera_offsets = np.r_[0, np.bincount(views, minlength=len(centers)).cumsum()].astype(np.int32)
    assert np.diff(camera_offsets).min() >= 8
    column_ids = track_ids[order].astype(np.int32)
    first = np.r_[0, np.flatnonzero(np.diff(track_ids)) + 1]

    def group(values):
        return np.add.reduceat(values, first, axis=0)

    camera_count = len(centers)

    def block(values):
        return bsr_matrix(
            (np.ascontiguousarray(values[order]), column_ids, camera_offsets),
            shape=(6 * camera_count, 3 * len(points)),
        )

    def test(current_centers, current_rotations, current_points):
        camera_points = np.einsum(
            "nij,nj->ni",
            current_rotations[views],
            current_points[track_ids] - current_centers[views],
        )
        distances = np.maximum(norm(camera_points), 1e-12)
        predicted_rays = camera_points / distances[:, None]
        residuals = (predicted_rays - rays) * focal
        return predicted_rays, distances, residuals, (residuals * residuals).sum(1)

    predicted_rays, distances, residuals, squared_error = test(centers, rotations, points)
    logs = []
    damping = 3.0e-4
    for iteration, cutoff in enumerate(scales):
        before = np.log1p(squared_error / cutoff**2).sum()
        weight = 1 / (1 + squared_error / cutoff**2)
        point_jacobian = (
            (np.eye(3) - predicted_rays[:, :, None] * predicted_rays[:, None, :])
            * (focal / distances)[:, None, None]
        ) @ rotations[views]
        camera_jacobian = np.concatenate((-skew(predicted_rays) * focal, -point_jacobian), axis=2)
        weighted_cameras = camera_jacobian.transpose(0, 2, 1) * weight[:, None, None]
        weighted_points = point_jacobian.transpose(0, 2, 1) * weight[:, None, None]
        camera_blocks = np.add.reduceat(
            (weighted_cameras @ camera_jacobian)[order], camera_offsets[:-1], axis=0
        )
        point_blocks = group(weighted_points @ point_jacobian)
        coupling = weighted_cameras @ point_jacobian
        cross_matrix = block(coupling)
        point_rhs = group(np.einsum("nij,nj->ni", weighted_points, residuals))
        camera_rhs = np.add.reduceat(
            np.einsum("nij,nj->ni", weighted_cameras, residuals)[order], camera_offsets[:-1], axis=0
        )
        camera_blocks += (
            damping
            * np.eye(6)
            * np.maximum(camera_blocks.diagonal(axis1=1, axis2=2), 1e-8)[:, None, :]
        )
        point_blocks += (
            damping
            * np.eye(3)
            * np.maximum(point_blocks.diagonal(axis1=1, axis2=2), 1e-8)[:, None, :]
        )
        point_inverse = np.linalg.inv(point_blocks)
        elimination = block(coupling @ point_inverse[track_ids])
        # Eliminate the independent point blocks to solve for just six increments per camera.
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
        for factor in (1.0, 0.5, 0.25, 0.125):
            trial_centers = centers + factor * camera_step[:, 3:]
            trial_rotations = (
                Rotation.from_rotvec(camera_step[:, :3] * factor).as_matrix() @ rotations
            )
            trial_points = points + factor * point_step
            candidate = test(trial_centers, trial_rotations, trial_points)
            after = np.log1p(candidate[-1] / cutoff**2).sum()
            if after < before:
                centers, rotations, points = trial_centers, trial_rotations, trial_points
                predicted_rays, distances, residuals, squared_error = candidate
                accepted = True
                break
        logs.append(
            dict(
                step=iteration + 1,
                cutoff=cutoff,
                weight_damping=damping,
                accepted=accepted,
                before=before,
                after=min(before, after),
                median=np.sqrt(np.median(squared_error)),
                p90=np.sqrt(np.percentile(squared_error, 90)),
            )
        )
        damping = max(1.0e-8, damping * 0.36) if accepted else min(1.0, damping * 8)
    # Restore the joint angular gauge with one transform, no reference poses.
    centered = centers - centers.mean(0)
    reference = cal[2] - cal[2].mean(0)
    alignment = proper(reference.T @ centered)
    scale = np.sum((centered @ alignment.T) * reference) / np.sum(centered * centered)
    return (
        focal,
        principal,
        scale * centered @ alignment.T + cal[2].mean(0),
        rotations @ alignment.T,
    ), logs
