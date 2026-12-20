"""Build and test small, independently oriented camera groups from shared image tracks."""

import numpy as np

from . import angles, heights
from .support import norm, proper, unit


def groups(incidence):
    """Propose nearby windows, high-overlap groups and nonlocal returns without duplicates."""
    # Temporal proposals supply continuity. Image overlap supplies loops between passes.
    view_count = len(incidence)
    proposals = {}

    def add(tag, members):
        key = tuple(sorted(map(int, set(members))))
        if len(key) >= 5:
            proposals.setdefault(key, tag)

    for i in list(range(0, view_count - 7, 3)) + [view_count - 8]:
        add("window", range(i, i + 8))
    for i in range(0, view_count, 2):
        neighbors = np.argsort(-incidence[i], kind="stable")
        add("neighbors", [i] + [j for j in neighbors if j != i and incidence[i, j] >= 100][:7])
    # Allow strong nonconsecutive matches to participate in a single fit.
    # Require mutual visibility by the other cameras in the group.
    revisit_bins = set()
    for i in range(view_count):
        distant_views = np.where(abs(np.arange(view_count) - i) > 14)[0]
        if not len(distant_views):
            continue
        j = distant_views[incidence[i, distant_views].argmax()]
        if incidence[i, j] < 160 or i // 3 in revisit_bins:
            continue
        score = np.minimum(incidence[i], incidence[j])
        score[[i, j]] = 0
        common_neighbors = np.argsort(-score, kind="stable")[:6]
        if score[common_neighbors[2]] < 80:
            continue
        add("revisit", [i, j] + [k for k in common_neighbors if score[k] >= 70])
        revisit_bins.add(i // 3)
    return [(i, tag, np.array(k)) for i, (k, tag) in enumerate(proposals.items())]


def frame_data(track_ids, view_ids, xy, view_count):
    """Return shared track counts and stable per-view (track IDs, pixels) rows."""
    from scipy.sparse import csr_matrix

    visibility = csr_matrix(
        (np.ones(len(track_ids), np.int32), (view_ids, track_ids)),
        shape=(view_count, track_ids.max() + 1),
    )
    overlap = (visibility @ visibility.T).toarray()
    np.fill_diagonal(overlap, 0)
    index = np.argsort(view_ids, kind="stable")
    rows = np.split(index, np.bincount(view_ids, minlength=view_count).cumsum()[:-1])
    return overlap, [(track_ids[i], xy[i]) for i in rows]


def local_rays(track_ids, view_ids, uv, centers, rotations, focal, principal):
    """Intersect bearing lines with three rounds of distance and residual weighting."""
    # Local landmarks, for sharing with other groups. World coordinates in this
    # routine always refer to the current group. One scalar weight per observation.
    starts = np.r_[0, np.flatnonzero(np.diff(track_ids)) + 1]

    def group(x):
        return np.add.reduceat(x, starts, axis=0)

    rays = unit(
        np.einsum(
            "ni,nij->nj",
            np.c_[(uv - principal) / focal, np.ones(len(view_ids))],
            rotations[view_ids],
        )
    )
    perpendicular = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    projected_centers = np.einsum("nij,nj->ni", perpendicular, centers[view_ids])
    weights = np.ones(len(track_ids))
    for cutoff in (10.0, 4.0, 2.0):
        normal_matrix = group(perpendicular * weights[:, None, None])
        rhs = group(weights[:, None] * projected_centers)
        points = np.linalg.solve(normal_matrix + np.eye(3) * 1e-12, rhs[:, :, None])[:, :, 0]
        offsets = points[track_ids] - centers[view_ids]
        range_to_point = norm(offsets)
        residual = focal * norm(unit(offsets) - rays)
        weights = 1 / (np.maximum(range_to_point, 0.02) ** 2 * (1 + (residual / cutoff) ** 2))
        weights /= np.maximum(group(weights)[track_ids], 1e-10)
    return points, residual, rays, starts


def orientations(points, centers, rays, seen):
    """Fit a proper rotation from estimated world rays to observed camera rays per view."""
    rotations = []
    for i, center in enumerate(centers):
        use = seen[i]
        world_rays = unit(points[use] - center)
        camera_rays = rays[i, use]
        rotation = proper(camera_rays.T @ world_rays)
        for width in (0.010, 0.003):
            residual = norm(world_rays @ rotation.T - camera_rays)
            rotation = proper((camera_rays.T / (1 + (residual / width) ** 2)) @ world_rays)
        rotations.append(rotation)
    return np.array(rotations)


def angular(uv, seen, focal, principal):
    """Fit 56 spread-out marks, restore input order, then recover camera orientations."""
    packet = heights.height_packet(uv, seen, np.array([focal]), principal)
    directions, visible = angles.decode(packet)
    anchor = visible.sum(1).argmax()
    order = np.arange(len(visible))
    order[[0, anchor]] = order[[anchor, 0]]
    chosen = angles.pick(directions[anchor], visible[anchor], 56)
    chosen_rays = directions[order][:, chosen]
    chosen_visibility = visible[order][:, chosen]
    if chosen_visibility.sum(1).min() < 10:
        raise ValueError("scarce angular support")
    edges = angles.links(chosen_rays, chosen_visibility)
    mode = angles.radial_mode(chosen_rays, chosen_visibility)
    planar_depths = 1 / np.maximum(chosen_rays[0] @ angles.unit(chosen_rays[0].mean(0)), 0.2)
    # The leading depth mode has arbitrary sign. Try both signs and a planar start.
    best = None
    for start in (1 / (1 + 0.15 * mode), 1 / (1 - 0.15 * mode), planar_depths):
        proposal = angles.fit_template(chosen_rays, chosen_visibility, edges, start, angles.SCALES)
        if best is None or proposal[0] < best[0]:
            best = proposal
        if best[0] < 1e-16:
            break
    merit, points, centers, _ = best
    centers = centers[np.argsort(order)]
    rotations = orientations(
        points,
        centers,
        heights.bearings(uv[:, chosen], np.array([focal]), principal),
        seen[:, chosen],
    )
    return centers, rotations, merit, chosen


def local(task):
    """Fit one proposed group and test it on tracks excluded from its template.

    Only groups with reliable geometry in at least four cameras enter the
    shared graph. A rejected fit returns its audit and a null patch.
    """
    group_id, tag, images, rows, focal, principal = task
    audit = dict(id=group_id, kind=tag, cameras=images.tolist(), status="pending")
    try:
        global_track_ids = np.concatenate([r[0] for r in rows])
        camera_rows = np.repeat(np.arange(len(rows)), [len(r[0]) for r in rows])
        xy = np.vstack([r[1] for r in rows])
        keys, inverse, count = np.unique(global_track_ids, return_inverse=True, return_counts=True)
        # A point must persist across at least 60% of this group to be a template candidate.
        persistent = count >= int(np.ceil(len(images) * 0.6))
        audit["eligible"] = int(persistent.sum())
        if persistent.sum() < 56:
            raise ValueError("few persistent marks")
        template_rows = persistent[inverse]
        col = np.cumsum(persistent)[inverse[template_rows]] - 1
        uv = np.zeros((len(images), persistent.sum(), 2))
        mask = np.zeros(uv.shape[:2], bool)
        uv[camera_rows[template_rows], col] = xy[template_rows]
        mask[camera_rows[template_rows], col] = True
        centers, rotations, merit, chosen = angular(uv, mask, focal, principal)
        audit["fit_loss"] = float(merit)
        selected = keys[persistent][chosen]
        # Independent evidence for each proposed fit, from the rest of the fit pool.
        independent = (count >= 2) & (~np.isin(keys, selected))
        check_rows = np.flatnonzero(independent[inverse])
        check_rows = check_rows[np.argsort(global_track_ids[check_rows], kind="stable")]
        # Compact the independent track IDs before calling the grouped reductions.
        check_ids = np.cumsum(independent)[inverse[check_rows]] - 1
        check_views = camera_rows[check_rows]
        points, errors, rays, starts = local_rays(
            check_ids, check_views, xy[check_rows], centers, rotations, focal, principal
        )
        # Per-camera trust derives from local evidence. Held-out scores never enter.
        per_camera_median = np.array(
            [
                np.median(errors[check_views == i]) if (check_views == i).any() else 1e4
                for i in range(len(images))
            ]
        )
        # Triangulation needs parallax. Reject low-spread points even if their errors look small.
        spread = np.add.reduceat((rays - rays[starts][check_ids]) ** 2, starts, axis=0).sum(1)
        counts = count[independent]
        rms = np.sqrt(np.add.reduceat(np.minimum(errors, 40) ** 2, starts) / counts)
        depth = norm(points - centers.mean(0))
        valid_points = (
            (rms < 5.0) & (np.sqrt(spread / counts) > 0.013) & (depth > 0.06) & (depth < 6.0)
        )
        score = np.median(per_camera_median)
        audit.update(
            check_px=float(score),
            per_image_px=per_camera_median.tolist(),
            landmarks=int(valid_points.sum()),
        )
        if score > 5.0 or valid_points.sum() < 40:
            raise ValueError("weak local geometry")
        usable_cameras = per_camera_median < 6.0
        if usable_cameras.sum() < 4:
            raise ValueError("few usable cameras")
        weights = np.clip(np.sqrt(spread[valid_points] / counts[valid_points]) / 0.12, 0.05, 1) / (
            1 + (rms[valid_points] / 2.0) ** 2
        )
        # Normalize a local unit to typical range. Do not set physical scale.
        scale = np.median(depth[valid_points])
        origin = centers[usable_cameras].mean(0)
        audit.update(status="ok", used=images[usable_cameras].tolist(), template=selected.tolist())
        return audit, dict(
            id=group_id,
            cam=images[usable_cameras],
            C=(centers[usable_cameras] - origin) / scale,
            R=rotations[usable_cameras],
            err=per_camera_median[usable_cameras],
            quality=float(1 / (1 + (score / 1.8) ** 2)),
            ids=keys[independent][valid_points],
            X=(points[valid_points] - origin) / scale,
            weight=weights,
        )
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        audit.update(status=str(exc))
        return audit, None
