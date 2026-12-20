"""Image-supported repair for the general fixed-lens solver.

Initial local poses come entirely from the Warp angular groups. A connected set
of mutually supported cameras is adjusted first. Each later wave can only use
landmarks from cameras established before the wave. No poses are interpolated.
"""

import cv2 as cv
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from engine import core as native

from . import health, patches, refinement
from .support import norm, unit

MIN_MARKS = 8


def compact(active, track, view, degree=3):
    """Return observation rows belonging to active views on tracks with enough active support."""
    keep = active[view]
    count = np.bincount(track[keep], minlength=int(track[-1]) + 1)
    return np.flatnonzero(keep & (count[track] >= degree))


def subset(active, full):
    """Compact the remaining camera and track IDs and retain maps back to original rows."""
    tracks, views, pixels = full
    source_ids = np.flatnonzero(active)
    rows = compact(active, tracks, views)
    if len(source_ids) < 4 or not len(rows):
        raise ValueError(
            "No stable camera group with three-view tracks. Try a more continuous scan."
        )
    ids = np.unique(tracks[rows], return_inverse=True)[1].astype("i4")
    return (
        source_ids,
        (ids, np.searchsorted(source_ids, views[rows]).astype("i4"), pixels[rows]),
        rows,
    )


def restrict(cal, source_ids):
    """Slice only the per-view arrays. Focal length and principal point are shared."""
    focal, principal, centers, rotations = cal
    return focal, principal, centers[source_ids], rotations[source_ids]


def strong_component(cal, full):
    """A joined group can still be flipped or wrongly scaled. Validate in image space."""
    focal, principal, centers, rotations = cal
    track_ids, views, pixels = full
    camera_count = len(centers)
    active = np.isfinite(centers).all(1) & np.isfinite(rotations).all((1, 2))
    rows = compact(active, track_ids, views)
    if not len(rows):
        raise ValueError("No common landmarks for camera validation.")
    ids = np.unique(track_ids[rows], return_inverse=True)[1].astype("i4")
    selected_views = views[rows]
    points, errors, ray, first = patches.local_rays(
        ids, selected_views, pixels[rows], centers, rotations, focal, principal
    )
    swing = np.maximum.reduceat(norm(ray - ray[first][ids]), first)
    count = np.diff(np.r_[first, len(ids)])
    inside = errors < 5.0
    quality = (np.add.reduceat(inside.astype("i4"), first) >= np.maximum(3, count * 0.6)) & (
        swing >= 0.01
    )
    ok = inside & quality[ids]
    incidence = csr_matrix(
        (np.ones(ok.sum(), np.int32), (selected_views[ok], ids[ok])),
        shape=(camera_count, len(points)),
    )
    support = (incidence @ incidence.T).toarray()
    hits = support.diagonal().copy()
    np.fill_diagonal(support, 0)
    if not hits.any():
        raise ValueError("The initial camera groups do not triangulate reliably.")
    # Retain lower-resolution scans with inherently smaller feature banks.
    threshold = int(np.clip(round(0.07 * np.median(hits[hits > 0])), 12, 80))
    _, labels = connected_components(csr_matrix(support >= threshold), directed=False)
    strongest = labels == np.bincount(labels).argmax()
    strongest &= active
    audit = dict(
        initial=int(active.sum()),
        threshold=threshold,
        supported=int(strongest.sum()),
        provisional_observations=hits,
        excluded=np.flatnonzero(~strongest),
    )
    if strongest.sum() < 8:
        raise ValueError(
            "Fewer than eight cameras agree on the same geometry. Review the lens and the scan overlap."
        )
    return strongest, audit


def balanced_landmarks(track_ids, views, pixels, cal, per=54):
    """Reserve spatially diverse support in each camera before merging track IDs."""
    focal, principal, centers, rotations = cal
    start = np.r_[0, np.flatnonzero(np.diff(track_ids)) + 1]
    count = np.diff(np.r_[start, len(track_ids)])
    ray = unit(
        np.einsum(
            "ni,nij->nj",
            np.c_[(pixels - principal) / focal, np.ones(len(track_ids))],
            rotations[views],
        )
    )
    swing = np.maximum.reduceat(norm(ray - ray[start][track_ids]), start)
    strength = np.log1p(np.minimum(12, count)) * (np.minimum(0.30, swing) + 0.015) ** 0.3
    eligible = (count >= 3) & (swing > 0.005) & (swing < 1.76)
    width, height = np.maximum(2 * principal, 1.0)
    cell = (views * 7 + np.clip((pixels[:, 1] * 7 // height).astype("i4"), 0, 6)) * 6 + np.clip(
        (pixels[:, 0] * 6 // width).astype("i4"), 0, 5
    )

    def choose(mask, quota):
        """Round-robin across occupied cells per view, breaking ties by angular support."""
        candidates = np.flatnonzero(mask[track_ids])
        if not len(candidates):
            return np.empty(0, "i4")
        ordered = candidates[np.lexsort((-strength[track_ids[candidates]], cell[candidates]))]
        positions = np.arange(len(ordered))
        spatial_rank = positions - np.maximum.accumulate(
            np.where(np.r_[True, np.diff(cell[ordered]) != 0], positions, 0)
        )
        ordered = ordered[np.lexsort((-strength[track_ids[ordered]], spatial_rank, views[ordered]))]
        rank = positions - np.maximum.accumulate(
            np.where(np.r_[True, np.diff(views[ordered]) != 0], positions, 0)
        )
        return track_ids[ordered[rank < quota]]

    distant = (views[start + count - 1] - views[start]) >= max(14, len(centers) // 10)
    marks = np.unique(np.r_[choose(eligible, per), choose(eligible & distant, 18)])
    if not len(marks):
        raise ValueError("The camera groups do not have enough measurable parallax.")
    ids = np.repeat(np.arange(len(marks)), count[marks])
    rows = np.flatnonzero(np.isin(track_ids, marks))
    points, errors, _, first = patches.local_rays(
        ids, views[rows], pixels[rows], centers, rotations, focal, principal
    )
    stable = np.add.reduceat((errors < 100).astype("i4"), first) >= 3
    keep = stable[ids]
    return (
        points[stable],
        np.cumsum(stable, dtype="i4")[ids[keep]] - 1,
        views[rows][keep],
        pixels[rows][keep],
    )


def adjust(cal, active, full, steps):
    """Bounded solve with the existing native angular optimizer and its original minimum."""
    active = active.copy()
    for attempt in range(3):
        source_ids, tracks, _ = subset(active, full)
        if len(source_ids) < 8:
            break
        base = restrict(cal, source_ids)
        points, point_ids, view_ids, pixels = balanced_landmarks(*tracks, base)
        count = np.bincount(view_ids, minlength=len(source_ids))
        under_supported = source_ids[count < MIN_MARKS]
        if not len(under_supported):
            fit, trace = native.global_adjustment(base, points, point_ids, view_ids, pixels, steps)
            centers, rotations = cal[2].copy(), cal[3].copy()
            centers[source_ids], rotations[source_ids] = fit[2:]
            result = (cal[0], cal[1], centers, rotations)
            audit = dict(
                images=len(source_ids),
                tracks=len(points),
                observations=len(view_ids),
                minimum=int(count.min()),
                trace=trace,
            )
            return result, active, audit
        active[under_supported] = False
    raise ValueError("Too little spatially distributed support for a stable camera solution.")


def resection(points, uv, f, p):
    """Estimate and refine one pose from verified 3D points and observed image positions."""
    intrinsics = np.array([[f, 0.0, p[0]], [0.0, f, p[1]], [0.0, 0.0, 1.0]])
    object_points = np.ascontiguousarray(points, dtype="f8")
    image_points = np.ascontiguousarray(uv, dtype="f8")
    try:
        ok, r, t, consensus = cv.solvePnPRansac(
            object_points,
            image_points,
            intrinsics,
            None,
            iterationsCount=180,
            reprojectionError=6.0,
            confidence=0.999,
            flags=cv.SOLVEPNP_EPNP,
        )
        if not ok or consensus is None or len(consensus) < 8:
            return
        inliers = consensus.ravel()
        for limit in (6.0, 4.0, 4.0):
            if len(inliers) < 8:
                return
            r, t = cv.solvePnPRefineLM(
                object_points[inliers], image_points[inliers], intrinsics, None, r, t
            )
            R = cv.Rodrigues(r)[0]
            C = -R.T @ t.ravel()
            Q = (object_points - C) @ R.T
            err = norm(Q[:, :2] * f / np.maximum(Q[:, 2:], 1.0e-12) + p - image_points)
            inliers = np.flatnonzero((Q[:, 2] > 0) & (err <= limit))
        if len(inliers) < 12 or not np.isfinite(C).all() or not np.isfinite(R).all():
            return
        return C, R, inliers, err
    except cv.error:
        return


def recover(cal, active, full, rounds=18):
    """Recover missing cameras in waves using only points anchored before each wave."""
    focal, principal, centers, rotations = cal
    track_ids, view_ids, pixels = full
    centers = centers.copy()
    rotations = rotations.copy()
    active = active.copy()
    records = []
    for wave in range(rounds):
        candidates = np.flatnonzero(~active[view_ids])
        if not len(candidates):
            break
        need = np.zeros(track_ids[-1] + 1, bool)
        need[track_ids[candidates]] = True
        kept = np.flatnonzero(active[view_ids] & need[track_ids])
        qualified = need & (np.bincount(track_ids[kept], minlength=len(need)) >= 2)
        kept = kept[qualified[track_ids[kept]]]
        candidates = candidates[qualified[track_ids[candidates]]]
        if not len(kept):
            break
        remap = np.cumsum(qualified, dtype="i4") - 1
        ids = remap[track_ids[kept]]
        landmarks, errors, ray, first = patches.local_rays(
            ids, view_ids[kept], pixels[kept], centers, rotations, focal, principal
        )
        count = np.diff(np.r_[first, len(ids)])
        swing = np.maximum.reduceat(norm(ray - ray[first][ids]), first)
        inside = np.add.reduceat((errors < 3.5).astype(int), first)
        rms = np.sqrt(np.add.reduceat(np.minimum(errors, 25.0) ** 2, first) / count)
        good = (inside >= np.maximum(2, count * 0.6)) & (rms < 4.0) & (swing > 0.005)
        pool = candidates[good[remap[track_ids[candidates]]]]
        proposals = []
        for camera_id in np.unique(view_ids[pool]):
            rows = pool[view_ids[pool] == camera_id]
            if len(rows) < 18:
                continue
            points = landmarks[remap[track_ids[rows]]]
            observed = pixels[rows]
            answer = resection(points, observed, focal, principal)
            if answer is None:
                continue
            center, rotation, inliers, residuals = answer
            span = np.ptp(observed[inliers], axis=0)
            if (
                len(inliers) < min(35, max(16, len(rows) * 0.29))
                or np.prod(span / np.maximum(principal * 2, 1.0)) < 0.022
                or np.median(residuals[inliers]) > 2.7
                or (len(inliers) < 0.25 * len(residuals) and len(inliers) < 70)
            ):
                continue
            proposals.append(
                (
                    int(camera_id),
                    center,
                    rotation,
                    len(inliers),
                    len(rows),
                    float(np.median(residuals[inliers])),
                )
            )
        if not proposals:
            break
        # Do not use any camera placed in this wave as support until the next pass.
        threshold = 50 if max(x[3] for x in proposals) > 100 else 16
        for camera_id, center, rotation, inlier_count, candidate_count, median_px in proposals:
            if inlier_count < threshold:
                continue
            centers[camera_id] = center
            rotations[camera_id] = rotation
            active[camera_id] = True
            records.append(
                dict(
                    index=camera_id,
                    wave=wave + 1,
                    inliers=inlier_count,
                    candidates=candidate_count,
                    median_px=median_px,
                )
            )
    return (focal, principal, centers, rotations), active, records


def refine(cal, active, full, trace):
    """Audit every camera before passing buffers to the fixed-size native worker."""
    rejected = []
    for attempt in range(3):
        source_ids, tracks, _ = subset(active, full)
        before = restrict(cal, source_ids)
        ids, points, point_ids, view_ids, pixels = refinement.distribute(
            *tracks, before, audit_support=True
        )
        counts = np.bincount(view_ids, minlength=len(source_ids))
        under_supported = source_ids[counts < MIN_MARKS]
        if not len(under_supported):
            break
        active = active.copy()
        active[under_supported] = False
        rejected.extend(under_supported.tolist())
    else:
        raise ValueError("Repeated loss of spatial support. Check for a cut or a change of lens.")
    raw = health.inspect(before, *tracks, trace)
    refined, polish = native.polish(before, points, point_ids, view_ids, pixels)
    checked = health.inspect(refined, *tracks, trace)
    # Both sets of poses are evaluated against the same unfiltered set of tracks.
    # Use the angular fit when pixel polish breaks the original geometric checks.
    choose_refined = bool(checked["ok"] or not raw["ok"])
    final = refined if choose_refined else before
    signal = checked if choose_refined else raw
    centers, rotations = cal[2].copy(), cal[3].copy()
    centers[source_ids], rotations[source_ids] = final[2:]
    report = dict(
        before=raw,
        after=checked,
        used_pixel_fit=choose_refined,
        removed=rejected,
        tracks=len(ids),
        observations=len(view_ids),
        minimum=int(counts.min()),
        steps=polish,
    )
    return (cal[0], cal[1], centers, rotations), active, signal, report
