"""Reciprocal inverse-depth tests on contested image components only."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .support import norm, write


def incident(a, b, views, xy, camera_model):
    """Estimate inverse depth in both directions and return a consistency mask and quality score."""
    # Both directed edges are evaluated simultaneously. Unknown is reciprocal
    # optical-axis depth for each source pixel, independent of any solved point.
    focal, principal, centers, rotations = camera_model
    x = (xy - principal) / focal
    ray = np.einsum("ni,nij->nj", np.c_[x, np.ones(len(x))], rotations[views])
    source = np.r_[a, b]
    target = np.r_[b, a]
    rotated_ray = np.einsum("nij,nj->ni", rotations[views[target]], ray[source])
    baseline = np.einsum(
        "nij,nj->ni", rotations[views[target]], centers[views[source]] - centers[views[target]]
    )
    g = rotated_ray[:, :2] - x[target] * rotated_ray[:, 2:]
    h = baseline[:, :2] - x[target] * baseline[:, 2:]
    z = rotated_ray[:, 2]
    w = baseline[:, 2]
    hh = (h * h).sum(1)
    gh = (g * h).sum(1)
    gg = (g * g).sum(1)

    # Recover a broadly supported local inverse depth with the same noise
    # scale in every target even if the depth changes considerably.
    def collect(values):
        return np.bincount(source, weights=values, minlength=len(views))

    ok = hh > 1.0e-14
    weights = ok.astype(float)
    for width in (12.0, 6.0, 3.0, None):
        inverse_depth = -collect(weights * gh) / np.maximum(collect(weights * hh), 1e-15)
        r = inverse_depth[source]
        denominator = z + r * w
        squared_offset = np.maximum(0.0, gg + r * (2 * gh + r * hh))
        if width:
            weights = ok / np.maximum(1e-10, denominator**2 + (focal / width) ** 2 * squared_offset)
    residual = np.where(
        (denominator > 0.0) & (r > 0.0) & ok,
        focal * np.sqrt(squared_offset) / np.maximum(denominator, 1e-12),
        np.inf,
    )
    spacing = np.minimum(1.0, np.maximum(r, 0.0) * np.sqrt(hh) / np.maximum(0.1, denominator))
    pair_count = len(a)
    best = np.minimum(residual[:pair_count], residual[pair_count:])
    worst = np.maximum(residual[:pair_count], residual[pair_count:])
    use = (best <= 4.0) & (worst <= 8.0)
    leverage = np.minimum(spacing[:pair_count], spacing[pair_count:])
    # Favor unequivocal distant connections, then fill links from nearer views.
    quality = np.sqrt(np.minimum(leverage, 0.15) + 0.005) / (
        1.0 + (best / 2.0) ** 2 + (worst / 4.0) ** 2
    )
    return use, quality


def contested(edges, view, xy, cal):
    """Merge reliable edges in score order, disallowing two observations from one camera."""
    if not edges.size:
        return (
            np.array([], np.int32),
            np.array([], np.int64),
            dict(count=0, retained=0, collisions=0),
        )
    nodes, local = np.unique(edges, return_inverse=True)
    a, b = local.reshape(2, -1)
    take, quality = incident(a, b, view[nodes], xy[nodes], cal)
    eligible = np.flatnonzero(take)
    rank = eligible[np.argsort(-quality[eligible], kind="stable")]
    # A bit per view makes a duplicate-camera test a single intersection.
    view_bits = [1 << int(v) for v in view[nodes]]
    parent = list(range(len(nodes)))
    size = [1] * len(nodes)

    def find(a):
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    conflicts = 0
    for i, j in zip(a[rank].tolist(), b[rank].tolist()):
        x = find(i)
        y = find(j)
        if x == y:
            continue
        if view_bits[x] & view_bits[y]:
            conflicts += 1
            continue
        if size[x] < size[y]:
            x, y = y, x
        parent[y] = x
        size[x] += size[y]
        view_bits[x] |= view_bits[y]
    roots = np.fromiter((find(i) for i in range(len(nodes))), np.int32, len(nodes))
    yes = np.bincount(roots)[roots] >= 3
    row = np.argsort(roots[yes], kind="stable")
    track_ids = np.unique(roots[yes], return_inverse=True)[1][row].astype("i4")
    chosen = nodes[yes][row]
    return track_ids, chosen, dict(count=len(a), retained=len(eligible), collisions=conflicts)


def parts(edges, views):
    """Separate tracks with three or more views, conflicting components and isolated pairs."""
    graph = coo_matrix((np.ones(edges.shape[1], np.uint8), edges), shape=(len(views),) * 2)
    _, labels_by_point = connected_components(graph, directed=False)
    order = np.argsort(labels_by_point, kind="stable")
    sorted_labels = labels_by_point[order]
    count = np.bincount(labels_by_point)
    # The original flat keypoints are grouped by view. Stable sorting by
    # component therefore puts duplicate observations in adjacent rows.
    conflicts = np.unique(
        sorted_labels[1:][(np.diff(sorted_labels) == 0) & (np.diff(views[order]) == 0)]
    )
    ambiguous = np.zeros(len(count), bool)
    ambiguous[conflicts] = True

    def labels(mask):
        keep = order[mask[sorted_labels]]
        t = mask.cumsum(dtype=np.int32)[labels_by_point[keep]] - 1
        return t, keep

    return (
        labels((~ambiguous) & (count >= 3)),
        edges[:, ambiguous[labels_by_point[edges[0]]]],
        labels((~ambiguous) & (count == 2)),
        labels_by_point,
        dict(
            ambiguous=int(len(conflicts)),
            short=int((count < 3).sum()),
            tracks=int(((~ambiguous) & (count >= 3)).sum()),
        ),
    )


def pairs(track_ids, views, pixels, cal):
    """Intersect two rays and require positive depth, parallax and agreement at both endpoints."""
    # Equal constraints for both directions. Require a visibly useful baseline.
    focal, principal, centers, rotations = cal
    assert np.all(np.diff(track_ids)[::2] == 0) and len(track_ids) % 2 == 0
    directions = np.einsum(
        "ni,nij->nj", np.c_[(pixels - principal) / focal, np.ones(len(pixels))], rotations[views]
    )
    directions /= np.maximum(1e-14, norm(directions)[:, None])
    a, b = directions[::2], directions[1::2]
    cosine = np.sum(a * b, axis=1)
    length = centers[views[1::2]] - centers[views[::2]]
    x = np.sum(a * length, axis=1)
    y = np.sum(b * length, axis=1)
    r = (x - cosine * y) / np.maximum(1.0 - cosine**2, 1.0e-12)
    s = (cosine * x - y) / np.maximum(1.0 - cosine**2, 1.0e-12)
    points = (centers[views[::2]] + centers[views[1::2]] + a * r[:, None] + b * s[:, None]) * 0.5
    camera_points = np.einsum(
        "nij,nj->ni", rotations[views], np.repeat(points, 2, axis=0) - centers[views]
    )
    errors = norm(
        camera_points[:, :2] * focal / np.maximum(1.0e-12, camera_points[:, 2:])
        + principal
        - pixels
    )
    good = (
        (cosine <= np.cos(np.deg2rad(1.5)))
        & (camera_points[:, 2].reshape(-1, 2).min(1) > 0.0)
        & (errors.reshape(-1, 2).max(1) <= 1.5)
    )
    mask = np.repeat(good, 2)
    return (
        track_ids[mask][::2],
        points[good],
        np.repeat(np.arange(int(good.sum()), dtype=np.int32), 2),
        views[mask],
        pixels[mask],
    )


def sample(
    track_ids,
    views,
    observations,
    cal,
    placed_ids,
    view_count,
    extra,
    mask,
    fy,
    pose_folder,
    base_count,
):
    """Return one compact point-normal system, preserving training exclusions."""
    from . import matching, refinement

    fx, principal, _centers, _rotations = cal
    frames, sensor_pixels, conflicted_edges, two_view_tracks, component_ids, ratio = extra
    placed = np.zeros(view_count, bool)
    placed[placed_ids] = True
    local = np.searchsorted(placed_ids, frames)
    metric = (sensor_pixels - principal) * [1.0, fx / fy] + principal if fx != fy else sensor_pixels
    info = dict(conflict_fraction=ratio, recover=bool(ratio >= 0.5), added=0, extra_pixels=0)
    next_track_id = base_count
    extra_indices = []
    extra_ids = []
    # The costly conflict repair is reserved for graphs dominated by ambiguous links.
    if ratio >= 0.5 and conflicted_edges.size:
        # A full contested component is disqualified if it touches a reserved
        # feature. This check precedes depth estimation even on partial series.
        if mask is not None:
            nodes = np.unique(conflicted_edges)
            ids = np.unique(component_ids[nodes], return_inverse=True)[1]
            ok, _ = matching.quarantine(
                mask, ids, frames[nodes], sensor_pixels[nodes], view_count, allow_empty=True
            )
            allowed = np.zeros(len(frames), bool)
            allowed[nodes] = ok
            conflicted_edges = conflicted_edges[:, allowed[conflicted_edges].all(0)]
        conflicted_edges = conflicted_edges[:, placed[frames[conflicted_edges]].all(0)]
        local_labels, feature_rows, details = contested(conflicted_edges, local, metric, cal)
        info["resolution"] = details
        if len(feature_rows):
            ids = local_labels + next_track_id
            track_ids = np.r_[track_ids, ids]
            views = np.r_[views, local[feature_rows]]
            observations = np.vstack([observations, metric[feature_rows]])
            info.update(added=int(local_labels[-1]) + 1, extra_pixels=len(feature_rows))
            extra_indices.append(feature_rows)
            extra_ids.append(ids)
            next_track_id = int(ids[-1]) + 1
    ids, points, compact_tracks, view_ids, pixels = refinement.distribute(
        track_ids, views, observations, cal
    )
    info["multi_tracks"] = len(ids)
    info["multi_observations"] = len(view_ids)
    # Uncontested two-image observations are kept out of the initializer
    # and the sparse seed. Both endpoints must pass all geometric checks.
    _, feature_rows = two_view_tracks
    use = placed[frames[feature_rows]].reshape(-1, 2).all(1).repeat(2)
    feature_rows = feature_rows[use]
    local_labels = np.repeat(np.arange(len(feature_rows) // 2, dtype=np.int32), 2)
    if len(feature_rows) and mask is not None:
        ok, _ = matching.quarantine(
            mask,
            local_labels,
            frames[feature_rows],
            sensor_pixels[feature_rows],
            view_count,
            allow_empty=True,
        )
        feature_rows = feature_rows[ok]
        local_labels = local_labels[ok]
    info["pair_tracks"] = 0
    if len(feature_rows):
        retained, pair_points, pair_ids, pair_views, pair_pixels = pairs(
            local_labels, local[feature_rows], metric[feature_rows], cal
        )
        if len(retained):
            feature_rows = feature_rows[np.isin(local_labels, retained)]
            new_pair_ids = np.arange(len(pair_points), dtype=np.int32) + next_track_id
            extra_indices.append(feature_rows)
            extra_ids.append(new_pair_ids.repeat(2))
            compact_tracks = np.r_[compact_tracks, pair_ids + len(points)]
            view_ids = np.r_[view_ids, pair_views]
            pixels = np.vstack([pixels, pair_pixels])
            ids = np.r_[ids, new_pair_ids]
            points = np.vstack([points, pair_points])
            info["pair_tracks"] = len(pair_points)
    feature_rows = np.concatenate(extra_indices) if extra_indices else np.empty(0, int)
    labels = np.concatenate(extra_ids) if extra_ids else np.empty(0, np.int32)
    assert len(feature_rows) == len(labels)
    np.savez(
        pose_folder / "extra.npz",
        track=labels,
        key=feature_rows,
        view=frames[feature_rows],
        xy=sensor_pixels[feature_rows],
    )
    write(pose_folder / "reciprocal.json", info)
    return ids, points, compact_tracks, view_ids, pixels
