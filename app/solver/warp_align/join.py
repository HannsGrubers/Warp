"""Estimate overlap constraints and solve group similarities together."""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .support import norm, proper


def fit(target, source, weights, rotation=None):
    """Fit the weighted similarity that maps source rows into the target frame."""
    # Batched weighted map B --> A.
    weights = weights / np.maximum(weights.sum(-1, keepdims=True), 1.0e-15)
    target_mean = (target * weights[..., None]).sum(-2)
    source_mean = (source * weights[..., None]).sum(-2)
    target_offsets = target - target_mean[..., None, :]
    source_offsets = source - source_mean[..., None, :]
    rotation_matrix = (
        proper(np.swapaxes(target_offsets * weights[..., None], -1, -2) @ source_offsets)
        if rotation is None
        else rotation
    )
    rotated = source_offsets @ np.swapaxes(rotation_matrix, -1, -2)
    scale = ((target_offsets * rotated).sum(-1) * weights).sum(-1) / np.maximum(
        1e-12, ((source_offsets * source_offsets).sum(-1) * weights).sum(-1)
    )
    scale = np.clip(scale, 0.05, 20)
    translation = (
        target_mean - scale[..., None] * (rotation_matrix @ source_mean[..., None])[..., 0]
    )
    return rotation_matrix, scale, translation, target_mean, source_mean


def relative(a, b, rng):
    """Estimate a transform from patch b to a, or reject an unreliable overlap.

    At least nine shared landmark IDs are needed even when cameras overlap.
    Shared rotations constrain the fit. With only landmarks, sampled triples
    supply candidate similarities for the robust reweighting loop.
    """
    shared, ia, ib = np.intersect1d(a["cam"], b["cam"], assume_unique=True, return_indices=True)
    ids, i, j = np.intersect1d(a["ids"], b["ids"], assume_unique=True, return_indices=True)
    shared_count = len(shared)
    total = len(ids)
    if total < 9:
        return
    landmark_weights = np.sqrt(a["weight"][i] * b["weight"][j])
    if total > 144:
        ix = np.argpartition(-landmark_weights, 143)[:144]
        i = i[ix]
        j = j[ix]
        landmark_weights = landmark_weights[ix]
    landmark_weights = np.maximum(landmark_weights, 0.04)
    target = a["X"][i]
    source = b["X"][j]
    sampled = len(target)
    base_weights = landmark_weights.copy()
    # Shared cameras supply strong rotation and scale checks. A second route
    # uses only common landmark coordinates when the two groups share no camera.
    if shared_count:
        dirs = a["R"][ia].transpose(0, 2, 1) @ b["R"][ib]
        camera_rotation = proper(dirs.sum(0))
        target = np.vstack((target, a["C"][ia]))
        source = np.vstack((source, b["C"][ib]))
        base_weights = np.r_[
            landmark_weights, np.full(shared_count, 0.55 * landmark_weights.sum() / shared_count)
        ]
        rotation, scale, translation, _, _ = fit(target, source, base_weights, camera_rotation)
    else:
        samples = rng.integers(0, sampled, (50, 3))
        trial_rotations, trial_scales, trial_offsets, _, _ = fit(
            target[samples], source[samples], base_weights[samples]
        )
        distort = (
            norm(
                (source @ trial_rotations.transpose(0, 2, 1)) * trial_scales[:, None, None]
                + trial_offsets[:, None, :]
                - target
            )
            / np.sqrt(trial_scales)[:, None]
        )
        best = np.argmax((base_weights[None] / (1 + (distort / 0.025) ** 2)).sum(1))
        rotation, scale, translation = (
            trial_rotations[best],
            trial_scales[best],
            trial_offsets[best],
        )
    for lim in (0.065, 0.032, 0.016, 0.009):
        errors = norm((source @ rotation.T) * scale + translation - target) / np.sqrt(scale)
        robust_weights = base_weights / (1 + (errors / lim) ** 2)
        rotation, scale, translation, target_mean, source_mean = fit(
            target, source, robust_weights, camera_rotation if shared_count else None
        )
    errors = norm((source @ rotation.T) * scale + translation - target) / np.sqrt(scale)
    inside = errors[:sampled] < 0.035
    inlier_count = int(inside.sum())
    if inlier_count < max(8, int(0.30 * sampled)) or not 0.07 < scale < 14:
        return
    if shared_count and np.median(errors[sampled:]) > 0.04:
        return
    width = float(np.median(norm(target[:sampled][inside] - target_mean)) / np.sqrt(scale))
    if not shared_count and width < 0.035:
        return
    med = float(np.median(errors[:sampled][inside]))
    quality = np.sqrt(a["quality"] * b["quality"])
    quality *= min(1.0, np.sqrt(inlier_count / 80.0)) / (1 + (med / 0.010) ** 2)
    quality *= 1.0 + min(shared_count, 4) * 0.65 if shared_count else 0.65
    if not shared_count:
        quality *= min(1.0, width / 0.2)
    return dict(
        Q=rotation,
        s=float(scale),
        t=translation,
        a=target_mean,
        b=source_mean,
        weight=float(quality),
        ncam=shared_count,
        npts=total,
        sampled=sampled,
        inliers=inlier_count,
        med=med,
        span=width,
    )


def edges(patches, ncam, patch_cap=9):
    """Limit expensive similarity fits to strong or potentially connecting overlaps."""
    patch_count = len(patches)

    def overlap(field):
        patch_ids = np.concatenate([np.full(len(p[field]), i) for i, p in enumerate(patches)])
        entity_ids = np.concatenate([p[field] for p in patches])
        incidence = csr_matrix((np.ones(len(entity_ids), np.int32), (patch_ids, entity_ids)))
        counts = (incidence @ incidence.T).toarray()
        np.fill_diagonal(counts, 0)
        return counts

    shared_cameras = overlap("cam")
    shared_points = overlap("ids")
    pairs = set()
    # Preserve the strongest external ties for every shared-camera component.
    _, labels = connected_components(csr_matrix(shared_cameras >= 2), directed=False)
    for i in range(patch_count):
        for mask, k in (
            (shared_cameras[i] > 0, patch_cap),
            (shared_cameras[i] == 0, 5),
            (labels != labels[i], 4),
        ):
            rank = np.where(
                mask & (shared_points[i] >= 9), shared_points[i] + shared_cameras[i] * 130, -1
            )
            for j in np.argsort(-rank, kind="stable")[:k]:
                if rank[j] >= 0:
                    pairs.add(tuple(sorted((i, int(j)))))
    links = []
    rng = np.random.default_rng(65201)
    for i, j in sorted(pairs):
        edge = relative(patches[i], patches[j], rng)
        if edge is not None:
            links.append(dict(i=i, j=j, **edge))
    return links


def connectivity(patches, links, shared=False):
    """Return graph components ordered by distinct cameras covered, largest first."""
    patch_count = len(patches)
    included = [e for e in links if not shared or e["ncam"] > 0]
    adjacency = csr_matrix(
        (np.ones(len(included)), ([e["i"] for e in included], [e["j"] for e in included])),
        shape=(patch_count, patch_count),
    )
    component_count, labels = connected_components(adjacency, directed=False)
    groups = []
    for j in range(component_count):
        members = np.flatnonzero(labels == j)
        cameras = np.unique(np.concatenate([patches[i]["cam"] for i in members]))
        groups.append(dict(patches=members, cameras=cameras))
    return sorted(groups, key=lambda g: len(g["cameras"]), reverse=True)


def tree(patches, links):
    """Seed a shared frame by repeatedly taking the strongest edge leaving the placed set."""
    patch_count = len(patches)
    rotations = np.tile(np.eye(3), (patch_count, 1, 1))
    scales = np.ones(patch_count)
    translations = np.zeros((patch_count, 3))
    i, j = np.array([[e["i"], e["j"]] for e in links]).T
    weights = np.array([e["weight"] for e in links])
    root = int(np.bincount(np.r_[i, j], weights=np.r_[weights, weights]).argmax())
    placed = np.zeros(patch_count, bool)
    placed[root] = True
    used = []
    while not placed.all():
        choices = np.where(placed[i] != placed[j], weights, -1)
        k = int(choices.argmax())
        if choices[k] < 0:
            raise ValueError("disconnected similarity graph")
        used.append(k)
        parent, child = i[k], j[k]
        rotation, scale, translation = links[k]["Q"], links[k]["s"], links[k]["t"]
        # An edge carries the child-to-parent transform. Reverse all three parts if needed.
        if not placed[parent]:
            parent, child = child, parent
            rotation = rotation.T
            scale = 1 / scale
            translation = -scale * rotation @ translation
        rotations[child] = rotations[parent] @ rotation
        scales[child] = scales[parent] * scale
        translations[child] = (
            translations[parent] + scales[parent] * rotations[parent] @ translation
        )
        placed[child] = True
    return (rotations, scales, translations), root, used


def skew(v):
    """Build cross-product matrices for a batch of three-vectors."""
    out = np.zeros((len(v), 3, 3))
    x, y, z = v.T
    out[:, 0, 1] = -z
    out[:, 1, 0] = z
    out[:, 0, 2] = y
    out[:, 2, 0] = -y
    out[:, 1, 2] = -x
    out[:, 2, 1] = x
    return out


def synchronize(base, links, root, rounds=12):
    """Refine patch similarities using the entire link graph, including loops.

    The state for one patch has rotation (3), log scale (1), translation (3).
    Each edge compares the same physical centroid expressed in both frames.
    The root patch stays fixed to eliminate the global similarity ambiguity.
    """
    # One unknown proper rotation, positive scale and translation per patch.
    # Correct the log scale ratio, the relative frame rotation and the world
    # positions of the same weighted centroid at the two ends of each edge.
    rotations, scales, translations = [x.copy() for x in base]
    patch_count = len(scales)
    edge_count = len(links)
    i, j = np.array([[e["i"], e["j"]] for e in links]).T
    A, B, edge_rotations, scale_ratios, weights = [
        np.array([e[k] for e in links]) for k in ("a", "b", "Q", "s", "weight")
    ]
    log = []
    left_columns = 7 * i[:, None] + np.arange(7)
    right_columns = 7 * j[:, None] + np.arange(7)
    row = np.repeat(np.arange(7 * edge_count), 14)
    col = np.repeat(np.c_[left_columns, right_columns], 7, axis=0).ravel()
    # Remove the seven root columns rather than constraining an arbitrary world scale.
    keep = np.delete(np.arange(7 * patch_count), np.arange(7 * root, 7 * root + 7))
    for k in range(rounds + 1):
        rotation_error = Rotation.from_matrix(
            rotations[i] @ edge_rotations @ rotations[j].transpose(0, 2, 1)
        ).as_rotvec()
        log_scale_error = np.log(scales[i] * scale_ratios / scales[j])
        ri = scales[i, None] * np.einsum("nij,nj->ni", rotations[i], A)
        rj = scales[j, None] * np.einsum("nij,nj->ni", rotations[j], B)
        translation_error = translations[i] + ri - translations[j] - rj
        depth = np.sqrt(scales[i] * scales[j])
        rhs = np.column_stack((rotation_error, log_scale_error, translation_error))
        scale = np.column_stack(
            (
                np.full((edge_count, 3), 1 / 0.012),
                np.full(edge_count, 1 / 0.06),
                np.broadcast_to(1 / (0.012 * depth[:, None]), (edge_count, 3)),
            )
        )
        energy = norm(rhs * scale)
        log.append(
            dict(
                iteration=k,
                p50=np.median(energy),
                p90=np.percentile(energy, 90),
                angle_deg=np.median(norm(rotation_error)) * 180 / np.pi,
                relative_scale=np.median(abs(log_scale_error)),
                center=np.median(norm(translation_error) / depth),
            )
        )
        if k == rounds:
            break
        cutoff = max(1.0, 5.0 * 0.67**k)
        row_weights = scale * np.sqrt(weights / (1 + (energy / cutoff) ** 2))[:, None]
        # Each seven-row residual touches only two blocks of seven unknowns.
        jacobian = np.zeros((edge_count, 7, 14))
        jacobian[:, :, :7] = -np.eye(7)
        jacobian[:, :, 7:] = np.eye(7)
        jacobian[:, 4:, :3] = skew(ri)
        jacobian[:, 4:, 3] = -ri
        jacobian[:, 4:, 7:10] = -skew(rj)
        jacobian[:, 4:, 10] = rj
        design = coo_matrix(
            ((row_weights[:, :, None] * jacobian).ravel(), (row, col)),
            shape=(7 * edge_count, 7 * patch_count),
        ).tocsr()[:, keep]
        normal_matrix = (design.T @ design).tocsc()
        normal_matrix.setdiag(normal_matrix.diagonal() + 1.0e-8)
        increment = np.zeros(7 * patch_count)
        increment[keep] = spsolve(normal_matrix, design.T @ (rhs * row_weights).ravel())
        updates = increment.reshape(-1, 7)
        rotations = Rotation.from_rotvec(updates[:, :3]).as_matrix() @ rotations
        # Exponentiate the bounded log increment so patch scales stay positive.
        scales *= np.exp(np.clip(updates[:, 3], -0.5, 0.5))
        translations += updates[:, 4:]
    return (rotations, scales, translations), log, energy


def fuse(patches, transforms, view_count):
    """Fuse duplicate camera estimates robustly. Leave uncovered centers as NaN for recovery."""
    # Robust consensus over duplicate camera estimates. Keep track of spread.
    rotations, scales, translations = transforms
    estimates = [[] for _ in range(view_count)]
    for k, p in enumerate(patches):
        world_centers = scales[k] * p["C"] @ rotations[k].T + translations[k]
        world_rotations = p["R"] @ rotations[k].T
        for i, view_id in enumerate(p["cam"]):
            estimates[view_id].append(
                (
                    world_centers[i],
                    world_rotations[i],
                    p["quality"] / (0.5 + p["err"][i]),
                    scales[k],
                )
            )
    centers = np.full((view_count, 3), np.nan)
    orientations = np.tile(np.eye(3), (view_count, 1, 1))
    report = []
    for view_id, choices in enumerate(estimates):
        if not choices:
            report.append(dict(id=view_id, estimates=0))
            continue
        center_votes, rotation_votes, confidence, local_scales = [
            np.array(q) for q in zip(*choices)
        ]
        center = np.median(center_votes, axis=0)
        rot = proper(rotation_votes.mean(0))
        for scale in (0.05, 0.02, 0.01):
            distance = np.sqrt(
                (norm(center_votes - center) / np.median(local_scales)) ** 2
                + ((rotation_votes - rot) ** 2).sum((1, 2)) * 0.5
            )
            weight = confidence / (1 + (distance / scale) ** 2)
            center = np.average(center_votes, axis=0, weights=weight)
            rot = proper(np.average(rotation_votes, axis=0, weights=weight))
        centers[view_id] = center
        orientations[view_id] = rot
        report.append(
            dict(id=view_id, estimates=len(center_votes), disagreement=float(np.median(distance)))
        )
    return centers, orientations, report
