"""Solve relative positions from angular distances between rays.

The decoder chooses an arbitrary basis per camera. Pairwise unit-ray chord
lengths survive rotation, so fitting the reference radii needs no prior
world orientation. patches.orientations recovers the missing rotations.
"""

from time import perf_counter

import numpy as np


def norm(x):
    """Euclidean length for the final array axis."""
    return np.sqrt(np.einsum("...k,...k->...", x, x))


def unit(x):
    """Normalize directions with a finite denominator for zero-length rows."""
    return x / np.maximum(norm(x)[..., None], 1.0e-15)


def decode(packet):
    """Recover directions in a local frame from the three signed height measurements.

    The six unknown entries of a symmetric metric M satisfy h.T @ M @ h = 1
    for each observed mark. A Cholesky factor maps heights to unit rays.
    """
    directions = np.zeros_like(packet)
    visible = np.isfinite(packet).all(2)
    for heights, rays, mask in zip(packet, directions, visible):
        x, y, z = heights[mask].T
        design = np.stack((x * x, y * y, z * z, 2 * x * y, 2 * y * z, 2 * z * x), axis=1)
        if len(design) < 6:
            raise ValueError("fewer than six visible marks")
        xx, yy, zz, xy, yz, zx = np.linalg.lstsq(design, np.ones(len(design)), rcond=None)[0]
        metric = np.array([[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]])
        rays[mask] = unit(heights[mask] @ np.linalg.cholesky(metric))
    return directions, visible


def pick(directions, valid, count):
    """Choose widely separated IDs from the reference view alone."""
    visible_ids = np.flatnonzero(valid)
    rays = directions[visible_ids]
    if len(visible_ids) < count:
        raise ValueError("too few reference marks")
    farthest = np.argmin(rays @ unit(rays.mean(0)))
    closest_cosine = np.full(len(rays), -np.inf)
    taken = []
    for _ in range(count):
        taken.append(visible_ids[farthest])
        closest_cosine = np.maximum(closest_cosine, rays @ rays[farthest])
        farthest = np.argmin(closest_cosine)
    return np.array(taken)


def radial_mode(directions, mask):
    """Infer a relative near/far pattern without choosing its sign yet.
    Remove common image changes explained by the reference tangent plane.
    Accumulate the repeatable residual over the reference views.
    """
    ref = directions[0]
    mean_ray = unit(ref.mean(0))
    plane = np.column_stack((ref - (ref @ mean_ray)[:, None] * mean_ray, np.ones(len(ref))))
    residual_gram = np.zeros((len(ref), len(ref)))
    for observed, ok in zip(directions[1:], mask[1:]):
        affine_map = np.linalg.lstsq(plane[ok], observed[ok], rcond=None)[0]
        resid = np.where(ok[:, None], observed - plane @ affine_map, 0.0)
        residual_gram += resid @ resid.T
    mode = np.linalg.eigh(residual_gram)[1][:, -1]
    return np.clip((mode - mode.mean()) / max(1.0e-12, mode.std()), -3, 3)


def links(directions, visible):
    """Observed chord lengths 2 sin(theta/2) for visible mark pairs."""
    first, second = np.triu_indices(directions.shape[1], 1)
    return (
        first,
        second,
        norm(directions[:, first] - directions[:, second]),
        visible[:, first] & visible[:, second],
    )


def model(points, centers):
    """Return predicted unit bearings and ranges for every center and mark."""
    offset = points[None] - centers[:, None]
    distance = np.maximum(norm(offset), 1e-10)
    return offset / distance[:, :, None], distance


def residual(rays, i, j, target):
    """Subtract the measured chord length from each predicted chord length."""
    return norm(rays[:, i] - rays[:, j]) - target


def deriv(rays, distance, i, j):
    """Differentiate each chord with respect to its two marks and observing center."""
    left, right = rays[:, i], rays[:, j]
    delta = left - right
    return _chord_derivatives(left, right, delta, norm(delta), distance, i, j)


def _chord_derivatives(left, right, delta, length, distance, i, j):
    """Differentiate an already measured chord, reusing its two indexed ray arrays."""
    span = np.maximum(length, 1.0e-12)[:, :, None]
    axial = delta / span
    di = (axial - left * span * 0.5) / distance[:, i, None]
    dj = (-axial - right * span * 0.5) / distance[:, j, None]
    return di, dj, -di - dj


def loss(err, valid, scale):
    """Sum robust log penalties over visible pairs, preserving the view dimension."""
    return np.sum(np.where(valid, np.log1p((err / scale) ** 2), 0.0), axis=-1)


def fit_template(directions, visible, edges, start, scales):
    """Fit one reference radius per point and three coordinates per other camera.

    Eliminate the independent 3 by 3 center blocks before solving for radii.
    Positive depths, robust weights and a fixed mean radius keep the local
    reconstruction on the correct side of its reference camera at unit scale.
    """
    i, j, target, valid = edges
    view_count, mark_count = visible.shape
    base = directions[0]
    fixed_left, fixed_right = base[i], base[j]
    radii = start / start.mean()
    centers = np.zeros((view_count, 3))
    ix = (np.arange(view_count)[:, None] * mark_count + i).ravel()
    jx = (np.arange(view_count)[:, None] * mark_count + j).ravel()

    def gather(x, y):
        """Accumulate both endpoints of each chord into the view by landmark grid."""
        a = np.bincount(ix, weights=x.ravel(), minlength=view_count * mark_count)
        b = np.bincount(jx, weights=y.ravel(), minlength=view_count * mark_count)
        return (a + b).reshape(view_count, mark_count)

    damping = 0.0003
    log = []
    for width in scales:
        points = radii[:, None] * base
        rays, distance = model(points, centers)
        left, right = rays[:, i], rays[:, j]
        delta = left - right
        length = norm(delta)
        errors = length - target
        cost = loss(errors, valid, width).sum()
        if np.max(np.abs(errors[valid])) < 1e-10:
            break
        weight = valid / (1 + (errors / width) ** 2)
        di, dj, center_jacobian = _chord_derivatives(left, right, delta, length, distance, i, j)
        # Fix the reference camera at the origin. Global scale is removed separately.
        center_jacobian[0] = 0.0
        a = np.einsum("ijk,jk->ij", di, fixed_left)
        b = np.einsum("ijk,jk->ij", dj, fixed_right)
        wa, wb = weight * a, weight * b
        center_blocks = (center_jacobian.transpose(0, 2, 1) * weight[:, None, :]) @ center_jacobian
        center_gradient = np.einsum("mij,mi->mj", center_jacobian, errors * weight)
        radius_block = np.diag(gather(wa * a, wb * b).sum(0))
        radius_block[i, j] = radius_block[j, i] = (wa * b).sum(0)
        cross_blocks = np.stack(
            [gather(wa * q, wb * q) for q in center_jacobian.transpose(2, 0, 1)], axis=-1
        )
        radius_gradient = gather(wa * errors, wb * errors).sum(0)
        accepted = False
        # Retry the same linearization with stronger damping if it does not improve the loss.
        for trial in range(9):
            inverse_blocks = np.linalg.inv(center_blocks + np.eye(3) * damping * view_count)
            elimination = cross_blocks @ inverse_blocks
            # Schur complement of the center blocks. Only the mark radii remain coupled.
            reduced = (
                radius_block
                - (elimination @ cross_blocks.transpose(0, 2, 1)).sum(0)
                + np.eye(mark_count) * damping * view_count
            )
            rhs = np.einsum("mij,mj->i", elimination, center_gradient) - radius_gradient
            radius_step = np.linalg.solve(reduced, rhs)
            center_step = -(
                inverse_blocks
                @ (center_gradient + np.einsum("mij,i->mj", cross_blocks, radius_step))[..., None]
            ).squeeze(-1)
            trial_radii = radii + radius_step
            if trial_radii.min() > 0.04:
                q, _ = model(trial_radii[:, None] * base, centers + center_step)
                trial_cost = loss(residual(q, i, j, target), valid, width).sum()
                if trial_cost < cost:
                    # Apply the same normalization to points and centers so predicted angles stay fixed.
                    radii = trial_radii / trial_radii.mean()
                    centers = (centers + center_step) / trial_radii.mean()
                    damping = max(1e-12, damping * 0.32)
                    accepted = True
                    break
            damping *= 8
        log.append([width, float(cost), accepted])
        if not accepted:
            damping = min(damping, 0.003)
    points = radii[:, None] * base
    rays, _ = model(points, centers)
    errors = residual(rays, i, j, target)
    merit = float(loss(errors, valid, scales[-1]).sum() / max(valid.sum(), 1))
    return merit, points, centers, log


def locate(points, centers, query, query_visibility, ref_edges, width=0.004):
    """New cameras match the frozen angular model. No query can move another."""
    i, j, goal, valid = links(query, query_visibility)
    _, _, previous, usable = ref_edges
    starts = []
    for t, m in zip(goal, valid):
        mask = usable & m[None]
        score = loss(previous - t, mask, 0.025) / np.maximum(1, mask.sum(1))
        score[mask.sum(1) < 10] = np.inf
        starts.append(np.argmin(score))
    result = centers[starts].copy()
    for step in range(15):
        rays, distance = model(points, result)
        errors = residual(rays, i, j, goal)
        _, _, jacobian = deriv(rays, distance, i, j)
        scale = max(width, 0.035 * (0.5**step))
        weights = valid / (1 + (errors / scale) ** 2)
        lhs = (jacobian.transpose(0, 2, 1) * weights[:, None, :]) @ jacobian
        rhs = np.einsum("mij,mi->mj", jacobian, errors * weights)
        move = np.linalg.solve(lhs + np.eye(3) * 1e-9, -rhs[..., None])[..., 0]
        old = loss(errors, valid, scale)
        if np.max(norm(move)) < 1e-11:
            break
        pending = np.ones(len(result), bool)
        for factor in (1.0, 0.5, 0.25, 0.125):
            if not pending.any():
                break
            candidate = result + factor * move
            q, _ = model(points, candidate)
            improve = pending & (loss(residual(q, i, j, goal), valid, scale) < old)
            result[improve] = candidate[improve]
            pending[improve] = False
    result[query_visibility.sum(1) < 6] = np.nan
    return result


SCALES = (0.08, 0.055, 0.035, 0.025, 0.015, 0.009, 0.006) + (0.004,) * 9


def solve(packet, k=64, marks=56):
    """Fit the reference cameras first and place query cameras against that frozen geometry."""
    start = perf_counter()
    directions, visibility = decode(packet)
    anchor = int(visibility[:k].sum(1).argmax())
    chosen = pick(directions[anchor], visibility[anchor], marks)
    order = np.arange(k)
    order[[0, anchor]] = order[[anchor, 0]]
    reference_rays, reference_mask = directions[order][:, chosen], visibility[order][:, chosen]
    if reference_mask.sum(1).min() < 6:
        raise ValueError("too few common reference marks")
    edges = links(reference_rays, reference_mask)
    mode = radial_mode(reference_rays, reference_mask)
    base = reference_rays[0]
    slab = 1 / np.maximum(base @ unit(base.mean(0)), 0.2)
    decoded = perf_counter()
    trials = []
    for init in [1 / (1 + 0.15 * mode), 1 / (1 - 0.15 * mode), slab]:
        trial = fit_template(reference_rays, reference_mask, edges, init, SCALES)
        trials.append(trial)
        if trial[0] < 1e-16:
            break
    best = int(np.argmin([t[0] for t in trials]))
    merit, points, centers, log = trials[best]
    fitted = perf_counter()
    probes = locate(points, centers, directions[k:][:, chosen], visibility[k:][:, chosen], edges)
    finished = perf_counter()
    meta = dict(
        anchor=anchor,
        mark_ids=chosen.tolist(),
        min_marks=int(reference_mask.sum(1).min()),
        min_probe_marks=int(visibility[k:][:, chosen].sum(1).min()),
        merit=merit,
        selected=best,
        trials=[float(t[0]) for t in trials],
        iterations=[len(t[3]) for t in trials],
        decode_select_ms=1000 * (decoded - start),
        fit_ms=1000 * (fitted - decoded),
        locate_ms=1000 * (finished - fitted),
    )
    return np.vstack((centers[np.argsort(order)], probes)), meta
