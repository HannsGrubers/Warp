"""Bounded color extrapolation from multi-camera support, behind the learned model.
Only training cameras, image samples and initial alpha estimates enter this file.
"""

import math
from time import perf_counter as now

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .data import ascloud, norm, unit


def sphere(count):
    """Sample approximately equal-area directions by stepping through the golden angle."""
    indices = np.arange(count, dtype="f8") + 0.5
    y = 1.0 - 2.0 * indices / count
    azimuth = indices * 2.399963229728653
    radius = np.sqrt(1 - y * y)
    return np.stack((radius * np.cos(azimuth), radius * np.sin(azimuth), y), axis=-1)


def frustum_margin(directions, cameras, width, height):
    """Return a signed angular margin in radians for each world direction.

    Take the least favorable frustum plane in each camera, then the best
    camera. A negative margin lies outside every training frustum.
    """
    x, y, z = cameras[:, 3:12].reshape(-1, 3, 3).transpose(1, 0, 2)
    planes = np.concatenate(
        [
            unit(vec + z * pp[:, None])
            for vec, pp in [
                (x, cameras[:, 14] / cameras[:, 12]),
                (-x, (width - cameras[:, 14]) / cameras[:, 12]),
                (y, cameras[:, 15] / cameras[:, 13]),
                (-y, (height - cameras[:, 15]) / cameras[:, 13]),
            ]
        ],
        axis=0,
    )
    best = []
    for start in range(0, len(directions), 1536):
        values = directions[start : start + 1536].astype("f4") @ planes.T
        best.append(np.max(np.min(values.reshape(len(values), 4, -1), 1), 1))
    return np.arcsin(np.concatenate(best).clip(-1.0, 1.0))


def _weighted_average(values, weights_for_mean):
    """Average neighboring colors for each candidate direction independently."""
    return np.sum(values * weights_for_mean[:, :, None], 1) / np.maximum(
        weights_for_mean.sum(1, keepdims=True), 1.0e-9
    )


def _pack_layer(origin, extent, cameras, chosen, paint, angle, fraction):
    """Place flat, low-frequency Gaussians on a distant shell and fade the outer edge."""
    radius = max(extent * 4.0, norm(cameras[:, :3] - origin).max() * 70.0)
    layer_size = len(chosen)
    points = np.zeros((layer_size, 12), "f4")
    points[:, :3] = origin + chosen * radius
    # Thin radial dimension, isotropic angular footprint on the tangent plane.
    cross_product = np.cross(chosen, [0, 0, 1])
    tangent_u = unit(cross_product)
    tangent_v = np.cross(chosen, tangent_u)
    points[:, 8:] = Rotation.from_matrix(np.stack([tangent_u, tangent_v, chosen], 2)).as_quat(
        scalar_first=True
    )
    points[:, 4:7] = np.log(radius * angle * np.array([1.04, 1.04, 0.16]))
    alpha = 0.94 - 0.17 * np.clip((fraction - 0.75) / 0.25, 0, 1)
    points[:, 3] = np.log(alpha / (1.0 - alpha))
    sh = np.zeros((48, layer_size), "f4")
    sh[:3] = ((paint - 0.5) / 0.282094792).T
    return (points, sh), radius


def create_layer(outside, cameras, width, height, cap, variant="gradient"):
    """Estimate broad color near the capture boundary, or return a reason to abstain.

    This layer is a separate set of exported Gaussians. Its reserved slots
    count against the same cap as the trained model. No learner updates it.
    """
    start = now()

    def abstain(reason):
        return None, dict(status=reason, count=0, seconds=now() - start)

    if outside is None:
        return abstain("no rays")
    rays, color, views, opacity, origin, extent = outside
    use = opacity < 0.45
    if use.sum() < 96:
        return abstain("no stable exits")
    directions = rays[use]
    rgb = color[use].astype("f8") / 255.0
    ids = views[use]
    sample_count = min(18000, max(2600, cap // 40))
    grid = sphere(sample_count)
    angle = math.sqrt(4 * np.pi / sample_count)
    # A cell requires multiple low-coverage observations from distinct cameras.
    tree = cKDTree(directions)
    distance, neighbors = tree.query(grid, k=40, workers=4)
    close = distance < angle * 1.45
    supported = np.flatnonzero(close.sum(1) >= 6)
    if len(supported) < 5:
        return abstain("insufficient angular support")
    neighbor_ids = neighbors[supported]
    within_angle = close[supported]
    # Count distinct cameras per grid cell. The sentinel groups out-of-range neighbors.
    ordered = np.sort(np.where(within_angle, ids[neighbor_ids], -1), axis=1)
    view_count = np.sum(np.diff(ordered, axis=1) != 0, axis=1) + (ordered[:, 0] >= 0)
    weight = np.where(within_angle, np.exp(-((distance[supported] / angle) ** 2)), 0.0)
    weight *= np.maximum(0.1, 1.0 - opacity[use][neighbor_ids])
    basis_rgb = rgb[neighbor_ids]

    center = _weighted_average(basis_rgb, weight)
    for _ in range(2):
        residual = norm(basis_rgb - center[:, None])
        # Downweight nearby rays that disagree in RGB, twice, to protect boundaries.
        robust_weight = weight * (1.0 / (1.0 + (residual / 0.14) ** 2))
        center = _weighted_average(basis_rgb, robust_weight)
    spread = (weight * norm(basis_rgb - center[:, None])).sum(1) / np.maximum(weight.sum(1), 1.0e-8)
    reliable = (view_count >= 3) & (spread < 0.205)
    if reliable.sum() < 4:
        return abstain("color disagreement")
    witnesses = grid[supported[reliable]]
    witness_rgb = center[reliable]
    disagreement = spread[reliable]
    max_angle = min(
        np.deg2rad(22.0), float(np.arctan(0.5 * min(width, height) / np.median(cameras[:, 12:14])))
    )
    if variant in ["outer", "gradient", "field"]:
        max_angle = min(
            np.deg2rad(30.0),
            float(np.arctan(0.5 * np.hypot(width, height) / np.median(cameras[:, 12:14]))),
        )
    separation, nearest = cKDTree(witnesses).query(
        grid, k=min(30 if variant in ("gradient", "field") else 12, len(witnesses)), workers=4
    )
    # Test directions in world space. The shell has no recovered foreground depth.
    margin = frustum_margin(grid, cameras, width, height)
    # Texture and disagreement shorten the allowed extension. Abstain past a half field.
    confidence = np.clip(1.0 - disagreement[nearest[:, 0]] / 0.205, 0.0, 1.0)
    local_limit = max_angle * (0.52 + 0.48 * confidence) + angle * 0.8
    use = (separation[:, 0] < local_limit) & (margin < angle * 0.30)
    if variant == "sparse":
        use &= margin < -angle * 0.3
    if variant in ("gradient", "field"):
        use &= margin < -angle * 0.85
    if variant == "interior":
        use |= (separation[:, 0] < angle * 2) & (confidence > 0.4)
    # The estimated extension can consume at most one percent of the cap.
    allowance = min(cap // 100, max(0, int(cap) - 1))
    eligible = np.flatnonzero(use)
    if len(eligible) > allowance:
        # Coarsen the lattice uniformly to avoid a bias toward any world direction.
        eligible = eligible[np.linspace(0, len(eligible) - 1, allowance).round().astype(int)]
        angle *= np.sqrt(use.sum() / max(1, len(eligible)))
    if not len(eligible):
        return abstain("no boundary")
    weights = np.exp(
        -(
            (
                (separation[eligible] - separation[eligible, :1])
                / (angle + separation[eligible, :1] * 0.24)
            )
            ** 2
        )
    )
    paint_weight = weights / (0.025 + disagreement[nearest[eligible]])
    paint = _weighted_average(witness_rgb[nearest[eligible]], paint_weight)
    fraction = separation[eligible, 0] / np.maximum(local_limit[eligible], 0.01)
    layer, radius = _pack_layer(origin, extent, cameras, grid[eligible], paint, angle, fraction)
    return layer, dict(
        count=len(eligible),
        witnesses=len(witnesses),
        max_angle=float(np.degrees(max_angle)),
        step=float(np.degrees(angle)),
        radius=float(radius),
        seconds=now() - start,
        span=np.percentile(np.degrees(separation[eligible, 0]), [5, 50, 95, 100]),
    )


def packed(points, sh, layer):
    """Append estimated rows after the learned prefix so the viewer can toggle that suffix."""
    if layer is None:
        return ascloud(points, sh)
    return ascloud(np.concatenate((points, layer[0])), np.concatenate((sh, layer[1]), axis=1))
