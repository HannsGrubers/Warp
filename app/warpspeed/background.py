"""Initialize distant, trainable splats from under-covered training views.

The distant shell estimates background appearance from observed colors.
Its splats count against the model cap and carry no measured depth.
"""

import cv2 as cv
import numpy as np

from .data import norm, unit
from .device import cp
from .layout import copy_planes


def propose(model, cameras, targets, depth=96, *, excluded=None, spherical=False):
    """Append trainable distant splats and keep the rays for later coverage estimation.

    depth controls the number of cells per cube face. The actual shell
    radius is a robust multiple of the scene and camera extents.
    """
    seed_count = model.count
    if spherical:
        # A stride of four through six faces visits only front, back and up.
        # Subsample complete exposures to cover every compass direction.
        frames = (np.arange(0, len(cameras), 24)[:, None] + np.arange(6)).ravel()
    else:
        frames = np.arange(0, len(cameras), 4)
    centers = model.points[:seed_count].get()[:, :3].astype("f8")
    origin = np.median(centers, axis=0)
    camera_centers = cameras[:, :3]
    extent = max(
        np.max(norm(camera_centers - origin)) * 4, np.percentile(norm(centers - origin), 99.9) * 3.0
    )
    if not np.isfinite(extent) or extent < 1.0e-5:
        raise ValueError("Scene bounds")
    hits = []
    color = []
    rays = []
    views = []
    fill = []
    model.uncovered_rays = None
    height, width = targets[0].shape[:2]
    render_width, render_height = width // 4, height // 4
    grid_width, grid_height = width // 32, height // 32
    gy, gx = np.mgrid[:grid_height, :grid_width]
    grid_pixels = np.stack(
        [(gx + 0.5) * width / grid_width, (gy + 0.5) * height / grid_height], axis=2
    )
    for view in frames:
        camera = cameras[view].copy()
        focal = camera[12:14].copy()
        principal = camera[14:].copy()
        camera[12:] *= 0.25
        # Negative surface requests accumulated opacity in channel four.
        alpha = model.forward(camera, render_width, render_height, 0, surface=-1.0)[:, :, 3].get()
        coverage = cv.resize(alpha, (grid_width, grid_height), interpolation=cv.INTER_AREA)
        eligible = coverage < 0.74
        if excluded is not None and np.any(excluded[view]):
            from panorama.masks import unpack

            # Exclude any cell whose mean color could contain the camera operator.
            blocked = unpack(excluded[view], (height, width)).astype("f4")
            eligible &= (
                cv.resize(blocked, (grid_width, grid_height), interpolation=cv.INTER_AREA) == 0.0
            )
        if not np.any(eligible):
            continue
        sampled_rgb = cv.resize(
            targets[view].get(), (grid_width, grid_height), interpolation=cv.INTER_AREA
        )
        uv = (grid_pixels[eligible] - principal) / focal
        direction_world = unit(np.c_[uv, np.ones(len(uv))] @ camera[3:12].reshape(3, 3))
        offset = camera[:3] - origin
        along = direction_world @ offset
        # Positive ray/sphere intersection from a camera inside the shell.
        length = np.sqrt(along**2 + extent * extent - np.sum(offset**2)) - along
        sphere_hit = (offset + length[:, None] * direction_world) / extent
        hits.append(sphere_hit)
        color.append(sampled_rgb[eligible])
        rays.append(direction_world)
        views.append(np.full(len(direction_world), view, "i4"))
        fill.append(coverage[eligible])
    if not len(hits):
        return 0
    directions = np.concatenate(hits)
    color = np.concatenate(color)
    model.uncovered_rays = (
        np.concatenate(rays),
        color,
        np.concatenate(views),
        np.concatenate(fill),
        origin,
        extent,
    )
    # Put rays in the same bin when they hit the same cubemap cell.
    axis = np.argmax(abs(directions), axis=1)
    rows = np.arange(len(directions))
    dominant = directions[rows, axis]
    cell_u = (directions[rows, (axis + 1) % 3] / abs(dominant) + 1) * depth * 0.5
    cell_v = (directions[rows, (axis + 2) % 3] / abs(dominant) + 1) * depth * 0.5
    key = (
        (axis * 2 + (dominant < 0)) * depth**2
        + np.clip(cell_u.astype(int), 0, depth - 1) * depth
        + np.clip(cell_v.astype(int), 0, depth - 1)
    )
    ids, group, counts = np.unique(key, return_inverse=True, return_counts=True)
    samples = len(ids)
    direction = unit(np.stack([np.bincount(group, directions[:, k]) for k in range(3)], axis=1))
    mean_rgb = (
        np.stack([np.bincount(group, color[:, k]) for k in range(3)], axis=1)
        / counts[:, None]
        / 255.0
    )
    # Never spend more than 8% of the initial point count on this backdrop.
    room = min(model.capacity - model.count, round(seed_count * 0.08))
    selected = np.arange(samples)
    if samples > room:
        selected = np.random.default_rng(372).choice(
            samples, size=room, replace=False, p=counts / counts.sum()
        )
    direction = direction[selected]
    mean_rgb = mean_rgb[selected]
    count = len(selected)
    positions = origin + extent * direction
    scale = extent * (2.0 / depth) * 0.92
    start = model.count
    new_rows = slice(start, start + count)
    points = np.zeros((count, 12), "f")
    points[:, :3] = positions
    # 0.28 is an opacity logit. Quaternion w is 1 for an isotropic initial shape.
    points[:, 3] = 0.28
    points[:, 4:7] = np.log(scale)
    points[:, 8] = 1.0
    model.points[new_rows] = cp.asarray(points)
    copy_planes(
        model.sh[:3, new_rows],
        cp.asarray(((mean_rgb - 0.5) / 0.282094792).T, dtype="f4", order="C"),
    )
    guide = np.zeros_like(points)
    guide[:, :3] = positions
    guide[:, 8] = scale
    model.guide[new_rows] = cp.asarray(guide)
    model.count += count
    return count
