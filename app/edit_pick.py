"""Selection in screen space or world space. Nothing here changes a camera."""

from __future__ import annotations

import math

import cv2 as cv
import numpy as np
from edit_transform import C0
from edit_volume import contains

from scene import selection

SHAPES = ("rect", "lasso", "polygon", "brush", "sphereBrush", "sample", "flood")
ATTRIBUTES = (
    "Opacity (%)",
    "Largest radius",
    "Elongation",
    "Distance",
    "X",
    "Y",
    "Z",
    "Red",
    "Green",
    "Blue",
)


def selected_by_filters(nav, style):
    scene = nav.scene
    ids = selection(
        scene, style.bounds, style.min_alpha, style.surface_limit, style.background_mode == 0
    )
    mask = np.ones(scene.cloud.count, bool)
    if ids is not None:
        mask[:] = False
        mask[ids] = True
    return mask


def project(nav, points, size):
    """Widget coordinates match Navigation.lens even for a calibrated off-center lens."""
    focal, pp = nav.lens(*size)
    cam = (np.asarray(points) - nav.C) @ nav.R.T
    z = cam[:, 2]
    near = max(nav.radius * 1e-6, nav.distance * 0.0002)
    pixels = cam[:, :2] * (focal / np.maximum(z[:, None], near)) + pp
    return pixels, z, z >= near


def row_near(ids, point, slop=4):
    x, y = np.rint(point).astype(int)
    h, w = ids.shape
    if not (0 <= x < w and 0 <= y < h):
        return -1
    if ids[y, x] >= 0:
        return int(ids[y, x])
    x0, y0 = max(x - slop, 0), max(y - slop, 0)
    area = ids[y0 : y + slop + 1, x0 : x + slop + 1]
    yy, xx = np.where(area >= 0)
    if not len(xx):
        return -1
    k = np.argmin((yy + y0 - y) ** 2 + (xx + x0 - x) ** 2)
    return int(area[yy[k], xx[k]])


def shape_mask(kind, points, size, radius):
    """Fill paths at widget resolution. A brush is a continuous round stroke."""
    mask = np.zeros((size[1], size[0]), "u1")
    path = np.rint(points).astype("i4")
    if kind == "rect":
        cv.rectangle(mask, path[0], path[-1], 1, cv.FILLED)
    elif kind == "brush":
        if len(path) > 1:
            cv.polylines(mask, [path], False, 1, max(1, 2 * radius))
        for p in (path[0], path[-1]):
            cv.circle(mask, p, radius, 1, cv.FILLED)
    elif len(path) >= 3:
        cv.fillPoly(mask, [path], 1)
    return mask


def through(nav, style, screen):
    """Project centers in bounded batches for X-ray selection, including occluded ones."""
    h, w = screen.shape
    scene = nav.scene
    result = np.zeros(scene.cloud.count, bool)
    eligible = scene.edits.editable & selected_by_filters(nav, style)
    ids = np.flatnonzero(eligible)
    for i in range(0, len(ids), 65536):
        index = ids[i : i + 65536]
        p, _, valid = project(nav, scene.cloud.centers[index], (w, h))
        valid &= (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < w) & (p[:, 1] < h)
        x, y = p[valid].astype(int).T
        result[index[valid]] = screen[y, x]
    return result


def from_pixels(labels, screen, count):
    rows = labels[screen != 0]
    result = np.zeros(count, bool)
    result[rows[rows >= 0]] = True
    return result


def rgb(cloud):
    return np.clip(0.5 + C0 * cloud.sh[:, 0], 0.0, 1.0)


def color_match(nav, style, point, labels, tolerance, xray, connected):
    """Color pick uses DC appearance. Flood grows a contiguous visible region."""
    scene = nav.scene
    row = row_near(labels, point)
    if row < 0:
        raise ValueError("Pick a splat to sample its color.")
    colors = rgb(scene.cloud)
    difference = colors - colors[row]
    matched = np.einsum("ij,ij->i", difference, difference) <= 3 * (tolerance / 100.0) ** 2
    if xray and not connected:
        return matched & selected_by_filters(nav, style)
    pixels = (labels >= 0) & matched[labels] & scene.edits.editable[labels]
    if connected:
        if not scene.edits.editable[row]:
            raise ValueError("Pick a visible, unlocked splat on the active layer.")
        # Snap to the nearest pixel belonging to the clicked Gaussian.
        yy, xx = np.where(labels == row)
        i = np.argmin((xx - point[0]) ** 2 + (yy - point[1]) ** 2)
        region = pixels.astype("u1")
        cv.floodFill(region, None, (int(xx[i]), int(yy[i])), 2, flags=8)
        pixels = region == 2
    return from_pixels(labels, pixels, scene.cloud.count)


def spatial_brush(nav, style, labels, points, radius):
    """Paint a chain of world-space spheres at the depths under the stroke."""
    from scipy.spatial import cKDTree

    centers = nav.scene.cloud.centers
    spacing = max(2.0, radius * 0.5)
    samples = [points[0]]
    for a, b in zip(points, points[1:]):
        steps = max(1, int(math.ceil(math.dist(a, b) / spacing)))
        samples.extend(np.linspace(a, b, steps + 1)[1:])
    distinct = []
    for q in samples:
        if not distinct or math.dist(distinct[-1], q) >= spacing * 0.45:
            distinct.append(q)
    rows = {row_near(labels, q) for q in distinct}
    rows.discard(-1)
    if not rows:
        raise ValueError("Paint over a visible surface.")
    focal, _ = nav.lens(labels.shape[1], labels.shape[0])
    eligible = np.flatnonzero(nav.scene.edits.editable & selected_by_filters(nav, style))
    tree = cKDTree(centers[eligible])
    result = np.zeros(len(centers), bool)
    for row in rows:
        depth = (centers[row] - nav.C) @ nav.R[2]
        neighbors = tree.query_ball_point(centers[row], radius * depth / focal[1])
        if neighbors:
            result[eligible[neighbors]] = True
    return result


def screen_pick(nav, style, kind, points, size, ids, *, radius, tolerance, xray):
    count = nav.scene.cloud.count
    if kind in ("sample", "flood"):
        return color_match(nav, style, points[0], ids, tolerance, xray, kind == "flood")
    if kind == "sphereBrush":
        return spatial_brush(nav, style, ids, points, radius)
    if kind == "rect" and math.dist(points[0], points[-1]) < 3:
        row = row_near(ids, points[0])
        result = np.zeros(count, bool)
        if row >= 0:
            result[row] = True
        return result
    screen = shape_mask(kind, points, size, radius)
    if not np.any(screen):
        raise ValueError("Draw a larger selection.")
    if xray:
        return through(nav, style, screen)
    return from_pixels(ids, screen, count)


def volume(centers, origin, dimensions, sphere, rotation=None):
    """Select by full box dimensions or sphere diameter in world space."""
    return contains(centers, origin, dimensions, sphere, rotation)


def attribute(scene, nav, name):
    cloud = scene.cloud
    if name == "Opacity (%)":
        return scene.geometry[:, 3] * 100
    if name == "Largest radius":
        return np.exp(np.clip(cloud.log_scales.max(1), -30, 30))
    if name == "Elongation":
        return np.exp(np.clip(np.ptp(cloud.log_scales, axis=1), 0, 30))
    if name == "Distance":
        return np.linalg.norm(cloud.centers - nav.C, axis=1)
    if name in ("X", "Y", "Z"):
        return cloud.centers[:, "XYZ".index(name)]
    return rgb(cloud)[:, ("Red", "Green", "Blue").index(name)] * 255
