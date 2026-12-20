"""Initialize trainable coverage in sparse, wide 360° walks.

A flat wall may have very few trackable corners. Borrow nearby observed
ranges for depth proposals and keep a proposal only if two other camera
positions with parallax see compatible colors. These initializers do not
enter the camera fit, sparse point file, measured-depth grid or surface lock.
"""

from __future__ import annotations

from time import perf_counter

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from panorama.masks import unpack
from panorama.projection import FACE_ROT, FOV, perspective_rays

from .data import norm, unit
from .device import cp
from .layout import copy_planes

SIDE = 128
GRID = 25


def _reference_images(images, bits):
    """Downsample only for the proposal test. Suppress any tile touching an exclusion."""
    count, h, w, _ = images.shape
    colors = np.empty((count, SIDE, SIDE, 3), "u1")
    hidden = np.zeros((count, SIDE, SIDE), bool)
    for i in range(count):
        colors[i] = cv.resize(images[i].get(), (SIDE, SIDE), interpolation=cv.INTER_AREA)
        if bits is not None and bits[i].any():
            blocked = unpack(bits[i], (h, w)).astype("f4")
            hidden[i] = cv.resize(blocked, (SIDE, SIDE), interpolation=cv.INTER_AREA) > 0
    return colors, hidden


def _lookup(delta, rotation, t, colors, hidden):
    """Fetch the face with the largest forward component. All faces have a common center."""
    directions = delta @ rotation.T
    which = np.argmax(directions @ FACE_ROT[:, 2].T, axis=1)
    local = np.einsum("nij,nj->ni", FACE_ROT[which], directions)
    focal = SIDE * 0.5 / np.tan(np.deg2rad(FOV / 2))
    uv = (
        (local[:, :2] / np.maximum(local[:, 2:], 1.0e-10) * focal + SIDE * 0.5)
        .astype(int)
        .clip(0, SIDE - 1)
    )
    x, y = uv.T
    rows = t * 6 + which
    return colors[rows, y, x].astype("f4"), hidden[rows, y, x]


def _proposals(rays, t, landmarks, c, r, colors, hidden):
    """Sample a local inverse-range field, then test a narrow interval along each ray."""
    offset = landmarks - c[t]
    ranges = norm(offset)
    if len(ranges) < 8:
        return
    gap, near = cKDTree(unit(offset)).query(rays, k=6)
    # Avoid allocating extra seeds right on top of a measured observation.
    candidates = (gap[:, 0] > 0.043) & (gap[:, 0] < 0.85)
    ray = rays[candidates]
    gap, near = gap[candidates], near[candidates]
    if not len(gap):
        return
    prior = ranges[near]
    # Harmonic interpolation is stable inside a plane. Limit the leverage of
    # a single near object when the ray falls close to a depth discontinuity.
    middle = np.median(prior, axis=1)
    weight = 1.0 / np.maximum(0.0004, gap**2)
    d = weight.sum(1) / (
        weight / np.clip(prior, middle[:, None] * 0.55, middle[:, None] * 1.9)
    ).sum(1)
    rgb, blocked = _lookup(ray, r[t], t, colors, hidden)
    multipliers = np.array([1.0, 0.8, 1.2])
    world = c[t] + ray[:, None, :] * (d[:, None, None] * multipliers[None, :, None])
    costs = []
    observed = []
    for j in (t - 3, t - 1, t + 1, t + 3):
        if j < 0 or j >= len(c):
            continue
        to_point = world.reshape(-1, 3) - c[j]
        color, invalid = _lookup(to_point, r[j], j, colors, hidden)
        angle = norm(unit(to_point).reshape(world.shape) - ray[:, None])
        color = color.reshape(world.shape)
        diff = np.mean(abs(color - rgb[:, None]), axis=2)
        bad = blocked[:, None] | invalid.reshape(angle.shape) | (angle < 0.025) | (angle > 0.55)
        costs.append(np.where(bad, np.inf, diff))
        observed.append(color)
    if len(costs) < 2:
        return
    cost = np.stack(costs)
    sort = np.argsort(cost, axis=0)
    second = np.take_along_axis(cost, sort[1:2], axis=0)[0]
    # Favor the measured neighborhood when several ranges explain the photos.
    choice = np.argmin(second + [0.0, 3.0, 3.0], axis=1)
    idx = np.flatnonzero(second[np.arange(len(choice)), choice] < 14.0)
    if not len(idx):
        return
    choice = choice[idx]
    positions = world[idx, choice]
    reference = rgb[idx]
    other = np.stack(observed)
    neighbor = other[sort[:2, idx, choice], idx, choice]
    mean = (reference + neighbor[0] + neighbor[1]) / 3.0
    return positions, mean, d[idx] * multipliers[choice]


def extend(scene, model, cameras, images, blocked, report):
    """Spend a bounded share of the initial cloud on training-only samples in sparse directions."""
    start = perf_counter()
    count = len(cameras) // 6
    room = min(model.capacity - model.count, model.capacity // 10, round(count * 200) - model.count)
    if room < 256:
        return 0
    c = cameras[::6, :3].astype("f8")
    r = cameras[::6, 3:12].reshape(-1, 3, 3).astype("f8")
    with np.load(scene / "seed.npz") as seed, np.load(scene / "matches/tracks.npz") as matches:
        good = seed["accepted"]
        time = matches["view"][good] // 6
        track = matches["track"][good]
        points = seed["xyz"]
    ordered = np.split(
        track[np.argsort(time, kind="stable")], np.bincount(time, minlength=count).cumsum()[:-1]
    )
    colors, hidden = _reference_images(images, blocked)
    local = perspective_rays(GRID, GRID, 90.0).reshape(-1, 3)
    rays = np.concatenate([local @ rot for rot in FACE_ROT])
    proposals = []
    for t in np.unique(np.linspace(0, count - 1, min(150, count)).round().astype(int)):
        item = _proposals(rays @ r[t], int(t), points[ordered[t]], c, r, colors, hidden)
        if item:
            proposals.append(item)
    if not proposals:
        return 0
    xyz, rgb, dist = [np.concatenate(a) for a in zip(*proposals, strict=True)]
    # Exclude candidates too near any camera, and spread the remaining samples
    # over 3D cells so repeated visits do not monopolize the budget.
    clearance = cKDTree(c).query(xyz, workers=4)[0]
    cells = np.floor(xyz / (np.median(dist) * 0.019)).astype("i4")
    ids = np.flatnonzero(clearance > 0.18 * dist)
    if not len(ids):
        return 0
    rng = np.random.default_rng(12)
    rng.shuffle(ids)
    _, take = np.unique(cells[ids], axis=0, return_index=True)
    selected = ids[take]
    if len(selected) > room:
        selected = rng.choice(selected, room, replace=False)
    n = len(selected)
    width = np.minimum(0.037 * dist[selected], 0.06 * clearance[selected])
    data = np.zeros((n, 12), "f4")
    data[:, :3] = xyz[selected]
    data[:, 3] = -0.55
    data[:, 4:7] = np.log(width[:, None])
    data[:, 8] = 1.0
    guide = np.zeros_like(data)
    guide[:, :3] = data[:, :3]
    guide[:, 8] = width
    guide[:, 11] = width * 1.8
    dst = slice(model.count, model.count + n)
    model.points[dst] = cp.asarray(data)
    model.guide[dst] = cp.asarray(guide)
    copy_planes(
        model.sh[:3, dst],
        cp.asarray(((rgb[selected] / 255.0 - 0.5) / 0.28209479177).T, dtype="f4", order="C"),
    )
    model.count += n
    report["coverage_initializers"] = n
    report["coverage_seconds"] = perf_counter() - start
    return n
