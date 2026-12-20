"""Visible volume controls and their geometric constraints, in logical pixels.

Compute hit targets from the same strokes used to paint the handles. A drag
retains its starting pose, lens and shape so that event frequency cannot
change the final result. This module has no Qt or GPU dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from edit_volume import AXES, CIRCLE, EDGES, MAX_SIZE, MIN_SIZE, View, Volume


@dataclass(frozen=True, eq=False)
class Handle:
    kind: str
    pixel: np.ndarray
    axis: int = -1
    side: int = 1
    world: np.ndarray | None = None
    path: np.ndarray | None = None

    @property
    def label(self):
        if self.kind == "face":
            return "Resize  " + "XYZ"[self.axis]
        if self.kind == "arrow":
            return "Move  " + "XYZ"[self.axis]
        if self.kind == "ring":
            return "Rotate  " + "XYZ"[self.axis]
        return {
            "center": "Move in view",
            "depth": "Move in depth",
            "corner": "Scale box",
            "radius": "Resize sphere",
            "turn": "Rotate in view",
            "scale": "Uniform size",
            "place": "Place on surface",
        }[self.kind]

    def distance(self, pixel):
        if self.path is None:
            return float(np.linalg.norm(pixel - self.pixel))
        # Use continuous segment distances so shallow rings remain pickable.
        a = self.path[:-1]
        delta = self.path[1:] - a
        t = np.clip(
            np.sum((pixel - a) * delta, axis=1) / np.maximum(np.sum(delta * delta, axis=1), 1.0e-9),
            0.0,
            1.0,
        )
        return float(np.linalg.norm(a + t[:, None] * delta - pixel, axis=1).min())


def _edges(points):
    return np.stack((points[:-1], points[1:]), axis=1)


def sphere_outline(view, volume):
    """Return the perspective silhouette in world space, or None inside it."""
    r = volume.diameter / 2
    center = np.asarray(volume.center)
    delta = center - view.eye
    dist = np.linalg.norm(delta)
    if dist <= r:
        return None
    direction = delta / dist
    # The tangency circle lies in a plane perpendicular to the eye-center ray.
    x = np.cross(direction, view.rows[1])
    if np.linalg.norm(x) < 1.0e-8:
        x = np.cross(direction, view.rows[0])
    x /= np.linalg.norm(x)
    y = np.cross(x, direction)
    rho = r / dist
    return center - delta * rho**2 + r * math.sqrt(1.0 - rho**2) * (CIRCLE @ np.stack((x, y)))


def wire(view, volume):
    """Return solid and dashed strokes, clipping any edges crossing the eye."""
    c = np.asarray(volume.center)
    if volume.sphere:
        outline = sphere_outline(view, volume)
        rim = view.lines(_edges(outline)) if outline is not None else ()
        arcs = [
            _edges(c + volume.diameter * 0.5 * CIRCLE @ AXES[[(k + 1) % 3, (k + 2) % 3]])
            for k in range(3)
        ]
        return rim, view.lines(np.concatenate(arcs))
    box = volume.vertices()[EDGES]
    # An edge is front-facing if at least one adjacent face faces the eye.
    eye = (view.eye - c) @ volume.rotation
    corners = (box - c) @ volume.rotation
    limits = np.asarray(volume.size) * 0.5
    sign = np.sign(corners[:, 0])
    shared = sign == np.sign(corners[:, 1])
    front = np.any(shared & (eye * sign > limits), axis=1)
    return view.lines(box[front]), view.lines(box[~front])


def controls(view: View, volume: Volume, mode: str):
    """Build screen handles. Size handles attach to actual sides and corners."""
    c = np.asarray(volume.center)
    cam = view.camera(c)
    if cam[2] < view.near:
        return []
    center = view.pixel(cam)
    basis = AXES if volume.sphere else volume.rotation.T
    result = []

    def add(handle, padding=4):
        x, y = handle.pixel
        if -padding <= x <= view.size[0] + padding and -padding <= y <= view.size[1] + padding:
            result.append(handle)

    if mode == "move":
        add(Handle("center", center, world=c))
        for k, axis in enumerate(basis):
            tangent = view.tangent(c, axis)
            norm = np.linalg.norm(tangent)
            if norm < 0.085 * view.focal[1] / cam[2]:
                continue
            length = float(np.clip(norm * cam[2] / view.focal[1] * 87, 42, 85))
            tip = center + tangent * (length / norm)
            # Keep the inner disk free for unconstrained motion.
            add(
                Handle(
                    "arrow", tip, k, world=c, path=np.array([center + 0.20 * (tip - center), tip])
                )
            )
    elif mode == "rotate" and not volume.sphere:
        radius = min(76.0, min(view.size) * 0.22)
        for k in range(3):
            shape = CIRCLE @ basis[[(k + 1) % 3, (k + 2) % 3]] @ view.rows[:2].T
            add(Handle("ring", center, k, path=center + shape * radius), radius)
        add(Handle("turn", center, path=center + CIRCLE * (radius + 14)), radius + 14)
    elif volume.sphere:
        outline = sphere_outline(view, volume)
        if outline is not None:
            for p in outline[:-1:12]:
                if view.camera(p)[2] >= view.near:
                    add(Handle("radius", view.project(p), world=p))
    else:
        faces = []
        for k, axis in enumerate(basis):
            for side in (-1, 1):
                p = c + side * axis * volume.size[k] / 2
                if view.camera(p)[2] < view.near:
                    continue
                pixel = view.project(p)
                if np.linalg.norm(pixel - center) < 10:
                    continue
                faces.append(Handle("face", pixel, k, side, p))
        for h in sorted(faces, key=lambda h: view.camera(h.world)[2]):
            add(h)
        for p in volume.vertices():
            if view.camera(p)[2] >= view.near:
                add(Handle("corner", view.project(p), world=p))
    return result


def hit(handles, pixel):
    """Prefer the center/near handles in an exact tie."""
    pos = np.asarray(pixel)
    if not handles:
        return None
    distance, _, handle = min((h.distance(pos), i, h) for i, h in enumerate(handles))
    return handle if distance <= (8.0 if handle.path is not None else 11.0) else None


class Drag:
    def __init__(self, view, volume, mode, pixel, depth=False):
        self.view = view
        self.initial = volume
        self.start = np.asarray(pixel, dtype=float)
        self.center = view.project(volume.center)
        self.mode = mode
        self.value = 0.0
        self.moved = False
        chosen = hit(controls(view, volume, mode), self.start)
        if mode == "move" and depth:
            chosen = Handle("depth", self.center)
        if chosen is None:
            # A bare click places the shape. A drag off the handles still
            # supports free translation, uniform sizing or a screen-space turn.
            kind = {"move": "place", "resize": "scale", "rotate": "turn"}[mode]
            chosen = Handle(kind, self.center)
        self.handle = chosen

    def turn_angle(self, pixel):
        """Unproject two directions in the selected ring's plane."""
        h = self.handle
        base = self.initial
        eye_axis = self.view.rows[2]
        a, b = self.start - self.center, pixel - self.center
        if h.kind == "turn":
            axis = eye_axis
        else:
            axes = base.rotation.T
            axis = axes[h.axis]
            # For edge-on rings, rolling the mouse around the center is
            # ill-conditioned. Drag along the ring instead.
            span = axes[[(h.axis + 1) % 3, (h.axis + 2) % 3]] @ self.view.rows[:2].T
            if abs(np.linalg.det(span)) < 0.12:
                tangent = np.cross(axis, eye_axis) @ self.view.rows[:2].T
                return axis, float((pixel - self.start) @ tangent * 0.012)
            a, b = np.stack((a, b)) @ np.linalg.inv(span)
        if np.linalg.norm(a) < 8:
            return axis, float((pixel[0] - self.start[0]) * 0.012)
        return axis, math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)

    def update(self, pixel, shift=False):
        """Shift keeps the box center fixed on resize or snaps a turn to 15°."""
        pos = np.asarray(pixel, dtype=float)
        delta = pos - self.start
        if np.linalg.norm(delta) >= 3:
            self.moved = True
        v = self.initial
        c = np.asarray(v.center)
        h = self.handle
        if not self.moved or not delta.any():
            return v
        view = self.view
        z = max(float(view.camera(c)[2]), view.near)
        if h.kind in ("place", "center"):
            return v.translated(view.shift(delta, z))
        if h.kind == "depth":
            factor = math.exp(float(np.clip(delta[1] * 0.008, -5.0, 5.0)))
            return v.translated((c - view.eye) * (factor - 1.0))
        if h.kind == "arrow":
            direction = AXES[h.axis] if v.sphere else v.rotation[:, h.axis]
            along = view.travel(c, direction, delta)
            return v.translated(direction * along)
        if h.kind == "face":
            axis = v.rotation[:, h.axis] * h.side
            amount = view.travel(h.world, axis, delta)
            return v.face(h.axis, h.side, amount, symmetric=shift)
        if h.kind == "corner":
            vector = h.world - c
            r = max(float(np.linalg.norm(vector)), 1.0e-12)
            return v.scaled(1 + view.travel(h.world, vector / r, delta) / r)
        if h.kind == "radius":
            # Radius is the perpendicular distance from the sphere center to
            # the eye ray. Preserve the pointer's offset from the handle.
            direction = view.ray(h.pixel + delta)
            new_radius = np.linalg.norm(np.cross(direction, c - view.eye)) / np.linalg.norm(
                direction
            )
            if (pos - self.center) @ (self.start - self.center) <= 0:
                new_radius = 0.0
            return replace(v, diameter=float(np.clip(2 * new_radius, MIN_SIZE, MAX_SIZE)))
        if h.kind == "scale":
            return v.scaled(math.exp(float(np.clip((delta[0] - delta[1]) * 0.008, -7.0, 7.0))))
        axis, turn = self.turn_angle(pos)
        if shift:
            turn = round(turn / (math.pi / 12)) * (math.pi / 12)
        self.value = math.degrees(turn)
        return v.turned(axis, turn)
