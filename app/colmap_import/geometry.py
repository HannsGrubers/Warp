"""Build a training seed while holding every imported camera fixed.

An image observation is a measured 2D coordinate backed by a reciprocal track.
Projecting an untracked point into a frustum only tests potential visibility.
It must never create a measured observation or a depth constraint.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .optics import Lens
from .records import NO_POINT, Image, Points

LINK_TOLERANCE = 3.0
MIN_LANDMARKS = 32


@dataclass(frozen=True)
class Poses:
    centers: np.ndarray
    rotations: np.ndarray
    lenses: list[Lens]
    focal: np.ndarray
    principal: np.ndarray
    offset: np.ndarray

    @classmethod
    def from_images(cls, images: list[Image], lenses: list[Lens]):
        """COLMAP stores X_camera = R X_world + t, so the optical center is -R.T @ t."""
        quaternion = np.array([view.quaternion for view in images], dtype="f8")
        rotation = Rotation.from_quat(quaternion, scalar_first=True).as_matrix()
        translation = np.array([view.translation for view in images], dtype="f8")
        centers = -np.einsum("nji,nj->ni", rotation, translation)
        if not np.isfinite(centers).all():
            raise ValueError("The imported camera centers are not finite.")
        # Georeferenced coordinates can lose all local detail during the FP32 upload.
        # Translate once, never rotate or scale. Retain the exact inverse in the export.
        origin = np.median(centers, axis=0)
        span = np.max(np.linalg.norm(centers - origin, axis=1))
        if not np.isfinite(span) or span <= 1.0e-12:
            raise ValueError("Registered cameras have no usable translation or scene scale.")
        offset = origin if np.max(np.abs(origin)) > 1000 * span else np.zeros(3)
        intrinsics = np.array([lens.final for lens in lenses])
        return cls(centers - offset, rotation, lenses, intrinsics[:, :2], intrinsics[:, 2:], offset)

    def project(self, view: int, xyz):
        local = (xyz - self.centers[view]) @ self.rotations[view].T
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            uv = local[:, :2] / local[:, 2:] * self.focal[view] + self.principal[view]
        return uv, local[:, 2]


@dataclass(frozen=True)
class Seed:
    """Point arrays and observation arrays have distinct lengths. Track IDs index xyz."""

    xyz: np.ndarray
    rgb: np.ndarray
    original_ids: np.ndarray
    tracks: np.ndarray
    views: np.ndarray
    xy: np.ndarray
    errors: np.ndarray
    report: dict


def _observations(images: list[Image], points: Points):
    """Check every link before any view selection, geometric filtering or renumbering."""
    image_ids = np.array([image.id for image in images], dtype=np.int64)
    view_ids = np.searchsorted(image_ids, points.links[:, 0])
    if np.any(view_ids >= len(images)) or np.any(image_ids[view_ids] != points.links[:, 0]):
        raise ValueError("A points3D track references an unregistered IMAGE_ID.")
    lengths = np.array([image.count for image in images], dtype=np.int64)
    feature_ids = points.links[:, 1]
    if np.any(feature_ids >= lengths[view_ids]):
        raise ValueError("A points3D track references a missing POINT2D_IDX in images.")
    counts = points.rows["count"].astype(np.int64)
    track_ids = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    # The original images table includes unmatched points. Keep those positions
    # while resolving offsets, then store only referenced coordinates.
    xy = np.empty((len(track_ids), 2), dtype="f8")
    order = np.argsort(view_ids, kind="stable")
    ends = np.bincount(view_ids, minlength=len(images)).cumsum()
    for view, end in enumerate(ends):
        rows = order[ends[view - 1] if view else 0 : end]
        features = images[view].features
        if features is None:
            raise ValueError("A preview cannot be used as a complete observation bank.")
        indices = feature_ids[rows]
        tracks = track_ids[rows]
        if (
            len(rows) != np.count_nonzero(features["point"] != NO_POINT)
            or len(np.unique(indices)) != len(rows)
            or not np.array_equal(features["point"][indices], points.rows["id"][tracks])
        ):
            raise ValueError(
                f"Non-reciprocal or duplicate 2D/3D links for {images[view].name}. "
                "Use cameras, images and points3D from a single export."
            )
        xy[rows] = features["xy"][indices]
    return track_ids, view_ids.astype("i4"), xy


def _inside(pixels, size):
    return ((pixels >= 0) & (pixels < size)).all(axis=1)


def _supported_links(poses, xyz, track_ids, view_ids, raw_pixels, selected, check):
    """Verify each measured coordinate in the final pinhole raster with frozen poses."""
    remap = np.full(len(selected), -1, dtype="i4")
    remap[selected] = np.arange(np.count_nonzero(selected))
    views = remap[view_ids]
    positions = np.empty_like(raw_pixels)
    errors = np.full(len(views), np.inf)
    rows = np.flatnonzero(views >= 0)
    order = rows[np.argsort(views[rows], kind="stable")]
    ends = np.bincount(views[rows], minlength=len(poses.lenses)).cumsum()
    for view, end in enumerate(ends):
        check()
        indices = order[ends[view - 1] if view else 0 : end]
        if not len(indices):
            continue
        lens = poses.lenses[view]
        original = raw_pixels[indices]
        measured = lens.pixels(original)
        predicted, depths = poses.project(view, xyz[track_ids[indices]])
        valid = (
            (depths > 0)
            & _inside(original, (lens.source.width, lens.source.height))
            & _inside(measured, lens.size)
            & np.isfinite(predicted).all(axis=1)
        )
        # Match verify_export's horizontal-focal-equivalent pixel convention.
        fx, fy = poses.focal[view]
        residual = (predicted - measured) * [1.0, fx / fy]
        errors[indices[valid]] = np.linalg.norm(residual[valid], axis=1)
        positions[indices] = measured

    good = errors <= LINK_TOLERANCE
    # Some valid reconstructions assign several keypoints in a single photo
    # to the same 3D point. Keep the best fitting measured keypoint once, so
    # a duplicate orientation never counts as an independent camera.
    accepted = np.flatnonzero(good)
    ordered = accepted[np.lexsort((errors[accepted], views[accepted], track_ids[accepted]))]
    same_pair = (np.diff(track_ids[ordered]) == 0) & (np.diff(views[ordered]) == 0)
    duplicates = ordered[1:][same_pair]
    good[duplicates] = False
    if len(rows) and not good.any():
        raise ValueError("No measured COLMAP link agrees with the supplied poses and lenses.")
    return views, positions, errors, good, len(duplicates)


def _in_frusta(points, poses, check):
    """Keep untracked points seen inside at least two pinhole frusta.

    These projections only cull irrelevant geometry. They carry no occlusion,
    correspondence or depth authority. Limit temporary arrays on large surveys.
    """
    visible = np.zeros(len(points), dtype="u1")
    # Interleave distant parts of long captures so narrow consecutive fields
    # of view do not force repeated tests of the entire untracked cloud.
    stride = max(1, len(poses.lenses) // 32)
    order = [i for start in range(stride) for i in range(start, len(poses.lenses), stride)]
    for start in range(0, len(points), 160_000):
        check()
        end = min(start + 160_000, len(points))
        rows = np.arange(start, end)
        for position, view in enumerate(order):
            lens = poses.lenses[view]
            if not len(rows):
                break
            if position % 32 == 0:
                check()
            uv, depths = poses.project(view, points[rows])
            visible[rows[(depths > 0) & _inside(uv, lens.size)]] += 1
            rows = rows[visible[rows] < 2]
    return visible >= 2


def _compact(xyz, colors, point_ids, tracks, views, xy, errors, eligible, good, limit, report):
    """Thin oversized seeds deterministically, retaining all observations of selected points."""
    indices = np.flatnonzero(eligible)
    report["eligible_points"] = len(indices)
    if len(indices) > limit:
        # A single draw over IDs avoids a preference for the start of a survey.
        indices = np.sort(np.random.default_rng(20261213).choice(indices, limit, replace=False))
    if len(indices) < MIN_LANDMARKS:
        raise ValueError(
            f"Only {len(indices):,} usable seed points. Warpspeed needs at least {MIN_LANDMARKS}. "
            "Check the camera convention, image set and overlap, or build a seed from the photos."
        )
    selected = xyz[indices]
    scale = np.median(np.linalg.norm(selected - np.median(selected, axis=0), axis=1))
    if not np.isfinite(scale) or scale <= 1e-12 or np.max(np.abs(selected)) >= 1e15:
        raise ValueError("The supplied 3D points have an unusable coordinate range or no spread.")
    lookup = np.full(len(xyz), -1, dtype="i4")
    lookup[indices] = np.arange(len(indices))
    used = good & (lookup[tracks] >= 0)
    compact_ids = lookup[tracks[used]]
    linked = np.bincount(compact_ids, minlength=len(indices))
    report.update(
        points=len(indices),
        sampled_out=report["eligible_points"] - len(indices),
        links=int(used.sum()),
        untracked_points=int((linked == 0).sum()),
        two_view_points=int((linked == 2).sum()),
    )
    return Seed(
        np.ascontiguousarray(selected),
        colors[indices],
        point_ids[indices],
        compact_ids,
        views[used],
        xy[used],
        errors[used],
        report,
    )


def import_points(model, poses: Poses, rows, points: Points, limit, check):
    """Keep supplied XYZ and color. Test existing tracks without adjusting any geometry."""
    xyz = points.rows["xyz"] - poses.offset
    selected = np.zeros(len(model.images), bool)
    selected[rows] = True
    tracks, all_views, pixels = _observations(model.images, points)
    views, xy, errors, good, duplicates = _supported_links(
        poses,
        xyz,
        tracks,
        all_views,
        pixels,
        selected,
        check,
    )
    counts = np.bincount(tracks[good], minlength=len(xyz))
    eligible = counts >= 2
    untracked = np.flatnonzero(points.rows["count"] == 0)
    if len(untracked):
        eligible[untracked] = _in_frusta(xyz[untracked], poses, check)
    report = dict(
        source="supplied",
        original_points=len(xyz),
        original_links=len(tracks),
        omitted_view_links=int((views < 0).sum()),
        duplicate_observations=duplicates,
        rejected_links=int(((views >= 0) & ~good).sum()) - duplicates,
        rejected_points=int((~eligible).sum()),
    )
    return _compact(
        xyz,
        points.rows["rgb"],
        points.rows["id"],
        tracks,
        views,
        xy,
        errors,
        eligible,
        good,
        limit,
        report,
    )


def from_matches(poses, bank, images, names, limit):
    """Camera-only fallback. Triangulate real tracks from the staged photos at fixed poses."""
    from warp_align import exporter, seed

    track_ids, view_ids, xy = bank
    calibration = (poses.focal[view_ids], poses.principal[view_ids], poses.centers, poses.rotations)
    xyz, _, inside, _, _, why = seed.intersect(track_ids, view_ids, xy, calibration)
    # Intersect works in actual pixels. Recheck with the same aspect normalization
    # used when writing and independently reading the training dataset.
    local = np.einsum(
        "nij,nj->ni", poses.rotations[view_ids], xyz[track_ids] - poses.centers[view_ids]
    )
    uv = (
        local[:, :2] / np.maximum(1.0e-12, local[:, 2:]) * poses.focal[view_ids]
        + poses.principal[view_ids]
    )
    delta = uv - xy
    delta[:, 1] *= poses.focal[view_ids, 0] / poses.focal[view_ids, 1]
    errors = np.linalg.norm(delta, axis=1)
    good = inside & (errors <= LINK_TOLERANCE) & _inside(xy, poses.lenses[0].size)
    eligible = (why == 0) & (np.bincount(track_ids[good], minlength=len(xyz)) >= 3)
    if not eligible.any():
        raise ValueError(
            "No usable 3D tracks at these fixed camera poses. Check the photographs and lenses."
        )
    colors = exporter.colors(
        track_ids, view_ids, xy, images, names, good & eligible[track_ids], len(xyz)
    )
    report = dict(
        source="photo_matches",
        original_points=0,
        original_links=0,
        measured_tracks=len(xyz),
        measured_observations=len(xy),
        rejected_points=int((~eligible).sum()),
    )
    return _compact(
        xyz,
        colors,
        np.arange(len(xyz), dtype="u8"),
        track_ids,
        view_ids,
        xy,
        errors,
        eligible,
        good,
        limit,
        report,
    )
