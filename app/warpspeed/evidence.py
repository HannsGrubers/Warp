"""Turn the verified camera solution into initial splats and optional depth guidance.

One landmark can appear in many cameras. All observation arrays have the
same row order, grouped by landmark. In contrast, the GPU expects one guide
per splat and one sparse inverse-depth grid per camera. This is the only
place that converts between those layouts.
"""

import math
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from studio_config import json_read

from .data import cameras, norm, restricted, scene_scale, unit

GUIDANCE_SPLIT_SEED = 7_419_402
GRID_SPACING = 6
MIN_GUIDE_CONFIDENCE = 0.08


def read_seed(scene: Path):
    """Compact accepted IDs without breaking the observation-to-landmark mapping."""
    with np.load(scene / "seed.npz") as seed, np.load(scene / "matches/tracks.npz") as tracks:
        landmark_ids = np.flatnonzero(seed["why"] == 0)
        accepted = seed["accepted"]
        observed_ids = tracks["track"][accepted]
        if "colmap_point_id" in seed.files:
            # Some external exporters include color and XYZ without the image
            # feature table. Missing observations must remain absent.
            assert np.isin(observed_ids, landmark_ids).all()
        else:
            assert np.array_equal(np.unique(observed_ids), landmark_ids)
        return (
            np.ascontiguousarray(seed["xyz"][landmark_ids], dtype="f8"),
            seed["color"][landmark_ids],
            np.searchsorted(landmark_ids, observed_ids).astype("i4"),
            tracks["view"][accepted],
            tracks["xy"][accepted],
            seed["err"][accepted],
            cameras(scene),
            landmark_ids,
        )


def surface(centers, pixel_pitch, neighbors=16):
    """Estimate local radius, orientation, log scales, normal and planarity.

    Pixel pitch is world units per pixel in the closest useful observation.
    The eigensystem comes from offsets around each landmark, so a weak or
    line-like neighborhood can keep an almost spherical initial splat.
    """
    count = len(centers)
    world = scene_scale(centers)
    radii = np.empty(count, "f")
    quaternions = np.empty((count, 4), "f")
    log_scales = np.empty((count, 3), "f")
    normals = np.empty((count, 3), "f")
    planarity = np.empty(count, "f")
    tree = cKDTree(centers)

    # Bound peak scratch memory independently of the number of landmarks.
    for start in range(0, count, 40_000):
        rows = slice(start, start + 40_000)
        distance, indices = tree.query(centers[rows], k=neighbors, workers=6)
        offsets = centers[indices] - centers[rows, None]
        reference = np.maximum(distance[:, -1:], world * 1.0e-6)
        weights = 1.0 / (1.0 + 2.0 * (distance / reference) ** 2)
        covariance = (
            offsets.transpose(0, 2, 1)
            @ (offsets * weights[:, :, None])
            / weights.sum(1)[:, None, None]
        )
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        spread = np.sqrt(np.maximum(eigenvalues, 1.0e-16))

        # A plane needs a small normal spread and two usable tangent directions.
        plane = np.clip(1.0 - 1.7 * spread[:, 0] / spread[:, 1], 0.0, 1.0) * np.clip(
            2.6 * spread[:, 1] / spread[:, 2], 0.0, 1.0
        )
        # eigh returns ascending eigenvalues. Build a right-handed frame
        # from the two strongest axes, then put the thin axis last.
        axes = eigenvectors[:, :, [2, 1, 0]].copy()
        axes[:, :, 2] = np.cross(axes[:, :, 0], axes[:, :, 1])
        normals[rows] = axes[:, :, 2]
        planarity[rows] = plane
        quaternions[rows] = Rotation.from_matrix(axes).as_quat(scalar_first=True)

        radius = np.maximum(0.86 * distance[:, 3], 0.43 * distance[:, 9])
        radius = np.maximum(radius, 0.85 * pixel_pitch[rows])
        radius = np.clip(radius, world * 0.00004, world * 2.0)
        radii[rows] = radius
        thickness = 1.0 - plane * 0.83
        log_scales[rows] = np.log(
            radius[:, None] * np.column_stack([1.0 + 0.075 * plane, 1.0 - 0.085 * plane, thickness])
        )
    return radii, quaternions, log_scales, normals, planarity


def _fill_guides(
    guide, centers, pitch, radii, reserved, directions, track_ids, errors, counts, starts
):
    """Populate the SurfaceGuide rows consumed by optimize and return the reliable landmark mask."""
    if (~reserved).sum() < 16:
        raise ValueError("Too few landmarks for surface guidance. Try Brush.")

    # Reserved landmarks contributed to initialization. Exclude them when
    # estimating the normals and weights used during ongoing supervision.
    _, _, _, normals, planarity = surface(centers[~reserved], pitch[~reserved])
    rays = unit(directions)
    mean_ray = unit(np.add.reduceat(rays, starts, axis=0))
    # Spread is a dimensionless chord-distance statistic, not an angle in degrees.
    spread = 2.0 * np.sqrt(
        np.add.reduceat(np.square(norm(rays - mean_ray[track_ids])), starts) / counts
    )
    rms_px = np.sqrt(np.add.reduceat(errors * errors, starts) / counts)
    reliability = (
        np.minimum(1.0, np.maximum(0.0, (counts - 2.0) / 5.0)) ** 0.5
        * np.clip((spread - 0.018) / 0.115, 0.0, 1.0) ** 0.5
        / (1.0 + (rms_px / 1.6) ** 2)
    )
    reliable = (counts >= 4) & (spread > 0.032) & (rms_px < 1.7) & ~reserved
    reliability[~reliable] = 0.0
    assert not reliability[reserved].any()

    # Small baselines imply uncertain depth. Allow more normal movement
    # there, but bound it relative to the local surface scale.
    uncertainty = (pitch * (rms_px + 0.45)) / (
        np.maximum(0.02, spread) * np.sqrt(np.maximum(2.0, counts * 0.5))
    )
    guide[:, 3] = reliability
    guide[~reserved, 4:7] = normals
    guide[~reserved, 7] = planarity
    guide[:, 9] = np.clip(uncertainty, 0.28 * radii, 4 * radii)
    guide[:, 10] = np.maximum(1.65 * radii, 1.1 * guide[:, 9])
    # Keep float64 confidence for the image grid, even though SurfaceGuide stores float32.
    return reliability, reliable


def _view_grid(output, pixels, weight, inverse_depth, image_shape):
    """Accumulate one camera's observations into inverse depth and confidence channels."""
    height, width = output.shape[:2]
    image_height, image_width = image_shape
    cells = np.clip(
        (pixels * [width / image_width, height / image_height]).astype(int),
        0,
        [width - 1, height - 1],
    )
    flat_cells = cells[:, 0] + cells[:, 1] * width

    def raster(values):
        sums = np.bincount(flat_cells, values, minlength=width * height)
        return sums.reshape(height, width).astype("f")

    def neighborhood(values):
        return cv.boxFilter(values, -1, (3, 3), normalize=False, borderType=cv.BORDER_CONSTANT)

    direct = raster(weight)
    total = neighborhood(direct)
    mean = neighborhood(raster(inverse_depth * weight)) / np.maximum(1.0e-8, total)
    variance = (
        neighborhood(raster(weight * inverse_depth * inverse_depth)) / np.maximum(1.0e-8, total)
        - mean * mean
    )
    scatter = np.sqrt(np.maximum(0.0, variance))
    agreement = np.clip(1.0 - scatter / np.maximum(0.00001, 0.07 * mean), 0.0, 1.0)

    # An isolated neighbor cannot fill an unmeasured cell. Conflicting
    # foreground and background depths reduce the vote at silhouettes.
    confidence = np.clip(0.5 * total + 0.8 * direct, 0.0, 1.0) * agreement
    confidence[(direct == 0) & (neighborhood(raster(np.ones(len(weight)))) < 2)] = 0
    trusted = confidence > MIN_GUIDE_CONFIDENCE
    output[:, :, 0] = np.where(trusted, mean, 0.0)
    output[:, :, 1] = np.where(trusted, confidence, 0.0)


def _depth_grids(image_shape, camera_count, track_ids, views, pixels, errors, depths, reliability):
    """Group observations by camera. A camera with no trusted depths keeps a zero grid."""
    use = (reliability[track_ids] > 0.10) & (errors <= 2.0)
    rows = np.flatnonzero(use)
    rows = rows[np.argsort(views[rows], kind="stable")]
    cuts = np.bincount(views[rows], minlength=camera_count).cumsum()[:-1]

    if not len(rows):
        # All unmeasured cells have the same zero value. A single sample per
        # camera avoids allocating dense guide images on trackless imports.
        return np.zeros((camera_count, 1, 1, 2), "f"), 0
    height, width = image_shape
    grids = np.zeros((camera_count, height // GRID_SPACING, width // GRID_SPACING, 2), "f")
    for camera, indices in enumerate(np.split(rows, cuts)):
        if len(indices) == 0:
            continue
        weight = reliability[track_ids[indices]] / (1 + (errors[indices] / 2.0) ** 2)
        _view_grid(grids[camera], pixels[indices], weight, 1.0 / depths[indices], image_shape)
    return grids, len(rows)


def build(scene: Path, enable=True):
    """Return point rows, SH planes, guide rows, optional per-view grids and setup statistics."""
    start = perf_counter()
    centers, rgb, track_ids, views, pixels, errors, camera_rows, _ = read_seed(scene)
    count = len(centers)
    counts = np.bincount(track_ids, minlength=count)
    if (scene / "colmap.json").is_file():
        if np.any(counts == 1):
            raise ValueError("Invalid single-observation COLMAP landmark.")
    elif counts.min() < 3:
        raise ValueError("Expected three or more observations of every native landmark.")
    assert np.all(track_ids[1:] >= track_ids[:-1])
    starts = counts.cumsum() - counts

    directions = centers[track_ids] - camera_rows[views, :3]
    depths = np.einsum("ij,ij->i", directions, camera_rows[views, 9:12])
    assert np.all(depths > 0)
    measured = counts > 0
    # Unknown depth has no measured pixel pitch. Its radius comes from local
    # neighbor distances alone. Do not invent pixels by projecting the seed.
    pitch = np.zeros(count, dtype=depths.dtype)
    if measured.any():
        pitch[measured] = np.minimum.reduceat(depths / camera_rows[views, 12], starts[measured])
    radii, rotations, log_scales, _, _ = surface(centers, pitch)

    # The point layout mirrors kernels.cu. Age starts at zero in column 7.
    points = np.zeros((count, 12), "f4")
    points[:, :3] = centers
    points[:, 3] = math.log(0.36 / 0.64)
    points[:, 4:7] = log_scales
    points[:, 8:12] = rotations
    sh = np.zeros((48, count), "f4")
    sh[:3] = ((rgb / 255.0 - 0.5) / 0.28209479177).T

    reserved = restricted(GUIDANCE_SPLIT_SEED, count)
    guide = np.zeros_like(points)
    guide[:, :3] = points[:, :3]
    guide[:, 8] = radii
    setup_seconds = perf_counter() - start
    report = dict(
        scene=scene.as_posix(),
        landmarks=count,
        photos=len(camera_rows),
        records=len(track_ids),
        reserved=int(reserved.sum()),
        world=scene_scale(centers),
        init_wall=setup_seconds,
    )
    if not enable:
        report["wall"] = perf_counter() - start
        return points, sh, guide, None, report

    if measured.all():
        reliability, reliable = _fill_guides(
            guide, centers, pitch, radii, reserved, directions, track_ids, errors, counts, starts
        )
    else:
        # The grouped reductions expect a contiguous row for every landmark.
        # Compute supervision in the measured subset, then scatter it back.
        reliability = np.zeros(count, dtype="f8")
        reliable = np.zeros(count, dtype=bool)
        if np.count_nonzero(measured & ~reserved) >= 16:
            compact = np.cumsum(measured)[track_ids] - 1
            guides = guide[measured]
            reliability[measured], reliable[measured] = _fill_guides(
                guides,
                centers[measured],
                pitch[measured],
                radii[measured],
                reserved[measured],
                directions,
                compact,
                errors,
                counts[measured],
                starts[measured],
            )
            guide[measured] = guides
        report["untracked_points"] = int((~measured).sum())
    grids, used = _depth_grids(
        json_read(scene / "images.json")["shape"],
        len(camera_rows),
        track_ids,
        views,
        pixels,
        errors,
        depths,
        reliability,
    )
    report.update(
        active=int(reliable.sum()),
        anchor_confidence=np.percentile(reliability[reliable], [10, 50, 90])
        if reliable.any()
        else [0.0, 0.0, 0.0],
        guide_obs=used,
        coverage=np.percentile((grids[..., 1] > 0.0).mean((1, 2)), [0, 10, 50, 90, 100]),
        mean_weight=grids[..., 1].mean(),
        confidence_cost=perf_counter() - start - setup_seconds,
        wall=perf_counter() - start,
    )
    return points, sh, guide, grids, report
