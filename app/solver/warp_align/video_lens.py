"""Small, regularized effective-lens solve for single-sensor ordered video.

Select tracks deterministically across the sensor, including motion support frames.
Couple centers, rotations, per-exposure focal lengths, principal points, radial terms
and 3D points via a Schur complement. These parameters describe the delivered video.
Digital stabilization can make them differ from the physical lens calibration.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.linalg.lapack import dposv
from scipy.sparse import bsr_matrix
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from . import health, recovery, refinement
from .support import norm, sha, write


def project(camera_points, lens):
    """Project using the five-parameter lens rows (f, cx, cy, k1, k2) of the optimizer."""
    normalized = camera_points[:, :2] / camera_points[:, 2:]
    radius_squared = np.einsum("ij,ij->i", normalized, normalized)
    return (
        lens[:, 1:3]
        + normalized
        * (lens[:, 0] * (1.0 + radius_squared * (lens[:, 3] + radius_squared * lens[:, 4])))[
            :, None
        ]
    )


def jacobian(camera_points, rotations, lens, xy):
    """Differentiate sensor pixel error with respect to a point, pose and five lens parameters."""
    normalized = camera_points[:, :2] / camera_points[:, 2:]
    x, y = normalized.T
    focal, cx, cy, k1, k2 = lens.T
    radius_squared = x * x + y * y
    radial_scale = 1.0 + radius_squared * (k1 + radius_squared * k2)
    residual = normalized * (focal * radial_scale)[:, None] + lens[:, 1:3] - xy
    radial_slope = 2.0 * (k1 + 2 * radius_squared * k2)
    focal_over_depth = focal / camera_points[:, 2]
    projection_jacobian = np.empty((len(camera_points), 2, 3), "f8")
    projection_jacobian[:, 0, 0] = focal_over_depth * (radial_scale + radial_slope * x * x)
    projection_jacobian[:, 0, 1] = projection_jacobian[:, 1, 0] = (
        focal_over_depth * radial_slope * x * y
    )
    projection_jacobian[:, 1, 1] = focal_over_depth * (radial_scale + radial_slope * y * y)
    projection_jacobian[:, :, 2] = (
        -projection_jacobian[:, :, 0] * x[:, None] - projection_jacobian[:, :, 1] * y[:, None]
    )
    point_jacobian = projection_jacobian @ rotations
    camera_jacobian = np.empty((len(camera_points), 2, 11), "f8")
    camera_jacobian[:, :, 0] = (
        -projection_jacobian[:, :, 1] * camera_points[:, 2:]
        + projection_jacobian[:, :, 2] * camera_points[:, 1:2]
    )
    camera_jacobian[:, :, 1] = (
        projection_jacobian[:, :, 0] * camera_points[:, 2:]
        - projection_jacobian[:, :, 2] * camera_points[:, :1]
    )
    camera_jacobian[:, :, 2] = (
        -projection_jacobian[:, :, 0] * camera_points[:, 1:2]
        + projection_jacobian[:, :, 1] * camera_points[:, :1]
    )
    camera_jacobian[:, :, 3:6] = -point_jacobian
    camera_jacobian[:, :, 6] = normalized * radial_scale[:, None]
    camera_jacobian[:, :, 7:9] = np.eye(2)
    camera_jacobian[:, :, 9] = normalized * (focal * radius_squared)[:, None]
    camera_jacobian[:, :, 10] = camera_jacobian[:, :, 9] * radius_squared[:, None]
    return residual, point_jacobian, camera_jacobian


def gauge(centers, rotations, reference):
    """Restore the initial camera frame with a single proper similarity."""
    x = centers - centers.mean(0)
    y = reference - reference.mean(0)
    u, _, vt = np.linalg.svd(y.T @ x)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    rotation = u @ vt
    scale = np.sum((x @ rotation.T) * y) / np.sum(x * x)
    return scale * x @ rotation.T + reference.mean(0), rotations @ rotation.T, scale, rotation


def sparse_system(product, Hc, prior_weight, neighbor_weight):
    """Assemble the same regularized normal system without an N by N dense array."""
    from scipy.sparse import diags

    camera_count, block_width = Hc.shape[:2]
    blocks = bsr_matrix(
        (Hc, np.arange(camera_count), np.arange(camera_count + 1)),
        shape=(camera_count * block_width, camera_count * block_width),
    )
    w0 = np.r_[np.zeros(6), prior_weight]
    dw = np.tile(np.r_[np.zeros(6), neighbor_weight], camera_count - 1)
    diagonal = np.tile(w0, camera_count)
    diagonal[block_width:] += dw
    diagonal[:-block_width] += dw
    return (blocks - product).tocsc() + diags(
        [-dw, diagonal, -dw],
        [-block_width, 0, block_width],
        shape=(camera_count * block_width, camera_count * block_width),
        format="csc",
    )


def _dense_system(product, camera_blocks, prior_weight, neighbor_weight):
    """Form the small camera-only Schur system with a five-column lens penalty.

    Each adjacent lens pair contributes +w to its two diagonals and -w to both
    cross terms. The first six pose entries of each camera remain unpenalized.
    """
    view_count, block_width, _ = camera_blocks.shape
    view_indices = np.arange(view_count)
    lens_indices = (block_width * view_indices[:, None] + np.arange(6, block_width)).ravel()
    reduced = product.toarray()
    reduced *= -1.0
    reduced.reshape(view_count, block_width, view_count, block_width)[
        view_indices, :, view_indices, :
    ] += camera_blocks
    reduced[lens_indices, lens_indices] += np.tile(prior_weight, view_count)
    reduced[lens_indices[5:], lens_indices[5:]] += np.tile(neighbor_weight, view_count - 1)
    reduced[lens_indices[:-5], lens_indices[:-5]] += np.tile(neighbor_weight, view_count - 1)
    reduced[lens_indices[5:], lens_indices[:-5]] -= np.tile(neighbor_weight, view_count - 1)
    reduced[lens_indices[:-5], lens_indices[5:]] -= np.tile(neighbor_weight, view_count - 1)
    return reduced


def _solve_reduced(reduced, rhs, sparse):
    """Use sparse LU for long tracks or in-place Cholesky for the small dense system."""
    if sparse:
        from scipy.sparse.linalg import splu

        # Unit-diagonal scaling keeps focal and world increments comparable.
        scale = 1.0 / np.sqrt(np.maximum(reduced.diagonal(), 1.0e-20))
        system = reduced.multiply(scale[:, None]).multiply(scale).tocsc()
        factorization = splu(
            system,
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0.01,
            options={"SymmetricMode": True},
        )
        camera_step = scale * factorization.solve(scale * rhs)
        info = 0
        del factorization, system
    else:
        factor, camera_step, info = dposv(reduced.T, rhs, overwrite_a=True, overwrite_b=True)
        del factor
    if info or not np.isfinite(camera_step).all():
        raise RuntimeError("Ill-conditioned variable camera solution")
    return camera_step


def solve(cal, points, track_ids, views, xy, *, verbose=False):
    """Fit pose and effective lens parameters jointly for a bounded eight-stage schedule.

    Per-camera increments contain three rotation, three center and five sensor
    components. Only the five sensor terms carry a temporal penalty. Return
    the expanded lens rows used by the rectifier and diagnostic projections.
    """
    centers, rotations, focal, principal = cal
    anchor = centers.copy()
    view_count = len(centers)
    point_count = len(points)
    block_width = 11
    # The dense factor becomes expensive beyond 600 MiB. Use sparse
    # elimination for longer videos while retaining all camera variables.
    sparse = (view_count * block_width) ** 2 * 8 > 600 * 1024**2
    lens = np.tile(np.r_[focal, principal, 0.0, 0.0], (view_count, 1))
    prior = lens.copy()
    # Assume half a pixel of observation noise. Only neighboring lens parameters
    # receive a smoothness penalty. The trajectory is free to turn or change speed.
    prior_weight = (
        0.50 / np.array([0.034 * focal, 0.022 * focal, 0.022 * focal, 0.026, 0.048])
    ) ** 2
    neighbor_weight = (
        0.50 / np.array([0.007 * focal, 0.006 * focal, 0.006 * focal, 0.012, 0.026])
    ) ** 2

    def penalty(candidate_lens):
        return np.sum((candidate_lens - prior) ** 2 * prior_weight) + np.sum(
            np.diff(candidate_lens, axis=0) ** 2 * neighbor_weight
        )

    # The measurement bank is track-major. Keep a second permutation for the
    # camera sums so neither reduction needs a dense observation matrix.
    order = np.argsort(views, kind="stable")
    start = np.r_[0, np.flatnonzero(np.diff(track_ids)) + 1]
    point_columns = track_ids[order]
    view_offsets = np.r_[0, np.bincount(views, minlength=view_count).cumsum()].astype("i4")

    def sum_by_track(values):
        return np.add.reduceat(values, start, axis=0)

    def sum_by_camera(values):
        # Avoid materializing two copies of large nobs x 11 x 11 matrices.
        sums = np.zeros((view_count,) + values.shape[1:], dtype="f8")
        for first in range(0, view_count, 48):
            stop = min(view_count, first + 48)
            sums[first:stop] = np.add.reduceat(
                values[order[view_offsets[first] : view_offsets[stop]]],
                view_offsets[first:stop] - view_offsets[first],
                axis=0,
            )
        return sums

    def coupling_matrix(data):
        return bsr_matrix(
            (np.ascontiguousarray(data[order]), point_columns, view_offsets),
            shape=(block_width * view_count, 3 * point_count),
        )

    def camera_space(camera_centers, camera_rotations, world_points):
        return np.einsum(
            "nij,nj->ni", camera_rotations[views], world_points[track_ids] - camera_centers[views]
        )

    log = []
    for iteration, cutoff in enumerate([2.5, 1.5, 1.05, 0.8, 0.7, 0.62, 0.6, 0.6]):
        iteration_start = time.perf_counter()
        camera_points = camera_space(centers, rotations, points)
        if camera_points[:, 2].min() <= 0:
            raise ValueError("Point outside the forward frustum")
        residual, point_jacobian, camera_jacobian = jacobian(
            camera_points, rotations[views], lens[views], xy
        )
        squared_error = np.einsum("ij,ij->i", residual, residual)
        weight = 1.0 / (1 + squared_error / cutoff**2)
        before = np.sum(np.log1p(squared_error / cutoff**2)) * cutoff**2 + penalty(lens)
        weighted_points = point_jacobian.transpose(0, 2, 1) * weight[:, None, None]
        weighted_cameras = camera_jacobian.transpose(0, 2, 1) * weight[:, None, None]
        point_blocks = sum_by_track(weighted_points @ point_jacobian)
        camera_blocks = sum_by_camera(weighted_cameras @ camera_jacobian)
        point_rhs = sum_by_track(np.einsum("nij,nj->ni", weighted_points, residual))
        camera_rhs = sum_by_camera(np.einsum("nij,nj->ni", weighted_cameras, residual))
        coupling = weighted_cameras @ point_jacobian
        del point_jacobian, camera_jacobian, weighted_cameras, weighted_points
        # Scale the diagonal damping by local curvature. Focal length, rotation
        # and scene coordinates have different units.
        damping = max(1.0e-8, 1.0e-6 * 0.25**iteration)
        for blocks in (point_blocks, camera_blocks):
            blocks += (
                np.eye(blocks.shape[1])
                * damping
                * np.maximum(1.0e-10, blocks.diagonal(axis1=1, axis2=2))[:, None, :]
            )
        point_inverse = np.linalg.inv(point_blocks)
        cross_matrix = coupling_matrix(coupling)
        elimination = coupling_matrix(coupling @ point_inverse[track_ids])
        normal_end = time.perf_counter()
        del coupling
        product = elimination @ cross_matrix.T
        if sparse:
            reduced = sparse_system(product, camera_blocks, prior_weight, neighbor_weight)
        else:
            reduced = _dense_system(product, camera_blocks, prior_weight, neighbor_weight)
        del product
        camera_rhs[:, 6:] += (lens - prior) * prior_weight
        neighbor_gradient = np.diff(lens, axis=0) * neighbor_weight
        camera_rhs[1:, 6:] += neighbor_gradient
        camera_rhs[:-1, 6:] -= neighbor_gradient
        rhs = elimination @ point_rhs.ravel() - camera_rhs.ravel()
        assembly_end = time.perf_counter()
        camera_step = _solve_reduced(reduced, rhs, sparse)
        del reduced, elimination
        solve_end = time.perf_counter()
        # Back-substitute the solved camera increments into independent 3D point systems.
        point_step = -np.einsum(
            "nij,nj->ni", point_inverse, point_rhs + (cross_matrix.T @ camera_step).reshape(-1, 3)
        )
        camera_step = camera_step.reshape(view_count, block_width)
        # Backtrack the joint update. Reject a point behind a camera, a focal
        # change beyond 20 percent of the original, or an increase in robust cost.
        accepted = False
        for factor in [1.0, 0.5, 0.25, 0.125]:
            trial_centers = centers + factor * camera_step[:, 3:6]
            trial_rotations = (
                Rotation.from_rotvec(factor * camera_step[:, :3]).as_matrix() @ rotations
            )
            trial_lens = lens + factor * camera_step[:, 6:]
            trial_points = points + factor * point_step
            camera_points = camera_space(trial_centers, trial_rotations, trial_points)
            if (
                camera_points[:, 2].min() <= 0
                or np.any(trial_lens[:, 0] < 0.8 * focal)
                or np.any(trial_lens[:, 0] > 1.2 * focal)
            ):
                continue
            diff = project(camera_points, trial_lens[views]) - xy
            candidate_squared_error = np.einsum("ij,ij->i", diff, diff)
            after = np.log1p(candidate_squared_error / cutoff**2).sum() * cutoff**2 + penalty(
                trial_lens
            )
            if after < before:
                accepted = True
                points, centers, rotations, lens = (
                    trial_points,
                    trial_centers,
                    trial_rotations,
                    trial_lens,
                )
                break
        if not accepted:
            raise RuntimeError("No valid step in the fixed schedule")
        row = dict(
            step=iteration + 1,
            p50_before=float(np.sqrt(np.median(squared_error))),
            p50_after=float(np.sqrt(np.median(candidate_squared_error))),
            p90_after=float(np.sqrt(np.percentile(candidate_squared_error, 90))),
            scale=factor,
            cost_before=float(before),
            cost_after=float(after),
            normal=normal_end - iteration_start,
            schur=assembly_end - normal_end,
            solve=solve_end - assembly_end,
            wall=time.perf_counter() - iteration_start,
        )
        log.append(row)
        if verbose:
            print(
                iteration + 1,
                *(
                    str(metric) + "=" + str(round(row[metric], 4))
                    for metric in ["p50_after", "p90_after", "normal", "schur", "solve", "wall"]
                ),
                flush=True,
            )
    centers, rotations, _, _ = gauge(centers, rotations, anchor)
    # Expand f to fx and fy. Unused higher-order sensor terms remain zero.
    output_lens = np.zeros((view_count, 12))
    output_lens[:, :2] = lens[:, 0:1]
    output_lens[:, 2:6] = lens[:, 1:]
    return centers, rotations, output_lens, log


def checks(t):
    """Reserve entire track IDs for the lens update using a repeatable draw."""
    return np.random.default_rng(69024).random(int(t[-1]) + 1) < 0.2


def sample(bank, cal, shape):
    """Choose measurements across sensor cells and reject any overlap with reserved IDs."""
    dist = refinement.distribute(*bank, cal, audit_support=True)
    ids, points, track_ids, views, pixels = dist
    focal, principal, centers, rotations = cal
    test = checks(bank[0])
    allowed = ~test[ids]
    # Spatially distributed draws at every camera with useful angular change.
    if not len(track_ids):
        raise ValueError("No complete tracks support lens recovery")
    first = np.r_[0, np.flatnonzero(np.diff(track_ids)) + 1]
    count = np.diff(np.r_[first, len(track_ids)])
    rays = points[track_ids] - centers[views]
    rays /= np.maximum(1.0e-12, norm(rays)[:, None])
    span = np.maximum.reduceat(norm(rays - rays[first[track_ids]]), first)
    predicted, _ = refinement.project(points, track_ids, views, cal)
    residual = norm(predicted - pixels)
    height, width = shape
    grid_width, grid_height = (6, 10) if height >= width else (10, 6)
    x = (pixels[:, 0] * grid_width / width).astype("i4").clip(0, grid_width - 1)
    y = (pixels[:, 1] * grid_height / height).astype("i4").clip(0, grid_height - 1)
    cell = (views * grid_height + y) * grid_width + x
    score = (
        0.55 * np.minimum(1.0, span[track_ids] / 0.24)
        + 0.38 * np.minimum(1.0, (count[track_ids] - 2) / 6.0)
        - 0.28 * np.minimum(1.0, residual / 2.0)
        + np.random.default_rng(247).random(len(track_ids)) * 0.82
    )
    score[~allowed[track_ids]] = -np.inf
    top = np.full(len(centers) * grid_width * grid_height, -np.inf)
    np.maximum.at(top, cell, score)
    keep = np.zeros(len(points), bool)
    keep[track_ids[(score == top[cell]) & np.isfinite(score)]] = True
    chosen = np.flatnonzero(keep[track_ids])
    a = track_ids[chosen]
    j = chosen - first[a]
    s = (count[a] - 1) / 17.0
    take = chosen[(s <= 1.0) | (j == np.rint(np.rint(j / s) * s))]
    which, compact_ids = np.unique(track_ids[take], return_inverse=True)
    hits = np.bincount(views[take], minlength=len(centers))
    if np.any(test[ids[which]]):
        raise RuntimeError("Overlapping lens fit and diagnostic tracks")
    return (
        (centers, rotations, focal, principal),
        points[which],
        compact_ids.astype("i4"),
        views[take],
        pixels[take],
        hits,
        ids[which],
    )


def fixed(cal):
    """Expand shared pinhole parameters to per-camera undistorted sensor rows."""
    focal, principal, centers, rotations = cal
    intrinsics = np.zeros((len(centers), 12))
    intrinsics[:, :2] = focal
    intrinsics[:, 2:4] = principal
    return centers, rotations, intrinsics


def deproject(uv, intrinsics):
    """Invert radial distortion by seven fixed-point updates on normalized pixels."""
    distorted = (uv - intrinsics[:, 2:4]) / intrinsics[:, :2]
    estimate = distorted
    for _ in range(7):
        r2 = (estimate * estimate).sum(1)
        estimate = distorted / (1.0 + r2 * (intrinsics[:, 4] + r2 * intrinsics[:, 5]))[:, None]
    return estimate


def predictions(sol, bank):
    """Triangulate each track from its end views and predict its middle view on the sensor."""
    centers, rotations, intrinsics = sol
    track_ids, view_ids, xy = bank
    starts = np.r_[0, np.flatnonzero(np.diff(track_ids)) + 1]
    counts = np.diff(np.r_[starts, len(track_ids)])
    first_rows = starts
    last_rows = starts + counts - 1
    middle_rows = starts + counts // 2

    def ray(i):
        vec = np.c_[deproject(xy[i], intrinsics[view_ids[i]]), np.ones(len(i))]
        return np.einsum("ni,nij->nj", vec / norm(vec)[:, None], rotations[view_ids[i]])

    first_view = view_ids[first_rows]
    last_view = view_ids[last_rows]
    middle_view = view_ids[middle_rows]
    first_ray, last_ray = ray(first_rows), ray(last_rows)
    base = centers[last_view] - centers[first_view]

    def dot(m, n):
        return np.einsum("ni,ni->n", m, n)

    cosine = dot(first_ray, last_ray)
    denominator = 1 - cosine * cosine
    ax = dot(first_ray, base)
    ay = dot(last_ray, base)
    first_distance = (ax - cosine * ay) / np.maximum(denominator, 1.0e-14)
    last_distance = (cosine * ax - ay) / np.maximum(denominator, 1.0e-14)
    midpoint = 0.5 * (
        centers[first_view]
        + centers[last_view]
        + first_ray * first_distance[:, None]
        + last_ray * last_distance[:, None]
    )
    predicted = np.einsum("nij,nj->ni", rotations[middle_view], midpoint - centers[middle_view])
    valid = (
        (denominator > 1.0e-14) & (first_distance > 0) & (last_distance > 0) & (predicted[:, 2] > 0)
    )
    predicted[~valid] = [0.0, 0.0, 1.0]
    errors = norm(project(predicted, intrinsics[middle_view][:, [0, 2, 3, 4, 5]]) - xy[middle_rows])
    valid &= np.isfinite(errors)
    errors[~valid] = 2 * norm(np.median(intrinsics[:, 2:4], axis=0))
    long_tracks = (last_view - first_view) >= max(12, round(len(centers) * 0.10))
    return errors, long_tracks, ~valid


def metrics(sol, bank, which=None):
    """Report counts, invalid depths, median and tail errors for the chosen track IDs."""
    errors, long_tracks, invalid = predictions(sol, bank)
    test = checks(bank[0]) if which is None else which
    out = {}
    for name, use in [
        ("all", np.ones(len(long_tracks), bool)),
        ("near", ~long_tracks),
        ("long", long_tracks),
    ]:
        mask = use & test
        sample_errors = errors[mask]
        if len(sample_errors):
            out[name] = dict(
                n=len(sample_errors),
                invalid=int(invalid[mask].sum()),
                p50=float(np.median(sample_errors)),
                p90=float(np.percentile(sample_errors, 90)),
                over5=float(np.mean(sample_errors > 5.0)),
            )
    return out


@dataclass
class Recovery:
    """One inseparable result linking native sensors, virtual cameras and image measurements."""

    calibration: tuple  # pinhole virtual calibration in original observation order
    tracks: tuple  # complete tracks inside the virtual image bounds
    index: np.ndarray  # active index in the original observation list
    K: np.ndarray  # raw effective calibration, active observations
    turn: np.ndarray  # virtual to sensor rotations
    evidence: dict

    def mapper(self, shape):
        """Build a per-exposure mapper for the fitted OpenCV radial model."""
        height, width = shape
        focal, principal = self.calibration[:2]
        virtual = np.array(
            [[focal, 0.0, principal[0] - 0.5], [0.0, focal, principal[1] - 0.5], [0.0, 0.0, 1.0]]
        )

        def maps(k):
            K = self.K[k]
            native = np.array([[K[0], 0.0, K[2] - 0.5], [0.0, K[1], K[3] - 0.5], [0.0, 0.0, 1.0]])
            xy = cv.initUndistortRectifyMap(
                native,
                np.r_[K[4:6], 0.0, 0.0],
                self.turn[k].T,
                virtual,
                (width, height),
                cv.CV_32FC1,
            )
            return checked_map(shape, *xy)

        return maps


def check_subset(before, after):
    """Require a genuine improvement on complete tracks excluded from this update."""
    issues = []
    for group in ("all", "near", "long"):
        a = before.get(group)
        b = after.get(group)
        if not a or not b or a["n"] < 100 or a["n"] != b["n"]:
            issues.append("too few reserved " + group + " tracks")
            continue
        if b["invalid"] - a["invalid"] > 0.005 * a["n"]:
            issues.append(group + " lost valid depth")
        if group in ("all", "long") and b["p90"] > 1.05 * a["p90"]:
            issues.append(group + " tail increased")
        if group == "near" and b["p50"] > 1.05 * a["p50"]:
            issues.append("near median increased")
        if group == "long" and b["p50"] > 0.90 * a["p50"]:
            issues.append("long median did not improve by 10%")
    return issues


def project_sensor(r, K):
    """Apply the expanded sensor parameters to normalized, already rotated rays."""
    r2 = np.sum(r * r, axis=-1)
    g = 1.0 + r2 * (K[..., 4] + r2 * K[..., 5])
    return r * (K[..., :2] * g[..., None]) + K[..., 2:4]


def rectifier(K, shape):
    """Align the new optical axis to each original image center before cropping.
    Choose one common virtual lens that fits the entire border in every image.
    The actual dense resampler below verifies every mapped pixel as well.
    """
    h, w = shape
    center = np.array([w, h], dtype=float) / 2
    if not np.isfinite(K).all() or np.min(K[:, :2]) <= 0:
        raise ValueError("Invalid sensor estimates")
    if np.max(np.abs((K[:, 2:4] - center) / (2 * center))) > 0.12:
        raise ValueError("Recovered optical center shifted too far")
    corners = np.array([[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]], dtype=float)
    maxr = np.max(
        np.linalg.norm((corners[None] - K[:, None, 2:4]) / K[:, None, :2], axis=2), axis=1
    )
    r2 = (np.linspace(0.0, 1.0, 48)[None, :] * maxr[:, None] ** 2) * 1.35
    derivative = 1 + 3.0 * K[:, 4:5] * r2 + 5.0 * K[:, 5:6] * r2**2
    if np.min(derivative) < 0.28 or np.max(derivative) > 2.4:
        raise ValueError("Radial projection is not reliable near image edges")
    z = np.c_[deproject(np.tile(center, (len(K), 1)), K), np.ones(len(K))]
    z /= norm(z)[:, None]
    axis = np.cross([0.0, 0.0, 1.0], z)
    tilt = np.arctan2(norm(axis), z[:, 2])
    turn = Rotation.from_rotvec(
        axis * (tilt / np.maximum(norm(axis), 1.0e-14))[:, None]
    ).as_matrix()
    xs = np.linspace(0.5, w - 0.5, 96)
    ys = np.linspace(0.5, h - 0.5, 96)
    border = np.vstack(
        [
            np.c_[xs, xs * 0 + 0.5],
            np.c_[xs, xs * 0 + h - 0.5],
            np.c_[ys * 0 + 0.5, ys],
            np.c_[ys * 0 + w - 0.5, ys],
        ]
    )
    normalized = deproject(
        border[None].repeat(len(K), axis=0).reshape(-1, 2), np.repeat(K, len(border), axis=0)
    )
    residual = project_sensor(normalized, np.repeat(K, len(border), axis=0)) - np.tile(
        border, (len(K), 1)
    )
    inverse_error = float(norm(residual).max())
    if not np.isfinite(inverse_error) or inverse_error > 0.05:
        raise ValueError("Sensor inverse did not converge")

    def outline(f):
        rays = np.c_[(border - center) / f, np.ones(len(border))]
        q = (turn @ rays.T).transpose(0, 2, 1)
        if np.min(q[:, :, 2]) < 0.1:
            return None
        return project_sensor(q[:, :, :2] / q[:, :, 2:], K[:, None])

    def fits(f):
        r = outline(f)
        return r is not None and np.all((r >= 1.1) & (r <= np.array([w, h]) - 1.1))

    mid = float(np.median(K[:, 0]))
    lo = 0.55 * mid
    hi = 1.21 * mid
    if not fits(hi):
        raise ValueError("No common view without excessive cropping")
    for _ in range(15):
        f = 0.5 * (lo + hi)
        if fits(f):
            hi = f
        else:
            lo = f
    f = float(np.ceil(hi))
    px = outline(f).reshape(len(K), 4, -1, 2)
    border_order = np.concatenate([px[:, 0], px[:, 3], px[:, 1, ::-1], px[:, 2, ::-1]], axis=1)
    x, y = border_order.transpose(2, 0, 1)
    area = (
        0.5
        * np.abs(np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1), axis=1))
        / ((w - 1) * (h - 1))
    )
    if not np.all(np.isfinite(area)) or float(np.min(area)) < 0.70 or float(np.median(area)) < 0.80:
        raise ValueError("Too much original image area would be lost")
    info = dict(
        virtual_f=f,
        inverse_error_px=inverse_error,
        max_tilt_deg=float(np.degrees(tilt).max()),
        area_percentiles=np.percentile(area, [0, 10, 50, 90, 100]).tolist(),
        area_fraction=area.tolist(),
    )
    return turn, f, center, info


def remap_observations(v, u, K, turn, f, p):
    """Send measured pixels through the inverse lens and into the common virtual pinhole."""
    out = np.empty_like(u, dtype=np.float64)
    for start in range(0, len(u), 180000):
        sl = slice(start, start + 180000)
        ix = v[sl]
        xy = deproject(u[sl], K[ix])
        q = np.einsum("ni,nij->nj", np.c_[xy, np.ones(len(ix))], turn[ix])
        if (q[:, 2] <= 0.1).any():
            raise ValueError("Invalid reprojected ray")
        out[sl] = q[:, :2] / q[:, 2:] * f + p
    if not np.isfinite(out).all():
        raise ValueError("Invalid rectified pixels")
    return out


def inbounds(full, shape):
    """Reindex only after the all-observation checks. No camera may disappear."""
    t, v, u = full
    mask = ((u >= 0.5) & (u <= np.array(shape[::-1], float) - 0.5)).all(1)
    count = np.bincount(t[mask], minlength=t[-1] + 1)
    valid = mask & (count[t] >= 3)
    if not valid.any():
        raise ValueError("No complete tracks in rectified images")
    return (np.unique(t[valid], return_inverse=True)[1].astype("i4"), v[valid], u[valid]), dict(
        total=int(len(t)),
        outside=int((~mask).sum()),
        short=int(np.sum(mask & ~valid)),
        remaining=int(valid.sum()),
    )


def inspect_all(cal, bank, active, train, trace, *, to_sensor=None):
    """Evaluate the same consistency check on all active and training-only camera sets."""
    values = {}
    for key, mask in (("all", active), ("training", active & train)):
        if key == "training" and np.array_equal(mask, active):
            values[key] = values["all"]
            continue
        ix, sub, _ = recovery.subset(mask, bank)
        values[key] = health.inspect(recovery.restrict(cal, ix), *sub, trace, to_sensor=to_sensor)
    return values


def audit_sensor(sol, bank, train):
    """Run the existing pixel guard on the uncropped native sensor too."""
    report = {}
    for label, mask in (("all", np.ones(len(train), bool)), ("training", train)):
        if label == "training" and np.all(mask):
            report[label] = report["all"]
            continue
        ix, obs, _ = recovery.subset(mask, bank)
        state = metrics(tuple(a[ix] for a in sol), obs, np.ones(int(obs[0][-1]) + 1, bool))
        long = state.get("long", {})
        state["ok"] = bool(
            state["all"]["over5"] <= 0.18 and (long.get("n", 0) < 100 or long["p50"] <= 3.0)
        )
        report[label] = state
    return report


def attempt(cal, active, full, train, shape, trace, folder, log):
    """One guarded fit. The rescue keeps every initially placed camera. Fail closed."""
    tic = time.perf_counter()
    log.update(attempted=True, accepted=False)
    try:
        source_ids, bank, _ = recovery.subset(active, full)
        initial = recovery.restrict(cal, source_ids)
        tracks, view_indices, observations = bank
        # Healthy jobs skip this additional fit.
        base, points, ids, views, marks, camera_hits, fit_track_ids = sample(bank, initial, shape)
        log.update(
            cameras=len(source_ids),
            sample_tracks=len(fit_track_ids),
            observations=len(views),
            min_observations=int(camera_hits.min()),
            sample_s=time.perf_counter() - tic,
        )
        if camera_hits.min() < 32 or len(fit_track_ids) < 100:
            raise ValueError("Too little distributed support to adjust the lens")
        with threadpool_limits(limits=5, user_api="blas"):
            fitted_centers, fitted_rotations, lenses, history = solve(
                base, points, ids, views, marks
            )
        solution = (fitted_centers, fitted_rotations, lenses)
        log.update(
            steps=history,
            focal_percentiles=np.percentile(lenses[:, 0], [0, 10, 50, 90, 100]).tolist(),
            fit_s=time.perf_counter() - tic - log["sample_s"],
        )
        if not (
            np.isfinite(fitted_centers).all()
            and np.isfinite(fitted_rotations).all()
            and np.isfinite(lenses).all()
        ):
            raise ValueError("Non-finite lens recovery")
        before = metrics(fixed(initial), bank)
        after = metrics(solution, bank)
        log.update(reserved_before=before, reserved_after=after)
        issues = check_subset(before, after)
        if issues:
            raise ValueError(", ".join(issues))
        sensor_report = audit_sensor(solution, bank, train[source_ids])
        log["sensor"] = sensor_report
        # Check predictions on the original sensor before any helpful cropping is possible.
        if not all(q["ok"] for q in sensor_report.values()):
            raise ValueError("Uncropped sensor prediction failed")
        turn, virtual_focal, virtual_principal, rect = rectifier(lenses, shape)
        log.update(rectification=rect)
        virtual_pixels = remap_observations(
            view_indices, observations, lenses, turn, virtual_focal, virtual_principal
        )
        centers = cal[2].copy()
        rotations = cal[3].copy()
        centers[source_ids] = fitted_centers
        rotations[source_ids] = turn.transpose(0, 2, 1) @ fitted_rotations
        calibrated = (virtual_focal, virtual_principal, centers, rotations)
        # Rebuild full-bank indices with all active observations. Includes
        # motion-only views if present, but never adds them to Brush inputs.
        updated = (tracks, source_ids[view_indices].astype("i4"), virtual_pixels)
        full_tests = inspect_all(calibrated, updated, active, train, trace)
        log["before_bounds"] = full_tests
        if not all(q["ok"] for q in full_tests.values()):
            raise ValueError("Rectified geometry failed before clipping to image bounds")
        bounded, discard = inbounds(updated, shape)
        log["bounds"] = discard
        stats = inspect_all(calibrated, bounded, active, train, trace)
        log["after_bounds"] = stats
        if not all(q["ok"] for q in stats.values()):
            raise ValueError("Rectified geometry failed on retained observations")
        support_per_view = np.bincount(bounded[1], minlength=len(active))[active]
        if support_per_view.min() < recovery.MIN_MARKS:
            raise ValueError("Lost support at an image boundary")
        np.savez(
            folder / "video_lens.npz",
            active=source_ids,
            K=lenses,
            C=fitted_centers,
            R=fitted_rotations,
            turn=turn,
            f=virtual_focal,
            pp=virtual_principal,
            fit_ids=fit_track_ids,
            reserved=np.flatnonzero(checks(tracks)),
        )
        log["accepted"] = True
        return Recovery(calibrated, bounded, source_ids, lenses, turn, log)
    except (
        ValueError,
        RuntimeError,
        IndexError,
        ArithmeticError,
        MemoryError,
        np.linalg.LinAlgError,
    ) as ex:
        log["reason"] = str(ex) or type(ex).__name__
        return None
    finally:
        log["seconds"] = time.perf_counter() - tic
        write(folder / "video_lens.json", log)


def checked_map(shape, map_x, map_y):
    """Reject a map if even one output pixel points outside the source image."""
    height, width = shape
    edges = np.array(
        [map_x.min(), map_y.min(), width - 1.0 - map_x.max(), height - 1.0 - map_y.max()]
    )
    if not np.isfinite(edges).all() or edges.min() < -1.0e-3:
        raise ValueError("A virtual camera would create a border")
    return map_x, map_y, float(edges.min())


def rectify_images(model, source, target, names, indices, shape):
    """Preserve staged images. Each new JPEG matches the exported pinhole camera."""
    tic = time.perf_counter()
    height, width = shape
    target.mkdir(parents=True, exist_ok=False)
    maps = model.mapper(shape)

    def convert(pair):
        """Generate the matching OpenCV remap for one camera and verify border coverage."""
        name, index = pair
        k = int(np.searchsorted(model.index, index))
        if k >= len(model.index) or int(model.index[k]) != index:
            raise ValueError("A training view has no lens record")
        map_x, map_y, margin = maps(k)
        frame = cv.imdecode(
            np.frombuffer((source / name).read_bytes(), "u1"),
            cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION,
        )
        if frame is None or frame.shape[:2] != (height, width):
            raise ValueError("A staged image has changed")
        dest = target / name
        image = cv.remap(frame, map_x, map_y, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
        ok, encoded = cv.imencode(
            ".jpg",
            image,
            [
                cv.IMWRITE_JPEG_QUALITY,
                98,
                cv.IMWRITE_JPEG_SAMPLING_FACTOR,
                cv.IMWRITE_JPEG_SAMPLING_FACTOR_444,
            ],
        )
        if not ok:
            raise ValueError("Unable to save a rectified frame")
        dest.write_bytes(encoded.tobytes())
        return sha(dest), margin

    threads = max(1, min(6, int(128000000 / (height * width * 6))))
    with ThreadPoolExecutor(threads) as pool:
        result = list(pool.map(convert, zip(names, indices, strict=True)))
    return [a for a, b in result], dict(
        images=len(result),
        min_border_px=min(b for a, b in result),
        seconds=time.perf_counter() - tic,
    )
