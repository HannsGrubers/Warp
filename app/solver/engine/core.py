"""Fixed-intrinsics bundle adjustment across the Python and C# boundary.

Python chooses the schedule and evaluates trial steps. PoseWorker.cs builds
the reduced system in a shared Windows mapping. LAPACK overwrites the upper
triangle and the right-hand side. See docs/Camera-solver.md for the protocol.
"""

import math
import mmap
import os
import subprocess
import time
import uuid

import numpy as np
from scipy.linalg.lapack import dposv
from scipy.spatial.transform import Rotation

from .build import ensure

_LAST = {}


def timings():
    """Return descriptive wall seconds for the most recent call per objective."""
    return {name: dict(measurements) for name, measurements in _LAST.items()}


def _gauge(centers, rotations, anchor):
    """Restore the initial similarity frame after optimization with a proper rotation."""
    x = centers - centers.mean(0)
    y = anchor - anchor.mean(0)
    u, _, vt = np.linalg.svd(y.T @ x)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    rotation = u @ vt
    scale = np.sum((x @ rotation.T) * y) / np.sum(x * x)
    return scale * x @ rotation.T + anchor.mean(0), rotations @ rotation.T


def _validate(cal, points, track_ids, view_ids, xy):
    """Reject invalid shapes, non-contiguous tracks and under-supported cameras before mapping."""
    focal, principal, centers, rotations = cal
    camera_count, landmark_count, observation_count = len(centers), len(points), len(track_ids)
    if (
        camera_count < 1
        or camera_count > 3000
        or landmark_count < 1
        or observation_count < landmark_count
        or observation_count > 20_000_000
    ):
        raise ValueError("Input dimensions outside supported ranges")
    if np.ndim(focal) != 0 or not math.isfinite(focal) or focal <= 0:
        raise ValueError("A positive scalar focal length is required")
    for a, shape in (
        (centers, (camera_count, 3)),
        (rotations, (camera_count, 3, 3)),
        (points, (landmark_count, 3)),
        (xy, (observation_count, 2)),
        (principal, (2,)),
    ):
        if np.shape(a) != shape or not np.isfinite(a).all():
            raise ValueError(f"Expected a finite array with shape {shape}")
    for a, limit in ((track_ids, landmark_count), (view_ids, camera_count)):
        if (
            a.shape != (observation_count,)
            or a.dtype.kind not in "iu"
            or a.min() < 0
            or a.max() >= limit
        ):
            raise ValueError("Unexpected track or camera indices")
    if (
        np.any(track_ids[1:] < track_ids[:-1])
        or np.bincount(track_ids.astype(np.intp, copy=False), minlength=landmark_count).min() == 0
    ):
        raise ValueError("Tracks must be contiguous, sorted and nonempty")
    if np.bincount(view_ids.astype(np.intp, copy=False), minlength=camera_count).min() < 8:
        raise ValueError("Insufficient angular or spatial support for adjustment")


class _Channel:
    """A single native process and one shared buffer for the duration of an adjustment.

    All arrays are live views of the same map. The worker owns them from the
    command flush until its acknowledgement. Bind in PoseWorker.cs mirrors
    the allocation order in this class.
    """

    def __init__(self, cal, points, track_ids, view_ids, xy, mode, *, bearings=None):
        """Lay out doubles followed by integer indices. Start the worker only after validation."""
        focal, principal, centers, rotations = cal
        camera_count, landmark_count, observation_count = len(centers), len(points), len(track_ids)
        if bearings is not None:
            if (
                mode != "angular"
                or bearings.shape != (observation_count, 3)
                or not np.isfinite(bearings).all()
                or not np.allclose(np.linalg.norm(bearings, axis=1), 1.0, atol=1e-7, rtol=0)
            ):
                raise ValueError("Expected one signed unit direction per spherical observation.")
        workers = int(os.environ.get("WARP_WORKERS", "12"))
        if workers < 1 or workers > 64:
            raise ValueError("WARP_WORKERS must be in the range 1–64")
        worker_exe = ensure()
        # One anonymous Windows section with a fresh unpredictable local name.
        name = "Local\\WarpPose" + uuid.uuid4().hex
        size = 8 * (
            3
            + 12 * camera_count
            + 6 * landmark_count
            + 4 * observation_count
            + 36 * camera_count * camera_count
            + 6 * camera_count
        ) + 4 * (3 * observation_count + landmark_count + camera_count + 2)
        self.map = mmap.mmap(-1, size, tagname=name, access=mmap.ACCESS_WRITE)
        offset = 0

        def take(shape, typ=np.float64, order="C"):
            nonlocal offset
            out = np.ndarray(shape, dtype=typ, order=order, buffer=self.map, offset=offset)
            offset += out.nbytes
            return out

        lens = take(3)
        lens[:] = [focal, *principal]
        self.centers = take((camera_count, 3))
        self.rotations = take((camera_count, 3, 3))
        self.points = take((landmark_count, 3))
        self.store(centers, rotations, points)
        observations = take((observation_count, 3))
        if bearings is not None:
            # A spherical rig also sees behind its forward axis. Never divide
            # a bearing by Z just to pass it through a pinhole interface.
            observations[:] = bearings
        elif mode == "angular":
            observations[:, :2] = (xy - principal) / focal
            observations[:, 2] = 1.0
            observations /= np.maximum(
                np.sqrt(np.sum(observations * observations, axis=1))[:, None], 1.0e-14
            )
        else:
            observations[:, :2] = xy
            observations[:, 2] = 0.0
        self.squared_errors = take(observation_count)
        # Fortran order is deliberate. dposv can factor the matrix in place.
        self.schur_matrix = take((6 * camera_count, 6 * camera_count), order="F")
        self.rhs = take(6 * camera_count)
        self.point_steps = take((landmark_count, 3))
        take(observation_count, np.int32)[:] = track_ids
        take(observation_count, np.int32)[:] = view_ids
        # Grouped track rows serve normal assembly. A second stable order serves camera rows.
        take(landmark_count + 1, np.int32)[:] = np.r_[
            0, np.flatnonzero(track_ids[1:] != track_ids[:-1]) + 1, observation_count
        ]
        take(observation_count, np.int32)[:] = np.argsort(view_ids, kind="stable")
        take(camera_count + 1, np.int32)[:] = np.r_[
            0, np.bincount(view_ids.astype(np.intp, copy=False), minlength=camera_count).cumsum()
        ]
        if offset != size:
            raise RuntimeError("Bad memory-map size")
        self.process = subprocess.Popen(
            [
                str(worker_exe),
                name,
                str(size),
                str(camera_count),
                str(landmark_count),
                str(observation_count),
                mode,
                str(workers),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf8",
            errors="replace",
            bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        try:
            self.ack()
        except BaseException:
            self.close()
            raise

    def store(self, centers, rotations, points):
        """Copy trial or accepted geometry into the shared map, preserving row order."""
        self.centers[:] = centers
        self.rotations[:] = rotations
        self.points[:] = points

    def ack(self):
        """Wait until the worker has finished writing the map or reports an error."""
        reply = self.process.stdout.readline().strip()
        if reply != "OK":
            raise RuntimeError(
                "Warp geometry worker failed. " + (reply or "Worker exited without a reply.")
            )

    def command(self, line):
        """Run one synchronous operation without copying the mapped matrices."""
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()
        self.ack()

    def close(self):
        """Stop the worker before closing its pipes and releasing mapped storage."""
        if self.process.poll() is None:
            try:
                self.process.stdin.write("EXIT\n")
                self.process.stdin.flush()
                self.process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                if self.process.poll() is None:
                    self.process.kill()
                    self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()
        self.map.close()


def _adjust(cal, points, track_ids, view_ids, xy, scales, mode):
    """Alternate native assembly, the camera solve, point back-substitution and line search.

    Pose increments are rotation vectors followed by center displacements.
    Trial geometry is written directly to shared memory. Restore it after a
    failed search before asking for another linearization.
    """
    begin = time.perf_counter()
    angular = mode == "angular"
    track_ids, view_ids, xy = (
        np.asarray(track_ids),
        np.asarray(view_ids),
        np.asarray(xy, dtype=np.float64),
    )
    _validate(cal, points, track_ids, view_ids, xy)
    focal, principal, centers, rotations = cal
    centers, rotations, points = (
        np.asarray(a, dtype=np.float64) for a in (centers, rotations, points)
    )
    anchor = centers
    trace = []
    damping = 3.0e-4 if angular else 1.0e-7
    perf = {"normal": 0.0, "dposv": 0.0, "back": 0.0, "trial": 0.0, "stats": 0.0}
    worker = _Channel(cal, points, track_ids, view_ids, xy, mode)
    perf["launch"] = time.perf_counter() - begin
    try:
        for iteration, cutoff in enumerate(scales):
            cutoff = float(cutoff)
            if not np.isfinite(cutoff) or cutoff <= 0:
                raise ValueError("Invalid cutoff")
            tick = time.perf_counter()
            worker.command(f"NORMAL {cutoff**2:.17g} {damping:.17g}")
            perf["normal"] += time.perf_counter() - tick
            tick = time.perf_counter()
            # The upper triangle matches the original default positive-definite solve.
            _, step, info = dposv(
                worker.schur_matrix, worker.rhs, lower=0, overwrite_a=1, overwrite_b=1
            )
            if info:
                raise np.linalg.LinAlgError(f"DPOSV failed with LAPACK info {info}")
            if not np.isfinite(step).all():
                raise FloatingPointError("Nonfinite camera step")
            if not np.shares_memory(step, worker.rhs):
                worker.rhs[:] = step
            camera_steps = step.reshape(-1, 6)
            perf["dposv"] += time.perf_counter() - tick
            tick = time.perf_counter()
            # The native worker now reads solved camera increments from the shared RHS.
            worker.command("BACK")
            perf["back"] += time.perf_counter() - tick
            tick = time.perf_counter()
            previous_errors = worker.squared_errors.copy()
            before = np.log1p(previous_errors / cutoff**2).sum()
            accepted = False
            for factor in (1.0, 0.5, 0.25, 0.125):
                trial_centers = centers + factor * camera_steps[:, 3:]
                trial_rotations = (
                    Rotation.from_rotvec(factor * camera_steps[:, :3]).as_matrix() @ rotations
                )
                trial_points = points + factor * worker.point_steps
                worker.store(trial_centers, trial_rotations, trial_points)
                worker.command("ERROR")
                after = np.log1p(worker.squared_errors / cutoff**2).sum()
                if after < before:
                    centers, rotations, points = trial_centers, trial_rotations, trial_points
                    accepted = True
                    break
            if not accepted:
                worker.store(centers, rotations, points)
            perf["trial"] += time.perf_counter() - tick
            tick = time.perf_counter()
            # Angular reports reflect accepted trials. Pixel diagnostics retain pre-step errors.
            report_errors = worker.squared_errors if angular and accepted else previous_errors
            median, p90 = np.sqrt(np.percentile(report_errors, [50, 90]))
            log = dict(
                accepted=accepted, before=before, after=min(before, after), median=median, p90=p90
            )
            if angular:
                log.update(step=iteration + 1, cutoff=cutoff, weight_damping=damping)
                damping = max(1.0e-8, damping * 0.36) if accepted else min(1.0, damping * 8)
            else:
                log.update(scale=cutoff)
            trace.append(log)
            perf["stats"] += time.perf_counter() - tick
    finally:
        worker.close()
    centers, rotations = _gauge(centers, rotations, anchor)
    perf["total"] = time.perf_counter() - begin
    _LAST[mode] = perf
    return (focal, principal, centers, rotations), trace


def global_adjustment(cal, points, track_ids, view_ids, xy, scales):
    """Original fixed angular steps with the supplied robust schedule."""
    return _adjust(cal, points, track_ids, view_ids, xy, scales, "angular")


def polish(cal, points, track_ids, view_ids, xy):
    """Guarded near-quadratic fixed-intrinsic twelve-step pixel adjustment."""
    return _adjust(cal, points, track_ids, view_ids, xy, (1.0e4,) * 12, "pixel")
