"""Write the same independently verifiable files as the standard Warp pose worker."""

from __future__ import annotations

import time

import numpy as np

from solver.warp_align import exporter
from solver.warp_align.support import norm, table, write

from .adjust import triangulate
from .projection import FACES, axis, rig_camera


def seed(scene, rig, manifest, bank, centers, rotations, info, limit):
    """Triangulate under the final shared cameras, then sample only trusted colors."""
    started = time.perf_counter()
    points, angles, spread = triangulate(
        bank.track, bank.time, bank.rays, centers, rotations, [12, 6, 3, 2, 1.5, 1]
    )
    c, r = rig_camera(centers, rotations)
    views = bank.view
    local = np.einsum("nij,nj->ni", r[views], points[bank.track] - c[views])
    uv = rig.focal * local[:, :2] / np.maximum(local[:, 2:], 1.0e-9) + rig.principal
    error = norm(uv - bank.xy)
    valid = (local[:, 2] > 0) & (error <= 2.95) & (angles <= max(3.0, 2400.0 / rig.side))
    lengths = np.bincount(bank.track)
    hits = np.bincount(bank.track[valid], minlength=len(points))
    accepted = (hits >= np.maximum(4, 0.60 * lengths)) & (spread > 0.013) & (norm(points) < 160.0)
    if accepted.sum() > limit:
        # Sample across the whole path. Sorting by track length alone would
        # disproportionately remove short-lived surfaces at room boundaries.
        rng = np.random.default_rng(2565)
        supported = np.flatnonzero(accepted)
        selected = rng.choice(supported, limit, replace=False)
        accepted[:] = False
        accepted[selected] = True
    keep = valid & accepted[bank.track]
    per_time = np.bincount(bank.time[keep], minlength=len(centers))
    total = np.bincount(bank.time, minlength=len(centers))
    strength = per_time / np.maximum(24, 0.15 * total)
    if accepted.sum() < 32 or (strength < 1).any():
        weak = int(np.argmin(strength))
        seconds = info["timestamps"][weak]["seconds"]
        raise ValueError(
            f"Weak 360° geometry near {seconds:.2f} s. Check for a cut, increase positions or choose a shorter continuous walk."
        )
    names = manifest["names"]
    colors = exporter.colors(
        bank.track, views, bank.xy, scene / "input/images", names, keep, len(points)
    )
    status = np.where(accepted, 0, 2).astype("u1")
    calibration = rig.focal, rig.principal, c, r
    # Export flat files for other viewers and reciprocal IDs for geometric guidance.
    result = exporter.export(
        (points, colors, error, keep, status),
        scene / "input",
        names,
        (bank.track, views, bank.xy),
        calibration,
        manifest["shape"],
        rig.focal,
    )
    exporter.save_poses(scene / "cameras", names, calibration, np.arange(len(names)), rig.focal)
    bank.write(scene / "matches/tracks.npz", names)
    np.savez(
        scene / "seed.npz",
        xyz=points,
        color=colors,
        err=error,
        inside=valid,
        accepted=keep,
        n=hits,
        angle=spread,
        why=status,
    )
    accepted_per_face = np.array(result["per_view"]).reshape(-1, 6)
    # Invert only the integer seam recentering, keeping the original video
    # rotations available for checking directions in the source panorama.
    raw = np.stack(
        [axis(yaw).T @ rot for yaw, rot in zip(info["longitude_degrees"], rotations, strict=True)]
    )
    # The timeline follows one original look direction per position. Training
    # and dataset export continue to use all six calibrated tangent views.
    np.savez(
        scene / "panorama.npz",
        centers=centers,
        rotations=raw,
        aligned=rotations,
        C=centers,
        R=raw,
        pp=np.array([960.0, 540.0]),
        f=np.full(len(centers), 960.0 / np.tan(np.radians(46.0))),
        names=[f"position_{i:04d}.jpg" for i in range(len(centers))],
        seconds=[item["seconds"] for item in info["timestamps"]],
    )
    rows = []
    for t, item in enumerate(info["timestamps"]):
        for k, face in enumerate(FACES):
            rows.append(
                dict(
                    file=names[6 * t + k],
                    position=t + 1,
                    seconds=item["seconds"],
                    face=face,
                    registered=True,
                    links=accepted_per_face[t, k],
                )
            )
    table(scene / "coverage.csv", rows)
    record = dict(
        points=int(accepted.sum()),
        links=int(keep.sum()),
        minimum_links=int(per_time.min()),
        error_px=result["error"],
        coverage=result["median_coverage"],
        empty_faces=int((accepted_per_face == 0).sum()),
        seed_s=time.perf_counter() - started,
    )
    write(scene / "seed.json", record)
    return record
