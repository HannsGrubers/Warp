"""Write a calibrated PINHOLE reconstruction and reciprocal point links."""

import struct
from concurrent.futures import ThreadPoolExecutor

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from .seed import intersect, median_rgb
from .support import table


def colors(track_ids, view_ids, uv, folder, names, keep, size):
    """Sample retained observations in RGB and take the median along each track."""
    selected = np.flatnonzero(keep)
    rgb = _sample_pixels(view_ids, uv, folder, names, selected)
    return median_rgb(track_ids[selected], rgb[selected], size)


def _sample_pixels(view_ids, uv, folder, names, selected):
    """Read each image once and sample the requested lens-space locations."""
    rgb = np.zeros((len(view_ids), 3), np.uint8)
    order = selected[np.argsort(view_ids[selected], kind="stable")]
    groups = np.split(order, np.bincount(view_ids[selected], minlength=len(names)).cumsum()[:-1])

    def sample(job):
        view, indices = job
        if not len(indices):
            return
        frame = cv.imread(str(folder / names[view]), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
        for st in range(0, len(indices), 24000):
            ix = indices[st : st + 24000]
            # Our pixel centers start at 0.5. OpenCV remap expects a zero-based center.
            rgb[ix] = cv.remap(
                frame,
                (uv[ix] - 0.5).astype("f").reshape(-1, 1, 2),
                None,
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            )[:, 0, ::-1]

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(sample, enumerate(groups)))
    return rgb


def triangulate(bank, calib, fy, images, names, folder):
    """Write all seed diagnostics. Only accepted observations contribute to point colors."""
    track_ids, views, uv = bank
    focal, principal, centers, rotations = calib
    square_pixels = principal + (uv - principal) * [1.0, focal / fy] if fy != focal else uv
    # The observation pixels are already fixed. Sample them while fitting
    # the rays, then discard every rejected observation before taking medians.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(_sample_pixels, views, uv, images, names, np.arange(len(views)))
        points, errors, inside, angle, support, status = intersect(
            track_ids, views, square_pixels, calib
        )
        keep = inside & (status[track_ids] == 0)
        rgb = median_rgb(track_ids[keep], pending.result()[keep], len(points))
    if not (status == 0).any():
        raise ValueError("No seed survived")
    np.savez(
        folder / "seed.npz",
        xyz=points,
        color=rgb,
        err=errors,
        inside=inside,
        accepted=keep,
        angle=angle,
        n=support,
        why=status,
    )
    return points, rgb, errors, keep, status


obs_dtype = np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")])
link_dtype = np.dtype([("image", "<i4"), ("feature", "<i4")])


def _intrinsics(focal, fy, principal, count):
    """Represent a shared lens or N independent pinholes in the same row layout."""
    return np.column_stack(
        (
            np.broadcast_to(focal, (count,)),
            np.broadcast_to(fy, (count,)),
            np.broadcast_to(principal, (count, 2)),
        )
    )


def _write_lenses(path, rows, width, height):
    """Share a camera record only when all four pinhole parameters agree exactly."""
    keys = {}
    image_cameras = []
    for row in rows:
        image_cameras.append(keys.setdefault(tuple(row), len(keys) + 1))
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(keys)))
        for calibration, camera_id in keys.items():
            stream.write(struct.pack("<iiQQ4d", camera_id, 1, width, height, *calibration))
    return image_cameras


def _point_blocks(stream, accepted, points, rgb, errors, starts, links):
    """Serialize packed COLMAP headers and their interleaved image links.

    Every header contributes 51 bytes to all following offsets. A trackless
    point advances the header count even though its interval of links is empty.
    """
    fmt = np.dtype(
        [("id", "<u8"), ("xyz", "<f8", 3), ("color", "u1", 3), ("rms", "<f8"), ("length", "<u8")]
    )
    assert fmt.itemsize == 51 and links.dtype.itemsize == 8
    for first in range(0, len(accepted), 8192):
        stop = min(first + 8192, len(accepted))
        selected = accepted[first:stop]
        a, b = starts[first], starts[stop]
        prefix = starts[first : stop + 1] - a
        records = np.empty(stop - first, dtype=fmt)
        records["id"] = np.arange(first + 1, stop + 1)
        records["xyz"] = points[selected]
        records["color"] = rgb[selected]
        records["rms"] = errors[first:stop]
        lengths = np.diff(prefix)
        records["length"] = lengths
        size = fmt.itemsize * len(selected) + 8 * (b - a)
        data = bytearray(size)
        # A byte-addressed view avoids a separate per-byte integer index.
        # The selected header and pair intervals are disjoint by construction.
        headers = np.ndarray((size - fmt.itemsize + 1,), dtype=fmt, buffer=data, strides=(1,))
        headers[np.arange(stop - first) * fmt.itemsize + prefix[:-1] * 8] = records
        if b > a:
            slots = np.ndarray((size - 7,), dtype=links.dtype, buffer=data, strides=(1,))
            preceding = np.repeat(np.arange(1, stop - first + 1), lengths)
            slots[np.arange(b - a) * 8 + fmt.itemsize * preceding] = links[a:b]
        stream.write(data)


def export(model, folder, names, bank, calib, shape, fy):
    """Write reciprocal image and point links in the binary pinhole dataset.

    Internal indices start at zero. Images and points on disk start at one.
    The feature index inside each image stays zero-based.
    """
    points, rgb, errors, keep, status = model
    track_ids, view_ids, uv = bank
    focal, principal, centers, rotations = calib
    height, width = shape
    # Keep every original track ID until assigning contiguous IDs to accepted points.
    accepted_points = np.flatnonzero(status == 0)
    dest = folder / "sparse/0"
    dest.mkdir(parents=True)
    lenses = _intrinsics(focal, fy, principal, len(names))
    camera_ids = _write_lenses(dest / "cameras.bin", lenses, width, height)
    accepted_rows = np.flatnonzero(keep)
    ids = track_ids[accepted_rows]
    views = view_ids[accepted_rows]
    xy = uv[accepted_rows]
    mapping = np.zeros(len(points), int)
    mapping[accepted_points] = np.arange(1, len(accepted_points) + 1)
    groups = np.split(
        np.argsort(views, kind="stable"), np.bincount(views, minlength=len(names)).cumsum()[:-1]
    )
    links = np.empty(len(accepted_rows), link_dtype)
    coverage = []
    with open(dest / "images.bin", "wb") as fp:
        fp.write(struct.pack("<Q", len(names)))
        for j, name in enumerate(names):
            # The file stores world-to-camera translation -R @ C, not the camera center.
            quaternion = Rotation.from_matrix(rotations[j]).as_quat(scalar_first=True)
            fp.write(
                struct.pack(
                    "<i7di", j + 1, *quaternion, *(-rotations[j] @ centers[j]), camera_ids[j]
                )
            )
            fp.write(name.encode("utf8") + b"\0")
            idx = groups[j]
            fp.write(struct.pack("<Q", len(idx)))
            records = np.empty(len(idx), obs_dtype)
            records["x"], records["y"] = xy[idx].T
            records["id"] = mapping[ids[idx]]
            fp.write(records.tobytes())
            links["image"][idx] = j + 1
            links["feature"][idx] = np.arange(len(idx))
            occupancy = np.histogram2d(
                *xy[idx].T,
                bins=(max(1, round(width / 60)), max(1, round(height / 60))),
                range=((0, width), (0, height)),
            )[0]
            coverage.append(float((occupancy > 0).mean()))
    # Trackless external landmarks have an empty interval. Only run reduceat
    # on nonempty groups. A zero-length COLMAP track carries no measured error.
    counts = np.bincount(ids, minlength=len(points))[accepted_points]
    starts = np.r_[0, counts.cumsum()]
    assert starts[-1] == len(ids) and (np.diff(ids) >= 0).all()
    measured = counts > 0
    mean_error = np.zeros(len(counts), dtype="f8")
    if measured.any():
        mean_error[measured] = (
            np.add.reduceat(errors[accepted_rows], starts[:-1][measured]) / counts[measured]
        )
    with open(dest / "points3D.bin", "wb") as fp:
        fp.write(struct.pack("<Q", len(accepted_points)))
        _point_blocks(fp, accepted_points, points, rgb, mean_error, starts, links)
    return dict(
        images=len(names),
        points=len(accepted_points),
        observations=len(ids),
        per_view=[len(g) for g in groups],
        coverage=coverage,
        median_coverage=float(np.median(coverage)),
        error=np.percentile(errors[accepted_rows], [50, 90, 100]) if len(accepted_rows) else None,
        status=np.bincount(status, minlength=4),
    )


def save_poses(dst, names, calib, index, fy, *, provenance=None):
    """Write finite world-space centers and proper world-to-camera rotations in trainer order."""
    focal, principal, centers, rotations = calib
    assert np.isfinite(centers).all() and np.isfinite(rotations).all()
    assert (
        np.max(abs(np.linalg.det(rotations) - 1)) < 1.0e-6
        and np.max(abs(rotations @ rotations.transpose(0, 2, 1) - np.eye(3))) < 1.0e-6
    )
    np.savez(
        dst.with_suffix(".npz"),
        C=centers,
        R=rotations,
        f=np.full(len(index), focal),
        fy=np.full(len(index), fy),
        pp=principal,
        index=index,
        names=np.asarray(names)[index],
        **(provenance or {}),
    )
    rows = []
    lenses = _intrinsics(focal, fy, principal, len(index))
    for row, (j, center, rotation) in enumerate(zip(index, centers, rotations, strict=True)):
        quaternion = Rotation.from_matrix(rotation).as_quat(scalar_first=True)
        rows.append(
            dict(
                file=names[j],
                index=int(j),
                cx=center[0],
                cy=center[1],
                cz=center[2],
                qw=quaternion[0],
                qx=quaternion[1],
                qy=quaternion[2],
                qz=quaternion[3],
                fx=lenses[row, 0],
                fy=lenses[row, 1],
                px=lenses[row, 2],
                py=lenses[row, 3],
            )
        )
        if provenance:
            rows[-1].update(
                colmap_image_id=int(provenance["colmap_image_id"][row]),
                colmap_camera_id=int(provenance["colmap_camera_id"][row]),
                origin_x=provenance["world_offset"][0],
                origin_y=provenance["world_offset"][1],
                origin_z=provenance["world_offset"][2],
            )
    table(dst.with_suffix(".csv"), rows)
