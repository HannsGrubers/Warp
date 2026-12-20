"""Read the exported COLMAP binary model independently. Check all pixels, rotations and track links."""

import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from warp_align.support import load, norm, sha, write


def _read_lenses(path, shape, views):
    """Read the internal PINHOLE table without sharing code with its writer."""
    result = {}
    with path.open("rb") as stream:
        (count,) = struct.unpack("<Q", stream.read(8))
        if not 1 <= count <= views:
            raise ValueError("Invalid number of pinhole camera records.")
        for _ in range(count):
            key, model, width, height, *params = struct.unpack("<iiQQ4d", stream.read(56))
            if (
                key in result
                or model != 1
                or [height, width] != shape
                or not np.isfinite(params).all()
                or min(params[:2]) <= 0
            ):
                raise ValueError(f"Invalid camera record {key} in cameras.bin.")
            result[key] = params
        if stream.read(1):
            raise ValueError("Extra camera bytes after the last record.")
    return result


def _point_offsets(accepted_ids, active, imported):
    """Enforce the ordinary three-view rule except for explicitly supplied sparse points."""
    if (
        np.any(accepted_ids >= len(active))
        or np.any(np.diff(accepted_ids) < 0)
        or not active[accepted_ids].all()
    ):
        raise ValueError("The observation bank is unsorted or references rejected points.")
    counts = np.bincount(accepted_ids, minlength=len(active))[active]
    if imported and imported["seed"]["source"] == "supplied":
        # A file can carry valid two-view landmarks or explicit XYZ/RGB with
        # no track. Single dangling observations are never valid.
        info = imported["seed"]
        if (
            len(counts) != info["points"]
            or len(accepted_ids) != info["links"]
            or int((counts == 0).sum()) != info["untracked_points"]
            or int((counts == 2).sum()) != info["two_view_points"]
            or (counts == 1).any()
        ):
            raise ValueError("Imported seed support disagrees with the COLMAP report.")
    elif (counts < 3).any():
        raise ValueError("Expected at least three observations per triangulated point.")
    return np.r_[0, counts.cumsum()]


def _check_imported_poses(report, names, poses, centers, rotations, lenses):
    """Read original q and t independently of the importer's center conversion.

    This also protects trackless imports, where a pixel reprojection check is
    impossible. Staged pinhole intrinsics may differ from the distorted source.
    """
    views = report["views"]
    offset = np.asarray(report["summary"]["world_offset"], dtype="f8")
    if report.get("schema") != 1 or report.get("camera_refinement") is not False:
        raise ValueError("Unknown COLMAP import metadata.")
    if (
        [row["staged_name"] for row in views] != names
        or not np.array_equal(offset, poses["world_offset"])
        or not np.array_equal([v["image_id"] for v in views], poses["colmap_image_id"])
        or not np.array_equal([v["camera_id"] for v in views], poses["colmap_camera_id"])
        or not np.array_equal([v["pinhole"] for v in views], lenses)
    ):
        raise ValueError("Staged cameras do not match the imported calibration records.")
    source_rotations = Rotation.from_quat([row["qvec"] for row in views], scalar_first=True)
    translations = np.asarray([row["tvec"] for row in views], dtype="f8")
    # Reconstruct t = -R C from the saved centers including any world offset.
    restored = -source_rotations.apply(centers + offset)
    if not np.allclose(
        source_rotations.as_matrix(), rotations, atol=1e-10, rtol=0
    ) or not np.allclose(restored, translations, atol=1e-7, rtol=1e-12):
        raise ValueError("An imported camera position or orientation changed before training.")


def _check_panorama(scene, info, centers, rotations, lenses):
    """Independently verify six calibrated views and one playback camera per exposure."""
    record = load(scene / "panorama.json")
    n = record["positions"]
    side = record["side"]
    if not 12 <= n <= 500 or len(centers) != 6 * n or info["shape"] != [side, side]:
        raise ValueError("Invalid number or dimensions of panorama views.")
    if record["operator"]["enabled"] != ("exclusions" in info):
        raise ValueError("Operator exclusion data is incomplete.")
    marks = np.array([item["seconds"] for item in record["timestamps"]])
    if marks.shape != (n,) or not np.isfinite(marks).all() or (np.diff(marks) <= 0).any():
        raise ValueError("Invalid panorama timestamp sequence.")
    with np.load(scene / "panorama.npz", allow_pickle=False) as path:
        if (
            path["C"].shape != (n, 3)
            or path["R"].shape != (n, 3, 3)
            or not np.array_equal(path["seconds"], marks)
        ):
            raise ValueError("The panorama playback path is incomplete.")
        if not np.array_equal(centers.reshape(n, 6, 3), np.repeat(path["C"][:, None], 6, axis=1)):
            raise ValueError("The six panorama directions do not share their camera center.")
        # Reproduce the yaw rotation and face axes independently of the projector.
        yaw = Rotation.from_euler(
            "y", -np.array(record["longitude_degrees"])[:, None], degrees=True
        )
        front = yaw.as_matrix() @ path["R"]
        directions = Rotation.from_euler(
            "yx", [[0, 0], [-90, 0], [-180, 0], [90, 0], [0, -90], [0, 90]], degrees=True
        )
        expected = directions.as_matrix()[None] @ front[:, None]
        if not np.allclose(rotations.reshape(n, 6, 3, 3), expected, atol=1e-10, rtol=0):
            raise ValueError("The camera path and training directions disagree.")
    focal = side * 0.5 / np.tan(np.radians(50.0))
    if not np.allclose(lenses, [focal, focal, side * 0.5, side * 0.5], atol=1e-8, rtol=0):
        raise ValueError("Unexpected panorama face calibration.")


def _verify_points(path, points, colors, offsets, links, check):
    """Read the variable-length point records using the independent track bank.

    Each point is a packed 51-byte header followed by 8 bytes per link. Reading
    in bounded blocks avoids a Python call per observation. Counts from the file
    are checked against the bank and never control allocation or positioning.
    """
    header = np.dtype(
        [("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("error", "<f8"), ("count", "<u8")]
    )
    expected = 8 + 51 * len(points) + 8 * len(links)
    if path.stat().st_size != expected:
        raise ValueError("Point file length disagrees with the verified track bank.")
    with path.open("rb") as fp:
        if fp.read(8) != struct.pack("<Q", len(points)):
            raise ValueError("Unexpected point count.")
        for first in range(0, len(points), 8192):
            if check:
                check()
            end = min(first + 8192, len(points))
            lo, hi = offsets[first], offsets[end]
            local = offsets[first : end + 1] - lo
            count = np.diff(local)
            size = (end - first) * 51 + (hi - lo) * 8
            raw = fp.read(size)
            if len(raw) != size:
                raise ValueError("Incomplete point record.")
            # These strided views permit unaligned offsets. Only the records
            # at the predicted byte positions below are ever read.
            candidates = np.ndarray((size - 50,), dtype=header, buffer=raw, strides=(1,))
            record_offsets = 51 * np.arange(end - first) + 8 * local[:-1]
            rows = candidates[record_offsets]
            if not (
                np.array_equal(rows["id"], np.arange(first + 1, end + 1))
                and np.array_equal(rows["count"], count)
                and np.array_equal(rows["xyz"], points[first:end])
                and np.array_equal(rows["rgb"], colors[first:end])
                and np.isfinite(rows["error"]).all()
                and np.all((rows["error"] >= 0.0) & (rows["error"] <= 3.00001))
            ):
                raise ValueError(f"Invalid point or link count near point {first + 1}.")
            if hi > lo:
                ids = np.repeat(np.arange(1, end - first + 1), count)
                link_offsets = 51 * ids + 8 * np.arange(hi - lo)
                pairs = np.ndarray((size - 7, 2), dtype="<i4", buffer=raw, strides=(1, 4))
                links[lo:hi] = pairs[link_offsets]
        if fp.read(1):
            raise ValueError("Extra bytes after point records.")


def audit(folder, *, check=None, verbose=True):
    """Read the three binary files independently before training.

    Match image hashes, camera centers, rotations and reciprocal feature
    indices against the NumPy solution. Only a full pass writes verified.json.
    """
    scene = Path(folder)
    dest = scene / "input/sparse/0"
    info = load(scene / "images.json")
    names = info["names"]
    view_count = len(names)
    mask_bits = None
    mask = info.get("exclusions")
    if mask is not None:
        height, width = info["shape"]
        stride = (height * width + 7) // 8
        file = scene / "exclusions.bin"
        if (
            mask.get("format") != "bitmask-little-v1"
            or not file.is_file()
            or file.is_symlink()
            or file.stat().st_size != stride * view_count
            or sha(file) != mask["sha256"]
            or len(mask.get("excluded", ())) != view_count
        ):
            raise ValueError("The exclusion masks do not match the staged panorama views.")
        mask_bits = np.memmap(file, mode="r", dtype="u1", shape=(view_count, stride))
    poses = np.load(scene / "cameras.npz")
    assert list(poses["names"]) == names and view_count == len(poses["C"])
    assert set(x.name for x in (scene / "input/images").iterdir()) == set(names)
    # Reopen every staged file. Parallel reads avoid serializing filesystem
    # latency on large scans, while retaining an independent digest comparison.
    photos = scene / "input/images"
    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = pool.map(sha, (photos / name for name in names))
        for index, (actual, expected) in enumerate(zip(hashes, info["hashes"], strict=True)):
            if check and index % 16 == 0:
                check()
            if actual != expected:
                raise ValueError(f"Training image changed during import: {names[index]}")
    imported = load(scene / "colmap.json") if (scene / "colmap.json").is_file() else None
    lenses = _read_lenses(dest / "cameras.bin", info["shape"], view_count)
    if not imported and set(lenses) != {1}:
        raise ValueError("Expected one pinhole calibration for a native solve.")
    principal = np.broadcast_to(poses["pp"], (view_count, 2))
    expected_lenses = np.column_stack((poses["f"], poses["fy"], principal))
    centers, rotations = poses["C"], poses["R"]
    if imported:
        _check_imported_poses(imported, names, poses, centers, rotations, expected_lenses)
    elif (scene / "panorama.json").is_file():
        _check_panorama(scene, info, centers, rotations, expected_lenses)

    def number(fp):
        """Read an unsigned 64-bit count in the little-endian reconstruction format."""
        raw = fp.read(8)
        if len(raw) != 8:
            raise ValueError("Missing count in " + Path(fp.name).name)
        return int.from_bytes(raw, "little")

    seed = np.load(scene / "seed.npz")
    active = seed["why"] == 0
    points = seed["xyz"][active]
    rgb = seed["color"][active]
    accepted = seed["accepted"]
    bank = np.load(scene / "matches/tracks.npz")
    accepted_ids = bank["track"][accepted]
    views = bank["view"][accepted]
    xy = bank["xy"][accepted]
    if list(bank["names"]) != names or not np.isfinite(points).all() or not len(points):
        raise ValueError("Invalid point set or inconsistent image order in the track bank.")
    if np.any(views < 0) or np.any(views >= view_count) or np.any(accepted_ids < 0):
        raise ValueError("Invalid view or track index.")
    offsets = _point_offsets(accepted_ids, active, imported)
    # Fill point-to-image links first. Check the reverse direction in the image loop.
    links = np.empty((len(accepted_ids), 2), np.int32)
    assert len(offsets) == len(points) + 1
    _verify_points(dest / "points3D.bin", points, rgb, offsets, links, check)
    assert (links[:, 0] == views + 1).all()
    groups = np.split(
        np.argsort(views, kind="stable"), np.bincount(views, minlength=view_count).cumsum()[:-1]
    )
    worst_px = None
    checked_links = 0
    max_rotation_error = 0.0
    with open(dest / "images.bin", "rb") as fp:
        assert number(fp) == view_count
        for view_index in range(view_count):
            if check and view_index % 32 == 0:
                check()
            camera_record = struct.unpack("<i7di", fp.read(64))
            calibration = lenses.get(camera_record[-1])
            if camera_record[0] != view_index + 1 or not np.array_equal(
                calibration, expected_lenses[view_index]
            ):
                raise ValueError(f"Image and lens disagree for {names[view_index]}.")
            fx, fy, cx, cy = calibration
            rotation = Rotation.from_quat(camera_record[1:5], scalar_first=True).as_matrix()
            # The binary record stores the translation, while cameras.npz stores the center.
            center = -rotation.T @ camera_record[5:8]
            max_rotation_error = max(
                max_rotation_error, np.max(abs(rotation - rotations[view_index]))
            )
            assert norm(center - centers[view_index]) < 1.0e-8
            target = names[view_index].encode("utf8") + b"\0"
            assert fp.read(len(target)) == target
            rows = groups[view_index]
            size = number(fp)
            assert len(rows) == size
            observations = np.frombuffer(
                fp.read(24 * size), dtype=[("uv", "<f8", 2), ("id", "<i8")]
            )
            assert len(np.unique(observations["id"])) == size
            assert np.array_equal(links[rows, 1], np.arange(size))
            assert np.array_equal(observations["id"], np.searchsorted(offsets, rows, side="right"))
            assert np.array_equal(observations["uv"], xy[rows])
            if mask_bits is not None:
                # Count masked samples and independently verify every accepted
                # feature against its assigned view before releasing the dataset.
                hidden = np.unpackbits(
                    mask_bits[view_index], bitorder="little", count=height * width
                )
                x, y = np.floor(observations["uv"]).astype(int).T
                if (
                    hidden.sum() != mask["excluded"][view_index]
                    or (x < 0).any()
                    or (x >= width).any()
                    or (y < 0).any()
                    or (y >= height).any()
                    or hidden[y * width + x].any()
                ):
                    raise ValueError(
                        f"Invalid exclusion mask or hidden feature in {names[view_index]}."
                    )
            camera_points = (points[observations["id"] - 1] - center) @ rotation.T
            assert np.all(camera_points[:, 2] > 0)
            residual = (
                camera_points[:, :2] / camera_points[:, 2:] * [fx, fy]
                + [cx, cy]
                - observations["uv"]
            ) * [1, fx / fy]
            if size:
                error = norm(residual)
                if not np.isfinite(error).all() or error.max() > 3.00001:
                    raise ValueError(f"Reprojection failure for {names[view_index]}.")
                worst_px = max(worst_px or 0.0, float(error.max()))
                checked_links += size
        assert fp.read() == b""
    assert max_rotation_error < 1.0e-9 and checked_links == len(accepted_ids)
    result = dict(
        images=view_count,
        points=len(points),
        links=len(accepted_ids),
        worst_px=worst_px,
        max_rotation_difference=max_rotation_error,
        hashes={f.name: sha(f) for f in dest.iterdir()},
    )
    if mask is not None:
        result["exclusions"] = mask["sha256"]
    write(scene / "verified.json", result)
    if verbose:
        print("Model verified", view_count, len(points), len(accepted_ids), flush=True)
    return result


if __name__ == "__main__":
    audit(sys.argv[1])
