"""Optional exposure preparation. A new folder holds the verified training copy."""

import hashlib
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from exposure import estimate, tone_table
from studio_config import SOLVER, json_read, json_write

sys.path.insert(0, str(SOLVER))
from warp_align import exporter
from warp_align.support import write as write_solver_report


def digest(path):
    """Return the checksum of an original training image."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(src, dst):
    """Create a separate color-balanced dataset only if held-out evidence supports it."""
    start = time.perf_counter()
    cv.setNumThreads(1)
    if dst.exists():
        raise ValueError("Exposure destination is already occupied")
    dst.mkdir()
    manifest = json_read(src / "images.json")
    names = manifest["names"]
    if any(Path(n).name != n or ":" in n or n in ("..", ".") for n in names):
        raise ValueError("Unexpected file name in this scan")
    try:
        curve, stats = estimate(src)
        # Do not change a stable scene, amplify slight flicker, or attempt
        # reconstruction when the withheld complete tracks disagree.
        if (
            not np.isfinite(curve).all()
            or np.ptp(np.percentile(curve, [10, 90])) < 0.15
            or stats["reduction"] < 0.10
            or stats["after"]["all"]["p90"] > stats["before"]["all"]["p90"]
        ):
            raise ValueError("Training images already agree or the correction was unreliable.")
    except ValueError as exc:
        json_write(
            dst / "exposure.json",
            dict(applied=False, reason=str(exc), seconds=time.perf_counter() - start),
        )
        print("Skipped", exc)
        return
    with (
        np.load(src / "matches/tracks.npz") as data,
        np.load(src / "seed.npz") as seed,
        np.load(src / "cameras.npz") as cams,
    ):
        tracks, views, pixels = data["track"], data["view"], data["xy"]
        if not (list(data["names"]) == names == list(cams["names"])):
            raise ValueError("Unexpected camera order.")
        points, errors, inside, status = seed["xyz"], seed["err"], seed["accepted"], seed["why"]
        calibration = (float(cams["f"][0]), cams["pp"], cams["C"], cams["R"])
        fy = float(cams["fy"][0])
        if not (np.allclose(cams["f"], calibration[0]) and np.allclose(cams["fy"], fy)):
            raise ValueError("Exposure preparation requires shared intrinsics.")
    root = dst / "input"
    images = root / "images"
    images.mkdir(parents=True)
    for rel in ("cameras.npz", "cameras.csv", "matches/tracks.npz"):
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, dst / rel)
    tables = tone_table(curve)

    def convert(i):
        """Apply one exposure lookup table equally to all channels of a verified source image."""
        data = (src / "input/images" / names[i]).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["hashes"][i]:
            raise ValueError("A staged image changed.")
        original = cv.imdecode(
            np.frombuffer(data, "u1"), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION
        )
        if original is None or original.shape[:2] != tuple(manifest["shape"]):
            raise ValueError("Unable to decode a training image.")
        corrected = cv.LUT(original, tables[i])
        ok, encoded = cv.imencode(
            ".jpg",
            corrected,
            [
                cv.IMWRITE_JPEG_QUALITY,
                99,
                cv.IMWRITE_JPEG_SAMPLING_FACTOR,
                cv.IMWRITE_JPEG_SAMPLING_FACTOR_444,
            ],
        )
        if not ok:
            raise ValueError("Unable to encode a training image.")
        (images / names[i]).write_bytes(encoded.tobytes())
        return hashlib.sha256(encoded).hexdigest()

    with ThreadPoolExecutor(5) as pool:
        hashes = list(pool.map(convert, range(len(names))))
    json_write(dst / "images.json", dict(names=names, hashes=hashes, shape=manifest["shape"]))
    # Same xyz, camera poses, observation ids, errors and coverage. Only
    # colors are re-sampled from the corrected images.
    rgb = exporter.colors(tracks, views, pixels, images, names, inside, len(points))
    np.savez(dst / "seed.npz", xyz=points, err=errors, accepted=inside, color=rgb, why=status)
    report = exporter.export(
        (points, rgb, errors, inside, status),
        root,
        names,
        (tracks, views, pixels),
        calibration,
        manifest["shape"],
        fy,
    )
    write_solver_report(dst / "seed.json", report)
    for rel in (
        "input/sparse/0/cameras.bin",
        "input/sparse/0/images.bin",
        "cameras.npz",
        "matches/tracks.npz",
    ):
        if digest(dst / rel) != digest(src / rel):
            raise ValueError("Unexpected change in camera or track geometry.")
    stats.update(applied=True, offsets=curve.tolist(), total_seconds=time.perf_counter() - start)
    json_write(dst / "exposure.json", stats)
    print("Balanced", len(names), "training images in", round(stats["total_seconds"], 2), "s")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
