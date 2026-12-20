"""Compare two completed Warpspeed jobs using the same measured cameras and renderer.

Both training sets must already agree. This reports sensitivity to a refactor
on known views. It cannot establish quality on unseen cameras or a speedup.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2 as cv
import moderngl
import numpy as np

from gpu import Renderer, Shading
from scene import Navigation, load_scene


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare_inputs(left, right):
    """Verify all image bytes, observation and seed arrays, and the exported sparse model."""
    before, after = (scene.asset("dataset").parent for scene in (left, right))
    images = read(before / "images.json")
    assert images == read(after / "images.json"), "Different training photo manifests"
    for root in (before, after):
        for name, expected in zip(images["names"], images["hashes"], strict=True):
            assert digest(root / "input/images" / name) == expected, name
    arrays = {}
    for member in ("cameras.npz", "matches/tracks.npz", "seed.npz"):
        with (
            np.load(before / member, allow_pickle=False) as a,
            np.load(after / member, allow_pickle=False) as b,
        ):
            assert set(a.files) == set(b.files), member
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key], err_msg=member + "/" + key)
            arrays[member] = len(a.files)
    sparse = {}
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        sha = digest(before / "input/sparse/0" / name)
        assert sha == digest(after / "input/sparse/0" / name), name
        sparse[name] = sha

    jobs = [read(scene.path.parent / "job.json") for scene in (left, right)]
    for job in jobs:
        job.pop("created", None)
        job.pop("version", None)
    assert jobs[0] == jobs[1], "Different job settings"
    assert left.info["step"] == right.info["step"] == jobs[0]["steps"]
    assert left.info["trainer"] == right.info["trainer"] == "warpspeed"
    return {"images": len(images["names"]), "identical_arrays": arrays, "sparse_sha256": sparse}


def render_views(left, right, folder):
    """Use native dimensions, no display cleanup and every saved training pose in order."""
    height, width = left.cameras.shape
    assert left.cameras.shape == right.cameras.shape and len(left.cameras) == len(right.cameras)
    assert left.cameras.photos
    size = (width, height)
    channels = height * width * 3
    context = moderngl.create_standalone_context(require=430)
    target = context.simple_framebuffer(size, components=4)
    renderers = [Renderer(context), Renderer(context)]
    cameras = [Navigation(), Navigation()]
    cameras[0].reset(left)
    cameras[1].reset(right)
    style = Shading()
    rows = []

    def draw(renderer, nav):
        renderer.draw(nav, style, target, size)
        pixels = target.read(components=3, alignment=1)
        # OpenGL starts at bottom left. The photograph starts at top left.
        return np.frombuffer(pixels, np.uint8).reshape(height, width, 3)[::-1].copy()

    try:
        for index, name in enumerate(left.cameras.names):
            cameras[0].goto(index)
            # Restore the exact recorded viewpoint, including its pivot and clipping distance.
            cameras[1].restore(cameras[0].state())
            assert np.array_equal(cameras[0].C, cameras[1].C)
            original, candidate = [draw(r, nav) for r, nav in zip(renderers, cameras, strict=True)]
            image = cv.imread(
                str(left.cameras.photos / name), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION
            )
            reference = cv.cvtColor(image, cv.COLOR_BGR2RGB)
            assert reference.shape == original.shape == candidate.shape
            rows.append(
                {
                    "view": index,
                    "mae_between": cv.norm(original, candidate, cv.NORM_L1) / channels,
                    "mae_old_to_photo": cv.norm(original, reference, cv.NORM_L1) / channels,
                    "mae_new_to_photo": cv.norm(candidate, reference, cv.NORM_L1) / channels,
                    "mse_old_to_photo": cv.norm(original, reference, cv.NORM_L2SQR) / channels,
                    "mse_new_to_photo": cv.norm(candidate, reference, cv.NORM_L2SQR) / channels,
                }
            )
            if (index + 1) % 100 == 0:
                print("Compared", index + 1, "cameras", flush=True)
    finally:
        for renderer in renderers:
            renderer.release()
        target.release()
        context.release()

    with (folder / "per-view.csv").open("x", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    averages = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key != "view"}
    for label in ("old", "new"):
        mse = averages[f"mse_{label}_to_photo"]
        averages[f"pooled_psnr_{label}_to_photo"] = (
            10 * math.log10(255**2 / mse) if mse > 0 else None
        )
    worst = max(rows, key=lambda row: row["mae_between"])
    return dict(
        size=list(map(int, size)),
        views=len(rows),
        averages=averages,
        largest_difference=worst,
        mean_error_units="8-bit RGB levels per channel",
        evaluation="Same recorded training cameras. No novel-view claim.",
    )


def summarize(scene):
    stats = read(scene.path.parent / "logs/warpspeed-stats.json")
    return {
        key: scene.info[key]
        for key in [
            "version",
            "views",
            "points",
            "links",
            "step",
            "splats",
            "color_pass",
            "setup_seconds",
            "fit_seconds",
            "seconds",
        ]
    } | {
        "model_sha256": digest(scene.cloud.path),
        "guide_observations": stats["setup"]["guide_obs"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("output", type=Path, help="New report directory")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    left, right = load_scene(args.original), load_scene(args.candidate)
    inputs = compare_inputs(left, right)
    print("Confirmed identical inputs", inputs, flush=True)
    report = {
        "old": summarize(left),
        "new": summarize(right),
        "inputs": inputs,
        "render": render_views(left, right, args.output),
        "result": "pass",
    }
    text = json.dumps(report, indent=2)
    (args.output / "comparison.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
