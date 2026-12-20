"""Exercise compatibility against supplied, read-only fixtures using the packaged Python."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_project(project: Path) -> dict:
    """Open the model and validate the saved dataset through the actual retrain code."""
    from fit_options import WARPSPEED
    from scene import load_scene
    from solved import validated
    from studio_config import MAGIC, project_file, project_info

    before = sha(project)
    assert project_file(project.parent) == project
    info = project_info(project)
    assert info["trainer"] == WARPSPEED
    assert project.name == "project.warp"
    assert info["format"] == MAGIC and info["status"] == "complete"

    _, _, members, images, _, verification = validated(project)
    assert len(members) > 7
    scene = load_scene(project)
    assert scene.cloud.count == info["splats"]
    assert scene.info["trainer"] == WARPSPEED
    assert len(scene.cameras) == len(images) == verification["images"] == info["views"]
    assert sha(project) == before
    return {
        "project_sha256": before,
        "preserved": True,
        "views": len(images),
        "splats": scene.cloud.count,
        "degree": scene.cloud.degree,
        "steps": info.get("step"),
    }


def check_preview(video: Path, output: Path) -> dict:
    """Decode the first image and seek to a different frame in a moving video."""
    from source import preview, probe

    source = probe([video])
    first = source.poster
    middle = preview(source, float(source.meta["duration"]) / 2)
    assert all(image and not image.isNull() for image in (first, middle))
    assert first != middle, "Use a video with distinct first and middle frames"
    for name, image in (("first", first), ("middle", middle)):
        assert image.save(str(output / f"preview-{name}.png"))
    return {"size": [first.width(), first.height()], "different": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="New Warpspeed project.warp")
    parser.add_argument("output", type=Path, help="New folder for this verification")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--other-ply", type=Path, help="Third-party PLY with padded SH channels")
    parser.add_argument("--other-count", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    from fit_options import BRUSH_ENGINE, WARPSPEED, engine_key
    from scene import load_scene
    from studio_config import VERSION

    assert engine_key({"trainer": "warpspeed"}) == WARPSPEED
    assert engine_key({"trainer": "brush"}) == BRUSH_ENGINE
    summary = {"version": VERSION, "engine": WARPSPEED}
    summary["current"] = check_project(args.project.resolve(strict=True))
    if args.video:
        summary["preview"] = check_preview(args.video, args.output)
    if args.other_ply:
        model = load_scene(args.other_ply)
        if args.other_count is not None:
            assert model.cloud.count == args.other_count
        summary["external_ply"] = {"splats": model.cloud.count, "degree": model.cloud.degree}

    summary["result"] = "pass"
    text = json.dumps(summary, indent=2)
    (args.output / "compatibility.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
