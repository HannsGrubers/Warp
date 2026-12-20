"""Validate primary output and produce independent, immutable deliverables."""

from __future__ import annotations

import hashlib
import os

from automation.planning import SPLATS
from automation.policy import Problem, member
from exports import publish, write_export
from splat_io import export_cloud, is_complete_ply
from studio_config import project_info

MIME = {
    "project": "application/vnd.warp.project+json",
    "ply": "application/ply",
    "splat": "application/octet-stream",
    "png": "image/png",
    "camera_csv": "text/csv",
    "coverage_csv": "text/csv",
    "camera_npz": "application/octet-stream",
    "dataset_zip": "application/zip",
}
NAMES = {
    "ply": "model.ply",
    "splat": "model.splat",
    "png": "preview.png",
    "camera_csv": "cameras.csv",
    "camera_npz": "cameras.npz",
    "coverage_csv": "coverage.csv",
    "dataset_zip": "dataset.zip",
}
WRITERS = {
    "camera_csv": "csv",
    "coverage_csv": "coverage",
    "camera_npz": "npz",
    "dataset_zip": "zip",
}


def file_hash(path):
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
        after = os.fstat(stream.fileno())
    if before.st_size == 0 or (before.st_size, before.st_mtime_ns) != (
        after.st_size,
        after.st_mtime_ns,
    ):
        raise Problem("ARTIFACT_CHANGED", "The file is empty or changed during verification.")
    return before.st_size, sha


def artifact(root, alias, fmt, path, step=None, count=None, source=None):
    rel = path.relative_to(root).as_posix()
    path = member(root, rel, directory=False)
    size, sha = file_hash(path)
    return dict(
        artifact_id=fmt,
        format=fmt,
        media_type=MIME[fmt],
        root=alias,
        path=rel,
        bytes=size,
        sha256=sha,
        step=step,
        splats=count,
        source_job=source,
        available=True,
    )


def validate_primary(root, alias, folder, terminal):
    """Require worker completion, a matching project record and an intact binary PLY."""
    from splat_io import _header

    project = member(folder, "project.warp", directory=False)
    info = project_info(project)
    model = member(folder, info["model"], directory=False)
    if (
        info["status"] != "complete"
        or terminal.get("event") != "complete"
        or terminal.get("step") != info["step"]
        or info.get("stop_reason") != terminal.get("stop_reason")
        or not is_complete_ply(model)
    ):
        raise Problem(
            "VERIFY_FAILED", "The worker and final project do not agree on a complete model."
        )
    with model.open("rb") as f:
        count = _header(f).count
    if count != info.get("splats", count):
        raise Problem("VERIFY_FAILED", "The PLY vertex count differs from the recorded count.")
    files = [
        artifact(root, alias, "project", project, info["step"]),
        artifact(root, alias, "ply", model, info["step"], count),
    ]
    reason = info.get("stop_reason") or ("manual" if info.get("early") else "steps")
    summary = dict(
        step=info["step"],
        requested=info["requested"],
        stop_reason=reason,
        splats=count,
        views=info.get("views"),
        points=info.get("points"),
        timings=info.get("timings", {}),
        worker_seconds=info.get("seconds"),
    )
    return files, summary


def recover_checkpoint(profile, summary):
    """Only offer a PLY that was announced, persisted, and still passes a file check.

    A recovered checkpoint is a partial artifact. It never proves the worker
    exited normally and cannot recreate optimizer state.
    """
    from studio_config import json_read

    if summary.get("artifacts") or not summary.get("last_saved_step"):
        return summary.get("artifacts", [])
    alias = summary["output_root"]
    root = profile.output(alias)
    folder = member(root, summary["directory"], directory=True)
    owner = json_read(member(folder, "automation.json", directory=False))
    if (
        owner.get("job_id") != summary["job_id"]
        or owner.get("request_digest") != summary["request_digest"]
    ):
        return []
    info = project_info(member(folder, "project.warp", directory=False))
    if info.get("step") != summary["last_saved_step"]:
        return []
    model = member(folder, info["model"], directory=False)
    if (
        model.parent != folder / "models"
        or not is_complete_ply(model)
        or model.stat().st_size != summary.get("last_saved_bytes")
    ):
        return []
    result = artifact(root, alias, "ply", model, info["step"], info.get("splats"))
    result["checkpoint"] = True
    return [result]


def preview_png(scene, destination):
    """Offscreen rendering at the saved opening camera, with no Qt desktop."""
    import moderngl
    from PIL import Image

    from gpu import Renderer, Shading
    from scene import Navigation, restore_opening_view

    ctx = moderngl.create_standalone_context(require=430)
    renderer = frame = None
    try:
        nav = Navigation()
        restore_opening_view(scene)
        nav.reset(scene)
        renderer = Renderer(ctx)
        size = (1280, 720)
        frame = ctx.simple_framebuffer(size, components=4)
        renderer.draw(nav, Shading(), frame, size)
        rgb = frame.read(components=3, alignment=1)
        image = Image.frombytes("RGB", size, rgb).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        publish(destination, None, lambda path: image.save(path, "PNG"))
    finally:
        if frame is not None:
            frame.release()
        if renderer is not None:
            renderer.release()
        ctx.release()


def visible_rows(scene, filters):
    import numpy as np
    from edit_volume import Volume

    from scene import selection

    ids = selection(
        scene,
        None,
        filters.min_opacity if filters else 0.0,
        exclude_estimated=bool(filters and filters.exclude_estimated),
        selected_only=bool(filters and filters.selected_only),
    )
    extra = filters and (filters.active_layer_only or filters.volume)
    if extra:
        mask = np.ones(scene.cloud.count, bool)
        if ids is not None:
            mask.fill(False)
            mask[ids] = True
        if filters.active_layer_only:
            if scene.edits is None:
                raise ValueError("No layers available.")
            s = scene.edits.state
            mask &= s.membership == s.active
        if filters.volume:
            c = filters.volume
            guide = Volume(
                tuple(c.center),
                tuple(c.size or [1.0] * 3),
                tuple(c.angles_deg or [0.0] * 3),
                c.diameter or 1.0,
                c.shape == "sphere",
            )
            keep = guide.inside(scene.cloud.centers)
            mask &= keep if c.keep == "inside" else ~keep
        ids = np.flatnonzero(mask)
    if ids is not None and not len(ids):
        raise Problem("EMPTY_SELECTION", "The filters retained no splats.")
    return ids


def derive(source, fmt, dest, filters=None):
    """One output per invocation. Failed secondary files never invalidate the primary."""
    from scene import load_scene

    scene = load_scene(source)
    if fmt in SPLATS:
        rows = visible_rows(scene, filters)
        publish(dest, None, lambda temp: export_cloud(scene.cloud, temp, rows))
        return scene.cloud.count if rows is None else len(rows)
    if fmt == "png":
        preview_png(scene, dest)
    else:
        if fmt == "dataset_zip" and scene.cameras and scene.asset("dataset"):
            # Avoid resolving any image through a directory junction.
            dataset = scene.asset("dataset")
            for name in scene.cameras.names:
                member(dataset, "images/" + name, directory=False)
            for name in ("cameras.bin", "images.bin", "points3D.bin"):
                member(dataset, "sparse/0/" + name, directory=False)
        write_export(scene, WRITERS[fmt], dest)
    return None
