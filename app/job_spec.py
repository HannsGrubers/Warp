"""One Qt-free builder for desktop and automation reconstruction requests.

The public transport validates its own units and policy first. Only this
module translates intentional choices into the private worker contract.
"""

from __future__ import annotations

import math

from fit_options import BRUSH_ENGINE, WARPSPEED, check_settings


def video_views(meta, panorama=False):
    """Count physical poses for a panorama, and ordinary training images otherwise."""
    suggested = (
        max(80, math.ceil(meta["duration"] / 0.3))
        if panorama
        else min(200, round(meta["duration"] * 4))
    )
    return max(12, min(500 if panorama else 2000, int(meta["frames"]), suggested))


def dimensions(source, mode, side, frames):
    """Return (height, width), effective image count and known seed size."""
    if mode == "reuse":
        return (
            (source.meta["height"], source.meta["width"]),
            len(source.paths),
            source.meta["points"],
        )
    if mode == "panorama":
        from panorama.capture import face_size

        face = face_size(source.meta["width"], side)
        return (face, face), 6 * frames, None
    return source.size(side, frames if mode == "colmap" else None)[::-1], frames, None


def build_job(
    source,
    *,
    name,
    mode,
    side,
    frames,
    training,
    start=0.0,
    end=None,
    fx=None,
    fy=None,
    fov=None,
    principal=None,
    hide_operator=True,
    seed_limit=0,
    rebuild_seed=False,
    adaptive=True,
    strict=False,
    balance=False,
    ordered_photos=False,
):
    """Resolve input-specific defaults and validate the settings the worker will receive."""
    if not source:
        raise ValueError("Select an input first.")
    if source.kind in ("reuse", "colmap"):
        mode = source.kind
    if mode not in ("auto", "panorama", "colmap", "reuse"):
        raise ValueError("Unsupported reconstruction mode.")
    if mode == "panorama" and source.kind != "video":
        raise ValueError("This mode requires one video.")
    if source.kind == "video" and mode in ("auto", "panorama"):
        if end is None:
            end = math.ceil(source.meta["duration"] * 100) / 100
        if not 0 <= start < end:
            raise ValueError("Choose a start time before the end of the clip.")
    if mode == "auto":
        width, height = source.size(side)
        if min(width, height) < 120:
            raise ValueError("Choose a higher image resolution for reconstruction.")
        if fov is not None:
            fx = fy = width * 0.5 / math.tan(math.radians(fov) * 0.5)
        if fx is not None and fy is None:
            fy = fx
        if principal is not None and not (
            0 <= principal[0] <= width and 0 <= principal[1] <= height
        ):
            raise ValueError(f"Choose a principal point within {width} × {height} pixels.")
    else:
        fx = fy = principal = None
    trainer = training["trainer"]
    if trainer not in (BRUSH_ENGINE, WARPSPEED):
        raise ValueError("Choose Warpspeed or Brush.")
    cap, steps = training["cap"], training["steps"]
    final_only = trainer == WARPSPEED and training.get("final_only", True)
    extra = {}
    if trainer == WARPSPEED and training.get("auto_splat", True):
        extra.update(
            auto_splat=True,
            spatial_mode=training.get("spatial_mode", "auto"),
            protect_surfaces=steps >= 4000 and training.get("protect_surfaces", True),
            surface_recovery=training.get("surface_recovery", "bounded"),
        )
    if mode == "panorama":
        extra["hide_operator"] = hide_operator
    if mode == "reuse":
        if source.meta.get("panorama"):
            extra["panorama"] = True
        if source.meta.get("colmap"):
            extra["imported_colmap"] = True
        paths = [str(source.meta["project"])]
    elif mode == "colmap":
        paths = [str(source.meta["model"]), str(source.meta["photo_root"])]
        seed_limit = seed_limit or min(2_000_000, cap)
        if not 32 <= seed_limit <= min(cap, 2_000_000):
            raise ValueError("Seed limit must be between 32 and the permitted splat limit.")
        extra.update(
            colmap_signature=source.meta["signature"],
            seed_limit=seed_limit,
            rebuild_seed=rebuild_seed,
        )
    else:
        paths = [str(path) for path in source.paths]
        if ordered_photos and source.kind == "photos":
            extra["ordered_photos"] = True
    if mode == "reuse":
        frames = len(source.paths)
    side = side if mode in ("auto", "colmap", "panorama") else 1920
    job = dict(
        name=name.strip() or source.name,
        kind=source.kind,
        sources=paths,
        trainer=trainer,
        final_only=final_only,
        mode=mode,
        side=side,
        fx=fx,
        fy=fy,
        pp=principal,
        frames=frames,
        start=start,
        end=end if source.kind == "video" else None,
        steps=steps,
        cap=cap,
        degree=training["degree"],
        resolution=training["resolution"],
        interval=training["interval"],
        adaptive=False if mode in ("colmap", "panorama") else adaptive,
        strict=True if mode in ("colmap", "panorama") else strict,
        balance=bool(mode == "auto" and source.kind == "video" and balance),
        keep_all=not final_only and training.get("keep_all", False),
        profile=training["profile"],
        **extra,
    )
    check_settings(job, *dimensions(source, mode, side, frames))
    return job
