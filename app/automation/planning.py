"""Resolve a strictly typed public request into an immutable private plan."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from pathlib import Path

from job_spec import build_job, dimensions, video_views

from automation.inputs import resolve
from automation.models import Training
from automation.policy import Problem, digest, relative_name
from fit_options import WARPSPEED, WARPSPEED_PRESETS, gpu_budget_mib
from studio_config import BRUSH, PRESETS, VERSION, project_info

GIB = 1024**3
SPLATS = {"splat", "ply"}
CAMERAS = {"camera_csv": "camera_csv", "camera_npz": "cameras", "coverage_csv": "coverage_file"}


def gpu_info():
    """An estimate is advisory. The worker checks actual hardware before use."""
    exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/nvidia-smi.exe"
    if not exe.is_file():
        return None
    try:
        response = subprocess.run(
            [
                str(exe),
                "-i",
                "0",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        name, total, free = response.stdout.strip().split(",")
        return dict(name=name.strip(), total_mib=int(total), free_mib=int(free))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def invalid(message):
    raise Problem("INVALID_INPUT", message)


def training_settings(profile, t):
    warp = t.engine == WARPSPEED
    presets = WARPSPEED_PRESETS if warp else PRESETS
    if not warp:
        profile.require("brush")
        if not BRUSH.is_file():
            raise Problem("ENGINE_UNAVAILABLE", "Brush is not installed.")
    if t.profile not in (*presets, "Custom"):
        invalid("Choose a supported profile for this engine.")
    fixed = t.profile not in ("Custom", "Auto Train")
    values = presets.get(t.profile, presets["Balanced"]).copy()
    if t.profile == "Custom" and t.steps is None:
        invalid("Specify steps for a Custom fit.")
    for name, field in (
        ("steps", "steps"),
        ("splat_limit", "cap"),
        ("sh_degree", "degree"),
        ("resolution_px", "resolution"),
        ("checkpoint_interval", "interval"),
    ):
        val = getattr(t, name)
        if val is None:
            continue
        if fixed and val != values[field]:
            invalid("Use Custom to override a fixed training profile.")
        if warp and field == "resolution" and val != 1920:
            invalid("Warpspeed takes resolution from source.long_edge_px.")
        values[field] = val
    if (
        values["steps"] > profile.limits["max_steps"]
        or values["cap"] > profile.limits["max_splats"]
    ):
        raise Problem("BUDGET_EXCEEDED", "Requested steps or splat limit exceed the profile.")
    if not warp and (t.auto_splat or t.spatial_mode or t.protect_surfaces or t.surface_recovery):
        invalid("Choose Warpspeed for Auto Splat, spatial tiles and surface options.")
    if not warp and (
        not 50 <= values["steps"] <= 100000
        or values["cap"] > 2000000
        or values["interval"] > 10000
        or t.save == "final_only"
    ):
        invalid(
            "Brush requires 50–100,000 steps, up to 2 million splats and 50–10,000 step checkpoints."
        )
    auto = warp and t.auto_splat is not False
    if not auto and (
        t.spatial_mode not in ("off", None)
        or t.protect_surfaces
        or t.surface_recovery not in ("off", None)
    ):
        invalid("Enable Auto Splat to use spatial tiles or surface recovery.")
    if t.protect_surfaces and values["steps"] < 4000:
        invalid("Thin surface protection requires at least 4,000 steps.")
    final_only = warp and t.save != "checkpoints"
    if final_only and (t.keep_all or t.checkpoint_interval is not None):
        invalid("Choose checkpoints before specifying a save interval or retention.")
    return dict(
        **values,
        trainer=t.engine,
        profile=t.profile,
        auto_splat=auto,
        final_only=final_only,
        spatial_mode=t.spatial_mode or ("auto" if auto else "off"),
        protect_surfaces=auto and t.protect_surfaces is not False,
        surface_recovery=t.surface_recovery or ("bounded" if auto else "off"),
        keep_all=t.keep_all,
    )


def _native(source, req, t):
    spec = req.source
    mode = "auto"
    if spec.kind in ("reuse", "colmap"):
        mode = spec.kind
    elif spec.kind == "video":
        meta = source.meta
        panorama = spec.projection == "equirectangular" or (
            spec.projection is None
            and meta.get("spherical")
            and meta["width"] == 2 * meta["height"]
        )
        if panorama:
            mode = "panorama"
            if meta["width"] != 2 * meta["height"]:
                invalid("Supply a stitched 2:1 monoscopic video.")
            if any(
                x is not None
                for x in (
                    spec.views,
                    spec.adaptive,
                    spec.balance_exposure,
                    spec.focal_px,
                    spec.horizontal_fov_deg,
                    spec.principal_px,
                    spec.strict_registration,
                )
            ):
                invalid("Panorama takes positions and an optional hide_operator setting.")
        elif spec.positions or spec.hide_operator is not None:
            invalid("Select equirectangular projection for panorama settings.")
        end = math.ceil(meta["duration"] * 100) / 100
        if spec.end_seconds is not None and spec.end_seconds > end:
            invalid("Choose an interval within the video.")
        count = (spec.positions if panorama else spec.views) or video_views(meta, panorama)
        if count > min(500 if panorama else 2000, int(meta["frames"])):
            invalid("The video cannot supply that many views.")
    if spec.kind != "video":
        count = spec.views or (
            len(source.paths) if mode == "reuse" else min(3000, len(source.paths))
        )
        if count > len(source.paths):
            invalid("Requested more images than are available.")
    if mode == "colmap" and not source.meta["has_points"] and spec.rebuild_seed is False:
        invalid("This component needs a sparse seed rebuild.")
    return build_job(
        source,
        name=req.delivery.name,
        mode=mode,
        side=spec.long_edge_px or 1920,
        frames=count,
        training=t,
        start=spec.start_seconds or 0.0,
        end=spec.end_seconds,
        fx=spec.focal_px,
        fy=spec.focal_y_px,
        fov=spec.horizontal_fov_deg,
        principal=spec.principal_px,
        adaptive=spec.adaptive is not False,
        strict=bool(spec.strict_registration),
        balance=bool(spec.balance_exposure),
        hide_operator=spec.hide_operator is not False,
        seed_limit=spec.seed_limit or 0,
        rebuild_seed=(
            spec.rebuild_seed
            if spec.rebuild_seed is not None
            else not source.meta.get("has_points", True)
        ),
        ordered_photos=bool(spec.paths),
    )


def formats_for(profile, req, job=None, model=None):
    generated = req.operation == "generate"
    native = ["project", "ply"] if generated else []
    formats = req.delivery.formats or (native if generated else ["ply"])
    if len(set(formats)) != len(formats):
        invalid("Choose each output format at most once.")
    if not generated and "project" in formats:
        invalid("A conversion cannot recreate a training project.")
    if "dataset_zip" in formats:
        profile.require("dataset_zip")
    if set(formats) - set(native):
        profile.require("export")
    if not generated:
        if set(formats) - SPLATS - {"png"}:
            if req.source.kind != "project":
                invalid("Camera files or dataset ZIP require an original project.")
            info = project_info(model)
            for name in formats:
                key = CAMERAS.get(name, "dataset" if name == "dataset_zip" else None)
                if key and not info.get(key):
                    invalid("The requested camera or dataset artifact is unavailable.")
        if req.filters and (set(formats) - SPLATS):
            invalid("Filters apply only to PLY or SPLAT outputs.")
        if (
            req.filters
            and (req.filters.active_layer_only or req.filters.selected_only)
            and req.source.kind != "edit"
        ):
            invalid("Layer and selection filters require a Warp edit.")
    return list(dict.fromkeys([*native, *formats]))


def check_budget(profile, root, estimate):
    if shutil.disk_usage(root).free < estimate + profile.limits["reserve_gib"] * GIB:
        raise Problem("INSUFFICIENT_DISK", "The estimated job would consume the disk reserve.")
    used = 0
    # Count files without following external links or directory junctions.
    for folder, dirs, files in os.walk(root):
        parent = Path(folder)
        dirs[:] = [
            name
            for name in dirs
            if not (parent / name).is_symlink() and not (parent / name).is_junction()
        ]
        for name in files:
            try:
                used += (parent / name).lstat().st_size
            except FileNotFoundError:
                pass  # A completed checkpoint may have been pruned.
        if used + estimate > profile.limits["max_output_gib"] * GIB:
            break
    if used + estimate > profile.limits["max_output_gib"] * GIB:
        raise Problem("BUDGET_EXCEEDED", "The output root is over its storage allowance.")


def make_plan(profile, req, lookup):
    profile.require(req.operation)
    relative_name(req.delivery.name)
    root = profile.output(req.delivery.root)
    spec = req.source
    include_dataset = "dataset_zip" in (req.delivery.formats or [])
    if include_dataset:
        profile.require("dataset_zip")
    result = resolve(profile, spec, lookup, include_dataset)
    if isinstance(result, dict):
        return result
    source, inventory = result
    warnings = []
    job = None
    model = None
    if req.operation == "generate":
        settings = training_settings(profile, req.training or Training())
        job = _native(source, req, settings)
        shape, count, points = dimensions(source, job["mode"], job["side"], job["frames"])
        resolved = {k: v for k, v in job.items() if k not in ("sources", "colmap_signature")}
        resolved.update(
            width=shape[1], height=shape[0], planned_views=count, known_seed_points=points
        )
        if spec.kind == "video":
            resolved["duration_seconds"] = round(source.meta["duration"], 4)
            if job["mode"] == "panorama":
                resolved["positions"] = job["frames"]
        if spec.kind == "photos":
            resolved["order"] = "explicit" if spec.paths else "natural"
            resolved["input_photos"] = len(source.paths)
            warnings.append("Final count and duplicate content are checked when staging images.")
        if job["trainer"] == WARPSPEED:
            resolved["gpu_estimate_mib"] = gpu_budget_mib(
                shape, count, job["cap"], masked=job.get("hide_operator", False)
            )
        saves = 1 if job["final_only"] else math.ceil(job["steps"] / job["interval"])
        if not job["keep_all"]:
            saves = min(3, saves)
        estimate = shape[0] * shape[1] * count * 4 + job["cap"] * (saves + 1) * 240 + 128 * 1024**2
        if spec.kind == "reuse":
            estimate += inventory["bytes"]
    else:
        model = source
        relative_name(req.delivery.name)
        resolved = dict(
            kind=spec.kind,
            filters=req.filters.model_dump(exclude_none=True) if req.filters else None,
        )
        estimate = max(inventory["bytes"] * 2, 16 * 1024**2)
        if model.suffix.lower() == ".splat":
            estimate *= 4
    formats = formats_for(profile, req, job, model)
    if "dataset_zip" in formats:
        estimate *= 2
    if "splat" in formats:
        warnings.append("Compact SPLAT uses base color and quantized opacity and rotation.")
    check_budget(profile, root, estimate)
    details = dict(
        operation=req.operation,
        resolved=resolved,
        formats=formats,
        output_root=req.delivery.root,
        estimated_disk_bytes=int(estimate),
        input_bytes=inventory["bytes"],
        input_files=len(inventory["files"]),
        source_fingerprint=inventory["fingerprint"],
        warnings=warnings,
    )
    return dict(
        request=req.model_dump(exclude_none=True),
        details=details,
        inventory=inventory,
        native=job,
        model=str(model) if model else None,
        digest=digest([VERSION, profile.signature, req.model_dump(exclude_none=True), details]),
    )
