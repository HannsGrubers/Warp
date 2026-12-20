"""Shared controls used by the wizard, reconstruction worker and CUDA child."""

import math

WARPSPEED = "warpspeed"
BRUSH_ENGINE = "brush"
# This limit covers the complete Warpspeed model. Brush and imported seeds keep their own limits.
MAX_POINTS = 5_500_000
MAX_COLMAP_VIEWS = 3000
# Qt uses signed 32-bit values in both the integer editor and progress bar.
# The trainer streams camera orders one pass at a time, even for very long jobs.
MAX_STEPS = 2_147_483_647
AUTO_TRAIN = "Auto Train"
# Missing fields in existing jobs must continue to select the old allocator.
# The desktop explicitly records the new default for each new Auto Splat fit.
RECOVERY_OFF = "off"
RECOVERY_BOUNDED = "bounded"
RECOVERY_ORIGINAL = "original"
RECOVERY_NAMES = {
    RECOVERY_BOUNDED: "Bounded",
    RECOVERY_ORIGINAL: "Original depth",
    RECOVERY_OFF: "Off",
}
DEFAULT_AUTO_LIMIT = 30_000
MIN_SAVE_INTERVAL = 500
WARPSPEED_PRESETS = {
    "Preview": dict(steps=1000, cap=600000, interval=500, degree=3, resolution=1920),
    "Fast": dict(steps=4000, cap=600000, interval=500, degree=3, resolution=1920),
    "Balanced": dict(steps=6000, cap=600000, interval=500, degree=3, resolution=1920),
    AUTO_TRAIN: dict(steps=DEFAULT_AUTO_LIMIT, cap=600000, interval=500, degree=3, resolution=1920),
}


def engine_key(job):
    """Validate the trainer selected for a job."""
    name = job.get("trainer", BRUSH_ENGINE)
    if name not in (WARPSPEED, BRUSH_ENGINE):
        raise ValueError("Choose Warpspeed or Brush as the training engine.")
    return name


def gpu_budget_mib(shape, view_count, splat_limit, *, masked=False):
    """Use the same resident photo, scratch, model and viewer estimate in preview and training."""
    return math.ceil(
        2450
        + (
            shape[0] * shape[1] * (view_count * (3.57 if masked else 3.25) + 112)
            + splat_limit * 2400
        )
        / 1048576
    )


def auto_splat(job):
    """The allocation policy is independent of the training length and camera mode."""
    return engine_key(job) == WARPSPEED and job.get("auto_splat", False) is True


def protect_surfaces(job):
    """Keep the extra appearance check opt-in for jobs written by older builds."""
    value = job.get("protect_surfaces", False)
    if type(value) is not bool:
        raise ValueError("Protect thin surfaces must be on or off.")
    if value and not auto_splat(job):
        raise ValueError("Thin surface protection requires Warpspeed with Auto Splat.")
    return value


def validate_surface_finish(record, step, learned):
    """Reject incomplete protection records before publishing a checkpoint."""
    if not isinstance(record, dict):
        raise ValueError("Missing surface protection record.")
    state = record.get("state")
    allowed = ("pending",) if step < 4000 else ("no_depth", "checked")
    adjusted = record.get("strengthened")
    vetoed = record.get("vetoed")
    if (
        state not in allowed
        or type(adjusted) is not int
        or type(vetoed) is not int
        or min(adjusted, vetoed) < 0
        or adjusted + vetoed > learned
        or (state != "checked" and (adjusted or vetoed))
    ):
        raise ValueError("Invalid surface protection record.")


def surface_recovery(job):
    """Validate the requested update policy at both sides of the worker boundary."""
    mode = job.get("surface_recovery", RECOVERY_OFF)
    if not isinstance(mode, str) or mode not in RECOVERY_NAMES:
        raise ValueError("Choose Bounded, Original depth or Off for surface recovery.")
    if mode != RECOVERY_OFF and not auto_splat(job):
        raise ValueError("Surface recovery requires Warpspeed with Auto Splat enabled.")
    return mode


def auto_train(job):
    """Camera mode 'auto' is independent of the user's training choice."""
    return engine_key(job) == WARPSPEED and job.get("profile") == AUTO_TRAIN


def _whole_count(value, minimum, label):
    """Reject rather than round an out-of-range or fractional request."""
    if type(value) is not int or not minimum <= value <= MAX_STEPS:
        raise ValueError(f"Set {label} to a whole number from {minimum:,} to {MAX_STEPS:,}.")
    return value


def check_settings(job, shape=None, count=None, points=None):
    """Validate the UI request, then recheck it against the actual verified dataset when available."""
    panorama = job.get("mode") == "panorama" or bool(job.get("panorama"))
    if type(job.get("auto_splat", False)) is not bool:
        raise ValueError("Auto Splat must be on or off.")
    surface_recovery(job)
    protect_surfaces(job)
    if engine_key(job) != WARPSPEED:
        if job.get("auto_splat"):
            raise ValueError("Auto Splat requires Warpspeed.")
        if panorama:
            raise ValueError("360° video uses Warpspeed for masked training.")
        return
    steps = _whole_count(job["steps"], 1, "Steps")
    limit = job["cap"]
    if type(limit) is not int or not 50000 <= limit <= MAX_POINTS:
        raise ValueError(f"Choose a whole number from 50,000 to {MAX_POINTS:,} for Splat limit.")
    mode = job.get("spatial_mode", "off")
    if mode not in ("auto", "force", "off"):
        raise ValueError("Unsupported spatial allocation policy.")
    if mode != "off" and not auto_splat(job):
        raise ValueError("Spatial tiles require Auto Splat.")
    if limit > 2_000_000 and (not auto_splat(job) or mode == "off"):
        raise ValueError("To use a limit above 2,000,000 enable Auto Splat and Spatial tiles.")
    if int(job["degree"]) != 3:
        raise ValueError("Warpspeed uses SH degree 3. Select Brush for other degrees.")
    if not job.get("final_only"):
        _whole_count(job["interval"], MIN_SAVE_INTERVAL, "Save every")
    # Imported solves bypass camera estimation. The resident image budget
    # still applies. Only an explicit Custom request may use a partial pass.
    imported = job.get("kind") == "colmap" or (
        job.get("kind") == "reuse" and job.get("imported_colmap")
    )
    max_views = MAX_COLMAP_VIEWS if imported or panorama else 600
    if count is not None and not 12 <= count <= max_views:
        raise ValueError(
            f"Warpspeed supports 12 to {max_views:,} training images for this input. "
            f"This scan has {count:,}. Change Views or select Brush."
        )
    partial_pass = count is not None and steps < count and job.get("profile") != "Custom"
    if panorama and partial_pass:
        raise ValueError(
            "Increase Steps or reduce Positions so all six views per position can be trained."
        )
    if imported and partial_pass:
        raise ValueError(
            "Increase Steps or reduce Views so every imported photo can train at least once."
        )
    if shape is not None:
        h, w = map(int, shape)
        if min(w, h) < 120 or max(w, h) > 1920:
            raise ValueError(
                f"The training images are {w:,} × {h:,}. For Warpspeed use a long edge of 1,920 px or smaller and a short edge of at least 120 px. Brush supports larger images."
            )
    if points is not None and points > limit:
        raise ValueError(
            f"The camera solve produced {points:,} seed points, above the {limit:,} splat limit. Use saved cameras with a higher splat limit or choose Brush."
        )
    if points is not None and points < 32:
        raise ValueError(
            "Warpspeed needs at least 32 triangulated points. Try a scan with more overlap or select Brush."
        )
