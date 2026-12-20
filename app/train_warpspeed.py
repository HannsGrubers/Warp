"""Native training subprocess. Only trusted app code runs here. The project supplies data files."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

from spatial_policy import choose

from auto_train import Monitor, earliest_stop, progress_text
from fit_options import (
    RECOVERY_NAMES,
    RECOVERY_OFF,
    WARPSPEED,
    auto_splat,
    auto_train,
    check_settings,
    engine_key,
    gpu_budget_mib,
    protect_surfaces,
    surface_recovery,
)
from studio_config import json_read, json_write


def event(kind, **record):
    """Write one complete, flushed protocol line for the supervisory worker."""
    print(
        "WARPSPEED " + json.dumps(dict(kind=kind, **record), ensure_ascii=True, allow_nan=False),
        flush=True,
    )


def clean(obj):
    """Convert NumPy values to JSON primitives while rejecting NaN and infinity."""
    return json.loads(json.dumps(obj, default=lambda x: x.tolist(), allow_nan=False))


def status(step, steps, text, *, finalizing=False):
    """Report progress at a polling boundary. Publishing has its own event."""
    event("progress", step=step, total=steps, text=text, finalizing=finalizing)


def _gpu_state():
    """Use the lower of driver and CUDA free memory when both are available."""
    from warpspeed.device import cp
    from warpspeed.train import gpu_state

    free_mib = cp.cuda.runtime.memGetInfo()[0] / 1048576
    try:
        telemetry = gpu_state()
        return [round(min(free_mib, telemetry[0])), telemetry[1], telemetry[2]]
    except (OSError, ValueError, IndexError, RuntimeError, subprocess.SubprocessError):
        return [round(free_mib), None, None]


def _preflight(
    scene, shape, view_count, names, splat_limit, *, masked=False, route=None, state=None
):
    """Check GPU headroom, starting temperature and the exact image order before allocation."""
    import numpy as np

    if state is None:
        state = _gpu_state()
    # Resident photos, derivatives, sorting workspace, color solver and viewer headroom.
    required_mib = gpu_budget_mib(shape, view_count, splat_limit, masked=masked)
    if route and route["tiled"]:
        required_mib = (route["estimated_bytes"] + 1048575) // 1048576
    if state[0] < required_mib:
        raise RuntimeError(
            f"Warpspeed needs about {required_mib:,} MiB of free GPU memory on this scan. Only {state[0]:,} MiB is free. Close other GPU tasks, reduce Views or Long edge, or select Brush."
        )
    if state[1] is not None and state[1] >= 79:
        raise RuntimeError(
            f"The GPU is already at {state[1]:.0f} °C. Let it cool before starting Warpspeed."
        )
    with np.load(scene / "cameras.npz", allow_pickle=False) as cameras:
        if list(cameras["names"]) != names:
            raise ValueError("Training photo order differs from camera order.")
    return state


def _publish_checkpoint(learner, models, step, start, report, report_data, reason):
    """Notify the worker only after the PLY and its accounting record agree."""
    from splat_io import is_complete_ply
    from warpspeed.strategy import COLOR_PASS_START
    from warpspeed.train import sync

    steps = report_data["steps"]
    splat_limit = report_data["cap"]
    sync()
    checkpoint = models / f"step_{step:04d}.ply"
    status(
        step,
        steps,
        f"Refining view colors   ·   {step:,} steps"
        if step >= COLOR_PASS_START
        else f"Writing model   ·   {step:,} steps",
        finalizing=reason is not None,
    )
    route = report_data["spatial_training"]
    if reason is not None and report_data["final_only"]:
        from warpspeed.final import release_training

        learner.log["memory_reclaim"] = release_training(learner)
    splat_count, extra = learner.publish(checkpoint, step)
    if route["tiled"]:
        route["max_active"] = learner.model.atlas.max_active
        route["rebuilds"] = len(learner.model.atlas.rebuilds)
    extra["spatial_training"] = dict(route)
    if (
        not is_complete_ply(checkpoint)
        or not 1 <= splat_count <= splat_limit
        or extra["learned"] + extra["estimated"] != splat_count
    ):
        raise RuntimeError("Warpspeed could not verify its PLY export.")
    entry = clean(
        dict(
            step=step,
            count=splat_count,
            elapsed=time.monotonic() - start,
            stop_reason=reason,
            **extra,
        )
    )
    # The full event stream is in warpspeed.log. Bound the in-memory index
    # and the cost of rewriting the summary on very long Custom runs.
    report_data["checkpoints"].append(entry)
    del report_data["checkpoints"][:-256]
    report_data["checkpoint_count"] += 1
    report_data["completed_steps"] = step
    report_data["stop_reason"] = reason
    _sample_pool(report_data)
    json_write(report, clean(report_data))
    event("checkpoint", **entry)


def _sample_pool(report):
    """Track the training allocator at checks and exports, in MiB.

    CuPy retains scratch allocations for reuse. This sample excludes the
    viewer, the CUDA context, driver allocations and other applications.
    """
    from warpspeed.device import cp

    used = cp.get_default_memory_pool().total_bytes() / (1024 * 1024)
    report["peak_pool_mib"] = max(report.get("peak_pool_mib", 0.0), used)


def run(scene, models):
    """Fit the verified scene from the project directory and publish checked PLY files.

    The UI may ask for an early checkpoint via finish.request. Cancellation
    is managed by the parent process and may occur between checkpoints.
    """
    project = Path.cwd()
    job = json_read(project / "job.json")
    if (
        engine_key(job) != WARPSPEED
        or scene not in (Path("scene"), Path("balanced"))
        or models != Path("models")
    ):
        raise ValueError("Unrecognized training job.")
    manifest = json_read(scene / "images.json")
    verified = json_read(scene / "verified.json")
    shape = manifest["shape"]
    view_count = verified["images"]
    check_settings(job, shape, view_count, verified["points"])
    splat_limit = int(job["cap"])
    steps = int(job["steps"])
    interval = steps if job.get("final_only", False) else min(steps, int(job["interval"]))
    if len(manifest["names"]) != view_count or len(manifest["hashes"]) != view_count:
        raise ValueError("Image metadata does not match verified cameras.")
    status(0, steps, "Warpspeed   ·   Checking CUDA")
    from warpspeed.allocation import reserve_slots

    slots = None
    if auto_splat(job):
        slots = reserve_slots(
            splat_limit, verified["points"], panorama=(scene / "panorama.json").is_file()
        )
    # No training data enters CUDA until the supervisor verifies it and this preflight passes.
    if verified.get("exclusions") != manifest.get("exclusions", {}).get("sha256"):
        raise ValueError("Exclusion record differs from the verified camera solve.")
    state = _gpu_state()
    route = choose(
        scene,
        shape,
        view_count,
        splat_limit,
        slots,
        steps,
        job.get("spatial_mode", "off"),
        int(state[0] * 1024**2),
        checkpoint=not bool(job.get("final_only")),
        masked="exclusions" in manifest,
    )
    state = _preflight(
        scene,
        shape,
        view_count,
        manifest["names"],
        slots or splat_limit,
        masked="exclusions" in manifest,
        route=route,
        state=state,
    )
    from warpspeed.device import cp
    from warpspeed.strategy import Learner
    from warpspeed.telemetry import temperature
    from warpspeed.train import camera_order, sync

    status(0, steps, "Preparing surface guidance and photos")
    start = time.monotonic()
    if route["tiled"]:
        label = "four GPU photo slots" if route["stream"] else "resident photos"
        event("detail", text=f"Spatial tiles · {route['reason']} · {label}")
        available = cp.cuda.runtime.memGetInfo()[0]
        cp.get_default_memory_pool().set_limit(size=int(available - 1152 * 1024**2))
    else:
        event("detail", text=f"Standard path · {route['reason']}")
    learner = Learner(
        scene,
        splat_limit,
        auto_slots=slots,
        spatial=route["tiled"],
        stream=route["stream"],
        protect_surfaces=protect_surfaces(job),
    )
    recovery = surface_recovery(job)
    if recovery != RECOVERY_OFF:
        # Reserve time against Auto Train's earliest possible stop. Never
        # stretch a Custom run or suppress the user's Finish request.
        horizon = min(steps, earliest_stop(view_count)) if auto_train(job) else steps
        learner.enable_surface_recovery(recovery, horizon)
        event(
            "detail", text=f"Surface recovery · {RECOVERY_NAMES[recovery]} · checks before removal"
        )
    try:
        bus = cp.cuda.Device().pci_bus_id
    except (AttributeError, OSError, RuntimeError):
        bus = ""  # Use the preflight monitoring path on older adapters.
    order = camera_order(view_count, steps, 42)
    monitor = Monitor(view_count, steps) if auto_train(job) else None
    probe = None
    if monitor is not None:
        if monitor.enabled:
            from warpspeed.probe import Probe

            probe = Probe(learner, (scene / "panorama.json").is_file())
            event(
                "detail",
                text=f"Auto Train   ·   Up to {steps:,} steps   ·   {len(probe.indices)} check views",
            )
        else:
            event("detail", text="Auto Train   ·   This limit is too short for an early stop.")
    report_data = dict(
        trainer=WARPSPEED,
        profile="regular+gradient+tone",
        steps=steps,
        cap=splat_limit,
        interval=interval,
        final_only=bool(job.get("final_only")),
        source=scene.as_posix(),
        cuda=cp.cuda.runtime.runtimeGetVersion(),
        device=cp.cuda.Device().id,
        gpu=state,
        setup=learner.setup,
        settings=learner.log,
        checkpoints=[],
        checkpoint_count=0,
        training_mode=job.get("profile", "Custom"),
        automatic=monitor is not None,
        auto_splat=slots is not None,
        surface_recovery=recovery,
        protect_surfaces=learner.protect_surfaces,
        monitoring_seconds=0.0,
        spatial_training=route,
    )
    report = project / "logs/warpspeed-stats.json"
    json_write(report, clean(report_data))
    estimated_count = learner.log["completion"]["count"]
    event(
        "detail",
        text=f"{view_count:,} cameras   ·   {verified['points']:,} seed points   ·   {estimated_count:,} estimated background splats",
    )
    status(0, steps, "Starting full-resolution training")
    last_status = time.monotonic()
    view_index = next(order)
    stage = getattr(learner.images, "prefetch", None)
    for step in range(1, steps + 1):
        learner.update(step, view_index, steps)
        if step < steps:
            view_index = next(order)
            if stage is not None:
                stage(view_index)
        if learner.retirement is not None and step == learner.retirement.last:
            action = learner.retirement.report[-1]
            if action["removed"]:
                event(
                    "detail",
                    text=f"Surface check · retired {action['removed']:,} of {action['photo_choice']:,} proposed · {RECOVERY_NAMES[recovery]} recovery from step {step + 1:,}",
                )
            else:
                event("detail", text="Surface check · kept the model at its current size")
        # Throttle UI polling, but never round the requested stop or save
        # interval to a polling boundary.
        checkpoint = step % interval == 0
        if step % 25 and step != steps and not checkpoint:
            continue
        finish_file = project / "finish.request"
        reason = None
        if step == steps:
            reason = "limit" if monitor is not None else "steps"
        elif finish_file.is_file():
            reason = "manual"
        elif monitor is not None and monitor.due(step):
            # The optimizer has finished with its forward/backward scratch.
            # Evaluate without gradients, split votes or a color pass.
            sync()
            before = time.monotonic()
            samples = probe.measure(learner)
            summary = monitor.observe(step, samples)
            cost = time.monotonic() - before
            report_data["monitoring_seconds"] += cost
            report_data["last_check"] = summary
            event("assessment", step=step, samples=samples, summary=summary, seconds=cost)
            last_status = time.monotonic()
            if finish_file.is_file():
                reason = "manual"
            elif summary["stop"]:
                reason = "plateau"

        if checkpoint or reason is not None:
            _publish_checkpoint(learner, models, step, start, report, report_data, reason)
            if reason is not None:
                break
        elif step == 25 or time.monotonic() - last_status >= 0.33:
            if monitor is None:
                text = f"{step:,} / {steps:,} steps   ·   {learner.model.count:,} splats"
            else:
                last = report_data.get("last_check")
                note = progress_text(last) if last else "Training"
                text = f"{step:,} steps   ·   {note}"
            status(step, steps, text)
            last_status = time.monotonic()
        # Keep the same cadence and stop temperature, even with the faster driver query.
        if step % 500 == 0:
            _sample_pool(report_data)
            celsius = temperature(bus, _gpu_state)
            if celsius is not None:
                report_data["peak_temperature_c"] = max(
                    report_data.get("peak_temperature_c", 0.0), celsius
                )
            if celsius is not None and celsius >= 84:
                raise RuntimeError(
                    "Warpspeed stopped because of GPU temperature. Saved checkpoints are intact."
                )
    sync()


def prepare_runtime():
    """Load trusted code only. Wait for the parent's explicit verification signal.

    Compilation may overlap camera work but never uses the dataset. On an
    interrupted solve the pipe closes or the supervisor stops this child.
    """
    start = time.perf_counter()
    from warpspeed.engine import module
    from warpspeed.strategy import Learner  # noqa: F401 - import before the handoff

    module().get_function("project").attributes["num_regs"]
    elapsed = time.perf_counter() - start
    if sys.stdin.buffer.readline() != b"verified\n":
        raise RuntimeError("Camera verification did not complete.")
    event("detail", text=f"Warpspeed runtime prepared in parallel ({elapsed:.2f} s)")


if __name__ == "__main__":
    try:
        if sys.argv[3:] == ["--await-verification"]:
            prepare_runtime()
        run(Path(sys.argv[1]), Path(sys.argv[2]))
    except Exception as exc:
        traceback.print_exc()
        msg = str(exc) or type(exc).__name__
        if "outofmemory" in type(exc).__name__.lower() or "out of memory" in msg.lower():
            msg = "The GPU ran out of memory. Reduce Views, Long edge or Splat limit, or select Brush."
        event("error", text=msg[:600])
        raise SystemExit(1)
