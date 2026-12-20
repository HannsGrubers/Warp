"""Run Auto Train or an exact manual length through the real, offscreen Warp window.

Use a saved project to isolate training or pass --video for a full fresh solve.
The output argument names a new workspace. Original inputs stay read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from workspace import close_window, isolated_home, open_window, prepare_video, wait_for


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture(window, destination):
    window.repaint()
    result = window.grab()
    assert not result.isNull() and result.save(str(destination))


def prepare(app, window, options):
    from fit_options import AUTO_TRAIN, WARPSPEED, auto_train

    panel = window.setup
    if options.video:
        prepare_video(app, window, options.input, options.views, None)
    else:
        window.prepare_source([options.input], reuse=True)
        wait_for(
            app,
            window,
            lambda: not window.probing and panel.source is not None,
            "read saved cameras",
            90,
        )
    profile = AUTO_TRAIN if options.mode == "auto" else options.mode.title()
    assert panel.profile.findText(profile) >= 0
    panel.profile.setCurrentText(profile)
    if not getattr(options, "defaults", False):
        panel.autoSplat.setChecked(getattr(options, "auto_splat", False))
    else:
        assert panel.autoSplat.isChecked() and panel.recovery.currentData() == "bounded"
    selected = getattr(options, "recovery", None)
    if selected is not None:
        assert panel.autoSplat.isChecked()
        panel.recovery.setCurrentIndex(panel.recovery.findData(selected))
    layout = getattr(options, "spatial", None)
    if layout is not None:
        assert panel.autoSplat.isChecked()
        panel.spatial.setCurrentIndex(panel.spatial.findData(layout))
    protection = getattr(options, "protection", None)
    if protection is not None:
        assert panel.autoSplat.isChecked()
        panel.protectSurfaces.setChecked(protection)
    if getattr(options, "cap", None) is not None:
        panel.cap.lineEdit().setText(str(options.cap))
        assert panel.cap.hasAcceptableInput()
        panel.cap.interpretText()
        assert panel.cap.value() == options.cap
    if options.steps is not None:
        panel.steps.lineEdit().setText(str(options.steps))
        panel.steps.interpretText()
    if options.interval is not None:
        panel.saveMode.setCurrentIndex(panel.saveMode.findData(False))
        panel.interval.setValue(options.interval)
        panel.keep.setChecked(options.keep)
    app.processEvents()
    job = panel.job()
    assert job["trainer"] == WARPSPEED and job["profile"] == profile
    assert bool(job.get("auto_splat")) == (
        getattr(options, "defaults", False) or getattr(options, "auto_splat", False)
    )
    assert job.get("surface_recovery", "off") == (
        (selected or "bounded") if job.get("auto_splat") else "off"
    )
    assert (job["kind"] == "reuse") == (not options.video)
    if layout is not None:
        assert job["spatial_mode"] == layout
    if protection is not None:
        assert job["protect_surfaces"] == (protection and job["steps"] >= 4000)
    assert job["final_only"] == (options.interval is None)
    assert auto_train(job) == (options.mode == "auto")
    if options.steps is not None:
        assert job["steps"] == options.steps
    if options.interval is not None:
        assert job["interval"] == options.interval
    return job


def run(app, window, job, options, home):
    """Time from the standard Generate handler through loading the final scene."""
    from studio_config import json_write

    json_write(home / "spec.json", job)
    capture(window, home / "settings.png")
    terminal = []
    window.taskDone.connect(terminal.append)
    requested = options.finish_at or options.cancel_at
    state = {"last_step": 0, "measurements": 0, "checkpoints": []}

    def observe(event):
        if event["event"] == "progress" and event.get("trainer") == "warpspeed":
            state["last_step"] = event["value"]
            state["measurements"] += int("assessment" in event)
        elif event["event"] == "checkpoint":
            state["checkpoints"].append(event["value"])

    started = time.perf_counter()
    window.generate()
    folder = window._job_folder
    assert window.generation is not None and folder.is_dir()
    window.generation.event.connect(observe)
    print("Running", job["profile"], job["steps"], folder, flush=True)
    if requested:
        wait_for(
            app,
            window,
            lambda: (
                window.generation is None
                or (state["last_step"] >= requested and window.activity.finish.isEnabled())
            ),
            "wait for manual action",
            options.timeout,
        )
        assert window.generation is not None
        capture(window, home / "before_action.png")
        if options.finish_at:
            window.finish_early()
        else:
            window.cancel_job(confirmed=True)
    if options.capture_check:
        wait_for(
            app,
            window,
            lambda: window.generation is None or state["measurements"] >= 1,
            "first check",
            options.timeout,
        )
        assert window.generation is not None
        capture(window, home / "checking.png")
    wait_for(app, window, lambda: window.generation is None, "end of run", options.timeout)
    app.processEvents()
    if not options.cancel_at:
        assert window.scene.path == folder / "project.warp" and window.canvas.isValid()
        assert not window.canvas.grabFramebuffer().isNull()
    elapsed = time.perf_counter() - started
    capture(window, home / "result.png")
    assert len(terminal) == 1
    return folder, elapsed, terminal[0], state


def validate(folder, job, terminal, state, options):
    """Do not accept a missing checkpoint, even for a valid early stop."""
    from auto_train import REASONS, Monitor
    from fit_options import auto_train
    from splat_io import is_complete_ply
    from studio_config import VERSION, json_read

    info = json_read(folder / "project.warp")
    expected = "cancelled" if options.cancel_at else "complete"
    assert terminal["event"] == info["status"] == expected
    assert info["automatic"] == auto_train(job)
    assert info["auto_splat"] == job.get("auto_splat", False)
    assert info["training_mode"] == job["profile"]
    assert info["version"] == VERSION and info["requested"] == job["steps"]
    files = list((folder / "models").glob("step_*.ply"))
    assert all(is_complete_ply(path) for path in files)
    if options.cancel_at:
        assert all(int(f.stem.split("_")[-1]) < job["steps"] for f in files)
        return dict(status=expected, saved=len(files))
    step = info["step"]
    assert step == terminal["step"] <= job["steps"]
    reason = info["stop_reason"]
    assert reason in REASONS and terminal["stop_reason"] == reason
    if options.finish_at:
        assert reason == "manual" and info["early"] and options.finish_at <= step < job["steps"]
    elif auto_train(job):
        assert not info["early"]
        assert reason == ("plateau" if step < job["steps"] else "limit")
    else:
        assert reason == "steps" and step == job["steps"] and not info["early"]
    expected = (
        [step] if job["final_only"] else [*range(job["interval"], step, job["interval"]), step]
    )
    assert expected == state["checkpoints"], (expected, state)
    keep = expected if options.keep else expected[-2:]
    assert sorted(int(f.stem.split("_")[-1]) for f in files) == keep
    assert folder / info["model"] in files
    assert info["color_pass"] == (step >= 4000)
    if info["color_pass"]:
        assert info["color_views"] == info["views"]
    stats = json_read(folder / "logs/warpspeed-stats.json")
    assert stats["completed_steps"] == step and stats["stop_reason"] == reason
    assert stats["spatial_training"] == info["spatial_training"]
    route = info["spatial_training"]
    assert route["mode"] == job.get("spatial_mode", "off")
    assert route["tiled"] == bool(stats["settings"].get("spatial"))
    if route["mode"] == "force":
        assert route["tiled"]
    if route["mode"] == "off":
        assert not route["tiled"]
    assert (
        info["protect_surfaces"] == stats["protect_surfaces"] == job.get("protect_surfaces", False)
    )
    if info["protect_surfaces"]:
        from fit_options import validate_surface_finish

        last = stats["checkpoints"][-1]
        assert last["surface_finish"] == info["surface_finish"]
        validate_surface_finish(last["surface_finish"], step, last["learned"])
    else:
        assert "surface_finish" not in info
    assert stats["checkpoint_count"] == len(expected)
    assert stats["checkpoints"][-1]["allocation"] == info["allocation"]
    assert stats["auto_splat"] == info["auto_splat"]
    assert (
        stats["surface_recovery"] == info["surface_recovery"] == job.get("surface_recovery", "off")
    )
    if info["surface_recovery"] != "off":
        surface = info["allocation"]["surface"]
        assert surface["mode"] == info["surface_recovery"]
        if surface["removed"]:
            assert surface["updates"] == step - surface["decision"]
            if surface["mode"] == "original":
                assert surface["depth_weight"] == 0.48
    assert info["splats"] <= info["allocation"]["reserved"] <= job["cap"]
    assert [row["step"] for row in stats["checkpoints"]] == expected[-256:]
    assert stats["cap"] == job["cap"] and stats["automatic"] == auto_train(job)
    if not options.video:
        assert info["reused_cameras"] and not (folder / "logs/solve.log").exists()
        original = options.input.parent / json_read(options.input)["dataset"]
        current = folder / info["dataset"]
        for name in ("images.json", "seed.npz", "matches/tracks.npz", "cameras.npz"):
            assert digest(original.parent / name) == digest(current.parent / name), name
        assert json_read(original.parent / "verified.json") == json_read(
            current.parent / "verified.json"
        )
    check_file = folder / "logs/auto-train.jsonl"
    monitor = Monitor(info["views"], job["steps"])
    if not auto_train(job):
        assert stats["monitoring_seconds"] == 0 and not check_file.exists()
    elif monitor.enabled and not options.finish_at:
        assert check_file.is_file()
        records = [json.loads(row) for row in check_file.read_text().splitlines()]
        assert state["measurements"] == len(records) and stats["monitoring_seconds"] > 0
        assert info["last_check"] == stats["last_check"]
        if reason == "plateau":
            assert records[-1]["stop"] and records[-1]["step"] == step >= monitor.minimum
        else:
            assert not records[-1]["stop"]
    return dict(
        status="complete",
        mode=job["profile"],
        reason=reason,
        steps=step,
        ceiling=job["steps"],
        views=info["views"],
        count=info["splats"],
        saved_steps=keep,
        ply_sha=digest(folder / info["model"]),
        probe_s=stats["monitoring_seconds"],
        peak_pool_mib=stats["peak_pool_mib"],
        checks=state["measurements"],
        fit_s=info["fit_seconds"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--mode", choices=["auto", "custom", "balanced", "fast", "preview"], default="auto"
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--auto-splat", action="store_true")
    parser.add_argument("--cap", type=int, help="Use Custom or Auto Train for a non-preset limit.")
    parser.add_argument("--interval", type=int)
    parser.add_argument("--defaults", action="store_true")
    parser.add_argument("--recovery", choices=("off", "bounded", "original"))
    parser.add_argument("--spatial", choices=["auto", "force", "off"])
    parser.add_argument("--protection", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--capture-check", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--views", type=int, default=240)
    parser.add_argument("--timeout", type=int, default=1800)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--finish-at", type=int)
    choice.add_argument("--cancel-at", type=int)
    options = parser.parse_args()
    options.input = options.input.resolve(strict=True)
    start = digest(options.input)
    home = isolated_home(options.output)
    from studio_config import ROOT, VERSION, json_write

    app, window = open_window()
    try:
        job = prepare(app, window, options)
        folder, seconds, terminal, state = run(app, window, job, options, home)
        result = validate(folder, job, terminal, state, options)
        assert digest(options.input) == start
        result.update(
            version=VERSION,
            runtime=str(ROOT),
            project=str(folder / "project.warp"),
            wall_s=seconds,
            input_sha=start,
            verified=True,
        )
        if not options.cancel_at:
            assert result["count"] == window.scene.cloud.count
            assert window.inspector.modelInfo.text()
            result["ui_summary"] = window.inspector.modelInfo.text()
            assert ("Auto Splat" in result["ui_summary"]) == bool(job.get("auto_splat"))
            assert "Spatial tiles" in result["ui_summary"]
            assert ("Surface check" in result["ui_summary"]) == bool(job.get("protect_surfaces"))
            if job["profile"] == "Auto Train":
                assert "Auto Train" in result["ui_summary"]
        json_write(home / "receipt.json", result)
        print(
            "Verified",
            result.get("reason", result["status"]),
            result.get("steps"),
            round(seconds, 3),
            flush=True,
        )
    finally:
        close_window(app, window)


if __name__ == "__main__":
    main()
