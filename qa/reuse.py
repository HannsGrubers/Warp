"""Exercise both trainers and the early-stop paths on copies of a verified dataset.

Supply a Warpspeed-compatible scan and a fresh output directory. This creates
three short GPU jobs, each in its own folder. It never edits the source project.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from workspace import close_window, isolated_home, open_window, wait_for


def run_case(app, window, project, mode):
    """Drive the production job handler and request a stop only after a committed checkpoint."""
    from fit_options import BRUSH_ENGINE, WARPSPEED
    from scene import load_scene
    from splat_io import is_complete_ply
    from studio_config import json_read

    window.prepare_source([project], reuse=True)
    wait_for(app, window, lambda: not window.probing, "reuse")
    panel = window.setup
    brush = mode == "brush"
    engine = BRUSH_ENGINE if brush else WARPSPEED
    panel.trainer.setCurrentIndex(panel.trainer.findData(engine))
    panel.saveMode.setCurrentIndex(1)
    panel.keep.setChecked(False)
    panel.steps.setValue(100 if brush else 2500)
    panel.interval.setValue(50 if brush else 500)
    panel.title.setText(mode)
    job = panel.job()
    assert job["mode"] == "reuse" and not job["final_only"] and job["trainer"] == engine

    terminal = []
    on_terminal = terminal.append
    window.taskDone.connect(on_terminal)
    window.generate()
    folder = window._job_folder
    assert window.generation and folder
    print("Started", mode, folder, flush=True)
    if not brush:
        # Let the early-finish test reach the third preview so retention is exercised.
        threshold = 500 if mode == "cancel" else 1500
        wait_for(
            app,
            window,
            lambda: (
                window.generation is None
                or (window.scene is not None and window.scene.info["step"] >= threshold)
            ),
            "preview",
            300,
        )
        assert window.generation is not None
        if mode == "cancel":
            window.cancel_job(confirmed=True)
        else:
            assert window.activity.finish.isEnabled()
            window.finish_early()

    wait_for(app, window, lambda: window.generation is None, mode, 300)
    window.taskDone.disconnect(on_terminal)
    assert len(terminal) == 1
    expected = "cancelled" if mode == "cancel" else "complete"
    info = json_read(folder / "project.warp")
    assert terminal[0]["event"] == info["status"] == expected
    assert info["trainer"] == engine and info["reused_cameras"]
    assert info["views"] == job["frames"]
    if brush:
        assert info["step"] == job["steps"]
    else:
        assert threshold <= info["step"] < job["steps"]
        if mode == "finish":
            assert info["early"]
    saved = [f for f in (folder / "models").glob("*.ply") if is_complete_ply(f)]
    assert folder / info["model"] in saved
    if mode != "cancel":
        assert len(saved) == 2
    scene = load_scene(folder / "project.warp")
    assert scene.cloud.count > 0 and len(scene.cameras) == job["frames"]
    return {
        "trainer": engine,
        "mode": mode,
        "views": info["views"],
        "status": info["status"],
        "step": info["step"],
        "splats": scene.cloud.count,
        "complete_files": len(saved),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    project = args.project.resolve(strict=True)
    original = project.read_bytes()
    home = isolated_home(args.output)
    from studio_config import json_write

    app, window = open_window()
    results = []
    try:
        for mode in ("brush", "cancel", "finish"):
            result = run_case(app, window, project, mode)
            results.append(result)
            print(result, flush=True)
    finally:
        close_window(app, window)
    assert project.read_bytes() == original
    json_write(
        home / "reuse.json", {"result": "pass", "cases": results, "original_preserved": True}
    )


if __name__ == "__main__":
    main()
