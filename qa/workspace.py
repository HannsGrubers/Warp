"""Drive a single Warp window offscreen using its own API and an isolated project folder.

Run with the packaged interpreter. The default path stops after video import.
--open exercises viewing and exports. Only --generate starts a new training job.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path


def isolated_home(folder: Path, source_tree: Path | None = None) -> Path:
    """Select the writable root before importing studio_config or any Qt module."""
    home = folder.resolve()
    home.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        WARP_HOME=str(home),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    if source_tree:
        sys.path.insert(0, str(source_tree.resolve(strict=True)))
    return home


def open_window(size=(1760, 1070)):
    """Render through the normal OpenGL widget, without putting a window on the desktop."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from fit_options import WARPSPEED
    from studio_config import VERSION
    from ui import theme
    from viewport import configure_gl
    from window import Studio

    configure_gl()
    app = QApplication([])
    app.setApplicationName("Warp")
    app.setApplicationVersion(VERSION)
    theme(app)
    window = Studio(diagnostic=True)
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.resize(*size)
    window.show()
    wait_for(app, window, lambda: window.canvas._frame > 0, "OpenGL", 30)
    assert window.canvas.isValid() and not window.canvas.broken
    assert (window.width(), window.height()) == size
    assert window.setup.trainer.currentData() == WARPSPEED
    assert window.setup.saveMode.currentData()
    assert window.setup.profile.currentText() == "Balanced"
    return app, window


def wait_for(app, window, predicate, phase, timeout=60):
    """Pump queued signals while waiting. Turn modal errors into test failures."""
    deadline = time.perf_counter() + timeout
    while True:
        app.processEvents()
        if window.errors:
            raise RuntimeError(f"{phase} failed: {window.errors}")
        if predicate():
            return
        if time.perf_counter() > deadline:
            raise TimeoutError(phase)
        time.sleep(0.005)


def close_window(app, window):
    """Drain the worker and Qt pool even on a failed assertion."""
    if window.generation:
        window.cancel_job(True)
    while window.generation or window.exporting:
        app.processEvents()
        time.sleep(0.05)
    window.close()
    app.processEvents()


def compare_job(job: dict, reference: Path) -> None:
    """Compare the complete request before training. Ignore only saved-run metadata."""
    expected = json.loads(reference.read_text(encoding="utf-8-sig"))
    expected.pop("created", None)
    expected.pop("version", None)
    differences = {
        name: (expected.get(name), job.get(name))
        for name in sorted(expected.keys() | job.keys())
        if name not in expected or name not in job or job[name] != expected[name]
    }
    assert not differences, differences


def prepare_video(app, window, video: Path, views: int, reference: Path | None):
    """Use the shipping controls. Pin the frame count instead of adapting it to motion."""
    from fit_options import BRUSH_ENGINE, WARPSPEED

    panel = window.setup
    window.import_paths([video.resolve(strict=True)])
    wait_for(app, window, lambda: not window.probing and panel.source is not None, "import")
    assert panel.source.poster and not panel.source.poster.isNull()
    assert window.center.currentWidget() is window.poster
    # Round-trip engine selection before setting the measured configuration.
    for trainer in (BRUSH_ENGINE, WARPSPEED):
        panel.trainer.setCurrentIndex(panel.trainer.findData(trainer))
        assert panel.job()["trainer"] == trainer
    panel.frames.setValue(views)
    panel.adaptive.setChecked(False)
    app.processEvents()
    job = panel.job()
    assert job["frames"] == views and job["trainer"] == WARPSPEED
    assert job["profile"] == "Balanced" and job["final_only"]
    if reference:
        compare_job(job, reference)
    return job


def check_exports(app, window, folder: Path):
    """Request the seven export paths of a solved project and read the products back."""
    import numpy as np
    from PySide6.QtGui import QImage

    from splat_io import read_cloud

    folder.mkdir()
    saved = []
    window.saved.connect(saved.append)
    scene = window.scene
    assert scene and scene.cameras
    window.set_tab(1)
    window.canvas.go(len(scene.cameras) // 2)
    window.canvas.nav.orbit(0.09, 0.04)
    window.inspector.add_view("Diagnostic bookmark")
    assert window.views_for(scene)
    if not window.canvas.style.clarity:
        window.toggle_clarity()
    wait_for(app, window, lambda: scene.continuity is not None, "surface evidence")
    window.set_tab(3)
    window.export.apply.setChecked(False)
    reports = {}
    for kind in ("png", "ply", "splat", "csv", "npz", "coverage", "zip"):
        ext = "csv" if kind == "coverage" else kind
        output = folder / f"test-{kind}.{ext}"
        window.export_file(kind, output)
        wait_for(app, window, lambda: not window.exporting, "export " + kind, 120)
        assert saved[-1] == str(output) and output.stat().st_size
        if kind == "png":
            assert not QImage(str(output)).isNull()
        elif kind in ("ply", "splat"):
            cloud = read_cloud(output)
            assert cloud.count == scene.cloud.count
            np.testing.assert_array_equal(cloud.centers, scene.cloud.centers)
            assert cloud.degree == (scene.cloud.degree if kind == "ply" else 0)
        elif kind == "zip":
            with zipfile.ZipFile(output) as archive:
                assert archive.testzip() is None
                expected = {"images/" + name for name in scene.cameras.names}
                expected.update(
                    "sparse/0/" + name for name in ("images.bin", "points3D.bin", "cameras.bin")
                )
                assert set(archive.namelist()) == expected
        else:
            key = {"csv": "camera_csv", "npz": "cameras", "coverage": "coverage_file"}[kind]
            assert output.read_bytes() == scene.asset(key).read_bytes()
        reports[kind] = output.stat().st_size
        print("Export OK", kind, reports[kind], flush=True)
    return reports


def run(args):
    home = isolated_home(args.output, args.app)
    from studio_config import ROOT, VERSION, json_write

    app, window = open_window()
    report = {"version": VERSION, "runtime": str(ROOT)}
    try:
        job = prepare_video(app, window, args.video, args.views, args.reference)
        json_write(home / "request.json", job)
        assert window.grab().save(str(home / "import.png"))
        report["requested_views"] = job["frames"]
        print("Import OK", VERSION, job["profile"], job["frames"], flush=True)
        if args.generate:
            terminals = []
            window.taskDone.connect(terminals.append)
            window.generate()
            assert window.generation
            print("Started", window._job_folder, flush=True)
            wait_for(app, window, lambda: window.generation is None, "training", 1800)
            assert len(terminals) == 1 and terminals[0]["event"] == "complete"
            assert window.scene.path == window._job_folder / "project.warp"
            assert window.scene.info["step"] == job["steps"]
        elif args.open:
            window.open_scene(args.open.resolve(strict=True))
            wait_for(app, window, lambda: not window.loading and window.scene is not None, "open")

        if args.generate or args.open:
            scene = window.scene
            assert window.active_tab == 1
            report.update(
                project=str(scene.path), splats=scene.cloud.count, views=len(scene.cameras)
            )
            assert window.grab().save(str(home / "scene.png"))
            report["exports"] = check_exports(app, window, home / "Exports")
            window.prepare_source([scene.path], reuse=True)
            wait_for(app, window, lambda: not window.probing, "saved cameras")
            request = window.setup.job()
            assert request["mode"] == "reuse" and request["frames"] == report["views"]
            report["retrain_views"] = request["frames"]
        assert not window.errors, window.errors
    finally:
        close_window(app, window)
    report["result"] = "pass"
    json_write(home / "workspace.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="A new, empty workspace to create")
    parser.add_argument("--views", type=int, default=240)
    parser.add_argument("--reference", type=Path, help="Prior job.json to compare before training")
    parser.add_argument("--app", type=Path, help="Optional editable app directory for import tests")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--open", type=Path, help="Exercise a completed project without training")
    mode.add_argument(
        "--generate", action="store_true", help="Run the entire Balanced fit and export"
    )
    args = parser.parse_args()
    if args.generate and args.app:
        parser.error("Run generation with the staged or extracted interpreter and its own app")
    run(args)


if __name__ == "__main__":
    main()
