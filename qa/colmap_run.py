"""Run the desktop COLMAP path offscreen with the staged or packaged interpreter.

Supply a fresh output folder. No training starts unless --steps is set.
The test compares every supplied camera pose with its saved and displayed pose.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from workspace import check_exports, close_window, isolated_home, open_window, wait_for


def check_poses(model, scene):
    import numpy as np
    from scipy.spatial.transform import Rotation

    from scene import Navigation

    navigation = Navigation()
    navigation.reset(scene)
    positions = []
    angles = []
    ids = set()
    with np.load(scene.asset("cameras"), allow_pickle=False) as saved:
        source = {image.id: image for image in model.images}
        for index, key in enumerate(saved["colmap_image_id"]):
            image = source[int(key)]
            ids.add(int(key))
            assert saved["colmap_camera_id"][index] == image.camera_id
            rotation = Rotation.from_quat(image.quaternion, scalar_first=True).as_matrix()
            center = -rotation.T @ image.translation
            positions.append(np.max(np.abs(saved["C"][index] + saved["world_offset"] - center)))
            angles.append(np.max(np.abs(saved["R"][index] - rotation)))
            navigation.goto(index)
            np.testing.assert_allclose(navigation.C, saved["C"][index], atol=1e-9)
            focal, principal = navigation.lens(*scene.cameras.shape[::-1])
            np.testing.assert_allclose(principal, saved["pp"][index], atol=1e-8)
            np.testing.assert_allclose(focal, [saved["f"][index], saved["fy"][index]], atol=1e-8)
        assert len(ids) == len(scene.cameras) == len(saved["index"])
    assert max(positions) < 1.0e-7 and max(angles) < 1.0e-10
    return dict(
        max_center_difference=float(max(positions)), max_rotation_difference=float(max(angles))
    )


def run(args):
    home = isolated_home(args.output)
    from colmap_import.discovery import inspect_model
    from fit_options import WARPSPEED
    from studio_config import VERSION, json_read, json_write

    app, window = open_window()
    panel = window.setup
    report = {"version": VERSION}
    try:
        assert window.grab().save(str(home / "landing.png"))
        if args.images:
            window.prepare_source([args.model], colmap=True, photo_root=args.images)
        else:
            window.import_paths([args.model])
        wait_for(app, window, lambda: not window.probing, "COLMAP import", 180)
        assert panel.source and panel.source.kind == "colmap" and panel.source.poster
        assert panel.lens.isHidden() and not panel.colmapPhotos.isHidden()
        assert panel.frameRow.isVisible() and panel.sizeRow.isVisible()
        assert not panel.adaptive.isVisible() and not panel.strict.isVisible()
        assert panel.trainer.currentData() == WARPSPEED
        if args.views:
            panel.frames.setValue(args.views)
            assert panel.frames.value() == args.views
        if args.steps:
            panel.steps.setValue(args.steps)
        if args.rebuild:
            panel.rebuildSeed.setChecked(True)
        panel.side.setCurrentIndex(panel.side.findData(args.long_edge))
        panel.cap.setValue(args.cap)
        panel.seedLimit.setValue(args.seed_limit)
        app.processEvents()
        job = panel.job()
        assert job["mode"] == "colmap" and job["side"] == args.long_edge
        assert job["fx"] is None and job["fy"] is None and job["pp"] is None
        report.update(
            selected=job["frames"], available=len(panel.source.paths), rebuild=job["rebuild_seed"]
        )
        assert window.grab().save(str(home / "setup.png"))
        print("Imported", report, flush=True)
        if args.steps:
            assert args.steps == job["steps"]
            terminals = []
            window.taskDone.connect(terminals.append)
            window.generate()
            assert window.generation and window._job_folder.is_dir()
            folder = window._job_folder
            print("Training", folder, flush=True)
            wait_for(app, window, lambda: window.generation is None, "Warpspeed", 1800)
            assert len(terminals) == 1 and terminals[0]["event"] == "complete"
            scene = window.scene
            assert scene.info["step"] == args.steps
            assert len(scene.cameras) == job["frames"]
            assert scene.info["colmap"]["selected"] == job["frames"]
            assert (folder / "scene/verified.json").is_file()
            assert not (folder / "logs/solve.log").exists()
            assert (folder / "scene/observations").exists() == job["rebuild_seed"]
            model = inspect_model(Path(job["sources"][0]), Path(job["sources"][1]))
            assert model.signature == job["colmap_signature"]
            report.update(check_poses(model, scene))
            stats = json_read(folder / "logs/warpspeed-stats.json")
            report.update(
                steps=scene.info["step"],
                splats=scene.cloud.count,
                points=scene.info["points"],
                links=scene.info["links"],
                summary=scene.info["colmap"],
                guided_observations=stats["setup"]["guide_obs"],
                time_s=scene.info["seconds"],
                setup_s=scene.info["setup_seconds"],
            )
            if scene.info["links"] == 0:
                assert stats["setup"]["guide_obs"] == stats["setup"]["active"] == 0
            window.canvas.go(len(scene.cameras) // 2)
            app.processEvents()
            assert window.canvas.snapshot(tuple(scene.cameras.shape[::-1])).save(
                str(home / "recorded.png")
            )
            assert window.grab().save(str(home / "inspection.png"))
            if args.exports:
                report["exports"] = check_exports(app, window, home / "Exports")
            window.prepare_source([scene.path], reuse=True)
            wait_for(app, window, lambda: not window.probing, "retrain setup")
            reuse = panel.job()
            assert reuse["mode"] == "reuse" and reuse["imported_colmap"]
            assert reuse["frames"] == job["frames"]
        assert not window.errors
    finally:
        close_window(app, window)
    report["result"] = "pass"
    json_write(home / "result.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--images", type=Path)
    cli.add_argument("--views", type=int)
    cli.add_argument("--steps", type=int)
    cli.add_argument("--cap", type=int, default=600000)
    cli.add_argument("--seed-limit", type=int, default=0)
    cli.add_argument("--long-edge", type=int, default=960)
    cli.add_argument("--exports", action="store_true")
    cli.add_argument("--rebuild", action="store_true")
    run(cli.parse_args())
