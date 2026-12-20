"""A silent --check verifies this installation. Only the app's own widgets are rendered."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PySide6.QtCore import QTimer

from scene import load_scene
from splat_io import export_cloud, read_cloud
from studio_config import BASE, BRUSH, COLMAP, PYTHON, ROOT, VERSION, json_write


def verify(app, window):
    """Check each isolated worker first, then schedule render and I/O checks on the Qt thread."""
    diagnostics = BASE / "Diagnostics"
    diagnostics.mkdir(exist_ok=True, parents=True)
    info = dict(version=VERSION, root=str(ROOT), gpu=window.canvas.device_name)
    assert window.canvas.isValid() and not window.canvas.broken and window.canvas._frame > 0
    for key, command in [
        ("warpspeed", [PYTHON, "-B", "-c", "from warpspeed.device import smoke; print(smoke())"]),
        ("brush", [BRUSH, "--version"]),
        ("features", [COLMAP, "-h"]),
        (
            "worker",
            [
                PYTHON,
                "-B",
                "-c",
                "import av,cv2,numpy,scipy,threadpoolctl,moderngl; from engine.build import ensure; import warp_align.pipeline; print(ensure().name)",
            ],
        ),
    ]:
        env = dict(__import__("os").environ)
        env.pop("QT_PLUGIN_PATH", None)
        env["PYTHONIOENCODING"] = "utf-8"
        process = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            check=True,
            timeout=90,
            creationflags=subprocess.CREATE_NO_WINDOW,
            env=env,
        )
        info[key] = (
            (process.stdout + process.stderr).decode("utf8", errors="replace").splitlines()[0]
        )

    def check():
        """Exercise viewport motion, a PLY round trip and the surface-protection test scene."""
        assert not window.errors and not window.canvas.broken
        assert window.grab().save(str(diagnostics / "workspace.png"))
        with tempfile.TemporaryDirectory(dir=diagnostics) as temp:
            scratch = Path(temp)
            if not window.scene:
                row = np.dtype([("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)])
                v = np.zeros(4, dtype=row)
                v["p"] = [[0, 0, 0], [1, 0, 0], [0.0, 0.8, 0.4], [-0.3, -0.4, 0]]
                v["s"] = 0.18
                v["c"] = [
                    [250, 95, 40, 255],
                    [255, 190, 90, 235],
                    [100, 200, 255, 255],
                    [95, 255, 215, 240],
                ]
                v["q"] = [255, 128, 128, 128]
                v.tofile(scratch / "check.splat")
                window.display_scene(load_scene(scratch / "check.splat"))
            scene = window.scene
            info["splats"] = scene.cloud.count
            info["cameras"] = len(scene.cameras) if scene.cameras else 0
            info["degree"] = scene.cloud.degree
            start = window.canvas.snapshot((768, 512))
            window.canvas.nav.orbit(0.17, 0.09)
            changed = window.canvas.snapshot((768, 512))
            assert start != changed and not start.isNull()
            path = export_cloud(scene.cloud, scratch / "test.ply")
            assert np.array_equal(read_cloud(path).centers, scene.cloud.centers)
            info["render"] = info["export"] = "passed"
            from surface_check import verify_surface_protection

            info["surface_protection"] = verify_surface_protection(window, scratch)
        info["result"] = "pass"
        json_write(diagnostics / "check.json", info)
        window.close()
        app.exit(0)

    QTimer.singleShot(1200, check)
