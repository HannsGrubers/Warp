"""Programmatic guard against surface erosion, run only by --check.
All inputs for this diagnostic are generated locally from geometry.
"""

import numpy as np

from continuity import evidence
from scene import load_scene


def synthetic_geometry(path, extra=False):
    """Create a test surface with a genuine opening, optionally adding detached foreground scatter."""
    # RGB is an identity tag. Red tracks unwanted scatter, green the
    # foreground material and blue the distant wall behind a real opening.
    fmt = np.dtype([("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)])
    shapes = []

    def patch(x, y, z, radius, rgba):
        xx, yy = np.meshgrid(x, y)
        records = np.empty(xx.size, dtype=fmt)
        records["p"] = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, z)))
        records["s"] = radius
        records["c"] = rgba
        records["q"] = (255, 128, 128, 128)
        shapes.append(records)

    patch(
        np.arange(-4.0, 4.0, 0.046),
        np.arange(-2.8, 2.8, 0.046),
        4.2,
        (0.045, 0.045, 0.003),
        (0, 0, 255, 190),
    )
    for shift in (-0.78, 0.78):
        patch(
            np.arange(-0.405, 0.46, 0.135) + shift,
            np.arange(-0.7, 0.73, 0.135),
            2.2,
            (0.134, 0.13, 0.003),
            (0, 255, 0, 204),
        )
    patch([0.0], np.arange(-0.8, 0.8, 0.055), 1.8, (0.014, 0.16, 0.006), (0, 255, 0, 175))
    if extra:
        patch([-0.19], [0.04], 0.81, (0.24, 0.19, 0.022), (255, 0, 0, 99))
        patch([0.34], [-0.13], 1.06, (0.37, 0.25, 0.018), (255, 0, 0, 83))
    np.concatenate(shapes).tofile(path)


def verify_surface_protection(window, folder):
    """Check haze attenuation, intact material, the opening and an exact reset on generated data."""
    size = (480, 320)

    def pair(injected):
        """Render one generated scene twice with identical pose, lens and lighting settings."""
        path = folder / ("scatter.splat" if injected else "panel.splat")
        synthetic_geometry(path, injected)
        scene = load_scene(path)
        scene.continuity = evidence(scene.cloud)
        window.display_scene(scene)
        navigation = window.canvas.nav
        navigation.R = np.eye(3)
        navigation.target = np.array([0.0, 0.0, 2.2])
        navigation.distance = 2.2
        navigation.offset[:] = 0.0
        navigation.pixel_aspect = 1.0
        navigation.fovy = 50.0
        style = window.canvas.style
        style.background = (0.0, 0.0, 0.0)
        style.protect = False

        def snap(value):
            style.clarity = value
            picture = window.canvas.snapshot(size)
            return (
                np.frombuffer(picture.constBits(), dtype=np.uint8)
                .reshape(size[1], size[0], 4)[:, :, :3]
                .copy()
                .astype("f4")
                / 255.0
            )

        raw = snap(0.0)
        active = snap(0.85)
        if not np.array_equal(raw, snap(0.0)):
            raise RuntimeError("Turning Clear view off did not restore the original.")
        return raw, active

    good, untouched = pair(False)
    fog, cleaned = pair(True)
    solid = good[:, :, 1] > 0.90
    gap = good[:, :, 2] > 0.98
    if min(int(solid.sum()), int(gap.sum())) < 1000:
        raise RuntimeError("Invalid surface test geometry.")
    changed = float(np.mean(np.abs(good - untouched)))
    leak = float(np.mean(np.maximum(0.0, cleaned[:, :, 2] - fog[:, :, 2])[solid]))
    fill = float(np.mean(np.maximum(0.0, cleaned[:, :, 1] - fog[:, :, 1])[gap]))
    haze = float(np.mean(fog[:, :, 0]))
    left = float(np.mean(cleaned[:, :, 0]))
    if changed > 0.005 or leak > 0.005 or fill > 0.005 or haze < 0.04 or left > 0.65 * haze:
        raise RuntimeError(
            f"Surface protection check failed. Change {changed:.5f}, rear {leak:.5f}, gap {fill:.5f}, haze {haze:.4f} to {left:.4f}."
        )
    return dict(
        result="pass",
        solid_pixels=int(solid.sum()),
        gap_pixels=int(gap.sum()),
        clean_change=changed,
        rear_increase=leak,
        gap_fill=fill,
        injected=haze,
        residual=left,
        reset_exact=True,
    )
