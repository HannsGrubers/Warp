"""Exercise a small training step with no photos or video files.

Run with the extracted runtime Python, or pass a source app directory as a
second argument. Write the same small arrays from two revisions to separate
files and compare with qa/compare_probes.py. Each process imports one version.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def probe(output: Path, source: Path | None) -> None:
    if source:
        sys.path.insert(0, str(source.resolve(strict=True)))
    output.parent.mkdir(exist_ok=True, parents=True)
    os.environ["WARP_HOME"] = str(output.parent.resolve())

    import numpy as np

    from warpspeed import engine, radiance
    from warpspeed.device import cp
    from warpspeed.scales import enable

    print("Testing", engine.__file__, flush=True)
    rng = np.random.default_rng(7481)
    count, capacity = 30, 48
    width, height = 83, 59  # Exercise partial blocks and odd pyramid dimensions.
    camera = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 83, 86, 41.5, 29.5], dtype="f4")
    points = np.zeros((count, 12), dtype="f4")
    points[:, :3] = rng.uniform([-0.8, -0.55, 1.7], [0.8, 0.55, 2.5], (count, 3))
    points[:, 3] = rng.normal(0, 0.35, count)
    points[:, 4:7] = np.log(rng.uniform(0.02, 0.2, (count, 3)))
    points[:, 8:] = rng.normal(size=(count, 4))
    points[:, 8:] /= np.linalg.norm(points[:, 8:], axis=1, keepdims=True)
    # The last two rows test near-plane and screen rejection.
    points[-2, 2] = -1.0
    points[-1, 0] = 50.0
    colors = rng.normal(0, 0.05, (48, count)).astype("f4")
    guide = np.zeros_like(points)
    guide[:, :3] = points[:, :3]
    guide[:, 3] = 0.8
    guide[:, 6] = 1.0
    guide[:, 7:] = [0.7, 0.1, 0.03, 0.2, 0.21]
    depth = cp.full((height // 6, width // 6, 2), 0.5, cp.float32)
    target = cp.asarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))
    model = engine.Model(points, colors, capacity, world=1.0)
    model.training(guide)
    result = {}

    for name in ("native", "dual"):
        if name == "dual":
            enable(model, 0.45, 0.52)
        result[name + "_image"] = model.forward(camera, width, height, 3, depth, 0.27).get()
        gradient = model.objective(target, 0.36, 0.48)
        result[name + "_pixel"] = gradient.get()
        result[name + "_screen"] = model.backward(gradient).get()[:count]
        geometry, harmonics = model.parameters()
        result[name + "_geometry"] = geometry.get()
        result[name + "_color"] = harmonics.get()
        assert np.count_nonzero(result[name + "_geometry"][-2:]) == 0

    # Cross the minimum-observation threshold for a split. Use fixed, distinct
    # cameras so the export-only color solver has multiple directions.
    cameras = np.stack([camera.copy() for _ in range(5)])
    cameras[:, 0] = np.linspace(-0.15, 0.15, len(cameras))
    for view in cameras:
        model.step(view, target, depth, mix=0.36, weight=0.48, surface=0.27, lock=0.12)
    result["before_split"], result["before_split_sh"] = model.cpu()
    assert model.grow(3) == 3
    result["after_split"], result["after_split_sh"] = model.cpu()
    assert result["after_split"].shape == (count + 3, 12)
    delta, info = radiance.correction(model, cameras, cp.stack([target] * len(cameras)))
    assert info["valid"] > 0
    result["export_delta"] = delta.get()
    result["opacity"] = model.forward(camera, width, height, 0, surface=-1).get()[..., 3]
    assert np.allclose(result["native_pixel"][..., 3], result["dual_pixel"][..., 3])
    assert all(np.isfinite(array).all() for array in result.values())
    np.savez(output, **result)
    print("Saved", len(result), "arrays to", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("source", type=Path, nargs="?")
    args = parser.parse_args()
    probe(args.output, args.source)
