"""Hash a fixed set of views using an isolated OpenGL context, without opening a window."""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def probe(project: Path, output: Path, source: Path | None) -> None:
    if source:
        sys.path.insert(0, str(source.resolve(strict=True)))

    import moderngl
    import numpy as np

    from continuity import evidence
    from gpu import Renderer, Shading
    from scene import Navigation, load_scene

    scene = load_scene(project)
    assert scene.cameras is not None, "The regression fixture needs recorded cameras"
    scene.continuity = evidence(scene.cloud)
    navigation = Navigation()
    navigation.reset(scene)
    context = moderngl.create_standalone_context(require=430)
    renderer = Renderer(context)
    size = (960, 540)
    canvas = context.simple_framebuffer(size, components=4)
    hashes = {}
    try:
        for view in (0, len(scene.cameras) // 2, len(scene.cameras) - 1):
            navigation.goto(view)
            np.testing.assert_allclose(navigation.C, scene.cameras.centers[view], atol=1e-10)
            for label, settings in [
                ("color", Shading()),
                ("points", Shading(mode=1)),
                ("depth", Shading(mode=2)),
                ("clear", Shading(clarity=0.85)),
                ("highlight", Shading(clarity=0.85, show_correction=True)),
            ]:
                renderer.draw(navigation, settings, canvas, size)
                pixels = canvas.read(components=3, alignment=1)
                assert np.ptp(np.frombuffer(pixels, np.uint8)) > 0
                hashes[f"{view}.{label}"] = hashlib.sha256(pixels).hexdigest()
        navigation.orbit(0.11, -0.03)
        renderer.draw(navigation, Shading(clarity=0.9, protect=True), canvas, size)
        hashes["orbit"] = hashlib.sha256(canvas.read(components=3, alignment=1)).hexdigest()
    finally:
        renderer.release()
        canvas.release()
        context.release()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print("Rendered", len(hashes), "views to hashes in", output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("source", type=Path, nargs="?")
    args = cli.parse_args()
    probe(args.project, args.output, args.source)
