# The viewer and Clear view

Use the viewer to answer two separate questions. How does the model look from this camera? Which Gaussians would remain if I exported a selection? They use different code paths.

| Control | Viewport | PNG | PLY or compact splat |
| --- | --- | --- | --- |
| Clear view and amber correction highlight | Yes, in Gaussian mode | Yes | No |
| Exposure, directional color, radius and background grid | Yes | Yes | No |
| Camera outlines, axis widget, captions and crop wireframe | Yes | No | No |
| Crop bounds, minimum opacity and Surface filter | Yes | Yes | Only with **Apply active 3D filters** |
| Hide estimated background | Yes, when layer metadata is available | Yes | Only with **Apply active 3D filters** |
| Highlight estimated background | Teal overlay | Yes | No |

## From a saved model to a frame

1. [splat_io.read_cloud](../app/splat_io.py) loads a Gaussian PLY, plain point PLY or compact splat. The CPU `Cloud` stores centers, log widths, rotation quaternions, opacity logits and appearance coefficients.
2. [scene.load_scene](../app/scene.py) adds cameras and project metadata when available. It prepares a **viewer-specific** 12-float row containing center, linear opacity, quaternion, three variances and the optional surface score. The [training layout](Warpspeed.md) is different even though it also has 12 floats.
3. [Canvas.paintGL](../app/viewport.py) draws through the current Qt OpenGL context. Interaction can temporarily lower the render resolution. `Canvas.snapshot` draws at full target size in a separate framebuffer and copies the pixels before releasing it.
4. [Renderer.draw](../app/gpu.py) uploads new scene data, sorts by forward depth, projects ellipses, draws the requested shading mode and composites over the background. The saved model is sufficient for this process. No training runtime or input video is needed to orbit a PLY.

### Camera movement

[Navigation](../app/scene.py) stores an orbit target and a positive distance. The camera center is `target − distance × R[2]`. `R[2]` is the forward direction. `goto` uses the recovered center and rotation, converts focal length to vertical field of view and preserves the principal-point offset and pixel aspect. The selected pivot controls subsequent orbit behavior.

Camera indices start at zero internally. `−1` denotes a free viewpoint. The [timeline](../app/timeline.py) displays one-based camera numbers and plays through retained cameras in order. The thumbnails are independent of the rendered image.

**Keep orbit upright** fixes the axis for horizontal turns. Pitch follows the local horizon and stops at ±89°. The camera carries its starting roll through a drag, so moving away from a tilted photo or a saved view does not introduce a jump. The Roll tool still works. **Level horizon** (`L` with the viewport focused) removes roll while preserving the pivot, eye, viewing direction and lens. Re-enabling the lock also straightens the current view. Turn it off to rotate freely over either pole.

The viewer estimates vertical from the shared direction perpendicular to the cameras' right axes. This works even when a moving camera points down. The median camera top provides the sign and a fallback for narrow sweeps. Panoramas use the physical camera track. A standalone model uses the top of its opening view. These are estimates, so an unusual capture or a loose model can still need manual Roll. Neither the camera track nor the model is rewritten.

### GPU resources

The viewer sorts back to front and uses premultiplied colors with OpenGL blending. The CUDA trainer accumulates front to back so it can stop early. Both need consistent camera axes and Gaussian parameters.

| Shader storage binding | Contents |
| --- | --- |
| 0 | Viewer geometry rows, 48 bytes each |
| 1 | SH coefficients in cloud order, using only the active degree |
| 2 | Projected ellipse records |
| 3 | Depth-sorted source row indices |
| 4 and 5 | Alternating depth-key and index buffers |
| 6 | Histogram and prefix-sum storage |
| 7 | Two floats per splat for Clear view, guide strength and foreground risk |

[keys.comp](../assets/keys.comp) uses the dot product of each center with the camera’s forward vector. Translation shifts every depth by the same constant, so the sort can be reused if the forward vector stays fixed. [radix.comp](../assets/radix.comp) and [prefix.comp](../assets/prefix.comp) perform eight stable four-bit passes with memory barriers between dependent dispatches. [project.comp](../assets/project.comp) handles the camera projection, filtering and shading. [ellipse.vert](../assets/ellipse.vert) expands a projected ellipse and [ellipse.frag](../assets/ellipse.frag) handles ordinary Gaussian coverage.

## Why a wide bright splat might belong to a surface

A broad Gaussian might be a detached foreground veil. It might also be the only material covering part of a wall. Removing it based on size or brightness can make an intact surface look transparent. Clear view therefore uses the current viewing direction, the cloud’s neighborhood structure and depth agreement in the current image.

1. **Estimate support once per scene.** [continuity.evidence](../app/continuity.py) considers spacing, footprint, thin-axis normals, opacity, isolation and locally aligned neighbors. It produces a guide strength and a foreground risk for each splat. `Studio.check_support` obtains these values off the Qt thread. The original view remains available during the check.
2. **Estimate depth for this view.** [guide.frag](../assets/guide.frag) accumulates the first two moments of log depth from plausible guide material. Its stronger weighting helps favor the first supported layer. This special weighting applies only to the depth estimate.
3. **Account for visible contributions.** [transfer.frag](../assets/transfer.frag) calculates the original composite, potential foreground contamination, color near the supported depth and their weighted contributions. All four outputs use the same original source alpha. A broad splat intersecting the supported depth can still supply surface color.
4. **Check the neighborhood.** [consensus.frag](../assets/consensus.frag) estimates confidence from support, depth spread and coverage. Neighboring pixels supply confidence, never replacement color.
5. **Resolve at the same pixel.** [display.frag](../assets/display.frag) transfers color only where that pixel has surface evidence. It leaves accumulated alpha unchanged. The amber overlay visualizes the amount transferred. An opening with no corresponding local surface should stay open.

`clarity_weight` fades this operation around recorded cameras when **Protect recorded views** is active. It considers both displacement and the change in forward direction. Real translucency, thin surfaces and uncertain geometry can still fool the estimate. Press **V** with the viewport focused to compare the unmodified display.

## Geometry selection and export

The [Edit workspace](Editor.md) uses the same camera and projected ellipses. Its GPU mask tracks visible, protected and selected rows. Name and visibility changes travel with the layers. Hiding or removing geometry invalidates older surface scores. Background checks run on the remaining geometry and results from earlier revisions are ignored. Color-only edits keep valid scores. Edit highlights, handles and measurement lines stay out of snapshots.

[Surface estimation](../app/surface.py) is an optional 3D score. It can remove useful distant or delicate geometry. [scene.selection](../app/scene.py) starts with visible rows and optionally filters them by score, opacity, a world-aligned box, estimated background membership and the active selection. The same rule supplies the selection count and exported indices.

[Studio.export_file](../app/window.py) captures the view and filter state before scheduling the write. [exports.write_export](../app/exports.py) checks the destination, stages the file, and publishes the finished result. An unfiltered PLY can be copied exactly if the original file and decoded arrays still match. Compact splats quantize opacity and orientation and store constant color only.

## How to check a viewer edit

[The built-in surface check](../app/surface_check.py) draws a synthetic solid panel, a real opening and a rear wall. It renders each case with and without injected haze. It checks for color change on a clean surface, leakage from behind, fill inside the opening, suppression of the injected haze and an exact reset. `Warp.exe --check` invokes it.

For a real asset, use `qa/probe_viewer.py` in the source tree with the same project and the same driver on both revisions. It hashes three recorded cameras in five modes and one free orbit. Compare **the same PLY** when checking rendering. Comparing separately trained files measures a combination of training and display differences.
