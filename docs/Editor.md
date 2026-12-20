# Editing a Gaussian splat in Warp

Open a Warp project, Gaussian PLY, compact SPLAT or Warp edit. Choose **Edit** beside Inspect. Everything in this workspace runs on an existing model. You can close the source video and work offline.

## Remove a floating patch

1. Orbit with the middle mouse button until you can see the patch against a contrasting surface. Double-click a solid surface to change the orbit point. Right drag pans and the wheel zooms.
2. Press **B** over the viewport. Paint the patch with the left button. The selected splats turn orange. Keep **X-ray** off initially.
3. Rotate around the selection. **Shift** adds to it and **Ctrl** subtracts. Hold both to keep the intersection. The **Mode** list offers the same choices without holding a key.
4. Press **Ctrl + H** to hide the selection temporarily. Inspect the result from a few angles. If you see a hole, **Ctrl + Z** restores the selection so you can subtract the part that belongs to the surface.
5. Press **Delete** when satisfied. **Restore deleted** recovers all deleted rows in the active layer, even after reopening a saved edit.
6. Press **Ctrl + S** to save the editable scene. Use **Export** to create a PLY for another viewer.

For a fragile surface, select it first and press **H** to lock it. Toggle **Locked** in the highlight row to see the protected splats in blue. **Shift + H** unlocks individual splats on the active layer. A layer lock must be released with the lock beside its name.

## Choose the right selection

| Tool | How to use it |
| --- | --- |
| Rectangle · R | Click to select one Gaussian. Drag to cover an area. |
| Lasso · J | Trace a freehand boundary. Release to close it. |
| Polygon · P | Click corners. Click the first again, double-click or press Enter to close. Backspace removes the last corner. |
| Brush · B | Paint a continuous stroke. Use the bracket keys or Alt + wheel to change its radius. |
| 3D brush · Shift + B | Paint a chain of spheres at the picked depths. Check the far side of thin objects. |
| Color picker · K | Sample base color. Increase Tolerance to accept more colors. Directional highlights and viewport exposure do not affect the sample. |
| Flood · O | Grow across neighboring screen pixels with similar base colors. Features touching in projection may be separate in 3D. |
| Select by value | Choose opacity, largest radius, elongation, camera distance, X/Y/Z or a color channel. Drag a range on the histogram or enter limits, then press **Select range**. |
| 3D selection · X | Place a box or sphere, adjust its handles, then select inside or outside. The guide stays fixed in the scene as you orbit. |

**Front alpha** is the minimum opacity a Gaussian has to contribute at the clicked pixel. The nearest qualifying splat wins. Lower the threshold for faint haze, or raise it to reach a surface behind haze. This is a geometric picking rule. It cannot decide whether a transparent patch belongs to a real object. Clear view's image correction does not change this rule.

**X-ray** (**N**) lets area tools reach through other surfaces. **Centers** selects projected centers, including transparent ones, inside the stroke. **Footprints** finds every rendered ellipse that intersects the stroke at the chosen alpha. Try this for a giant floater whose center lies outside your brush. A single rectangle click always targets one front splat. With X-ray enabled the color picker searches the eligible scene for the sampled color.

**Markers** shows center dots or footprint rings for the selection, including occluded rows with a projected ellipse. The ring follows the Front alpha threshold. Up to 50,000 markers are drawn for readability. The selection itself retains every hit.

**Ctrl + A**, **Ctrl + D** and **I** select all, clear or invert on the active layer. These commands and numeric selections operate on eligible model rows regardless of camera visibility. **Use Inspect filters** takes the subset passing the current crop, opacity, background and surface settings. The focus button beside Invert frames the selection, or the active editable layer when nothing is selected.

## Select a volume in 3D

Press **X** over the viewport, click the cube in the Edit toolbar or open **3D selection**. Pick a box or sphere in the sidebar or the floating toolbar. The shape is a guide. Moving it leaves the model and selection untouched.

1. **Move · T** lets you click a visible surface to place the center. Drag the center to slide parallel to the screen, drag a colored arrow along its axis or hold **Ctrl** and drag vertically to move in depth. Down moves away from you.
2. **Resize · U** shows handles. On a box, drag a colored face square to move one side. Hold **Shift** to resize about the center. Drag a corner to scale all three dimensions together. On a sphere, drag a square on its rim. **Alt + wheel** scales either shape in any volume mode.
3. **Turn · Y** shows rings on the box. Drag a colored ring around a local axis or the outer ring to turn in the view plane. Hold **Shift** for 15° increments. **Zero angles** realigns the box to the world axes. A sphere has no orientation.
4. Enable **Preview** for a cyan tint on visible splats with centers inside the shape. The counts include eligible centers behind other surfaces. On scans over one million rows the count refreshes at release. Middle drag orbits. The **Frame volume** button beside the floating transform controls centers the view and sets the orbit point without moving the shape.
5. With **Mode → Replace**, press **Enter** to select inside or **Shift + Enter** to select outside. The floating buttons do the same. Preview clears and the selected splats turn orange when highlighting is enabled. **I** inverts the current selection. **Esc** during a drag cancels it. Press Esc again or X to exit the tool.

To crop a scene, surround what you want to keep. Select **Outside**, then press **Ctrl + H**. Orbit and check the result before exporting. Undo with **Ctrl + Z** if needed. You can also select **Inside** and enable **Only selected splats** in Export to leave other areas visible while editing.

The box uses full lengths along its rotated axes. The sphere uses a diameter. Center fields use world coordinates. The guide keeps full precision when you drag. **At pivot** resets the orientation and size around the orbit point. **Fit target** encloses the selection, or all editable splats on the active layer if nothing is selected. Neither command moves the model.

A center exactly on the boundary counts as inside. Outside is its complement among visible, unlocked rows in the active layer. The other three modes combine these hits with the previous selection. Hidden, deleted, locked and inactive rows stay untouched. X-ray, current view and the Inspect filters do not limit this world-space test. Check the export filter when saving.

While the volume is active, the transform icons and **T / Y / U** control the guide. Exit first or open **Transform splats** to edit the actual model. Each completed guide drag takes one undo step. Use **Ctrl + S** explicitly to remember guide changes. Like changes to the selection, moving the guide alone does not trigger an unsaved-model prompt. The most recently adjusted shape and its settings reopen in **3D selection**. PLY, SPLAT and PNG omit the guide and tint.

## Layers and adjustments

Use **+** to add a PLY or SPLAT at its stored coordinates. Independently captured scenes may differ in orientation, origin and scale. **Separate** moves the selection into its own layer. **Duplicate** copies it and selects the copy. The layer menu can rename, show one layer, show all layers, merge visible layers or remove a layer. Undo restores the exact previous visibility arrangement after isolation. Locked layers stay visible and exportable. Eye visibility controls both the viewport and geometry exports.

The selection belongs to one active layer. Switching layers clears it. With an empty selection, **transforms and color changes apply to every editable splat in the active layer**, including parts outside the viewport. The scope above each set of controls shows what will change. Hidden, deleted and locked rows are protected. Keep only hides the other editable rows on that layer.

| Control | Effect |
| --- | --- |
| Move · T | Drag a handle along a world axis. Drag elsewhere for a move parallel to the image. |
| Rotate · Y | Drag a ring to rotate around its axis. Drag outside for a turn around the viewing direction. |
| Scale · U | Drag right or up to grow spacing and radii together. Scaling is uniform. |
| Transform | Enter X, Y and Z displacements, rotation in degrees and a scale factor. Choose the target center, orbit point or origin as the pivot. |
| Color & opacity | Change exposure, contrast, saturation, RGB gains and opacity. Splat size changes radii without moving centers. |
| Measure & align · M | In Line mode, pick two points. Set a known length to rescale the target or align the segment to an axis. Plane mode takes three points. Choose +Z to level the side facing you. Enable **Place aligned plane at zero** to move that plane onto the ground grid. |

For a stable plane choose a wide triangle. Measurements use centers of the picked Gaussians and the scene’s arbitrary units. Measurements can be less precise on glass, haze or large splats. Geometry changes leave the original training camera track fixed. A large move can take the subject out of its recorded view. Press **.** to frame the visible model.

Drag handles apply on release. Numeric edits and color sliders preview together. **Apply** or Enter commits the preview, **Cancel** or Esc discards it. Switching tools, changing the selection, leaving Edit or saving also commits a pending preview. Selection colors are suppressed during the preview. Inspect exposure and Clear view remain display settings.

## Keep an editable copy

| Action | What survives |
| --- | --- |
| **Ctrl + S** or **File → Save edit as** | A self-contained `.warpedit` with all splats, applied parameters, layers, hidden and deleted rows, locks, selection, current view, bookmarks and the playback track when present. |
| **Ctrl + E → PLY** | Visible splats from all layers with all available directional color coefficients. Enable **Only selected splats** to save a subset. Enabled 3D filters further narrow the output. |
| **Ctrl + E → .splat** | Same geometry selection in the compact format with base color and lower-precision opacity and rotation. |
| **Ctrl + Shift + P** | The current model view, including Inspect display corrections. The editor's selection colors, markers and tool overlays are excluded. |

The first save asks for a new file. Subsequent saves update that edit. A document stores roughly 239 bytes per splat plus camera data. Eight million rows is the combined limit, including deleted rows and duplicates. Available RAM and GPU memory can impose a lower practical limit. Keep the original project for training inputs, original camera files, camera names and per-image metadata. A Warp edit contains no external training paths.

**Ctrl + Z** undoes and **Ctrl + Shift + Z** or **Ctrl + Y** redoes while the viewport has focus. The undo history is local to the open session. Changing only the selection or active layer does not trigger an unsaved-model warning. Save explicitly to keep that state. Applied transforms and grades are baked into the saved parameters. Removing a layer can be undone while its history is available. After reopening, Restore deleted recovers individually deleted splats, not removed layers.

## Implementation and regression checks

- [Document](../app/edit_model.py) shares untouched arrays between revisions. History keeps up to 80 actions within a 384 MiB allowance for additional unique arrays, retaining the most recent operation even if larger. Visibility and selection are per-row flags combined with layer flags.
- [Volume geometry](../app/edit_volume.py) transforms centers into the box frame in bounded blocks. [Drag constraints](../app/volume_gizmo.py) use the camera at mouse-down and the same projected handles as the [wireframe](../app/volume_draw.py). [Volume controls](../app/volume_tool.py) update only the guide during motion. [Tests](../qa/test_volume.py) cover perspective projection, anchors, limits, sphere silhouettes, locking and file compatibility.
- [Interaction](../app/edit_tools.py) converts pointer gestures to hit tests. [Picking](../app/edit_pick.py) uses the same calibrated projection as the [viewer](Viewer.md). [Front picking](../assets/pick.frag) writes row IDs in the renderer’s existing depth order. [Footprint picking](../assets/overlap.frag) records intersections independently of depth.
- [Transforms](../app/edit_transform.py) rotate Gaussian orientations and apply a change of basis to each directional color band through degree three. The live preview rotates the viewing direction in the opposite direction. Both paths use the same affine color adjustment.
- [Edit files](../app/edit_file.py) have a versioned header, bounded numeric arrays and SHA-256 checksum. [File actions](../app/edit_session.py) check for conflicts and [publish](../app/exports.py) complete files from a temporary location beside the destination.
- [Automated checks](../qa/test_editor.py) cover reversibility, locking, filtering, color and geometry, mixed layer formats, changed destinations, invalid documents and visible-only analysis. For a manual check, open a project, hide a region, orbit and undo. Separate and grade a selection. Save, reopen, compare the row counts and export both visible and selected PLYs. Repeat on a compact SPLAT. No reconstruction run is needed.

The selection and cleanup workflow takes inspiration from PlayCanvas SuperSplat. Warp uses its own native controls, renderer and editable document format.
