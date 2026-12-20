# Spatial training and thin surfaces

## Pick settings for a scan

Start with **Warpspeed → Balanced**, **Auto Splat**, **Spatial tiles → Automatic**, **Recovery → Bounded** and **Protect thin surfaces**. This keeps the 6,000-step preset and the 600,000-splat limit. Choose **Final only** for the smallest export workload.

For a site with several distinct areas, try **Custom** and a 3,000,000 limit. Check whether the extra detail is useful before moving to 5,500,000. The limit applies to the complete scene, including any estimated background. The optimizer may grow to a lower count, remove redundant rows, or both. Increasing a number does not create new observations.

| Control | Effect |
| --- | --- |
| Automatic | Use spatial grouping if the training cameras can skip enough geometry. Very short or small scans generally use the standard path. |
| Always tile | Force the same visibility calculation through groups. On a close-up where nearly everything is visible this can be slower. |
| Off | Project every Gaussian. The standard limit is two million. |
| Protect thin surfaces | At saves from step 4,000, check for material that is too transparent. Adjust only candidates supported from multiple views. Turn this off for translucent subjects or an unadjusted export. |

A budget over two million requires Auto Splat and either Automatic or Always tile. The trainer supports 12–600 ordinary training images, or up to 3,000 views from a registered COLMAP model or stitched 360° sequence. Use **Import COLMAP solve** for a large registered survey. The importer's separate limit is two million initial points. The photographic resolution limit stays at 1,920 pixels on the long edge.

The whole model must fit in GPU memory. The photo cache can keep decoded RGB in system RAM and stage four pictures at a time on the GPU. Depth guides, masks and all live Gaussians stay on the device. A full 5.5-million-row SH3 PLY is about 1.30 GB. Leave additional space for input images and retained checkpoints. Interim saves also need memory for the optimizer.

## Compare the same scan

1. Open a project and choose **Use saved cameras**. Generate a new fit. Open **Inspect → Training result** to see the route chosen, the busiest camera and how many splats were strengthened.
2. Use the original cameras again, with the same limit, quality and step count. Change just **Protect thin surfaces**. Move to the same camera in each project. Compare at edges and against a contrasting background, then move sideways.
3. To test grouping itself at two million or less, keep protection fixed and compare **Always tile** and **Off**. Fresh camera solves can differ, which is why reusing the same cameras matters.

A saved PLY contains the result of the protection pass. Opening a project never applies the adjustment again. **Clear view** is a separate viewing control. It can hide material and should stay off for a comparison of the saved models. Brush has its own controls.

## How a shared surface works

A camera can see across any number of regions. Each Gaussian has one set of parameters, one optimizer history and a logical row number. A camera updates all the visible rows in one pass. No independently fitted blocks have to be stitched together.

[The index](../app/warpspeed/atlas.py) divides occupied Morton regions into consecutive groups of at most 128 rows. [CUDA bounds](../app/warpspeed/atlas.cu) include each group's extent, scale, projection margin and low-pass footprint. A point centered outside the frame can still cover a pixel. Uncertain groups reach the normal ellipse test. Bounds of groups that may have changed are refreshed before another view. A split or compaction invalidates the affected layout.

GPU storage order can change for locality. When two splats have the same quantized depth, the sort uses logical identity to break the tie. The renderer restores the physical address only after sorting. Before a growth, deletion or donor decision, Warp restores the canonical order, including all Adam moments, split evidence and lineage. A temporary visibility check for a proposed group can index the rows without moving them. The export makes its own copy in logical order. See [layout](../app/warpspeed/layout.py) and [renderer](../app/warpspeed/engine.py).

The rasterizer uses a separate grid of 16 × 16 pixels. A 64-bit key packs a screen tile, depth and 21–23 identity bits. The depth keeps the usual two-bit truncation of positive FP32 values. If the grid and the logical ID together need extra room, subtracting the quantized near plane leaves up to 27 or 28 bits for a depth difference. The smaller interval spans 64 powers of two. The common offset cannot change the order or merge distinct depths. An invalid depth span or a list exceeding 36 million intersections stops the job before sorting.

## Why the result repeats

Screen blocks run independently. Floating-point sums can change slightly when contributions arrive in a different order. Over thousands of updates a small difference can change which splat is split or retained. [The backward calculation](../app/warpspeed/backward.cu) gives each partial sum a common fixed-point scale. An unsigned atomic add accumulates its signed contribution in a 64-bit word. Casting the completed sum back once avoids dependence on arrival order. The depth derivative is weighted by the projected depth before summation and scaled back in [the optimizer](../app/warpspeed/optimizer.cu).

The guard allows at most one partial per warp, eight warps per screen tile, and 16,384 tiles per splat. With 32 fractional bits, each gradient partial must be finite and have absolute value below 16,384. Warp checks failures regularly and again before publishing. The proposal and removal statistics use their own 24-bit fractional scale. The final radiance statistics also accumulate in a fixed order.

Identical saved inputs and the same execution environment can be tested byte for byte. A different GPU, driver, compiler, image order, calibration or selection of training photos may change the result.

## The export check

A foreground surface can lose coverage even when a more distant layer makes the final pixel opaque. During final color fitting Warp measures both the remaining light through the first surface and transmission at the far end of the ray. A measured depth defines the layer where available. Otherwise the first third of accumulated opacity proposes a depth. This estimate can flag a weak spot, but only observations from the training depth grids can confirm it.

For each splat, each camera contributes at most one weighted vote. A candidate must contribute to partly covered material in at least three views and agree with measured depth in at least two. Agreement must outweigh conflict by at least four to one. Very large projected footprints, inferred background points and the separate estimated background layer are excluded. Regions without convincing measurements may remain incomplete.

An accepted adjustment raises the opacity logit by at most 0.32, less than eight percentage points of peak opacity. It never reduces opacity. Increasing opacity can hide other material. Warp estimates the radiance behind the hit and blends a fraction of that color into the revised coefficients. For a single hit, a constant background and an unchanged list of contributors, the compensation preserves the original color before clipping. The background can vary between cameras, especially where a subject meets a bright sky or a dark backdrop.

Warp estimates that variation from the visibility-weighted mean behind each splat in each camera. It limits the change in peak opacity multiplied by the estimated RGB standard deviation to one level on an 8-bit scale. This estimate applies to a single splat. Changes to several overlapping splats can combine, and small appearance changes are still possible. The exported positions, sizes, rotations, count and camera poses are unchanged. The correction never feeds back into training.

See [the visibility and color kernels](../app/warpspeed/radiance.cu), [export buffers](../app/warpspeed/export_surface.py) and the GPU regression tests in the source archive under `qa/test_spatial_gpu.py`.
