# How Warpspeed trains a splat

Start in [Learner.update](../app/warpspeed/strategy.py). It fits one camera, checks whether the model can grow, then checks whether a faint splat can give its slot to a more useful one. Those three calls are the outline of training.

Suppose a camera sees the edge of a metal drawer. The first render puts its highlight five pixels too far left. A brighter splat might reduce the error for that camera. A small position change might also reduce it. The next camera sees the edge from another angle and supplies a different correction. The same 3D splats carry those changes from step to step. A measured edge with consistent depth also provides evidence about where a splat can plausibly move.

## Follow one update

| Order | Open | Look for |
| --- | --- | --- |
| 1 | [train_warpspeed.py](../app/train_warpspeed.py) | `run` reads the job, checks input order and GPU headroom, and iterates over camera indices. |
| 2 | [train.py](../app/warpspeed/train.py) | `create` prepares the scene once. `camera_order` shuffles one complete pass at a time with a seeded generator. |
| 3 | [strategy.py](../app/warpspeed/strategy.py) | `Learner` sets the production weights, cap, schedule and publication policy. |
| 4 | [engine.py](../app/warpspeed/engine.py) | `Model.step` calls `forward`, `objective`, `accumulate` and the CUDA optimizer in that order. |
| 5 | [kernels.cu](../app/warpspeed/kernels.cu) | `project`, `emit`, `ranges` and `forward` turn the current 3D scene into pixels. |
| 6 | [objective.cu](../app/warpspeed/objective.cu) and [scales.py](../app/warpspeed/scales.py) | Compute how the image should change using color, local structure and depth evidence. |
| 7 | [backward.cu](../app/warpspeed/backward.cu) | Work out how much each visible Gaussian contributed to those errors. |
| 8 | [optimizer.cu](../app/warpspeed/optimizer.cu) | Update positions, widths, rotations, opacity and directional colors. Record evidence for splitting. |

The captured camera poses and intrinsics stay fixed during this loop. One update uses one photograph. For 500 views, 6,000 updates cover 12 full shuffles. The splat cap is independent of the step count.

## Where the time goes

1. [Reconstruction](../app/worker.py) overlaps loading CUDA with camera work when possible. The trainer can compile the bundled sources before the project passes verification. It cannot read the dataset until the parent sends its verification message. The kernel module is shared by the full-size renderer, half-size loss and final color fit. The local disk cache remains an optimization for later jobs.
2. [Session setup](../app/warpspeed/train.py) builds surface evidence on a CPU thread while a bounded queue decodes the photographs. The main thread preserves camera order when it loads them. A large photo bank can stay in host memory with a four-slot upload cache. In the timing log, `geometry_and_images_wall` is the elapsed time for both concurrent tasks. Adding the two component times would double-count the overlap.
3. For a dense screen patch, each 32-thread GPU group sums twelve derivatives. In [accumulateDense](../app/warpspeed/backward.cu), the first exchange leaves six derivatives per half of the group. The next exchange leaves three per quarter. The remaining additions stay inside the eight-thread quarters. This uses 18 shuffle instructions per thread instead of 60, with the same reduction tree. A single hit writes directly. Two or more lanes combine their derivatives before writing.
4. After the final scheduled split, [spatial_order](../app/warpspeed/layout.py) sorts the centers by a Morton key so nearby splats tend to share memory transactions. The permutation moves each splat's shape, all 48 color coefficients, both sets of optimizer moments, guide, statistics and original landmark ID together. It neither moves the centers in space nor changes which camera is selected. Subsequent views rebuild all temporary projections. For sparse scenes Warp also groups the physical rows between decisions. It reverses each temporary permutation before allocating, removing or reusing rows. See [spatial training](Spatial-training.md) for the ordering rules.

## What the 3D solve contributes

[Evidence construction](../app/warpspeed/evidence.py) begins with `seed.npz`, `matches/tracks.npz` and `cameras.npz`. The seed stores one candidate point per feature track. Its observation mask identifies the image measurements that survived triangulation. The camera points, centers and observations must use the same coordinate convention described in [Project format](Project-format.md).

1. **Shape.** `surface` queries the 16 nearest rows, including the point itself. The eigenvectors of a weighted matrix of neighbor offsets define local axes. A flat patch has two strong tangent directions and one weak direction. Points along a thin line do not supply the same evidence for a plane.
2. **Size.** The radius depends on neighbor distances and the smallest observed world distance per horizontal pixel, `depth / fx`. Strong planar evidence makes the splat thin along its normal. Rotation is a scalar-first quaternion.
3. **Appearance.** Peak opacity starts at 0.36. The constant spherical harmonic (SH) coefficient reproduces the measured RGB. All other coefficients start at zero. They later let a surface look different from different directions.
4. **Ongoing support.** `_fill_guides` computes confidence from observation count, the spread of viewing directions and root-mean-square reprojection error. A point needs at least four observations, spread above 0.032 and RMS below 1.7 px. Spread is based on distances between unit vectors, measured in chord units.
5. **Camera evidence.** `_depth_grids` keeps individual observations with confidence over 0.10 and error at most 2 px. A cell records inverse depth and confidence. A 3 × 3 neighborhood can add evidence. Disagreeing depths reduce confidence, which matters at silhouettes and openings. An unsupported cell stays zero.

`GUIDANCE_SPLIT_SEED` selects about 20% of the accepted landmark IDs to omit from continuing depth supervision. They still initialize the model, and their photographs still train it. This split does not provide an independent evaluation of poses or rendering quality.

[Bounds](../app/warpspeed/bounds.py) sets a maximum world-space width on measured splats based on the nearest training camera and local radius. The limit is inherited during splits. A small world-space Gaussian near the camera can cover a large part of the screen.

[External COLMAP solves](COLMAP.md) may supply points with two measurements or no tracks. Untracked points use their 3D neighborhood for size and orientation. They never receive invented depth measurements. When no grid cells have trusted evidence, the trainer uses a single zero cell per camera to save device memory.

### Two kinds of background

| Source | How it is created | What happens next |
| --- | --- | --- |
| [Trainable backdrop](../app/warpspeed/background.py) | Every fourth camera renders the seed at quarter dimensions. Image regions with low accumulated opacity contribute colors and directions to a distant shell. | Up to about 8% of the initial landmark count, bounded by free capacity. These rows participate in training. |
| [Estimated extension](../app/warpspeed/completion.py) | `create_layer` combines low-coverage rays from multiple views. It extends only a limited angular distance past the capture boundary when nearby color samples agree. | At most 1% of the total cap. Slots are reserved before growth. These rows are appended at publication, outside the learned prefix. They can be hidden separately in the viewer. |

The extension is an estimate of color outside photographed directions. It carries no new measured geometry. If the initial model leaves too little room, `Learner.__init__` drops the extension.

## Rendering and taking derivatives

`project` rotates the three Gaussian axes into the camera, projects them through the lens and computes an ellipse. The image is divided into 16 × 16 tiles. One splat can cover many tiles. An inclusive scan over per-splat tile counts gives each splat a disjoint range of entries to emit.

Each 64-bit key orders a screen tile by positive depth and then by logical row. IDs can take 21, 22 or 23 bits. Dropping two low depth bits keeps the prior quantization. A large grid with extended identities may also use a checked integer offset from the near plane. [Spatial training and thin surfaces](Spatial-training.md) explains the key layout. The prefix scan uses 64-bit offsets so the total cannot wrap before `Model.project` checks the 36-million-intersection limit. Even a small model can reach the intersection guard with extremely large projections.

Before sorting, `coveredTiles` tests the minimum conic value on each tile's pixel-center rectangle. Small boxes spanning multiple rows and columns can store up to 32 tile choices in a bit mask. The emit pass writes only the selected entries. A full box, a larger box or an uncertain projection uses the original rectangle. Sorting and the exact per-pixel alpha test still determine visibility.

Each group of 32 GPU threads owns an 8 × 4 rectangle of pixel centers inside a 16 × 16 tile. In [candidates](../app/warpspeed/kernels.cu), the threads first check 32 consecutive ellipses in parallel. For an ellipse centered outside the rectangle, the lowest quadratic distance occurs on a facing edge. The code holds one coordinate fixed, minimizes the other and clamps it to the edge. A second edge handles diagonal approaches. The vote becomes a 32-bit mask. Taking the lowest bit first preserves front-to-back order. The numerical margin admits borderline cases, and a poorly conditioned ellipse bypasses this test. Each surviving pixel still has its usual opacity check. The forward, backward and color kernels use this same rule.

Within each tile, the renderer visits splats from front to back. For one pixel, starting with transmittance `T = 1`, it computes

```text
visible_mass = T × alpha_at_pixel
pixel_rgb   += visible_mass × directional_rgb
T           *= 1 − alpha_at_pixel
```

Contributions below 1/255 are skipped. Once transmittance drops below 0.0003, very little of anything behind the current splat can show through. The renderer saves the exclusive stopping position for the backward pass.

**A forward pass owns temporary state.** A second `forward` overwrites the sorted order, coverage cutoffs, projected ellipses and camera parameters. Calling it between the paired forward and backward passes would associate gradients with the wrong image.

### Appearance and depth

- Full size uses a robust RGB difference and a luminance structural similarity term over valid 9 × 9 windows. The production structural mix is 0.36.
- [pyramid.cu](../app/warpspeed/pyramid.cu) averages 2 × 2 groups of the prediction and photo. The half-size structural mix is 0.52. The final RGB derivative uses 55% full size and 45% coarse size. An unmatched border row or column keeps the full-size derivative. This reuses the same projection. [HalfResolutionLoss.compute](../app/warpspeed/scales.py) calculates the smaller gradient first. The native objective reads that buffer before its final write, saving one full-image read and write. Explicit FP32 multiply-add order preserves the older two-pass result.
- The fourth channel holds depth cost where a measured depth is available. Elsewhere it holds the fraction of light transmitted through the entire ray. A negative `surface` requests accumulated opacity for background and progress checks. Only the native image scale supplies the fourth derivative.

For a measured depth `D` and a splat at camera depth `z`, define `r = z / D`. The CUDA function `depthCost` uses the following smooth bands.

```text
smooth(t) = t² (3 − 2t)      with t clamped to [0, 1]
front     = smooth((0.93 − r) × 6.25)
surface   = smooth(1 − 10 × abs(r − 1))
cost      = front − 0.27 × surface
```

Foreground mass well ahead of a measurement incurs a penalty. Mass near the measurement gets a small reward. Behind the band, that measurement provides no further push. The loss scales this channel by 0.48 times the grid confidence. Zero evidence gives zero geometric gradient from that pixel.

### The update

Raising opacity also hides whatever lies behind the splat. `backward` accounts for that change by subtracting the current contribution from the remaining composite. It aggregates derivatives across pixels and tiles. The renderer reduces contributions inside each warp in a fixed order. It adds the resulting partials to 64-bit sums in units of 2⁻³², so changes in work scheduling cannot change the sum. The GPU checks that gradient partials stay in range before a model can be published.

`optimize` converts the screen derivatives into parameter derivatives. It uses Adam with a separate age per splat, advanced only when visible mass reaches 0.002. The step size for the center is bounded by neighborhood spacing, pixel pitch and scene scale. The `lock` term, 0.12 in the preset, pulls a trusted splat back only when it exceeds the allowed displacement. Movement along a supported plane has more freedom than movement away from it.

## When the model changes size

The original schedule uses absolute step numbers. Changing the requested end does not stretch earlier phases. Auto Splat additionally checks that enough time remains to observe a complete pass and train after each exchange.

| Decision | Current behavior |
| --- | --- |
| Learning rates | `anneal = 1 − 0.72 × min(1, (step − 1)/1500)`. Center movement uses its square. |
| Growth | Every 125 updates through step 1,250. The cutoff is 1,290. The next multiple of 125 is already too late. |
| Split budget | At most floor(0.205 × live count) new rows per event, also bounded by free slots and eligible parents. Parents need at least two contributing updates and a positive score. |
| Splitting | Replace the parent with two smaller children along its longest axis. Move their guide centers along the tangent plane. Reset both optimizer histories. |
| Reuse | At the training limit, reset statistics at the next epoch boundary, including the current step if it ends an epoch. Wait `max(view count, 450)` more steps before recycling. No reuse after step 4,300. |
| Reuse selection | [adaptive.py](../app/warpspeed/adaptive.py) pairs weak slots with measured descendants that show high sensitivity. Their peak visibility tests are disjoint. The standard full-cap rule moves up to 5.5% of live rows per event and keeps the count fixed. |

[Ranking kernels](../app/warpspeed/layout.cu) count eligible rows while scoring them. A 64-bit key combines a nonnegative score with the current row index for reproducible tie breaking. The split kernel copies the parent’s original landmark ID to the new slot. A spatial reorder may change equal-score tie order or the accumulation order of floating-point sums. Compare render errors alongside the number of splats when testing a change.

A cap of 600,000 is a ceiling. The fit may legitimately finish below it. See `logs/warpspeed-stats.json` for actual growth, background counts, timing and reuse decisions.

## Auto Splat

**Training → Auto Splat** starts enabled in a new workspace. It is optional and independent of the step controls. The following describes the earlier policy available with Recovery set to Off. Bounded and Original depth add the checks below. [allocation.py](../app/warpspeed/allocation.py) holds the decision rules. [strategy.py](../app/warpspeed/strategy.py) gathers evidence during normal training. No separate test images or camera corrections enter the decisions.

1. **Bound storage.** A perspective fit can grow by up to 8% through its trainable backdrop and then by at most 20.5% in each of ten rounds. Include the export allowance of up to 1% of the user limit. Round up to a multiple of 256 for aligned color planes, bounded by that limit. When the result is smaller, reserve fewer GPU slots and use the smaller figure for the training preflight. Use the logical limit for background construction and the ordinary full-model condition. Panoramas retain the requested allocation because their extra initializers depend on the cap. Before the seed is verified, on-screen estimates can be conservative.
2. **Observe.** The first nine growth rounds are unchanged. At the last opportunity, take a single snapshot of the existing split statistics. The fraction of possible splat updates in the last 125 views estimates how much the views overlap. The fraction of splats whose peak visible mass stayed below 0.15 estimates how many weak rows might be available. Keep the original schedule for models already at the limit or runs without room for observation and recovery.
3. **Adjust growth.** Scale the response linearly from zero at one third overlap to full strength at 60%. Multiply by the faint fraction scaled from zero to 2%, with both factors clamped to one. The final split request ranges from 20.5% at zero strength down to 3.5% at full strength. Every split still needs a positive score and enough contributing observations. No point is removed just for being faint in this short interval.
4. **Measure work.** Begin on the next complete camera pass, including step 1,250 if it ends a pass. Clear older statistics. Observe the smallest whole number of passes covering at least 450 updates. Record the number of tile intersections processed. The first complete window provides a reference. A subsequent window exceeding 115% of that work skips its exchange. This guards against moving too many splats into the foreground. It cannot guarantee a wall time.
5. **Retire redundant rows once.** The first allowed exchange in an adaptive fit below the limit can compact the model. [survivors](../app/warpspeed/retirement.py) excludes the trainable backdrop and the strongest remaining representative of each measured point. Ties stay. Exclude any row with at least 1.8 visible pixel equivalents in its best view. Sort the remaining rows by 70% peak mass plus 30% total mass divided by the square root of contributing updates. A row can contribute little in a single image but matter over many views.
6. **Respect two budgets.** Remove a prefix of that ranking up to 17% of the row count or 0.5% of cumulative visible mass, whichever binds first. Scale both by the overlap response above. Mass is alpha multiplied by the light that reached the splat, summed over pixels and views in the observation window. It measures contribution during that window. It gives no guarantee about later renders. [gather_rows](../app/warpspeed/layout.py) compacts the geometry, SH planes, surface guides, optimizer moments, ancestry and split evidence with the same row mapping. Physical capacity and plane stride stay fixed.
7. **Reassign.** The adaptive branch permits up to six exchanges, each moving at most 6.5% of remaining rows times the response. A source needs peak mass above 3, positive sensitivity and at least three contributing updates. A destination must have peak mass below 3. Exclude the backdrop and protect the strongest representative of every remaining measured family. Clear statistics after each window. End by step 4,300 with at least one complete observation window left to train the replacements.
8. **Split more tightly.** In Auto Splat, both adaptive and ordinary full-cap exchanges protect measured families and use compact pairs. Displace the pair by ±0.59 of the longest standard deviation along that axis. Each child retains 59% of the parent's scale along that axis, 86% on the other axes and 89% of the peak opacity. The children inherit the surface guidance and start with fresh optimizer moments. Initial growth and manual training keep their original split geometry.

### Thin surface protection

When **Protect thin surfaces** is enabled, a checkpoint from step 4,000 also estimates transmission through the first surface in each view. Separate evidence from several cameras can justify a bounded upward opacity correction. The color pass estimates what the strengthened splat would obscure and compensates its coefficients. All changes are made on a detached export. The next training update sees the original model. See [the export check](Spatial-training.md#the-export-check) for acceptance rules, limitations and source links.

### Surface recovery

The two checked modes build on that policy. All checks use training cameras. The learner receives no case names, reference annotations or additional camera solves.

1. [Integrity.check](../app/warpspeed/integrity.py) checks early removals, donor replacements and the proposed late reduction. [The CUDA guard](../app/warpspeed/surface.cu) samples one ray per 2 × 2 cell and ignores masked pixels. A single camera can veto a removal. Each measured screen needs six supported cameras and at least 512 measured rays. Missing depth prevents group removal. A vetoed early row also stays protected during a same-step exchange.
2. [The scheduler](../app/warpspeed/schedule.py) plans a single additional check after growth, even if the fit reached its limit. It requires at least 18 views and a full pass after the decision. Auto Train reserves time against its earliest stop. The observation window may be shorter than one pass for large sets. Unobserved rows then stay. A manual Finish can still interrupt the plan.
3. During this window the renderer records cumulative and peak omission cost in existing split statistics. [The ranking](../app/warpspeed/rank.py) combines them with visible mass and protects one representative of each measured family and the backdrop. [Temporary removal trials](../app/warpspeed/panel.py) compare groups up to half the model across up to 24 cameras. [The decision](../app/warpspeed/decision.py) requires at least 12 usable views and stops at the first failed color, edge or opacity limit.
4. The guard tests the chosen group, restores individual contributors and checks the surviving proposal on 12 to 24 training views disjoint from the first optical screen. The second screen can veto the whole remaining group. The [controller](../app/warpspeed/controller.py) then gathers all surviving state together. A zero decision leaves the training weights unchanged.
5. [Recovery](../app/warpspeed/recovery.py) starts on the next update after a verified late removal. Width updates use 70% of their earlier rate and the constant shrink term uses 60%. Motion, orientation, opacity and the guide pull use 85%. The unmeasured coverage penalty doubles. Color learning and optimizer history stay intact. An optional later exchange passes the same donor checks.
6. **Original depth** keeps the measured-depth weight at 0.48. **Bounded** caps its requested increase at 1.44 total and further limits the added term to `0.8 × 0.012 / (0.27 × mean confidence)`. The per-ray agreement test reduces that increase where a nearer surface conflicts with the guide. Missing confidence keeps the baseline. The number shown in the inspector is the coefficient ceiling during recovery.

On a sparse scan, try Original depth when thin edges soften or move as the viewpoint changes. A lower splat count alone says little about the result. Check silhouettes, dark corners and surfaces that only a few cameras saw. The late stage can keep every proposed row. For the actual per-save decision see [the project fields](Project-format.md).

### Dark surfaces and coverage

Black background can match a dark surface even when the fit is partly transparent. After step 1,500 Auto Splat initially adds a small penalty on pixels without measured depth. Let T be the fraction of light transmitted through the ray. The penalty is `0.5 × 0.012 × max(0, T − 0.20)²`. It vanishes at 80% coverage. A ray with a trusted depth keeps its previous geometric objective. An excluded pixel contributes no gradient or visibility vote.

The fourth channel already has space for T on an unmeasured ray. [objective.cu](../app/warpspeed/objective.cu) computes its derivative once per native pixel. [backward.cu](../app/warpspeed/backward.cu) propagates the derivative through the existing compositing weights. With no guide, each splat contributes zero depth cost, leaving the transmission term in the remaining background. No extra projection or per-pixel buffer is needed.

This term strengthens contributions that are already visible. It cannot invent a surface along a completely empty ray. It can also add opacity where a subject really is translucent. Inspect thin objects, glass and dark corners. Turning Auto Splat off disables this penalty and the fine color fit as well as the adaptive placement changes.

The thresholds are engineering choices. Slot reassignments count operations, so a slot can appear more than once. Check **Inspect → Training result** or `logs/warpspeed-stats.json` for the actual behavior. The learner records decisions at each save. **Auto Train** determines whether to continue taking steps, independently of these decisions.

## Auto Train and exact step counts

The desktop exposes these under **Training → Quality**. [fit_options.py](../app/fit_options.py) validates the same request in the interface, worker and training process. **Custom** takes an integer in the range 1–2,147,483,647. The Qt step control and progress bar set that upper bound. The camera iterator keeps one permutation in memory. Changing the requested length leaves the prefix of that order unchanged.

Only **Auto Train** creates a [Probe](../app/warpspeed/probe.py). It samples up to 24 cameras across the scan. Panorama panels rotate through all six face directions. Every 500 updates, after the optimizer has finished, the probe renders those cameras once. It never inserts a render between a training forward and its paired backward call. The [sample kernel](../app/warpspeed/probe.cu) measures a pixel in each 4 × 4 cell, plus its right and lower neighbors. If any of the three is masked, the sample is excluded. The readback contains block sums. No gradient or split vote is applied. The monitor uses the live training model before export-only color and background changes.

The [decision rule](../app/auto_train.py) compares each camera with itself across adjacent groups of checks. It looks both at the most recent eight checks and over a wider history of up to sixteen checks. Gains are normalized to 2,000 steps. Color and edge deltas use a trimmed mean across cameras, and coverage uses a mean so that small missing areas remain visible. Improvement in any of the three measurements on either time scale can extend the run. The rule continues if a window improves by at least 0.10 dB of PSNR, 0.50% of relative edge error, or 0.10 percentage points of coverage after normalization to 2,000 steps. These thresholds are engineering choices. The rendered and measured pixel colors are restricted to display range. A pixel with opacity below 0.5 counts as low coverage. A view needs at least 64 unmasked samples to have a vote.

A plateau requires three consecutive slow checks and at least three camera passes. The earliest possible stop is 5,000 steps, or the end of those passes rounded up to a 500-step check if later. A sudden weak reading can delay a stop. Auto Train honors Max steps even between checks. If fewer than six usable views remain, it records the shortage and continues to the limit. A ceiling at or below the earliest stop skips the probe entirely. The progress history measures agreement with training photographs, not performance on unseen images.

A fixed run bypasses the monitor. Checkpoint saves, the final step and manual Finish requests are independent of the monitor's cadence. Checkpoints store a model suitable for display and export. A new fit from saved cameras builds a fresh model. See [Project format](Project-format.md) for run metadata.

## GPU checks

Before fitting, Warp verifies the photo order and checks free memory and starting temperature. During fitting it still checks every 500 updates and stops at 84 °C when a reading is available. [telemetry.py](../app/warpspeed/telemetry.py) reads the selected CUDA device's temperature through the Windows driver by PCI address. It loads NVML only from the Windows system directory. If that API is unavailable, the worker falls back to its existing nvidia-smi query. The memory and starting temperature checks remain in place.

## Why a checkpoint can take longer

[The child process](../app/train_warpspeed.py) polls every 25 updates and on the last step. A save synchronizes CUDA before writing the PLY. At **step 4,000 or later**, `Learner.publish` runs a separate color correction with geometry frozen.

[radiance.py](../app/warpspeed/radiance.py) revisits the training cameras with geometry fixed. [radiance.cu](../app/warpspeed/radiance.cu) clips each RGB residual to ±0.32 and computes its mean over valid pixels in an 8 × 8 patch. Only splats with at least three contributing cameras can receive an update. The regularized solve fits the existing 16 coefficients per channel. Higher SH bands receive larger penalties.

With Auto Splat off, the fit uses only the patch mean. The joint update norm is capped at 0.80 and the export applies 85% of it. With Auto Splat on, a patch can contain neighboring pixels that need opposite color changes. Keep both the mean and each pixel's departure from it. Use `1.25 × mean + 3.75 × (pixel − mean)` before accumulating through the existing visibility weights. The fine component gets more weight because projection averages it again across the footprint of a splat. Cap the combined 48-coefficient update at norm 0.92. Both modes use one pass and one solve per splat. No extra color coefficients or view-specific state are stored.

The final visibility pass computes RGB derivatives and visible mass. With **Protect thin surfaces** enabled, it also checks depth agreement, foreground opacity and the variation in the light behind each splat. The [export check](Spatial-training.md#the-export-check) uses those observations to limit both opacity and color changes. It follows the same sorted prefix and masks as the full backward pass. No optimizer runs here. `check_color` validates all 48 coefficients per splat through finite squared norms before publication. Both visibility and validation are compiled with the training kernels, avoiding a first-use array reduction during export.

The export uses a temporary sum. It leaves learned SH coefficients and optimizer state alone, so a preview cannot feed its own correction back into later training. Final only avoids repeated late color passes. A PLY is a viewable result and lacks the optimizer state needed for exact resumption.

## Buffer reference

All floating-point values below are 32-bit on the device. Matrix rows in [data.py](../app/warpspeed/data.py) and the structure sizes in [kernels.cu](../app/warpspeed/kernels.cu) must agree.

| Buffer | Layout |
| --- | --- |
| Gaussian | 0–2 center, 3 opacity logit, 4–6 log standard deviations, 7 age, 8–11 quaternion in `w,x,y,z` order |
| SH | `[48, capacity]`. Plane `3 × basis + channel`. Only columns below `count` are live. |
| SurfaceGuide | 0–2 guide center, 3 reliability, 4–6 normal, 7 planarity, 8 radius, 9 uncertainty, 10 lateral limit, 11 maximum scale |
| Camera | 0–2 center, 3–11 world-to-camera rotation in row order, 12–15 `fx,fy,cx,cy`. `camera_pack` appends near plane and world scale at 16–17. |
| Depth grid | `[view, height // 6, width // 6, 2]`. Inverse depth, confidence. |
| ProjectedSplat | Pixel x/y, depth, peak opacity, three inverse covariance entries, conservative cutoff, RGB, squared cutoff |
| Projected gradients | Twelve signed 64-bit sums per row during accumulation. The optimizer converts back to floats. Fields 0–3 screen x/y, depth and logit derivatives, 4–6 covariance derivatives, 7 split sensitivity, 8–10 RGB derivatives, 11 visible mass |
| Split statistics | Accumulated sensitivity, contributing updates, accumulated mass, peak mass |
| SurfaceVotes | Eleven floats per active row. Weighted gap, depth agreement, conflict, total weight, three view counts, RGB behind the hit and its squared length |
| Color solve | `[186, count]`. Packed lower triangle of a 16 × 16 matrix, 48 right-hand side entries, total weight and observation count |

## When changing this code

Use the source tree’s `qa/test_schedule.py` for timing and cap rules. `qa/probe_trainer.py` captures forward pixels, derivatives, two image scales, splitting and publication on an odd-sized synthetic frame. Run it in separate processes for two revisions and use `qa/compare_probes.py`. For a real scan, compare the same model from fixed cameras to separate a viewer change from training differences. [Architecture](Architecture.md) shows the paths into both systems.
