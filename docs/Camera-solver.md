# How Warp places the cameras

A camera in a single video has no absolute position or scale. Warp estimates positions that explain where the **same details** land in different photographs. A shift in viewpoint makes nearby details move against far ones. That change in relative direction supplies the depth information. Turning in place can yield many matches and still give a poor depth estimate.

For a camera solution you have already edited elsewhere, use [Import COLMAP solve](COLMAP.md). Its pose-preserving path bypasses the camera estimator described here.

For a custom video or photo import, read [general.reconstruct](../app/solver/general.py) first. Five operations organize the path.

| Function | Decision | Evidence on disk |
| --- | --- | --- |
| `measure` | Which photographs overlap, and which measured pixels refer to the same detail? | `observations/pairs.csv`, `observations/bank.json` |
| `_try_wide` | Does a shared barrel-distortion model explain the video? | `poses/video_lens.json` on success, `poses/wide_lens.json` on rejection |
| `_fixed_lens` | Which cameras can share a coordinate system and explain the observations? | `poses/merge.json`, `poses/support.json`, `poses/health.json` |
| `_check_lens` | Is the fixed model adequate, or does this video qualify for one guarded lens fit? | `poses/video_lens.json` if attempted |
| `_export_training_set` | Which requested images have enough support after removing motion-only frames? | `poses/training_health.json`, `coverage.csv`, `seed.json`, `verified.json` after verification |

The desktop worker starts this path in [Reconstruction._run_solver](../app/worker.py). The [fixed-calibration CLI](../app/solver/solve.py) also accepts ordered photographs with a known focal length.

## 1. Measure before solving

[Video sampling](../app/video_sampling.py) tracks two sets. The requested images are candidates for training. Optional intermediate exposures help the solver cross fast motion. The manifest names both, in presentation order. Byte-identical frames are collapsed. If a helper and a requested frame collide, the requested exposure wins.

[Preview descriptors](../app/solver/warp_align/preview.py) are computed from small images while the full-resolution extractor runs. [schedule.plan](../app/solver/warp_align/schedule.py) always includes the next five frames when available. It ranks additional neighbors 6–17 indices away, possible revisits at 18 or more, and supporting pairs around strong distant matches. A dictionary deduplicates pairs. For 500 images there are 124,750 possible unordered pairs, so choosing where to spend full-resolution matching work matters.

[matching.py](../app/solver/warp_align/matching.py) calls the installed COLMAP feature extractor and descriptor matcher. Warp skips COLMAP's geometric verifier and mapper on this path. [guardian.py](../app/solver/warp_align/guardian.py) checks the feature table before matching and can retry faulty rows in a scratch database. OpenCV then estimates a fundamental matrix per pair with MAGSAC. At least 24 inliers and a 20% inlier fraction are required.

A feature is one detected location in one image. A match connects two locations. A track joins observations that are taken to represent a single scene point. Multiple locations from the same image can make a component ambiguous. [reciprocal.parts](../app/solver/warp_align/reciprocal.py) separates clean multi-view tracks, contested edges and two-image tracks. The fixed-calibration pixel refinement can use extra checked constraints. The seed is built from the unambiguous multi-view bank.

### Video batches

[VideoDetector](../app/solver/warp_align/detection.py) receives a filename and digest only after the ordered writer closes a JPEG. One GPU extractor at a time appends disjoint name lists to a fresh database. While it works, later exposures can be decoded and written. A large enough video with at least 120 primary samples is eligible if the solver would use GPU extraction and there are no provisional motion helpers. A helper can be replaced by a later identical training image, so such captures use the original complete-manifest path.

The supervisor closes the batch stream, verifies the final ordered list, waits for the writer and signals the camera process through a private pipe. The solver also checks every JPEG hash. It requires one unique database name per staged JPEG and an empty match table before adopting the measurements. A failed early extraction can fall back to a fresh complete pass. Loss of the supervisor aborts the handoff. Both paths run the ordinary feature guard before matching.

A feature database assigns its own image IDs. On a busy machine two images can finish in a different order. The frame manifest remains authoritative. For an ordinary video or photo scan with permuted database IDs, including CPU feature extraction, [matching._capture_pairs](../app/solver/warp_align/matching.py) puts the two columns of each feature correspondence in capture order and sorts the reversed rows by the first feature. This restores the sequence used by geometric verification. It preserves the stored database keys for the audit, and never changes the underlying pixel locations or descriptors. Mismatched digests, missing files and prior match records still invalidate the handoff.

For timing, [worker.py](../app/worker.py) records the sequential wall stages in the project. On the batched path, `detecting/batches.json` records intervals relative to detector creation. The `features` entry in `scene/timing.json` then measures the remaining wait and database check. The intervals overlap, so adding their durations would double-count work.

### Intrinsics

[calibration.estimate](../app/solver/warp_align/calibration.py) searches for a shared focal length when requested. For an ideal pair, the essential matrix `Kᵀ F K` has two equal nonzero singular values. The search tests 201 logarithmically spaced focal lengths from 0.32 to 2.4 times the long image dimension. It aggregates disagreement across usable pairs and checks the minimum against alternative focal lengths. Weak consensus leaves the supplied prior in place. See `poses/lens.json`.

Pixels are measured from the top left, with the first pixel center at (0.5, 0.5). A world point `X` is projected by

```text
camera_xyz = R × (X − C)
u = fx × camera_x / camera_z + cx
v = fy × camera_y / camera_z + cy
```

`C` is a world-space center and `R` rotates the world into the camera. Positive camera Z is forward, X is right and Y is down. For an unequal focal pair, some fit stages rescale the vertical error by `fx / fy`. The exported coordinates and the calibration of the training images must agree.

### Strong barrel distortion in video

A bowed horizon can be a clue. Warp uses tracks across the image to measure the effect, so it also works without a visible horizon. This path is limited to video with **Auto from matches** and the default centered principal point. Photo sequences, supplied calibrations, stitched panoramas and imported camera solutions follow their existing paths.

When the first pinhole estimate is rejected and several pairs point to the short end of the focal search, Warp checks for barrel distortion before placing cameras. Otherwise a successful ordinary solve skips this work. A failed placement or geometry check can still trigger the test if there were enough constrained pairs. Each job gets at most one such trial. It starts from the original image measurements, without using an earlier camera path.

1. [wide_lens.propose](../app/solver/warp_align/wide_lens.py) reserves about one fifth of complete feature tracks with a repeatable draw. The rest supply up to 36 pairs with motion and observations at different radii. The first pinhole screen and the original matcher saw all tracks. The reserved tracks stay out of the new coefficient, focal and camera fits.
2. Let `p` be the measured pixel, `c` the center and `h` half the longer side. [Division](../app/solver/warp_align/division.py) uses `r² = |p − c|² / h²` and `straight = c + (p − c) / (1 + k r²)`. A bounded search evaluates at most 19 shared coefficients. Pair residuals include the derivative of the radial term to keep scores in original pixel units. A minimum near zero or on the extreme boundary cannot trigger correction.
3. Warp compares the locked choice with a pinhole on the same reserved measurements. At least 12 pairs, 80% of sampled pairs and 200 distinct reserved tracks must be comparable. At least 70% of compared pairs must improve. The median of the pair medians must fall below both 1.5 px and 65% of its previous value. The median of the pair 85th percentiles must fall below 75% of its previous value. The separate focal estimate must then pass the normal agreement tests on the straightened fit data.
4. The camera solver runs on the fit partition. Before any clipping, Warp tests original-pixel predictions on the reserved tracks and on all tracks. The reserved check needs at least 100 long tracks. Checks also cover the uncropped straight rays, the retained training raster and the requested training cameras without motion helpers. Once cameras pass, all usable tracks can supply seed points.
5. The common output raster keeps at least 80% of the original image area. Independent horizontal and vertical sampling scales preserve a wider field of view. The exported `fx` and `fy` can therefore differ. A dense map checked for out-of-frame coordinates resamples the original JPEGs once. For downstream use, pair `scene/input/images` with `scene/input/sparse/0`. The original images remain in `staged`.

For this path, `poses/video_lens.json` records `model = division`. The coefficient is defined on measured half-image coordinates. It cannot be copied into an OpenCV radial coefficient. `sensor` and `reserved_sensor` report errors on uncropped original pixels, `before_bounds` on straight pixels and `after_bounds` on the retained raster. The separate `prediction_p90` field measures three-view predictions, while `p90` comes from the optimizer. The total recovery duration includes fitting the poses. Use the nonoverlapping stages in `scene/timing.json` when adding up costs.

## 2. Solve overlapping groups

[pipeline.merge](../app/solver/warp_align/pipeline.py) uses a process pool for independent groups. On longer Windows jobs the processes can start importing their code during feature measurements. Only the verified tracks are handed to the fit. The angular fit reuses chord lengths and endpoint rays between each residual and its derivative. [patches.groups](../app/solver/warp_align/patches.py) proposes eight-frame windows, overlapping neighbors and distant returns. [compact.frontload](../app/solver/warp_align/compact.py) schedules all revisit groups and enough other groups to cover cameras repeatedly. If the first results fail the graph test, it adds the deferred groups and restores proposal order.

### What the angular measurements mean

Imagine two marks on a wall. Rotating the camera changes the pixel coordinates of both marks, but it preserves the angle between their viewing directions. Moving the camera can change that angle. Warp uses this distinction to estimate a group of centers before restoring the physical image orientations.

[heights.height_packet](../app/solver/warp_align/heights.py) selects three spread-out rays per photograph. Each pair of rays defines a plane through that camera. Dotting a mark's unit ray with the three unit plane normals gives three signed heights. Since the planes need not be perpendicular, the three numbers are coordinates in a non-orthogonal basis.

[angles.decode](../app/solver/warp_align/angles.py) recovers a symmetric metric `M`. Each visible mark supplies one equation `hᵀ M h = 1` for its three heights `h`. The six independent entries of `M` need at least six usable marks. A Cholesky factor maps the heights back to unit directions up to an arbitrary orientation.

`patches.angular` picks 56 spread-out marks among tracks persistent in at least 60% of the group. The observed chord length between rays `a` and `b` is `‖a − b‖ = 2 sin(angle / 2)`. This gives a rotation-invariant target for `angles.fit_template`.

- Place the reference center at the origin. Each selected mark has an unknown positive radius along its reference ray. Each remaining camera contributes three center coordinates.
- Try both signs of a data-derived depth variation and a planar initial guess. The robust fit can stop early for negligible error.
- Eliminate the small center blocks, solve for radius increments, then recover the center increments. Normalize by mean radius so all coordinates keep a consistent arbitrary scale.
- Recover camera orientations from the original rays and the fitted 3D points. Check the fit on other tracks excluded from this 56-mark template. Require at least 40 valid check landmarks and at least four usable cameras.

These local checks are internal consistency tests. A point excluded from one template can still influence another group or later global adjustment. The normal desktop path uses `patches.angular`. The separate `angles.solve` function also supports a reference/query experiment.

### Connect local coordinates

A locally consistent group still has its own orientation, origin and size. [join.py](../app/solver/warp_align/join.py) estimates relative similarities from common cameras and landmarks. Landmarks can connect two groups that share no camera. `graph.json` reports the full graph and a camera-only alternative so that dependency is visible.

`tree` provides an initial coordinate frame. `synchronize` also uses links outside the tree, adjusting rotation, translation and log scale while keeping the root fixed. `fuse` combines estimates for a camera seen by several groups. `_main_component` keeps one connected frame. Unlinked groups cannot be assigned a defensible relative placement by this step.

[recovery.py](../app/solver/warp_align/recovery.py) checks support in image space, selects distributed links for angular adjustment and tries missing views against established landmarks. The latter uses OpenCV PnP with outlier rejection and refinement. Cameras in one retry wave use support that existed before that wave. `refine` checks per-camera support before the pixel solve. When pixel refinement breaks a passing geometry check, Warp can keep the passing angular solution.

## 3. Understand the native worker

The adjustment minimizes reprojection disagreement while updating both cameras and 3D landmarks. For the angular phase the residual is the chord between unit rays scaled by focal length. The later pixel phase uses image-plane error. The first phase follows `STEPS` in [solve.py](../app/solver/solve.py). The pixel pass uses twelve near-quadratic steps.

The [Python driver](../app/solver/engine/core.py) controls damping, trial steps, acceptance and the return to the original coordinate frame. The [C# worker](../app/solver/engine/PoseWorker.cs) computes partial derivatives and combines them in parallel. Eliminating the independent 3D point increments leaves six unknowns per camera. Python solves this smaller system with LAPACK `dposv`, then the worker recovers the individual point updates.

For a reference implementation without the C# worker, read [agreement.global_adjustment](../app/solver/warp_align/agreement.py) and [refinement.polish](../app/solver/warp_align/refinement.py). The `-PythonOnly` option belongs to the fixed-calibration CLI. It still uses the installed image measurement tools.

### Shared-memory contract

Let `N` be camera count, `P` landmark count and `O` observation count. The order must be identical in `_Channel.__init__` and `PoseWorker.Bind`. All floating values come before the integer arrays.

| Type | Buffers in order |
| --- | --- |
| float64 | Lens `[f,cx,cy]`, centers `N×3`, rotations `N×3×3`, points `P×3` |
| float64 | Measurements `O×3`, squared errors `O`, reduced matrix `6N×6N` in Fortran order, camera right side `6N`, point steps `P×3` |
| int32 | Track IDs `O`, camera IDs `O`, track offsets `P+1`, stable camera permutation `O`, camera offsets `N+1` |

Measurements are unit rays for angular adjustment or `[u,v,0]` for pixel adjustment. Track rows are contiguous. The camera permutation provides a second ordering without copying all measurements.

| Command | Producer and consumer |
| --- | --- |
| `NORMAL cutoff² damping` | C# writes squared residuals, the reduced normal matrix and right side. Python factors the matrix and stores camera increments in the same right-side buffer. |
| `BACK` | C# reads those increments and writes the point steps. |
| `ERROR` | Python places trial geometry in the mapping. C# evaluates residuals for that trial. The command name denotes a calculation, not a failure notification. |
| `EXIT` | End the child process before releasing the mapping. |

The driver waits for `OK` on startup and after each calculation. An invalid reply or unexpected exit fails the solve. Do not change the buffer order, sign convention or scalar widths on one side alone.

## 4. Decide whether to train

[health.inspect](../app/solver/warp_align/health.py) triangulates from the first and last measurements on each eligible track and predicts the middle one. Invalid depth receives a large penalty. Checks include unsettled convergence, a long-track median over 3 px with sufficient tracks, and over 18% of predictions above 5 px with sufficient observations. These observations may already have participated in the camera fit.

An ordinary pinhole solution that settles but fails the consistency checks may qualify for a separate per-frame adjustment. The same automatic lens and centered principal point requirements apply. [video_lens.py](../app/solver/warp_align/video_lens.py) jointly estimates pose plus an effective focal length, two principal point coordinates and two radial coefficients for each exposure. Temporal penalties apply to the five sensor values. These parameters can capture some stabilization effects.

`check_subset` compares complete tracks withheld from this extra update. It checks the near, long and overall groups, including counts, invalid depth and tail errors. The long-track median must improve by at least 10%. These tracks were available to earlier stages. Warp also tests the original sensor, the rectified observations and the retained image bounds. A passing result supplies one virtual pinhole lens and remapped photographs. Use the paired images in the exported dataset.

For the custom route, `training_coverage` counts requested views in their original order. It requires at least 12 and at least 90% retained. A consecutive gap may contain at most `max(2, ceil(0.05 × requested))` images. Strict mode requires every requested distinct training image. Motion helpers cannot cover up a gap.

After removing helpers, [seed.intersect](../app/solver/warp_align/seed.py) fits a point to each surviving track. At least three and at least 60% of the measurements must support it within 3 px. The maximum retained ray separation must be at least 1.5°. [exporter.py](../app/solver/warp_align/exporter.py) samples colors from accepted observations. [verify_export.py](../app/solver/verify_export.py) independently reads the binary reconstruction before a training job proceeds.

## Other entry points

- [Fixed-calibration solver](../app/solver/solve.py) accepts an ordered photo directory and known intrinsics. An optional manifest supplies the order and image hashes.
- [Stitched panoramas](Panorama.md) share a physical pose across the faces of each capture.
- [COLMAP imports](COLMAP.md) and verified Warp projects can provide cameras directly.

For a missing camera, follow `coverage.csv` back to the measurement and support reports. For a complete path with soft detail, examine the geometry checks, effective lens and the exact trainer inputs before changing training weights. The viewer’s [Clear view](Viewer.md) only changes how an existing cloud is displayed.
