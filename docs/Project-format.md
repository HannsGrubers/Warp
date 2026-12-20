# Reading a Warp project

Start with `project.warp`. It is a small JSON record that points to the last usable model and the files that belong to it. Moving the entire project folder preserves those links. A PLY alone is enough for viewing. Retraining also needs the cameras, images, seed and measured observations.

## Typical custom video run

```text
<run>/
├── job.json                         Requested parameters and input paths
├── source.json                      Original observations, hashes and timing
├── staged/                          Distinct decoded images, including motion helpers
├── scene/
│   ├── observations/                Features and original matching graph
│   ├── poses/                       Local fits, registration checks and lens reports
│   ├── timing.json                  Stage timing and counts
│   ├── coverage.csv                 One row per staged observation
│   ├── cameras.npz, cameras.csv     Accepted training cameras
│   ├── images.json                  Training order, shape and SHA-256 digests
│   ├── matches/tracks.npz           Training observations grouped by track
│   ├── seed.npz, seed.json          Point candidates, acceptance flags and summary
│   ├── input/images/                Images paired with the exported cameras
│   ├── input/sparse/0/              cameras.bin, images.bin, points3D.bin
│   └── verified.json                Independent binary readback
├── balanced/                        Optional exposure result and report
├── logs/                            Child logs and events.jsonl
├── worker.log                       Output captured by the desktop thread
├── models/step_6000.ply             Example complete model
└── project.warp                     Current state and paths to published products
```

The files vary by input type. A project that reuses cameras skips feature extraction. When exposure balancing is accepted, `dataset` points to `balanced/input`. Use the exact dataset named by the project. When lens recovery remaps a video, the geometry belongs to the rectified training photos. The earlier frames in `staged` preserve their original image coordinates.

For a shared wide-angle correction, `lens_recovery.model` is `division`. The `lens` record gives the virtual pinhole's horizontal and vertical focal lengths in training pixels. `scene/poses/video_lens.npz` records the measured-image coefficient, half-side, uncropped focal, output scales, placed camera IDs and reserved feature IDs. See [wide-angle calibration](Camera-solver.md#strong-barrel-distortion-in-video) for the projection and checks. A rejected trial leaves a reason in `scene/poses/wide_lens.json` and cannot supply the training images.

## Three orders to keep straight

| Order | What an index identifies |
| --- | --- |
| All observations | `source.json` includes training candidates and optional motion helpers. `coverage.csv` tells you which were placed, recovered, used or excluded. |
| Requested training list | `cameras.npz/index` identifies a row in the requested training order before omissions on the custom path. It can skip numbers. |
| Retained training list | `images.json/names`, the rows in `cameras.npz` and `matches/tracks.npz/view` use the same compact order. Use this order for rendering and learning. |

For example, consider staged frames A, helper H, B and C. If B is excluded, the requested list is A, B, C. The retained list is A, C. Camera C has original training index 2 but compact row 1. A track observed in C addresses row 1. Sorting filenames or indexing the full observation table by that value would select the wrong photo.

## Array fields

`N` denotes retained cameras, `P` candidate tracks, `O` observations and `S` exported Gaussians. Read NPZ files with `allow_pickle=False`.

| File and field | Shape | Meaning |
| --- | --- | --- |
| `cameras.npz/C` | `N × 3` | Camera centers in relative world coordinates |
| `R` | `N × 3 × 3` | World-to-camera rotations. Row vectors use `(X − C) @ R.T`. |
| `f`, `fy` | each `N` | Horizontal and vertical focal lengths in staged pixels |
| `pp` | `2` or `N × 2` | Principal point in pixels, shared on native solves and per view on imported COLMAP models |
| `index`, `names` | each `N` | Original indices and corresponding retained filenames |
| `images.json/shape` | `2` | Height, then width. Image size arguments in some rendering APIs use the reverse order. |
| `matches/tracks.npz/track` | `O` | Zero-based landmark ID, grouped contiguously |
| `view`, `xy` | `O`, `O × 2` | Retained camera row and observed pixel center |
| `seed.npz/xyz`, `color` | each `P × 3` | World point candidate and median RGB values |
| `why` | `P` | 0 accepted, 1 insufficient forward depth, 2 insufficient reprojection support, 3 insufficient parallax |
| `err`, `accepted` | each `O` | Per-observation error and inclusion in the exported seed |

`why` is indexed by **track**. `accepted` is indexed by **observation**. A rejected observation can belong to an accepted landmark. [read_seed](../app/warpspeed/evidence.py) maps the surviving IDs to compact training rows. [verify_export](../app/solver/verify_export.py) checks the reverse links from each binary point back to its measurements.

### External registrations

[Imported COLMAP models](COLMAP.md) retain image IDs, camera IDs and a reversible world origin in the calibration archive. `scene/colmap.json` records original poses, sensor calibration, image names, staging decisions and support counts. The staged training data may use different camera intrinsics per row.

A supplied untracked landmark has zero observations. It still contributes XYZ and color. A supplied two-view landmark can also initialize the fit. Neither supplies ongoing depth supervision. The original three-observation minimum remains in force for newly triangulated points.

### Inspect a measured point

Run this against the folder containing `project.warp` using Python with NumPy. It prints one accepted point and its first few observation coordinates without importing the studio or touching the GPU.

```python
import json
from pathlib import Path

import numpy as np

project = Path("project.warp").resolve()
record = json.loads(project.read_text(encoding="utf-8-sig"))
scene = (project.parent / record["dataset"]).resolve().parent
assert scene.is_relative_to(project.parent)

with (
    np.load(scene / "seed.npz", allow_pickle=False) as seed,
    np.load(scene / "matches/tracks.npz", allow_pickle=False) as tracks,
    np.load(scene / "cameras.npz", allow_pickle=False) as cameras,
):
    point_id = np.flatnonzero(seed["why"] == 0)[0]
    rows = np.flatnonzero((tracks["track"] == point_id) & seed["accepted"])
    print("XYZ", seed["xyz"][point_id], "observations", len(rows))
    for row in rows[:5]:
        view = tracks["view"][row]
        print(cameras["names"][view], tracks["xy"][row], seed["err"][row])
```

The CSV pose columns `cx,cy,cz` are camera centers, while `px,py` are the principal point. Quaternions are scalar first. The sparse binary image record stores translation `t = −R @ C`. Converting back gives `C = −R.T @ t`. Binary image IDs and point IDs are one-based. The feature index inside an image is zero-based.

## Which file is authoritative?

- `job.json` describes the original request. It can mention the original machine and absolute input paths.
- `project.warp` has `format = "Warp scene"` and `schema = 1`. The `version` field identifies the build that wrote it. [studio_config.py](../app/studio_config.py) checks that each referenced file resolves within the project folder.
- `requested` and `step` distinguish requested work from saved work. `views` counts retained training cameras. `points` counts sparse 3D landmarks. `links` counts their image observations. `splats` counts learned and estimated output rows.
- Warpspeed records `learned_splats`, `estimated_splats`, `color_pass` and `color_views` on publication. `logs/warpspeed-stats.json` includes the most recent 256 checkpoint records, the total count, and the step and reason at completion. The full stream is in `logs/warpspeed.log`. The estimated rows form a suffix of the PLY. A standalone cloud may have no trustworthy layer metadata.
- For Warpspeed, `training_mode` is the Quality choice and `automatic` is true only for Auto Train. `requested` stays at the original budget, even on an automatic finish. `step` names the actual saved model. `stop_reason` is `steps` for an exact run, `limit` for an Auto ceiling, `plateau` when improvement slowed or `manual` for Finish now. `early` retains its original manual meaning. Intermediate saves do not have a terminal reason. Older projects can omit these fields.
- `auto_splat` is independent of `automatic`. A missing flag means the original allocation schedule. Warpspeed records an `allocation` summary with each exported checkpoint. It includes the reserved rows, the last step that added rows, the first step at the cap, the total number of reassignments and the number of skipped windows. An unset step is null. Repeated assignments to a slot each count. The optional `retired` field counts removed rows, combining early and late removals from 1.14 onward. A missing value means zero. A checked late removal can lower the final count after reaching the limit. The recorded model count still includes the estimated background. See `logs/warpspeed-stats.json` for the decision history under `settings.auto_splat`, the optional `settings.contraction` record and per-save `color.detail` flag.
- A monitored Auto Train job stores its latest summary in `last_check` and a chronological summary in `logs/auto-train.jsonl`. The raw per-view measurements are in the trainer log. A short run can hit the ceiling without enough steps for a monitor.
- `status` describes how the run ended. A failed or cancelled run may still have a complete prior checkpoint. The last valid `model` field is the useful starting point for display. A saved camera dataset can be reusable even when no PLY exists.

## What happens if a preview is reading the project?

The worker writes a complete JSON record to a sibling file and flushes it before replacing the visible record. Windows can deny that replacement while a preview or another reader has the old file open. [The record writer](../app/studio_config.py) retries only Windows errors 5, 32 and 33, with six waits totaling 630 ms. A persistent error is reported. The previous file is never truncated to force a save.

## Spatial grouping and export protection

Warp 1.15 adds two optional job settings. `spatial_mode` is `auto`, `force` or `off`. The desktop defaults to Automatic. `protect_surfaces` is a Boolean for the final color pass. The desktop enables it by default for Auto Splat jobs that can reach 4,000 steps. Jobs written before these fields existed keep both options off. Opening an old PLY never changes it.

The optional `spatial_training` object records the requested mode, the actual `tiled` choice, the reason, the allocated slots and the photo storage mode. For a spatial job, `max_active` counts projected contributors in the busiest camera. The entire model can be much larger. No tile indices or training buffers have to accompany an exported PLY.

When protection was requested, each checkpoint includes `surface_finish`. Its state is `pending` before color refinement, `no_depth` when there are no trusted guides or `checked` after review. `strengthened` counts adjusted learned rows. `vetoed` counts otherwise eligible candidates that failed the footprint or multiview checks. Estimated background rows are excluded. These counts are separate from the retirement history in `allocation.surface`.

## Surface decision

For a Warpspeed job with Auto Splat, `surface_recovery` can be `bounded`, `original` or `off`. A missing setting retains the older behavior. New desktop jobs default to bounded. Brush omits these controls. With a checked policy, each published `allocation.surface` includes the mode, status, decision step (zero before a decision), proposed and removed row counts, subsequent updates completed and the depth weight ceiling. The counts in this nested record refer to the late check alone.

- `short`, `few_views` and `no_depth` indicate an ineligible late check. `pending` means its decision had not been reached at the saved step.
- `preserved` records a decision to keep all remaining rows. `ready` records an approved removal saved before the next training view. `active` requires exactly `step - decision` completed updates.
- `logs/warpspeed-stats.json` stores the full training evidence under `settings.integrity`, `settings.price` and `settings.recovery`. This evidence belongs to the fit. A PLY export needs none of it for display.

## Recovery and export

[solved.validated](../app/solved.py) checks the original dataset and its members. Retraining copies a known set of files, reruns the verifier and checks counts and binary hashes. It starts a new optimizer. For the two available training engines, see [Architecture](Architecture.md).

[exports.py](../app/exports.py) stages output privately in the destination directory. It rechecks the destination’s identity before publishing and refuses to overwrite the active source. A dataset ZIP contains only the retained training images and the three sparse binary files. That archive can carry private photographs. It is distinct from a complete Warp project.

A standard compact `.splat` record uses 32 bytes. Center and linear widths are float32 triples. RGB plus opacity and the quaternion are each four bytes. The [cloud codec](../app/splat_io.py) converts those values to log widths, logits and scalar-first rotations. Use Gaussian PLY when you need directional SH color.
