# Follow a scan through Warp

When someone clicks **Generate splat**, [Studio.generate](../app/window.py) asks the setup panel for a description of the job. That method is the shortest route from the controls on screen to the reconstruction code. If your question is “how does a splat learn?”, jump straight to [Learner.update](../app/warpspeed/strategy.py).

## Who owns what

With **Run → MCP workflows** or a command-line profile, the [MCP adapter](../app/automation/adapter.py) handles a local client. The [job host](../app/automation/service.py) owns long-running work across adapter disconnects. Both routes use the same [job builder](../app/job_spec.py), [worker supervisor](../app/job_runner.py) and reconstruction pipeline. See [headless operation](MCP.md).

```text
Warp.exe
└─ studio.py                         Qt process, OpenGL view
   ├─ window.Studio                  Current source, scene and job
   ├─ tasks.Tasks                    Short CPU tasks with UI callbacks
   └─ tasks.Generation               Thread reading one worker's output
      └─ worker.Reconstruction       Separate process, owns project.warp
         ├─ import or reuse          Source images and metadata
         ├─ solve                    Matching, camera model, sparse 3D seed
         │  └─ WarpPoseWorker.exe    Shared-memory numerical work
         ├─ verify_export.py         Independent read of the binary dataset
         └─ selected trainer
            ├─ train_warpspeed.py    Warpspeed on CUDA
            └─ brush_app.exe         Optional Brush process
```

The [Windows launcher](../dev/Launcher.cs) contains the application and a private Python interpreter. At first launch the [installer](../dev/runtime.py) verifies and installs the third-party archives from [the package list](../dev/runtime.lock.json). [PoseWorker.cs](../app/solver/engine/PoseWorker.cs) handles numerical camera adjustment. Python orchestrates the interface, reconstruction and training. CUDA kernels train the model and OpenGL shaders draw it in the viewport.

## Click to completion

### 1. Open the window

[studio.launch](../app/studio.py) sets up OpenGL before creating the Qt application. The [Studio controller](../app/window.py) builds the header, canvas, properties and status area, then attaches signals in `bind`. The controller owns the widget state. [ui.py](../app/ui.py) supplies reusable controls, while [studio.qss](../assets/studio.qss) controls spacing and color.

A restored window can have a scene, a source, both or neither. Opening an exported cloud does not reconstruct its original image list. `sync_buttons` derives which actions are currently available from the workspace state.

### 2. Read the source

[Source probing](../app/source.py) gets metadata and a preview. [SetupPanel.job](../app/setup_panel.py) turns the visible controls into JSON-compatible values. `fx = null` asks the solver to estimate focal length. An explicitly entered principal point remains locked even when it equals the exact image center.

[studio_config.create_job](../app/studio_config.py) creates a new timestamped directory and writes `job.json`. Scan files may contain absolute paths. Treat the project as private when preparing distributable source.

### 3. Cross the process boundary

[tasks.Generation.run](../app/tasks.py) acquires the shared GPU lease. [WorkerRun](../app/job_runner.py) starts the packaged interpreter on [worker.py](../app/worker.py) and continuously drains the worker’s output. Each structured line carries an `event`, an elapsed time and stage-specific values. Free-form output is retained locally for diagnosis.

The worker uses a Windows Job object to contain its child processes, and a parent monitor handles loss of the GUI process. This isolates CUDA setup and the trainer’s lifetime from the interactive OpenGL display. [tasks.Tasks](../app/tasks.py) handles shorter operations such as metadata probes, thumbnails and file reads inside the Qt application.

### 4. Create the training set

[Reconstruction.solve](../app/worker.py) dispatches by mode.

| Mode | Route |
| --- | --- |
| `auto` | [intake.py](../app/intake.py) and [video_sampling.py](../app/video_sampling.py) stage images. [general.py](../app/solver/general.py) measures overlap, fits cameras and exports the training subset. |
| `panorama` | [Panorama processing](Panorama.md) ties perspective faces to a single camera pose at each capture time. |
| `colmap` | [COLMAP import](COLMAP.md) validates external poses and links, prepares each lens and writes the dataset. Only the optional photo-seed route measures new features. |
| `reuse` | [solved.py](../app/solved.py) validates the existing project and copies the required dataset into a new job. It skips feature extraction and camera reconstruction. |

Optional exposure balancing runs after camera solving for custom video. [exposure.py](../app/exposure.py) estimates corrections. [balance.py](../app/balance.py) prepares the adjusted dataset. The worker records the dataset actually used. Read the [camera guide](Camera-solver.md) for the geometry, or [project format](Project-format.md) for the files.

### 5. Fit and save

The worker calls the independent reader in [verify_export.py](../app/solver/verify_export.py) inside the reconstruction process. It reopens the staged images in a bounded pool and checks every hash. It reconstructs the expected binary record positions from the track bank and checks both directions of each feature link. A malformed record, incomplete export or inconsistent camera aborts the job.

For direct camera imports or a saved solve the Warpspeed child can start compiling the packaged kernels during preparation. For ordinary video and photo solves, compilation can start after GPU feature matching completes. The remaining CPU camera work can then overlap compilation. With exposure balancing enabled, the worker waits for the final choice of images. The panorama route waits until verification. The child receives permission to read the scene through a private pipe only after the worker validates the dataset, checks its settings and creates the output directory. Closing the pipe without that message aborts training. On cancellation or verification failure the worker stops the pending child. Brush keeps its normal launch path.

[fit_options.py](../app/fit_options.py) holds the Warpspeed presets and limits used at multiple boundaries. Brush presets live in [studio_config.py](../app/studio_config.py). [train_warpspeed.py](../app/train_warpspeed.py) reads the job and emits `WARPSPEED `-prefixed records into its log. The worker reads complete lines, checks the PLY and updates `project.warp` before notifying the window. Brush has its own command-line invocation and file watcher in `train_brush`. [Training internals](Warpspeed.md) describes the per-view work.

The camera setting `mode = auto` selects lens estimation. It is independent of the **Auto Train** profile. In [auto_train.py](../app/auto_train.py) the same decision rule runs in the child and in the worker. The worker repeats each decision from the measurements before accepting a shortened run. It checks the actual PLY count, the ordered step and the reason for stopping. A click on **Finish now** must also have a corresponding request on disk. A missing final checkpoint is still an error.

### 6. Load the result

In [window.py](../app/window.py), `job_record` handles progress and checkpoints. `job_finished` handles process exit. These are distinct events. On success, the final scene still needs to load. `model_request` permits one read at a time and keeps the most recent pending notification. `finish_ui` releases the job and reports the outcome.

[scene.load_scene](../app/scene.py) reads the metadata and cloud into CPU arrays. [Canvas](../app/viewport.py) owns the OpenGL context. [Renderer](../app/gpu.py) uploads the arrays, projects visible ellipses and draws the current view. The [viewer guide](Viewer.md) explains which corrections affect PNGs and which filters can change a cloud export.

## Rules that prevent subtle failures

- **Keep Qt and OpenGL on the owning thread.** Post slow work to `Tasks`. Use a callback to touch the widget. A callback from an earlier source, scene or thumbnail request must check its request number or scene identity.
- **Carry indices through every filter.** Removing a helper changes the training view index. Removing a rejected landmark changes the compact point index. A correct point at the wrong image row can look like a pose error.
- **Publish complete files first.** `json_write` writes a temporary sibling and replaces the visible JSON record. The worker must never advertise a checkpoint still being written.
- **Preserve the stop semantics.** Cancel stops work and keeps earlier committed checkpoints. Warpspeed can honor Finish at its next polling boundary. Brush can finish at the latest complete export. Final only leaves no intermediate recovery file.
- **Measure the same boundary.** Stage timers can overlap. Use end-to-end wall time for comparisons. A number in `warpspeed-stats.json` covers only part of the reconstruction.

## Where to make a change

| Intended change | Start here | Check afterward |
| --- | --- | --- |
| Add a training control | `SetupPanel.job` and `fit_options.check_settings` | UI, stored request, worker and trainer must agree. |
| Alter a camera test | `general.reconstruct` and `warp_align/health.py` | Inspect invalid cases, support-only frames and coverage reports. |
| Adjust when the model grows | `Learner._grow_if_due` and `_reuse_if_due` | `qa/test_schedule.py` and GPU probe. |
| Change a gradient | `Model.step`, then the paired CUDA kernels | Check the one-step derivatives before a full run. |
| Change how a cloud looks | `Renderer.draw` and the relevant shader | Render the exact same saved PLY from fixed cameras. |
| Add a file format | `splat_io.py`, `exports.py`, `dialogs.EXPORT_FORMATS`, `ExportPanel` | Round trip, file collision, missing data and selection tests. |
| Change a dependency | `dev/runtime.lock.json` and `dev/runtime.py` | Check the archive, update notices and test an empty install. |

See [Building on Windows](../dev/BUILD.md) for commands and verification.
