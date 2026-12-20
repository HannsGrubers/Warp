# Use Warp from a local workflow

Warp can build a Gaussian splat without a desktop window. A client sends JSON over standard input and output to **Warp.exe**. A separate local process owns the queue. Accepted jobs continue after a client disconnects. First setup downloads and verifies the runtime packages unless you supply the offline package folder. After setup, the workflow runs locally without a web server, login or global Python installation.

## Connect the first client

1. In Warp, open **Run → MCP workflows**. Choose **Create local profile** if the profile does not exist. A profile controls which files and operations a client may use.
2. Choose **Start host**. Wait for **Running** and use **Copy client JSON**. In a client with separate fields, use the full path to `Warp.exe` and three arguments, `--mcp`, `--profile` and `local`. Start this independent host first for clients that terminate their child processes on disconnect.
3. Click **Open** beside Input and copy a capture there. For example, use `capture.mp4`. A source path is relative to the input alias. Use the name on disk, including the extension.
4. Ask the client to inspect the capture. Review the resolved views, lens, step and splat limits, disk allowance and expected outputs before submitting. The desktop can now be closed.
5. After the job succeeds, use the manifest to locate `project.warp` and the trained PLY in Results. Keep the whole project folder if you want to retrain using the same cameras.
6. Disconnect clients and choose **Stop host** when done. Stop refuses to abandon a queued or running job. Stopping the host does not revoke the profile. Remove the server entry from the client to disconnect it permanently.

The **local** profile creates these folders beside the executable. Keep private data outside the approved roots.

| Location | Purpose |
| --- | --- |
| `Automation/local/Inbox` | Read-only input alias `captures` |
| `Automation/local/Results` | Writable output alias `results`. Each run receives its own directory. |
| `Automation/local/State` | Private SQLite catalog and the current host's authenticated endpoint |
| `Automation/Profiles/local.json` | Operator-managed permissions, root mappings and limits |
| `Automation/Clients/local.json` | Example client registration. Copy the registration again after moving Warp. |

## Start without opening Studio

From PowerShell in the directory containing `Warp.exe`, prepare a fresh installation and provision the named profile once. Skip initialization for an existing profile. Each profile has independent input and output folders. A new initialization will refuse to overwrite a profile.

```powershell
$warp = (Resolve-Path -LiteralPath ".\Warp.exe").Path
$setup = Start-Process -FilePath $warp -ArgumentList "--prepare-runtime" -WindowStyle Hidden -Wait -PassThru
if ($setup.ExitCode -ne 0) { throw "Warp setup failed." }
& $warp --mcp-init --profile local | Out-String
Start-Process -FilePath $warp -ArgumentList "--job-host","--profile","local" -WindowStyle Hidden
& $warp --mcp-status --profile local | Out-String
```

The host can take a few seconds to start. Repeat the status call until it reports `host_ready`. Only a host launched on demand exits after an idle timeout. A host started explicitly waits for `--stop-job-host`. Direct the MCP client to start its own adapter using the JSON below. Substitute your actual executable location. Keep the executable and profile fixed in trusted client configuration.

```json
{
  "mcpServers": {
    "warp": {
      "command": "C:\\Apps\\Warp\\Warp.exe",
      "args": ["--mcp", "--profile", "local"]
    }
  }
}
```

A normal local launch can start the job host on demand. A client running in a Windows kill-on-close process group will receive `HOST_REQUIRED` until an independent host is running. That restriction protects the worker's lifetime. Warp never attempts to escape the client's process controls. Use standard input and output transport. The executable starts a protocol adapter when `--mcp` is its first argument. Running that command alone in a terminal will wait for protocol messages.

When the queue is empty, stop a manually started host from PowerShell with the following command.

```powershell
& $warp --stop-job-host --profile local | Out-String
```

## A complete request

A suitable first instruction for an MCP client is “Inspect capture.mp4 in captures using Warp Balanced. Show me the estimated budget. After approval, submit once, track it to completion and return the project, PLY, compact splat and preview paths.”

The following snippets are **tool arguments**. Your MCP client supplies protocol metadata. Call `warp_capabilities` first with an empty object, then send this to `warp_plan`.

```json
{
  "source": {"kind": "video", "path": "capture.mp4", "long_edge_px": 1920},
  "training": {"engine": "warpspeed", "profile": "Balanced"},
  "delivery": {"name": "Capture", "formats": ["project", "ply", "splat", "png"]}
}
```

A ready plan contains a `plan_id`, `digest`, expiration time, source fingerprint, effective settings and estimated resource usage. Planning reads metadata without creating a reconstruction. A `needs_input` result identifies the missing choice. Supply it to a new plan. Always check warnings. The estimates cannot guarantee that a camera solve will work or that every requested image will register.

Persist the plan ID, digest and a unique key before calling `warp_submit`. Replace the illustrative ID and hash below with the actual values.

```json
{
  "plan_id": "p_0123456789abcdef0123456789abcdef",
  "expected_digest": "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "idempotency_key": "capture-17"
}
```

Store the returned `job_id`. Poll `warp_status` with the job ID and the last saved cursor. The first cursor is zero. A wait can be at most 10 seconds. Each response includes at most 50 event entries. Advance to `next_cursor`, drain any additional page marked `more_events` and respect `poll_after_ms`. The stage changes between image preparation, cameras, verification, training and delivery. Counters are stage-specific.

```json
{"job_id":"j_0123456789abcdef0123456789abcdef","cursor":0,"wait_ms":5000}
```

Call `warp_artifacts` with the job ID when the job finishes. Combine each returned root alias with its relative path in the configured root. Check `available`, file size and SHA-256. The manifest only describes local files. The client must be able to access that location or have a separate trusted transfer step.

## Tools

| Tool | Purpose |
| --- | --- |
| `warp_capabilities` | Check the host, engine options, permissions, limits, aliases and GPU estimate source. |
| `warp_plan` | Validate a generation or file-only conversion. Plans expire after 30 minutes by default. |
| `warp_submit` | Admit one reviewed plan. The same key and request digest return the same job, including after a lost reply. A changed request needs a new key. |
| `warp_status` | Return the current state, counters, recent events, warnings, wall time and result. |
| `warp_list_jobs` | Find earlier jobs by state and optional page cursor. The default page has 20 jobs. |
| `warp_finish` | Request an early stop with a usable model when `can_finish` is true. The engine chooses a safe save point. |
| `warp_cancel` | Cancel before dispatch or request cancellation of the owned worker. Completed checkpoints are preserved. Check the terminal state. |
| `warp_artifacts` | Recheck the published files against their manifest. Missing or changed files are marked unavailable. |
| `warp_export` | Queue another delivery from a published project or splat. Use a new key for every distinct derivative. |

The adapter supports ordinary tools with both modern and legacy MCP clients. It also exposes `warp://configuration/capabilities`, `warp://jobs/{job_id}/status`, `warp://jobs/{job_id}/manifest` and `warp://jobs/{job_id}/events`. The last endpoint accepts a numeric `?cursor=`. Two optional prompts, `warp_video_to_splat` and `warp_reuse_cameras`, guide a client through the same tools. Progress notifications apply to live requests. Job IDs and status polling work without the optional MCP Tasks extension, which this build does not advertise.

## Sources and training

| Input | Fields and constraints |
| --- | --- |
| Ordinary video | Use `kind=video`. Set optional `views`, `start_seconds`, `end_seconds`, `long_edge_px`, `adaptive`, `strict_registration` or `balance_exposure`. Supply `focal_px`, optional `focal_y_px` or a horizontal field of view in degrees with `horizontal_fov_deg`. An explicit `principal_px` pair locks the center in staged image coordinates. |
| Photos | Use `kind=photos` and a relative folder for natural filename order. Alternatively send `paths` with at least 12 relative filenames in capture order. File paths must be unique. Content duplicates can reduce the number staged. |
| Stitched panorama | Use `kind=video`, `projection=equirectangular`, `positions` and optional `hide_operator`. The input must be a stitched 2:1 clip. Each position produces six training views. Use Warpspeed. |
| COLMAP or RealityScan | Use `kind=colmap` with a component folder or table. For multiple components, repeat the plan with its returned `component_id`. A supplied `photo_root` is relative to the same input alias. Optional `views`, `seed_limit` and `rebuild_seed` apply to the imported dataset. Imported poses stay fixed. |
| Saved cameras | Use `kind=reuse` with either a previously published `job_id` in this profile or a relative path to a project with its original verified dataset. Always creates a separate run. |
| Existing scene | Use `operation=convert` and `kind=model` for a Gaussian PLY or SPLAT, `kind=project` for a project or `kind=edit` for a Warp edit. Omit training settings. |

Warpspeed defaults to **Balanced**, 6,000 steps, 600,000 splats, Auto Splat, automatic spatial tiling, bounded surface recovery and final-only delivery. Choose **Preview**, **Fast**, **Balanced**, **Auto Train** or **Custom**. Custom requires `steps`. Auto Train accepts a step ceiling. For an adjustable splat cap use `splat_limit`. To save incremental models use `save=checkpoints` and optionally `checkpoint_interval` and `keep_all`. Thin surface protection requires at least 4,000 steps. The worker checks the actual verified dataset again before training.

The ordinary Warpspeed limit is 600 training views, with up to 3,000 for supported imported and panorama routes. Warpspeed uses SH degree 3 and at most 1,920 px on the long side. It requires suitable NVIDIA hardware. Higher splat limits above two million require spatial allocation and an increased profile budget. Brush must be permitted in the profile. It accepts Preview, Balanced, Fine and Custom. It uses checkpoint saves, its own resolution and degree controls, and no Auto Splat settings.

## Exports and cropping

Every generated model includes the native project and PLY. Add `splat`, `png`, `camera_csv`, `camera_npz`, `coverage_csv` or `dataset_zip` where available. Compact SPLAT discards directional color. Camera metadata comes from the original solve. Dataset ZIP includes photographs and requires separate permission. PNG uses an offscreen OpenGL 4.3 context at 1280 × 720. It uses the saved opening view if valid and available. A missing graphics context may prevent this derivative while the primary PLY remains usable.

For additional delivery use the source job and an artifact ID from its manifest. The next example asks `warp_export` for a rotated crop. Choose the actual artifact and scene coordinates first. Box dimensions are full lengths. Angles are XYZ degrees. For a sphere replace the box parameters with `shape=sphere`, `center` and `diameter`.

```json
{
  "job_id":"j_0123456789abcdef0123456789abcdef",
  "artifact_id":"ply",
  "format":"splat",
  "idempotency_key":"inventory-17-crop-1",
  "filters":{"volume":{"shape":"box","center":[0,0,0],"size":[2,3,1],"angles_deg":[0,0,15],"keep":"inside"}}
}
```

The derivative has its own job ID. Poll it separately. Filters apply to PLY and SPLAT. Use `min_opacity` from zero to one, `exclude_estimated` where an estimated layer is known, and `keep=outside` for an inverted volume. Use `selected_only` or `active_layer_only` when converting a saved Warp edit. Hidden and deleted splats stay out of geometry exports. Use the project artifact for camera or dataset output.

## Failure and recovery

- A lost submit response is safe to retry with the same plan digest and key. Use a new key to intentionally generate another model. After an adapter disconnect, reattach to the same job using `warp_status`.
- A job moves from `queued` to `running` to `publishing`. Terminal states are `succeeded`, `partial`, `cancelled`, `failed` and `interrupted`. A successful status query can report an unsuccessful job. Check both protocol errors and job state.
- `partial` means a delivery failed but another artifact survived. Inspect `output_errors`. Request only the missing format again with `warp_export`. An accepted cancellation may spend time in `cancelling` while the worker closes. File-only operations cancel between completed writes.
- A host crash or reboot can end a fit. Restart the host, find the job and inspect the manifest. A checkpoint marked `checkpoint=true` is a usable partial model. It cannot restore the optimizer. A fresh fit can reuse a complete camera dataset if one exists.
- For `PROFILE_CHANGED`, `HOST_VERSION` or an upgrade, disconnect clients, allow active work to finish, stop the old host, restart it and make a new plan. Do not move or edit a profile while it is in use.
- One local GPU lease protects training and PNG rendering across Warp instances. An occupied GPU can leave work queued. Existing output files are never overwritten by automation. Old results count against the storage allowance. Archive them manually when necessary.

## Profile administration

The operator controls the JSON profile. Roots must be separate directories on a fixed local drive. Relative roots resolve beside the executable. Avoid synced folders for the live SQLite state when configuring unattended production. Use a separate output tree for each profile and keep the state directory private to the Windows account. Profile names select a configuration, not an OS sandbox. Use different Windows accounts for mutually untrusted workloads.

The initial profile allows generation, conversion, additional exports and job controls. Add `dataset_zip` or `brush` to the permissions array only if needed. Set job, file, byte, duration, step and splat ceilings in `limits`. Defaults allow eight outstanding jobs, 10,000 input files, 40 GiB of input, 80 GiB in the output root, a 5 GiB disk reserve, 180 minutes per job, 60,000 steps and two million splats. Estimates and periodic checks are safeguards, not filesystem quotas. A manually started host persists. An automatically started idle host normally stops after 180 seconds.

Do not point an input alias at a whole personal drive. Use a trusted MCP client and review tool permissions before allowing unattended processing. The interface does not accept shell commands, arbitrary application arguments or user-supplied job JSON. No remote HTTP or unattended file transfer service is enabled.

## Implementation map

[Source resolution](../app/automation/inputs.py) and [preflight](../app/automation/planning.py) use the shared [job builder](../app/job_spec.py). The [adapter](../app/automation/adapter.py) sends authenticated requests over a [local Windows pipe](../app/automation/channel.py). The [host](../app/automation/service.py) owns a [durable ledger](../app/automation/ledger.py), the [worker supervisor](../app/job_runner.py) and [publication checks](../app/automation/artifacts.py). The [public schemas](../app/automation/models.py) and [profile rules](../app/automation/policy.py) are checked before work starts. See [the automated contract checks](../qa/test_automation.py) and [the example client](../dev/mcp/run_capture.py).
