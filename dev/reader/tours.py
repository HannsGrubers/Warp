"""Short reading paths through the current program. Symbols are checked at build time."""

from typing import NamedTuple


class Stop(NamedTuple):
    file: str
    symbol: str
    title: str
    note: str


class Tour(NamedTuple):
    title: str
    guide: str
    stops: list[Stop]


TRAINER = "app/warpspeed/"
SOLVER = "app/solver/"
GEOMETRY = SOLVER + "warp_align/"

TRAINING = Tour(
    "One training step",
    "docs/Warpspeed.md",
    [
        Stop(
            TRAINER + "strategy.py",
            "Learner.update",
            "One camera per update",
            "Start with the last three calls. Warp fits a photograph, checks whether more detail "
            "can fit, then asks whether an existing slot can be put to better use. The whole "
            "scene carries those changes into the next camera.",
        ),
        Stop(
            TRAINER + "train.py",
            "camera_order",
            "Which photograph comes next?",
            "Every complete shuffle visits every camera once. With 500 views, 6,000 updates "
            "give each photograph 12 turns.",
        ),
        Stop(
            TRAINER + "engine.py",
            "Model.step",
            "From a photograph to an update",
            "Follow forward, objective and accumulate. The final call launches optimize on the GPU. "
            "The arguments at the bottom are the buffers and learning rates passed to CUDA.",
        ),
        Stop(
            TRAINER + "kernels.cu",
            "candidates",
            "Skip empty pixel patches",
            "A group of 32 threads votes on 32 ellipses. Follow the two edge minimizations. "
            "The lowest remaining bit gives the next splat in the original depth order.",
        ),
        Stop(
            TRAINER + "kernels.cu",
            "forward",
            "What does this camera see?",
            "Each thread handles a pixel. As splats cover that pixel, transmittance falls. "
            "The saved stopping position lets the backward pass skip hidden material.",
        ),
        Stop(
            TRAINER + "kernels.cu",
            "depthCost",
            "A clue from the measured depth",
            "A splat hanging in front of a measured surface can explain the color of one "
            "photo while looking wrong from the side. This function assigns visible mass a "
            "cost near a trusted depth. An unmeasured ray contributes zero.",
        ),
        Stop(
            TRAINER + "scales.py",
            "HalfResolutionLoss.compute",
            "Large shapes and fine detail",
            "Average the render and photo in two-by-two blocks. The second comparison sees "
            "broader structure without projecting every Gaussian again. Only RGB is mixed back.",
        ),
        Stop(
            TRAINER + "backward.cu",
            "backward",
            "Which splats caused the error?",
            "Follow the variable remaining. Making a foreground splat more opaque also hides "
            "some of what lies behind it. The derivative needs both effects.",
        ),
        Stop(
            TRAINER + "optimizer.cu",
            "optimize",
            "Move, resize and recolor",
            "Look for guide.reliability and normalDistance. On a well-supported plane the "
            "optimizer allows more movement along the surface than away from it.",
        ),
        Stop(
            TRAINER + "strategy.py",
            "Learner._grow_if_due",
            "When a splat becomes two",
            "A scheduled split needs room and a useful parent. Follow Model.grow to see how "
            "repeated screen-space sensitivity ranks candidates. The cap is a ceiling.",
        ),
        Stop(
            TRAINER + "probe.py",
            "Probe.measure",
            "Measure progress between updates",
            "Only Auto Train renders a fixed panel. Each measurement reads the model and a mask "
            "after the optimizer has finished. No gradient changes the fit during this check.",
        ),
        Stop(
            "app/auto_train.py",
            "Monitor.observe",
            "Decide when to stop",
            "A single quiet interval can be misleading. Check color, edges and coverage across "
            "two time spans and require repeated evidence before ending a run.",
        ),
        Stop(
            TRAINER + "allocation.py",
            "Allocation.final_growth",
            "Auto Splat and the final growth round",
            "Two measurements from ordinary training tell Warp whether splats are seen often and "
            "how many contributed very little. A smaller final split leaves work for redistribution.",
        ),
        Stop(
            TRAINER + "allocation.py",
            "Allocation.observe",
            "How much screen space is being processed?",
            "Compare the number of intersections over complete passes. This uses a count the "
            "renderer already reads. An expensive pass can skip a proposed exchange.",
        ),
        Stop(
            TRAINER + "retirement.py",
            "survivors",
            "Which rows can the model spare?",
            "Rank weak rows only after a full observation window. Keep the strongest member "
            "of each measured family. Both the row count and total visible mass have a budget.",
        ),
        Stop(
            TRAINER + "schedule.py",
            "removal_window",
            "Leave time for recovery",
            "A group check needs a stable observation window and a full camera pass afterward. "
            "The earliest automatic stop can set the budget.",
        ),
        Stop(
            TRAINER + "controller.py",
            "Retirement.compact",
            "Try the removal first",
            "Measure the effect on color, edges and transparency before changing any rows.",
        ),
        Stop(
            TRAINER + "integrity.py",
            "Integrity.check",
            "Can these rows disappear together?",
            "Any sampled ray can protect a contributor. A separate set of training cameras "
            "can veto the entire remaining group.",
        ),
        Stop(
            TRAINER + "recovery.py",
            "begin_recovery",
            "Train the surviving rows",
            "After an approved late removal, ease the geometry rates and control the "
            "extra depth pressure. Only subsequent training views see the new weights.",
        ),
        Stop(
            TRAINER + "layout.py",
            "gather_rows",
            "Move all the state together",
            "Geometry, appearance and the optimizer track the same row IDs. This gather also "
            "preserves the original order when redundant rows are retired.",
        ),
        Stop(
            TRAINER + "strategy.py",
            "Learner.publish",
            "What gets written to the PLY?",
            "At step 4,000 and later, the export can make a separate color correction. "
            "The temporary sum leaves the live model alone, even if more steps follow.",
        ),
    ],
)

CAMERAS = Tour(
    "Placing cameras",
    "docs/Camera-solver.md",
    [
        Stop(
            SOLVER + "general.py",
            "reconstruct",
            "Three decisions after matching",
            "Follow the lens choice, the camera checks and the export of the seed. The "
            "solver may use motion-only images that stay out of the training set.",
        ),
        Stop(
            GEOMETRY + "schedule.py",
            "plan",
            "Choose which images to compare",
            "Nearby images provide continuity. The other loops add more distant views, "
            "possible return visits and supporting neighbors. All of this precedes the pose fit.",
        ),
        Stop(
            GEOMETRY + "wide_lens.py",
            "propose",
            "Check for wide-angle distortion",
            "Track IDs split once. One group supplies the lens and camera fits. The other "
            "checks the chosen correction on the original pixels before any crop.",
        ),
        Stop(
            GEOMETRY + "division.py",
            "Division",
            "Keep the pixels and poses together",
            "The lens sends features from the measured image into a pinhole camera. "
            "The inverse sends each training pixel back to the original image for sampling.",
        ),
        Stop(
            GEOMETRY + "pipeline.py",
            "merge",
            "Fit overlapping groups",
            "Groups can be solved independently. A shared image or a common set of landmarks "
            "can tie their coordinate systems together. Find the tree and joint solutions.",
        ),
        Stop(
            GEOMETRY + "heights.py",
            "height_packet",
            "Encode directions inside one photograph",
            "Each pair of reference rays defines a plane through the camera. Three signed "
            "distances to these planes encode a feature direction in a local basis.",
        ),
        Stop(
            GEOMETRY + "angles.py",
            "decode",
            "Recover the angle between two details",
            "The metric converts those three coordinates back into unit rays. Rotating both "
            "rays together keeps the distance between their tips unchanged.",
        ),
        Stop(
            GEOMETRY + "patches.py",
            "angular",
            "Fit positions before restoring orientation",
            "Try three starting depth patterns. The camera centers and mark depths are "
            "constrained by angles. The final call restores the rotations in image coordinates.",
        ),
        Stop(
            GEOMETRY + "join.py",
            "synchronize",
            "Put every group in one frame",
            "Each group has an arbitrary scale, origin and orientation. The optimizer checks "
            "all measured ties, including loops missed by the initial tree.",
        ),
        Stop(
            SOLVER + "engine/core.py",
            "_adjust",
            "Refine the shared solution",
            "The Python driver writes the problem into shared memory. NORMAL builds a smaller "
            "system for cameras, BACK recovers point updates and ERROR evaluates a trial.",
        ),
        Stop(
            SOLVER + "engine/PoseWorker.cs",
            "Bind",
            "Where Python meets C#",
            "The mapping is shared by two processes. Compare this exact sequence of arrays "
            "against _Channel.__init__ before changing a shape or data type.",
        ),
        Stop(
            GEOMETRY + "health.py",
            "inspect",
            "Can two measurements predict a third?",
            "Triangulate each track using its endpoints and predict a middle observation. "
            "Poor depth counts as an error. This checks consistency within the fitted data.",
        ),
        Stop(
            GEOMETRY + "seed.py",
            "intersect",
            "Which points can initialize training?",
            "Look at the rejection codes at the bottom. A point needs positive depth, enough "
            "agreeing views and a useful change in viewing angle.",
        ),
        Stop(
            TRAINER + "evidence.py",
            "build",
            "Hand the geometry to Warpspeed",
            "One observation row describes a mark in a photo. One output row describes a "
            "Gaussian. The track IDs connect these different tables.",
        ),
    ],
)

WORKSPACE = Tour(
    "From Generate to Export",
    "docs/Architecture.md",
    [
        Stop(
            "app/window.py",
            "Studio.generate",
            "The Generate button",
            "A fresh directory receives a snapshot of the controls. The window then subscribes "
            "to status and completion signals before starting the background thread.",
        ),
        Stop(
            "app/setup_panel.py",
            "SetupPanel.job",
            "Turn the controls into a request",
            "Check how manual and estimated focal lengths are distinguished. The values "
            "returned here become the job record on disk.",
        ),
        Stop(
            "app/tasks.py",
            "Generation.run",
            "Keep the window responsive",
            "This thread starts a separate Python process. Reading the output continuously "
            "keeps a long-running solver from filling a pipe and blocking.",
        ),
        Stop(
            "app/worker.py",
            "Reconstruction.run",
            "The job controller",
            "Start here if a run stops before training. The last calls identify the order "
            "of the camera solve, the cancellation check and the trainer.",
        ),
        Stop(
            "app/worker.py",
            "Reconstruction.solve",
            "New video or existing cameras?",
            "The mode selects a new solve, an imported camera model or a previously verified "
            "dataset. The last call checks the actual inputs before a trainer starts.",
        ),
        Stop(
            "app/video_sampling.py",
            "stage_sequence",
            "Select images in presentation order",
            "Intermediate observations can bridge rapid movement. Follow the distinction "
            "between primary_count and support_count to see what reaches the trainer.",
        ),
        Stop(
            GEOMETRY + "detection.py",
            "VideoDetector.committed",
            "Measure completed frames",
            "The writer closes each JPEG before taking this path. Later images can be "
            "decoded while the extractor owns a fixed list of earlier ones.",
        ),
        Stop(
            GEOMETRY + "matching.py",
            "_capture_pairs",
            "Treat feature table IDs as local keys",
            "A database can number images in a different order than the scan. Keep each "
            "key for the audit but restore the corresponding feature columns for geometry.",
        ),
        Stop(
            "app/train_warpspeed.py",
            "_publish_checkpoint",
            "Publish a complete model",
            "The trainer finishes GPU work, writes the model, checks its size and point counts, "
            "then tells the parent that the new checkpoint can be opened.",
        ),
        Stop(
            "app/window.py",
            "Studio.model_request",
            "Swap previews without a queue of stale loads",
            "One file can be loading while another becomes available. Only the most recent "
            "pending notification matters. A final load failure must be reported.",
        ),
        Stop(
            "app/exports.py",
            "publish",
            "Save a separate copy",
            "Stage a complete file in the destination directory. Check that the selected "
            "destination has not changed since the user approved it.",
        ),
    ],
)

VIEWER = Tour(
    "Viewing and cleanup",
    "docs/Viewer.md",
    [
        Stop(
            "app/scene.py",
            "Navigation.goto",
            "Revisit a recorded camera",
            "The lens and orientation come from the selected camera. The orbit pivot is "
            "chosen separately so moving the mouse rotates around nearby scene content.",
        ),
        Stop(
            "app/gpu.py",
            "Renderer.draw",
            "Draw the saved splat",
            "This is the OpenGL display path. The GPU receives a camera, the saved model "
            "and the current style. You can move around without the original photographs.",
        ),
        Stop(
            "app/continuity.py",
            "evidence",
            "Does a broad splat belong to a surface?",
            "Inspect local spacing and agreement with neighboring planes. A connected layer "
            "can represent useful material even if one of its splats covers many pixels.",
        ),
        Stop(
            "app/gpu.py",
            "Renderer._draw_surface_layers",
            "Build evidence for this angle",
            "Trace the depth guide, visible contributions and confidence pass. These depend "
            "on which surface the current camera can see.",
        ),
        Stop(
            "assets/transfer.frag",
            "main",
            "Distinguish haze from surface color",
            "All four outputs preserve the same source alpha. A bright foreground candidate "
            "and a valid broad surface can overlap at one pixel.",
        ),
        Stop(
            "assets/display.frag",
            "main",
            "Preserve openings",
            "Nearby pixels provide confidence. Replacement color comes from the same pixel, "
            "and coverage stays unchanged. Look for the local veto and the amber highlight.",
        ),
        Stop(
            "app/scene.py",
            "selection",
            "What changes a geometry export?",
            "Edits determine which splats are visible. Optional filters and the active "
            "selection can narrow that set further. Clear view affects the display and PNG.",
        ),
    ],
)

IMPORT = "app/colmap_import/"
EXTERNAL = Tour(
    "Import a camera solve",
    "docs/COLMAP.md",
    [
        Stop(
            "app/worker.py",
            "Reconstruction._import_colmap",
            "Use a finished alignment",
            "The imported route bypasses pose estimation. Follow the path from the controls "
            "to the dataset directory. The only optional measurement step is rebuilding a seed.",
        ),
        Stop(
            IMPORT + "discovery.py",
            "inspect_model",
            "Bind each camera to its photograph",
            "Model and image names are checked before training. A different folder can contain "
            "the same filenames, so the exact raster size matters too.",
        ),
        Stop(
            IMPORT + "records.py",
            "read_images",
            "IDs can have gaps",
            "A photo and its lens have separate identifiers. Keep their association intact "
            "when sorting the rows. Unmatched feature slots matter to the reverse lookup.",
        ),
        Stop(
            IMPORT + "geometry.py",
            "Poses.from_images",
            "Turn translation into position",
            "Translation is expressed in camera coordinates. Multiply by the inverse rotation "
            "and negate it to recover the eye position. A common origin protects large coordinates.",
        ),
        Stop(
            IMPORT + "optics.py",
            "Lens.pixels",
            "Change pixels without moving the camera",
            "The image sampler goes from output pixels to source pixels. A measured feature "
            "travels the other way. Both calculations use the same lens and half-pixel convention.",
        ),
        Stop(
            IMPORT + "geometry.py",
            "_observations",
            "Follow the two-way feature link",
            "A point names a photo and a slot. That slot must name the same point. Check "
            "the complete graph before selecting a subset or assigning compact IDs.",
        ),
        Stop(
            IMPORT + "geometry.py",
            "import_points",
            "What if the export has no tracks?",
            "An untracked colored point can still initialize a Gaussian. A frustum test says "
            "where the point could appear. Its predicted pixels never count as measurements.",
        ),
        Stop(
            IMPORT + "geometry.py",
            "from_matches",
            "When only camera poses are available",
            "With no sparse cloud, triangulate freshly measured tracks. The center, orientation "
            "and lens used for each ray come from the existing camera solution.",
        ),
        Stop(
            SOLVER + "verify_export.py",
            "_check_imported_poses",
            "Read back the original pose",
            "Transform each saved center into a translation and check it against the source. "
            "This test works even when there are no observed pixels to reproject.",
        ),
    ],
)

PANORAMA = Tour(
    "Follow a 360° walk",
    "docs/Panorama.md",
    [
        Stop(
            "app/panorama/capture.py",
            "stage",
            "Start with one exposure",
            "Follow each timestamp into six overlapping views and one playback preview.",
        ),
        Stop(
            "app/panorama/operator.py",
            "Detector.finish",
            "Find the operator",
            "A downward disk lets one foreground mask cross the seam and several face edges.",
        ),
        Stop(
            "app/panorama/path.py",
            "initialize",
            "Connect adjacent rooms",
            "Short groups share landmarks and cameras. A weak join can request smaller groups.",
        ),
        Stop(
            "app/panorama/revisits.py",
            "close_loops",
            "Recognize a return",
            "Require consistent 3D evidence before merging tracks across different visits.",
        ),
        Stop(
            "app/warpspeed/exclusions.py",
            "prepare",
            "Keep hidden pixels out of training",
            "Both image scales have separate masks for pixels and for structural windows.",
        ),
    ],
)

SURFACES = Tour(
    "Spatial training and coverage",
    "docs/Spatial-training.md",
    [
        Stop(
            "app/spatial_policy.py",
            "choose",
            "Choose the layout",
            "Follow the capacity calculation and camera overlap estimate. Automatic can leave a small scan on the standard path.",
        ),
        Stop(
            TRAINER + "atlas.py",
            "Atlas.layout",
            "Pack nearby rows",
            "Each physical row retains a logical identity. Follow the two index directions and the temporary layout used during a removal vote.",
        ),
        Stop(
            TRAINER + "atlas.cu",
            "couldSee",
            "Keep boundary contributions",
            "Test a complete group against the camera, including its largest visible footprint. Ambiguous groups are projected in full.",
        ),
        Stop(
            TRAINER + "engine.py",
            "Model.project",
            "Sort by depth and logical identity",
            "Follow a tie from the sort key to its physical owner. The near-plane offset keeps the depth comparison exact on a large raster.",
        ),
        Stop(
            TRAINER + "backward.cu",
            "addGradient",
            "Add a partial reproducibly",
            "The order in which screen blocks finish used to change the sum. Each contribution now has an integer unit and an explicit range check.",
        ),
        Stop(
            TRAINER + "atlas.py",
            "Atlas.restore",
            "Restore the canonical order",
            "Before a decision involving row numbers, put all learned fields and their optimizer histories back into the same order.",
        ),
        Stop(
            TRAINER + "radiance.cu",
            "collectEvidence",
            "Vote across training cameras",
            "Each view contributes a weighted estimate of depth agreement, conflict, missing opacity and radiance behind the splat.",
        ),
        Stop(
            TRAINER + "radiance.cu",
            "finish_surface",
            "Adjust only the export",
            "Check the footprint veto, three useful views and measured support. Only the exported colors and opacity can change.",
        ),
        Stop(
            TRAINER + "export_surface.py",
            "SurfaceReview.finish",
            "Keep checkpoints independent",
            "A private buffer receives the opacity changes. Saving a checkpoint cannot silently move the next training update.",
        ),
    ],
)

EDITOR = Tour(
    "Edit a splat",
    "docs/Editor.md",
    [
        Stop(
            "app/edit_tools.py",
            "Interaction.complete",
            "Finish a brush stroke",
            "Follow a gesture from screen positions to a mask of Gaussian IDs. The active layer decides which rows can change.",
        ),
        Stop(
            "app/gpu.py",
            "Renderer.pick_ids",
            "Pick the front surface",
            "The same projected ellipses feed the color and picking passes. A pixel stores the nearest ID above the chosen opacity.",
        ),
        Stop(
            "assets/overlap.frag",
            "main",
            "Find large floaters",
            "The optional X-ray test marks an entire Gaussian if any part of its footprint touches the brush.",
        ),
        Stop(
            "app/volume_tool.py",
            "VolumeTool.release",
            "Commit one volume gesture",
            "The guide can move across many pointer events. Releasing the button creates one history entry. Only Inside and Outside change the selection.",
        ),
        Stop(
            "app/volume_gizmo.py",
            "Drag.update",
            "Resize a rotated box",
            "Follow a face drag through the calibrated lens. Movement along a local axis changes one extent and keeps the opposite face anchored unless Shift is held.",
        ),
        Stop(
            "app/edit_volume.py",
            "contains",
            "Test centers in the volume",
            "Project world points into the box frame or compare squared distances to the sphere radius. The selection and the count use the same boundary test.",
        ),
        Stop(
            "app/edit_model.py",
            "Document._install",
            "Keep selection and visibility distinct",
            "An effective mask combines individual splats and their layers. Hidden, deleted and locked splats cannot be edited.",
        ),
        Stop(
            "app/edit_model.py",
            "Document._commit",
            "Undo without full copies",
            "Changes share untouched arrays between revisions. Only an actual model or layer change triggers a save reminder.",
        ),
        Stop(
            "app/edit_transform.py",
            "Adjustment.apply",
            "Turn a selection",
            "The position, orientation and directional color move together. Look for the per-band basis rotation and the color offset on the constant coefficient.",
        ),
        Stop(
            "app/edit_file.py",
            "save_document",
            "Save an editable scene",
            "One file stores the layers and their original row order, including deleted rows. A checksum covers the payload.",
        ),
        Stop(
            "app/exports.py",
            "write_export",
            "Export just the visible result",
            "A PLY or compact SPLAT flattens the chosen rows. The writer checks the source paths and destination before publishing the completed file.",
        ),
    ],
)

AUTOMATION = Tour(
    "Generate through MCP",
    "docs/MCP.md",
    [
        Stop(
            "app/warp_mcp.py",
            "main",
            "Start without Qt",
            "The desktop and the MCP adapter share an executable. Only the automation entry point loads the isolated SDK packages.",
        ),
        Stop(
            "app/automation/adapter.py",
            "server",
            "Read a protocol request",
            "Start at the tool list. Each call has a strict input model and returns bounded structured data.",
        ),
        Stop(
            "app/automation/channel.py",
            "serve",
            "Keep a job alive across disconnects",
            "A local pipe connects short-lived clients to the owner of the worker. Each request has a fresh challenge.",
        ),
        Stop(
            "app/automation/planning.py",
            "make_plan",
            "Inspect the input",
            "Follow aliases through the approved directories, verify the requested outputs and estimate a training budget.",
        ),
        Stop(
            "app/job_spec.py",
            "build_job",
            "Use the desktop settings",
            "This function resolves both UI and automation choices into the private worker contract.",
        ),
        Stop(
            "app/automation/ledger.py",
            "Ledger.submit",
            "Handle a lost response",
            "The idempotency key and job commit together. The same request can reconnect to that job.",
        ),
        Stop(
            "app/automation/service.py",
            "Service._scheduler",
            "Dispatch once",
            "A shared GPU lease coordinates desktop, reconstruction and offscreen work.",
        ),
        Stop(
            "app/job_runner.py",
            "WorkerRun.run",
            "Own the worker",
            "The supervisor drains the private worker stream regardless of whether the submitting client is still connected.",
        ),
        Stop(
            "app/automation/artifacts.py",
            "validate_primary",
            "Check the result",
            "Require a consistent final step, native project and complete PLY before declaring success.",
        ),
    ],
)

TOURS = [TRAINING, SURFACES, CAMERAS, WORKSPACE, VIEWER, EDITOR, AUTOMATION, EXTERNAL, PANORAMA]
