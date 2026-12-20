# Stitched 360° video

This beta input mode turns a single moving equirectangular video into an ordinary Warp project. It works locally. Warpspeed learns one static scene.

## Capture and import

1. Export a level, monoscopic **2:1 equirectangular** MP4 or other supported video. Two circular fisheye images side by side still need stitching. Warp cannot convert raw .insv captures. Use the original camera software to stitch them first.
2. Walk through the space. Move steadily and slow down at doorways. Give the camera a view of both spaces as you pass through. Pure rotation on a tripod supplies no depth baseline.
3. Choose **Video or photos**. A spherical video tag selects **Stitched 360° video** automatically for a 2:1 video. Turn the option on manually for a 2:1 panorama without the tag, or off for a flat recording.
4. Set the time interval and **Positions**. The control counts physical exposures. Each position produces six synchronized, overlapping square views. **Face limit** caps each square. A 3840 × 1920 source normally gives 1152 × 1152 views and a 1920 × 960 source gives 576 × 576. Check the displayed VRAM estimate.
5. For a handheld scan leave **Exclude camera operator and pole** on. It runs the bundled [OpenCV Zoo person model](../notices/index.html) locally. It also accounts for an existing dark mask at the bottom of some camera exports. Disable it if a nearby stationary object is being excluded.
6. Choose **Generate splat**. Warpspeed is selected for panorama projects and their retries. The limit is 12–500 positions. Choose at least six training steps per position so every direction gets an update. More updates per direction usually help. For long walks try **Auto Train** or choose an exact **Custom** length. The progress checks sample all six directions and exclude masked pixels. A Custom run shorter than the number of faces can stop before the first pass is complete.

If a turn fails, include more positions or shorten the continuous interval. Cuts, fast spins, motion blur, reflective walls and bad stitches can defeat camera recovery. Low detail on featureless surfaces, shadows from the operator and moving pedestrians may remain. Warp cannot recover surfaces that no camera saw.

## Review and reuse

- Press **Space** to follow the forward direction of the source video, once per physical exposure. This timeline is for viewing. The training camera files still contain all six directions per position.
- Under **Inspect**, check the position count, number of camera groups, verified revisit links and masked fraction. A face with no sparse features can still train when the other faces constrain the shared pose.
- **Export → View coverage** lists time, face and verified landmark count. CSV and NPZ camera exports use the calibrated perspective cameras. The per-exposure playback path is in `scene/panorama.npz`.
- **Use saved cameras** copies the image hashes, calibration, seed, masks and playback data. This avoids a new camera solve.
- Operator exclusion affects optimization. The stored images and ordinary COLMAP ZIP still show the source pixels, including any people in them. The ZIP does not convey Warp's trainer-specific masks. Review exports before sharing.

## Implementation

[Capture](../app/panorama/capture.py) uses actual presentation timestamps. [Heading estimation](../app/panorama/heading.py) shifts the panorama seam by whole pixels to reduce large turns between adjacent views. The inverse shift is recorded. Every [face](../app/panorama/projection.py) has a 100° field of view. The calibration maps all six faces into a common sphere with a single optical center.

[Operator detection](../app/panorama/operator.py) combines overlapping perspective predictions on a disk around the downward pole. Nearby time samples, attachment to the camera, paired radial edges and an existing camera matte help separate a person and pole from the rest of the scene. [Packed masks](../app/panorama/masks.py) are reprojected with the same seam shift and face directions as the photographs.

[Tracking](../app/panorama/tracks.py) checks each feature in both directions and guards the mask boundary. The [path solver](../app/panorama/path.py) uses a single angular group for short loops with abundant shared tracks. Longer walks use overlapping groups with adaptive spans. The groups are tied together by shared landmark IDs, camera centers and orientations. A disconnected join receives one bounded set of shorter group proposals. The solver must place every requested position in one connected component.

[Joint adjustment](../app/panorama/adjust.py) sends signed 3D bearings to the angular worker. [Revisit detection](../app/panorama/revisits.py) proposes distant image pairs from upright strips. It tests mutual local feature matches and 3D agreement, then merges compatible track IDs. Conflicting observations at a single time cannot be merged. The adjusted solution must retain local support.

[Seed export](../app/panorama/dataset.py) triangulates once more using the final poses. The [binary verifier](../app/solver/verify_export.py) checks six directions, one center per instant, playback orientation, image and mask hashes, positive depth, reciprocal links and reprojection bounds. No retained sparse observation may fall in an excluded pixel.

[Warpspeed](Warpspeed.md) excludes hidden targets from both image scales, overlapping structural windows, depth derivatives, visibility statistics, background initialization and the final color pass. [Sparse coverage initialization](../app/warpspeed/spherical_fill.py) can propose a bounded number of additional trainable splats when a long path has few points per position. It tests nearby ranges against at least two more physical cameras. These samples have no measured landmark status and never enter the solve or depth guidance. The final PLY includes the resulting learned splats within the requested cap.

The project keeps `scene/panorama.json` for sampling and stage times, `scene/panorama-solve.json` for the group graph and revisit diagnostics, and `scene/exclusions.bin` for packed exclusions when enabled. Camera scale is relative.
