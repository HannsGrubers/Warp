# Import a COLMAP camera solve

Use this route if you already aligned a scene in RealityScan, COLMAP, Spirula Studio or another application that exports a COLMAP sparse model. Warp uses the supplied camera poses throughout training. You can keep your manual alignment, select a training resolution and run Warpspeed directly.

## In the desktop app

1. Export the registration as **COLMAP** with its matching photographs. Include the sparse points if available. An undistorted PINHOLE export is the simplest option when the source application offers one.
2. Choose **File → Import COLMAP solve…** or press **Ctrl+Shift+M**. Select the export folder. You can also drop the folder or one of its model tables onto Warp.
3. If several components exist, choose the one you want. If the photos are separate, choose the directory relative to which the image names were recorded. Use **Change photo folder…** to override an automatically detected location.
4. Check the registered count, lens models and target dimensions. **Review selected views** shows the original image IDs and names. The source preview shows original pixels. Training and the camera timeline use the calibrated copies.
5. Keep **Build seed from photos** off to use the existing points. Leave **Seed limit** at **Splat limit** for the largest seed allowed by the job, or lower it to leave room for growth.
6. Select **Warpspeed**, choose a preset and click **Generate splat**. **Inspect → Reconstruction** shows the number of imported cameras, corrected photos, initial points and measured links.

The application writes into a new Warp project and leaves the original export untouched. Once the import has been verified, **Run → Retrain open project** works on the copied training set. You can move the original COLMAP export after that.

## Folder layouts

Both text and little-endian binary models are supported. Keep all tables in the same encoding within one component. If a directory contains both, folder import prefers binary. Drop a specific table to select its encoding.

```text
Typical project                       Flat export
survey/                               survey/
  images/                               cameras.txt
    left/0001.jpg                       images.txt
    right/0001.jpg                      points3D.txt
  sparse/                               photo 001.jpg
    0/                                  photo 002.jpg
      cameras.bin
      images.bin
      points3D.bin
```

A `sparse/` directory containing the tables directly is also valid. The files can live separately from the photographs. Use the intended photo root, with any nested folders preserved. Warp checks every registered path and calibrated image size. Only registered photographs are considered. Files absent from the registration are ignored.

- `cameras` defines the lens models, focal lengths, principal points and image dimensions.
- `images` identifies the photos and their world-to-camera poses. The optional feature rows are indexed from zero. Per-image poses already define the placement of rig photographs. Warp does not reconstruct the rig hierarchy.
- `points3D` supplies world coordinates and color, and can include measured tracks.
- Extract a dataset ZIP before importing its folder. A RealityScan project file, PLY alone, `database.db` or `transforms.json` is a different type of input.

## What the trainer receives

| What the export contains | What Warp does |
| --- | --- |
| Cameras, photographs, colored points and measured tracks | Reuse supplied XYZ and RGB. Validate linked pixels against the imported lenses and poses. Use reliable measurements for ongoing depth guidance. |
| Cameras, photographs and colored points with no image tracks | Initialize from the geometry and color. Project points only to test whether they fall in at least two selected camera frusta. Leave their depth confidence at zero. |
| A mixture of linked and untracked points | Apply the corresponding rule to each point. Only actual measurements contribute to the guidance grids. |
| Cameras and photographs with no points file or an empty model | Enable **Build seed from photos**. Extract and match features, then triangulate with the imported lenses and poses fixed. This takes extra time. |
| A usable cloud that you prefer to replace | Check **Build seed from photos** explicitly to build a fresh measured seed while preserving the camera placement. |

Warp never runs its camera estimator, bundle adjustment or a COLMAP mapper on this route. With a supplied cloud and the rebuild option off, it also skips feature extraction and matching. A missing or damaged reference stops the job. A trackless export provides no image measurements with which to check the visual accuracy of the alignment.

### Fixed poses and changing pixels

The cameras use the COLMAP convention. For world point `X`, rotation `R` and translation `t`, camera coordinates are `R X + t`. The optical center is `C = −Rᵀ t`. Quaternions store the scalar first. Numeric IDs can be sparse and unordered.

Each camera keeps its own calibration. The trainer uses one raster size. Warp scales each input down to fit the long-edge setting, then uses the minimum width and minimum height of the selected rasters. Different aspect ratios can therefore change the horizontal and vertical scales independently. Focal lengths, principal points and measured feature positions receive the corresponding axis scales. With very different cameras, check the common size before starting.

| Source model | Treatment |
| --- | --- |
| `SIMPLE_PINHOLE`, `PINHOLE` | Direct projection. Unchanged compatible RGB JPEG and PNG inputs can be copied exactly. |
| `SIMPLE_RADIAL`, `RADIAL`, `OPENCV`, `FULL_OPENCV` | Rectify the photos and the measured pixels with the supplied distortion coefficients. |
| `SIMPLE_RADIAL_FISHEYE`, `RADIAL_FISHEYE`, `OPENCV_FISHEYE` | Map the calibrated fisheye sensor to a forward pinhole. This can discard peripheral coverage. |

The importer keeps the optical axis fixed. It can narrow the field of view to avoid invalid borders. The new pinhole parameters are derived from the supplied lens and the raster mapping. No lens fitting occurs. First-pixel centers are (0.5, 0.5) in COLMAP and (0, 0) in OpenCV. [optics.py](../app/colmap_import/optics.py) handles this conversion in both directions.

Use a pre-rectified PINHOLE export for unsupported models such as FOV and thin-prism lenses. There is no direct equirectangular 360° training or support for arbitrary circular sensor masks. Importing a calibrated fisheye model is separate from estimating a lens from a raw fisheye video.

### Large or georeferenced jobs

- Warpspeed accepts **12 to 3,000 selected imported views**, up to 1,920 pixels on the long edge and a maximum of 5,500,000 splats with [spatial training](Spatial-training.md). The imported seed keeps its own two-million-point limit. Presets and Auto Train require at least one step per selected image. An explicitly short Custom run can stop partway through the first shuffle. Data prepared by Warp’s ordinary camera solver retains its original 600-view Warpspeed limit.
- **Views** defaults to the registered count or 3,000, whichever is smaller. A lower value samples evenly in ascending image ID order with both endpoints. Check the selected set when IDs do not follow capture order. The importer still expects the complete referenced photo collection.
- The VRAM estimate includes image storage, training buffers and the splat budget. When needed, spatial training can keep all decoded photos in system memory and stage four at a time on the GPU. Actual free GPU memory is checked before training. Lower **Long edge** first if you want to preserve camera coverage. Larger solves may need a smaller view subset or separate components.
- If eligible points exceed **Seed limit**, Warp takes a repeatable sample of point IDs. It retains the accepted observations of each chosen point. The original point cloud is never rewritten. At least 32 usable points must remain.
- Some world coordinates are too far from zero to retain local precision on the GPU. When the absolute median camera location exceeds 1,000 times the camera path radius, the importer subtracts one common origin from cameras and geometry. It preserves scale and orientation. Add `world_offset` from `cameras.npz` to local coordinates to recover the original frame. The same three values are included in the camera CSV. A standalone PLY cannot describe this offset.

## Verify a camera import

[records.py](../app/colmap_import/records.py) reads the original IDs, feature slots and image names. [geometry.py](../app/colmap_import/geometry.py) checks both directions of each observation before remapping indices. A measured link must have positive depth, remain inside the image and agree within 3 horizontal-focal-equivalent pixels. If several distinct features in one photo point to the same landmark, the closest valid measurement counts once. Two-view points may initialize geometry. Continuing depth supervision requires at least four agreeing camera observations and the other [Warpspeed confidence checks](Warpspeed.md).

[The verifier](../app/solver/verify_export.py) rereads the staged binary tables, checks the new image hashes, and verifies that the saved positions reconstruct the source translations and orientations. It distinguishes genuine zero-length tracks from broken reciprocal links.

| Project file | Use |
| --- | --- |
| `scene/colmap.json` | Original lens parameters, per-view quaternions and translations, original names, staged names, offsets, filtering and sampling counts |
| `scene/coverage.csv` | Every original image ID, camera ID, source photo name, selection status and retained link count |
| `scene/cameras.npz` and `scene/cameras.csv` | Final pinholes, original IDs and a shared world offset |
| `scene/seed.npz` | Selected points and color. `colmap_point_id` records original point IDs for supplied clouds. |
| `scene/input` | Staged training photos and their matching PINHOLE sparse model |
| `scene/verified.json` | Counts, sparse-file hashes and worst reprojection error. The error is null when no image observations exist. |

Use **Export → Training dataset** for pinholes paired with their corrected images. Keep the project or export the camera files to retain source ID and world-offset information.

## Troubleshooting

- **Missing pictures or unexpected sizes.** Check that the photo root matches the image names, including subdirectories. Use the exact original or undistorted photos for the selected calibration. The importer reads stored pixels without applying a separate EXIF rotation.
- **Mix of text and binary files.** Re-export one complete set together. A directory of unrelated reconstructions cannot be merged into one coordinate frame.
- **Invalid observation links.** Restore tables from the same export. If the camera records and photographs are sound, explicitly rebuilding the seed skips the supplied point table.
- **No usable seed.** Confirm the selected views overlap and that the export uses the correct coordinate convention. A camera-only input needs visible parallax and texture for triangulation.
- **Unsupported file path.** Supply relative names inside the photo root, using JPEG, PNG, TIFF, BMP or WebP. Absolute paths, parent traversal and links escaping that root are refused.

## Prepare a dataset without training

[import_colmap.py](../app/import_colmap.py) can convert and validate a sparse model without opening the desktop. After [building and preparing the runtime](../dev/BUILD.md), start in the checkout directory and set the input and output paths.

```powershell
$package = Get-Content -Raw .\build\package.json | ConvertFrom-Json
$runtime = Join-Path .\Release $package.runtime
& (Join-Path $runtime 'runtime\python.exe') -B (Join-Path $runtime 'app\import_colmap.py') $modelFolder `
    --images $photoFolder --out $newOutputFolder --long-edge 1920
```

Omit `--images` for automatic discovery. Optional switches include `--views`, `--max-points`, `--rebuild` and `--colmap` for a feature tool path. Run `--help` for details. This command writes a verified dataset. The desktop Generate action also trains a splat and creates `project.warp`.
