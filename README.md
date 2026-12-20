# Warp

**Warp Aligns and Reconstructs Places**

Warp turns video and overlapping photos into 3D Gaussian splats on Windows. You can go from a camera roll to an editable scene in one app. If you already have camera positions from COLMAP or RealityScan, bring them in and go straight to training.

**[Download Warp.exe for Windows x64](https://github.com/HannsGrubers/Warp/releases/download/v1.15.2/Warp.exe)** · [Release notes and SHA-256](https://github.com/HannsGrubers/Warp/releases/tag/v1.15.2) · [Build from source](dev/BUILD.md)

![Warp’s editor displaying a blue and copper trefoil made from Gaussian splats](docs/editor.png)

*The editor is displaying a procedurally generated trefoil with 387,200 splats.*

## Getting started

1. Put `Warp.exe` in a writable folder with a short path. Launch it and approve the first-time setup. Warp downloads about **933 MiB** of third-party packages from PyPI and the official Brush and COLMAP releases, then verifies them against pinned SHA-256 hashes. Allow about 3 GB for setup, plus space for your scans.
2. Click **New scan** and choose a continuous video or a sequence of photos. If you're recording something new, move around it. Turning the camera from one spot gives the solver very little depth information.
3. Leave **Lens** on **Auto from matches**. Choose **Warpspeed → Preview** for a quick check, then click **Generate splat**.
4. Double-click a surface to set the orbit center. Drag to orbit, Shift-drag to pan and scroll to zoom. Press **L** to level the view.
5. Happy with the cameras? Choose **Use saved cameras** to train again with **Balanced**, **Auto Train** or a custom step budget. Warp saves the new fit in a separate folder.

The executable is unsigned. Python is included. Once setup finishes, reconstruction, training and editing run locally, including offline. The [build guide](dev/BUILD.md) also covers setup on a PC without internet access.

## What you can bring in

| Input | Where to start |
| --- | --- |
| Video or ordered photos | **New scan** estimates cameras, checks the geometry and builds a sparse cloud. [How camera solving works](docs/Camera-solver.md) |
| Stitched 360° video | Enable **Stitched 360° video** for a full 2:1 equirectangular recording. This mode is in beta. [Capture tips](docs/Panorama.md) |
| COLMAP sparse model | **File → Import COLMAP solve** accepts text or binary exports and the matching photos. [Supported cameras and folder layouts](docs/COLMAP.md) |
| Existing Gaussian PLY, SPLAT or Warp project | **Open splat** goes straight to the [viewer](docs/Viewer.md) and [editor](docs/Editor.md). |

## Training and editing

**Warpspeed** is Warp’s CUDA trainer. It uses the reconstructed points to estimate the initial shape of each splat and keeps measured depth available during training. **Auto Splat** manages the splat count within your limit. **Auto Train** checks progress periodically and can stop early. You can also set an exact step count or choose [Brush](https://github.com/ArthurBrussee/brush) for supported workflows.

Warp uses [COLMAP](https://github.com/colmap/colmap) for feature extraction and matching on ordinary scans. Warp’s camera solver places and refines the cameras. See [Warpspeed](docs/Warpspeed.md) and [spatial training](docs/Spatial-training.md) for the implementation.

In **Edit**, press **B** to brush over stray splats or **X** to select inside or outside a movable box or sphere. **Ctrl+S** saves an editable `.warpedit` document with layers. **Export** writes a Gaussian PLY or compact SPLAT for other viewers.

To keep the cameras, training photos and model together, preserve the entire [project folder](docs/Project-format.md). A standalone PLY is enough for viewing. A dataset export includes photographs, so check its contents before sharing it.

## System requirements

- 64-bit Windows with .NET Framework 4.8 and an OpenGL 4.3 or newer driver.
- An NVIDIA GPU with a compatible CUDA driver for Warpspeed. The full workflow was tested on an RTX 4060 Ti with 16 GB of VRAM. Memory use depends on image resolution, camera count and the splat limit.
- Brush has its own GPU requirements. Choosing Brush does not change the camera pipeline.

## Local automation

Open **Run → MCP workflows** to create a profile, start the job host and copy the configuration for a Model Context Protocol client. The same executable can plan, run, monitor and export jobs without a desktop window. Each profile limits which input and output folders a client can use.

[Connect an MCP client](docs/MCP.md) · [Python example](dev/mcp/run_capture.py) · [Source guide](docs/Architecture.md)

## License

Warp’s original code is available under the [MIT License](LICENSE). Third-party libraries, tools and model weights retain their own licenses. See the [third-party notices](THIRD_PARTY_NOTICES.md).
