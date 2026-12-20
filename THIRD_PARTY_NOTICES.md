# Third-party software and files

The [MIT License](LICENSE) covers Warp's original code. The components listed below retain their respective licenses. The [notice index](notices/index.html) is also available from **Help → Third-party notices** in the desktop app.

## Included in the distribution

- The executable includes the [Windows embeddable distribution of CPython 3.12.10](https://www.python.org/downloads/release/python-31210/). Warp sets the module search path in `python312._pth` for its private runtime and adds a Qt configuration file. See the [Python license and acknowledgments](notices/licenses/CPython-3.12.10/LICENSE.txt).
- The source and executable contain the unmodified [PP-HumanSeg model from OpenCV Zoo](https://huggingface.co/opencv/human_segmentation_pphumanseg/tree/e876e63603f6c65c1a22576bfd5fc7c07ecf9eb9). Copyright © 2021 PaddlePaddle Authors. The weights are provided under [Apache License 2.0](app/panorama/PP-HumanSeg-LICENSE.txt). Warp uses them locally when operator exclusion is enabled for a stitched panorama.

## Installed separately

First setup uses the URLs, byte sizes and SHA-256 digests in [dev/runtime.lock.json](dev/runtime.lock.json). An offline installation reads copies of those same archives. Their redistribution terms apply independently of Warp's license.

| Component | Purpose | Terms and source |
| --- | --- | --- |
| COLMAP 4.2.1 | Feature extraction and matching | [BSD notice](notices/upstream/COLMAP-4.2.1/COPYING.txt) · [Release](https://github.com/colmap/colmap/releases/tag/4.2.1) |
| Brush 0.3.0 | Alternate training engine | [Apache 2.0](notices/upstream/Brush-0.3.0/LICENSE.txt) · [Release](https://github.com/ArthurBrussee/brush/releases/tag/v0.3.0) |
| PySide6 Essentials and Shiboken6 | Qt desktop interface | [Qt for Python licensing](https://doc.qt.io/qtforpython-6/licenses.html) · [Qt source](https://code.qt.io/cgit/) |
| NumPy, SciPy, OpenCV, PyAV and Pillow | Image, video and numerical operations | [Package notices](notices/licenses/) · [FFmpeg licensing](https://ffmpeg.org/legal.html) |
| ModernGL and glcontext | OpenGL rendering | [ModernGL](https://github.com/moderngl/moderngl) · [glcontext](https://github.com/moderngl/glcontext) |
| CuPy, CUDA Pathfinder and NVIDIA CUDA libraries | GPU training and kernel compilation | [CuPy](https://github.com/cupy/cupy) · [NVIDIA CUDA terms](https://docs.nvidia.com/cuda/archive/12.9.1/eula/index.html) |
| MCP Python SDK and dependencies | Local workflow interface | [Python SDK](https://github.com/modelcontextprotocol/python-sdk) · [Package notices](notices/licenses/) |

Some archives include additional numerical, codec, runtime and graphics libraries. Preserved [license files](notices/licenses/) and [supplementary upstream notices](notices/upstream/) are provided for reference. Consult the original distributions for the applicable terms before redistributing an installed runtime or an offline cache.
