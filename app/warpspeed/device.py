"""Local GPU runtime. Only the training child imports CuPy and initializes CUDA."""

import os
import sys

from studio_config import BASE, ROOT

DEPS = ROOT / "gpu"
if not (DEPS / "cupy").is_dir():
    raise RuntimeError("Warpspeed libraries are missing. Re-extract Warp or select Brush.")
sys.path.insert(0, str(DEPS))
cache = BASE / "Cache" / "Warpspeed"
cache.mkdir(parents=True, exist_ok=True)
os.environ.update(
    CUDA_PATH=str(DEPS / "nvidia/cuda_runtime"),
    CUPY_CACHE_DIR=str(cache / "cupy"),
    CUDA_CACHE_PATH=str(cache / "cuda"),
    TEMP=str(cache),
    TMP=str(cache),
)
# Retain the registration handles. Releasing them removes the DLL search path.
dlls = [os.add_dll_directory(str(DEPS / "nvidia/cuda_runtime/bin"))]
import cupy as cp  # noqa: E402 - the DLL directory above must be registered first.


def smoke():
    """Compile the shipped kernels and run a tiny render, derivative and sorting check."""
    import numpy as np

    from .engine import Model
    from .radiance import module
    from .scales import enable

    points = np.zeros((2, 12), "f")
    points[:, 8] = 1.0
    points[:, 2] = 1.0
    points[:, 4:7] = -3
    model = Model(points, np.zeros((48, 2), "f"), world=1.0)
    enable(model)
    module().get_function("solve_color")
    camera = np.array(
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 32.0, 32.0, 16.0, 16.0], "f"
    )
    prediction = model.forward(camera, 32, 32)
    model.backward(model.objective(cp.zeros((32, 32, 3), "u1")))
    assert float(prediction[16, 16, 0]) > 0.1 and bool(
        cp.all(cp.isfinite(model.projected_gradients))
    )
    assert int(cp.sort(cp.array([3, 1, 2], dtype=cp.int32))[0]) == 1
    return f"Warpspeed · CUDA {cp.cuda.runtime.runtimeGetVersion()} · CuPy {cp.__version__} · SM {cp.cuda.Device().compute_capability}"
