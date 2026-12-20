"""Prepare the training session once. Keep depth grids resident and optionally stage RGB through four GPU slots.

The verified manifest order links images, cameras and feature tracks. The
random camera order is a sequence of indices into that shared order.
"""

import hashlib
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as now

import cv2 as cv
import numpy as np

from studio_config import json_read as get

from .background import propose
from .data import cameras, photos
from .engine import Model, cp, sync
from .evidence import build


def gpu_state():
    """Read free MiB, Celsius and utilization for the first GPU reported by nvidia-smi."""
    probe = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.free,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return [float(value) for value in probe.stdout.splitlines()[0].split(",")]


def load_images(scene, *, stream=False):
    """Decode in parallel into a preallocated RGB8 tensor in manifest order.

    Keep the queue bounded. A long high-resolution scan can otherwise retain
    an entire second decoded copy of the dataset in host memory.
    """
    files = photos(scene)
    manifest = get(scene / "images.json")
    height, width = manifest["shape"]
    hashes = manifest["hashes"]

    def decode(index):
        encoded = files[index].read_bytes()
        if hashlib.sha256(encoded).hexdigest() != hashes[index]:
            raise ValueError("A training image changed before fitting.")
        bgr = cv.imdecode(
            np.frombuffer(encoded, "u1"), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION
        )
        if bgr is None or bgr.shape != (height, width, 3):
            raise ValueError("Invalid training image dimensions.")
        # Native channel swap produces the contiguous RGB bytes needed by CUDA.
        return cv.cvtColor(bgr, cv.COLOR_BGR2RGB)

    from .photo_cache import PhotoCache, available_ram

    size = len(files) * height * width * 3
    if stream and size + 5 * 1024**3 > available_ram():
        raise MemoryError("Insufficient RAM for the decoded training photos and working buffers")
    storage = np if stream else cp
    images = storage.empty((len(files), height, width, 3), "u1")

    def commit(slot, rgb):
        if stream:
            images[slot] = rgb
        else:
            images[slot].set(rgb)

    # Scale down the bounded decode queue on large frames. Never hold
    # a second full training set on the CPU.
    workers = min(8, max(2, 32_000_000 // (height * width)))
    with ThreadPoolExecutor(workers) as pool:
        queue = deque()
        for index in range(len(files)):
            queue.append((index, pool.submit(decode, index)))
            if len(queue) >= workers + 4:
                slot, pending = queue.popleft()
                commit(slot, pending.result())
        while queue:
            slot, pending = queue.popleft()
            commit(slot, pending.result())
    sync()
    return PhotoCache(images) if stream else images


def create(scene, cap, supervision, bootstrap=True, *, stream=False):
    """Initialize geometry, compile kernels and upload photos before the first step."""
    started = now()
    # Compile on the same device as the learner. Loading the photos is
    # independent of the module, and the CPU can prepare surface priors at
    # the same time. Join both workers before constructing a training model.
    from .engine import module

    def prepare_kernels(device):
        begin = now()
        with cp.cuda.Device(device):
            module().get_function("project").attributes["num_regs"]
        return now() - begin

    with ThreadPoolExecutor(2) as pool:
        geometry = pool.submit(build, scene, enable=supervision)
        compilation = pool.submit(prepare_kernels, cp.cuda.Device().id)
        images = load_images(scene, stream=stream)
        decode_seconds = now() - started
        points, sh, guide, depth_grids, report = geometry.result()
        wait_start = now()
        report["compile_wall"] = compilation.result()
        report["compile_wait"] = now() - wait_start
    overlap_seconds = now() - started
    if not np.isfinite(points).all() or not np.isfinite(guide).all():
        raise ValueError("Non-finite initialization")
    phase_start = now()
    camera_rows = cameras(scene)
    model = Model(points, sh, cap)
    model.training(guide)
    gpu_depths = cp.asarray(depth_grids) if depth_grids is not None else None
    # Querying a function forces compilation here, before the per-view timer starts.
    for kernel_name in (
        "project",
        "forward",
        "backward",
        "objective",
        "optimize",
        "split",
    ):
        model.kernel(kernel_name).attributes["num_regs"]
    sync()
    compilation_seconds = now() - phase_start
    phase_start = now()
    source_masks = None
    manifest = get(scene / "images.json")
    if "exclusions" in manifest or (scene / "exclusions.bin").exists():
        from .exclusions import prepare

        model.exclusions, source_masks = prepare(scene, manifest)
        report["masked_views"] = len(model.exclusions)
    mask_seconds = now() - phase_start
    phase_start = now()
    spherical = (scene / "panorama.json").is_file()
    if bootstrap and spherical:
        from .spherical_fill import extend

        extend(scene, model, camera_rows, images, source_masks, report)
    # The trainable backdrop is added before reserving any export-only coverage slots.
    backdrop_count = (
        propose(model, camera_rows, images, excluded=source_masks, spherical=spherical)
        if bootstrap
        else 0
    )
    sync()
    report.update(
        shader=compilation_seconds,
        image_seconds=decode_seconds,
        geometry_and_images_wall=overlap_seconds,
        mask_seconds=mask_seconds,
        backdrop_s=now() - phase_start,
        backdrop=backdrop_count,
        setup=now() - started,
        resident_gpu_mb=cp.get_default_memory_pool().used_bytes() / 1e6,
    )
    return model, camera_rows, images, gpu_depths, report


def camera_order(view_count, steps, seed=42):
    """Stream the same seeded permutations for a one-step preview or a long Custom run.

    Only the current pass is resident. A change in the requested stop time
    cannot change which cameras trained the shared prefix of two runs.
    """
    if view_count <= 0 or steps < 0:
        raise ValueError("Invalid training length or camera count.")
    rng = np.random.default_rng(seed)
    for start in range(0, steps, view_count):
        yield from rng.permutation(view_count)[: steps - start]


def order_for(view_count, steps, seed=42):
    """Materialize a short order for diagnostics. Production uses camera_order."""
    return np.fromiter(camera_order(view_count, steps, seed), dtype=np.int64, count=steps)
