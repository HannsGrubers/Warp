"""Choose a training layout using a sample of the verified camera views.

Only verified training seeds and cameras enter the estimate. The ordinary
trainer is faster on small scans and when most of the model is in each frame.
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

from fit_options import MAX_POINTS

MODE_NAMES = {"auto": "Automatic", "force": "Always tile", "off": "Off"}
LEGACY_LIMIT = 2_000_000
MIN_SAVINGS = 250_000
MAX_SHARE = 0.55


def memory_cap(slots, pixels, views, *, stream=False, checkpoint=False, masked=False):
    """Estimate peak GPU bytes for one scene including the viewer and sorting.

    A checkpoint still needs all Adam moments while the appearance solver is
    running. A final-only export can give that memory back. An RGB cache
    changes the photo cost only. Depth, masks and every live row stay resident.
    """
    bytes_per_slot = 2484 if checkpoint else 1796
    per_pixel = (0.4 if stream else 3.4) + (0.32 if masked else 0)
    return int(bytes_per_slot * slots + per_pixel * views * pixels + 136 * pixels + 1536 * 1024**2)


def visibility(scene: Path, shape):
    """Estimate view overlap, not visibility after occlusion. No output is scored here."""
    import numpy as np

    with np.load(scene / "seed.npz", allow_pickle=False) as src:
        picks = np.flatnonzero(src["why"] == 0)
        if not len(picks):
            raise ValueError("No accepted landmarks.")
        ids = picks[np.rint(np.linspace(0, len(picks) - 1, min(4096, len(picks)))).astype("i4")]
        points = np.ascontiguousarray(src["xyz"][ids], dtype="f")
    with np.load(scene / "cameras.npz", allow_pickle=False) as src:
        n = len(src["C"])
        views = np.rint(np.linspace(0, n - 1, min(n, 48))).astype("i4")
        centers = src["C"][views].astype("f")
        rotations = src["R"][views].astype("f")
        f = np.column_stack([src["f"][views], src["fy"][views]]).astype("f")
        pp = np.broadcast_to(src["pp"], (n, 2))[views].astype("f")
    xyz = np.einsum("nij,nkj->nki", rotations, points[None] - centers[:, None])
    uv = xyz[:, :, :2] * f[:, None, :] + pp[:, None, :] * xyz[:, :, 2:]
    h, w = shape
    inside = (
        (xyz[:, :, 2] > 0)
        & (uv[:, :, 0] > 0)
        & (uv[:, :, 1] > 0)
        & (uv[:, :, 0] < w * xyz[:, :, 2])
        & (uv[:, :, 1] < h * xyz[:, :, 2])
    )
    return float(inside.mean())


def choose(
    scene,
    shape,
    views,
    limit,
    slots,
    steps,
    requested="auto",
    free=None,
    cache="auto",
    checkpoint=False,
    masked=False,
):
    """Estimate amortized savings using only the current verified training set."""
    start = perf_counter()
    if requested not in MODE_NAMES or cache not in ("auto", "resident", "stream"):
        raise ValueError("Choose a valid spatial mode and photo cache policy.")
    if limit > MAX_POINTS:
        raise ValueError("Warpspeed supports up to 5,500,000 splats.")
    if limit > LEGACY_LIMIT and (requested == "off" or slots is None):
        raise ValueError("For a limit over 2,000,000 turn on Auto Splat and spatial tiles.")
    ratio = None
    if requested == "off" or slots is None:
        use, reason = False, "standard settings"
    elif requested == "force":
        use, reason = True, "explicit request"
    elif slots > LEGACY_LIMIT:
        use, reason = True, "expanded model capacity"
    elif slots < MIN_SAVINGS or steps <= 1250:
        use, reason = False, "small allocation or short run"
    else:
        ratio = visibility(Path(scene), shape)
        use = ratio <= MAX_SHARE and slots * (1 - ratio) >= MIN_SAVINGS
        reason = "sparse camera coverage" if use else "too little geometry outside the view"
    pixels = int(shape[0]) * int(shape[1])
    required = None
    stream = False
    if use:

        def budget(stream):
            return memory_cap(
                slots, pixels, views, stream=stream, checkpoint=checkpoint, masked=masked
            )

        needed = budget(False)
        stream = cache == "stream" or (
            cache == "auto"
            and (
                (views * pixels * 3 > 2 * 1024**3 and slots >= 3_500_000)
                or (free is not None and needed > free)
            )
        )
        required = budget(True) if stream else needed
    return dict(
        mode=requested,
        tiled=use,
        reason=reason,
        visible_fraction=ratio,
        slots=slots,
        stream=stream,
        estimated_bytes=required,
        selection_seconds=perf_counter() - start,
    )
