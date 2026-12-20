"""One temporary camera panel tests nested removals before changing model state."""

import numpy as np

from .engine import cp, module

CUTS = (0, 5, 10, 20, 30, 40, 50)


def probe():
    """Reuse the trainer's compiled CUDA module and projection arithmetic."""
    return module().get_function("test_cuts")


def camera_panel(n, panorama, desired=24):
    count = min(n, desired)
    if not panorama:
        return np.rint(np.linspace(0, n - 1, count)).astype(np.int32)
    # Spread times over the entire sequence, cycling through all six headings.
    time = np.rint(np.linspace(0, n // 6 - 1, count)).astype(np.int32)
    return time * 6 + np.arange(count, dtype=np.int32) % 6


def test(fit, order):
    model = fit.model
    n = model.count
    output = n + fit.log["completion"]["count"]
    levels = np.full(n, len(CUTS), np.uint8)
    counts = [0]
    for j, cut in enumerate(CUTS[1:], 1):
        num = min(output - output * (100 - cut) // 100, len(order))
        levels[order[counts[-1] : num]] = j
        counts.append(num)
    ids = cp.asarray(levels)
    selected = camera_panel(len(fit.cameras), fit.panorama)
    h, w = fit.images.shape[1:3]
    data = cp.zeros((len(selected), len(CUTS), 12), dtype="i8")
    i = np.int32
    kernel = probe()
    for j, cam in enumerate(selected):
        model.project(fit.cameras[cam], w, h, 3)
        mask = model.exclusions.get(cam)
        kernel(
            model.tiles,
            (64,),
            (
                model.projected,
                model.sort_keys,
                model.tile_ranges,
                i(w),
                i(h),
                fit.images[cam],
                mask.pixel if mask is not None else cp.uint64(0),
                ids,
                data,
                i(j),
                i(j % 3),
                i((j // 3) % 3),
            ),
        )
    return describe(data.get().astype("f8") * (2.0**-24), counts, selected, output)


def describe(arr, counts, selected, output):
    assert np.isfinite(arr).all()
    ok = (arr[:, 0, 0] >= 256) & (arr[:, 0, 6] >= 128)
    x = arr[ok]
    summary = []
    if len(x):
        for j, cut in enumerate(CUTS):
            d = x[:, j, :]
            db = 10 * np.log10(np.maximum(d[:, 1], 1.0e-8) / np.maximum(x[:, 0, 1], 1.0e-8))
            gain = 100 * (d[:, 8] / np.maximum(x[:, 0, 8], 1.0e-8) - 1.0)
            holes = 100 * d[:, 3] / d[:, 0]
            loss = d[:, 7] / d[:, 6]
            summary.append(
                dict(
                    percent=cut,
                    removed=counts[j],
                    count=output - counts[j],
                    db=float(db.mean()),
                    tail=float(np.percentile(db, 90)),
                    color_change=float(np.mean(d[:, 2] / d[:, 0])),
                    new_holes=float(holes.mean()),
                    hole_tail=float(np.percentile(holes, 90)),
                    opacity2=float(np.mean(d[:, 4] / d[:, 0])),
                    contrast=float(loss.mean()),
                    contrast_tail=float(np.percentile(loss, 90)),
                    changed_edges=float(np.mean(d[:, 11] / d[:, 6]) * 100),
                    error=float(gain.mean()),
                )
            )
    return dict(panel=selected.tolist(), usable=int(ok.sum()), choices=summary)
