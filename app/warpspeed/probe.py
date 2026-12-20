"""Measure the same views at successive points of one fit, without a gradient update."""

from pathlib import Path

import numpy as np


def view_panel(count, panorama):
    """Spread a small panel across the capture. Never sample one repeated cubemap face."""
    if count < 1 or (panorama and count % 6):
        raise ValueError("Invalid camera count for progress monitoring.")
    if count <= 24:
        return tuple(range(count))
    if panorama:
        # Four rounds of all six directions. Change direction within each
        # time band to avoid taking six near-identical samples in a row.
        positions = count // 6
        return tuple(6 * ((2 * i + 1) * positions // 48) + (i % 6) for i in range(24))
    return tuple((2 * i + 1) * count // 48 for i in range(24))


class Probe:
    """Read a small, deterministic panel only between completed optimizer updates."""

    def __init__(self, learner, panorama):
        from .device import cp

        self.indices = view_panel(len(learner.cameras), panorama)
        height, width = learner.images.shape[1:3]
        self.blocks = ((width // 4) * (height // 4) + 255) // 256
        self.sums = cp.empty((len(self.indices), self.blocks, 4), "f4")
        code = Path(__file__).with_suffix(".cu").read_text(encoding="utf8")
        self.sample = cp.RawKernel(code, "sample_progress", options=("--std=c++17",))

    def measure(self, learner):
        """Return RGB PSNR, luma edge error and low-opacity fraction for each usable view.

        These photographs remain in the training order. The measurements
        estimate progress on this fit. Generalization needs a separate test.
        """
        model = learner.model
        height, width = learner.images.shape[1:3]
        for slot, i in enumerate(self.indices):
            # A negative surface parameter requests opacity as the fourth channel.
            screen = model.forward(learner.cameras[i], width, height, surface=-1.0)
            mask = model.exclusions.get(i)
            bits = np.uint64(0) if mask is None else mask.pixel
            self.sample(
                (self.blocks,),
                (256,),
                (
                    screen,
                    learner.images[i],
                    bits,
                    np.int32(width),
                    np.int32(height),
                    self.sums[slot],
                ),
            )
        return summarize(self.indices, self.sums.get())


def summarize(indices, blocks):
    totals = blocks.sum(axis=1, dtype=np.float64)
    if not np.isfinite(totals).all():
        raise ValueError("Nonfinite values during training progress check.")
    measurements = []
    for i, (error, edge, low, n) in zip(indices, totals, strict=True):
        if n < 64:
            continue
        measurements.append(
            dict(
                view=int(i),
                n=int(n),
                psnr=float(-10 * np.log10(max(error / n, 1e-12))),
                edge=float(edge / n),
                low=float(low / n),
            )
        )
    return measurements
