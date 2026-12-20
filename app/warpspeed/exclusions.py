"""Build compact loss masks only for views that actually have invalid pixels.

An excluded target must not leak into a neighboring SSIM window or the
coarser 2x2 loss. Each scale therefore has both a pixel mask and a mask of
structural window centers. A zero mask costs no additional CUDA launches.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from panorama import masks

from .device import cp


@dataclass(frozen=True)
class ViewMask:
    pixel: object
    windows: object
    coarse: object
    coarse_windows: object


def blocked_windows(image):
    """All 9 by 9 windows with at least one unobserved sample."""
    return cv.dilate(image, np.ones((9, 9), dtype=np.uint8))


def pack(mask):
    return cp.asarray(np.packbits(mask, bitorder="little"))


def prepare(scene, manifest):
    """Return active rows indexed by view ID plus the source bits for background sampling."""
    data = masks.read(scene, manifest)
    active = {}
    if data is None:
        return active, None
    height, width = manifest["shape"]
    hh, hw = height // 2, width // 2
    for view in np.flatnonzero(data.any(1)):
        blocked = masks.unpack(data[view], (height, width))
        # An incomplete 2x2 average cannot be used even on its visible subpixels.
        coarse = cv.dilate(blocked, np.ones((2, 2), np.uint8))[1 : 2 * hh : 2, 1 : 2 * hw : 2]
        active[int(view)] = ViewMask(
            cp.asarray(data[view]),
            pack(blocked_windows(blocked)),
            pack(coarse),
            pack(blocked_windows(coarse)),
        )
    return active, data


def clear(model, buffer, bits):
    """Remove complete float4 entries, without inventing a replacement target color."""
    n = buffer.size // 4
    model.kernel("exclude_terms")(((n + 255) // 256,), (256,), (buffer, bits, np.int32(n)))


def hide(model, mask, gradient):
    """Prevent hidden pixels from contributing derivatives, visibility mass or split votes."""
    n = model.last_hit.size
    model.kernel("exclude_hits")(
        ((n + 255) // 256,), (256,), (model.last_hit, gradient, mask.pixel, np.int32(n))
    )
