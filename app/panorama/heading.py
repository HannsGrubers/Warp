"""Recenter fast turns before splitting the sphere.

Circular shifts improve overlap near a doorway. This is only a coordinate
choice for sampling, not a pose estimate. The optimizer still solves all
three rotation components. The inverse shift recovers the original video ray.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np


class Heading:
    def __init__(self):
        self.detector = cv.ORB_create(600, fastThreshold=10, edgeThreshold=16, nlevels=5)
        self.matcher = cv.BFMatcher(cv.NORM_HAMMING)
        self.last = None
        self.angle = 0.0

    def observe(self, thumbnail, width):
        """Estimate wrapped horizontal flow near the equator in degrees."""
        h, w = thumbnail.shape[:2]
        section = cv.cvtColor(thumbnail[h // 6 : h * 3 // 4], cv.COLOR_BGR2GRAY)
        points, desc = self.detector.detectAndCompute(section, None)
        xy = np.array([p.pt for p in points], dtype="f4").reshape(-1, 2)
        previous = self.last
        self.last = xy, desc
        if (
            previous is not None
            and desc is not None
            and previous[1] is not None
            and len(previous[0]) >= 2
        ):
            self.angle += self._shift(xy, desc, *previous, w)
        # Choose an integer longitude. This avoids a second interpolation of the image.
        return round(self.angle * width / 360.0) % width

    def _shift(self, xy, desc, old, prior, width):
        matches = self.matcher.knnMatch(desc, prior, k=2)
        ids = np.asarray(
            [(m.queryIdx, m.trainIdx) for m, n in matches if m.distance < n.distance * 0.77]
        )
        if len(ids) < 20:
            return 0.0
        delta = (xy[ids[:, 0]] - old[ids[:, 1]]) * (360.0 / width)
        use = np.abs(delta[:, 1]) < 10.0
        yaw = (delta[use, 0] + 180.0) % 360.0 - 180.0
        if len(yaw) < 16:
            return 0.0
        center = float(np.median(yaw))
        good = np.abs(yaw - center) < 9.0
        if good.sum() < max(14, 0.5 * len(yaw)):
            return 0.0
        # A hand or textured poster must not drive the shift alone.
        columns = (old[ids[use, 1], 0] * 8.0 / width).astype(int)
        if len(np.unique(columns[good])) < 3:
            return 0.0
        return center if 1.5 < abs(center) < 95.0 else 0.0
