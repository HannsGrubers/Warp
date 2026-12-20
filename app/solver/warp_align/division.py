"""One centered, shared barrel-distortion model for wide-angle video.

Pixel centers are at 0.5 in the solver and at 0 in an OpenCV image. Keep
those conventions separate. The division parameter acts on *measured*
coordinates in half-image units. It is not an OpenCV distortion coefficient.
"""

from dataclasses import dataclass

import numpy as np

from .support import norm


@dataclass(frozen=True)
class Division:
    """Map measured sensor pixels to and from a square-pixel, uncropped pinhole."""

    center: np.ndarray
    k: float

    def __post_init__(self):
        if not np.isfinite(self.center).all() or np.min(self.center) <= 2:
            raise ValueError("Invalid image center")
        # For negative k the radial mapping is monotonic until its pole.
        # Keep a margin even at the most distant image corner.
        radius = self.center / self.half
        if not np.isfinite(self.k) or self.k >= 0 or 1 + self.k * (radius @ radius) < 0.24:
            raise ValueError("Unsafe wide-angle projection near image corners")

    @property
    def half(self):
        return float(max(self.center))

    def straighten(self, measured):
        """Undistort features before calculating any poses or cropping any images."""
        delta = measured - self.center
        z = 1 + self.k * np.sum(delta * delta, axis=-1) / self.half**2
        if np.any(z <= 0) or not np.isfinite(z).all():
            raise ValueError("Invalid radial feature coordinates")
        return self.center + delta / z[..., None]

    def sensor(self, straight):
        """Invert the division analytically using the root continuous at the image center."""
        delta = straight - self.center
        r2 = np.sum(delta * delta, axis=-1) / self.half**2
        return self.center + delta * (2 / (1 + np.sqrt(1 - 4 * self.k * r2)))[..., None]

    def layout(self):
        """Fit a common pinhole canvas with no padding and retain the largest usable field.

        For a centered barrel lens, each side's midpoint restricts that axis
        most. Sample the two axes independently so a wide video keeps its
        horizontal field. Record both focal lengths for every consumer.
        """
        half_size = self.center - 0.5
        usable = self.center - 1.55  # leave a pixel for cubic sampling at both ends
        scale = (half_size / usable) * (1 + self.k * (usable / self.half) ** 2)
        t = np.linspace(-1, 1, 128)
        one = np.ones_like(t)
        perimeter = np.vstack([np.c_[t, -one], np.c_[one, t], np.c_[-t, one], np.c_[-one, -t]])
        straight = self.center + perimeter * half_size / scale
        source = self.sensor(straight)
        inverse_error = float(norm((self.straighten(source) - straight) * scale).max())
        if not np.isfinite(inverse_error) or inverse_error > 0.05:
            raise ValueError("Wide-angle image inverse did not converge")
        x, y = (source - self.center).T
        area = 0.5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / np.prod(2 * half_size)
        if not 0.80 <= area <= 1.0:
            raise ValueError("Wide-angle correction would lose too much image area")
        return scale, dict(
            pixel_scale=scale.tolist(),
            inverse_error_px=inverse_error,
            area_fraction=float(area),
        )

    def image_map(self, shape, scale):
        """Build the exact inverse sampling map once, in strips to bound peak memory."""
        h, w = shape
        if not np.array_equal(self.center * 2, [w, h]):
            raise ValueError("Wide-angle calibration does not match the image size")
        map_x = np.empty((h, w), dtype="f4")
        map_y = np.empty_like(map_x)
        x = (np.arange(w) + 0.5 - self.center[0]) / scale[0]
        for start in range(0, h, 128):
            rows = slice(start, min(start + 128, h))
            y = (np.arange(rows.start, rows.stop)[:, None] + 0.5 - self.center[1]) / scale[1]
            r2 = (x * x + y * y) / self.half**2
            factor = 2 / (1 + np.sqrt(1 - 4 * self.k * r2))
            map_x[rows] = self.center[0] - 0.5 + x * factor
            map_y[rows] = self.center[1] - 0.5 + y * factor
        return map_x, map_y
