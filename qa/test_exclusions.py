"""Prove a changed target under the operator mask cannot alter either image loss."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np


class ExclusionTests(unittest.TestCase):
    def test_loss_and_color(self):
        from warpspeed import exclusions, radiance, scales
        from warpspeed.device import cp
        from warpspeed.engine import Model

        height, width = 48, 50
        block = np.zeros((height, width), "u1")
        block[3:21, 12:26] = 1
        block[38:46, 8:47] = 1
        block[25, 33] = 1
        raw = np.packbits(block, bitorder="little").tobytes()
        meta = dict(
            names=["view.jpg"],
            shape=[height, width],
            exclusions=dict(
                format="bitmask-little-v1",
                excluded=[int(block.sum())],
                sha256=hashlib.sha256(raw).hexdigest(),
            ),
        )
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / "exclusions.bin"
            path.write_bytes(raw)
            active, _ = exclusions.prepare(folder, meta)
            path.write_bytes(b"x" + raw[1:])
            with self.assertRaises(ValueError):
                exclusions.prepare(folder, meta)
        points = np.zeros((2, 12), "f4")
        points[:, 2] = 1.0
        points[:, 4:7] = -1.5
        points[:, 8] = 1.0
        points[1, 0] = 0.2
        model = Model(points, np.zeros((48, 2), "f4"), world=1.0)
        model.exclusions = active
        scales.enable(model)
        camera = np.array(
            [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 42, 42, width * 0.5, height * 0.5], "f4"
        )
        images = np.full((2, height, width, 3), 80, "u1")
        images[1, block != 0] = [255, 10, 205]
        images = cp.asarray(images)
        before = []
        for image in images:
            model.forward(camera, width, height)
            gradient = model.objective(image, 0.41, mask=active[0])
            model.backward(gradient, active[0])
            before.append((gradient.get(), model.last_hit.get(), model.projected_gradients.get()))
        for actual, expected in zip(*before, strict=True):
            np.testing.assert_allclose(actual, expected, atol=0.0001, rtol=2.0e-6)
        self.assertFalse(before[0][0][block != 0].any())
        self.assertFalse(before[0][1][block != 0].any())
        self.assertTrue(before[0][0][block == 0].any())

        corrected = [radiance.collect(model, camera[None], img[None]).get() for img in images]
        np.testing.assert_allclose(*corrected, atol=0.0001, rtol=2.0e-6)
        self.assertTrue(corrected[0].any())
        # The unmasked path still responds to exactly the same color change.
        model.exclusions = {}
        raw_grad = []
        for image in images:
            model.forward(camera, width, height)
            raw_grad.append(model.objective(image, 0.41).get())
        self.assertGreater(np.max(abs(raw_grad[0] - raw_grad[1])), 0.01)
        original = [radiance.collect(model, camera[None], img[None]).get() for img in images]
        self.assertGreater(np.max(abs(original[0] - original[1])), 0.01)


if __name__ == "__main__":
    unittest.main()
