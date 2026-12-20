"""Blend image gradients at two scales from a single full-resolution render."""

from .device import cp
from .engine import Model, float32, grid, int32
from .engine import module as training_module


class HalfResolutionLoss:
    """Own reusable, half-size scratch buffers for a single model.

    The coarse pass compares 2 by 2 averages with the same objective as the
    native pass. Only RGB is blended. Depth evidence enters exactly once,
    through the full-size gradient's fourth channel.
    """

    def __init__(self, blend: float, structure: float):
        module = training_module()
        self.reduce = module.get_function("reduce_pairs")
        self.blend = blend
        self.structure = structure
        self.size = None

    def _resize(self, width: int, height: int) -> None:
        if self.size == (width, height):
            return

        self.size = (width, height)
        self.prediction = cp.empty((height, width, 4), "f4")
        self.photo = cp.empty((height, width, 3), "u1")
        self.loss_terms = cp.empty((height, width, 4), "f4")
        self.gradient = cp.empty((height, width, 4), "f4")

    def compute(self, model: Model, target, mask=None):
        """Build the coarse RGB derivative for the native pass, using the same projection."""
        width, height = model.width, model.height
        if min(width, height) < 20:
            return  # Avoid windows too small for the nine-pixel structural filter.

        # An unmatched last row or column keeps its original full-scale gradient.
        half_width, half_height = width // 2, height // 2
        self._resize(half_width, half_height)
        self.reduce(
            grid(half_width * half_height),
            (256,),
            (model.prediction, target, int32(width), int32(height), self.prediction, self.photo),
        )

        tiles = ((half_width + 15) // 16, (half_height + 15) // 16)
        args = (self.prediction, self.photo, int32(half_width), int32(half_height), self.loss_terms)
        model.kernel("moments")(tiles, (256,), args)
        if mask is not None:
            from .exclusions import clear

            clear(model, self.loss_terms, mask.coarse_windows)
        model.kernel("objective")(
            tiles,
            (256,),
            args
            + (
                model.empty_depth,
                int32(1),
                int32(1),
                float32(self.structure),
                float32(0),
                cp.uint64(0),
                float32(0),
                self.gradient,
                float32(0),
                float32(0),
                float32(0),  # This coarser scale uses only the RGB objectives.
            ),
        )
        if mask is not None:
            clear(model, self.gradient, mask.coarse)
        return self.gradient


def enable(model: Model, blend=0.45, structure=0.50) -> Model:
    """Attach the second scale. The production blend and structure weights live in strategy.py."""
    model.secondary_loss = HalfResolutionLoss(blend, structure)
    return model
