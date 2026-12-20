"""Restore opacity where several training views support the same surface.

Reuse the final color pass's ordered visibility lists. Its coverage votes and
estimate of what lies behind each splat only live for one export. Training
and future checkpoints must never see an earlier export adjustment.
"""

from __future__ import annotations

from .device import cp
from .engine import grid, int32


class SurfaceReview:
    """Short-lived GPU buffers for one checkpoint, indexed by physical row."""

    # See SurfaceVotes and replayColor in radiance.cu. The first four
    # adjoint fields remain the ordinary RGB derivatives and mass.
    # The last vote field stores a second moment for the background color.
    adjoint_fields = 10
    vote_fields = 11

    def __init__(self, learner):
        self.depths = learner.depths
        self.landmarks = learner.setup["landmarks"]
        self.through = cp.empty(learner.images.shape[1:3], dtype="f4")
        self.votes = cp.zeros((learner.model.count, self.vote_fields), dtype="f4")

    def finish(self, model, coefficients):
        """Apply the bounded correction to private SH and opacity buffers."""
        if (
            coefficients.shape != (48, model.count)
            or coefficients.dtype != cp.float32
            or not coefficients.flags.c_contiguous
            or coefficients.data.ptr == model.sh.data.ptr
        ):
            raise ValueError("Surface protection needs a detached color export.")
        logits = cp.empty(model.count, dtype="f4")
        counts = cp.zeros(2, "u4")
        model.kernel("finish_surface")(
            grid(model.count),
            (256,),
            (
                model.points,
                model.ancestor,
                int32(self.landmarks),
                int32(model.count),
                self.votes,
                coefficients,
                logits,
                counts,
            ),
        )
        changed, vetoed = map(int, counts.get())
        return logits, dict(state="checked", strengthened=changed, vetoed=vetoed)
