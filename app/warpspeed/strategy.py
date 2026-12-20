"""How Warpspeed fits one scene. The subprocess and its file protocol live in train_warpspeed.

A step is one update from one training camera. Steps count from 1. The schedule
uses absolute steps, so changing the stop time does not stretch the early phase.
See docs/Warpspeed.md for the data layouts and the reasoning behind each stage.
"""

import math
from pathlib import Path

from fit_options import RECOVERY_BOUNDED, RECOVERY_OFF, RECOVERY_ORIGINAL
from splat_io import export_cloud

from .adaptive import migrate
from .allocation import (
    FAINT_PEAK,
    GROWTH_FRACTION,
    GROWTH_INTERVAL,
    LAST_GROWTH_STEP,
    LAST_REUSE_STEP,
    MIN_REUSE_INTERVAL,
    Allocation,
)
from .bounds import footprint
from .completion import create_layer, packed
from .layout import compact, spatial_order
from .scales import enable
from .train import create

# Keep these independent of the requested run length. The last actual split
# opportunity is step 1,250 because 1,290 is between two multiples of 125.
ANNEAL_STEPS = 1_500
GROWTH_CUTOFF = ANNEAL_STEPS * 0.86
assert LAST_GROWTH_STEP == (int(GROWTH_CUTOFF) // GROWTH_INTERVAL) * GROWTH_INTERVAL
REUSE_VISIBILITY = 3.0
COLOR_PASS_START = 4_000
# For a dark surface, an incomplete fit can resemble a complete one on a
# black background. Once growth settles, give weakly covered rays a small
# incentive to accumulate opacity. Measured rays retain their depth cost.
COVERAGE_WEIGHT = 0.012


class Learner:
    """Own a single scene's GPU model, training views and export-only background."""

    def __init__(
        self,
        scene: Path,
        cap: int,
        *,
        auto_slots: int | None = None,
        spatial=False,
        stream=False,
        protect_surfaces=False,
    ):
        """Initialize the measured scene first, then reserve space for the optional export layer."""
        # Physical storage can be smaller than the logical limit. Only the
        # latter can trigger the ordinary at-cap recycling policy.
        storage = cap if auto_slots is None else auto_slots
        if not 1 <= storage <= cap:
            raise ValueError("Invalid training allocation.")
        model, cameras, images, depths, setup = create(
            scene, storage, supervision=True, stream=stream
        )
        self.allocation = Allocation(len(cameras), storage) if auto_slots is not None else None
        self.protect_surfaces = bool(protect_surfaces)
        if self.protect_surfaces and self.allocation is None:
            raise ValueError("Surface protection needs Auto Splat.")
        self.first_full = None
        self.last_growth = None
        self.model = model
        self.panorama = (scene / "panorama.json").is_file()
        self.retirement = None
        self.integrity = None
        self.recovery_mode = RECOVERY_OFF
        self.coverage_weight = COVERAGE_WEIGHT
        model.compact_pairs = self.allocation is not None
        self.cameras = cameras
        self.images = images
        self.depths = depths
        self.setup = setup

        # The worker writes these exact keys to warpspeed-stats.json. The first
        # three govern geometry guidance. mix controls the full-resolution loss.
        self.parameters = dict(
            weight=0.48,
            lock=0.12,
            surface=0.27,
            mix=0.36,
            learning=1.0,
            width=3.1,
            orient=2.15,
            motion=2.25,
            color=0.8,
            opa=1.65,
            decay=0.0016,
        )

        self.bounds = footprint(model, cameras, setup["landmarks"], "regular")
        height, width = images.shape[1:3]
        self.layer, completion = create_layer(
            model.uncovered_rays, cameras, width, height, cap, "gradient"
        )
        # The estimated layer is appended at export. Reserve its slots now.
        # Measured seeds always win if the two would exceed the requested cap.
        if model.count + completion["count"] > model.capacity:
            self.layer = None
            completion = dict(count=0, status="existing seeds fill model")
        self.training_limit = cap - completion["count"]
        self.reuse_start: int | None = None

        enable(model, blend=0.45, structure=0.52)
        # Create spatial storage only once the points and background
        # have been built. Their layout must be identical for both routes.
        if spatial:
            from .atlas import Atlas

            self.model.atlas = Atlas(self.model)
        self.log = dict(
            params=self.parameters,
            bounds=self.bounds,
            dual=True,
            migration=REUSE_VISIBILITY,
            completion=completion,
            reuse=[],
        )
        if self.allocation:
            self.log["auto_splat"] = self.allocation.report
            self.log["coverage"] = dict(weight=COVERAGE_WEIGHT, after=ANNEAL_STEPS)

    def enable_surface_recovery(self, mode: str, horizon: int):
        """Set the earliest planned end before the first training view.

        Auto Train may stop before the requested ceiling. A manual finish
        still takes effect immediately, even during a recovery pass.
        """
        from .controller import Retirement
        from .integrity import Integrity

        if self.allocation is None or self.retirement is not None:
            raise ValueError("Surface recovery needs one Auto Splat allocation.")
        if mode not in (RECOVERY_BOUNDED, RECOVERY_ORIGINAL) or horizon < 1:
            raise ValueError("Invalid surface recovery settings.")
        self.retirement = Retirement(horizon)
        self.integrity = Integrity()
        self.recovery_mode = mode
        self.log["integrity"] = self.integrity.events
        self.log["price"] = self.retirement.report
        self.log["recovery"] = dict(
            mode=mode,
            active=False,
            state="pending" if horizon > LAST_GROWTH_STEP else "short",
            horizon=horizon,
        )

    def update(self, step: int, camera_index: int, total_steps: int) -> int:
        """Fit a view and return births. Reassignment and retirement are recorded separately."""
        if getattr(self.model, "finished", False):
            raise RuntimeError("A finalized model cannot take more optimizer steps.")
        # Learning rates always use the absolute step. Only the optional
        # allocation policy checks how many complete passes can still fit.
        anneal = 1.0 - 0.72 * min(1.0, (step - 1) / ANNEAL_STEPS)
        self.model.gap_weight = (
            self.coverage_weight if self.allocation and step > ANNEAL_STEPS else 0.0
        )
        if self.retirement is not None:
            self.retirement.before(self, step)
        if self.model.atlas is not None:
            self.model.atlas.begin(self.model, step)
        self.model.step(
            self.cameras[camera_index],
            self.images[camera_index],
            self.depths[camera_index],
            **self.parameters,
            anneal=anneal,
            view_index=camera_index,
        )
        # Split ties, ancestry and donor IDs are defined in logical order.
        # Skip the reverse copy when there is no pending topology change.
        if (
            step <= LAST_GROWTH_STEP
            and step % GROWTH_INTERVAL == 0
            and (self.model.count < self.training_limit or step == LAST_GROWTH_STEP)
        ):
            self.model.restore_order()
        if step % 250 == 0:
            self.model.verify_updates()
        if step == LAST_GROWTH_STEP and self.allocation and self.model.count < self.training_limit:
            self._plan_final_split(total_steps)
        added = self._grow_if_due(step)
        if added:
            self.last_growth = step
        if self.model.count == self.training_limit and self.first_full is None:
            self.first_full = step
            if self.allocation and not self.allocation.strength:
                self.allocation.report["reason"] = "full"
        if self.retirement is None:
            self._reuse_if_due(step)
        else:
            self.retirement.after(self, step)
            if step == self.retirement.last:
                # The ordinary decision, compaction and moment reset are complete.
                # New rates first affect the following camera. Any later exchange
                # continues to be checked by the existing integrity policy.
                from .recovery import begin_recovery

                begin_recovery(self, step, total_steps)
        # Keep the original once-per-fit reorder at the final split in both
        # paths. Any later physical grouping is reversible.
        if step == LAST_GROWTH_STEP and step < total_steps:
            spatial_order(self.model)
        return added

    def _plan_final_split(self, total_steps: int) -> None:
        """Measure the last 125 views once, before the split clears the evidence."""
        if not self.allocation.can_adjust(total_steps):
            return
        live = self.model.count
        # One bulk copy avoids compiling extra GPU reductions or a per-step
        # analysis kernel. Peak mass and update count are already accumulated.
        stats = self.model.split_stats[:live].get()
        overlap = float(stats[:, 1].sum(dtype="f8")) / (live * GROWTH_INTERVAL)
        faint = float((stats[:, 3] < FAINT_PEAK).mean())
        self.last_request = self.allocation.final_growth(live, overlap, faint)

    def _grow_if_due(self, step: int) -> int:
        """Request a bounded split. Only splats with enough evidence can become parents."""
        if step > GROWTH_CUTOFF or step % GROWTH_INTERVAL:
            return 0

        remaining_capacity = self.training_limit - self.model.count
        if remaining_capacity <= 0:
            return 0

        requested = int(GROWTH_FRACTION * self.model.count)
        if step == LAST_GROWTH_STEP and self.allocation and self.allocation.strength:
            requested = self.last_request
        requested = min(remaining_capacity, requested)
        if self.model.count + requested + self.log["completion"]["count"] > self.model.capacity:
            raise RuntimeError("Growth would exceed reserved storage.")
        return self.model.grow(requested)

    def _reuse_if_due(self, step: int) -> None:
        """Reassign weak rows after a full observation window, with or without spare capacity."""
        if self.retirement is not None and step + len(self.cameras) > self.retirement.horizon:
            # Avoid replacing donors near the end of short or early-stopping runs.
            return
        plan = self.allocation
        if plan and plan.strength:
            fraction = plan.observe(step, self.model.pair_count)
            if fraction is None:
                return
            if not fraction:
                self.model.split_stats.fill(0.0)
                return
            # Keep a full-cap fit at the requested cap. For an adaptive
            # fit below it, compact once while there is time for recovery.
            self.model.restore_order()
            if plan.rounds == 1 and self.first_full is None:
                if self.integrity is not None:
                    self.log["contraction"] = self.integrity.contract(self, step, plan.strength)
                else:
                    self.log["contraction"] = compact(
                        self.model, self.setup["landmarks"], plan.strength
                    )
            moved = migrate(
                self.model,
                self.setup["landmarks"],
                ratio=fraction,
                threshold=REUSE_VISIBILITY,
                protect=True,
                learner=self,
                step=step,
            )
            self.log["reuse"].append([step, moved])
            plan.record(moved)
            return

        view_count = len(self.cameras)
        if self.reuse_start is None:
            if self.model.count != self.training_limit:
                return
            self.reuse_start = math.ceil(step / view_count) * view_count

        # Discard statistics collected while the model was still growing.
        if step == self.reuse_start:
            self.model.split_stats.fill(0.0)
            return

        period = max(view_count, MIN_REUSE_INTERVAL)
        if step <= self.reuse_start or step > LAST_REUSE_STEP or (step - self.reuse_start) % period:
            return

        changed = migrate(
            self.model,
            self.setup["landmarks"],
            threshold=REUSE_VISIBILITY,
            protect=bool(self.allocation),
            learner=self,
            step=step,
        )
        self.log["reuse"].append([step, changed])

    def allocation_summary(self, step):
        """Keep a bounded explanation beside each published model."""
        plan = self.allocation
        summary = dict(
            mode=plan.report["reason"] if plan else "manual",
            reserved=self.model.capacity,
            last_growth=self.last_growth,
            first_full=self.first_full,
            recycled=sum(n for _, n in self.log["reuse"]),
            retired=self.log.get("contraction", {}).get("removed", 0)
            + sum(event["removed"] for event in self.log.get("price", [])),
            skipped=sum(not r["allowed"] for r in plan.report["windows"]) if plan else 0,
        )

        if self.retirement is not None:
            from .recovery import checkpoint_summary

            summary["surface"] = checkpoint_summary(self, step)
        return summary

    def publish(self, path: Path, step: int) -> tuple[int, dict]:
        """Write one PLY. Applying the color correction to a copy keeps later steps reproducible."""
        model = self.model
        model.verify_updates()
        details = dict(
            learned=model.count,
            estimated=self.log["completion"]["count"],
            allocation=self.allocation_summary(step),
        )
        coefficients = model.sh[:, : model.count]
        logits = None
        review = None
        if self.protect_surfaces:
            details["surface_finish"] = dict(
                state="pending" if step < COLOR_PASS_START else "no_depth", strengthened=0, vetoed=0
            )

        if step >= COLOR_PASS_START:
            from .radiance import correction

            if self.protect_surfaces and self.setup.get("guide_obs", 0) > 0:
                from .export_surface import SurfaceReview

                review = SurfaceReview(self)
            detail = self.allocation is not None
            delta, details["color"] = correction(
                model,
                self.cameras,
                self.images,
                reg=0.0025,
                limit=0.92 if detail else 0.80,
                detail=detail,
                review=review,
            )
            # Auto Splat weights coarse and fine residuals before the solve.
            if not detail:
                delta *= 0.85
            # Addition creates a detached array. Neither this correction nor
            # the optional coverage check may change the next optimizer step.
            coefficients = coefficients + delta
            if review is not None:
                logits, details["surface_finish"] = review.finish(model, coefficients)
                del review

        if model.atlas is not None:
            self.log["spatial"] = model.atlas.summary()
        if hasattr(self.images, "report"):
            self.log["photo_cache"] = self.images.report()
        cloud = packed(*model.export_rows(coefficients, logits), self.layer)
        export_cloud(cloud, path)
        return cloud.count, details
