"""GPU storage and launch order for one scene.

A forward pass leaves the sorted tile list and visibility cutoffs on the device.
The matching backward pass must use that same state. Each new forward call
overwrites these buffers. Download only when exporting or inspecting a result.
"""

from functools import lru_cache

import numpy as np

from fit_options import MAX_POINTS
from splat_io import export_cloud

from .data import KERNEL_DIR, ascloud, camera_pack, scene_scale
from .device import cp
from .layout import copy_planes

# CuPy passes scalar arguments by value. Match the 32-bit CUDA signatures
# even on a 64-bit host. See kernels.cu for the matching array layouts.
int32 = np.int32
float32 = np.float32


def sync():
    """Wait for the current CUDA stream before reading measurements or timing work."""
    cp.cuda.get_current_stream().synchronize()


def grid(count, block_size=256):
    """Return a one-dimensional launch grid large enough to cover count items."""
    return ((count + block_size - 1) // block_size,)


@lru_cache(maxsize=1)
def module():
    """Compile one program for training, the two-scale objective and final color.

    The isolated worker uses one GPU per process. Holding a strong reference
    lets preparation and fitting use the same NVRTC module.
    """
    names = (
        "kernels.cu",
        "backward.cu",
        "objective.cu",
        "optimizer.cu",
        "layout.cu",
        "pyramid.cu",
        "radiance.cu",
        "panel.cu",
        "surface.cu",
        "atlas.cu",
    )
    source = "\n".join((KERNEL_DIR / name).read_text(encoding="utf8") for name in names)
    return cp.RawModule(code=source, options=("--std=c++17", "--use_fast_math"))


class Model:
    """A fixed-capacity set of learnable Gaussians, plus reusable scratch storage.

    Only rows below count are live. Point rows contain 12 floats. Appearance
    uses 48 planes with capacity as the stride, even before the model fills up.
    The fourth render channel holds depth cost on measured rays and
    remaining transmittance elsewhere. A negative surface parameter requests
    opacity for background initialization and the training monitor.
    """

    def __init__(self, points, sh, cap=None, world=None):
        """Reserve geometry and color capacity once. Allocate image-sized scratch space on demand."""
        self.count = len(points)
        cap = self.capacity = int(cap or self.count)
        if not 1 <= self.count <= cap <= MAX_POINTS:
            raise ValueError(f"Model needs 1 to {MAX_POINTS:,} slots and space for all seeds.")
        self.world = float(world or scene_scale(points))
        assert np.isfinite(self.world) and self.world > 0
        # Geometry is row-major. Adjacent SH values of one basis and channel are contiguous.
        self.points = cp.zeros((cap, 12), "f4")
        self.sh = cp.zeros((48, cap), "f4")
        self.points[: self.count] = cp.asarray(points, dtype="f4")
        copy_planes(self.sh[:, : self.count], cp.asarray(sh, dtype="f4", order="C"))
        self.origin = np.median(points[:, :3], axis=0).astype("f4")
        # The two trailing camera values are the near plane and the scene scale.
        self.camera_params = cp.empty(18, "f4")
        self.projected = cp.empty((cap, 12), "f4")
        self.tile_rectangles = cp.empty((cap, 4), "i4")
        self.tile_counts = cp.empty(cap, "i4")
        # A pathological projection can exceed 32 bits before we apply the
        # intersection limit. Keep the entire prefix scan wide up to that check.
        self.pair_offsets = cp.empty(cap, "u8")
        self.sort_keys = cp.empty(0, "u8")
        self.empty_depth = cp.zeros((1, 1, 2), "f4")
        self.size = None
        self.pair_count = 0
        # Set by the learner only for Auto Splat. Manual growth and ordinary
        # capped fits keep the original split shape.
        self.compact_pairs = False
        self.pricing = False
        self.gap_weight = 0.0
        # Disabled through the checked decision. Positive inverse reward
        # enables agreement weighting on the fine-scale depth loss.
        self.depth_floor = 0.0
        self.inverse_reward = 0.0
        self.secondary_loss = None
        self.exclusions = {}
        self.module = module()
        self.kernels = {}
        self.atlas = None
        self.visit = cp.uint64(0)
        self.active = self.count
        self.last_writers = None
        self.numerical_error = cp.zeros(1, "u4")

    def verify_updates(self):
        """Amortize synchronization over a batch and always check before export."""
        flag = int(self.numerical_error[0])
        if flag & 2:
            raise ValueError(
                "Camera depth range exceeds the wide raster limit. Verify the camera units and remove distant outliers."
            )
        if flag:
            raise FloatingPointError(
                "A training update exceeded the accumulation range. Check the exposure, scale and camera calibration."
            )

    def kernel(self, name):
        """Resolve a kernel by its C entry point once per compiled module."""
        if name not in self.kernels:
            self.kernels[name] = self.module.get_function(name)
        return self.kernels[name]

    def resolution(self, width, height):
        """Resize per-pixel scratch only when the render dimensions change."""
        if self.size == (width, height):
            return
        self.width = width
        self.height = height
        self.size = (width, height)
        # The wide-key path keeps the original depth resolution across these tiles.
        self.tiles = ((width + 15) // 16, (height + 15) // 16)
        tile_count = np.prod(self.tiles)
        if not (0 < tile_count <= 16384 and width > 0 and height > 0):
            self.size = None
            raise ValueError("This raster needs too many screen tiles.")
        self.tile_ranges = cp.zeros((tile_count, 2), "i4")
        self.prediction = cp.empty((height, width, 4), "f4")
        self.last_hit = cp.empty((height, width), "i4")
        self.pixel_gradient = cp.empty_like(self.prediction)
        self.loss_terms = None

    def restore_order(self):
        """Leave the spatial index before any decision based on row IDs."""
        if self.atlas is not None:
            self.atlas.restore(self)

    def export_rows(self, sh, logits=None):
        """Return canonical copies. A checkpoint must never reorder the live optimizer."""
        points = self.points[: self.count].get()
        if logits is not None:
            points[:, 3] = logits.get()
        colors = sh.get()
        if self.atlas is None or not self.atlas.mapped:
            return points, colors
        rows = self.atlas.reverse[: self.count].get()
        return points[rows], colors[:, rows]

    def clear_last(self):
        """Run before the next render can overwrite the compact list."""
        if self.last_writers is None:
            return
        ids, n = self.last_writers
        if n:
            self.kernel("clear_rows")(grid(n), (256,), (self.sums, ids, int32(n), int32(6)))
        self.last_writers = None

    def project(self, camera, width, height, degree):
        """Project ellipses, sort their tile intersections by depth and build tile ranges.

        A splat may appear in many tiles. Temporary storage must therefore grow
        with the number of intersections rather than just the splat count.
        """
        self.clear_last()
        self.resolution(width, height)
        self.degree = degree
        packed = camera_pack(camera, self.world) if len(camera) == 16 else camera
        self.camera_params.set(packed)
        paged = self.atlas is not None
        if paged:
            pair_count = self.atlas.project(self)
        else:
            self.active, self.visit = self.count, cp.uint64(0)
            count = self.count
            self.kernel("project")(
                grid(count),
                (256,),
                (
                    self.points,
                    self.sh,
                    self.camera_params,
                    int32(count),
                    int32(self.capacity),
                    int32(degree),
                    int32(width),
                    int32(height),
                    self.projected,
                    self.tile_rectangles,
                    self.tile_counts,
                    self.visit,
                ),
            )
            # Inclusive offsets give each splat a disjoint output range for the emit kernel.
            cp.cumsum(self.tile_counts[:count], dtype=cp.uint64, out=self.pair_offsets[:count])
            pair_count = int(self.pair_offsets[count - 1])
        if pair_count < 0 or pair_count > 36_000_000:
            raise ValueError("Projected splat count outside guarded limit")
        self.pair_count = pair_count
        # Also clear tiles that were covered in the previous camera but are now empty.
        self.tile_ranges.fill(0)
        if not pair_count:
            return
        if pair_count > len(self.sort_keys):
            chunk = 262_144
            new_count = max(pair_count, round(1.3 * pair_count / chunk + 0.5) * chunk)
            self.sort_keys = cp.empty(new_count, "u8")
        # Equal depths always use the same logical row ID, even when the
        # optimizer stores this camera's page in a different physical order.
        self.key_bits = max(21, (int(self.count) - 1).bit_length())
        if self.key_bits > 23:
            raise ValueError("Too many Gaussian IDs for the rasterizer.")
        tile_shift = 29 + self.key_bits
        self.near_code = np.uint32(0)
        if self.tiles[0] * self.tiles[1] > (1 << (64 - tile_shift)):
            near = np.float32(packed[16])
            if not np.isfinite(near) or near <= 0 or near.view(np.uint32) < 4:
                raise ValueError("Wide renders require a valid near plane.")
            self.near_code = np.uint32(int(near.view(np.uint32)) >> 2)
            tile_shift = 50
        owners = self.atlas.reverse if paged and self.atlas.mapped else cp.uint64(0)
        if paged:
            self.atlas.emit(self)
        else:
            self.kernel("emit")(
                grid(count),
                (256,),
                (
                    self.projected,
                    self.tile_rectangles,
                    self.pair_offsets,
                    int32(count),
                    int32(self.tiles[0]),
                    self.sort_keys,
                    int32(self.key_bits),
                    self.near_code,
                    self.numerical_error,
                ),
            )
        if self.near_code:
            # A rejected key has no payload. Never sort a partially written array.
            self.verify_updates()
        # The high bits group tiles. Within a tile, positive depth sorts front to back.
        self.sort_keys[:pair_count].sort()
        self.kernel("ranges")(
            grid(pair_count),
            (256,),
            (
                self.sort_keys,
                int32(pair_count),
                self.tile_ranges,
                int32(self.key_bits),
                owners,
                int32(tile_shift),
            ),
        )

    def forward(self, camera, width, height, degree=3, depths=None, surface=0.2, *, layers=None):
        """Composite a camera view. The returned GPU array is reused on the next pass."""
        self.project(camera, width, height, degree)
        self.depths = depths if depths is not None else self.empty_depth
        guide_height, guide_width = self.depths.shape[:2]
        # Backward must replay exactly this projection, guide and tile ordering.
        self.raster_args = (
            self.projected,
            self.sort_keys,
            self.tile_ranges,
            int32(width),
            int32(height),
            self.depths,
            int32(guide_width),
            int32(guide_height),
            float32(surface),
        )
        args = self.raster_args + (self.prediction, self.last_hit)
        if layers is None:
            self.kernel("forward")(self.tiles, (256,), args)
        else:
            if (
                layers.shape != (height, width)
                or layers.dtype != cp.float32
                or not layers.flags.c_contiguous
            ):
                raise ValueError("Invalid surface visibility buffer.")
            self.kernel("layer_forward")(self.tiles, (256,), args + (layers,))
        return self.prediction

    def rgb(self, *args, **kw):
        """Download a clamped RGB8 preview. Training uses the floating-point prediction."""
        return (self.forward(*args, **kw)[:, :, :3].get().clip(0, 1) * 255 + 0.5).astype("u1")

    def objective(self, target, mix=0.18, weight=0.0, mask=None):
        """Return the per-pixel derivative of the image and geometry loss."""
        if self.loss_terms is None:
            self.loss_terms = cp.empty_like(self.prediction)
        if target.shape != (self.height, self.width, 3) or target.dtype != cp.uint8:
            raise ValueError("Incompatible training image")
        args = (
            self.prediction,
            target,
            int32(self.width),
            int32(self.height),
            self.loss_terms,
        )
        coarse = None
        blend = 0.0
        if self.secondary_loss is not None:
            coarse = self.secondary_loss.compute(self, target, mask)
            blend = self.secondary_loss.blend
        self.kernel("moments")(self.tiles, (256,), args)
        if mask is not None:
            from .exclusions import clear

            clear(self, self.loss_terms, mask.windows)
        self.kernel("objective")(
            self.tiles,
            (256,),
            args
            + (
                self.depths,
                int32(self.depths.shape[1]),
                int32(self.depths.shape[0]),
                float32(mix),
                float32(weight),
                coarse if coarse is not None else cp.uint64(0),
                float32(blend),
                self.pixel_gradient,
                float32(self.gap_weight),
                float32(self.depth_floor),
                float32(self.inverse_reward),
            ),
        )
        return self.pixel_gradient

    @property
    def projected_gradients(self):
        return self.read_gradients()

    def read_gradients(self):
        """Return the ordinary derivatives for inspection in the current layout."""
        # The optimizer decodes these values in registers. Tests and the
        # derivative API can also inspect the unpacked screen derivatives.
        self.verify_updates()
        g = self.sums.astype("f4") * float32(2.0**-32)
        g[:, 2] /= cp.where(g[:, 2] == 0, float32(1), self.projected[:, 2])
        return g

    def backward(self, pixel_gradient, mask=None):
        """Replay visibility and expose the floating-point derivatives to the caller."""
        self.accumulate(pixel_gradient, mask)
        return self.read_gradients()

    def accumulate(self, pixel_gradient, mask=None):
        """Accumulate contributions from all covered pixels into each projected splat."""
        if mask is not None:
            from .exclusions import hide

            hide(self, mask, pixel_gradient)
        self.clear_last()
        if not hasattr(self, "sums"):
            self.sums = cp.zeros(self.points.shape, dtype="i8")
            self.sparse_clean = True
        # After a dense update clear all capacity once, including recently
        # retired rows. No gradient can leak into a subsequently recycled slot.
        if self.atlas is not None and self.active < 0.48 * self.count:
            if not self.sparse_clean:
                self.sums.fill(0)
                self.sparse_clean = True
            self.last_writers = (self.visit, self.active)
        else:
            self.sums[: self.count].fill(0)
            self.sparse_clean = False
        self.kernel("backward_with_cost" if self.pricing else "backward")(
            self.tiles,
            (256,),
            self.raster_args
            + (self.prediction, self.last_hit, pixel_gradient, self.sums, self.numerical_error)
            + ((self.loss_terms,) if self.pricing else ()),
        )

    def parameters(self):
        """Expose geometry and SH derivatives for numerical tests without applying Adam."""
        geometry_gradient = cp.zeros((self.count, 10), "f4")
        appearance_gradient = cp.zeros_like(self.sh)
        self.kernel("parameters")(
            grid(self.count),
            (256,),
            (
                self.points,
                self.sh,
                self.camera_params,
                int32(self.count),
                int32(self.capacity),
                int32(self.degree),
                int32(self.width),
                int32(self.height),
                self.projected_gradients,
                geometry_gradient,
                appearance_gradient,
            ),
        )
        return geometry_gradient, appearance_gradient

    def training(self, guide):
        """Allocate guidance, optimizer moments, split statistics and seed ancestry."""
        self.guide = cp.zeros_like(self.points)
        self.guide[: self.count] = cp.asarray(guide)
        # Ten geometry derivatives use a three-vector rotation update, not four quaternion terms.
        self.geometry_mean = cp.zeros((self.capacity, 10), "f")
        self.geometry_second_moment = cp.zeros_like(self.geometry_mean)
        self.sh_mean = cp.zeros_like(self.sh)
        self.sh_second_moment = cp.zeros_like(self.sh)
        self.split_stats = cp.zeros((self.capacity, 4), "f")
        self.ancestor = cp.asarray(np.arange(self.capacity, dtype=np.int32))

    def step(
        self,
        camera,
        target,
        depths=None,
        degree=3,
        mix=0.18,
        weight=0.0,
        surface=0.2,
        anneal=1.0,
        lock=0.0,
        learning=1.0,
        width=1.0,
        orient=1.0,
        motion=1.0,
        color=1.0,
        dc=1.0,
        opa=1.0,
        decay=0.0,
        view_index=None,
    ):
        """Fit one camera. The order matters because kernels share the same view state.

        Optimize transforms screen derivatives to parameter derivatives and
        updates the model in one launch. The 128-thread optimizer grid is
        distinct from the 256-thread raster blocks.
        """
        image_height, image_width, _ = target.shape
        if target.dtype != cp.uint8 or not target.flags.c_contiguous:
            raise ValueError("Image storage")
        self.forward(camera, image_width, image_height, degree, depths, surface)
        mask = self.exclusions.get(view_index)
        pixel_gradient = self.objective(target, mix, weight, mask)
        self.accumulate(pixel_gradient, mask)
        if not self.active:
            return
        # The fused kernel decodes fixed-point sums directly in registers.
        self.kernel("optimize")(
            grid(self.active, 128),
            (128,),
            (
                self.points,
                self.sh,
                self.camera_params,
                int32(self.active),
                int32(self.capacity),
                int32(degree),
                int32(image_width),
                int32(image_height),
                self.sums,
                self.guide,
                self.geometry_mean,
                self.geometry_second_moment,
                self.sh_mean,
                self.sh_second_moment,
                self.split_stats,
                float32(anneal),
                float32(lock),
                float32(learning),
                float32(width),
                float32(orient),
                float32(motion),
                float32(color),
                float32(dc),
                float32(opa),
                float32(decay),
                int32(self.pricing),
                self.visit,
            ),
        )
        if self.atlas is not None:
            self.atlas.moved()

    def grow(self, requested):
        """Append at most the requested number of children and report the actual increase."""
        self.restore_order()
        target = min(self.capacity - self.count, requested)
        if target <= 0:
            return 0
        parents = cp.empty(self.count, dtype=cp.uint64)
        eligible = cp.zeros(1, dtype=cp.int32)
        self.kernel("rank_splits")(
            grid(self.count),
            (256,),
            (self.split_stats, int32(self.count), parents, eligible),
        )
        target = min(target, int(eligible.get()[0]))
        if target > 0:
            parents.sort()
            self.split_ranked(parents, None, target)
            self.count += target
        self.split_stats.fill(0.0)
        return target

    def split_ranked(self, parents, destinations, count):
        """Split each parent into itself and a distinct free or recycled destination.

        The kernel clears the optimizer history of both children. Only the
        caller knows whether the destinations increase the live row count.
        """
        if not 0 < count <= len(parents) or (
            self.count + count > self.capacity
            if destinations is None
            else count > len(destinations)
        ):
            raise ValueError("Split exceeds allocated model capacity.")
        if self.atlas is not None:
            self.atlas.invalidate()
        self.kernel("split")(
            grid(count),
            (256,),
            (
                self.points,
                self.sh,
                int32(self.capacity),
                parents,
                destinations if destinations is not None else cp.uint64(0),
                int32(count),
                self.guide,
                self.geometry_mean,
                self.geometry_second_moment,
                self.sh_mean,
                self.sh_second_moment,
                self.split_stats,
                self.ancestor,
                int32(self.count),
                int32(self.compact_pairs and destinations is not None),
            ),
        )

    def cpu(self):
        """Download only live geometry rows and their matching SH columns."""
        return self.points[: self.count].get(), self.sh[:, : self.count].get()

    def write(self, path, degree=3):
        """Write the current learned values without the optional publication pass."""
        return export_cloud(ascloud(*self.cpu(), degree), path)
