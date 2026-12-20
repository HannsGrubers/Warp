"""Interactive OpenGL renderer. The CUDA trainer owns its own separate rasterizer."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import moderngl as gl
import numpy as np

from studio_config import ASSETS


def shader(name):
    """Read a bundled shader as UTF-8, independent of the process working directory."""
    return (ASSETS / name).read_text(encoding="utf8")


@dataclass
class Shading:
    """Display and selection state for a single viewport. Exposure is in stops."""

    mode: int = 0  # Gaussian, centers, distance
    radius: float = 1.0
    exposure: float = 0.0
    directional: bool = True
    background: tuple = (0.168, 0.168, 0.168)
    grid: bool = False
    bounds: np.ndarray | None = None
    min_alpha: float = 0.0
    clarity: float = 0.0
    protect: bool = False
    capture_tone: bool = False
    show_correction: bool = False
    surface_limit: float = 0.0
    background_mode: int = 1  # 0 learned only, 1 full model, 2 highlight estimated splats


def clarity_weight(nav, style):
    """Ease into cleanup as the view leaves the recorded camera path."""
    if style.mode != 0 or nav.scene is None or not style.clarity:
        return 0.0
    amount = float(np.clip(style.clarity, 0.0, 1.0))
    if not style.protect or nav.scene.cameras is None:
        return amount
    cameras = nav.scene.cameras
    path_radius = max(nav.scene.path_radius, 0.01 * nav.scene.radius, 1.0e-12)
    relative_position = (cameras.centers - nav.C) / path_radius
    axis = cameras.rotation[:, 2, :] - nav.R[2]
    # A 6 degree change of direction or 2.5 percent of the trajectory
    # radius is close to a training view. At four times that, use the full
    # strength. The minimum is continuous as the nearest camera changes.
    delta = math.sqrt(
        float(
            np.min(
                np.einsum("ij,ij->i", relative_position, relative_position)
                + 0.0625 * np.einsum("ij,ij->i", axis, axis)
            )
        )
    )
    fade = max(0.0, min(1.0, (delta - 0.025) / 0.075))
    return amount * fade * fade * (3.0 - 2.0 * fade)


def vec(x):
    return tuple(map(float, x))


def drop(*objects):
    for resource in objects:
        if resource is not None:
            resource.release()


class Renderer:
    """Own all GPU resources for one OpenGL context.

    draw uploads scene data only when needed, sorts on a change of view
    direction, projects ellipses and composites over the chosen background.
    Bindings mirror the GLSL declarations in assets. See docs/Viewer.md.
    """

    def __init__(self, ctx):
        """Compile the viewport shaders in the current context and initialize reusable resources."""
        self.ctx = ctx
        self.device = ctx.info["GL_RENDERER"]
        self.projection = ctx.compute_shader(shader("project.comp"))
        self.make_keys = ctx.compute_shader(shader("keys.comp"))
        self.radix = ctx.compute_shader(shader("radix.comp"))
        self.prefix = ctx.compute_shader(shader("prefix.comp"))
        self.ellipse = ctx.program(
            vertex_shader=shader("ellipse.vert"), fragment_shader=shader("ellipse.frag")
        )
        self.pick = ctx.program(
            vertex_shader=shader("ellipse.vert"), fragment_shader=shader("pick.frag")
        )
        self.picker = ctx.vertex_array(self.pick, [])
        self.overlap = ctx.program(
            vertex_shader=shader("ellipse.vert"), fragment_shader=shader("overlap.frag")
        )
        self.stroke = ctx.vertex_array(self.overlap, [])
        self.overlap["stroke"].value = 0
        self.markers = ctx.program(
            vertex_shader=shader("markers.vert"), fragment_shader=shader("markers.frag")
        )
        self.mark = ctx.vertex_array(self.markers, [])
        self.marked = None
        self.marker_count = 0
        self.marker_dirty = True
        self.edit_rows = None
        self.last_flags = None
        self.model_version = -1
        self.analysis_version = -1
        self.last_motion = None
        self.guides = ctx.program(
            vertex_shader=shader("ellipse.vert"), fragment_shader=shader("guide.frag")
        )
        self.transfer = ctx.program(
            vertex_shader=shader("ellipse.vert"), fragment_shader=shader("transfer.frag")
        )
        self.drawGuide = ctx.vertex_array(self.guides, [])
        self.drawTransfer = ctx.vertex_array(self.transfer, [])
        self.guides["guideOnly"].value = 1
        self.transfer["guide"].value = 0
        self.certainty = ctx.program(
            vertex_shader=shader("screen.vert"), fragment_shader=shader("consensus.frag")
        )
        self.regional = ctx.vertex_array(self.certainty, [])
        self.certainty["guide"].value = 0
        self.certainty["mass"].value = 1
        self.finish = ctx.program(
            vertex_shader=shader("screen.vert"), fragment_shader=shader("display.frag")
        )
        self.splats = ctx.vertex_array(self.ellipse, [])
        self.display = ctx.vertex_array(self.finish, [])
        self.ssbos = []
        self.scene = None
        self.forward = None
        self.ready = False
        self.fbo = self.texture = self.guide = self.guidance = self.mask = self.maskBuffer = None
        self.extra = []
        self.scored = False
        self.sort_ms = 0
        self.bases = 1

    def release(self):
        """Release context-bound objects while the owning Qt context is current."""
        drop(
            *self.ssbos,
            self.picker,
            self.pick,
            self.marked,
            self.mark,
            self.markers,
            self.stroke,
            self.overlap,
            self.edit_rows,
            self.fbo,
            self.texture,
            self.guide,
            self.guidance,
            self.mask,
            self.maskBuffer,
            *self.extra,
            self.splats,
            self.drawGuide,
            self.drawTransfer,
            self.regional,
            self.certainty,
            self.display,
            self.projection,
            self.ellipse,
            self.guides,
            self.transfer,
            self.finish,
            self.make_keys,
            self.radix,
            self.prefix,
        )
        self.scene = self.fbo = self.texture = self.guide = self.guidance = self.mask = (
            self.maskBuffer
        ) = None
        self.extra = []
        self.scored = False
        self.ssbos.clear()
        self.last_flags = self.edit_rows = None

    def upload(self, scene):
        """Bind a new scene or upload newly completed surface evidence for the current one."""
        if self.scene is scene and self.model_version == getattr(scene, "model_version", 0):
            if scene is not None and self.analysis_version != getattr(scene, "analysis_version", 0):
                # Hiding rows invalidates support but keeps the large SH buffer valid.
                self.ready = self.scored = False
                self.analysis_version = scene.analysis_version
            if scene is not None and scene.scored and not self.scored:
                self.ssbos[0].write(scene.geometry)
                self.scored = True
            if scene is not None and scene.continuity is not None and not self.ready:
                self.ssbos[7].write(scene.continuity)
                self.ready = True
            return
        drop(*self.ssbos, self.edit_rows)
        self.edit_rows = self.last_flags = self.last_motion = None
        self.model_version = getattr(scene, "model_version", 0)
        self.analysis_version = getattr(scene, "analysis_version", 0)
        self.ssbos = []
        self.scene = None
        self.forward = None
        if scene is None:
            return
        count = scene.cloud.count
        self.bases = (scene.cloud.degree + 1) ** 2
        if max(self.bases * 12 * count, 48 * count) > self.ctx.info.get(
            "GL_MAX_SHADER_STORAGE_BLOCK_SIZE", 2147483647
        ):
            raise RuntimeError(
                "The GPU's maximum shader buffer is too small for this cloud. Open a smaller checkpoint."
            )
        coefficients = np.ascontiguousarray(scene.cloud.sh[:, : self.bases])
        # Bindings 0..3 hold geometry, SH color, projected ellipses and sorted row IDs.
        self.ssbos.append(self.ctx.buffer(scene.geometry))
        self.ssbos.append(self.ctx.buffer(coefficients))
        self.ssbos.append(self.ctx.buffer(reserve=count * 48))
        self.ssbos.append(self.ctx.buffer(reserve=count * 4, dynamic=True))
        self.groups = (count + 255) // 256
        # Each of the 16 possible four-bit digits has one count per 256-splat block.
        self.items = 16 * self.groups
        self.chunks = (self.items + 1023) // 1024
        assert self.chunks <= 1024
        # Bindings 4 and 5 ping-pong between passes. Binding 6 holds histogram prefix sums.
        for amount in (count * 8, count * 8, (self.items + self.chunks) * 4):
            self.ssbos.append(self.ctx.buffer(reserve=amount))
        self.ssbos.append(
            self.ctx.buffer(
                scene.continuity if scene.continuity is not None else np.zeros((count, 2), "f4")
            )
        )
        # Binding 7 supplies (guide strength, foreground risk) to the cleanup shaders.
        self.ready = scene.continuity is not None
        self.scene = scene
        self.scored = scene.scored

    def sort(self, forward):
        """Stable, eight-pass radix sort of 32-bit depth keys with a barrier between dispatches."""
        # Only orientation affects depth order. Panning and dollying reuse exact sorted indices.
        if self.forward is not None and np.array_equal(self.forward, forward):
            return
        start = time.perf_counter()
        count = self.scene.cloud.count
        self.make_keys["count"].value = count
        self.make_keys["forward"].value = vec(forward)
        self.radix["count"].value = count
        self.prefix["items"].value = self.items

        def run(shader, groups):
            shader.run(group_x=groups)
            self.ctx.memory_barrier(gl.SHADER_STORAGE_BARRIER_BIT)

        run(self.make_keys, self.groups)
        # Count and scan before each scatter. The last pass writes directly to the ID buffer.
        for digit in range(8):
            self.ssbos[4 + (digit & 1)].bind_to_storage_buffer(4)
            self.ssbos[5 - (digit & 1)].bind_to_storage_buffer(5)
            self.radix["shift"].value = digit * 4
            self.radix["scatter"].value = 0
            run(self.radix, self.groups)
            self.prefix["totals"].value = 0
            run(self.prefix, self.chunks)
            self.prefix["totals"].value = 1
            run(self.prefix, 1)
            self.radix["scatter"].value = 1
            run(self.radix, self.groups)
        self.forward = forward.copy()
        self.sort_ms = 1000 * (time.perf_counter() - start)

    def prepare(self, size, dual=False):
        """Reuse render targets until size or the need for Clear view layers changes."""
        if self.fbo is not None and self.fbo.size == size and dual == bool(self.extra):
            return
        drop(
            self.fbo,
            self.texture,
            self.guide,
            self.guidance,
            self.mask,
            self.maskBuffer,
            *self.extra,
        )
        self.fbo = self.texture = self.guide = self.guidance = self.mask = self.maskBuffer = None
        self.extra = []

        def target(dims, dtype, n=4):
            texture = self.ctx.texture(dims, n, dtype=dtype)
            texture.filter = (gl.LINEAR, gl.LINEAR)
            texture.repeat_x = texture.repeat_y = False
            return texture

        self.texture = target(size, "f4")
        if dual:
            self.guide = target(tuple((d + 1) // 2 for d in size), "f4")
            self.guidance = self.ctx.framebuffer([self.guide])
            stride = max(3, min(16, round(min(size) / 100)))
            cells = tuple((d + stride - 1) // stride for d in size)
            self.mask = target(cells, "f2", 1)
            self.maskBuffer = self.ctx.framebuffer([self.mask])
            self.certainty["stepUV"].value = (1.0 / cells[0], 1.0 / cells[1])
            for _ in range(3):
                self.extra.append(target(size, "f2"))
        self.fbo = self.ctx.framebuffer([self.texture, *self.extra])

    def _project_edits(self, forward, highlights, region):
        """Send small preview uniforms and reuse the same mask until a selection changes."""
        doc = getattr(self.scene, "edits", None)
        adjust = doc.preview if doc else None
        preview = bool(adjust and adjust.changed)
        moving = preview and adjust.spatial
        flags = doc.gpu_flags if doc else None
        new_flags = flags is not self.last_flags
        if doc and new_flags:
            self.marker_dirty = True
            if self.edit_rows is None:
                self.edit_rows = self.ctx.buffer(flags, dynamic=True)
            else:
                self.edit_rows.write(flags)
            self.last_flags = flags
        program = self.projection
        program["editing"].value = int(doc is not None)
        program["highlights"].value = 0 if preview else int(highlights)
        if region is not None and doc is not None and not preview:
            program["volumeMode"].value = 2 if region.sphere else 1
            program["volumeCenter"].value = vec(region.center)
            half = (region.diameter * 0.5,) * 3 if region.sphere else np.asarray(region.size) * 0.5
            program["volumeHalf"].value = vec(half)
            # GL reads the flattened array column-major, giving inverse R.
            program["worldToBox"].value = vec(region.rotation.ravel())
        else:
            program["volumeMode"].value = 0
        program["preview"].value = int(preview)
        if preview:
            turn = adjust.rotation
            offset = np.asarray(adjust.pivot) + adjust.shift - turn @ adjust.pivot * adjust.scale
            grade, bias = adjust.color()
            program["turn"].value = vec(turn.T.ravel())
            program["translation"].value = vec(offset)
            program["worldScale"].value = float(adjust.scale)
            program["sizeScale"].value = float(adjust.size * adjust.scale)
            program["opacityScale"].value = float(adjust.opacity)
            program["grade"].value = vec(grade.T.ravel())
            program["gradeBias"].value = vec(bias)
        self.make_keys["moving"].value = int(moving)
        if moving:
            self.make_keys["transform"].value = vec((turn * adjust.scale).T.ravel())
            self.make_keys["translate"].value = vec(offset)
            self.edit_rows.bind_to_storage_buffer(7)
        # A preview that moved geometry, including a cancelled preview, must
        # invalidate the depth order even when the camera hasn't moved.
        motion = adjust if moving else None
        if motion != self.last_motion or (moving and new_flags):
            self.forward = None
        self.last_motion = motion
        self.sort(forward)
        if moving:
            self.ssbos[7].bind_to_storage_buffer(7)
        if doc:
            self.edit_rows.bind_to_storage_buffer(3)

    def draw(
        self,
        nav,
        style,
        target,
        size,
        scale=1.0,
        *,
        highlights=0,
        pick_threshold=None,
        footprint=None,
        markers=0,
        cutoff=0.05,
        region=None,
    ):
        """Render the selected camera. scale reduces the internal resolution during navigation."""
        width, height = size
        if width <= 0 or height <= 0:
            return
        self.upload(nav.scene)
        ctx = self.ctx
        ctx.enable_only(0)
        ctx.scissor = None
        internal = (max(1, round(width * scale)), max(1, round(height * scale)))
        clarity = clarity_weight(nav, style) if self.ready else 0.0
        self.prepare(internal, clarity > 0.0)
        self.fbo.use()
        ctx.viewport = (0, 0, *internal)
        self.fbo.clear(0.0, 0.0, 0.0, 0.0)
        right, down, forward = nav.R
        matrices = dict(center=vec(nav.C), rx=vec(right), ry=vec(down), rz=vec(forward))
        if self.scene is not None:
            for binding, ssbo in enumerate(self.ssbos):
                ssbo.bind_to_storage_buffer(binding)
            self._project_edits(forward, highlights, region)
            focal, principal = nav.lens(*internal)
            count = self.scene.cloud.count
            if style.bounds is not None:
                lower, upper = style.bounds
            else:
                lower, upper = (-3.0e38,) * 3, (3.0e38,) * 3
            params = dict(
                **matrices,
                focal=vec(focal),
                principal=vec(principal),
                screen=vec(internal),
                lowerLimit=vec(lower),
                upperLimit=vec(upper),
                radiusScale=float(style.radius),
                minAlpha=float(style.min_alpha),
                maxSurface=float(style.surface_limit),
                mode=style.mode,
                exposure=float(2.0**style.exposure),
                nearClip=float(max(nav.radius * 1e-6, nav.distance * 0.0002)),
                depthScale=float(nav.distance),
                count=count,
                bases=self.bases,
                directional=int(style.directional),
                learnedCount=count - self.scene.estimated,
                backgroundMode=style.background_mode,
            )
            for uniform, value in params.items():
                self.projection[uniform].value = value
            self.projection.run(group_x=(count + 127) // 128)
            ctx.memory_barrier(gl.SHADER_STORAGE_BARRIER_BIT)
            self.ssbos[3].bind_to_storage_buffer(3)
            if pick_threshold is not None:
                if footprint is not None:
                    return self._overlap(footprint, pick_threshold, count)
                target.use()
                ctx.viewport = (0, 0, *internal)
                target.clear(0.0, 0.0, 0.0, 0.0)
                self.pick["screen"].value = vec(internal)
                self.pick["cutoff"].value = float(pick_threshold)
                self.picker.render(mode=gl.TRIANGLE_STRIP, vertices=4, instances=count)
                return
            self.ellipse["screen"].value = vec(internal)
            ctx.enable_only(gl.BLEND)
            ctx.blend_equation = gl.FUNC_ADD
            ctx.blend_func = gl.ONE, gl.ONE_MINUS_SRC_ALPHA
            if clarity > 0.0:
                self._draw_surface_layers(internal, count)
            else:
                self.splats.render(mode=gl.TRIANGLE_STRIP, vertices=4, instances=count)
        self._resolve(nav, style, target, size, matrices, clarity)
        doc = getattr(self.scene, "edits", None)
        if markers and doc and doc.selected_count and not doc.preview.changed:
            self._mark(doc, internal, markers, cutoff)

    def _mark(self, doc, size, mode, cutoff):
        """Optional selection overlay. Only the annotation density is capped."""
        if self.marker_dirty:
            indices = np.flatnonzero(doc.selected)
            stride = max(1, (len(indices) + 49999) // 50000)
            ids = np.ascontiguousarray(indices[::stride], dtype="u4")
            self.marker_count = len(ids)
            if self.marked is None:
                self.marked = self.ctx.buffer(reserve=50000 * 4, dynamic=True)
            self.marked.write(ids)
            self.marker_dirty = False
        ctx = self.ctx
        ctx.enable_only(gl.BLEND)
        # Qt expects premultiplied color. Keep existing opaque viewport alpha
        # at one even where many translucent annotations overlap.
        ctx.blend_func = gl.ONE, gl.ONE_MINUS_SRC_ALPHA
        self.marked.bind_to_storage_buffer(3)
        self.markers["screen"].value = vec(size)
        self.markers["rings"].value = int(mode == 2)
        self.markers["cutoff"].value = float(cutoff)
        if mode == 2:
            self.mark.render(mode=gl.LINE_STRIP, vertices=33, instances=self.marker_count)
        else:
            ctx.point_size = 3.0
            self.mark.render(mode=gl.POINTS, vertices=1, instances=self.marker_count)
            ctx.point_size = 1.0
        ctx.enable_only(0)
        self.ssbos[3].bind_to_storage_buffer(3)

    def _overlap(self, mask, threshold, count):
        """Mark every Gaussian intersecting the stroke, including occluded rows."""
        # The fragment pass needs no per-pixel output. Reuse the cleared
        # internal render target and temporarily borrow the geometry binding.
        h, w = mask.shape
        ctx = self.ctx
        texture = hits = None
        try:
            texture = ctx.texture(
                (w, h), 1, np.ascontiguousarray(mask[::-1]), dtype="f1", alignment=1
            )
            texture.use(location=0)
            hits = ctx.buffer(reserve=count * 4)
            hits.clear()
            hits.bind_to_storage_buffer(0)
            self.overlap["screen"].value = vec((w, h))
            self.overlap["cutoff"].value = float(threshold)
            self.stroke.render(mode=gl.TRIANGLE_STRIP, vertices=4, instances=count)
            ctx.memory_barrier()
            return np.frombuffer(hits.read(), dtype="u4") != 0
        finally:
            self.ssbos[0].bind_to_storage_buffer(0)
            drop(hits, texture)

    def pick_ids(self, nav, style, size, threshold, footprint=None):
        """Read an ID image only for editing. Its origin matches mouse coordinates."""
        width, height = size
        if footprint is not None:
            if footprint.shape != (height, width) or footprint.dtype != np.uint8:
                raise ValueError("The selection mask does not match the viewport.")
            return self.draw(nav, style, None, size, pick_threshold=threshold, footprint=footprint)
        texture = self.ctx.texture(size, 1, dtype="f4")
        framebuffer = None
        try:
            framebuffer = self.ctx.framebuffer([texture])
            self.draw(nav, style, framebuffer, size, pick_threshold=threshold)
            raw = framebuffer.read(components=1, dtype="f4", alignment=1)
            return np.frombuffer(raw, "f4").reshape(height, width)[::-1].astype("i4") - 1
        finally:
            drop(framebuffer, texture)

    def _draw_surface_layers(self, internal, count):
        """Collect depth evidence, separate contributions, then estimate local trust."""
        ctx = self.ctx
        # Half-resolution moments give a depth estimate without copying neighboring color.
        self.guidance.use()
        ctx.viewport = (0, 0, *self.guide.size)
        self.guidance.clear(0.0, 0.0, 0.0, 0.0)
        self.guides["screen"].value = vec(internal)
        self.drawGuide.render(mode=gl.TRIANGLE_STRIP, vertices=4, instances=count)
        self.fbo.use()
        ctx.viewport = (0, 0, *internal)
        self.guide.use(location=0)
        self.transfer["screen"].value = vec(internal)
        # The four targets share one alpha, preserving the source transmittance for all layers.
        self.drawTransfer.render(mode=gl.TRIANGLE_STRIP, vertices=4, instances=count)
        ctx.enable_only(0)
        self.maskBuffer.use()
        ctx.viewport = (0, 0, *self.mask.size)
        self.extra[2].use(location=1)
        # Reduce evidence to a confidence map. display.frag still checks the individual pixel.
        self.regional.render(mode=gl.TRIANGLES, vertices=3)

    def _resolve(self, nav, style, target, size, matrices, clarity):
        """Composite into the requested output framebuffer, even when the scene is empty."""
        ctx = self.ctx
        width, height = size
        target.use()
        ctx.viewport = (0, 0, width, height)
        ctx.enable_only(0)
        focal, principal = nav.lens(width, height)
        self.texture.use(location=0)
        if clarity > 0.0:
            self.mask.use(location=1)
            for binding, texture in enumerate(self.extra, 2):
                texture.use(location=binding)
        grid_spacing = 10.0 ** round(math.log10(nav.distance / 12))
        for uniform, value in dict(
            **matrices,
            screen=vec(size),
            focal=vec(focal),
            principal=vec(principal),
            result=0,
            background=vec(style.background),
            grid=int(style.grid),
            spacing=float(grid_spacing),
            confidenceMap=1,
            loose=2,
            finish=3,
            mass=4,
            clarity=clarity,
        ).items():
            self.finish[uniform].value = value
        # Only a recorded camera has a known input exposure to restore.
        gain = 1.0
        if (
            style.capture_tone
            and style.mode == 0
            and self.scene
            and self.scene.exposure_offsets is not None
        ):
            if 0 <= nav.camera < len(self.scene.exposure_offsets):
                gain = math.exp(-float(self.scene.exposure_offsets[nav.camera]))
        self.finish["captureGain"].value = gain
        self.finish["highlight"].value = int(style.show_correction)
        self.display.render(mode=gl.TRIANGLES, vertices=3)
