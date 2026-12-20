"""Native live viewport, scene controls, orbit pivot and camera overlays."""

from __future__ import annotations

import time
import traceback

import moderngl as gl
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QCursor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPolygonF,
    QSurfaceFormat,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QButtonGroup, QFrame, QMenu, QSizePolicy, QWidget

from gpu import Renderer, Shading, drop
from scene import Navigation
from ui import (
    BLUE,
    TEXT,
    action,
    button,
    glyph,
    hbox,
    label,
    separator,
    tool,
    vbox,
    widget,
)


def configure_gl():
    """Request the renderer’s OpenGL profile before creating QApplication."""
    f = QSurfaceFormat()
    f.setRenderableType(QSurfaceFormat.OpenGL)
    f.setProfile(QSurfaceFormat.CoreProfile)
    f.setVersion(4, 3)
    f.setSwapInterval(1)
    f.setSamples(0)
    f.setAlphaBufferSize(8)
    f.setDepthBufferSize(0)
    f.setStencilBufferSize(0)
    QSurfaceFormat.setDefaultFormat(f)


class Canvas(QOpenGLWidget):
    """Own the GL context and interactive camera. Qt overlays are drawn by HeadsUp."""

    changed = Signal()
    interacted = Signal()
    opened = Signal(str)
    failed = Signal(str)
    contextMenu = Signal(object)
    message = Signal(str)
    frameRate = Signal(float)
    keyCommand = Signal(str)

    def __init__(self, parent):
        """Keep the camera and display preferences alive across OpenGL context recreation."""
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.nav = Navigation()
        self.style = Shading(grid=True)
        self.ctx = self.gpu = None
        self.broken = None
        self.tool = "orbit"
        self.drag = None
        self.old = None
        self.fast = False
        self.fast_timer = QTimer(self)
        self.fast_timer.setSingleShot(True)
        self.fast_timer.timeout.connect(self.end_fast)
        self.motion_scale = 1.0
        self._tic = 0
        self._count = 0
        self._frame = 0
        self.hud = None
        self.edit_tools = None
        self.device_name = ""
        self.setMinimumSize(288, 224)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.visible_cloud = True
        self._surface = None
        self._surface_id = None

    def initializeGL(self):
        """Bind the renderer to the Qt context and register context-loss cleanup."""
        try:
            self.ctx = gl.create_context(require=430)
            self.gpu = Renderer(self.ctx)
            self.device_name = self.gpu.device
            self.context().aboutToBeDestroyed.connect(self.cleanup)
            self.broken = None
            self.opened.emit(self.device_name)
        except Exception:
            self.fail()

    def cleanup(self):
        """Release GPU resources while their owning context is current."""
        if self.gpu:
            self.makeCurrent()
            self.gpu.release()
            self.gpu = None
            self._surface = None
            self._surface_id = None
            self.doneCurrent()

    def fail(self):
        self.broken = traceback.format_exc()
        self.failed.emit(self.broken)

    def paintGL(self):
        """Render at the current interaction scale and publish view changes on the GUI thread."""
        if self.broken or not self.gpu:
            return
        try:
            ratio = self.devicePixelRatioF()
            size = (max(1, round(self.width() * ratio)), max(1, round(self.height() * ratio)))
            fbo_id = self.defaultFramebufferObject()
            if self._surface_id != (fbo_id, size):
                self._surface = self.ctx.detect_framebuffer(glo=fbo_id)
                self._surface_id = (fbo_id, size)
            original = self.nav.scene
            if not self.visible_cloud:
                self.nav.scene = None
            try:
                self.gpu.draw(
                    self.nav,
                    self.style,
                    self._surface,
                    size,
                    self.motion_scale if self.fast else 1.0,
                    highlights=self.edit_tools.panel.highlight_mode if self.edit_tools else 0,
                    markers=self.edit_tools.panel.markers.currentIndex() if self.edit_tools else 0,
                    region=self.edit_tools.panel.volume_tool.preview if self.edit_tools else None,
                    cutoff=self.edit_tools.panel.front.value() / 100.0 if self.edit_tools else 0.05,
                )
            finally:
                self.nav.scene = original
            self._frame += 1
            now = time.perf_counter()
            if now - self._tic > 1.2:
                self._count = 0
                self._tic = now
            self._count += 1
            if now - self._tic > 0.45 and self._count > 2:
                self.frameRate.emit(self._count / (now - self._tic))
                self._count = 0
                self._tic = now
        except Exception:
            self.fail()

    def snapshot(self, size=None):
        """Render a full-resolution image into a private framebuffer with Qt overlays excluded."""
        if not self.gpu or self.broken:
            raise RuntimeError("The OpenGL viewport is unavailable.")
        if not self.visible_cloud:
            raise RuntimeError("Turn on the splat in the Scene Collection first.")
        if size is None:
            d = self.devicePixelRatioF()
            size = (round(self.width() * d), round(self.height() * d))
        self.makeCurrent()
        temp = None
        try:
            temp = self.ctx.simple_framebuffer(size, components=4)
            self.gpu.draw(self.nav, self.style, temp, size)
            data = temp.read(components=4, alignment=1)
            return (
                QImage(data, *size, size[0] * 4, QImage.Format_RGBA8888)
                .mirrored(False, True)
                .copy()
            )
        finally:
            drop(temp)
            self.doneCurrent()
            self.update()

    def pick_ids(self, threshold, footprint=None):
        """Read the current camera at mouse resolution, without altering PNG output."""
        if self.broken or not self.gpu or not self.nav.scene or not self.visible_cloud:
            return None
        self.makeCurrent()
        try:
            return self.gpu.pick_ids(
                self.nav, self.style, (self.width(), self.height()), threshold, footprint
            )
        except (MemoryError, RuntimeError, gl.Error) as exc:
            self.message.emit(f"Could not pick splats. {exc}")
            return None
        finally:
            if self._surface is not None:
                self._surface.use()
            self.doneCurrent()
            self.update()

    def redraw(self, moving=False):
        """Schedule painting and defer a native-resolution refresh during a drag."""
        if moving and self.motion_scale != 1.0:
            self.fast = True
            self.fast_timer.start(130)
        self.update()
        if self.hud:
            self.hud.update()
        self.changed.emit()

    def end_fast(self):
        if self.fast:
            self.fast = False
            self.update()

    def set_scene(self, scene, preserve=False):
        """Replace the model, optionally preserving the current orbit across trainer previews."""
        if preserve and self.nav.scene is not None:
            state = self.nav.state()
            up = self.nav.up.copy()
            self.nav.reset(scene)
            self.nav.restore(state)
            # A changing preview cloud must not move the axis underneath a drag.
            self.nav.up = up
        else:
            self.nav.reset(scene)
            self.style = Shading(grid=scene is None)
            self.visible_cloud = True
        self.redraw()

    def go(self, index, moving=False):
        """Move directly to a recovered camera by its zero-based index."""
        if self.nav.scene:
            self.nav.goto(index)
            self.redraw(moving)

    def home(self):
        self.interacted.emit()
        scene = self.nav.scene
        self.nav.reset(scene)
        self.redraw()

    def frame(self):
        self.interacted.emit()
        self.nav.frame(self.width() / max(1, self.height()))
        self.redraw()

    def focus_at(self, point=None):
        """Convert a widget position to camera pixels before picking the orbit target."""
        self.interacted.emit()
        if point is None:
            point = self.mapFromGlobal(QCursor.pos())
            if not self.rect().contains(point):
                point = self.rect().center()
        if self.nav.focus(point.x(), point.y(), self.width(), self.height()):
            self.redraw()
            if self.hud:
                self.hud.pivot_at_center()
        else:
            self.message.emit("No splat near that point. Try a visible surface.")

    def set_axis(self, axis, sign):
        self.interacted.emit()
        self.nav.axis(axis, sign)
        self.redraw()

    def level_horizon(self):
        """Straighten a tilted view without recentering the subject."""
        if self.nav.scene:
            self.interacted.emit()
            self.nav.level_horizon()
            self.redraw()

    def set_keep_upright(self, enabled):
        self.nav.keep_upright = enabled
        if enabled:
            self.level_horizon()

    def set_tool(self, mode):
        self.tool = mode
        if self.edit_tools:
            self.edit_tools.panel.tool_changed(mode)
        self.setCursor(
            {
                "orbit": Qt.ArrowCursor,
                "pan": Qt.OpenHandCursor,
                "zoom": Qt.SizeVerCursor,
                "focus": Qt.CrossCursor,
                "roll": Qt.SizeAllCursor,
            }.get(mode, Qt.CrossCursor)
        )
        self.setFocus()

    def mousePressEvent(self, event):
        """Resolve an axis click before choosing a drag operation from the button and modifiers."""
        self.setFocus(Qt.MouseFocusReason)
        self.interacted.emit()
        at = event.position()
        if event.button() == Qt.LeftButton and self.hud:
            hit = self.hud.axis_hit(at)
            if hit:
                self.set_axis(*hit)
                return
        if self.edit_tools and self.edit_tools.press(event):
            self.drag = None
            self.old = None
            event.accept()
            return
        self.old = at
        self.pressed = at
        self.drag = self.tool
        if event.button() == Qt.MiddleButton or (
            self.edit_tools and event.modifiers() & Qt.AltModifier
        ):
            self.drag = "orbit"
        if event.button() == Qt.RightButton or event.modifiers() & Qt.ShiftModifier:
            self.drag = "pan"
        elif event.modifiers() & Qt.ControlModifier:
            self.drag = "zoom"
        if self.drag == "focus":
            self.focus_at(at)
            self.drag = None
        elif self.drag in ("pan", "orbit"):
            self.setCursor(Qt.ClosedHandCursor)
        event.accept()

    def leaveEvent(self, event):
        if self.edit_tools:
            self.edit_tools.panel.volume_tool.clear_hover()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event):
        if self.edit_tools and self.edit_tools.move(event):
            event.accept()
            return
        if self.drag is None or self.old is None or not event.buttons():
            return
        pos = event.position()
        d = pos - self.old
        self.old = pos
        dx, dy = d.x(), d.y()
        if self.drag == "orbit":
            self.nav.orbit(dx * 0.0052, dy * 0.0052)
        elif self.drag == "pan":
            self.nav.pan(dx, dy, self.height())
        elif self.drag == "roll":
            self.nav.roll(dx * 0.007)
        else:
            self.nav.dolly((dx - dy) * 0.045)
        self.redraw(True)
        event.accept()

    def mouseReleaseEvent(self, event):
        if self.edit_tools and self.edit_tools.release(event):
            self.end_fast()
            event.accept()
            return
        if (
            event.button() == Qt.RightButton
            and hasattr(self, "pressed")
            and (event.position() - self.pressed).manhattanLength() < 3
        ):
            self.contextMenu.emit(event.globalPosition().toPoint())
        self.drag = None
        self.old = None
        self.setCursor(
            {
                "orbit": Qt.ArrowCursor,
                "pan": Qt.OpenHandCursor,
                "zoom": Qt.SizeVerCursor,
                "roll": Qt.SizeAllCursor,
            }.get(self.tool, Qt.CrossCursor)
        )
        self.end_fast()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drag = None
            if self.edit_tools:
                if self.tool == "polygon":
                    if self.edit_tools.path:
                        self.edit_tools.complete()
                    event.accept()
                    return
                if self.tool == "measure":
                    event.accept()
                    return
                self.edit_tools.before_focus()
            self.focus_at(event.position())
        event.accept()

    def wheelEvent(self, event):
        self.interacted.emit()
        value = (
            event.angleDelta().y() / 120.0
            if event.angleDelta().y()
            else event.pixelDelta().y() / 60.0
        )
        if self.edit_tools and self.tool == "volume" and event.modifiers() & Qt.AltModifier:
            if self.edit_tools.panel.available():
                self.edit_tools.panel.volume_tool.resize_by(value)
            event.accept()
            return
        if (
            self.edit_tools
            and self.tool in ("brush", "sphereBrush")
            and event.modifiers() & Qt.AltModifier
        ):
            self.edit_tools.set_radius(1 if value > 0 else -1)
            event.accept()
            return
        if self.edit_tools:
            self.edit_tools.cancel()
        if event.modifiers() & Qt.ControlModifier:
            self.nav.fovy = float(np.clip(self.nav.fovy - value * 2, 8, 120))
            self.nav.camera = -1
        else:
            self.nav.dolly(value)
        self.redraw(True)
        event.accept()

    def keyPressEvent(self, event):
        """Handle viewport navigation while preserving normal Qt routing for other keys."""
        key = event.key()
        if self.edit_tools and self.edit_tools.key(event):
            event.accept()
            return
        if event.modifiers() & Qt.AltModifier:
            super().keyPressEvent(event)
            return
        if key == Qt.Key_V and event.modifiers() == Qt.NoModifier:
            if not event.isAutoRepeat():
                self.keyCommand.emit("clarity")
        elif key in (Qt.Key_1, Qt.Key_3, Qt.Key_7):
            self.set_axis(
                {Qt.Key_1: 1, Qt.Key_3: 0, Qt.Key_7: 2}[key],
                (-1 if event.modifiers() & Qt.ControlModifier else 1)
                * (-1 if key == Qt.Key_1 else 1),
            )
        elif key in (Qt.Key_W, Qt.Key_A, Qt.Key_S, Qt.Key_D, Qt.Key_Q, Qt.Key_E):
            self.interacted.emit()
            x, y, z = self.nav.R
            v = {Qt.Key_W: z, Qt.Key_S: -z, Qt.Key_A: -x, Qt.Key_D: x, Qt.Key_E: -y, Qt.Key_Q: y}[
                key
            ]
            self.nav.camera = -1
            self.nav.target += (
                v * self.nav.distance * (0.075 if event.modifiers() & Qt.ShiftModifier else 0.016)
            )
            self.redraw(True)
        elif key in (
            Qt.Key_Left,
            Qt.Key_Right,
            Qt.Key_Space,
            Qt.Key_G,
            Qt.Key_C,
            Qt.Key_F,
            Qt.Key_Home,
            Qt.Key_Period,
        ):
            self.keyCommand.emit(
                {
                    Qt.Key_Left: "prev",
                    Qt.Key_Right: "next",
                    Qt.Key_Space: "play",
                    Qt.Key_G: "grid",
                    Qt.Key_C: "path",
                    Qt.Key_F: "focus",
                    Qt.Key_Home: "home",
                    Qt.Key_Period: "frame",
                }[key]
            )
        else:
            return super().keyPressEvent(event)
        event.accept()


class HeadsUp(QWidget):
    """Camera-space helper geometry. Overlays never enter PLY, SPLAT or PNG exports."""

    def __init__(self, parent, canvas):
        super().__init__(parent)
        self.canvas = canvas
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.path = False
        self.frame_gate = False
        self.axes = True
        self.captions = True
        self.show_crop = True
        self.pivot = False
        self.pivot_timer = QTimer(self)
        self.pivot_timer.setSingleShot(True)
        self.pivot_timer.timeout.connect(self.pivot_off)

    def pivot_at_center(self):
        self.pivot = True
        self.pivot_timer.start(800)
        self.update()

    def pivot_off(self):
        self.pivot = False
        self.update()

    def axis_points(self):
        """Project world-axis directions into screen space for drawing and picking."""
        center = QPointF(self.width() - 59, 56)
        points = []
        for axis, direction in enumerate(self.canvas.nav.R.T):
            for sign in (-1, 1):
                endpoint = center + QPointF(direction[0] * sign * 32, direction[1] * sign * 32)
                points.append((direction[2] * sign, axis, sign, endpoint))
        return center, sorted(points, key=lambda x: -x[0])

    def axis_hit(self, position):
        if self.axes:
            for _, axis, sign, endpoint in reversed(self.axis_points()[1]):
                if (position.x() - endpoint.x()) ** 2 + (
                    position.y() - endpoint.y()
                ) ** 2 < 11.5**2:
                    return axis, sign
        return None

    def gizmo(self, painter):
        """Paint the far axis ends first so the nearer controls remain visible and pickable."""
        center, points = self.axis_points()
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(19, 19, 19, 85))
        painter.drawEllipse(center, 48, 48)
        font = QFont("Segoe UI")
        font.setPixelSize(12)
        font.setBold(True)
        painter.setFont(font)
        for depth, axis, sign, endpoint in points:
            color = QColor(("#ff5975", "#8cdb3e", "#5099ff")[axis])
            if sign < 0:
                color = color.darker(130)
            painter.setPen(QPen(color, 1.7))
            painter.drawLine(center, endpoint)
            painter.setBrush(color if sign > 0 else QColor(42, 42, 42, 180))
            radius = 9 if sign > 0 else 5
            painter.drawEllipse(endpoint, radius, radius)
            if sign > 0:
                painter.setPen(QColor("#242424"))
                painter.drawText(
                    QRectF(endpoint.x() - 10, endpoint.y() - 10, 20, 19),
                    Qt.AlignCenter,
                    "XYZ"[axis],
                )

    def geometry(self, painter):
        """Draw projected camera and selection guides independently of the splat renderer."""
        nav = self.canvas.nav
        width, height = self.width(), self.height()
        focal, principal = nav.lens(width, height)

        def project(world):
            camera_space = (world - nav.C) @ nav.R.T
            screen = (
                camera_space[:, :2] / np.maximum(camera_space[:, 2:], nav.distance * 0.001) * focal
                + principal
            )
            return screen, (camera_space[:, 2] > nav.distance * 0.003) & (abs(screen) < 50000).all(
                1
            )

        if self.path and nav.scene and nav.scene.cameras:
            self._draw_camera_path(painter, project, nav)
        if self.show_crop and self.canvas.style.bounds is not None:
            self._draw_crop_box(painter, project)
        if self.frame_gate and nav.scene and nav.scene.cameras:
            self._draw_frame_gate(painter, nav, width, height)
        if self.pivot:
            at = QPointF(*principal)
            painter.setPen(QPen(QColor(25, 25, 25), 3.8))
            painter.drawEllipse(at, 8, 8)
            painter.setPen(QPen(QColor(255, 165, 75), 2.0))
            painter.drawEllipse(at, 8, 8)
            painter.drawLine(at - QPointF(14, 0), at + QPointF(14, 0))
            painter.drawLine(at - QPointF(0, 14), at + QPointF(0, 14))

    def _draw_camera_path(self, painter, project, nav):
        """Outline the path, then draw a sampling of frusta at the recovered centers."""
        cameras = nav.scene.playback
        screen_centers, in_front = project(cameras.centers)
        for pen in (QPen(QColor(15, 15, 15, 170), 3.8), QPen(QColor("#ffac55"), 1.4)):
            painter.setPen(pen)
            for index in range(1, len(screen_centers)):
                if in_front[index - 1] and in_front[index]:
                    painter.drawLine(
                        QPointF(*screen_centers[index - 1]), QPointF(*screen_centers[index])
                    )
        stride = max(1, len(screen_centers) // 60)
        frusta = np.array(
            [
                [0.0, 0.0, 0.0],
                [-0.43, -0.6, 1.0],
                [0.43, -0.6, 1.0],
                [0.43, 0.6, 1.0],
                [-0.43, 0.6, 1.0],
            ]
        )
        frusta[:, 0] *= cameras.shape[1] / cameras.shape[0] / 0.72
        painter.setPen(QPen(QColor(253, 194, 113, 215), 1.2))
        for i in range(0, len(screen_centers), stride):
            if not in_front[i]:
                continue
            center = cameras.centers[i]
            projected, valid = project(center + frusta @ cameras.rotation[i] * nav.radius * 0.022)
            if valid.all() and np.linalg.norm(projected[1] - projected[0]) < 100:
                painter.drawPolygon(QPolygonF([QPointF(*pixel) for pixel in projected[1:]]))
                for corner in projected[1:]:
                    painter.drawLine(QPointF(*projected[0]), QPointF(*corner))

    def _draw_crop_box(self, painter, project):
        """Each corner uses three bits. Flipping one bit follows an edge of the box."""
        bounds = self.canvas.style.bounds
        corners = np.asarray([[bounds[(i >> j) & 1, j] for j in range(3)] for i in range(8)])
        projected, valid = project(corners)
        painter.setPen(QPen(QColor(255, 164, 70, 220), 1.5, Qt.DashLine))
        for i in range(8):
            for bit in (1, 2, 4):
                j = i ^ bit
                if i < j and valid[i] and valid[j]:
                    painter.drawLine(QPointF(*projected[i]), QPointF(*projected[j]))

    def _draw_frame_gate(self, painter, nav, width, height):
        """Letterbox the overlay to the recorded aspect ratio without changing the camera."""
        image_height, image_width = nav.scene.playback.shape
        aspect = image_width / image_height
        frame_width = min(height * aspect, width)
        frame_height = frame_width / aspect
        box = QRectF(
            (width - frame_width) / 2, (height - frame_height) / 2, frame_width, frame_height
        )
        mask = QColor(10, 10, 10, 145)
        painter.fillRect(QRectF(0, 0, box.left(), height), mask)
        painter.fillRect(QRectF(box.right(), 0, width - box.right(), height), mask)
        painter.fillRect(QRectF(0, 0, width, box.top()), mask)
        painter.fillRect(QRectF(0, box.bottom(), width, height - box.bottom()), mask)
        painter.setPen(QPen(QColor("#dfdfdf"), 1, Qt.DashLine))
        painter.drawRect(box.adjusted(0, 0, -1, -1))

    def paintEvent(self, event):
        """Draw navigation guides and captions on a transparent Qt layer above the GL image."""
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setBrush(Qt.NoBrush)
            self.geometry(painter)
            if self.captions:
                nav = self.canvas.nav
                font = QFont("Segoe UI")
                font.setPixelSize(13)
                font.setWeight(QFont.Medium)
                painter.setFont(font)
                title = f"Camera {nav.camera + 1:03d}" if nav.camera >= 0 else "User Perspective"
                lines = [title]
                if nav.scene:
                    lines.append(
                        painter.fontMetrics().elidedText(
                            nav.scene.name, Qt.ElideRight, max(120, self.width() - 190)
                        )
                    )
                for i, text in enumerate(lines):
                    at = QPointF(60, 24 + i * 18)
                    painter.setPen(QColor(0, 0, 0, 220))
                    for x, y in [(1, 0), (0, 1), (-1, 0), (0, -1)]:
                        painter.drawText(at + QPointF(x, y), text)
                    painter.setPen(QColor("#eeeeee") if i == 0 else QColor("#ffc27f"))
                    painter.drawText(at, text)
            if self.axes:
                self.gizmo(painter)
            if self.canvas.edit_tools:
                self.canvas.edit_tools.draw(painter)
        finally:
            painter.end()


class Viewport(QFrame):
    """Keep navigation, overlays, source actions and transient messages above the GL canvas."""

    choose = Signal(str)

    def __init__(self):
        super().__init__()
        self.canvas = Canvas(self)
        self.hud = HeadsUp(self, self.canvas)
        self.canvas.hud = self.hud
        self.setMinimumSize(392, 290)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._build_navigation_tools()
        self._build_landing_panel()
        self._build_toast()
        self.canvas.message.connect(self.message)
        self.canvas.contextMenu.connect(self.popup)
        self.canvas.failed.connect(self.failure)
        self.canvas.changed.connect(self.refresh)
        self._busy = False

    def _build_navigation_tools(self):
        """Set up the mutually exclusive mouse tools and separate one-shot actions."""
        # Share actions between View and the viewport menu, including in full screen.
        self.upright_action = QAction("Keep orbit upright", self)
        self.upright_action.setCheckable(True)
        self.upright_action.setChecked(self.canvas.nav.keep_upright)
        self.upright_action.toggled.connect(self.canvas.set_keep_upright)
        self.level_action = QAction("Level horizon", self)
        self.level_action.setShortcut("L")
        self.level_action.triggered.connect(self.canvas.level_horizon)

        self.rail = widget("Floating")
        self.rail.setParent(self)
        rail_layout = vbox(self.rail, 2, (3, 4, 3, 4))
        self.tools = QButtonGroup(self)
        self.actions = {}
        for name, tooltip in [
            ("orbit", "Orbit  ·  Left or middle drag  ·  L to level"),
            ("pan", "Pan  ·  Shift + drag"),
            ("zoom", "Dolly  ·  Wheel or Ctrl + drag"),
            ("roll", "Roll  ·  Drag sideways  ·  L to level"),
            ("focus", "Set orbit center  ·  Double-click"),
        ]:
            control = tool(
                name,
                tooltip,
                lambda n=name: self.canvas.set_tool(n),
                True,
                32,
                TEXT,
                21,
                "FloatTool",
            )
            rail_layout.addWidget(control)
            self.actions[name] = control
            self.tools.addButton(control)
        self.actions["orbit"].setChecked(True)
        rail_layout.addWidget(separator(False))
        rail_layout.addWidget(
            tool("home", "Reset view  ·  Home", self.canvas.home, False, 32, TEXT, 21, "FloatTool")
        )
        rail_layout.addWidget(
            tool(
                "max", "Frame scene  ·  Period", self.canvas.frame, False, 32, TEXT, 20, "FloatTool"
            )
        )
        self.rail.adjustSize()
        self.rail.move(10, 10)

    def _build_landing_panel(self):
        """Offer only the local examples and actions available before a scene is loaded."""
        from studio_config import FULL_NAME

        self.landing = widget("Landing")
        self.landing.setParent(self)
        landing_layout = vbox(self.landing, 9, (24, 21, 24, 18))
        row = hbox(space=12)
        row.addWidget(glyph("mark", size=46))
        brand = vbox(space=0)
        brand.addWidget(label("Warp", "Welcome"))
        brand.addWidget(label(FULL_NAME, "Muted"))
        row.addLayout(brand, 1)
        landing_layout.addLayout(row)
        landing_layout.addSpacing(4)
        landing_layout.addWidget(separator(False))
        landing_layout.addSpacing(3)
        self.landTitle = label("Drop files into the viewport", "Banner", wrap=True)
        self.landInfo = label(
            "Use a video, overlapping photos or a saved splat.",
            "Note",
            wrap=True,
        )
        landing_layout.addWidget(self.landTitle)
        landing_layout.addWidget(self.landInfo)
        landing_layout.addSpacing(3)
        scan = button(
            "Import video or photos", lambda: self.choose.emit("import"), "video", "Primary"
        )
        scan.setFixedHeight(36)
        landing_layout.addWidget(scan)
        row = hbox(space=8)
        row.addWidget(button("Photo folder", lambda: self.choose.emit("folder"), "folder"), 1)
        row.addWidget(button("Open splat", lambda: self.choose.emit("open"), "cube"), 1)
        landing_layout.addLayout(row)
        landing_layout.addWidget(
            button("Import COLMAP solve…", lambda: self.choose.emit("colmap"), "camera", "Flat")
        )
        self.landing.setFixedWidth(384)

    def _build_toast(self):
        self.overlay = widget("Toast")
        self.overlay.setParent(self)
        toast_layout = hbox(self.overlay, 9, (12, 7, 12, 7))
        toast_layout.addWidget(glyph("info", BLUE, 15))
        self.note = label()
        toast_layout.addWidget(self.note)
        self.overlay.hide()
        self.note_timer = QTimer(self)
        self.note_timer.setSingleShot(True)
        self.note_timer.timeout.connect(self.overlay.hide)

    def popup(self, pos):
        menu = QMenu(self)
        action(menu, "Reset view", self.canvas.home, "home")
        action(menu, "Frame scene", self.canvas.frame, "max")
        at = self.canvas.mapFromGlobal(pos)
        action(menu, "Set orbit center here", lambda: self.canvas.focus_at(at), "focus")
        menu.addAction(self.upright_action)
        menu.addAction(self.level_action)
        if self.canvas.edit_tools:
            panel = self.canvas.edit_tools.panel
            menu.addSeparator()
            for name, caption in (
                ("frame", "Frame selection"),
                ("lock", "Lock selection"),
                ("hide", "Hide selection"),
                ("delete", "Delete selection"),
            ):
                item = action(menu, caption, lambda n=name: panel.command(n))
                item.setEnabled(panel.buttons[name].isEnabled())
        menu.addSeparator()
        for n, t in (
            ("inspect", "Viewport settings"),
            ("snapshot", "Save viewport image"),
            ("export", "Export splat"),
        ):
            action(menu, t, lambda n=n: self.choose.emit(n))
        menu.exec(pos)
        menu.deleteLater()

    def failure(self, text):
        self.landTitle.setText("OpenGL 4.3 is unavailable")
        self.landInfo.setText(
            "Check your graphics driver and relaunch the app. The reconstruction log includes the error."
        )
        self.landing.show()
        self.arrange()

    def refresh(self):
        self.landing.setVisible(
            bool(self.canvas.broken) or (not self.canvas.nav.scene and not self._busy)
        )

    def set_busy(self, value):
        self._busy = value
        self.refresh()

    def arrange(self):
        """Position floating controls after a resize or a change of scene."""
        self.landing.setFixedWidth(min(384, self.width() - 40))
        self.landing.adjustSize()
        self.landing.move(
            (self.width() - self.landing.width()) // 2, (self.height() - self.landing.height()) // 2
        )
        self.overlay.adjustSize()
        bottom = 20
        if self.canvas.edit_tools and self.canvas.tool == "volume":
            self.canvas.edit_tools.panel.volume_tool.arrange()
            bottom += 43
        self.overlay.move(
            (self.width() - self.overlay.width()) // 2,
            self.height() - self.overlay.height() - bottom,
        )

    def message(self, text):
        self.note.setText(
            self.note.fontMetrics().elidedText(text, Qt.ElideMiddle, max(self.width() - 120, 150))
        )
        self.overlay.show()
        self.overlay.raise_()
        self.arrange()
        self.note_timer.start(3800)

    def resizeEvent(self, e):
        self.canvas.setGeometry(self.rect())
        self.hud.setGeometry(self.rect())
        self.arrange()
        super().resizeEvent(e)
