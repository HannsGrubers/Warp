"""Scrubbable camera track. Thumbnail pixels come from source frames, the viewport always renders the model."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImageReader, QPainter, QPen
from PySide6.QtWidgets import QFrame, QSizePolicy, QWidget

from ui import (
    BLUE,
    MUTE,
    TEXT,
    Elide,
    combo,
    glyph,
    hbox,
    icon,
    label,
    number,
    tool,
    vbox,
    widget,
)


def thumbnails(cams):
    """One scaled thumbnail from each of up to 72 evenly spaced views. Called off-thread."""
    result = {}
    if not cams or not cams.photos or not cams.photos.is_dir():
        return result
    for index in np.linspace(0, len(cams) - 1, min(72, len(cams))).round().astype(int):
        path = cams.photos / cams.names[index]
        if not path.is_file() or not path.resolve().is_relative_to(cams.photos.resolve()):
            continue
        reader = QImageReader(str(path))
        size = reader.size()
        if size.isValid():
            reader.setScaledSize(size.scaled(QSize(160, 144), Qt.KeepAspectRatio))
        image = reader.read()
        if not image.isNull():
            result[int(index)] = image
    return result


class Track(QWidget):
    """Paint the active camera index, ticks and an optional strip of sampled thumbnails."""

    scrub = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Drag across the track to view the model from the recovered cameras.")
        self.index = 0
        self.total = 0
        self.pictures = {}
        self.hover = -1
        self.setFixedHeight(77)

    def where(self, i):
        """Map a camera index into the drawable width of the timeline."""
        return 12 + round((self.width() - 24) * i / max(1, self.total - 1))

    def at(self, x):
        """Return the camera nearest the pointer, clamped at the ends."""
        fraction = min(1, max(0, (x - 12) / max(1, self.width() - 24)))
        return round(fraction * (self.total - 1))

    def mousePressEvent(self, e):
        if self.total and e.button() == Qt.LeftButton:
            self.scrub.emit(self.at(e.position().x()))

    def mouseMoveEvent(self, e):
        if self.total:
            self.hover = self.at(e.position().x())
            if e.buttons() & Qt.LeftButton:
                self.scrub.emit(self.hover)
            self.update()

    def wheelEvent(self, e):
        if self.total:
            self.scrub.emit(
                max(0, min(self.total - 1, self.index + (1 if e.angleDelta().y() < 0 else -1)))
            )

    def leaveEvent(self, e):
        self.hover = -1
        self.update()

    def paintEvent(self, e):
        """Draw representative thumbnail crops, a camera ruler and the current playhead."""
        if self.total <= 0:
            return
        painter = QPainter(self)
        try:
            width, height = self.width(), self.height()
            painter.fillRect(0, 0, width, height, QColor("#21242a"))
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.setFont(QFont("Segoe UI", 8))
            slots = min(self.total, max(4, width // 72))
            slot_width = (width - 16) / slots
            for slot in range(slots):
                target = round((self.total - 1) * (slot + 0.5) / slots)
                x = 8 + slot * slot_width
                rect = QRectF(x, 23, slot_width - 3, height - 29)
                painter.fillRect(rect, QColor("#333840"))
                if self.pictures:
                    closest = min(self.pictures, key=lambda t: abs(t - target))
                    thumbnail = self.pictures[closest]
                    thumb_width, thumb_height = thumbnail.width(), thumbnail.height()
                    scale = min(thumb_width / rect.width(), thumb_height / rect.height())
                    crop_width = rect.width() * scale
                    crop_height = rect.height() * scale
                    painter.drawImage(
                        rect,
                        thumbnail,
                        QRectF(
                            (thumb_width - crop_width) / 2,
                            (thumb_height - crop_height) / 2,
                            crop_width,
                            crop_height,
                        ),
                    )
                    painter.fillRect(rect, QColor(9, 13, 18, 28))
                else:
                    painter.setPen(QColor("#a4adbb"))
                    painter.drawText(rect, Qt.AlignCenter, str(target + 1))
            # Keep the selected frame legible even over a bright thumbnail.
            x = self.where(self.index)
            badge_width = max(36, painter.fontMetrics().horizontalAdvance(str(self.index + 1)) + 12)
            badge_left = max(2, min(x - badge_width // 2, width - badge_width - 2))
            badge = QRectF(badge_left, 2, badge_width, 18)
            # Choose major divisions near 70 screen pixels using a small set of readable intervals.
            step = max(1, math.ceil(self.total / (width / 70)))
            unit = 10 ** math.floor(math.log10(step))
            step = next(int(f * unit) for f in (1, 2, 2.5, 5, 10) if f * unit >= step)
            painter.setPen(QColor("#a3a3a3"))
            for i in range(0, self.total, max(1, step // 5)):
                x = self.where(i)
                tick_width = painter.fontMetrics().horizontalAdvance(str(i + 1)) + 7
                if (
                    i % step == 0
                    and x + tick_width < width
                    and (x + tick_width < badge.left() or x > badge.right() + 2)
                ):
                    painter.setPen(QColor("#bdc4ce"))
                    painter.drawText(QPointF(x + 4, 14), str(i + 1))
                    painter.drawLine(x, 6, x, 20)
                else:
                    painter.setPen(QColor("#515864"))
                    painter.drawLine(x, 15, x, 20)
            if self.hover >= 0:
                hover_x = self.where(self.hover)
                painter.setPen(QPen(QColor(240, 240, 240, 190), 1.5))
                painter.drawLine(hover_x, 4, hover_x, height - 2)
            x = self.where(self.index)
            blue = QColor("#83b6ff")
            painter.setPen(QPen(blue, 2))
            painter.drawLine(x, 6, x, height)
            painter.setPen(Qt.NoPen)
            painter.setBrush(blue)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.drawRoundedRect(badge, 4, 4)
            painter.setPen(QColor("#111a26"))
            painter.drawText(badge, Qt.AlignCenter, str(self.index + 1))
        finally:
            painter.end()


class Timeline(QFrame):
    """Play the recovered camera sequence in retained-image order."""

    goto = Signal(int, bool)

    def __init__(self):
        """Keep playback and navigation attached to the same retained camera indices."""
        super().__init__()
        self.setObjectName("Timeline")
        self.layout_ = vbox(self, 0)
        self.bar = widget("Bar", 34)
        self.layout_.addWidget(self.bar)
        layout = hbox(self.bar, 4, (10, 0, 8, 0))
        layout.addWidget(glyph("film", MUTE, 17))
        layout.addWidget(label("Camera Track", "Field"))
        layout.addSpacing(8)
        self.title = Elide("", "Muted")
        layout.addWidget(self.title, 1)
        self.first = tool("first", "First camera", lambda: self.seek(0))
        self.previous = tool("prev", "Previous camera  ·  Left", lambda: self.step(-1))
        self.play = tool(
            "play", "Play camera track  ·  Space", self.toggle_play, False, 26, TEXT, 18
        )
        self.next = tool("next", "Next camera  ·  Right", lambda: self.step(1))
        self.end = tool("last", "Last camera", lambda: self.seek(self.track.total - 1))
        for item in (self.first, self.previous, self.play, self.next, self.end):
            layout.addWidget(item)
        layout.addStretch(1)
        self.speed = combo([("4 fps", 4), ("8 fps", 8), ("12 fps", 12), ("24 fps", 24)])
        self.speed.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.speed.setFixedWidth(76)
        self.speed.setCurrentIndex(1)
        self.speed.setToolTip("Playback speed in recovered views per second")
        layout.addWidget(self.speed)
        layout.addSpacing(5)
        self.current = number(1, 1, 1)
        self.current.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.current.setFixedWidth(64)
        self.current.setToolTip("Jump to a camera")
        layout.addWidget(self.current)
        self.count = label(" / 0", "Muted")
        layout.addWidget(self.count)
        self.collapse = tool(
            "thumbnails", "Hide camera thumbnails", self.toggle_strip, check=True, pixels=17
        )
        self.collapse.setChecked(True)
        layout.addWidget(self.collapse)
        self.track = Track()
        self.layout_.addWidget(self.track)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.advance)
        self.speed.currentIndexChanged.connect(self.set_rate)
        self.current.valueChanged.connect(lambda n: self.seek(n - 1))
        self.track.scrub.connect(lambda i: self.seek(i, True))
        self.cams = None
        self._expanded = True
        self.hide()

    def set_cameras(self, cams, index=0, retain=False):
        """Reset playback when the active solution or available views change."""
        if not retain:
            self.stop()
            self.track.pictures = {}
        self.cams = cams
        self.track.total = len(cams) if cams else 0
        self.current.blockSignals(True)
        self.current.setRange(1, max(1, self.track.total))
        self.current.blockSignals(False)
        self.count.setText(" / " + str(self.track.total))
        self.setVisible(bool(cams))
        if cams:
            self.set_index(index)

    def set_thumbnails(self, images):
        self.track.pictures = images
        self.track.update()

    def set_index(self, i):
        """Change the selection while synchronizing the strip and numeric control."""
        if not self.cams:
            return
        if i >= 0:
            i = min(len(self.cams) - 1, int(i))
            self.current.blockSignals(True)
            self.current.setValue(i + 1)
            self.current.blockSignals(False)
            self.track.index = i
            self.track.update()
            self.title.setText(self.cams.names[i])
        else:
            self.title.setText("Free view")

    def seek(self, i, drag=False):
        self.stop()
        self.jump(i, drag)

    def jump(self, i, motion):
        if self.cams:
            i = max(0, min(len(self.cams) - 1, i))
            self.set_index(i)
            self.goto.emit(i, motion)

    def step(self, n):
        if self.cams:
            self.seek((self.track.index + n) % len(self.cams))

    def advance(self):
        """Advance a playback tick. Manual input and timer ticks share the same index space."""
        if self.cams:
            self.jump((self.track.index + 1) % len(self.cams), True)

    def set_rate(self):
        self.timer.setInterval(round(1000 / self.speed.currentData()))

    def toggle_play(self):
        if not self.cams:
            return
        if self.timer.isActive():
            self.stop()
        else:
            self.play.setIcon(icon("pause", BLUE))
            self.set_rate()
            self.timer.start()

    def stop(self):
        self.timer.stop()
        self.play.setIcon(icon("play"))

    def toggle_strip(self):
        self._expanded = not self._expanded
        self.track.setVisible(self._expanded)
        self.collapse.setChecked(self._expanded)
        self.collapse.setToolTip(("Hide" if self._expanded else "Show") + " camera thumbnails")
        self.collapse.setAccessibleName(self.collapse.toolTip())
        self.updateGeometry()
