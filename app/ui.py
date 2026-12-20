"""Shared Qt controls and icon paths. Widget object names select rules in assets/studio.qss."""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from studio_config import ASSETS

TEXT = "#e2e6ed"
MUTE = "#acb4c0"
BLUE = "#91beff"
ORANGE = "#ffa055"
GREEN = "#9ad396"
PINK = "#ff8997"
VIOLET = "#b79ae9"
ICONS = {
    "edit": "M4 15l11-11 5 5L9 20l-6 1ZM13 6l5 5M4 15l5 5",
    "rect": "M3 8V4h4m3 0h4m3 0h4v4m0 3v2m0 3v4h-4m-3 0h-4m-3 0H3v-4m0-3v-2",
    "lasso": "M8 17C-2 12 5 3 15 4s7 14-4 14M9 17c-6-1-6 6-1 4s4-5 0-6",
    "polygon": "M4 6l10-3 7 9-6 8-11-3ZM2 4h4v4H2ZM13 18h4v4h-4Z",
    "brush": "M5 15c-3 3 0 4-3 6 6 1 9-1 8-5L6 14ZM8 12L18 2l4 3-10 10Z",
    "sphereBrush": "M18 14a8 8 0 1 1-8-8M3 10q7 7 14 0M7 7q-4 9 3 15M12 10l7-8 3 3-8 7-3 1Z",
    "sample": "M15 7l5-5 2 2-5 5M12 5l7 7M14 8L4 18l-1 3 4-1 10-10",
    "flood": "M8 2l11 11-8 8-9-9 9-9M2 12h16M21 15c-6 8 4 8 0 0Z",
    "move": "M12 2v20M2 12h20M9 5l3-3 3 3M9 19l3 3 3-3M5 9l-3 3 3 3M19 9l3 3-3 3",
    "rotate": "M5 6a9 9 0 1 1-2 9M5 2v5h5M9 15l6-6M9 9l6 6",
    "scale": "M3 13h8v8H3ZM5 10V3h16v16h-7M14 10l7-7",
    "measure": "M2 16L16 2l6 6L8 22ZM6 12l3 3M10 8l2 2M13 5l3 3",
    "trash": "M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7M14 10v7",
    "lock": "M5 10h14v11H5ZM8 10V7a4 4 0 0 1 8 0v3M12 15v2",
    "unlock": "M5 10h14v11H5ZM8 10V7a4 4 0 0 1 8 0M12 15v2",
    "redo": "M21 10a9 9 0 1 0-1 7M21 4v6h-6",
    "split": "M3 4h6v16H3ZM15 4h6v16h-6ZM12 2v20",
    "color": "M12 2C1 2-2 18 9 20c6 2 0-6 6-5C25 17 24 2 12 2ZM6 9h1M10 6h1M15 7h1M17 11h1",
    "folder": "M2 19V5a1 1 0 0 1 1-1h6l3 3h9a1 1 0 0 1 1 1v2M2 19l3-9h18l-3 9a1 1 0 0 1-1 1H3Z",
    "open": "M11 4H4a1 1 0 0 0-1 1v15a1 1 0 0 0 1 1h15a1 1 0 0 0 1-1v-7M14 3h7v7M21 3L9 15",
    "add": "M12 4v16M4 12h16",
    "video": "M3 5h18v14H3ZM7 5v14M17 5v14M3 9h4M3 14h4M17 9h4M17 14h4",
    "picture": "M3 4h18v16H3ZM3 17l6-6 4 4 3-3 5 5M16 8a1.5 1.5 0 1 1-3 0a1.5 1.5 0 1 1 3 0",
    "save": "M12 3v12m-5-5 5 5 5-5M3 15v5h18v-5",
    "export": "M12 16V3m-5 5 5-5 5 5M4 13v7h16v-7",
    "file": "M5 2h9l5 5v15H5ZM14 2v6h5M9 12h6M9 16h4",
    "archive": "M3 4h18v4H3ZM5 8v13h14V8M10 12h4",
    "check": "M4 12l5 5L20 6",
    "close": "M6 6l12 12M18 6 6 18",
    "x": "M4 4l16 16M20 4 4 20",
    "expand": "M5 12h14M12 5v14",
    "collapse": "M5 12h14",
    "thumbnails": "M2 5h20v14H2zM2 9h20M8.7 9v10M15.3 9v10",
    "more": "M5 12h.5M12 12h.5M19 12h.5",
    "bars": "M4 6h16M4 12h16M4 18h16",
    "list": "M8 5h13M8 12h13M8 19h13M3 5h.5M3 12h.5M3 19h.5",
    "copy": "M8 8h12v13H8ZM4 16H3V3h12v1",
    "history": "M3 10a9 9 0 1 1 1 7M3 4v6h6M12 7v5l3 2",
    "undo": "M3 10a9 9 0 1 1 1 7M3 4v6h6",
    "eye": "M2 12C8 3 16 3 22 12C16 21 8 21 2 12ZM15 12a3 3 0 1 1-6 0a3 3 0 1 1 6 0",
    "noeye": "M3 3l18 18M5 7q-2 1-3 5 5 8 13 6M9 6q8-2 13 6l-3 4",
    "cube": "M3 7l9-5 9 5v10l-9 5-9-5ZM3 7l9 5 9-5M12 12v10",
    "volume": "M4 8l8-5 8 5v8l-8 5-8-5ZM4 8l8 5 8-5M12 13v8M2 6h4v4H2ZM18 6h4v4h-4ZM10 19h4v4h-4Z",
    "camera": "M2 6h13v12H2ZM15 10l7-4v12l-7-4Z",
    "snapshot": "M2 8h4l2-3h8l2 3h4v12H2ZM16 13a4 4 0 1 1-8 0a4 4 0 1 1 8 0",
    "dot": "M21 12a9 9 0 1 1-18 0a9 9 0 1 1 18 0M14 12a2 2 0 1 1-4 0a2 2 0 1 1 4 0",
    "focus": "M3 9V3h6m6 0h6v6m0 6v6h-6M9 21H3v-6M16 12a4 4 0 1 1-8 0a4 4 0 1 1 8 0",
    "home": "M3 11l9-8 9 8M5 10v10h5v-6h4v6h5V10",
    "zoom": "M16.5 16.5L22 22M18 10.5a7.5 7.5 0 1 1-15 0a7.5 7.5 0 1 1 15 0M7 10.5h7M10.5 7v7",
    "orbit": "M4 10a8.5 8.5 0 0 1 14-4l2 2M20 3v5h-5M20 14a8.5 8.5 0 0 1-14 4l-2-2M4 21v-5h5M15 12a3 3 0 1 1-6 0a3 3 0 1 1 6 0",
    "pan": "M12 2v20M2 12h20M8 6l4-4 4 4M8 18l4 4 4-4M6 8l-4 4 4 4M18 8l4 4-4 4",
    "roll": "M3 12A9 9 0 1 1 12 21M2 6l1 6 6-1M8 16l8-8",
    "pin": "M9 3h9l-1 7 3 4H6l4-4ZM13 15l-2 7",
    "max": "M3 9V3h6M15 3h6v6m0 6v6h-6M9 21H3v-6",
    "min": "M3 9h6V3m6 0v6h6m0 6h-6v6m-6 0v-6H3",
    "crop": "M6 2v16h16M2 6h16v16M11 13l5-5",
    "grid": "M4 4h16v16H4ZM4 9.3h16M4 14.7h16M9.3 4v16M14.7 4v16",
    "collection": "M2 8l10-5 10 5-10 5ZM3 12l9 5 9-5M3 16l9 5 9-5",
    "sphere": "M21 12a9 9 0 1 1-18 0a9 9 0 1 1 18 0M12 3a7 10 0 0 1 0 18M12 3a7 10 0 0 0 0 18M3 12q9 6 18 0M3 12q9-6 18 0",
    "light": "M21 12a9 9 0 1 1-18 0a9 9 0 1 1 18 0M7 11q1-4 5-4M14 16q3-2 3-4",
    "depth": "M21 12a9 9 0 1 1-18 0a9 9 0 1 1 18 0M12 3v18M15 5v14M18 7v10",
    "points": "M6 5h.1M12 3h.1M18 5h.1M3 11h.1M9 10h.1M15 10h.1M21 11h.1M6 17h.1M12 16h.1M18 17h.1M12 21h.1",
    "train": "M3 8V4h4M17 4h4v4M21 16v4h-4M7 20H3v-4M7 10l5-3 5 3v5l-5 3-5-3zM7 10l5 3 5-3M12 13v5",
    "path": "M5 21C-4 10 18 20 18 10M4 6C12 0 11 15 18 10M7 6a2.5 2.5 0 1 1-5 0a2.5 2.5 0 1 1 5 0M21 9a2.5 2.5 0 1 1-5 0a2.5 2.5 0 1 1 5 0",
    "sliders": "M2 6h5m4 0h11M7 4h4v4H7ZM2 12h12m4 0h4m-8-2h4v4h-4ZM2 18h6m4 0h10M8 16h4v4H8Z",
    "first": "M5 5v14M19 5 9 12l10 7Z",
    "prev": "M16 5 6 12l10 7Z",
    "next": "M8 5l10 7-10 7Z",
    "last": "M19 5v14M5 5l10 7-10 7Z",
    "play": "M7 4l12 8-12 8Z",
    "pause": "M6 4h4v16H6ZM14 4h4v16h-4Z",
    "stop": "M5 5h14v14H5Z",
    "flag": "M5 22V3q4-2 7 0t8 0v11q-4 2-8 0t-7 0",
    "film": "M2 5h20v14H2ZM9 5v14M15 5v14",
    "info": "M21 12a9 9 0 1 1-18 0a9 9 0 1 1 18 0M12 11v6M12 7v.5",
    "warn": "M12 3 2 21h20ZM12 9v5m0 3v.5",
    "clock": "M21 12a9 9 0 1 1-18 0a9 9 0 1 1 18 0M12 6v6l4 2",
    "monitor": "M2 4h20v13H2ZM12 17v4M8 21h8",
    "drive": "M3 4h18l1 11v5H2v-5ZM3 15h18M6 17.5h.5",
    "bookmark": "M6 3h12v18l-6-5-6 5Z",
    "target": "M20 12a8 8 0 1 1-16 0a8 8 0 1 1 16 0M12 1v7m0 8v7M1 12h7m8 0h7",
}


@lru_cache(maxsize=384)
def icon(name, color=TEXT):
    """Rasterize the named SVG path in the requested color. The application mark has its own palette."""
    if name == "mark":
        return QIcon(str(ASSETS / "mark.svg"))
    width = 3.3 if name in ("points", "more") else 1.8
    fill = color if name in ("play", "stop", "pause", "prev", "next", "first", "last") else "none"
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{ICONS[name]}" fill="{fill}" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    renderer = QSvgRenderer(QByteArray(svg.encode("ascii")))
    out = QIcon()
    for n in [16, 20, 24, 32, 40, 48, 64]:
        pm = QPixmap(n, n)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        renderer.render(p, QRectF(0, 0, n, n))
        p.end()
        out.addPixmap(pm)
    return out


def hbox(parent=None, space=4, margins=(0, 0, 0, 0)):
    """Create a horizontal layout with explicit spacing and margins."""
    layout = QHBoxLayout(parent)
    layout.setContentsMargins(*margins)
    layout.setSpacing(space)
    return layout


def vbox(parent=None, space=4, margins=(0, 0, 0, 0)):
    """Create a vertical layout with explicit spacing and margins."""
    layout = QVBoxLayout(parent)
    layout.setContentsMargins(*margins)
    layout.setSpacing(space)
    return layout


def widget(name="", height=0):
    """Give a frame its stylesheet role and optional fixed height."""
    frame = QFrame()
    frame.setObjectName(name)
    if height:
        frame.setFixedHeight(height)
    return frame


def label(text="", name="", tip=None, wrap=False):
    """Use plain text even for imported names containing markup characters."""
    caption = QLabel(text)
    caption.setTextFormat(Qt.PlainText)
    caption.setObjectName(name)
    if tip:
        caption.setToolTip(tip)
    if wrap:
        caption.setWordWrap(True)
    return caption


def glyph(name, color=TEXT, size=16):
    holder = label()
    holder.setFixedSize(size, size)
    holder.setPixmap(icon(name, color).pixmap(size, size))
    return holder


def tool(name, tip, fn=None, check=False, size=26, color=TEXT, pixels=17, kind="Tool"):
    """Create a compact icon control with an accessible name and optional checked state."""
    control = QToolButton()
    control.setObjectName(kind)
    control.setIcon(icon(name, color))
    control.setIconSize(QSize(pixels, pixels))
    control.setFixedSize(size, size)
    control.setToolTip(tip)
    control.setAccessibleName(tip.split("  ")[0])
    control.setCheckable(check)
    control.setAutoRaise(True)
    if fn:
        control.clicked.connect(lambda checked=False: fn())
    return control


def button(title, fn=None, ico=None, kind="Button", color=TEXT, tip=""):
    """Call the supplied action without leaking Qt’s checked argument into it."""
    control = QPushButton(title)
    control.setObjectName(kind)
    if ico:
        control.setIcon(icon(ico, color))
        control.setIconSize(QSize(16, 16))
    if fn:
        control.clicked.connect(lambda checked=False: fn())
    if tip:
        control.setToolTip(tip)
    return control


def separator(vertical=True):
    line = widget("Line")
    if vertical:
        line.setFixedSize(1, 18)
    else:
        line.setFixedHeight(1)
    return line


def combo(items):
    """Accept text or (label, value) pairs so the visible label can change independently."""
    control = SafeCombo()
    for item in items:
        if isinstance(item, tuple):
            control.addItem(*item)
        else:
            control.addItem(item)
    control.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
    control.setMinimumWidth(65)
    return control


class Wheel:
    """Pass wheel events to the scroll area until the user deliberately focuses the control."""

    def wheelEvent(self, event):
        if self.hasFocus() and self.focusPolicy() == Qt.StrongFocus:
            super().wheelEvent(event)
        else:
            event.ignore()


class SafeCombo(Wheel, QComboBox):
    pass


class SafeSpin(Wheel, QSpinBox):
    pass


class SafeDouble(Wheel, QDoubleSpinBox):
    pass


class SafeSlider(Wheel, QSlider):
    pass


def number(low, high, value, step=1, suffix="", decimals=0):
    """Delay edits until committed so typing a value cannot apply partial training options."""
    control = SafeDouble() if decimals else SafeSpin()
    if decimals:
        control.setDecimals(decimals)
    control.setKeyboardTracking(False)
    control.setFocusPolicy(Qt.StrongFocus)
    control.setRange(low, high)
    control.setSingleStep(step)
    control.setValue(value)
    control.setAlignment(Qt.AlignCenter)
    control.setSuffix(suffix)
    control.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
    control.setMinimumWidth(48)
    return control


def slider(low, high, value):
    control = SafeSlider(Qt.Horizontal)
    control.setRange(low, high)
    control.setValue(value)
    control.setFocusPolicy(Qt.StrongFocus)
    return control


def pair(*widgets, space=4):
    container = QWidget()
    layout = hbox(container, space)
    for child in widgets:
        layout.addWidget(child, 0 if child.minimumWidth() == child.maximumWidth() else 1)
    return container


class Section(QFrame):
    """Collapsible property group. Keep the header outside the body that it hides."""

    def __init__(self, title, ico=None, color=TEXT, opened=True):
        super().__init__()
        self.setObjectName("Section")
        layout = vbox(self, 0)
        self.head = button("", self.toggle, kind="Fold")
        self.head.setAccessibleName(title)
        self.head.setFixedHeight(31)
        # Let Qt align the icon and the title. Fixed offsets and leading
        # spaces drift apart when the system changes font or display scale.
        header = hbox(self.head, 7, (10, 0, 10, 0))
        if ico:
            header.addWidget(glyph(ico, color, 16))
        header.addWidget(label(title, "SectionTitle"), 1)
        # Keep the title aligned with the controls below it. A small trailing
        # plus or minus shows the action for the entire clickable header.
        self.disclosure = glyph("expand", MUTE, 15)
        header.addWidget(self.disclosure)
        for child in self.head.findChildren(QLabel):
            child.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.head.setCheckable(True)
        layout.addWidget(self.head)
        self.content = QWidget()
        self.body = vbox(self.content, 6, (12, 8, 12, 12))
        layout.addWidget(self.content)
        self.set_open(opened)

    def toggle(self):
        self.set_open(self.head.isChecked())

    def set_open(self, visible=True):
        self.head.setChecked(visible)
        self.disclosure.setPixmap(icon("collapse" if visible else "expand", MUTE).pixmap(15, 15))
        self.head.setToolTip(("Collapse " if visible else "Expand ") + self.head.accessibleName())
        self.content.setVisible(visible)

    def field(self, title, control, tip="", width=91):
        """Add a labeled control and return the entire row for conditional visibility."""
        q = QWidget()
        layout = hbox(q, 8)
        if title is not None:
            a = label(title, "Field", tip)
            a.setFixedWidth(width)
            if title:
                a.setBuddy(control)
                if not control.accessibleName():
                    control.setAccessibleName(title)
            a.setAlignment(Qt.AlignVCenter | Qt.AlignRight)
            layout.addWidget(a)
        if tip:
            control.setToolTip(tip)
        layout.addWidget(control, 1)
        self.body.addWidget(q)
        return q

    def add(self, child):
        self.body.addWidget(child)
        return child

    def note(self, text=""):
        return self.add(label(text, "Note", wrap=True))


class WrappedText(QLabel):
    """Reserve the full height of changing text in a scrollable sidebar.

    A label's default minimum height can be one line even when its width
    forces several. Recalculate after text edits and splitter movements.
    """

    def __init__(self, name="Note"):
        super().__init__()
        self.setObjectName(name)
        self.setTextFormat(Qt.PlainText)
        self.setWordWrap(True)

    def _fit_lines(self):
        # QLabel.heightForWidth honors its previous minimum. Without clearing
        # it first, each repeated status update adds another three pixels.
        self.setMinimumHeight(0)
        height = max(0, self.heightForWidth(self.width())) + 3 if self.text() else 0
        if height != self.minimumHeight():
            self.setMinimumHeight(height)

    def setText(self, text):
        if text == self.text():
            return
        super().setText(text)
        self._fit_lines()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self._fit_lines()


class Elide(QLabel):
    """Keep the complete string separate from the version shortened to the current width."""

    def __init__(self, text="", name=""):
        super().__init__()
        self.setObjectName(name)
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setText(text)

    def setText(self, s):
        self.s = str(s)
        self.setToolTip(self.s)
        self.apply()

    def apply(self):
        super().setText(
            self.fontMetrics().elidedText(self.s, Qt.ElideMiddle, max(2, self.width() - 4))
        )

    def resizeEvent(self, event):
        self.apply()
        super().resizeEvent(event)


def scroll(content):
    area = QScrollArea()
    area.setFrameShape(QFrame.NoFrame)
    area.setWidgetResizable(True)
    area.setWidget(content)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.verticalScrollBar().setSingleStep(24)
    return area


def action(menu, name, fn, ico=None, shortcut=None):
    """Attach a menu action and optionally register its shortcut."""
    menu_action = QAction(name, menu)
    if ico:
        menu_action.setIcon(icon(ico))
    if shortcut:
        menu_action.setShortcut(shortcut)
    menu_action.triggered.connect(lambda checked=False: fn())
    menu.addAction(menu_action)
    return menu_action


def theme(app):
    """Set the shared palette, icon and offline stylesheet before constructing the main window."""
    app.setStyle("Fusion")
    font = QFont("Segoe UI")
    font.setPixelSize(13)
    app.setFont(font)
    p = QPalette()
    for role, c in [
        ("Window", "#292c31"),
        ("WindowText", TEXT),
        ("Text", TEXT),
        ("Base", "#1c1f23"),
        ("AlternateBase", "#32353b"),
        ("Button", "#474c54"),
        ("ButtonText", TEXT),
        ("Highlight", "#406da6"),
        ("Light", "#585858"),
        ("Mid", "#343434"),
        ("Midlight", "#4f4f4f"),
        ("Dark", "#181818"),
        ("HighlightedText", "#ffffff"),
        ("ToolTipBase", "#191919"),
        ("ToolTipText", TEXT),
        ("Link", BLUE),
    ]:
        p.setColor(getattr(QPalette, role), QColor(c))
    for role in [QPalette.Text, QPalette.ButtonText, QPalette.WindowText]:
        p.setColor(QPalette.Disabled, role, QColor("#9299a4"))
    app.setPalette(p)
    app.setStyleSheet(
        (ASSETS / "studio.qss").read_text(encoding="utf-8").replace("%ASSETS%", ASSETS.as_posix())
    )
    app.setWindowIcon(icon("mark"))
