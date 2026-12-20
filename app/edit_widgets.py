"""Edit workspace controls. The header tools stay visible while the properties scroll."""

from __future__ import annotations

import numpy as np
from edit_pick import ATTRIBUTES
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QAbstractSpinBox, QCheckBox, QWidget

from ui import (
    BLUE,
    GREEN,
    ORANGE,
    PINK,
    TEXT,
    VIOLET,
    Elide,
    Section,
    WrappedText,
    button,
    combo,
    hbox,
    label,
    number,
    pair,
    separator,
    slider,
    tool,
    vbox,
    widget,
)

TOOLS = {
    "rect": ("Rectangle", "R", "Click one splat or drag a rectangle."),
    "lasso": ("Lasso", "J", "Drag an outline around the area to select."),
    "polygon": (
        "Polygon",
        "P",
        "Click corners. Enter closes the shape. Backspace removes a corner.",
    ),
    "brush": ("Brush", "B", "Paint a selection. Use [ and ] or Alt + wheel to resize."),
    "sphereBrush": (
        "3D brush",
        "Shift+B",
        "Paint spheres at the depth of the surface under the cursor.",
    ),
    "sample": ("Color picker", "K", "Sample the base color of a splat to select similar colors."),
    "flood": ("Flood", "O", "Pick a connected patch of similar color on the visible surface."),
    "volume": ("3D selection", "X", "Place a box or sphere, then select inside or outside it."),
    "move": (
        "Move",
        "T",
        "Drag an axis to move along it. Drag elsewhere to move in the image plane.",
    ),
    "rotate": (
        "Rotate",
        "Y",
        "Drag a colored ring to turn about that axis, or drag outside for view rotation.",
    ),
    "scale": ("Scale", "U", "Drag horizontally to scale the spacing and radii together."),
    "measure": ("Measure", "M", "Pick two surfaces to measure their separation in scene units."),
}
TRANSFORMS = ("move", "rotate", "scale")
OPERATIONS = ("Replace", "Add", "Subtract", "Intersect")
MODE_COLORS = {"set": "#ffa557", "add": "#7de0ac", "remove": "#ff808c", "intersect": "#85c7ff"}


class Histogram(QWidget):
    """A drag selects a range in the actual distribution of the active layer."""

    rangePicked = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(70)
        self.setMinimumWidth(100)
        self.setCursor(Qt.CrossCursor)
        self.setToolTip("Drag across the histogram to set the selection range.")
        self.bins = np.zeros(64)
        self.left, self.right = 0.0, 1.0
        self.low, self.high = 0.0, 1.0
        self.start = None

    def populate(self, values):
        if not len(values):
            self.bins[:] = 0
            self.left, self.right = 0.0, 1.0
        else:
            lo, hi = np.min(values), np.max(values)
            self.left, self.right = float(lo), float(hi)
            if self.left == self.right:
                self.right += max(1.0e-5, abs(self.left) * 0.01)
            hist, _ = np.histogram(values.astype("f8"), bins=64, range=(self.left, self.right))
            self.bins = np.log1p(hist) / max(1.0, np.log1p(hist.max()))
        self.update()

    def bounds(self, a, b):
        self.low, self.high = sorted((a, b))
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#1d2229"))
        w = self.width() / len(self.bins)
        a = (self.low - self.left) / (self.right - self.left)
        b = (self.high - self.left) / (self.right - self.left)
        x0, x1 = int(self.width() * np.clip(a, 0, 1)), int(self.width() * np.clip(b, 0, 1))
        p.fillRect(x0, 0, x1 - x0, self.height(), QColor("#413933"))
        for i, v in enumerate(self.bins):
            h = round((self.height() - 8) * v)
            color = ORANGE if a <= (i + 0.5) / len(self.bins) <= b else "#657487"
            p.fillRect(round(i * w), self.height() - 2 - h, max(1, int(w) - 1), h, QColor(color))
        p.end()

    def value(self, event):
        return self.left + (self.right - self.left) * float(
            np.clip(event.position().x() / self.width(), 0, 1)
        )

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.start = self.value(event)
            self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event):
        if self.start is not None:
            self.rangePicked.emit(*sorted([self.start, self.value(event)]))

    def mouseReleaseEvent(self, event):
        self.mouseMoveEvent(event)
        self.start = None


def triple(name, value, low=-1.0e9, high=1.0e9, decimals=5, step=0.01):
    controls = []
    for axis in "XYZ":
        item = number(low, high, value, step, "", decimals)
        item.setButtonSymbols(QAbstractSpinBox.NoButtons)
        item.setObjectName("EditAxis")
        item.setToolTip(name + " · " + axis)
        item.setAccessibleName(name + " " + axis)
        controls.append(item)
    return controls


class Controls(QWidget):
    """Widgets and connections only. EditPanel owns command routing and model lifetime."""

    def __init__(self, viewport):
        super().__init__()
        self.canvas = viewport.canvas
        self.viewport = viewport
        self.buttons = {}
        self.fields = {}
        self.defaults = {}
        self.busy = True
        self._toolbar()
        self.stack = vbox(self, 5, (5, 5, 5, 5))
        self.stack.setAlignment(Qt.AlignTop)
        self._layers()
        self._selection()
        self._transform()
        self._color()
        self._data()
        self._volume()
        self._measure()
        self.stack.addStretch(1)
        self.busy = False

    def section(self, title, ico, color=BLUE, opened=False):
        group = Section(title, ico, color, opened)
        self.stack.addWidget(group)
        return group

    def _button(self, key, caption, ico=None, tip="", kind="Button", color=TEXT):
        item = button(caption, lambda: self.command(key), ico, kind, color, tip)
        item.setMinimumHeight(27)
        self.buttons[key] = item
        return item

    def _icon(self, key, ico, tip):
        item = tool(ico, tip, lambda: self.command(key), False, 27, TEXT, 16)
        self.buttons[key] = item
        return item

    def _toolbar(self):
        self.bar = widget("EditBar", 38)
        row = hbox(self.bar, 2, (6, 0, 7, 0))
        for key, tip in [("undo", "Undo  ·  Ctrl+Z"), ("redo", "Redo  ·  Ctrl+Shift+Z")]:
            row.addWidget(self._icon(key, key, tip))
        row.addSpacing(3)
        row.addWidget(separator())
        self.tools = {}
        for name, (title, shortcut, hint) in TOOLS.items():
            if name in ("move", "measure"):
                row.addSpacing(3)
                row.addWidget(separator())
                row.addSpacing(3)
            item = tool(
                name,
                f"{title}  ·  {shortcut}\n{hint}",
                lambda n=name: self.choose_tool(n),
                True,
                28,
                TEXT,
                18,
                "EditTool",
            )
            self.tools[name] = item
            self.viewport.tools.addButton(item)
            row.addWidget(item)
        self.tool_name = Elide("Rectangle", "EditTitle")
        row.addSpacing(6)
        row.addWidget(self.tool_name, 1)
        self.xray = QCheckBox("X-ray")
        self.xray.setToolTip(
            "N  ·  Select through the whole depth of the scene. Off selects the nearest visible splats."
        )
        row.addWidget(self.xray)
        self.xray.toggled.connect(self.tool_options)
        self.volume_preview = QCheckBox("Preview")
        self.volume_preview.setObjectName("VolumePreview")
        self.volume_preview.setToolTip(
            "Tint editable splats inside the volume cyan until the next selection. Does not affect exports."
        )
        self.volume_preview.toggled.connect(lambda: self.canvas.update())
        self.volume_preview.hide()
        row.addWidget(self.volume_preview)
        self.bar.hide()

    def _layers(self):
        self.layer_group = s = self.section("Layers", "collection", VIOLET, True)
        self.layers = combo([])
        self.layers.setAccessibleName("Active splat layer")
        self.layers.currentIndexChanged.connect(self.choose_layer)
        s.add(
            pair(
                self.layers,
                self._icon("eye", "eye", "Hide or show this layer"),
                self._icon("protect_layer", "unlock", "Lock or unlock this layer"),
                self._icon("add", "add", "Add a PLY or SPLAT as a layer"),
                self._icon("layer_menu", "more", "Layer actions"),
            )
        )
        self.layer_note = s.add(Elide("", "Muted"))

    def _selection(self):
        self.select_group = s = self.section("Selection", "rect", ORANGE, True)
        self.count = s.add(label("0 selected", "EditCount"))
        self.operation = combo(list(zip(OPERATIONS, MODE_COLORS)))
        self.operation_row = s.field(
            "Mode",
            self.operation,
            "Shift adds. Ctrl subtracts. Shift + Ctrl keeps the intersection.",
            65,
        )
        self.radius = number(2, 250, 28, 2, " px")
        self.radius_row = s.field("Radius", self.radius, "Brush radius on screen", 65)
        self.tolerance = number(0, 100, 12, 1, " %")
        self.tol_row = s.field("Tolerance", self.tolerance, "Match local base colors.", 75)
        self.front = number(1, 95, 5, 1, " %")
        self.front_row = s.field(
            "Front alpha",
            self.front,
            "Nearest splat contributing at least this opacity at a pixel. Higher values let you pick through faint haze.",
            82,
        )
        self.front.valueChanged.connect(lambda: self.canvas.update())
        self.through_kind = combo(["Centers", "Footprints"])
        self.through_kind.currentIndexChanged.connect(self.tool_options)
        self.through_row = s.field(
            "X-ray",
            self.through_kind,
            "Centers tests projected points. Footprints includes any overlapping ellipse above the alpha threshold.",
            65,
        )
        self.guide = s.add(WrappedText())
        self.highlights = QCheckBox("Selection")
        self.highlights.setChecked(True)
        self.highlights.setToolTip("Show selected splats in orange. Does not appear in exports.")
        self.protected = QCheckBox("Locked")
        self.protected.setToolTip("Tint protected splats blue while editing.")
        for item in (self.highlights, self.protected):
            item.toggled.connect(lambda: self.canvas.update())
        s.add(
            pair(
                self._button(
                    "all", "All", tip="Select editable splats in the active layer  ·  Ctrl+A"
                ),
                self._button("none", "None", tip="Clear selection  ·  Ctrl+D"),
                self._button("invert", "Invert", tip="Invert active selection  ·  I"),
                self._icon("frame", "focus", "Frame selection"),
            )
        )
        s.add(
            pair(
                self._button("hide", "Hide", "noeye", "Hide selected splats  ·  Ctrl+H"),
                self._button("lock", "Lock", "lock", "Protect selected splats  ·  H"),
                self._button(
                    "delete",
                    "Delete",
                    "trash",
                    "Delete selected splats  ·  Delete",
                    "EditDelete",
                    PINK,
                ),
            )
        )
        s.add(
            pair(
                self._button(
                    "isolate", "Keep only", tip="Hide all other unlocked splats on the active layer"
                ),
                self._button("show", "Reveal", tip="Reveal hidden splats on this layer"),
                self._button(
                    "unlock", "Unlock", tip="Unlock every protected splat in this layer  ·  Shift+H"
                ),
            )
        )
        s.add(
            pair(
                self._button("duplicate", "Duplicate", "copy", "Copy selection to a new layer"),
                self._button("separate", "Separate", "split", "Move selection to a new layer"),
            )
        )
        s.add(
            self._button(
                "restore", "Restore deleted", "undo", "Restore deleted splats on this layer"
            )
        )
        s.add(pair(label("Highlight", "Muted"), self.highlights, self.protected))
        self.markers = combo(["Off", "Center dots", "Footprint rings"])
        self.markers.currentIndexChanged.connect(self.tool_options)
        s.field(
            "Markers",
            self.markers,
            "Show selected centers or outline their alpha contours. Over 50,000 selections, markers are sampled for speed.",
            65,
        )

    def _transform(self):
        self.transform_group = s = self.section("Transform splats", "move")
        self.scope = s.add(label("", "Info", wrap=True))
        self.pivot = combo(
            [("Center of target", "center"), ("Orbit pivot", "pivot"), ("World origin", "origin")]
        )
        s.field("Pivot", self.pivot, width=62)
        self.pivot.currentIndexChanged.connect(self.preview)
        axes = pair(*(label(axis, "Field") for axis in ("X", "Y", "Z")))
        for item in axes.findChildren(type(self.scope)):
            item.setAlignment(Qt.AlignCenter)
        s.field("", axes, width=62)
        self.position = triple("Move", 0)
        self.angles = triple("Rotate", 0, -360, 360, 2, 1.0)
        s.field("Move", pair(*self.position), "Relative displacement in world coordinates", 62)
        s.field("Rotate", pair(*self.angles), "Relative rotation in degrees about X, Y and Z", 62)
        self.scale = number(0.0001, 1.0e5, 1.0, 0.05, "×", 4)
        s.field("Scale", self.scale, "Uniform scale around the chosen pivot", 62)
        for field in (*self.position, *self.angles, self.scale):
            field.valueChanged.connect(self.preview)
        s.add(
            pair(
                self._button("apply_transform", "Apply", "check", kind="Primary"),
                self._button("reset_transform", "Cancel"),
            )
        )
        s.note(
            "Drag an axis in the viewport or enter values here. Changing tools applies the preview."
        )

    def _color(self):
        self.color_group = s = self.section("Color & opacity", "color", GREEN)
        self.color_scope = s.add(label("", "Info", wrap=True))
        for key, title, lo, hi, default, step, suffix in [
            ("exposure", "Exposure", -6, 6, 0, 0.1, " EV"),
            ("contrast", "Contrast", 0, 300, 100, 2, " %"),
            ("saturation", "Saturation", 0, 300, 100, 2, " %"),
            ("red", "Red", 0, 300, 100, 2, " %"),
            ("green", "Green", 0, 300, 100, 2, " %"),
            ("blue", "Blue", 0, 300, 100, 2, " %"),
            ("opacity", "Opacity", 0, 300, 100, 2, " %"),
            ("size", "Splat size", 1, 500, 100, 2, " %"),
        ]:
            decimals = 2 if key == "exposure" else 0
            spin = number(lo, hi, float(default) if decimals else default, step, suffix, decimals)
            spin.setMinimumWidth(75)
            bar = slider(lo * 100 if decimals else lo, hi * 100 if decimals else hi, default)
            multiplier = 100 if decimals else 1
            bar.valueChanged.connect(
                lambda v, c=spin, m=multiplier: c.setValue(v / m if m > 1 else v)
            )
            spin.valueChanged.connect(lambda v, c=bar, m=multiplier: c.setValue(round(v * m)))
            spin.valueChanged.connect(self.preview)
            self.fields[key] = spin
            self.defaults[key] = default
            s.field(title, pair(bar, spin), width=74)
        s.add(
            pair(
                self._button("apply_grade", "Apply", "check", kind="Primary"),
                self._button("reset_grade", "Cancel"),
            )
        )
        s.note(
            "Color and opacity are baked into the splats on Apply. The Inspect exposure slider affects the viewer only."
        )

    def _data(self):
        self.data_group = s = self.section("Select by value", "bars", VIOLET)
        self.attr = s.add(combo(list(ATTRIBUTES)))
        self.hist = s.add(Histogram())
        self.low = number(-1.0e18, 1.0e18, 0, 0.001, "", 7)
        self.high = number(-1.0e18, 1.0e18, 100, 0.001, "", 7)
        self.low.setAccessibleName("Lower bound")
        self.high.setAccessibleName("Upper bound")
        s.add(pair(self.low, self.high))
        self.low.valueChanged.connect(self.hist_range)
        self.high.valueChanged.connect(self.hist_range)
        self.hist.rangePicked.connect(self.pick_range)
        s.add(
            pair(
                self._button("range", "Select range"),
                self._button("filters", "Use Inspect filters"),
            )
        )
        self.attr.currentIndexChanged.connect(self.populate_hist)
        self.data_group.head.toggled.connect(self.populate_hist)
        s.note(
            "Drag across the histogram or enter a range. Size is the longest radius in scene units."
        )

    def _volume(self):
        self.volume_group = s = self.section("3D selection", "volume", ORANGE)
        self.volume_kind = s.add(combo(["Box", "Sphere"]))
        self.volume_kind.setAccessibleName("Selection shape")
        self.volume_modes = {}
        for key, caption, ico, tip in [
            ("move", "Move", "move", "Click a surface to place the volume. Drag to move it.  ·  T"),
            ("resize", "Resize", "scale", "Resize the selection volume  ·  U"),
            ("rotate", "Turn", "rotate", "Rotate the box  ·  Y"),
        ]:
            mode = button(caption, kind="VolumeMode", ico=ico, tip=tip)
            mode.setCheckable(True)
            mode.setMinimumHeight(27)
            self.volume_modes[key] = mode
        s.add(pair(*self.volume_modes.values()))
        self.volume_tip = s.add(WrappedText())
        self.origin = triple("Volume center", 0, decimals=6)
        self.extent = triple("Box dimensions", 1, 0.000001, 1.0e9, 6)
        self.volume_angles = triple("Box rotation", 0, -360, 360, 3, 1.0)
        self.diameter = number(0.000001, 1.0e9, 1.0, 0.05, "", 6)
        axes = pair(*(label(name, "Field") for name in "XYZ"))
        for item in axes.findChildren(type(self.count)):
            item.setAlignment(Qt.AlignCenter)
        s.field("", axes, width=63)
        s.field("Center", pair(*self.origin), "Center in world coordinates", 63)
        self.box_row = s.field(
            "Size", pair(*self.extent), "Full box lengths along its local axes", 63
        )
        self.sphere_row = s.field("Diameter", self.diameter, width=63)
        self.angle_row = s.field(
            "Angle °", pair(*self.volume_angles), "Box rotation in degrees", 63
        )
        s.add(
            pair(
                self._button(
                    "place", "At pivot", tip="Reset the shape around the current orbit pivot"
                ),
                self._button(
                    "fit_volume",
                    "Fit target",
                    tip="Enclose the current selection or all editable splats on the layer",
                ),
                self._button("level_volume", "Zero angles", tip="Reset the box to the world axes"),
            )
        )
        self.volume_operation = combo(list(zip(OPERATIONS, MODE_COLORS)))
        self.volume_operation.setAccessibleName("Combine volume selection")
        self.volume_operation.currentIndexChanged.connect(self.operation.setCurrentIndex)
        self.operation.currentIndexChanged.connect(self.volume_operation.setCurrentIndex)
        s.field("Mode", self.volume_operation, "Combine the result with the current selection", 63)
        self.volume_stats = s.add(Elide("", "EditCount"))
        s.add(
            pair(
                self._button(
                    "volume",
                    "Select inside",
                    tip="Select centers inside the shape  ·  Enter",
                    kind="Primary",
                ),
                self._button(
                    "outside",
                    "Select outside",
                    tip="Select centers outside the shape  ·  Shift + Enter",
                ),
            )
        )
        s.note(
            "Only editable splats in the active layer are counted. Press I to invert the current selection."
        )

    def _measure(self):
        self.measure_group = s = self.section("Measure & align", "measure", GREEN)
        self.measure_mode = s.add(combo(["Line   ·   2 points", "Plane   ·   3 points"]))
        self.measure_mode.currentIndexChanged.connect(self.measure_options)
        self.distance = s.add(WrappedText())
        self.distance.setText("Pick two points with Measure. Distances use the scene’s own units.")
        self.known = number(1.0e-6, 1.0e9, 1.0, 0.1, "", 6)
        self.known_row = s.field("Known length", self.known, width=87)
        self.to_grid = s.add(QCheckBox("Place aligned plane at zero"))
        self.to_grid.setToolTip("For +Z, move the aligned surface to the XY ground grid.")
        self.to_grid.hide()
        self.align_axis = combo(["+X", "+Y", "+Z", "−X", "−Y", "−Z"])
        s.add(
            pair(
                self._button("calibrate", "Scale to length"), self._button("clear_measure", "Clear")
            )
        )
        s.add(pair(self.align_axis, self._button("align", "Align to axis")))
        self.measure_scope = s.add(label("", "Info", wrap=True))
        s.note(
            "Use Measure to pick points. Changes pivot around the first point. Camera tracks stay in place."
        )
