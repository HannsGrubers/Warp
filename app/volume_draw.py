"""Draw the selection guide only on Warp's transparent editing overlay."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPen, QPolygonF
from volume_gizmo import controls, wire

AXIS_COLORS = ("#ff7387", "#a9e06e", "#61afff")
EDGE = "#ffc579"
WHITE = "#ffffff"
UNDER = QColor(13, 18, 26, 193)


def point(p):
    return QPointF(float(p[0]), float(p[1]))


def polygon(data):
    return QPolygonF([point(p) for p in data])


def matches(handle, active):
    if active is None:
        return False
    if (handle.kind, handle.axis, handle.side) != (active.kind, active.axis, active.side):
        return False
    if handle.kind in ("corner", "radius"):
        return np.linalg.norm(handle.pixel - active.pixel) < 4
    return True


def draw_wire(painter, view, region):
    front, back = wire(view, region)
    for segments, style, color, width in (
        (back, Qt.DashLine, QColor(255, 201, 138, 165), 1.2),
        (front, Qt.SolidLine, QColor(EDGE), 1.7),
    ):
        if not len(segments):
            continue
        lines = [QLineF(point(a), point(b)) for a, b in segments]
        painter.setPen(QPen(UNDER, width + 1.8))
        painter.drawLines(lines)
        painter.setPen(QPen(color, width, style))
        painter.drawLines(lines)


def paint_handle(painter, h, hot):
    color = QColor(WHITE if hot else AXIS_COLORS[h.axis] if h.axis >= 0 else EDGE)
    painter.setBrush(Qt.NoBrush)
    if h.path is not None:
        path = polygon(h.path)
        painter.setPen(QPen(UNDER, 5 if hot else 4))
        painter.drawPolyline(path)
        painter.setPen(QPen(color, 3.1 if hot else 2.2))
        painter.drawPolyline(path)
    pos = point(h.pixel)
    if h.kind == "arrow":
        v = h.pixel - h.path[0]
        v = v / np.linalg.norm(v)
        perp = np.array([-v[1], v[0]])
        tip = h.pixel + v * 5
        painter.setBrush(color)
        painter.setPen(QPen(UNDER, 1.4))
        painter.drawPolygon(polygon([tip, tip - 15 * v + 6 * perp, tip - 15 * v - 6 * perp]))
        label = pos + point(v * 16)
        painter.setPen(QPen(UNDER, 1))
        painter.setBrush(UNDER)
        painter.drawEllipse(label, 9, 9)
        painter.setPen(color)
        painter.drawText(
            QRectF(label.x() - 10, label.y() - 10, 20, 20), Qt.AlignCenter, "XYZ"[h.axis]
        )
    elif h.kind == "center":
        painter.setPen(QPen(color, 2))
        painter.setBrush(UNDER)
        painter.drawEllipse(pos, 10, 10)
        painter.setBrush(color)
        painter.drawEllipse(pos, 2.5, 2.5)
    elif h.kind in ("face", "radius", "corner"):
        r = (6.5 if h.kind != "corner" else 4.5) + (1 if hot else 0)
        box = QRectF(pos.x() - r, pos.y() - r, 2 * r, 2 * r)
        painter.setPen(QPen(UNDER, 3.6))
        painter.setBrush(UNDER)
        painter.drawRoundedRect(box, 1.5, 1.5)
        painter.setPen(QPen(color, 1.6))
        painter.setBrush(color if h.kind != "corner" or hot else UNDER)
        painter.drawRoundedRect(box, 1.5, 1.5)


def draw_volume(painter, tool, caption):
    """Box handles and pick tests share exactly one projected layout."""
    view = tool.view()
    region = tool.current
    drag = tool.drag
    painter.save()
    try:
        draw_wire(painter, view, region)
        active = drag.handle if drag else tool.hover
        handles = controls(view, region, tool.mode)
        # On top of other handles, draw the closest hit and then the hovered one.
        for handle in sorted(reversed(handles), key=lambda h: matches(h, active)):
            paint_handle(painter, handle, matches(handle, active))
        if drag and drag.moved:
            if tool.mode == "rotate":
                text = f"{drag.handle.label}    {drag.value:+.1f}°"
            elif tool.mode == "resize":
                text = (
                    f"Diameter    {region.diameter:.5g}"
                    if region.sphere
                    else "Size    " + " × ".join(f"{v:.5g}" for v in region.size)
                )
            else:
                text = "Center    " + "   ".join(f"{v:.5g}" for v in region.center)
            caption(painter, text)
        elif active is not None and not drag:
            caption(painter, active.label)
        elif not handles:
            caption(painter, "Use Frame volume to bring the shape into view")
    finally:
        painter.restore()
