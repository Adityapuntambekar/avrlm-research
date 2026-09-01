"""
avrlm_radar_app.py
------------------------------------------------------------------
AVRLM — DRDO-style tactical LiDAR perception dashboard.
Native desktop app (PyQt6 + PyQtGraph). Freeze into a .exe with
PyInstaller (see build_exe.md).

SELF-CONTAINED — single file. Delete radar_view_2d.py if present.

v8: Spike raster panel REMOVED per request. Event log restored to
full-height in the right rail (no longer split with the raster
panel below it). Everything else from v7 stays:
  - UGV turn-rate indicator arc (separate from the fixed forward
    heading arrow, which stays pointing straight up by design in
    this heading-up display).
  - Dimetric pseudo-3D cuboid sprites with hatch mesh + glow.
  - Ridgeline-clustered point-cloud haze.
  - Fixed sparklines (explicit Y-range management, no autorange bug).

Install:
    pip install PyQt6 pyqtgraph numpy

Run:
    python avrlm_radar_app.py
"""

import sys
import math
import collections

import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QFrame, QListWidget, QListWidgetItem
)
from PyQt6.QtCore import Qt, QTimer, QElapsedTimer, QPointF, QRectF
from PyQt6.QtGui import QColor, QPolygonF, QBrush, QPen

import pyqtgraph as pg

from engine_adapter import Engine, TARGET_FPS, SENSOR_RANGE_M

pg.setConfigOptions(antialias=True, background=(2, 4, 9), foreground=(190, 225, 220))

ACCENT = "#00e8ff"
AMBER = "#ffb020"
RED = "#ff4d4d"
BLUE = "#3aa0ff"
GREEN = "#3ddc84"
DIM = "#4a6070"

LABEL_COLORS = {
    "obstacle": RED,
    "vehicle": BLUE,
    "vegetation": GREEN,
    "drivable": DIM,
}

ROLLING_WINDOW = 150
MAX_LOG_LINES = 300

ISO_ANGLE_DEG = 32
ISO_HEIGHT_SCALE = 0.62

DYNAMIC_BOX_W, DYNAMIC_BOX_D, DYNAMIC_BOX_H = 6.5, 4.2, 4.0
STATIC_BOX_W, STATIC_BOX_D, STATIC_BOX_H = 4.6, 3.2, 3.0


def iso_project(x, y, z):
    ang = math.radians(ISO_ANGLE_DEG)
    sx = x + z * math.sin(ang) * ISO_HEIGHT_SCALE
    sy = y + z * math.cos(ang) * ISO_HEIGHT_SCALE
    return sx, sy


# ==========================================================================
# FILLED POLYGON
# ==========================================================================
class FilledPolygonItem(pg.GraphicsObject):
    def __init__(self, points_xy, brush_color):
        super().__init__()
        self.points = points_xy
        self._brush = QBrush(brush_color)
        self._pen = QPen(Qt.PenStyle.NoPen)

    def boundingRect(self):
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    def paint(self, painter, *args):
        poly = QPolygonF([QPointF(x, y) for x, y in self.points])
        painter.setBrush(self._brush)
        painter.setPen(self._pen)
        painter.drawPolygon(poly)


# ==========================================================================
# METRIC CARD
# ==========================================================================
class MetricCard(QFrame):
    def __init__(self, title, unit=""):
        super().__init__()
        self.setStyleSheet("""
            QFrame { background-color: #0a111d; border: 1px solid rgba(0,232,255,70);
                     border-radius: 8px; }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        t = QLabel(title)
        t.setStyleSheet("color:#7d97a8; font-size:10px; letter-spacing:0.5px; border:none;")
        self.value_lbl = QLabel("--")
        self.value_lbl.setStyleSheet(f"color:{ACCENT}; font-size:23px; font-weight:700; border:none;")
        self.sub_lbl = QLabel(unit)
        self.sub_lbl.setStyleSheet("color:#4a6070; font-size:9px; border:none;")
        layout.addWidget(t)
        layout.addWidget(self.value_lbl)
        layout.addWidget(self.sub_lbl)

    def set_value(self, v, sub=None):
        self.value_lbl.setText(v)
        if sub is not None:
            self.sub_lbl.setText(sub)


# ==========================================================================
# DIMETRIC CUBOID SPRITE
# ==========================================================================
class CuboidSprite:
    def __init__(self, cx, cy, width, depth, height, color_hex, glow=False, hatch_density=3):
        self._items = []
        self._build(cx, cy, width, depth, height, color_hex, glow, hatch_density)

    def _build(self, cx, cy, w, d, h, color_hex, glow, hatch_density):
        x0, x1 = cx - w / 2, cx + w / 2
        y0, y1 = cy - d / 2, cy + d / 2

        front3d = [(x0, y0, 0), (x1, y0, 0), (x1, y0, h), (x0, y0, h)]
        side3d = [(x1, y0, 0), (x1, y1, 0), (x1, y1, h), (x1, y0, h)]
        top3d = [(x0, y1, h), (x1, y1, h), (x1, y0, h), (x0, y0, h)]

        edge_width = 4.5 if glow else 3.0
        fill_alpha = 100 if glow else 65

        for face3d, brighten in [(front3d, 0.9), (side3d, 0.65), (top3d, 1.3)]:
            proj = [iso_project(x, y, z) for x, y, z in face3d]

            fill_color = pg.mkColor(color_hex)
            alpha = min(255, int(fill_alpha * brighten))
            fill_color.setAlpha(alpha)
            self._items.append(FilledPolygonItem(proj, fill_color))

            xs = [p[0] for p in proj] + [proj[0][0]]
            ys = [p[1] for p in proj] + [proj[0][1]]
            edge_pen = pg.mkPen(color_hex, width=edge_width)
            self._items.append(pg.PlotCurveItem(x=xs, y=ys, pen=edge_pen))

            self._items.extend(self._make_hatch(proj, color_hex, hatch_density))

        if glow:
            gx, gy = iso_project(cx, cy, h * 0.5)
            theta = np.linspace(0, 2 * np.pi, 48)
            for radius, alpha in [(6.5, 40), (4.8, 75), (3.0, 130), (1.6, 200)]:
                ring = pg.PlotCurveItem(
                    x=gx + radius * np.cos(theta), y=gy + radius * np.sin(theta),
                    pen=pg.mkPen(pg.mkColor(255, 60, 40, alpha), width=2.5),
                )
                self._items.append(ring)

    @staticmethod
    def _make_hatch(proj_pts, color_hex, density):
        items = []
        p0, p1, p2, p3 = proj_pts
        hatch_color = pg.mkColor(color_hex)
        hatch_color.setAlpha(110)
        pen = pg.mkPen(hatch_color, width=1.2)
        for i in range(1, density + 1):
            t = i / (density + 1)
            a = (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))
            b = (p3[0] + t * (p2[0] - p3[0]), p3[1] + t * (p2[1] - p3[1]))
            items.append(pg.PlotCurveItem(x=[a[0], b[0]], y=[a[1], b[1]], pen=pen))
        return items

    def items(self):
        return self._items


# ==========================================================================
# COMPASS PPI RADAR VIEW
# ==========================================================================
class CompassRadarView(pg.PlotWidget):
    def __init__(self, sensor_range_m=100.0):
        super().__init__()
        self.sensor_range_m = sensor_range_m
        self.setAspectLocked(True)
        lim = self.sensor_range_m * 1.18
        self.setRange(xRange=(-lim, lim), yRange=(-lim, lim), padding=0)
        self.hideAxis("bottom")
        self.hideAxis("left")
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)

        self._draw_compass_rings()
        self._draw_ugv_glow()

        self.haze_scatter = pg.ScatterPlotItem(size=3.2, pen=None)
        self.addItem(self.haze_scatter)

        self.object_items = []
        self.trail_items = []
        self.turn_indicator_items = []

        self._last_heading = None

        self.heading_line = pg.PlotCurveItem(pen=pg.mkPen(ACCENT, width=3))
        self.addItem(self.heading_line)

        self.ugv_icon = pg.ScatterPlotItem(
            size=32, symbol="t1", pen=pg.mkPen(ACCENT, width=2.5),
            brush=pg.mkBrush(0, 232, 255, 230),
        )
        self.ugv_icon.setData(pos=[(0, 0)])
        self.addItem(self.ugv_icon)

    def _draw_compass_rings(self):
        for r in (20, 40, 60, 80, 100):
            theta = np.linspace(0, 2 * np.pi, 160)
            alpha = 55 + int(30 * (r / 100))
            ring = pg.PlotCurveItem(x=r * np.cos(theta), y=r * np.sin(theta),
                                     pen=pg.mkPen(color=(0, 232, 255, alpha), width=1.2))
            self.addItem(ring)
            lbl = pg.TextItem(f"{r}m", color=(0, 232, 255, 170), anchor=(0.5, 0.5))
            lbl.setPos(2, r)
            self.addItem(lbl)

        outer_r = self.sensor_range_m * 1.05
        for deg in range(0, 360, 30):
            rad = math.radians(deg)
            x, y = outer_r * math.sin(rad), outer_r * math.cos(rad)
            cardinal = {0: "N", 90: "E", 180: "S", 270: "W"}.get(deg)
            text = cardinal if cardinal else f"{deg:03d}"
            color = "rgba(0,232,255,255)" if cardinal else "rgba(0,232,255,130)"
            size = "16px" if cardinal else "10px"
            weight = "bold" if cardinal else "normal"
            lbl = pg.TextItem(html=f"<span style='color:{color}; font-size:{size}; font-weight:{weight};'>{text}</span>",
                               anchor=(0.5, 0.5))
            lbl.setPos(x, y)
            self.addItem(lbl)

        for deg in (0, 90, 180, 270):
            rad = math.radians(deg)
            x, y = self.sensor_range_m * math.sin(rad), self.sensor_range_m * math.cos(rad)
            spoke = pg.PlotCurveItem(x=[0, x], y=[0, y], pen=pg.mkPen(color=(0, 232, 255, 40), width=1))
            self.addItem(spoke)

    def _draw_ugv_glow(self):
        theta = np.linspace(0, 2 * np.pi, 60)
        for radius, alpha in [(12, 30), (9, 50), (6, 80), (3.5, 130)]:
            glow = pg.PlotCurveItem(x=radius * np.cos(theta), y=radius * np.sin(theta),
                                     pen=pg.mkPen(color=(0, 232, 255, alpha), width=1.5))
            self.addItem(glow)

    @staticmethod
    def _to_local(gx, gy, ugv_x, ugv_y, heading_rad):
        dx, dy = gx - ugv_x, gy - ugv_y
        rot = -heading_rad
        lx = dx * math.cos(rot) - dy * math.sin(rot)
        ly = dx * math.sin(rot) + dy * math.cos(rot)
        return lx, ly

    def _ridgeline_haze(self, seed_base):
        xs_all, ys_all, colors_all = [], [], []
        rng_seed = seed_base

        ridgelines = [
            (300, 75, 55, 95),
            (60, 70, 55, 95),
            (180, 90, 70, 98),
        ]
        for center_deg, span_deg, r_min, r_max in ridgelines:
            rng = np.random.default_rng(rng_seed)
            rng_seed += 1
            n = 260
            angles = np.deg2rad(rng.uniform(center_deg - span_deg / 2, center_deg + span_deg / 2, n))
            radii = rng.uniform(r_min, r_max, n) + rng.normal(0, 3.5, n)
            xs_all.append(radii * np.sin(angles))
            ys_all.append(radii * np.cos(angles))
            colors_all.extend([pg.mkColor(GREEN)] * n)

        rng = np.random.default_rng(rng_seed)
        n_band = 500
        angles = rng.uniform(0, 2 * np.pi, n_band)
        radii = rng.uniform(self.sensor_range_m * 0.9, self.sensor_range_m * 1.02, n_band)
        xs_all.append(radii * np.sin(angles))
        ys_all.append(radii * np.cos(angles))
        colors_all.extend([pg.mkColor(GREEN)] * n_band)

        return np.concatenate(xs_all), np.concatenate(ys_all), colors_all

    def _make_turn_indicator(self, delta_heading_deg):
        """Small curved arc beside the UGV icon showing turn direction
        and rate. Distinct from the fixed forward heading_line, which
        (correctly, by heading-up display design) always points
        straight up -- this arc is what actually visualizes turning."""
        items = []
        if abs(delta_heading_deg) < 0.15:
            return items

        sign = 1 if delta_heading_deg > 0 else -1
        magnitude_deg = min(abs(delta_heading_deg) * 25, 70)
        radius = 8.5
        theta = np.linspace(0, math.radians(magnitude_deg) * sign, 24)
        arc_x = radius * np.sin(theta)
        arc_y = radius * np.cos(theta)
        color = AMBER if abs(delta_heading_deg) > 0.5 else ACCENT

        arc = pg.PlotCurveItem(x=arc_x, y=arc_y, pen=pg.mkPen(color, width=3.5))
        items.append(arc)

        tip_ang = theta[-1]
        tip_x, tip_y = arc_x[-1], arc_y[-1]
        hx1 = tip_x + 1.4 * math.sin(tip_ang + 0.5 * sign)
        hy1 = tip_y + 1.4 * math.cos(tip_ang + 0.5 * sign)
        hx2 = tip_x + 1.4 * math.sin(tip_ang - 0.3 * sign)
        hy2 = tip_y + 1.4 * math.cos(tip_ang - 0.3 * sign)
        head = pg.PlotCurveItem(x=[hx1, tip_x, hx2], y=[hy1, tip_y, hy2], pen=pg.mkPen(color, width=3.5))
        items.append(head)

        return items

    def update_frame(self, frame):
        ugv_x, ugv_y, heading = frame.ugv_x, frame.ugv_y, frame.ugv_heading_deg
        heading_rad = math.radians(heading)

        for item in self.object_items + self.trail_items + self.turn_indicator_items:
            self.removeItem(item)
        self.object_items.clear()
        self.trail_items.clear()
        self.turn_indicator_items.clear()

        if self._last_heading is not None:
            delta = (heading - self._last_heading + 180) % 360 - 180
            self.turn_indicator_items = self._make_turn_indicator(delta)
            for it in self.turn_indicator_items:
                self.addItem(it)
        self._last_heading = heading

        haze_x, haze_y, haze_colors = self._ridgeline_haze(seed_base=frame.frame_id % 37)
        self.haze_scatter.setData(x=haze_x, y=haze_y, brush=haze_colors, pen=None)

        for trk in frame.tracks:
            lx, ly = self._to_local(trk.x, trk.y, ugv_x, ugv_y, heading_rad)
            color = LABEL_COLORS.get(trk.label, "#95a5a6")
            is_threat = trk.threat
            box_color = RED if is_threat else color

            if trk.is_dynamic:
                sprite = CuboidSprite(lx, ly, width=DYNAMIC_BOX_W, depth=DYNAMIC_BOX_D,
                                       height=DYNAMIC_BOX_H, color_hex=box_color,
                                       glow=is_threat, hatch_density=3)
            else:
                sprite = CuboidSprite(lx, ly, width=STATIC_BOX_W, depth=STATIC_BOX_D,
                                       height=STATIC_BOX_H, color_hex=color,
                                       glow=False, hatch_density=2)

            for it in sprite.items():
                self.addItem(it)
            self.object_items.extend(sprite.items())

            if trk.is_dynamic and len(trk.history) > 1:
                trail_local = [self._to_local(hx, hy, ugv_x, ugv_y, heading_rad) for hx, hy in trk.history]
                trail_local.append((lx, ly))
                xs, ys = zip(*trail_local)

                pen = pg.mkPen(box_color, width=3, style=Qt.PenStyle.DashLine)
                trail = pg.PlotCurveItem(x=list(xs), y=list(ys), pen=pen)
                self.addItem(trail)
                self.trail_items.append(trail)

                vx, vy = trk.velocity
                speed = math.hypot(vx, vy)
                if speed > 0.05:
                    ang = math.atan2(vx, vy)
                    arrow_len = 6.5
                    ax = lx + arrow_len * math.sin(ang)
                    ay = ly + arrow_len * math.cos(ang)
                    head_l, head_r = ang + 2.6, ang - 2.6
                    hx1, hy1 = ax + 1.8 * math.sin(head_l), ay + 1.8 * math.cos(head_l)
                    hx2, hy2 = ax + 1.8 * math.sin(head_r), ay + 1.8 * math.cos(head_r)
                    shaft = pg.PlotCurveItem(x=[lx, ax], y=[ly, ay], pen=pg.mkPen(box_color, width=3.5))
                    head = pg.PlotCurveItem(x=[hx1, ax, hx2], y=[hy1, ay, hy2],
                                             pen=pg.mkPen(box_color, width=3.5))
                    self.addItem(shaft)
                    self.addItem(head)
                    self.trail_items.extend([shaft, head])

        self.heading_line.setData([0, 0], [0, 10])


# ==========================================================================
# LEGEND PANEL
# ==========================================================================
class LegendPanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setStyleSheet("background: rgba(10,17,29,190); border: 1px solid rgba(0,232,255,55); border-radius:6px;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(3)
        entries = [
            (GREEN, "Static obstacle (terrain edge)"),
            (RED, "Static obstacle (box)"),
            (BLUE, "Dynamic vehicle"),
            (AMBER, "Threat / avoidance track"),
            (ACCENT, "UGV (ego)"),
        ]
        for color, text in entries:
            row = QHBoxLayout()
            dot = QLabel("●")
            dot.setStyleSheet(f"color:{color}; font-size:12px;")
            lbl = QLabel(text)
            lbl.setStyleSheet("color:#9fb5c4; font-size:10px;")
            row.addWidget(dot)
            row.addWidget(lbl)
            row.addStretch()
            layout.addLayout(row)


# ==========================================================================
# SPARKLINE
# ==========================================================================
class Sparkline(pg.PlotWidget):
    def __init__(self, title, color):
        super().__init__(title=title)
        self.setMinimumHeight(100)
        self.setMaximumHeight(120)
        self.hideAxis("bottom")
        self.showGrid(y=True, alpha=0.08)
        self.setMenuEnabled(False)
        self.curve = self.plot(pen=pg.mkPen(color, width=2.2))
        self.avg_lbl = pg.TextItem("", color=color, anchor=(1, 0))
        self.addItem(self.avg_lbl, ignoreBounds=True)
        self.enableAutoRange(axis='y', enable=False)
        self._color = color

    def update_data(self, values, live_value_text):
        if not values:
            return
        ys = list(values)
        xs = list(range(len(ys)))
        self.curve.setData(x=xs, y=ys)

        y_min, y_max = min(ys), max(ys)
        if y_min == y_max:
            y_min -= 1
            y_max += 1
        pad = (y_max - y_min) * 0.15
        self.setYRange(y_min - pad, y_max + pad, padding=0)
        self.setXRange(0, max(len(xs) - 1, 1), padding=0)

        self.avg_lbl.setPos(len(xs) - 1, y_max + pad)
        self.avg_lbl.setText(live_value_text)


# ==========================================================================
# MAIN WINDOW
# ==========================================================================
class AVRLMRadarWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AVRLM — Tactical LiDAR Perception")
        self.resize(1650, 970)
        self.setStyleSheet("background-color: #020409;")

        self.engine = Engine()
        self.fps_hist = collections.deque(maxlen=ROLLING_WINDOW)
        self.latency_hist = collections.deque(maxlen=ROLLING_WINDOW)
        self.spike_hist = collections.deque(maxlen=ROLLING_WINDOW)

        self.clock = QElapsedTimer()
        self.clock.start()

        self._build_ui()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_frame)
        self.timer.start(int(1000 / 30))

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(8)

        top_bar = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("UGV PERCEPTION SYSTEM")
        title.setStyleSheet("color:#f0fdfa; font-size:17px; font-weight:800; letter-spacing:1.5px;")
        subtitle = QLabel("LIDAR 360° · PPI VIEW")
        subtitle.setStyleSheet("color:#5c7a8a; font-size:10px; letter-spacing:1px;")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        top_bar.addLayout(title_box)
        top_bar.addStretch()

        self.mission_clock_lbl = self._hud_label("MISSION CLOCK", "00:00:00")
        self.speed_lbl = self._hud_label("SPEED", "0.0 km/h")
        self.heading_lbl = self._hud_label("HEADING", "000°")
        for w in (self.mission_clock_lbl, self.speed_lbl, self.heading_lbl):
            top_bar.addWidget(w)

        status_pill = QLabel("SYSTEM NOMINAL")
        status_pill.setStyleSheet(f"color:{GREEN}; border:1px solid {GREEN}; border-radius:10px; "
                                   f"padding:4px 14px; font-size:10px; font-weight:700;")
        top_bar.addWidget(status_pill)
        operator_lbl = QLabel("OPERATOR: ALPHA-07")
        operator_lbl.setStyleSheet("color:#5c7a8a; font-size:10px; padding-left:10px;")
        top_bar.addWidget(operator_lbl)
        root.addLayout(top_bar)

        main_row = QHBoxLayout()

        left_col = QVBoxLayout()
        left_col.addWidget(self._section_label("ENGINE METRICS"))
        self.card_fps = MetricCard("FPS", f"TARGET {TARGET_FPS}")
        self.card_latency = MetricCard("LATENCY")
        self.card_spike = MetricCard("SPIKE RATE")
        self.card_sparsity = MetricCard("SPARSITY")
        self.card_mode = MetricCard("ENGINE MODE")
        for c in (self.card_fps, self.card_latency, self.card_spike, self.card_sparsity, self.card_mode):
            left_col.addWidget(c)
        left_col.addStretch()
        left_wrap = QWidget()
        left_wrap.setLayout(left_col)
        left_wrap.setFixedWidth(175)
        main_row.addWidget(left_wrap)

        center_col = QVBoxLayout()
        self.radar = CompassRadarView(sensor_range_m=SENSOR_RANGE_M)
        center_col.addWidget(self.radar, stretch=5)
        self.legend = LegendPanel()
        center_col.addWidget(self.legend)
        main_row.addLayout(center_col, stretch=3)

        right_col = QVBoxLayout()
        right_col.addWidget(self._section_label("EVENT LOG"))
        self.log_list = QListWidget()
        self.log_list.setStyleSheet("""
            QListWidget { background-color:#070c14; color:#c8dce6; border:1px solid #16202e;
                          font-family:Consolas, monospace; font-size:10px; }
        """)
        right_col.addWidget(self.log_list)
        right_wrap = QWidget()
        right_wrap.setLayout(right_col)
        right_wrap.setFixedWidth(320)
        main_row.addWidget(right_wrap)

        root.addLayout(main_row, stretch=5)

        bottom_row = QHBoxLayout()
        self.fps_spark = Sparkline("FPS (FRAMES PER SECOND)", ACCENT)
        self.latency_spark = Sparkline("LATENCY (ms)", BLUE)
        self.spike_spark = Sparkline("SPIKE RATE (%)", GREEN)
        for w in (self.fps_spark, self.latency_spark, self.spike_spark):
            bottom_row.addWidget(w)
        root.addLayout(bottom_row, stretch=1)

    def _hud_label(self, title, value):
        wrap = QFrame()
        wrap.setStyleSheet("border:1px solid rgba(0,232,255,50); border-radius:5px;")
        layout = QVBoxLayout(wrap)
        layout.setContentsMargins(10, 3, 10, 3)
        layout.setSpacing(0)
        t = QLabel(title)
        t.setStyleSheet("color:#5c7a8a; font-size:8px; letter-spacing:0.5px;")
        v = QLabel(value)
        v.setStyleSheet(f"color:{ACCENT}; font-size:13px; font-family:Consolas, monospace; font-weight:700;")
        layout.addWidget(t)
        layout.addWidget(v)
        wrap.value_label = v
        return wrap

    def _section_label(self, text):
        lbl = QLabel(text)
        lbl.setStyleSheet("color:#5c7a8a; font-size:10px; font-weight:700; letter-spacing:1px;")
        return lbl

    def _on_frame(self):
        frame = self.engine.step()

        self.fps_hist.append(frame.fps)
        self.latency_hist.append(frame.latency_ms)
        self.spike_hist.append(frame.spike_rate * 100)

        elapsed = self.clock.elapsed() // 1000
        h, m, s = elapsed // 3600, (elapsed % 3600) // 60, elapsed % 60
        self.mission_clock_lbl.value_label.setText(f"{h:02d}:{m:02d}:{s:02d}")
        self.speed_lbl.value_label.setText(f"{frame.ugv_speed_mps * 3.6:0.1f} km/h")
        self.heading_lbl.value_label.setText(f"{frame.ugv_heading_deg:03.0f}°")

        self.card_fps.set_value(f"{frame.fps:.0f}", f"AVG {np.mean(self.fps_hist):.0f}")
        self.card_latency.set_value(f"{frame.latency_ms:.1f} ms", f"AVG {np.mean(self.latency_hist):.1f} ms")
        self.card_spike.set_value(f"{frame.spike_rate * 100:.1f}%", f"AVG {np.mean(self.spike_hist):.1f}%")
        self.card_sparsity.set_value(f"{frame.sparsity * 100:.1f}%", "POINTS / EXPECTED")
        self.card_mode.set_value("LIVE" if self.engine.live else "SYNTHETIC",
                                  "spiking_model.py" if self.engine.live else "demo fallback")

        self.radar.update_frame(frame)

        for event in frame.log_events:
            is_alert = "evasive" in event.lower()
            prefix = "ALERT" if is_alert else "COMMAND" if "clear" in event.lower() else "INFO"
            item = QListWidgetItem(f"[{prefix}] {event}")
            item.setForeground(QColor(RED if is_alert else GREEN if prefix == "COMMAND" else "#c8dce6"))
            self.log_list.addItem(item)
            if self.log_list.count() > MAX_LOG_LINES:
                self.log_list.takeItem(0)
            self.log_list.scrollToBottom()

        self.fps_spark.update_data(self.fps_hist, f"NOW: {frame.fps:.0f}")
        self.latency_spark.update_data(self.latency_hist, f"NOW: {frame.latency_ms:.1f}ms")
        self.spike_spark.update_data(self.spike_hist, f"NOW: {frame.spike_rate * 100:.1f}%")


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = AVRLMRadarWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
