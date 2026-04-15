"""
TC001 Thermal Scanner — PyQt5 Application
Dark industrial dashboard aesthetic.
Amber accents on deep charcoal — echoes the JET heatmap palette.

Requirements:
    pip install PyQt5 opencv-python numpy

Run:
    python main_qt_entropy.py
"""

import sys
import time
import math
import os
from collections import Counter

import cv2
import numpy as np

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QHeaderView, QDialog, QFormLayout, QDoubleSpinBox, QSpinBox,
    QLineEdit, QDialogButtonBox, QFileDialog, QFrame,
    QSizePolicy, QGroupBox, QMessageBox, QGraphicsDropShadowEffect
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QObject, QPropertyAnimation, QRect
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor, QPainter, QPen, QBrush, QPalette

from camera      import ThermalCamera, WIDTH, HEIGHT, SPLIT, FRAMERATE
from detector    import detect_fruits
from classifier  import classify_all, draw_results
from utils_for_ui.logger       import DetectionLogger
from utils_for_ui.csv_exporter import export_to_csv
from utils_for_ui.snapshot     import save_snapshot
from utils_for_ui.settings     import Settings

SCALE     = 3
DISPLAY_W = WIDTH  * SCALE
DISPLAY_H = SPLIT  * SCALE

# ── Palette ───────────────────────────────────────────────────────────────────
C_BG        = "#0e0f11"   # near-black
C_SURFACE   = "#16181c"   # card background
C_SURFACE2  = "#1e2026"   # slightly lighter surface
C_BORDER    = "#2a2d35"   # subtle borders
C_BORDER2   = "#353840"   # slightly brighter border
C_AMBER     = "#f0a030"   # primary accent
C_AMBER_DIM = "#7a5018"   # dimmed amber
C_RED       = "#e04040"   # bad/alert
C_GREEN     = "#30c870"   # good
C_BLUE      = "#4090e0"   # std signal
C_CYAN      = "#30b8c0"   # cold signal
C_TEXT      = "#d8d4cc"   # primary text
C_TEXT_DIM  = "#5a5e68"   # muted text
C_TEXT_MID  = "#9098a8"   # secondary text


# ══════════════════════════════════════════════════════════════════════════════
#  Camera Worker
# ══════════════════════════════════════════════════════════════════════════════

class CameraWorker(QObject):
    frame_ready = pyqtSignal(np.ndarray, list)
    error       = pyqtSignal(str)
    finished    = pyqtSignal()

    def __init__(self, settings: Settings):
        super().__init__()
        self.settings  = settings
        self._running  = False
        self._detect   = True
        self._camera   = None
        self._thdata   = None

    def set_detect(self, enabled: bool):
        self._detect = enabled

    def stop(self):
        self._running = False

    def run(self):
        try:
            self._camera = ThermalCamera(index=self.settings.camera_index)
        except Exception as e:
            self.error.emit(str(e))
            self.finished.emit()
            return

        self._running = True
        while self._running:
            imdata, thdata = self._camera.read()
            if imdata is None:
                self.error.emit("Camera stream ended.")
                break

            self._thdata = thdata
            bgr     = cv2.cvtColor(imdata, cv2.COLOR_YUV2BGR_YUYV)
            bgr     = cv2.resize(bgr, (DISPLAY_W, DISPLAY_H), interpolation=cv2.INTER_CUBIC)
            heatmap = cv2.applyColorMap(bgr, cv2.COLORMAP_JET)

            results = []
            if self._detect:
                fruits  = detect_fruits(heatmap)
                results = classify_all(fruits, heatmap, thdata)
                heatmap = draw_results(heatmap, results)

            self.frame_ready.emit(heatmap, results)

        self._camera.release()
        self.finished.emit()


# ══════════════════════════════════════════════════════════════════════════════
#  Settings Dialog
# ══════════════════════════════════════════════════════════════════════════════

class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setFixedWidth(420)
        self.settings = settings
        self._build_ui()
        self.setStyleSheet(f"""
            QDialog {{ background: {C_BG}; color: {C_TEXT}; }}
            QLabel {{ color: {C_TEXT}; font-size: 12px; }}
            QGroupBox {{
                color: {C_AMBER}; font-size: 10px; font-weight: 700;
                letter-spacing: 0.12em; text-transform: uppercase;
                border: 1px solid {C_BORDER2}; border-radius: 4px;
                margin-top: 10px; padding-top: 14px;
            }}
            QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 6px; }}
            QDoubleSpinBox, QSpinBox, QLineEdit {{
                background: {C_SURFACE2}; color: {C_TEXT};
                border: 1px solid {C_BORDER2}; border-radius: 3px;
                padding: 6px 10px; font-size: 12px;
                selection-background-color: {C_AMBER};
            }}
            QDoubleSpinBox::up-button, QSpinBox::up-button,
            QDoubleSpinBox::down-button, QSpinBox::down-button {{
                background: {C_BORDER2}; border: none; width: 18px;
            }}
            QPushButton {{
                background: {C_SURFACE2}; color: {C_TEXT};
                border: 1px solid {C_BORDER2}; border-radius: 3px;
                padding: 8px 16px; font-size: 12px;
            }}
            QPushButton:hover {{ background: {C_BORDER2}; color: {C_AMBER}; }}
            QDialogButtonBox QPushButton {{
                min-width: 90px; text-align: center;
            }}
            QDialogButtonBox QPushButton[text="Save"] {{
                background: {C_AMBER}; color: {C_BG};
                font-weight: 700; border: none;
            }}
            QDialogButtonBox QPushButton[text="Save"]:hover {{
                background: #f8b840;
            }}
        """)

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(16)
        layout.setContentsMargins(24, 24, 24, 24)

        hdr = QLabel("⚙  SCANNER SETTINGS")
        hdr.setStyleSheet(f"color:{C_AMBER}; font-size:13px; font-weight:700; letter-spacing:0.1em;")
        layout.addWidget(hdr)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet(f"color:{C_BORDER2};")
        layout.addWidget(sep)

        grp = QGroupBox("Classification Thresholds")
        form = QFormLayout(grp)
        form.setLabelAlignment(Qt.AlignRight)
        form.setSpacing(10)

        self.entropy_spin = QDoubleSpinBox()
        self.entropy_spin.setRange(0.01, 6.0)
        self.entropy_spin.setSingleStep(0.05)
        self.entropy_spin.setDecimals(2)
        self.entropy_spin.setValue(self.settings.mad_threshold)
        self.entropy_spin.setSuffix("  bits")
        form.addRow("Entropy Threshold:", self.entropy_spin)

        self.min_area = QSpinBox()
        self.min_area.setRange(100, 500000)
        self.min_area.setSingleStep(100)
        self.min_area.setValue(self.settings.min_fruit_area)
        self.min_area.setSuffix("  px²")
        form.addRow("Min Region Area:", self.min_area)

        self.max_area = QSpinBox()
        self.max_area.setRange(100, 2000000)
        self.max_area.setSingleStep(1000)
        self.max_area.setValue(self.settings.max_fruit_area)
        self.max_area.setSuffix("  px²")
        form.addRow("Max Region Area:", self.max_area)
        layout.addWidget(grp)

        grp2 = QGroupBox("File Paths")
        form2 = QFormLayout(grp2)
        form2.setLabelAlignment(Qt.AlignRight)
        form2.setSpacing(10)

        snap_row = QHBoxLayout()
        self.snap_dir = QLineEdit(self.settings.snapshot_dir)
        btn_snap = QPushButton("…")
        btn_snap.setFixedWidth(32)
        btn_snap.clicked.connect(self._browse_snap)
        snap_row.addWidget(self.snap_dir)
        snap_row.addWidget(btn_snap)
        form2.addRow("Snapshot Dir:", snap_row)

        rec_row = QHBoxLayout()
        self.rec_dir = QLineEdit(self.settings.recordings_dir)
        btn_rec = QPushButton("…")
        btn_rec.setFixedWidth(32)
        btn_rec.clicked.connect(self._browse_rec)
        rec_row.addWidget(self.rec_dir)
        rec_row.addWidget(btn_rec)
        form2.addRow("Recordings Dir:", rec_row)
        layout.addWidget(grp2)

        btns = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        btns.accepted.connect(self._save)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _browse_snap(self):
        d = QFileDialog.getExistingDirectory(self, "Snapshot Directory")
        if d: self.snap_dir.setText(d)

    def _browse_rec(self):
        d = QFileDialog.getExistingDirectory(self, "Recordings Directory")
        if d: self.rec_dir.setText(d)

    def _save(self):
        self.settings.mad_threshold  = self.entropy_spin.value()
        self.settings.min_fruit_area = self.min_area.value()
        self.settings.max_fruit_area = self.max_area.value()
        self.settings.snapshot_dir   = self.snap_dir.text()
        self.settings.recordings_dir = self.rec_dir.text()
        self.settings.save()
        self.settings.apply_to_detector()
        self.settings.apply_to_classifier()
        self.accept()


# ══════════════════════════════════════════════════════════════════════════════
#  Custom Widgets
# ══════════════════════════════════════════════════════════════════════════════

class MetricTile(QWidget):
    """
    A single KPI tile: label on top, large value, small unit.
    Optionally colour-coded (green/red) based on value.
    """
    def __init__(self, label: str, unit: str = "", accent: str = C_AMBER, parent=None):
        super().__init__(parent)
        self._accent = accent
        self.setFixedHeight(64)
        self.setStyleSheet(f"""
            MetricTile {{
                background: {C_SURFACE};
                border: 1px solid {C_BORDER};
                border-radius: 4px;
            }}
        """)

        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 6)
        v.setSpacing(2)

        self._lbl = QLabel(label.upper())
        self._lbl.setStyleSheet(
            f"font-size:9px; font-weight:700; letter-spacing:0.12em; color:{C_TEXT_DIM};"
            "border:none; background:transparent;"
        )
        v.addWidget(self._lbl)

        row = QHBoxLayout()
        row.setSpacing(4)
        self._val = QLabel("—")
        self._val.setStyleSheet(
            f"font-size:22px; font-weight:300; color:{accent}; "
            "font-family:'Courier New',monospace; border:none; background:transparent;"
        )
        self._unit_lbl = QLabel(unit)
        self._unit_lbl.setStyleSheet(
            f"font-size:10px; color:{C_TEXT_DIM}; padding-bottom:3px;"
            "border:none; background:transparent;"
        )
        self._unit_lbl.setAlignment(Qt.AlignBottom)
        row.addWidget(self._val)
        row.addWidget(self._unit_lbl)
        row.addStretch()
        v.addLayout(row)

    def set(self, value, color: str = None):
        self._val.setText(str(value))
        c = color if color else self._accent
        self._val.setStyleSheet(
            f"font-size:22px; font-weight:300; color:{c}; "
            "font-family:'Courier New',monospace; border:none; background:transparent;"
        )


class SignalBadge(QLabel):
    """Coloured pill badge for a classifier signal reason."""
    def __init__(self, tag: str, color: str, parent=None):
        super().__init__(parent)
        self._tag   = tag
        self._color = color
        self._count = 0
        self._refresh()

    def update_count(self, count: int):
        self._count = count
        self._refresh()

    def _refresh(self):
        active = self._count > 0
        bg     = self._color + "28" if active else C_SURFACE
        border = self._color + "88" if active else C_BORDER
        text   = self._color       if active else C_TEXT_DIM
        self.setText(f"{self._tag}  {self._count}")
        self.setStyleSheet(
            f"background:{bg}; color:{text}; border:1px solid {border};"
            f"border-radius:3px; padding:3px 8px; font-size:10px; font-weight:700;"
            f"letter-spacing:0.06em;"
        )


class SectionLabel(QLabel):
    """Styled uppercase section separator label."""
    def __init__(self, text: str, parent=None):
        super().__init__(text.upper(), parent)
        self.setStyleSheet(
            f"color:{C_TEXT_DIM}; font-size:9px; font-weight:700;"
            f"letter-spacing:0.14em; padding: 8px 0 4px 0;"
            "border:none; background:transparent;"
        )


class CtrlButton(QPushButton):
    """Styled control button with left accent stripe."""
    def __init__(self, text: str, accent: str = C_BORDER2, parent=None):
        super().__init__(text, parent)
        self._accent = accent
        self._apply(False)

    def _apply(self, active: bool):
        bg     = C_SURFACE2
        border = self._accent if active else C_BORDER
        left   = self._accent
        color  = self._accent if active else C_TEXT
        fw     = "700" if active else "400"
        self.setStyleSheet(f"""
            QPushButton {{
                background: {bg}; color: {color};
                border: 1px solid {border};
                border-left: 3px solid {left};
                border-radius: 3px;
                padding: 8px 12px;
                font-size: 12px; font-weight: {fw};
                text-align: left;
            }}
            QPushButton:hover {{
                background: {C_BORDER};
                color: {self._accent};
                border-color: {self._accent};
            }}
            QPushButton:pressed {{ background: {C_BORDER2}; }}
            QPushButton:disabled {{ color: {C_TEXT_DIM}; border-color: {C_BORDER}; }}
        """)

    def set_active(self, active: bool):
        self._apply(active)


# ══════════════════════════════════════════════════════════════════════════════
#  Main Window
# ══════════════════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("TC001  ·  Thermal Fruit Scanner")
        self.setMinimumSize(1160, 720)

        self.settings      = Settings.load()
        self.logger        = DetectionLogger()
        self.frame_num     = 0
        self._last_heatmap = None
        self._detect_on    = True

        self._recording  = False
        self._rec_writer = None
        self._rec_start  = None
        self._rec_timer  = QTimer()
        self._rec_timer.timeout.connect(self._update_rec_elapsed)

        self._thread = None
        self._worker = None

        self._build_ui()
        self._start_camera()

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.setStyleSheet(f"QMainWindow, QWidget {{ background:{C_BG}; color:{C_TEXT}; }}")

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── LEFT: header + video ──────────────────────────────────────────────
        left = QWidget()
        left.setStyleSheet(f"background:{C_BG};")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)

        # Header bar
        header = QWidget()
        header.setFixedHeight(52)
        header.setStyleSheet(f"background:{C_SURFACE}; border-bottom:1px solid {C_BORDER2};")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(20, 0, 20, 0)

        logo = QLabel("TC001")
        logo.setStyleSheet(
            f"color:{C_AMBER}; font-size:18px; font-weight:700; "
            "font-family:'Courier New',monospace; letter-spacing:0.08em;"
        )
        sub = QLabel("Thermal Fruit Scanner")
        sub.setStyleSheet(f"color:{C_TEXT_DIM}; font-size:11px; padding-left:12px;")

        self._rec_badge = QLabel("")
        self._rec_badge.setStyleSheet(
            f"color:{C_RED}; font-size:11px; font-weight:700; font-family:'Courier New',monospace;"
        )

        self._status_lbl = QLabel("INITIALISING")
        self._status_lbl.setStyleSheet(
            f"color:{C_TEXT_DIM}; font-size:10px; font-weight:700; letter-spacing:0.1em;"
        )

        hl.addWidget(logo)
        hl.addWidget(sub)
        hl.addStretch()
        hl.addWidget(self._rec_badge)
        hl.addSpacing(20)
        hl.addWidget(self._status_lbl)
        ll.addWidget(header)

        # Video feed
        self._video_label = QLabel()
        self._video_label.setAlignment(Qt.AlignCenter)
        self._video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._video_label.setStyleSheet(f"background:#000; border:none;")
        ll.addWidget(self._video_label, stretch=1)

        # Bottom info strip
        strip = QWidget()
        strip.setFixedHeight(36)
        strip.setStyleSheet(f"background:{C_SURFACE}; border-top:1px solid {C_BORDER};")
        sl = QHBoxLayout(strip)
        sl.setContentsMargins(20, 0, 20, 0)
        self._frame_lbl = QLabel("FRAME  —")
        self._frame_lbl.setStyleSheet(
            f"color:{C_TEXT_DIM}; font-size:10px; font-family:'Courier New',monospace;"
        )
        self._time_lbl = QLabel("")
        self._time_lbl.setStyleSheet(
            f"color:{C_TEXT_DIM}; font-size:10px; font-family:'Courier New',monospace;"
        )
        sl.addWidget(self._frame_lbl)
        sl.addStretch()
        sl.addWidget(self._time_lbl)
        ll.addWidget(strip)

        # ── RIGHT: side panel ─────────────────────────────────────────────────
        side = QWidget()
        side.setFixedWidth(300)
        side.setStyleSheet(
            f"background:{C_SURFACE}; border-left:1px solid {C_BORDER2};"
        )
        sl2 = QVBoxLayout(side)
        sl2.setContentsMargins(16, 16, 16, 16)
        sl2.setSpacing(4)

        # ── KPI tiles row 1: Detected / Good / Bad ────────────────────────────
        sl2.addWidget(SectionLabel("Detection"))

        r1 = QHBoxLayout()
        r1.setSpacing(6)
        self._tile_total   = MetricTile("Detected", "fr",    C_AMBER)
        self._tile_good    = MetricTile("Good",     "",      C_GREEN)
        self._tile_bad     = MetricTile("Bad",      "",      C_RED)
        for t in [self._tile_total, self._tile_good, self._tile_bad]:
            r1.addWidget(t)
        sl2.addLayout(r1)

        # ── KPI tiles row 2: Temp / Entropy / Std ────────────────────────────
        r2 = QHBoxLayout()
        r2.setSpacing(6)
        self._tile_temp    = MetricTile("Avg Temp",    "°C", C_TEXT)
        self._tile_entropy = MetricTile("Avg Entropy", "b",  C_AMBER)
        self._tile_std     = MetricTile("Avg Std",     "°C", C_BLUE)
        for t in [self._tile_temp, self._tile_entropy, self._tile_std]:
            r2.addWidget(t)
        sl2.addLayout(r2)

        # ── Signal breakdown ──────────────────────────────────────────────────
        sl2.addWidget(SectionLabel("Signal Breakdown"))

        badge_row = QHBoxLayout()
        badge_row.setSpacing(5)
        self._badges = {
            "entropy": SignalBadge("ENTROPY", C_AMBER),
            "std":     SignalBadge("STD",     C_BLUE),
            "cold":    SignalBadge("COLD",    C_CYAN),
            "ok":      SignalBadge("OK",      C_GREEN),
        }
        for b in self._badges.values():
            badge_row.addWidget(b)
        sl2.addLayout(badge_row)

        # ── Detection log table ───────────────────────────────────────────────
        sl2.addWidget(SectionLabel("Per-Fruit Log"))

        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels(["#", "Result", "H", "Std", "Signal"])
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._table.setSelectionBehavior(QTableWidget.SelectRows)
        self._table.setShowGrid(False)
        self._table.setAlternatingRowColors(False)
        self._table.setStyleSheet(f"""
            QTableWidget {{
                background: {C_BG};
                color: {C_TEXT};
                border: 1px solid {C_BORDER};
                border-radius: 3px;
                font-size: 11px;
                font-family: 'Courier New', monospace;
                selection-background-color: {C_BORDER2};
                gridline-color: transparent;
            }}
            QTableWidget QHeaderView::section {{
                background: {C_SURFACE2};
                color: {C_TEXT_DIM};
                border: none;
                border-bottom: 1px solid {C_BORDER2};
                padding: 5px 6px;
                font-size: 9px;
                font-weight: 700;
                letter-spacing: 0.1em;
            }}
            QTableWidget::item {{
                padding: 5px 6px;
                border-bottom: 1px solid {C_BORDER};
            }}
            QTableWidget::item:selected {{
                background: {C_BORDER2};
                color: {C_AMBER};
            }}
        """)
        sl2.addWidget(self._table, stretch=1)

        # ── Controls ──────────────────────────────────────────────────────────
        sl2.addWidget(SectionLabel("Controls"))

        self._btn_detect = CtrlButton("◉  Detection  ON",  C_GREEN)
        self._btn_detect.set_active(True)
        self._btn_detect.clicked.connect(self._toggle_detect)

        self._btn_record = CtrlButton("⏺  Start Recording", C_RED)
        self._btn_record.clicked.connect(self._toggle_record)

        btn_snap     = CtrlButton("📷  Save Snapshot",   C_AMBER)
        btn_export   = CtrlButton("⬇  Export CSV",       C_BLUE)
        btn_settings = CtrlButton("⚙  Settings",         C_TEXT_DIM)
        btn_quit     = CtrlButton("✕  Quit",              C_RED)

        btn_snap.clicked.connect(self._do_snap)
        btn_export.clicked.connect(self._do_export)
        btn_settings.clicked.connect(self._open_settings)
        btn_quit.clicked.connect(self.close)

        ctrl_grid = QVBoxLayout()
        ctrl_grid.setSpacing(5)
        for b in [self._btn_detect, self._btn_record,
                  btn_snap, btn_export, btn_settings, btn_quit]:
            ctrl_grid.addWidget(b)
        sl2.addLayout(ctrl_grid)

        # ── Footer ────────────────────────────────────────────────────────────
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet(f"color:{C_BORDER}; margin-top:8px;")
        sl2.addWidget(sep)

        footer = QLabel("TC001  ·  Entropy Classifier  ·  v2")
        footer.setStyleSheet(f"color:{C_TEXT_DIM}; font-size:9px; letter-spacing:0.08em;")
        footer.setAlignment(Qt.AlignCenter)
        sl2.addWidget(footer)

        root.addWidget(left, stretch=1)
        root.addWidget(side)

        # Clock timer
        self._clock = QTimer()
        self._clock.timeout.connect(self._tick_clock)
        self._clock.start(1000)

    # ── Camera ────────────────────────────────────────────────────────────────

    def _start_camera(self):
        self._thread = QThread()
        self._worker = CameraWorker(self.settings)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.error.connect(self._on_camera_error)
        self._worker.finished.connect(self._thread.quit)
        self._thread.start()
        self._set_status("LIVE", C_GREEN)

    # ── Frame ─────────────────────────────────────────────────────────────────

    def _on_frame(self, heatmap: np.ndarray, results: list):
        self.frame_num    += 1
        self._last_heatmap = heatmap.copy()

        if self._recording and self._rec_writer:
            self._rec_writer.write(heatmap)

        rgb  = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix  = QPixmap.fromImage(qimg).scaled(
            self._video_label.width(), self._video_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self._video_label.setPixmap(pix)
        self._frame_lbl.setText(f"FRAME  {self.frame_num:06d}")

        if results:
            ts      = time.strftime("%Y-%m-%d %H:%M:%S")
            good    = sum(1 for r in results if r.label == "Good")
            bad     = len(results) - good
            tavg    = round(float(np.mean([r.t_avg    for r in results])), 1)
            avg_ent = round(float(np.mean([r.entropy  for r in results])), 2)
            avg_std = round(float(np.mean([r.std      for r in results])), 2)

            self._tile_total.set(len(results))
            self._tile_good.set(good,    C_GREEN if good  > 0 else C_TEXT_DIM)
            self._tile_bad.set(bad,      C_RED   if bad   > 0 else C_TEXT_DIM)
            self._tile_temp.set(tavg)
            self._tile_entropy.set(avg_ent)
            self._tile_std.set(avg_std)

            reason_counts = Counter(r.reason for r in results)
            for tag, badge in self._badges.items():
                badge.update_count(reason_counts.get(tag, 0))

            self._table.setRowCount(0)
            for i, r in enumerate(results):
                import numpy as _np
                temps = r.temps if len(r.temps) > 0 else _np.array([0.0])
                self.logger.log(
                    timestamp=ts, frame_number=self.frame_num,
                    fruit_id=i + 1, label=r.label, entropy=r.entropy,
                    std=r.std, cold_ratio=r.cold_ratio, reason=r.reason,
                    t_avg=r.t_avg, t_min=round(float(temps.min()), 2),
                    t_max=round(float(temps.max()), 2),
                    pixel_area=r.region.area,
                )
                row = self._table.rowCount()
                self._table.insertRow(row)
                self._table.setRowHeight(row, 28)

                id_item = QTableWidgetItem(f"{i+1:02d}")
                id_item.setForeground(QColor(C_TEXT_DIM))
                self._table.setItem(row, 0, id_item)

                res_item = QTableWidgetItem(r.label.upper())
                res_item.setForeground(QColor(C_GREEN if r.label == "Good" else C_RED))
                self._table.setItem(row, 1, res_item)

                for col, val in [(2, f"{r.entropy:.2f}"),
                                 (3, f"{r.std:.2f}"),
                                 (4, r.reason.upper())]:
                    it = QTableWidgetItem(val)
                    it.setForeground(QColor(C_TEXT_MID))
                    self._table.setItem(row, col, it)

        else:
            # Clear tiles when no detections
            for tile in [self._tile_total, self._tile_good, self._tile_bad]:
                tile.set("—")

    def _on_camera_error(self, msg: str):
        self._set_status("ERROR", C_RED)
        QMessageBox.critical(self, "Camera Error", msg)

    # ── Controls ──────────────────────────────────────────────────────────────

    def _toggle_detect(self):
        self._detect_on = not self._detect_on
        self._worker.set_detect(self._detect_on)
        if self._detect_on:
            self._btn_detect.setText("◉  Detection  ON")
            self._btn_detect._accent = C_GREEN
            self._btn_detect.set_active(True)
            self._set_status("LIVE", C_GREEN)
        else:
            self._btn_detect.setText("○  Detection  OFF")
            self._btn_detect._accent = C_TEXT_DIM
            self._btn_detect.set_active(False)
            self._set_status("PAUSED", C_AMBER)

    def _toggle_record(self):
        if not self._recording:
            self._start_recording()
        else:
            self._stop_recording()

    def _start_recording(self):
        now = time.strftime("%Y%m%d-%H%M%S")
        os.makedirs(self.settings.recordings_dir, exist_ok=True)
        path = os.path.join(self.settings.recordings_dir, f"TC001_{now}.avi")
        self._rec_writer = cv2.VideoWriter(
            path, cv2.VideoWriter_fourcc(*'XVID'), FRAMERATE, (DISPLAY_W, DISPLAY_H)
        )
        self._recording = True
        self._rec_start = time.time()
        self._rec_timer.start(1000)
        self._btn_record.setText("⏹  Stop Recording")
        self._btn_record._accent = C_RED
        self._btn_record.set_active(True)

    def _stop_recording(self):
        self._recording = False
        self._rec_timer.stop()
        if self._rec_writer:
            self._rec_writer.release()
            self._rec_writer = None
        self._btn_record.setText("⏺  Start Recording")
        self._btn_record._accent = C_RED
        self._btn_record.set_active(False)
        self._rec_badge.setText("")

    def _update_rec_elapsed(self):
        if self._rec_start:
            elapsed = time.strftime("%H:%M:%S", time.gmtime(time.time() - self._rec_start))
            self._rec_badge.setText(f"● REC  {elapsed}")

    def _do_snap(self):
        if self._last_heatmap is None:
            return
        path = save_snapshot(self._last_heatmap, output_dir=self.settings.snapshot_dir)
        self._set_status(f"SNAP SAVED", C_AMBER)
        QTimer.singleShot(2000, lambda: self._set_status("LIVE", C_GREEN))

    def _do_export(self):
        if not self.logger.entries:
            return
        path = export_to_csv(self.logger.entries)
        self._set_status(f"CSV EXPORTED", C_AMBER)
        QTimer.singleShot(2000, lambda: self._set_status("LIVE", C_GREEN))

    def _open_settings(self):
        dlg = SettingsDialog(self.settings, parent=self)
        dlg.exec_()

    def _set_status(self, text: str, color: str = C_TEXT_DIM):
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet(
            f"color:{color}; font-size:10px; font-weight:700; letter-spacing:0.1em;"
        )

    def _tick_clock(self):
        self._time_lbl.setText(time.strftime("%Y-%m-%d  %H:%M:%S"))

    # ── Cleanup ───────────────────────────────────────────────────────────────

    def closeEvent(self, event):
        if self._worker:  self._worker.stop()
        if self._thread:
            self._thread.quit()
            self._thread.wait(3000)
        if self._recording: self._stop_recording()
        if self.logger.entries: export_to_csv(self.logger.entries)
        event.accept()


# ══════════════════════════════════════════════════════════════════════════════
#  Entry Point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("TC001 Thermal Scanner")

    # Must be set before QApplication on some Qt5 builds — suppress warning
    try:
        app.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        app.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    except Exception:
        pass

    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()