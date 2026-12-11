"""Интерфейс просмотрщика КТ (PySide6)."""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np
from scipy import ndimage

from PySide6.QtCore import Qt, QPoint, QPointF, QRectF, QTimer, Signal
from PySide6.QtGui import (QAction, QColor, QFont, QImage, QKeySequence, QPainter,
                           QPen, QPixmap, QPolygonF)
from PySide6.QtWidgets import (QApplication, QFileDialog, QFormLayout, QHBoxLayout,
                               QLabel, QMainWindow, QMessageBox, QPushButton,
                               QSizePolicy, QSplitter, QTabWidget, QTableWidget,
                               QTableWidgetItem, QTextEdit, QToolBar, QVBoxLayout,
                               QWidget, QCheckBox)

try:
    from . import ctscoring
    from .ctcore import Volume, load_series, study_stats
    from .ctscoring import GANGLIONIC, SUPRAGANGLIONIC, NAMES, ORDER
    from .hematoma_tab import HematomaTab
    from .lung_tab import LungTab, Finder
    from .effusion_tab import EffusionTab
except ImportError:  # запуск как отдельного скрипта
    import ctscoring
    from ctcore import Volume, load_series, study_stats
    from ctscoring import GANGLIONIC, SUPRAGANGLIONIC, NAMES, ORDER
    from hematoma_tab import HematomaTab
    from lung_tab import LungTab, Finder
    from effusion_tab import EffusionTab

PRESETS = {
    "Мягкие ткани": (400, 40),
    "Лёгкие": (1500, -600),
    "Кость": (2000, 400),
    "Головной мозг": (80, 40),
    "Ангио": (600, 150),
}


def _wrap(text: str, width: int = 90) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def to_qimage(arr: np.ndarray, center: float, width: float) -> QImage:
    lo = center - width / 2.0
    hi = center + width / 2.0
    if hi <= lo:
        hi = lo + 1.0
    img = np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    img = np.ascontiguousarray(img)
    h, w = img.shape
    return QImage(img.data, w, h, w, QImage.Format_Grayscale8).copy()


class Panel(QWidget):
    """Одно окно просмотра: аксиальное, коронарное или сагиттальное."""

    cursorMoved = Signal(int, int, int, float)  # x, y, z, HU
    maskEdited = Signal(str)

    def __init__(self, title: str, axis: str, parent=None):
        super().__init__(parent)
        self.title = title
        self.axis = axis
        self.vol: Optional[Volume] = None
        self.win_w, self.win_c = 400.0, 40.0
        self.zoom = 1.0
        self.offset = QPointF(0, 0)
        self.mode = "wl"
        self.measurements: dict[tuple[str, int], list[tuple[QPointF, QPointF]]] = {}
        self._press: Optional[QPointF] = None
        self._temp: Optional[tuple[QPointF, QPointF]] = None
        self._last_mouse: Optional[QPointF] = None
        self._drag_origin = None
        self._wl_start = None
        self.index = 0
        self.overlay: list[dict] = []
        self.seg: Optional[dict] = None
        self.eff: Optional[dict] = None
        self.layer = "hem"
        self.markers: list[dict] = []
        self.tool = {"brush_mm": 6.0, "lo": 45.0, "hi": 95.0}
        self._undo: list = []
        self._painting = False
        self.setMinimumSize(220, 220)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    # ---------- модель ----------
    def set_segmentation(self, seg: dict, eff: Optional[dict] = None):
        self.seg = seg
        if eff is not None:
            self.eff = eff
        self._undo.clear()
        self.update()

    def store(self, layer: Optional[str] = None) -> Optional[dict]:
        layer = layer or self.layer
        return self.seg if layer == "hem" else self.eff

    def current_mask(self, create: bool = False):
        st = self.store()
        if st is None:
            return None
        m = st.get(self.index)
        if m is None and create:
            m = np.zeros(self.vol.iso.shape[1:], dtype=bool)
            st[self.index] = m
        return m

    def _paint(self, ip: QPointF):
        m = self.current_mask(create=True)
        if m is None:
            return
        if self.mode == "grow":
            hu = self.array()
            lo, hi = self.tool["lo"], self.tool["hi"]
            y, x = int(ip.y()), int(ip.x())
            if not (lo <= hu[y, x] <= hi):
                return
            cand = (hu >= lo) & (hu <= hi)
            prev = np.zeros_like(cand)
            prev[y, x] = True
            for _ in range(600):
                pad = np.pad(prev, 1, constant_values=False)
                grown = (pad[1:-1, 1:-1] | pad[:-2, 1:-1] | pad[2:, 1:-1] |
                         pad[1:-1, :-2] | pad[1:-1, 2:]) & cand
                if grown.sum() == prev.sum() or grown.sum() > 90000:
                    break
                prev = grown
            m |= prev
        else:
            r_px = max(1, int(round(self.tool["brush_mm"] / self.mm() / 2)))
            y, x = int(ip.y()), int(ip.x())
            y0, y1 = max(0, y - r_px), min(m.shape[0], y + r_px + 1)
            x0, x1 = max(0, x - r_px), min(m.shape[1], x + r_px + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            disk = (yy - y) ** 2 + (xx - x) ** 2 <= r_px ** 2
            if self.mode == "brush":
                m[y0:y1, x0:x1] |= disk
            else:
                m[y0:y1, x0:x1] &= ~disk
        self.update()

    def set_volume(self, vol: Volume):
        self.vol = vol
        self.index = vol.iso.shape[0] // 2 if self.axis == "z" else (
            vol.iso.shape[1] // 2 if self.axis == "y" else vol.iso.shape[2] // 2)
        self.zoom, self.offset = 1.0, QPointF(0, 0)
        self.measurements.clear()
        self.update()

    def array(self) -> Optional[np.ndarray]:
        if self.vol is None:
            return None
        iso = self.vol.iso
        nz, ny, nx = iso.shape
        if self.axis == "z":
            return iso[np.clip(self.index, 0, nz - 1)]
        if self.axis == "y":
            return np.ascontiguousarray(iso[:, np.clip(self.index, 0, ny - 1), :][::-1])
        return np.ascontiguousarray(iso[:, :, np.clip(self.index, 0, nx - 1)][::-1])

    def mm(self) -> float:
        return self.vol.spacing_iso if self.vol else 1.0

    def cursor_voxel(self) -> tuple[int, int, int]:
        v = self.vol
        nz, ny, nx = v.iso.shape
        if self.axis == "z":
            return self.index, 0, 0  # заполняется извне
        return 0, 0, 0

    # ---------- геометрия ----------
    def image_rect(self) -> QRectF:
        arr = self.array()
        if arr is None:
            return QRectF()
        h, w = arr.shape
        aw, ah = self.width() - 8, self.height() - 8
        if w <= 0 or h <= 0:
            return QRectF()
        s = min(aw / w, ah / h) * self.zoom
        iw, ih = w * s, h * s
        cx = self.width() / 2 + self.offset.x()
        cy = self.height() / 2 + self.offset.y()
        return QRectF(cx - iw / 2, cy - ih / 2, iw, ih)

    def widget_to_image(self, pos: QPointF) -> Optional[QPointF]:
        r = self.image_rect()
        arr = self.array()
        if arr is None or r.width() <= 0:
            return None
        h, w = arr.shape
        u = (pos.x() - r.left()) / r.width() * w
        v = (pos.y() - r.top()) / r.height() * h
        if 0 <= u < w and 0 <= v < h:
            return QPointF(u, v)
        return None

    def image_to_widget(self, p: QPointF) -> QPointF:
        r = self.image_rect()
        arr = self.array()
        h, w = arr.shape
        return QPointF(r.left() + p.x() / w * r.width(), r.top() + p.y() / h * r.height())

    def voxel_at(self, p: QPointF) -> tuple[int, int, int]:
        """(x, y, z) в изотропном объёме по координатам изображения."""
        nz, ny, nx = self.vol.iso.shape
        u, v = int(p.x()), int(p.y())
        if self.axis == "z":
            return u, v, self.index
        if self.axis == "y":
            return u, self.index, nz - 1 - v
        return self.index, u, nz - 1 - v

    def image_point(self, vox: tuple[int, int, int]) -> QPointF:
        x, y, z = vox
        nz, ny, nx = self.vol.iso.shape
        if self.axis == "z":
            return QPointF(x, y)
        if self.axis == "y":
            return QPointF(x, nz - 1 - z)
        return QPointF(y, nz - 1 - z)

    # ---------- отрисовка ----------
    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(10, 12, 16))
        arr = self.array()
        if arr is None:
            p.setPen(QColor(120, 128, 140))
            p.drawText(self.rect(), Qt.AlignCenter, f"{self.title}\nнет данных")
            return
        r = self.image_rect()
        qi = to_qimage(arr, self.win_c, self.win_w)
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.zoom < 4)
        p.drawImage(r, qi)

        p.setRenderHint(QPainter.Antialiasing, True)
        # маски: гематома (красная) и выпот (синий)
        for st, color in ((self.seg, (255, 70, 70, 125)), (self.eff, (80, 170, 255, 120))):
            if not st:
                continue
            m = st.get(self.index)
            if m is None or not m.any():
                continue
            rgba = np.zeros(m.shape + (4,), np.uint8)
            rgba[m] = color
            qm = QImage(np.ascontiguousarray(rgba).data, m.shape[1], m.shape[0],
                        4 * m.shape[1], QImage.Format_RGBA8888).copy()
            p.drawImage(r, qm)

        # маркеры найденных образований
        for mk in self.markers:
            c = self.image_to_widget(QPointF(mk["x"], mk["y"]))
            rr = mk["r"] / self.array().shape[1] * r.width()
            col = QColor(255, 214, 90)
            p.setPen(QPen(col, 1.6, Qt.DashLine))
            p.drawEllipse(c, rr, rr)
            p.setFont(QFont("DejaVu Sans", 8, QFont.Bold))
            p.drawText(QPointF(c.x() + rr + 2, c.y() - rr), mk["label"])

        # перекрестие
        if self._last_mouse is not None:
            p.setPen(QPen(QColor(80, 220, 160, 160), 1, Qt.DashLine))
            wp = self.image_to_widget(self._last_mouse)
            p.drawLine(QPointF(r.left(), wp.y()), QPointF(r.right(), wp.y()))
            p.drawLine(QPointF(wp.x(), r.top()), QPointF(wp.x(), r.bottom()))

        # измерения
        items = self.measurements.get((self.axis, self.index), [])
        p.setPen(QPen(QColor(255, 210, 80), 2))
        f = QFont("DejaVu Sans", 9)
        p.setFont(f)
        for a, b in items:
            wa, wb = self.image_to_widget(a), self.image_to_widget(b)
            p.drawLine(wa, wb)
            for pt in (wa, wb):
                p.drawEllipse(pt, 2.5, 2.5)
            dist = math.hypot(b.x() - a.x(), b.y() - a.y()) * self.mm()
            mid = QPointF((wa.x() + wb.x()) / 2 + 6, (wa.y() + wb.y()) / 2 - 6)
            txt = f"{dist:.1f} мм"
            p.fillRect(QRectF(mid.x() - 3, mid.y() - 13, 62, 17), QColor(0, 0, 0, 140))
            p.drawText(mid, txt)

        if self._temp:
            a, b = self._temp
            p.setPen(QPen(QColor(120, 255, 200), 2, Qt.DashLine))
            p.drawLine(self.image_to_widget(a), self.image_to_widget(b))
            dist = math.hypot(b.x() - a.x(), b.y() - a.y()) * self.mm()
            p.drawText(self.image_to_widget(b) + QPointF(8, -6), f"{dist:.1f} мм")

        # зоны ASPECTS
        for reg in self.overlay:
            e = reg["e"]
            affected = reg["affected"]
            col = QColor(255, 92, 92) if affected else QColor(90, 200, 255)
            col.setAlpha(230 if affected else 150)
            p.setPen(QPen(col, 1.8 if affected else 1.1))
            tl = self.image_to_widget(QPointF(e[0] - e[2], e[1] - e[3]))
            br = self.image_to_widget(QPointF(e[0] + e[2], e[1] + e[3]))
            rect = QRectF(tl, br)
            p.drawEllipse(rect)
            p.setFont(QFont("DejaVu Sans", 8, QFont.Bold if affected else QFont.Normal))
            p.drawText(QPointF(rect.left() + 2, rect.top() - 2), reg["key"])

        # подписи
        p.setPen(QColor(230, 235, 240))
        p.setFont(QFont("DejaVu Sans", 9))
        nz, ny, nx = self.vol.iso.shape
        total = {"z": nz, "y": ny, "x": nx}[self.axis]
        p.drawText(10, 20, self.title)
        pos_mm = self.index * self.mm()
        p.drawText(10, 36, f"Срез {self.index + 1} / {total}  ·  {pos_mm:.0f} мм")
        p.drawText(10, self.height() - 10,
                   f"W {self.win_w:.0f}  C {self.win_c:.0f}  |  {self.mm():.2f} мм/пикс")
        # ориентация
        p.setPen(QColor(150, 200, 255))
        if self.axis == "z":
            p.drawText(QRectF(r.left(), r.top() + 4, r.width(), 18), Qt.AlignHCenter, "A")
            p.drawText(QRectF(r.left(), r.bottom() - 22, r.width(), 18), Qt.AlignHCenter, "P")
            p.drawText(QRectF(r.left() + 4, r.top(), 20, r.height()), Qt.AlignVCenter, "R")
            p.drawText(QRectF(r.right() - 24, r.top(), 20, r.height()), Qt.AlignVCenter, "L")
        elif self.axis == "y":
            p.drawText(QRectF(r.left(), r.top() + 4, r.width(), 18), Qt.AlignHCenter, "S")
            p.drawText(QRectF(r.left(), r.bottom() - 22, r.width(), 18), Qt.AlignHCenter, "I")
            p.drawText(QRectF(r.left() + 4, r.top(), 20, r.height()), Qt.AlignVCenter, "R")
            p.drawText(QRectF(r.right() - 24, r.top(), 20, r.height()), Qt.AlignVCenter, "L")
        else:
            p.drawText(QRectF(r.left(), r.top() + 4, r.width(), 18), Qt.AlignHCenter, "S")
            p.drawText(QRectF(r.left(), r.bottom() - 22, r.width(), 18), Qt.AlignHCenter, "I")
            p.drawText(QRectF(r.left() + 4, r.top(), 20, r.height()), Qt.AlignVCenter, "A")
            p.drawText(QRectF(r.right() - 24, r.top(), 20, r.height()), Qt.AlignVCenter, "P")
        # масштабная линейка
        bar_mm = 50.0
        px = bar_mm / self.mm() / arr.shape[1] * r.width()
        if px < 30:
            bar_mm, px = 10.0, 10.0 / self.mm() / arr.shape[1] * r.width()
        y0 = r.bottom() - 18
        p.setPen(QPen(QColor(230, 235, 240), 2))
        p.drawLine(QPointF(r.right() - px - 12, y0), QPointF(r.right() - 12, y0))
        p.drawText(QPointF(r.right() - px - 12, y0 - 5), f"{bar_mm:.0f} мм")

    # ---------- мышь ----------
    def mousePressEvent(self, ev):
        if self.vol is None:
            return
        pos = ev.position()
        if self.mode in ("brush", "erase", "grow") and ev.button() == Qt.LeftButton and self.seg is not None:
            ip = self.widget_to_image(pos)
            if ip is not None:
                cur = self.current_mask()
                self._undo.append((self.layer, self.index, None if cur is None else cur.copy()))
                if len(self._undo) > 40:
                    self._undo.pop(0)
                self._painting = True
                self._paint(ip)
            return
        self._press = pos
        self._drag_origin = pos
        self._wl_start = (self.win_w, self.win_c)
        if ev.button() == Qt.MiddleButton or (ev.button() == Qt.LeftButton and self.mode == "pan"):
            self._drag_origin = pos
        if ev.button() == Qt.LeftButton and self.mode == "measure":
            ip = self.widget_to_image(pos)
            if ip:
                self._temp = (ip, ip)
            self.update()

    def mouseMoveEvent(self, ev):
        if self.vol is None:
            return
        pos = ev.position()
        ip = self.widget_to_image(pos)
        if ip is not None:
            self._last_mouse = ip
            x, y, z = self.voxel_at(ip)
            arr = self.array()
            hu = float(arr[int(ip.y()), int(ip.x())])
            self.cursorMoved.emit(x, y, z, hu)
        if self._painting and (ev.buttons() & Qt.LeftButton):
            if ip is not None:
                self._paint(ip)
            return
        if self._press is not None:
            if self.mode == "measure" and self._temp is not None and ip is not None:
                self._temp = (self._temp[0], ip)
            elif ev.buttons() & Qt.MiddleButton or (self.mode == "pan" and ev.buttons() & Qt.LeftButton):
                d = pos - self._drag_origin
                self.offset += d
                self._drag_origin = pos
            elif ev.buttons() & Qt.LeftButton and self.mode == "wl":
                d = pos - self._press
                w0, c0 = self._wl_start
                self.win_w = max(1.0, w0 + d.x() * 4)
                self.win_c = c0 + d.y() * 2
            self.update()

    def mouseReleaseEvent(self, ev):
        if self._painting:
            self._painting = False
            self.maskEdited.emit(self.layer)
            return
        if self.mode == "measure" and self._temp and self._press is not None:
            a, b = self._temp
            if math.hypot(b.x() - a.x(), b.y() - a.y()) >= 2:
                self.measurements.setdefault((self.axis, self.index), []).append((a, b))
            self._temp = None
            self.update()
        self._press = None
        self._drag_origin = None

    def mouseDoubleClickEvent(self, ev):
        if self.mode == "measure":
            self.measurements.pop((self.axis, self.index), None)
            self.update()

    def wheelEvent(self, ev):
        if self.vol is None:
            return
        if ev.modifiers() & Qt.ControlModifier:
            factor = 1.15 if ev.angleDelta().y() > 0 else 1 / 1.15
            self.zoom = min(12.0, max(0.2, self.zoom * factor))
        else:
            step = 1 if ev.angleDelta().y() > 0 else -1
            self.set_index(self.index + step)
        self.update()

    def set_index(self, i: int):
        nz, ny, nx = self.vol.iso.shape
        total = {"z": nz, "y": ny, "x": nx}[self.axis]
        self.index = max(0, min(total - 1, i))
        self.update()

    def undo_mask(self):
        if self._undo:
            layer, z, old = self._undo.pop()
            st = self.store(layer)
            if old is None:
                st.pop(z, None)
            else:
                st[z] = old
            self.update()
            self.maskEdited.emit(layer)

    def reset_view(self):
        self.zoom, self.offset = 1.0, QPointF(0, 0)
        self.update()


class AspectsTab(QWidget):
    """Шкала ASPECTS: разметка 10 зон, ручная и автоматическая оценка."""

    changed = Signal()
    levelRequested = Signal(str)

    def __init__(self):
        super().__init__()
        self.side = "right"
        self.level = GANGLIONIC
        self.state = {k: False for k in ORDER}
        self.deltas: dict[str, float] = {}
        self.conf: dict[str, str] = {}
        self.names = {k: NAMES[k] for k in ORDER}

        lay = QVBoxLayout(self)
        self.score_label = QLabel("ASPECTS: 10 / 10")
        f = QFont("DejaVu Sans", 16, QFont.Bold)
        self.score_label.setFont(f)
        self.score_label.setStyleSheet("color:#5ce1a0; padding:4px;")
        lay.addWidget(self.score_label)
        self.detail_label = QLabel("Изменений не отмечено")
        self.detail_label.setWordWrap(True)
        self.detail_label.setStyleSheet("color:#9aa6b2;")
        lay.addWidget(self.detail_label)

        from PySide6.QtWidgets import QComboBox, QButtonGroup
        self.side_combo = QComboBox()
        self.side_combo.addItem("Правое полушарие (слева на снимке)", "right")
        self.side_combo.addItem("Левое полушарие (справа на снимке)", "left")
        self.side_combo.currentIndexChanged.connect(self._side_changed)
        lay.addWidget(QLabel("Полушарие"))
        lay.addWidget(self.side_combo)

        row = QHBoxLayout()
        self.btn_gang = QPushButton("Ганглионарный")
        self.btn_supra = QPushButton("Надганглионарный")
        for b in (self.btn_gang, self.btn_supra):
            b.setCheckable(True)
        self.btn_gang.setChecked(True)
        grp = QButtonGroup(self)
        grp.setExclusive(True)
        grp.addButton(self.btn_gang)
        grp.addButton(self.btn_supra)
        self.btn_gang.clicked.connect(lambda: self._level_changed(GANGLIONIC))
        self.btn_supra.clicked.connect(lambda: self._level_changed(SUPRAGANGLIONIC))
        row.addWidget(self.btn_gang)
        row.addWidget(self.btn_supra)
        lay.addLayout(row)

        row2 = QHBoxLayout()
        self.btn_auto = QPushButton("Автоанализ среза")
        self.btn_auto.clicked.connect(self._auto_requested)
        self.btn_reset = QPushButton("Сброс")
        self.btn_reset.clicked.connect(self.reset)
        row2.addWidget(self.btn_auto)
        row2.addWidget(self.btn_reset)
        lay.addLayout(row2)

        self.table = QTableWidget(len(ORDER), 3)
        self.table.setHorizontalHeaderLabels(["Зона", "Δ HU", "Признак"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 205)
        self.table.setColumnWidth(1, 52)
        self.table.verticalHeader().setVisible(False)
        lay.addWidget(self.table, 1)

        self.auto_cb = QCheckBox("Подсказка по асимметрии плотности (справочно)")
        lay.addWidget(self.auto_cb)

        hint = QLabel("Балл = 10 − число зон с признаками ранней ишемии.\n"
                      "Автооценка сравнивает плотность зоны с зеркальной;\n"
                      "решение принимает врач.")
        hint.setStyleSheet("color:#7d8894; font-size:11px;")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        self.auto_cb.setChecked(True)
        self._build_table()
        self._refresh_score()

    # ---------- таблица ----------
    def _build_table(self):
        for r, k in enumerate(ORDER):
            item = QTableWidgetItem(self.names[k])
            item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            item.setCheckState(Qt.Unchecked)
            item.setData(Qt.UserRole, k)
            self.table.setItem(r, 0, item)
            self.table.setItem(r, 1, QTableWidgetItem("—"))
            self.table.setItem(r, 2, QTableWidgetItem("—"))
        self.table.itemChanged.connect(self._item_changed)

    def _item_changed(self, item):
        if item.column() != 0:
            return
        k = item.data(Qt.UserRole)
        self.state[k] = item.checkState() == Qt.Checked
        self._refresh_score()
        self.changed.emit()

    def _side_changed(self, idx):
        self.side = self.side_combo.itemData(idx)
        self.changed.emit()

    def _level_changed(self, level):
        self.level = level
        self.levelRequested.emit(level)

    def _auto_requested(self):
        self.auto_cb.setChecked(True)
        self.changed.emit()

    def set_results(self, results):
        self.table.blockSignals(True)
        for r in results:
            self.deltas[r.key] = r.delta
            self.conf[r.key] = r.confidence
            row = ORDER.index(r.key)
            self.state[r.key] = r.affected
            it = self.table.item(row, 0)
            if it:
                it.setCheckState(Qt.Checked if r.affected else Qt.Unchecked)
            d = self.table.item(row, 1)
            if d:
                d.setText("0" if abs(r.delta) < 0.5 else f"{r.delta:+.0f}")
                d.setForeground(QColor("#ff8b8b") if r.affected else QColor("#c8d2dc"))
            c = self.table.item(row, 2)
            if c:
                c.setText({"высокая": "выраженный", "умеренная": "сомнительный",
                           "нет": "не выявлен"}.get(r.confidence, r.confidence))
                c.setForeground(QColor("#ff8b8b") if r.affected
                                else (QColor("#ffd479") if r.confidence == "умеренная" else QColor("#8fd9b0")))
        self.table.blockSignals(False)
        self._refresh_score()
        self.changed.emit()

    def _refresh_score(self):
        lost = sum(1 for v in self.state.values() if v)
        sc = ctscoring.score(lost)
        self.score_label.setText(f"ASPECTS: {sc} / 10")
        color = "#5ce1a0" if sc >= 7 else ("#ffd479" if sc >= 5 else "#ff7b7b")
        self.score_label.setStyleSheet(f"color:{color}; padding:4px;")
        if lost == 0:
            self.detail_label.setText("Изменений не отмечено")
        else:
            names = ", ".join(k for k in ORDER if self.state[k])
            self.detail_label.setText(f"Затронуто зон: {lost} ({names})")

    def reset(self):
        self.table.blockSignals(True)
        self.state = {k: False for k in ORDER}
        self.deltas.clear()
        self.conf.clear()
        for r in range(len(ORDER)):
            self.table.item(r, 0).setCheckState(Qt.Unchecked)
            self.table.item(r, 1).setText("—")
            self.table.item(r, 2).setText("—")
        self.table.blockSignals(False)
        self._refresh_score()
        self.changed.emit()

    def summary(self) -> str:
        lost = sum(1 for v in self.state.values() if v)
        if lost == 0:
            return "ASPECTS 10/10 — признаков ранней ишемии не выявлено."
        zones = ", ".join(f"{k} ({self.deltas.get(k, 0):+.0f} HU)" if k in self.deltas else k
                          for k in ORDER if self.state[k])
        return (f"ASPECTS {ctscoring.score(lost)}/10 — изменения в зонах: {zones}. "
                f"Полушарие: {'правое' if self.side == 'right' else 'левое'}.")


class MetadataTab(QWidget):
    def __init__(self):
        super().__init__()
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Поле", "Значение"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 190)
        lay = QVBoxLayout(self)
        lay.addWidget(self.table)

    def fill(self, vol: Volume):
        i = vol.info
        rows = [
            ("Пациент", i.patient_name), ("ID пациента", i.patient_id),
            ("Дата рождения", i.birth_date), ("Пол", i.sex),
            ("Дата исследования", i.study_date), ("Модальность", i.modality),
            ("Описание исследования", i.study_desc), ("Описание серии", i.series_desc),
            ("Учреждение", i.institution), ("Аппарат", i.manufacturer),
            ("кВ", i.kvp), ("Срезов", str(i.slices)),
            ("Матрица", f"{i.cols} × {i.rows}"),
            ("Размер вокселя, мм", f"{vol.spacing[2]:.2f} × {vol.spacing[1]:.2f} × {vol.spacing[0]:.2f}"),
            ("Папка", i.path),
        ]
        self.table.setRowCount(len(rows))
        for r, (k, v) in enumerate(rows):
            self.table.setItem(r, 0, QTableWidgetItem(k))
            self.table.setItem(r, 1, QTableWidgetItem(str(v)))


class AnalysisTab(QWidget):
    def __init__(self):
        super().__init__()
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        self.canvas = FigureCanvasQTAgg(Figure(figsize=(4, 2.6), dpi=100))
        self.figure = self.canvas.figure
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Диапазон", "Доля объёма, %"])
        self.table.horizontalHeader().setStretchLastSection(True)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Распределение плотности (HU)"))
        lay.addWidget(self.canvas, 3)
        lay.addWidget(self.table, 2)

    def fill(self, vol: Volume):
        st = study_stats(vol)
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        d = vol.data.ravel()
        sample = d[:: max(1, d.size // 200000)]
        ax.hist(np.clip(sample, -1100, 1500), bins=120, color="#4aa3ff")
        ax.set_xlabel("HU", fontsize=8)
        ax.set_ylabel("воксели", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        self.figure.tight_layout()
        self.canvas.draw_idle()
        keys = list(st["tissue"].keys())
        self.table.setRowCount(len(keys))
        for r, k in enumerate(keys):
            self.table.setItem(r, 0, QTableWidgetItem(k))
            self.table.setItem(r, 1, QTableWidgetItem(f"{st['tissue'][k]:.1f}"))
        self.stats = st


class ReportTab(QWidget):
    def __init__(self, on_pdf, on_txt, on_rebuild=None):
        super().__init__()
        self.text = QTextEdit()
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        b0 = QPushButton("Сформировать")
        b1 = QPushButton("PDF")
        b2 = QPushButton("TXT")
        b0.clicked.connect(lambda: on_rebuild())
        b1.clicked.connect(on_pdf)
        b2.clicked.connect(on_txt)
        row.addWidget(b0)
        row.addWidget(b1)
        row.addWidget(b2)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addWidget(self.text)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CT Reader — просмотр и анализ КТ")
        self.resize(1400, 900)
        self.vol: Optional[Volume] = None
        self.aspects_used = False
        self.hem_used = False
        self.segs: dict = {}
        self.eff_segs: dict = {}
        self.findings: list = []
        self.finder = None

        self.axial = Panel("Аксиальная проекция", "z")
        self.coronal = Panel("Коронарная проекция", "y")
        self.sagittal = Panel("Сагиттальная проекция", "x")
        self.panels = [self.axial, self.coronal, self.sagittal]
        self.cursor = (0, 0, 0)

        split = QSplitter(Qt.Horizontal)
        side = QSplitter(Qt.Vertical)
        side.addWidget(self.coronal)
        side.addWidget(self.sagittal)
        split.addWidget(self.axial)
        split.addWidget(side)

        self.meta = MetadataTab()
        self.analysis = AnalysisTab()
        self.aspects = AspectsTab()
        self.hem = HematomaTab()
        self.lung = LungTab()
        self.eff = EffusionTab()
        self.report = ReportTab(self.export_pdf, self.export_txt, self.rebuild_report)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.aspects, "ASPECTS")
        self.tabs.addTab(self.hem, "Гематома")
        self.tabs.addTab(self.lung, "Очаги")
        self.tabs.addTab(self.eff, "Гидроторакс")
        self.tabs.addTab(self.analysis, "Анализ")
        self.tabs.addTab(self.report, "Заключение")
        self.tabs.addTab(self.meta, "DICOM")
        self.tabs.setMinimumWidth(440)
        split.addWidget(self.tabs)
        split.setSizes([620, 380, 460])
        self.setCentralWidget(split)

        self._build_toolbar()
        self.status = self.statusBar()
        self.hu_label = QLabel("HU: —")
        self.pos_label = QLabel("x —  y —  z —")
        self.status.addPermanentWidget(self.pos_label)
        self.status.addPermanentWidget(self.hu_label)
        self.status.showMessage("Откройте папку с DICOM-серией КТ")

        for p in self.panels:
            p.cursorMoved.connect(self.on_cursor)
            p.maskEdited.connect(self.on_mask_edited)

        self.aspects.changed.connect(self.refresh_aspects)
        self.aspects.levelRequested.connect(self.goto_level)
        self.hem.toolChanged.connect(self.set_seg_tool)
        self.hem.paramsChanged.connect(self.apply_seg_params)
        self.hem.undoRequested.connect(self.axial.undo_mask)
        self.hem.clearSliceRequested.connect(self.clear_slice_mask)
        self.hem.clearAllRequested.connect(self.clear_all_masks)
        self.hem.spreadRequested.connect(self.spread_mask)
        self.lung.runRequested.connect(self.start_lung_search)
        self.lung.findingSelected.connect(self.jump_to_finding)
        self.lung.overlayToggled.connect(lambda _: self.refresh_markers())
        self.eff.toolChanged.connect(lambda m: self.set_seg_tool(m, "eff"))
        self.eff.paramsChanged.connect(self.apply_seg_params)
        self.eff.undoRequested.connect(self.axial.undo_mask)
        self.eff.clearSliceRequested.connect(self.clear_eff_slice)
        self.eff.clearAllRequested.connect(self.clear_eff_all)
        self.eff.spreadRequested.connect(self.spread_eff)
        self.eff.autoRequested.connect(self.auto_effusion)

        self.cine = QTimer(self)
        self.cine.timeout.connect(self._cine_step)

    def _build_toolbar(self):
        tb = QToolBar("Основное")
        tb.setMovable(False)
        self.addToolBar(tb)

        a_open = QAction("Открыть папку", self)
        a_open.setShortcut(QKeySequence.Open)
        a_open.triggered.connect(self.open_folder)
        tb.addAction(a_open)

        a_files = QAction("Открыть файлы", self)
        a_files.triggered.connect(self.open_files)
        tb.addAction(a_files)
        tb.addSeparator()

        a_measure = QAction("Линейка", self)
        a_measure.setCheckable(True)
        a_measure.setShortcut("M")
        a_measure.triggered.connect(lambda: self.set_mode("measure" if a_measure.isChecked() else "wl", a_measure))
        tb.addAction(a_measure)
        self.a_measure = a_measure

        a_wl = QAction("Яркость/контраст", self)
        a_wl.setCheckable(True)
        a_wl.setChecked(True)
        a_wl.setShortcut("W")
        a_wl.triggered.connect(lambda: self.set_mode("wl", a_wl))
        tb.addAction(a_wl)
        self.a_wl = a_wl

        a_pan = QAction("Перемещение", self)
        a_pan.setCheckable(True)
        a_pan.setShortcut("H")
        a_pan.triggered.connect(lambda: self.set_mode("pan", a_pan))
        tb.addAction(a_pan)
        self.a_pan = a_pan
        tb.addSeparator()

        for name, (w, c) in PRESETS.items():
            act = QAction(name, self)
            act.triggered.connect(lambda checked=False, w=w, c=c: self.apply_preset(w, c))
            tb.addAction(act)

        tb.addSeparator()
        a_reset = QAction("Сброс вида", self)
        a_reset.setShortcut("R")
        a_reset.triggered.connect(self.reset_views)
        tb.addAction(a_reset)

        a_cine = QAction("Кино", self)
        a_cine.setCheckable(True)
        a_cine.setShortcut("Space")
        a_cine.triggered.connect(self.toggle_cine)
        tb.addAction(a_cine)
        self.a_cine = a_cine

        a_aspects = QAction("ASPECTS (мозг)", self)
        a_aspects.setShortcut("A")
        a_aspects.triggered.connect(self.activate_aspects)
        tb.addAction(a_aspects)

        a_shot = QAction("Снимок PNG", self)
        a_shot.triggered.connect(self.save_screenshot)
        tb.addAction(a_shot)

    # ---------- данные ----------
    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Папка с DICOM-серией")
        if d:
            files = [os.path.join(d, f) for f in os.listdir(d)]
            self.load(files)

    def open_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "DICOM-файлы", "", "DICOM (*.dcm *.DCM);;Все файлы (*)")
        if files:
            self.load(files)

    def load(self, files):
        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            vol = load_series(files)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Ошибка", f"Не удалось открыть серию:\n{e}")
            return
        QApplication.restoreOverrideCursor()
        self.vol = vol
        self.segs.clear()
        self.eff_segs.clear()
        self.hem_used = False
        self.findings = []
        self.lung.set_findings([])
        self.axial.markers = []
        self.cursor = (vol.iso.shape[2] // 2, vol.iso.shape[1] // 2, vol.iso.shape[0] // 2)
        for p in self.panels:
            p.set_volume(vol)
            p.set_segmentation(self.segs, self.eff_segs)
        self.apply_seg_params()
        self.apply_preset(400, 40)
        self.update_hem()
        self.update_eff()
        self.sync_panels(self.cursor)
        self.meta.fill(vol)
        self.analysis.fill(vol)
        self.report.text.setPlainText(self.build_report())
        self.status.showMessage(
            f"Загружено: {vol.info.slices} срезов, {vol.info.cols}×{vol.info.rows}, "
            f"воксель {vol.spacing[2]:.2f}×{vol.spacing[1]:.2f}×{vol.spacing[0]:.2f} мм")
        self.tabs.setCurrentWidget(self.analysis)
        self.aspects.reset()
        self.refresh_aspects()

    # ---------- взаимодействие ----------
    def on_cursor(self, x, y, z, hu):
        self.hu_label.setText(f"HU: {hu:.0f}")
        self.pos_label.setText(f"x {x}  y {y}  z {z}")
        if self.sender() is not self.axial:
            self.cursor = (x, y, z)
            self.sync_panels((x, y, z), source=self.sender())

    def sync_panels(self, vox, source=None):
        x, y, z = vox
        self.cursor = vox
        self.axial.index = z
        self.coronal.index = y
        self.sagittal.index = x
        for p in self.panels:
            if p is not source:
                p.update()
        if self.vol is not None:
            self.refresh_aspects()
            self.refresh_markers()

    def set_mode(self, mode, action):
        for p in self.panels:
            p.mode = mode
        for a in (self.a_measure, self.a_wl, self.a_pan):
            a.setChecked(a is action)

    def apply_preset(self, w, c):
        for p in self.panels:
            p.win_w, p.win_c = float(w), float(c)
            p.update()

    def reset_views(self):
        for p in self.panels:
            p.reset_view()
        if self.vol:
            self.sync_panels((self.vol.iso.shape[2] // 2, self.vol.iso.shape[1] // 2,
                              self.vol.iso.shape[0] // 2))

    def toggle_cine(self):
        if self.cine.isActive():
            self.cine.stop()
            self.a_cine.setChecked(False)
        elif self.vol:
            self.cine.start(70)
            self.a_cine.setChecked(True)

    def _cine_step(self):
        if not self.vol:
            return
        nz, ny, nx = self.vol.iso.shape
        self.axial.set_index((self.axial.index + 1) % nz)
        self.cursor = (self.cursor[0], self.cursor[1], self.axial.index)

    def save_screenshot(self):
        if not self.vol:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить снимок", "ct_view.png", "PNG (*.png)")
        if path:
            self.grab().save(path)

    # ---------- ASPECTS ----------
    def activate_aspects(self):
        self.aspects_used = True
        self.tabs.setCurrentWidget(self.aspects)
        self.goto_level(self.aspects.level)

    def goto_level(self, level):
        if self.vol is None:
            return
        gang, supra = ctscoring.suggested_level(self.vol)
        idx = gang if level == GANGLIONIC else supra
        self.aspects_used = True
        self.apply_preset(80, 40)
        self.sync_panels((self.cursor[0], self.cursor[1], idx))
        self.axial.index = idx
        self.run_auto()

    def run_auto(self):
        if self.vol is None or not self.aspects.auto_cb.isChecked():
            self.refresh_aspects()
            return
        hu = self.axial.array()
        if hu is None:
            return
        res = ctscoring.analyze(hu, self.aspects.level, self.aspects.side)
        if res:
            self.aspects.set_results(res)
        self.refresh_aspects()

    def refresh_aspects(self):
        if self.vol is None:
            return
        hu = self.axial.array()
        if hu is None:
            self.axial.overlay = []
            return
        els = ctscoring.ellipses(hu, self.aspects.level, self.aspects.side)
        self.axial.overlay = [
            {"key": k, "e": e, "affected": self.aspects.state.get(k, False)}
            for k, e in els.items()
        ]
        self.axial.update()

    def rebuild_report(self):
        self.report.text.setPlainText(self.build_report())

    # ---------- плевральный выпот (гидроторакс) ----------
    def eff_volume(self) -> float:
        if not self.vol:
            return 0.0
        vml = self.vol.spacing_iso ** 3 / 1000.0
        return sum(float(m.sum()) for m in self.eff_segs.values()) * vml

    def eff_max_thickness(self) -> float:
        """Максимальная толщина слоя жидкости (удвоенное расстояние до края маски)."""
        if not self.vol or not self.eff_segs:
            return 0.0
        s = self.vol.spacing_iso
        best = 0.0
        for m in self.eff_segs.values():
            if not m.any():
                continue
            dt = ndimage.distance_transform_edt(m).max() * s * 2.0
            best = max(best, float(dt))
        return best

    def update_eff(self):
        if not self.vol:
            return
        self.eff.show_stats(self.eff_segs, self.vol.spacing_iso ** 3 / 1000.0,
                            self.vol.spacing_iso ** 2, self.eff_max_thickness())
        self.axial.update()

    def eff_sides(self) -> tuple[float, float]:
        """Объём выпота справа и слева (в координатах снимка: слева = левое лёгкое)."""
        if not self.vol:
            return 0.0, 0.0
        vml = self.vol.spacing_iso ** 3 / 1000.0
        cx = self.vol.iso.shape[2] / 2.0
        left = right = 0.0
        for m in self.eff_segs.values():
            if not m.any():
                continue
            xs = np.where(m)[1]
            left += float((xs < cx).sum()) * vml
            right += float((xs >= cx).sum()) * vml
        return left, right

    def eff_changed(self):
        self.update_eff()
        if self.report.text.toPlainText().startswith("ПРОТОКОЛ"):
            self.rebuild_report()

    def clear_eff_slice(self):
        self.eff_segs.pop(self.axial.index, None)
        self.axial.update()
        self.eff_changed()

    def clear_eff_all(self):
        self.eff_segs.clear()
        for p in self.panels:
            p._undo = [u for u in p._undo if u[0] != "eff"]
            p.update()
        self.eff_changed()

    def spread_eff(self):
        """Продолжить выделение жидкости на соседние срезы по плотности."""
        if not self.vol or not self.eff_segs:
            return
        iso = self.vol.iso
        lo, hi = self.eff.lo.value(), self.eff.hi.value()
        nz = iso.shape[0]
        for direction in (-1, 1):
            z = self.axial.index
            prev = self.eff_segs.get(z)
            while prev is not None and prev.any():
                z += direction
                if z < 0 or z >= nz:
                    break
                pad = np.pad(prev, 1, constant_values=False)
                near = (pad[1:-1, 1:-1] | pad[:-2, 1:-1] | pad[2:, 1:-1] |
                        pad[1:-1, :-2] | pad[1:-1, 2:])
                cand = near & (iso[z] >= lo) & (iso[z] <= hi)
                if cand.sum() < 20:
                    break
                cur = self.eff_segs.get(z)
                self.eff_segs[z] = cand if cur is None else (cur | cand)
                prev = self.eff_segs[z]
        self.eff_changed()

    def auto_effusion(self):
        """Автоопределение свободной жидкости в плевральных полостях по всей серии."""
        if not self.vol:
            return
        iso = self.vol.iso
        s = self.vol.spacing_iso
        lo, hi = self.eff.lo.value(), self.eff.hi.value()
        inner_it = max(2, int(round(4.0 / s)))
        min_area = 150.0  # мм²
        px_area = s * s
        near_px = max(3, int(round(20.0 / s)))  # 20 мм от лёгкого
        found: dict = {}
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for z in range(iso.shape[0]):
                hu = iso[z]
                body = hu > -350
                if body.sum() < 800:
                    continue
                body = ndimage.binary_fill_holes(body)
                air = body & (hu < -400)
                lungs = ndimage.binary_fill_holes(air)
                if lungs.sum() < 200:
                    continue
                inner = ndimage.binary_erosion(body, iterations=inner_it, border_value=0)
                cand = inner & ~lungs & (hu >= lo) & (hu <= hi)
                if not cand.any():
                    continue
                lab, n = ndimage.label(cand)
                if n == 0:
                    continue
                near = ndimage.binary_dilation(lungs, iterations=near_px)
                keep = np.zeros_like(cand)
                for i, sl in enumerate(ndimage.find_objects(lab), start=1):
                    comp = lab[sl] == i
                    if comp.sum() * px_area < min_area:
                        continue
                    if not (near[sl] & comp).any():
                        continue
                    keep[sl] |= comp
                if keep.any():
                    found[z] = keep
        finally:
            QApplication.restoreOverrideCursor()
        self.eff_segs.clear()
        self.eff_segs.update(found)
        for p in self.panels:
            p.set_segmentation(self.segs, self.eff_segs)
            p.update()
        self.eff_changed()

    # ---------- заключение ----------
    # ---------- поиск очагов ----------
    def start_lung_search(self):
        if not self.vol or self.finder is not None:
            return
        self.lung.set_busy(True)
        self.status.showMessage("Идёт автоматический поиск очагов…")
        self.finder = Finder(self.vol)
        self.finder.progress.connect(self.lung.set_progress)
        self.finder.done.connect(self.on_findings)
        self.finder.failed.connect(self.on_findings_failed)
        self.finder.start()

    def on_findings(self, findings):
        self.finder = None
        self.lung.set_busy(False)
        self.findings = findings
        self.lung.set_findings(findings)
        self.refresh_markers()
        if findings:
            self.status.showMessage(f"Найдено образований: {len(findings)}")
        else:
            self.status.showMessage("Очаговых образований не найдено")
        if self.report.text.toPlainText().startswith("ПРОТОКОЛ"):
            self.rebuild_report()

    def on_findings_failed(self, msg):
        self.finder = None
        self.lung.set_busy(False)
        self.status.showMessage(f"Ошибка поиска: {msg}")

    def jump_to_finding(self, f):
        if not self.vol:
            return
        self.apply_preset(1500, -600)
        self.sync_panels((f.x, f.y, f.z))
        self.axial.index = f.z
        self.refresh_markers()
        self.axial.update()

    def refresh_markers(self):
        if not self.vol or not self.lung.show_cb.isChecked():
            self.axial.markers = []
        else:
            self.axial.markers = [
                {"x": f.x, "y": f.y, "r": max(4.0, f.radius_px), "label": str(f.n)}
                for f in self.findings if f.z == self.axial.index
            ]
        self.axial.update()

    # ---------- гематома ----------
    def apply_seg_params(self):
        params = self.hem.params() if self.sender() is not self.eff else self.eff.params()
        for p in self.panels:
            p.tool = dict(params)

    def set_seg_tool(self, mode, layer: str = "hem"):
        for p in self.panels:
            p.mode = mode
            p.layer = layer
        for a in (self.a_measure, self.a_wl, self.a_pan):
            a.setChecked(False)
        self.tabs.setCurrentWidget(self.hem if layer == "hem" else self.eff)

    def on_mask_edited(self, layer: str):
        if layer == "eff":
            self.eff_changed()
        else:
            self.seg_changed()

    def seg_changed(self):
        self.update_hem()
        if self.report.text.toPlainText().startswith("ПРОТОКОЛ"):
            self.rebuild_report()

    def hem_volume(self) -> float:
        if not self.vol:
            return 0.0
        vml = self.vol.spacing_iso ** 3 / 1000.0
        return sum(float(m.sum()) for m in self.segs.values()) * vml

    def update_hem(self):
        if not self.vol:
            return
        vml = self.vol.spacing_iso ** 3 / 1000.0
        area = self.vol.spacing_iso ** 2
        self.hem.show_stats(self.segs, vml, area)
        self.hem_used = self.hem_volume() > 0
        self.axial.update()

    def clear_slice_mask(self):
        self.segs.pop(self.axial.index, None)
        self.axial.update()
        self.seg_changed()

    def clear_all_masks(self):
        self.segs.clear()
        for p in self.panels:
            p._undo.clear()
            p.update()
        self.seg_changed()

    def spread_mask(self):
        if not self.vol or not self.segs:
            return
        s = self.vol.spacing_iso
        iso = self.vol.iso
        lo, hi = self.hem.lo.value(), self.hem.hi.value()
        nz = iso.shape[0]
        for direction in (-1, 1):
            z = self.axial.index
            prev = self.segs.get(z)
            while prev is not None and prev.any():
                z += direction
                if z < 0 or z >= nz:
                    break
                pad = np.pad(prev, 1, constant_values=False)
                near = (pad[1:-1, 1:-1] | pad[:-2, 1:-1] | pad[2:, 1:-1] |
                        pad[1:-1, :-2] | pad[1:-1, 2:])
                cand = near & (iso[z] >= lo) & (iso[z] <= hi)
                if cand.sum() < 20:
                    break
                cur = self.segs.get(z)
                self.segs[z] = cand if cur is None else (cur | cand)
                prev = self.segs[z]
        self.seg_changed()

    # ---------- заключение ----------
    def build_report(self) -> str:
        if not self.vol:
            return ""
        v = self.vol
        st = study_stats(v)
        meas = []
        for (axis, idx), items in self.axial.measurements.items():
            for a, b in items:
                meas.append(math.hypot(b.x() - a.x(), b.y() - a.y()) * v.spacing_iso)
        lines = [
            "ПРОТОКОЛ ОПИСАНИЯ КТ",
            "",
            f"Пациент: {v.info.patient_name}   Пол: {v.info.sex}   Дата рождения: {v.info.birth_date}",
            f"Исследование: {v.info.study_desc}   Дата: {v.info.study_date}",
            f"Серия: {v.info.series_desc}   Срезов: {v.info.slices}   Матрица: {v.info.cols}×{v.info.rows}",
        ]
        sections: list[tuple[str, list[str]]] = []
        sections.append(("Методика", [
            f"КТ-исследование, {v.info.modality}, напряжение {v.info.kvp} кВ.",
            f"Толщина среза {v.spacing[0]:.2f} мм, поле {v.spacing[2]:.2f}×{v.spacing[1]:.2f} мм.",
        ]))
        dens = [f"Объём области: {st['volume_ml']:.1f} мл. Средняя плотность: {st['mean_body']:.0f} HU "
                f"(σ {st['std_body']:.0f})."]
        for k, val in st["tissue"].items():
            dens.append(f"— {k}: {val:.1f} % объёма")
        sections.append(("Данные автоматического анализа плотности", dens))
        if meas:
            sections.append(("Измерения", [f"{i}. Линейный размер: {m:.1f} мм"
                                            for i, m in enumerate(meas, 1)]))
        if self.aspects_used:
            body = _wrap(self.aspects.summary(), 92)
            body += ["Автоматическая подсказка основана на асимметрии плотности зон;",
                     "окончательная оценка — за врачом-рентгенологом."]
            sections.append(("Шкала ASPECTS (КТ головного мозга)", body))
        vol_h = self.hem_volume()
        if vol_h > 0:
            zones = len([z for z, m in self.segs.items() if m.any()])
            body = [f"Объём гематомы: {vol_h:.1f} мл (по данным ручной/полуавтоматической",
                    f"сегментации на {zones} срезах).",
                    "Метод: пороговая сегментация с контролем оператором;",
                    "объём вычислен как число вокселей × объём вокселя."]
            sections.append(("Внутричерепная гематома", body))
        vol_e = self.eff_volume()
        if vol_e > 0:
            n_eff = len([z for z, m in self.eff_segs.items() if m.any()])
            body = [f"Объём выпота: {vol_e:.1f} мл (сумма площадей срезов × толщина среза).",
                    f"Максимальная толщина слоя жидкости: {self.eff_max_thickness():.0f} мм.",
                    f"Срезов с выпотом: {n_eff}.",
                    "Оценка ориентировочная, требуется визуальный контроль контуров."]
            sections.append(("Плевральный выпот (гидроторакс)", body))
        if self.findings:
            body = [f"Автоматический поиск: кандидатов — {len(self.findings)}."]
            for f in self.findings[:8]:
                body.append(f"№{f.n}: {f.diameter_mm:.1f} мм, {f.hu} HU, "
                            f"срез {f.z + 1}, вероятность {int(f.score * 100)} %.")
            body.append("Кандидаты требуют визуальной верификации врачом.")
            sections.append(("Очаговые образования лёгких (автопоиск)", body))

        auto: list[str] = []
        if vol_h > 0:
            auto.append(f"Внутричерепная гематома объёмом около {vol_h:.1f} мл "
                        f"({len([z for z, m in self.segs.items() if m.any()])} срезов).")
        if vol_e > 0:
            left, right = self.eff_sides()
            if left > 1 and right > 1:
                where = "двусторонний"
            elif left > right:
                where = "слева"
            else:
                where = "справа"
            auto.append(f"Свободная жидкость в плевральной полости ({where}): "
                        f"ориентировочный объём {vol_e:.1f} мл, максимальная толщина "
                        f"{self.eff_max_thickness():.0f} мм.")
            auto.append("Дифференцировать: гидроторакс, гемоторакс, хилоторакс, "
                        "эмпиема; при травме — исключить гемоторакс.")
        if self.findings:
            auto.append(f"Очаговые образования в лёгких: {len(self.findings)} кандидатов "
                        f"(макс. {max(f.diameter_mm for f in self.findings):.1f} мм).")
        if self.aspects_used:
            auto.append("Оценка ASPECTS приведена выше; при остром нарушении мозгового "
                        "кровообращения требуется сопоставление с клиникой и сроками.")
        if auto:
            auto.append("Все формулировки — предварительные, требуют подтверждения врачом.")
            wrapped: list[str] = []
            for row in auto:
                wrapped += _wrap(row, 86)
            sections.append(("Автоматические выводы (предварительно)", wrapped))

        for i, (title, body) in enumerate(sections, 1):
            lines += ["", f"{i}. {title}"]
            for row in body:
                lines.append("   " + row)

        n = len(sections) + 1
        lines += [
            "",
            f"{n}. Заключение",
            "   ____________________________________________________________________",
            "   ____________________________________________________________________",
            "",
            "Внимание: автоматические показатели носят справочный характер и не являются",
            "диагнозом. Интерпретация изображений выполняется врачом-рентгенологом.",
        ]
        return "\n".join(lines)

    def export_txt(self):
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить протокол", "protocol.txt", "Текст (*.txt)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.report.text.toPlainText())
            self.status.showMessage(f"Протокол сохранён: {path}")

    def export_pdf(self):
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить протокол", "protocol.pdf", "PDF (*.pdf)")
        if path:
            self.write_pdf(path)

    def write_pdf(self, path: str):
        if not path:
            return
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.figure import Figure
        text = self.report.text.toPlainText()
        with PdfPages(path) as pdf:
            fig = Figure(figsize=(8.27, 11.69))
            fig.text(0.08, 0.95, "", fontsize=10)
            y = 0.95
            for line in text.split("\n"):
                if y < 0.06:
                    pdf.savefig(fig)
                    fig = Figure(figsize=(8.27, 11.69))
                    y = 0.95
                head = line[:1].isdigit() and line[1:3] == ". "
                weight = "bold" if line.isupper() or head else "normal"
                fig.text(0.08, y, line, fontsize=9.5, family="DejaVu Sans", weight=weight)
                y -= 0.0195
            pdf.savefig(fig)
        self.status.showMessage(f"PDF сохранён: {path}")
