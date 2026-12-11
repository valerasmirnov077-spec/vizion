"""Вкладка «Гидроторакс»: выделение плеврального выпота и оценка объёма."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (QButtonGroup, QDoubleSpinBox, QGroupBox, QHBoxLayout,
                               QLabel, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)


class EffusionTab(QWidget):
    toolChanged = Signal(str)
    paramsChanged = Signal()
    undoRequested = Signal()
    clearSliceRequested = Signal()
    clearAllRequested = Signal()
    spreadRequested = Signal()
    autoRequested = Signal()

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)

        self.volume_label = QLabel("Объём: 0.0 мл")
        self.volume_label.setFont(QFont("DejaVu Sans", 15, QFont.Bold))
        self.volume_label.setStyleSheet("color:#63b3ff; padding:4px;")
        lay.addWidget(self.volume_label)

        self.thick_label = QLabel("Максимальная толщина: —")
        self.thick_label.setStyleSheet("color:#9aa6b2;")
        lay.addWidget(self.thick_label)

        self.detail = QLabel("Жидкость не выделена")
        self.detail.setWordWrap(True)
        self.detail.setStyleSheet("color:#9aa6b2;")
        lay.addWidget(self.detail)

        grp = QGroupBox("Инструмент")
        g = QVBoxLayout(grp)
        row = QHBoxLayout()
        self.b_grow = QPushButton("Рост из точки")
        self.b_brush = QPushButton("Кисть")
        self.b_erase = QPushButton("Ластик")
        for b in (self.b_grow, self.b_brush, self.b_erase):
            b.setCheckable(True)
        self.b_grow.setChecked(True)
        self.b_grow.setShortcut("G")
        self.b_brush.setShortcut("B")
        self.b_erase.setShortcut("E")
        grp_btns = QButtonGroup(self)
        grp_btns.setExclusive(True)
        for b in (self.b_grow, self.b_brush, self.b_erase):
            grp_btns.addButton(b)
            row.addWidget(b)
        g.addLayout(row)
        self.b_grow.clicked.connect(lambda: self.toolChanged.emit("grow"))
        self.b_brush.clicked.connect(lambda: self.toolChanged.emit("brush"))
        self.b_erase.clicked.connect(lambda: self.toolChanged.emit("erase"))

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Плотность жидкости, HU:"))
        self.lo = QDoubleSpinBox(); self.lo.setRange(-80, 40); self.lo.setValue(-20); self.lo.setSingleStep(5)
        self.hi = QDoubleSpinBox(); self.hi.setRange(-20, 80); self.hi.setValue(30); self.hi.setSingleStep(5)
        r2.addWidget(self.lo); r2.addWidget(QLabel("—")); r2.addWidget(self.hi)
        g.addLayout(r2)

        r3 = QHBoxLayout()
        r3.addWidget(QLabel("Диаметр кисти, мм:"))
        self.brush = QDoubleSpinBox(); self.brush.setRange(2, 60); self.brush.setValue(12)
        r3.addWidget(self.brush)
        g.addLayout(r3)
        lay.addWidget(grp)

        self.lo.valueChanged.connect(self.paramsChanged)
        self.hi.valueChanged.connect(self.paramsChanged)
        self.brush.valueChanged.connect(self.paramsChanged)

        self.b_auto = QPushButton("Автоопределение по серии")
        self.b_auto.clicked.connect(self.autoRequested)
        lay.addWidget(self.b_auto)

        row4 = QHBoxLayout()
        self.b_spread = QPushButton("Распространить")
        self.b_undo = QPushButton("Отменить")
        self.b_clear_slice = QPushButton("Срез")
        self.b_clear_all = QPushButton("Всё")
        self.b_spread.clicked.connect(self.spreadRequested)
        self.b_undo.clicked.connect(self.undoRequested)
        self.b_clear_slice.clicked.connect(self.clearSliceRequested)
        self.b_clear_all.clicked.connect(self.clearAllRequested)
        row4.addWidget(self.b_spread)
        row4.addWidget(self.b_undo)
        row4.addWidget(self.b_clear_slice)
        row4.addWidget(self.b_clear_all)
        lay.addLayout(row4)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Срез", "Площадь, мм²", "Объём, мл"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setColumnWidth(0, 80)
        lay.addWidget(self.table, 1)

        hint = QLabel("Жидкость в плевральной полости имеет плотность около\n"
                      "0–20 HU и располагается между лёгким и грудной стенкой.\n"
                      "Объём = сумма площадей срезов × толщина среза.\n"
                      "Оценка ориентировочная, контроль — врачом.")
        hint.setStyleSheet("color:#7d8894; font-size:11px;")
        hint.setWordWrap(True)
        lay.addWidget(hint)

    def params(self) -> dict:
        return {"brush_mm": self.brush.value(), "lo": self.lo.value(), "hi": self.hi.value()}

    def show_stats(self, seg: dict, voxel_ml: float, slice_area_mm2: float, max_mm: float):
        rows = []
        total = 0.0
        for z in sorted(seg):
            m = seg[z]
            n = int(m.sum())
            if n == 0:
                continue
            vol = n * voxel_ml
            total += vol
            rows.append((z, n * slice_area_mm2, vol))
        self.table.setRowCount(len(rows))
        for r, (z, area, vol) in enumerate(rows):
            self.table.setItem(r, 0, QTableWidgetItem(str(z + 1)))
            it = QTableWidgetItem(f"{area:.0f}")
            it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(r, 1, it)
            it2 = QTableWidgetItem(f"{vol:.2f}")
            it2.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(r, 2, it2)
        self.volume_label.setText(f"Объём: {total:.1f} мл")
        self.thick_label.setText(f"Максимальная толщина: {max_mm:.0f} мм" if max_mm > 0
                                 else "Максимальная толщина: —")
        if total > 0:
            self.detail.setText(f"Срезов с жидкостью: {len(rows)}")
        else:
            self.detail.setText("Жидкость не выделена")
