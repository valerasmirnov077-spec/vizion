"""Вкладка автоматического поиска очагов в лёгких."""
from __future__ import annotations

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QProgressBar,
                               QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from . import lungai


class Finder(QThread):
    progress = Signal(int)
    done = Signal(list)
    failed = Signal(str)

    def __init__(self, vol):
        super().__init__()
        self.vol = vol

    def run(self):
        try:
            res = lungai.analyze(self.vol, progress=lambda p: self.progress.emit(p))
            self.done.emit(res)
        except Exception as e:  # pragma: no cover
            self.failed.emit(str(e))


class LungTab(QWidget):
    runRequested = Signal()
    findingSelected = Signal(object)
    overlayToggled = Signal(bool)

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        self.title = QLabel("Очаги в лёгких: не выполнялось")
        self.title.setFont(QFont("DejaVu Sans", 12, QFont.Bold))
        lay.addWidget(self.title)

        self.run_btn = QPushButton("Найти очаги")
        self.run_btn.clicked.connect(self.runRequested)
        lay.addWidget(self.run_btn)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        lay.addWidget(self.bar)

        self.show_cb = QCheckBox("Показывать найденное на снимке")
        self.show_cb.setChecked(True)
        self.show_cb.toggled.connect(self.overlayToggled)
        lay.addWidget(self.show_cb)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["№", "Ø, мм", "HU", "Срез", "Вер."])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setColumnWidth(0, 32)
        self.table.setColumnWidth(1, 58)
        self.table.setColumnWidth(2, 48)
        self.table.setColumnWidth(3, 52)
        self.table.cellClicked.connect(self._row_clicked)
        lay.addWidget(self.table, 1)

        hint = QLabel("Поиск основан на сегментации воздушной паренхимы и анализе\n"
                      "мягкотканных включений: размер, форма, плотность,\n"
                      "изолированность от плевры и сосудов.\n"
                      "Кандидаты ранжированы по вероятности; результат требует\n"
                      "проверки врачом и не является заключением.")
        hint.setStyleSheet("color:#7d8894; font-size:11px;")
        hint.setWordWrap(True)
        lay.addWidget(hint)

    def set_busy(self, busy: bool):
        self.run_btn.setEnabled(not busy)
        self.run_btn.setText("Поиск…" if busy else "Найти очаги")
        if busy:
            self.bar.setValue(0)

    def set_progress(self, p: int):
        self.bar.setValue(p)

    def set_findings(self, findings):
        self.findings = findings
        self.table.setRowCount(len(findings))
        for r, f in enumerate(findings):
            self.table.setItem(r, 0, QTableWidgetItem(str(f.n)))
            self.table.setItem(r, 1, QTableWidgetItem(f"{f.diameter_mm:.1f}"))
            self.table.setItem(r, 2, QTableWidgetItem(str(f.hu)))
            self.table.setItem(r, 3, QTableWidgetItem(str(f.z + 1)))
            it = QTableWidgetItem(f"{int(f.score * 100)} %")
            it.setForeground(QColor("#ffd479") if f.score >= 0.7 else QColor("#8fd9b0"))
            self.table.setItem(r, 4, it)
        if findings:
            self.title.setText(f"Найдено образований: {len(findings)}")
            self.bar.setValue(100)
        else:
            self.title.setText("Очаговых образований не найдено")

    def _row_clicked(self, row, col):
        if 0 <= row < len(getattr(self, "findings", [])):
            self.findingSelected.emit(self.findings[row])
