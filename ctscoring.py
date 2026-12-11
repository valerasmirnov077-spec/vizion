"""ASPECTS: топография зон, автоматическая оценка асимметрии плотности, подсчёт балла.

ASPECTS (Alberta Stroke Program Early CT Score) — 10 баллов для одного полушария:
C, L, IC, I, M1, M2, M3 (ганглионарный уровень) + M4, M5, M6 (надганглионарный).
Каждая зона с признаками ранних ишемических изменений вычитает 1 балл.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GANGLIONIC = "Ганглионарный"
SUPRAGANGLIONIC = "Надганглионарный"

# Нормализованные координаты: dx, dy — центр в долях полуширины/полувысоты мозга,
# rx, ry — радиусы в тех же единицах. Задано для правого полушария (изображение слева).
SPECS_GANGLIONIC = {
    "C":  (0.16, -0.30, 0.10, 0.10),
    "L":  (0.38, -0.05, 0.15, 0.13),
    "IC": (0.24, -0.05, 0.055, 0.12),
    "I":  (0.55, -0.02, 0.09, 0.24),
    "M1": (0.42, -0.58, 0.15, 0.11),
    "M2": (0.75, -0.05, 0.12, 0.13),
    "M3": (0.55, 0.45, 0.13, 0.12),
}
SPECS_SUPRA = {
    "M4": (0.30, -0.58, 0.15, 0.12),
    "M5": (0.72, -0.05, 0.14, 0.14),
    "M6": (0.55, 0.42, 0.14, 0.13),
}

NAMES = {
    "C": "C — головка хвостатого ядра",
    "L": "L — чечевицеобразное ядро",
    "IC": "IC — внутренняя капсула",
    "I": "I — островковая доля (лента)",
    "M1": "M1 — передняя часть базальной зоны СМА",
    "M2": "M2 — латеральная часть базальной зоны СМА",
    "M3": "M3 — задняя часть базальной зоны СМА",
    "M4": "M4 — передняя верхняя зона СМА",
    "M5": "M5 — латеральная верхняя зона СМА",
    "M6": "M6 — задняя верхняя зона СМА",
}


ORDER = ["C", "L", "IC", "I", "M1", "M2", "M3", "M4", "M5", "M6"]


@dataclass
class RegionResult:
    key: str
    name: str
    hu_ipsi: float
    hu_contra: float
    delta: float
    affected: bool
    confidence: str


def _erode(mask: np.ndarray, iterations: int = 4) -> np.ndarray:
    for _ in range(iterations):
        p = np.pad(mask, 1, constant_values=False)
        mask = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return mask


def brain_bbox(hu: np.ndarray):
    """Границы мозга на аксиальном срезе: (x0, x1, y0, y1), или None.
    Ограничиваемся паренхимой (18…50 HU) и убираем кожу/кости эрозией."""
    mask = _erode((hu > 18) & (hu < 50), 4)
    rows = mask.sum(axis=1)
    cols = mask.sum(axis=0)
    if rows.max() < 20:
        return None
    thr_r = max(5, rows.max() * 0.12)
    thr_c = max(5, cols.max() * 0.12)
    ys = np.where(rows > thr_r)[0]
    xs = np.where(cols > thr_c)[0]
    if len(xs) < 10 or len(ys) < 10:
        return None
    return int(xs[0]), int(xs[-1]), int(ys[0]), int(ys[-1])


def ellipses(hu: np.ndarray, level: str, side: str) -> dict[str, tuple[float, float, float, float]]:
    bb = brain_bbox(hu)
    if bb is None:
        return {}
    x0, x1, y0, y1 = bb
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hw, hh = (x1 - x0) / 2.0, (y1 - y0) / 2.0
    specs = SPECS_GANGLIONIC if level == GANGLIONIC else SPECS_SUPRA
    out = {}
    sign = -1 if side == "right" else 1  # right hemisphere = левая половина изображения
    for k, (dx, dy, rx, ry) in specs.items():
        out[k] = (cx + sign * dx * hw, cy + dy * hh, rx * hw, ry * hh)
    return out


def _ellipse_mask(shape, e, scale=1.0):
    y0 = max(0, int(e[1] - e[3] * scale)); y1 = min(shape[0], int(e[1] + e[3] * scale) + 1)
    x0 = max(0, int(e[0] - e[2] * scale)); x1 = min(shape[1], int(e[0] + e[2] * scale) + 1)
    if y1 <= y0 or x1 <= x0:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = ((xx - e[0]) / max(e[2], 1e-6)) ** 2 + ((yy - e[1]) / max(e[3], 1e-6)) ** 2 <= scale ** 2
    return (slice(y0, y1), slice(x0, x1)), m


def _mean(hu, e, brain):
    r = _ellipse_mask(hu.shape, e)
    if r is None:
        return float("nan"), 0
    sl, m = r
    vals = hu[sl][m & brain[sl]]
    if vals.size < 25:
        return float("nan"), int(vals.size)
    return float(np.mean(vals)), int(vals.size)


def analyze(hu: np.ndarray, level: str, side: str, threshold: float = 5.0) -> list[RegionResult]:
    """Сравнение плотности зоны с контралатеральной (зеркальной) зоной."""
    brain = _erode((hu > 18) & (hu < 50), 2)
    els = ellipses(hu, level, side)
    if not els:
        return []
    bb = brain_bbox(hu)
    cx = (bb[0] + bb[1]) / 2.0 if bb else hu.shape[1] / 2
    res = []
    for k, e in els.items():
        mirror = (2 * cx - e[0], e[1], e[2], e[3])
        hi, n1 = _mean(hu, e, brain)
        hc, n2 = _mean(hu, mirror, brain)
        if np.isnan(hi) or np.isnan(hc):
            continue
        d = hc - hi  # ишемия: зона «темнее» контралатеральной
        conf = "высокая" if d >= 10 else ("умеренная" if d >= threshold else "нет")
        res.append(RegionResult(k, NAMES[k], hi, hc, d, d >= threshold, conf))
    return res


def suggested_level(vol) -> tuple[int, int]:
    """Ориентировочные номера срезов для ганглионарного и надганглионарного уровней."""
    iso = vol.iso
    areas = np.array([int(((s > 8) & (s < 95)).sum()) for s in iso])
    if areas.max() <= 0:
        n = iso.shape[0]
        return n // 2, max(0, n // 3)
    brain = np.where(areas > areas.max() * 0.35)[0]
    z0, z1 = int(brain[0]), int(brain[-1])
    span = max(1, z1 - z0)
    gang = int(z0 + span * 0.55)
    supra = int(z0 + span * 0.30)
    return gang, supra


def score(checked: int) -> int:
    return max(0, 10 - int(checked))
