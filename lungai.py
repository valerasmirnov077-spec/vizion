"""Автоматический поиск очаговых образований в лёгких на КТ.

Классический (не нейросетевой) конвейер:
1) сегментация тела и воздушных зон лёгких;
2) выделение мягкотканных включений внутри лёгких;
3) отбор кандидатов по объёму, форме и удалённости от границы лёгкого
   (сосуды прикреплены к средостению и стенке, очаги — изолированы);
4) оценка «вероятности очага» по размеру, сферичности и плотности.

Результат носит справочный характер и требует врачебной верификации.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class Finding:
    n: int
    x: int
    y: int
    z: int
    diameter_mm: float
    volume_mm3: float
    hu: float
    score: float
    radius_px: float


def analyze(vol, min_mm: float = 3.0, max_mm: float = 30.0,
            hu_min: float = -350.0, hu_max: float = 120.0,
            progress=None) -> list[Finding]:
    data = vol.iso
    s = vol.spacing_iso
    nz = data.shape[0]

    lung_region = np.zeros(data.shape, bool)
    for z in range(nz):
        sl = data[z]
        body = sl > -350
        if body.sum() < 500:
            continue
        body = ndimage.binary_fill_holes(body)
        air = body & (sl < -400)
        if air.sum() < 100:
            continue
        lung_region[z] = ndimage.binary_fill_holes(air) & body
        if progress and z % 10 == 0:
            progress(int(100 * z / nz * 0.5))

    air = lung_region & (data < -400)
    solid = lung_region & ~air & (data > hu_min) & (data < hu_max)
    if progress:
        progress(60)

    lab, n = ndimage.label(solid)
    if n == 0:
        return []
    sizes = ndimage.sum(solid, lab, range(1, n + 1))
    objs = ndimage.find_objects(lab)

    # граница лёгких: включения, касающиеся её, — сосуды/плевральные наложения
    border = lung_region & ~ndimage.binary_erosion(lung_region, iterations=2,
                                                   border_value=0)

    out: list[Finding] = []
    for i, sl in enumerate(objs, 1):
        if sl is None:
            continue
        vol_mm3 = float(sizes[i - 1]) * s ** 3
        d_mm = 2.0 * (3.0 * vol_mm3 / (4.0 * np.pi)) ** (1.0 / 3.0)
        if not (min_mm <= d_mm <= max_mm):
            continue
        comp = lab[sl] == i
        if (comp & border[sl]).any():
            continue
        dz, dy, dx = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start, sl[2].stop - sl[2].start
        if min(dz, dy, dx) == 0:
            continue
        aspect = max(dz, dy, dx) / max(1, min(dz, dy, dx))
        if aspect > 2.6:
            continue
        fill = vol_mm3 / (dz * dy * dx * s ** 3)
        if fill < 0.30:
            continue
        hu = float(data[sl][comp].mean())
        cz, cy, cx = ndimage.center_of_mass(comp)
        cz += sl[0].start; cy += sl[1].start; cx += sl[2].start
        # оценка вероятности: размер + сферичность + мягкотканная плотность
        size_score = np.clip((d_mm - 3) / 9.0, 0, 1) * 0.45 + 0.15
        shape_score = np.clip((2.6 - aspect) / 1.6, 0, 1) * 0.25
        dens_score = 0.25 if -100 <= hu <= 80 else 0.10
        score = float(min(0.99, size_score + shape_score + dens_score))
        out.append(Finding(len(out) + 1, int(cx), int(cy), int(cz),
                           round(d_mm, 1), round(vol_mm3, 0), round(hu),
                           round(score, 2), d_mm / 2 / s))
    out.sort(key=lambda f: -f.score)
    for k, f in enumerate(out, 1):
        f.n = k
    if progress:
        progress(100)
    return out
