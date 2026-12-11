"""Синтетическая КТ головного мозга с очагом ишемии в бассейне правой СМА (для проверки ASPECTS)."""
from __future__ import annotations

import numpy as np

from make_demo import write_series

NX = NY = 256
NZ = 60
DX = DY = 0.8
DZ = 2.0


def ellipse(xx, yy, cx, cy, rx, ry):
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2


def build_brain(seed=11):
    rng = np.random.default_rng(seed)
    hu = np.full((NZ, NY, NX), -1000.0, np.float32)
    yy, xx = np.mgrid[0:NY, 0:NX]
    cx, cy = NX / 2.0, NY / 2.0

    for z in range(NZ):
        t = z / (NZ - 1)  # 0 — верхушка, 1 — основание
        s = min(1.0, 3.6 * t, 3.6 * (1 - t * 0.75))
        if s <= 0:
            continue
        # мягкие ткани головы и кости черепа
        scalp = ellipse(xx, yy, cx, cy, 102 * s, 116 * s) <= 1
        hu[z][scalp] = 55.0
        bone = (ellipse(xx, yy, cx, cy, 96 * s, 110 * s) <= 1) & (
            ellipse(xx, yy, cx, cy, 90 * s, 104 * s) > 1)
        hu[z][bone] = 950.0
        # вещество мозга
        brain = ellipse(xx, yy, cx, cy, 89 * s, 103 * s) <= 1
        hu[z][brain] = 36.0
        r = np.sqrt(ellipse(xx, yy, cx, cy, 89 * s, 103 * s))
        hu[z][brain & (r > 0.62)] = 40.0          # кора
        hu[z][brain & (r < 0.42)] = 30.0          # белое вещество

        # серп большого мозга
        falx = brain & (np.abs(xx - cx) < 1.2) & (np.abs(yy - cy) < 85 * s)
        hu[z][falx] = 58.0

        # боковые желудочки
        if 0.38 < t < 0.60:
            for sx in (-1, 1):
                v = ellipse(xx, yy, cx + sx * 11, cy - 6, 7, 22) <= 1
                hu[z][v & brain] = 9.0

        # базальные ядра
        if 0.48 < t < 0.66:
            for sx in (-1, 1):
                caud = ellipse(xx, yy, cx + sx * 17, cy - 14, 7, 9) <= 1
                lent = ellipse(xx, yy, cx + sx * 33, cy - 2, 10, 12) <= 1
                hu[z][(caud | lent) & brain] = 42.0
                caps = (np.abs(xx - (cx + sx * 25)) < 3) & (np.abs(yy - cy) < 16)
                hu[z][caps & brain] = 27.0

        # очаг ишемии: правая гемисфера (слева на снимке), бассейн M2 + островковая лента
        if 0.42 < t < 0.72:
            core = ellipse(xx, yy, cx - 62, cy - 2, 24, 20) <= 1
            hu[z][core & brain] = 30.5
            ins = (np.abs(ellipse(xx, yy, cx - 82, cy - 2, 9, 30) - 1) < 0.30) & brain
            hu[z][ins] = 29.5
            # сглаживание края очага
            edge = (ellipse(xx, yy, cx - 62, cy - 2, 29, 25) <= 1) & ~core & brain
            hu[z][edge] = 35.0

        # острая гематома в области левых базальных ядер (справа на снимке)
        if 0.40 < t < 0.66:
            hem = ellipse(xx, yy, cx + 38, cy - 6, 16, 21) <= 1
            hu[z][hem & brain] = 72.0
            het = (ellipse(xx, yy, cx + 38, cy - 6, 8, 11) <= 1) & hem
            hu[z][het & brain] = 66.0
            edema = ((ellipse(xx, yy, cx + 38, cy - 6, 22, 27) <= 1) & ~hem & brain)
            hu[z][edema] = 32.0

    hu += rng.normal(0, 4.5, hu.shape).astype(np.float32)
    return hu


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "demo_brain"
    vol = build_brain()
    write_series(vol, out, dx=DX, dy=DY, dz=DZ)
    print(f"Создано {vol.shape[0]} срезов в {out}")
