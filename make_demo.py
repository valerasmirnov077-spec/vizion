"""Генерация синтетической КТ-серии (фантом) для проверки программы без реальных данных."""
from __future__ import annotations

import os
import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid


def build_volume(nx=256, ny=256, nz=80, dx=0.8, dy=0.8, dz=2.0, seed=7):
    rng = np.random.default_rng(seed)
    hu = np.full((nz, ny, nx), -1000.0, np.float32)
    yy, xx = np.mgrid[0:ny, 0:nx]
    cx, cy = nx / 2, ny / 2
    rx, ry = 100.0, 78.0  # в пикселях

    for z in range(nz):
        t = z / max(nz - 1, 1)
        # туловище: эллипс, слегка сужается к краям
        k = 1.0 - 0.18 * abs(t - 0.5) * 2
        m = ((xx - cx) / (rx * k)) ** 2 + ((yy - cy) / (ry * k)) ** 2 <= 1.0
        body = np.zeros_like(m)
        if m.any():
            d = np.sqrt(((xx - cx) / (rx * k)) ** 2 + ((yy - cy) / (ry * k)) ** 2)
            hu[z][m] = 42.0
            # подкожный жир: тонкий слой по краю
            hu[z][m & (d > 0.88)] = -95.0
        # лёгкие
        for sx in (-1, 1):
            lx = cx + sx * 0.42 * rx * k
            lm = (((xx - lx) / (0.30 * rx * k)) ** 2 + ((yy - cy + 6) / (0.42 * ry * k)) ** 2) <= 1.0
            hu[z][lm & m] = -830.0 + rng.normal(0, 25, size=(lm & m).sum())
        # позвоночник
        sp = ((xx - cx) / 13.0) ** 2 + ((yy - cy - 0.55 * ry * k) / 15.0) ** 2 <= 1.0
        hu[z][sp] = 720.0
        hu[z][((xx - cx) / 4.5) ** 2 + ((yy - cy - 0.55 * ry * k) / 5.0) ** 2 <= 1.0] = 180.0
        # ребра
        ribs = (np.abs(((xx - cx) / (rx * k)) ** 2 + ((yy - cy) / (ry * k)) ** 2 - 0.72) < 0.012)
        hu[z][ribs & m] = 480.0
        # плевральный выпот: задне-латеральные отделы
        if 0.50 < t < 0.82:
            fl = ((xx - (cx - 0.50 * rx * k)) / (0.34 * rx * k)) ** 2 + \
                 ((yy - (cy + 0.50 * ry * k)) / (0.20 * ry * k)) ** 2 <= 1.0
            hu[z][fl & m] = 8.0 + rng.normal(0, 4, size=(fl & m).sum())
        if 0.58 < t < 0.74:
            fr = ((xx - (cx + 0.50 * rx * k)) / (0.15 * rx * k)) ** 2 + \
                 ((yy - (cy + 0.55 * ry * k)) / (0.09 * ry * k)) ** 2 <= 1.0
            hu[z][fr & m] = 6.0 + rng.normal(0, 4, size=(fr & m).sum())

        # гиподенсная зона в печени
        liv = ((xx - (cx - 56)) / 22.0) ** 2 + ((yy - (cy - 52)) / 10.0) ** 2 <= 1.0
        hu[z][liv & m] = 62.0
        if 0.5 < t < 0.6:
            les = ((xx - (cx - 56)) / 9.0) ** 2 + ((yy - (cy - 52)) / 6.0) ** 2 <= 1.0
            hu[z][les & m] = 28.0
        # мягкие ткани брюшной полости
        hu[z][m & (hu[z] == 42.0)] += rng.normal(0, 9, size=(m & (hu[z] == 42.0)).sum())
    # сферические очаги (мягкотканные узлы) в паренхиме лёгких
    nodules = [
        (cx - 0.42 * rx, cy - 18, 44.0, 5.5, 52.0),   # 11 мм, левое лёгкое
        (cx + 0.40 * rx, cy + 12, 24.0, 3.2, 28.0),   # 6.4 мм, правое лёгкое
        (cx + 0.44 * rx, cy - 10, 128.0, 8.0, 40.0),  # 16 мм, правое лёгкое
    ]
    zz_mm = np.arange(nz) * dz
    for (nx_, ny_, z0, r_mm, val) in nodules:
        rad2 = r_mm ** 2 - (zz_mm - z0) ** 2
        for zi in np.where(rad2 > 0)[0]:
            r_px = np.sqrt(rad2[zi]) / dx
            m3 = ((xx - nx_) ** 2 + (yy - ny_) ** 2) <= r_px ** 2
            hu[zi][m3] = val + rng.normal(0, 6, size=int(m3.sum()))

    hu += rng.normal(0, 11, hu.shape).astype(np.float32)
    return hu


def write_series(hu, outdir, dx=0.8, dy=0.8, dz=2.0):
    os.makedirs(outdir, exist_ok=True)
    study_uid = generate_uid()
    series_uid = generate_uid()
    for z in range(hu.shape[0]):
        meta = Dataset()
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(f"{outdir}/slice_{z:03d}.dcm", {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.SpecificCharacterSet = "ISO_IR 192"
        ds.PatientName = "ТЕСТОВ^ФАНТОМ"
        ds.PatientID = "DEMO-0001"
        ds.PatientBirthDate = "19700101"
        ds.PatientSex = "O"
        ds.StudyDate = "20261210"
        ds.StudyTime = "120000"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.StudyID = "1"
        ds.SeriesNumber = 1
        ds.InstanceNumber = z + 1
        ds.Modality = "CT"
        ds.StudyDescription = "КТ головного мозга (демо)" if hu.shape[0] < 70 else "КТ грудной клетки (демо)"
        ds.SeriesDescription = "Axial 2.0 mm"
        ds.InstitutionName = "Demo Clinic"
        ds.Manufacturer = "Synthetic"
        ds.KVP = "120"
        ds.SliceThickness = dz
        ds.PixelSpacing = [dy, dx]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0, 0, -z * dz]
        ds.FrameOfReferenceUID = generate_uid()
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.RescaleIntercept = -1024
        ds.RescaleSlope = 1
        ds.Rows, ds.Columns = hu.shape[1], hu.shape[2]
        stored = np.clip(hu[z] + 1024, 0, 65535).astype(np.uint16)
        ds.PixelData = stored.tobytes()
        ds.is_little_endian = True
        ds.is_implicit_VR = False
        ds.save_as(f"{outdir}/slice_{z:03d}.dcm", write_like_original=False)


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "demo_ct"
    vol = build_volume()
    write_series(vol, out)
    print(f"Создано {vol.shape[0]} срезов в {out}")
