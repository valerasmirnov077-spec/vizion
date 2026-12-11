"""Ядро просмотрщика КТ: загрузка DICOM-серии, построение объёма, MPR, анализ плотностей."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pydicom


@dataclass
class StudyInfo:
    patient_name: str = "—"
    patient_id: str = "—"
    birth_date: str = "—"
    sex: str = "—"
    study_date: str = "—"
    modality: str = "CT"
    study_desc: str = "—"
    series_desc: str = "—"
    institution: str = "—"
    manufacturer: str = "—"
    kvp: str = "—"
    rows: int = 0
    cols: int = 0
    slices: int = 0
    spacing: tuple[float, float, float] = (0.0, 0.0, 0.0)  # dz, dy, dx, мм
    path: str = ""


@dataclass
class Volume:
    data: np.ndarray                     # (z, y, x), единицы HU
    spacing: tuple[float, float, float]  # (dz, dy, dx), мм
    info: StudyInfo
    files: list[str] = field(default_factory=list)
    iso: np.ndarray = field(default=None, repr=False)
    spacing_iso: float = 1.0

    def __post_init__(self):
        # пересэмплирование по z до изотропного вокселя (нужно для корректного MPR)
        dz, dy, dx = self.spacing
        vals = [v for v in (dz, dy, dx) if v > 0]
        self.spacing_iso = min(vals) if vals else 1.0
        nz = self.data.shape[0]
        if dz > 0 and abs(dz - self.spacing_iso) > 1e-6 and nz > 1:
            new_nz = max(2, int(round(nz * dz / self.spacing_iso)))
            idx = np.clip((np.arange(new_nz) * (nz - 1) / (new_nz - 1)).round().astype(int), 0, nz - 1)
            self.iso = np.ascontiguousarray(self.data[idx])
        else:
            self.iso = self.data

    @property
    def shape(self):
        return self.data.shape


def _get(ds, name, default="—"):
    v = getattr(ds, name, None)
    if v is None or str(v).strip() == "":
        return default
    return str(v).strip()


def _slice_position(ds) -> float:
    ipp = getattr(ds, "ImagePositionPatient", None)
    iop = getattr(ds, "ImageOrientationPatient", None)
    if ipp is not None and iop is not None:
        try:
            n = np.cross(np.array(iop[:3], float), np.array(iop[3:], float))
            return float(np.dot(np.array(ipp[:3], float), n))
        except Exception:
            pass
    return float(getattr(ds, "InstanceNumber", 0) or 0)


def load_series(paths: Iterable[str]) -> Volume:
    """Читает набор DICOM-файлов, собирает объём в HU и сортирует срезы."""
    slices = []
    for p in sorted(paths):
        try:
            ds = pydicom.dcmread(p, force=False)
        except Exception:
            continue
        if not hasattr(ds, "PixelData"):
            continue
        try:
            arr = ds.pixel_array
        except Exception:
            continue
        if arr.ndim != 2:
            continue
        slices.append((_slice_position(ds), p, ds, arr))

    if not slices:
        raise ValueError("В выбранной папке не найдено DICOM-изображений КТ.")

    # одна серия — по наиболее частому SeriesInstanceUID
    counts: dict[str, int] = {}
    for _, _, ds, _ in slices:
        counts[_get(ds, "SeriesInstanceUID", "")] = counts.get(_get(ds, "SeriesInstanceUID", ""), 0) + 1
    best = max(counts, key=counts.get)
    slices = [s for s in slices if _get(s[2], "SeriesInstanceUID", "") == best]
    slices.sort(key=lambda s: s[0])

    ds0 = slices[0][2]
    pixels = []
    for _, _, ds, arr in slices:
        slope = float(getattr(ds, "RescaleSlope", 1) or 1)
        inter = float(getattr(ds, "RescaleIntercept", 0) or 0)
        pixels.append(arr.astype(np.float32) * slope + inter)
    volume = np.stack(pixels, axis=0)

    ps = getattr(ds0, "PixelSpacing", [1.0, 1.0])
    dy, dx = float(ps[0]), float(ps[1])
    if len(slices) > 1:
        positions = np.array([s[0] for s in slices], float)
        dz = float(np.median(np.abs(np.diff(positions)))) or float(
            getattr(ds0, "SliceThickness", 1.0) or 1.0
        )
    else:
        dz = float(getattr(ds0, "SliceThickness", 1.0) or 1.0)

    info = StudyInfo(
        patient_name=_get(ds0, "PatientName"),
        patient_id=_get(ds0, "PatientID"),
        birth_date=_get(ds0, "PatientBirthDate"),
        sex=_get(ds0, "PatientSex"),
        study_date=_get(ds0, "StudyDate"),
        modality=_get(ds0, "Modality"),
        study_desc=_get(ds0, "StudyDescription"),
        series_desc=_get(ds0, "SeriesDescription"),
        institution=_get(ds0, "InstitutionName"),
        manufacturer=_get(ds0, "Manufacturer"),
        kvp=_get(ds0, "KVP"),
        rows=volume.shape[1],
        cols=volume.shape[2],
        slices=volume.shape[0],
        spacing=(dz, dy, dx),
        path=os.path.dirname(slices[0][1]),
    )
    return Volume(data=volume, spacing=(dz, dy, dx), info=info, files=[s[1] for s in slices])


def study_stats(vol: Volume) -> dict:
    """Плотностная статистика: доли тканей по шкале Хаунсфилда."""
    d = vol.data
    inside = d > -950          # внутри тела (исключаем воздух вокруг)
    body = d[inside] if inside.any() else d.ravel()
    tissue = {
        "воздух (< −950 HU)": float(np.mean(d < -950) * 100),
        "лёгкие (−950…−500 HU)": float(np.mean((d >= -950) & (d < -500)) * 100),
        "жир (−500…−100 HU)": float(np.mean((d >= -500) & (d < -100)) * 100),
        "мягкие ткани (−100…+100 HU)": float(np.mean((d >= -100) & (d < 100)) * 100),
        "плотные ткани (+100…+300 HU)": float(np.mean((d >= 100) & (d < 300)) * 100),
        "кость и контраст (> +300 HU)": float(np.mean(d >= 300) * 100),
    }
    return {
        "tissue": tissue,
        "min": float(d.min()), "max": float(d.max()),
        "mean_body": float(body.mean()), "std_body": float(body.std()),
        "voxels": int(d.size),
        "volume_ml": float(d.size * vol.spacing[0] * vol.spacing[1] * vol.spacing[2] / 1000.0),
    }
