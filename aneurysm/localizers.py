"""Localizer parsing and placement.

dataset_localizers.csv stores one row per point with SOPInstanceUID and a
`coordinates` string. v1 expected a list of (x, y) pairs; the CSV may instead
store a dict such as "{'x': 258.4, 'y': 261.4}" (and, for multi-frame files, a
frame key). `parse_coordinates` accepts every form and raises on anything it
does not understand, so a format surprise fails loudly instead of silently
producing zero targets.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .dicom_io import Frame
from .geometry import patient_to_voxel, pixel_to_patient

FRAME_KEYS = ("f", "frame", "frame_index", "FrameNumber")


@dataclass
class LocPoint:
    x: float                     # column, original pixels
    y: float                     # row, original pixels
    frame: Optional[int] = None  # 0-based frame index for multi-frame files (None if not given)


class CoordinateFormatError(ValueError):
    pass


def _point_from(obj) -> LocPoint:
    if isinstance(obj, dict):
        keys = {str(k).lower(): v for k, v in obj.items()}
        if "x" not in keys or "y" not in keys:
            raise CoordinateFormatError(f"dict without x/y: {obj!r}")
        frame = None
        for k in FRAME_KEYS:
            if k.lower() in keys and keys[k.lower()] is not None:
                frame = int(keys[k.lower()])
                break
        return LocPoint(float(keys["x"]), float(keys["y"]), frame)
    if isinstance(obj, (list, tuple)) and len(obj) in (2, 3) and all(
            isinstance(v, (int, float, np.integer, np.floating)) for v in obj):
        return LocPoint(float(obj[0]), float(obj[1]), int(obj[2]) if len(obj) == 3 else None)
    raise CoordinateFormatError(f"unrecognised point: {obj!r}")


def parse_coordinates(value) -> List[LocPoint]:
    """Parse one `coordinates` cell into points. Empty -> []. Unknown format -> CoordinateFormatError."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    obj = value
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        try:
            obj = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as e:
                raise CoordinateFormatError(f"cannot parse {value!r}") from e
    if isinstance(obj, dict):
        return [_point_from(obj)]
    if isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            return []
        # A single bare pair like (x, y)
        if all(isinstance(v, (int, float)) for v in obj):
            return [_point_from(obj)]
        return [_point_from(o) for o in obj]
    raise CoordinateFormatError(f"unrecognised coordinates: {value!r}")


@dataclass
class LocalizerRecord:
    series_uid: str
    sop_uid: str
    point: LocPoint
    location: str = ""           # label column name, e.g. "Left Middle Cerebral Artery"


def load_localizers(df: pd.DataFrame) -> Tuple[Dict[str, List[LocalizerRecord]], Dict[str, int]]:
    """Parse dataset_localizers.csv. Returns {series_uid: [records]} and parse statistics.

    The statistics make the v1 failure mode visible: `rows` should equal `points`.
    """
    out: Dict[str, List[LocalizerRecord]] = {}
    stats = {"rows": len(df), "points": 0, "rows_failed": 0, "rows_empty": 0, "series": 0}
    for row in df.itertuples(index=False):
        try:
            pts = parse_coordinates(getattr(row, "coordinates"))
        except CoordinateFormatError:
            stats["rows_failed"] += 1
            continue
        if not pts:
            stats["rows_empty"] += 1
        for p in pts:
            out.setdefault(row.SeriesInstanceUID, []).append(
                LocalizerRecord(row.SeriesInstanceUID, row.SOPInstanceUID, p,
                                getattr(row, "location", "")))
            stats["points"] += 1
    stats["series"] = len(out)
    return out, stats


def localizer_to_lps(rec: LocalizerRecord, frame_map: Dict[Tuple[str, int], Frame]) -> np.ndarray:
    """Map a localizer through the geometry of the exact frame it was drawn on."""
    frame_idx = rec.point.frame if rec.point.frame is not None else 0     # 'f' is 0-indexed (release README)
    key = (rec.sop_uid, frame_idx)
    if key not in frame_map:
        raise KeyError(f"no frame {key} in series {rec.series_uid}")
    f = frame_map[key]
    return pixel_to_patient(rec.point.x, rec.point.y, f.ipp, f.iop, f.pixel_spacing)


def points_to_voxels(points_lps: np.ndarray, affine: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_lps, float).reshape(-1, 3)
    return np.array([patient_to_voxel(p, affine) for p in pts]).reshape(-1, 3)


def gaussian_heatmap(
    points_ijk: np.ndarray,
    shape_kji: Tuple[int, int, int],
    spacing_ijk: Sequence[float],
    sigma_mm: float = 2.0,
    dtype=np.float32,
) -> np.ndarray:
    """3D Gaussian heatmap (max over points), sigma in millimetres, peak 1 at each point."""
    hm = np.zeros(shape_kji, dtype=np.float32)
    if len(points_ijk) == 0:
        return hm.astype(dtype)
    K, J, I = shape_kji
    si, sj, sk = (float(s) for s in spacing_ijk)
    rad = 3.0 * sigma_mm
    for i, j, k in np.asarray(points_ijk, float).reshape(-1, 3):
        i0, i1 = int(max(0, np.floor(i - rad / si))), int(min(I, np.ceil(i + rad / si) + 1))
        j0, j1 = int(max(0, np.floor(j - rad / sj))), int(min(J, np.ceil(j + rad / sj) + 1))
        k0, k1 = int(max(0, np.floor(k - rad / sk))), int(min(K, np.ceil(k + rad / sk) + 1))
        if i0 >= i1 or j0 >= j1 or k0 >= k1:
            continue
        gk = np.exp(-(((np.arange(k0, k1) - k) * sk) ** 2) / (2 * sigma_mm ** 2))
        gj = np.exp(-(((np.arange(j0, j1) - j) * sj) ** 2) / (2 * sigma_mm ** 2))
        gi = np.exp(-(((np.arange(i0, i1) - i) * si) ** 2) / (2 * sigma_mm ** 2))
        g = gk[:, None, None] * gj[None, :, None] * gi[None, None, :]
        np.maximum(hm[k0:k1, j0:j1, i0:i1], g, out=hm[k0:k1, j0:j1, i0:i1])
    return hm.astype(dtype)


def heatmap_planes(
    points_ijk: np.ndarray,
    k_positions: Sequence[float],
    hw: Tuple[int, int],
    spacing_ijk: Sequence[float],
    sigma_mm: float = 2.0,
) -> np.ndarray:
    """2D slices of the 3D Gaussian at the given slice positions, on an (h, w) grid.

    points_ijk and spacing_ijk must already be expressed on that (h, w) grid
    (e.g. divided by 4 for quarter resolution, with spacing multiplied by 4).
    """
    h, w = hw
    out = np.zeros((len(k_positions), h, w), dtype=np.float32)
    if len(points_ijk) == 0:
        return out
    si, sj, sk = (float(s) for s in spacing_ijk)
    jj = (np.arange(h) * sj)[:, None]
    ii = (np.arange(w) * si)[None, :]
    for i, j, k in np.asarray(points_ijk, float).reshape(-1, 3):
        g2 = np.exp(-((ii - i * si) ** 2 + (jj - j * sj) ** 2) / (2 * sigma_mm ** 2))
        for n, kp in enumerate(k_positions):
            gz = np.exp(-(((kp - k) * sk) ** 2) / (2 * sigma_mm ** 2))
            if gz > 1e-4:
                np.maximum(out[n], gz * g2, out=out[n])
    return out


def downsample_points(points_ijk: np.ndarray, stride: int) -> np.ndarray:
    """Full-resolution voxel coordinates -> coordinates on an in-plane grid `stride` times coarser.

    Cell n of the coarse grid covers full-resolution pixels n*stride .. n*stride+stride-1,
    so its centre sits at full-resolution coordinate n*stride + (stride-1)/2.
    """
    pts = np.asarray(points_ijk, float).reshape(-1, 3).copy()
    off = (stride - 1) / 2.0
    pts[:, 0] = (pts[:, 0] - off) / stride
    pts[:, 1] = (pts[:, 1] - off) / stride
    return pts
