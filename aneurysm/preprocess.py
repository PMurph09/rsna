"""Series -> cropped, normalized, axial volume. One code path for training and inference.

Pass 1 (`scan_series`) finds the head box and maps localizers to LPS, so the
crop box can be fitted on the whole training set. Pass 2 (`preprocess_series`)
applies the fitted box and produces everything the cache stores.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .crop import CropSpec, HeadInfo, anchor_point, crop_grid, find_head
from .dicom_io import SeriesData, read_series
from .geometry import GeometryReport, Volume, build_volume, resample_to_grid
from .localizers import (LocalizerRecord, downsample_points, gaussian_heatmap, localizer_to_lps,
                         points_to_voxels)
from .normalize import ct_to_uint8, mr_to_store, mr_zscore, n4_correct
from .segmentation import (MaskAlignment, align_mask_to_image, image_path_for_mask, load_nifti_lps,
                           mask_to_crop)

HEATMAP_STRIDE = 4      # auxiliary targets live at 1/4 in-plane resolution


@dataclass
class PreprocessConfig:
    coarse_mm: float = 2.0
    n4: bool = True
    heatmap_sigma_mm: float = 2.0
    heatmap_stride: int = HEATMAP_STRIDE


def resolve_modality(series: SeriesData, vol: Optional[Volume] = None) -> str:
    """CT or MR from the DICOM Modality tag; intensity fallback if the tag is empty."""
    m = series.modality.upper()
    if m in ("CT", "MR"):
        return m
    if vol is not None and float(np.percentile(vol.array, 1)) < -500:
        return "CT"
    return "MR"


def load_volume(series_dir: str):
    series = read_series(series_dir, test_mode=True, with_pixels=True)
    vol, frame_map, rep = build_volume(series)
    modality = resolve_modality(series, vol)
    return series, vol, frame_map, rep, modality


@dataclass
class ScanResult:
    series_uid: str
    modality: str
    head: HeadInfo
    anchor: np.ndarray
    anchor_rule: str
    points_lps: np.ndarray                 # (N, 3)
    point_locations: List[str]
    point_errors: List[str]
    geometry: GeometryReport
    n_files: int
    n_failed: int
    multiframe_files: int

    def rel_points(self) -> np.ndarray:
        return self.points_lps - self.anchor[None, :]


def map_localizers(records: List[LocalizerRecord], frame_map) -> tuple:
    pts, locs, errs = [], [], []
    for rec in records:
        try:
            pts.append(localizer_to_lps(rec, frame_map))
            locs.append(rec.location)
        except KeyError as e:
            errs.append(str(e))
    arr = np.array(pts, float).reshape(-1, 3)
    return arr, locs, errs


def scan_series(series_dir: str, series_uid: str, records: List[LocalizerRecord],
                cfg: PreprocessConfig = PreprocessConfig()) -> ScanResult:
    series, vol, frame_map, rep, modality = load_volume(series_dir)
    head, _, _ = find_head(vol, modality, cfg.coarse_mm)
    anchor, rule = anchor_point(head)
    pts, locs, errs = map_localizers(records, frame_map)
    return ScanResult(series_uid, modality, head, anchor, rule, pts, locs, errs, rep,
                      series.n_files, len(series.failures), series.multiframe_files)


@dataclass
class PreprocessResult:
    series_uid: str
    modality: str
    image: np.ndarray                      # (K, J, I) uint8 (CT) or fp16 z-score (MR)
    affine: np.ndarray                     # crop grid -> LPS
    vessel: Optional[np.ndarray]           # (K, J, I) uint8, LABEL_COLS index + 1
    heatmap: Optional[np.ndarray]          # (K, J/stride, I/stride) fp16
    points_ijk: np.ndarray                 # (N, 3) in crop voxels
    points_lps: np.ndarray
    point_locations: List[str]
    head: HeadInfo
    anchor_rule: str
    geometry: GeometryReport
    mask_alignment: Optional[MaskAlignment]
    head_mask_fraction: float
    n_files: int
    n_failed: int
    multiframe_files: int
    point_errors: List[str] = field(default_factory=list)
    timings: Dict[str, float] = field(default_factory=dict)


def preprocess_series(
    series_dir: str,
    series_uid: str,
    spec: CropSpec,
    *,
    records: Optional[List[LocalizerRecord]] = None,
    mask_path: Optional[str] = None,
    cfg: PreprocessConfig = PreprocessConfig(),
) -> PreprocessResult:
    t = {}
    t0 = time.perf_counter()
    series, vol, frame_map, rep, modality = load_volume(series_dir)
    t["read_build"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    head, coarse, coarse_mask = find_head(vol, modality, cfg.coarse_mm)
    aff, shape, rule = crop_grid(spec, head)
    cval = -1024.0 if modality == "CT" else 0.0
    crop = resample_to_grid(vol, aff, shape, order=1, cval=cval)
    t["crop_resample"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    in_head = resample_to_grid(Volume(coarse_mask.astype(np.uint8), coarse.affine), aff, shape,
                               order=0, out_dtype=np.uint8).array.astype(bool)
    if modality == "CT":
        image = ct_to_uint8(crop.array)
    else:
        arr = crop.array
        if cfg.n4 and in_head.sum() > 1000:
            try:
                arr = n4_correct(arr, in_head)
            except Exception as e:                       # N4 is best effort; record it
                rep.issues.append(f"N4 failed: {e}")
        image = mr_to_store(mr_zscore(arr, in_head))
    t["normalize"] = time.perf_counter() - t0

    pts_lps, locs, errs = (map_localizers(records, frame_map) if records else (np.zeros((0, 3)), [], []))
    pts_ijk = points_to_voxels(pts_lps, aff) if len(pts_lps) else np.zeros((0, 3))

    s = cfg.heatmap_stride
    K, J, I = shape
    hm_shape = (K, -(-J // s), -(-I // s))
    sp = np.linalg.norm(aff[:3, :3], axis=0)
    q_pts = downsample_points(pts_ijk, s)
    heatmap = gaussian_heatmap(q_pts, hm_shape, sp * np.array([s, s, 1.0]),
                               cfg.heatmap_sigma_mm, dtype=np.float16)

    vessel, align = None, None
    if mask_path:
        t0 = time.perf_counter()
        mask = load_nifti_lps(mask_path)
        nimg = load_nifti_lps(image_path_for_mask(mask_path), dtype=np.float32)
        on_image, align = align_mask_to_image(mask, vol, nimg)
        vessel = mask_to_crop(on_image, aff, shape) if on_image is not None else None
        t["mask"] = time.perf_counter() - t0

    return PreprocessResult(
        series_uid=series_uid, modality=modality, image=image, affine=aff, vessel=vessel,
        heatmap=heatmap, points_ijk=pts_ijk, points_lps=pts_lps, point_locations=locs,
        head=head, anchor_rule=rule, geometry=rep, mask_alignment=align,
        head_mask_fraction=float(in_head.mean()), n_files=series.n_files,
        n_failed=len(series.failures), multiframe_files=series.multiframe_files,
        point_errors=errs, timings=t,
    )
