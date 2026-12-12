"""Fixed physical crop around the Circle of Willis.

1. Resample the series to a coarse axial grid and find the head with an
   intensity threshold plus the largest connected component.
2. Express every training localizer relative to an anchor on the head box:
   x, y = head-box centre, z = top of the head (vertex).
3. Fit one fixed-size box (in mm) relative to that anchor that holds at least
   99.5% of localizers, and apply it to every series.

In z, when the head's coverage fits inside the box height the box is simply
centred on it (every point inside by construction). Otherwise the box hangs
from the vertex (offset_mm[2]) or, when the scan cuts through the top of the
head, from the scan top (z_offset_from_scan_top, fitted separately). The rule
used for each series is recorded so it can be reviewed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage

from .geometry import Volume, box_grid, reorient_axial


@dataclass
class CropSpec:
    size_mm: Tuple[float, float, float] = (120.0, 120.0, 100.0)       # x (L-R), y (A-P), z (I-S)
    offset_mm: Tuple[float, float, float] = (0.0, 10.0, -75.0)        # box centre minus anchor
    spacing_xyz: Tuple[float, float, float] = (0.375, 0.375, 1.0)
    typical_head_height_mm: float = 200.0
    z_offset_from_scan_top: float = -60.0                              # box centre minus scan top (top cut)
    coverage: Optional[float] = None                                   # measured on training localizers
    n_points: int = 0

    @property
    def shape_kji(self) -> Tuple[int, int, int]:
        _, shape = box_grid((0, 0, 0), self.size_mm, self.spacing_xyz)
        return shape

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "CropSpec":
        with open(path) as f:
            d = json.load(f)
        for k in ("size_mm", "offset_mm", "spacing_xyz"):
            d[k] = tuple(d[k])
        return cls(**d)


@dataclass
class HeadInfo:
    lo: np.ndarray                       # head box min corner, LPS mm
    hi: np.ndarray                       # head box max corner
    scan_lo: np.ndarray                  # scan bounds (coarse grid)
    scan_hi: np.ndarray
    top_truncated: bool = False
    bottom_truncated: bool = False
    voxels: int = 0
    flags: list = field(default_factory=list)

    def to_dict(self):
        return {"lo": self.lo.tolist(), "hi": self.hi.tolist(),
                "scan_lo": self.scan_lo.tolist(), "scan_hi": self.scan_hi.tolist(),
                "top_truncated": self.top_truncated, "bottom_truncated": self.bottom_truncated,
                "voxels": self.voxels, "flags": list(self.flags)}

def head_mask(arr: np.ndarray, modality: str) -> np.ndarray:
    """Binary head mask on an axial array: threshold + largest component + hole filling."""
    if modality == "CT":
        m = arr > -500.0
    else:
        nz = arr[arr > 0]
        if nz.size == 0:
            return np.zeros(arr.shape, bool)
        m = arr > 0.15 * np.percentile(nz, 99)
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))
    m = ndimage.binary_fill_holes(m)
    return m


def find_head(vol: Volume, modality: str, coarse_mm: float = 2.0) -> Tuple[HeadInfo, Volume, np.ndarray]:
    """Head box in LPS mm from a coarse axial resample. Returns (info, coarse volume, mask)."""
    cval = -1024.0 if modality == "CT" else 0.0
    coarse = reorient_axial(vol, (coarse_mm,) * 3, cval=cval)
    m = head_mask(coarse.array, modality)
    scan_lo, scan_hi = coarse.bounds_lps()
    if m.sum() == 0:
        info = HeadInfo(scan_lo.copy(), scan_hi.copy(), scan_lo, scan_hi, True, True, 0, ["empty_head_mask"])
        return info, coarse, m
    k, j, i = np.nonzero(m)
    sp = coarse.spacing_ijk
    o = coarse.affine[:3, 3]
    lo = o + np.array([i.min(), j.min(), k.min()]) * sp - sp / 2
    hi = o + np.array([i.max(), j.max(), k.max()]) * sp + sp / 2
    # Truncated = the mask still has a large cross-section on the first/last slice.
    area = m.reshape(m.shape[0], -1).sum(1)
    top = bool(area[-1] > 0.10 * area.max())
    bottom = bool(area[0] > 0.10 * area.max())
    info = HeadInfo(lo, hi, scan_lo, scan_hi, top, bottom, int(m.sum()))
    if top:
        info.flags.append("top_truncated")
    return info, coarse, m


def anchor_point(info: HeadInfo, spec: Optional[CropSpec] = None) -> Tuple[np.ndarray, str]:
    """Anchor (x, y = head-box centre; z = vertex) and the rule used to find it."""
    c = (info.lo + info.hi) / 2.0
    if not info.top_truncated:
        return np.array([c[0], c[1], info.hi[2]]), "top"
    height = spec.typical_head_height_mm if spec else 200.0
    if not info.bottom_truncated:
        return np.array([c[0], c[1], info.lo[2] + height]), "bottom_plus_height"
    return np.array([c[0], c[1], np.nan]), "slab_center"


def crop_box_min(spec: CropSpec, info: HeadInfo) -> Tuple[np.ndarray, str]:
    """Min corner (LPS mm) of the fixed crop box for one series, and the z rule used."""
    anchor, rule = anchor_point(info, spec)
    size = np.asarray(spec.size_mm, float)
    centre = anchor + np.asarray(spec.offset_mm, float)
    if info.hi[2] - info.lo[2] <= size[2]:
        centre[2] = (info.lo[2] + info.hi[2]) / 2.0
        rule = "whole_head_z"
    elif rule != "top":
        centre[2] = info.hi[2] + spec.z_offset_from_scan_top
        rule = "scan_top"
    return centre - size / 2.0, rule


def crop_grid(spec: CropSpec, info: HeadInfo):
    box_min, rule = crop_box_min(spec, info)
    aff, shape = box_grid(box_min, spec.size_mm, spec.spacing_xyz)
    return aff, shape, rule


def coverage(spec: CropSpec, rel_points: np.ndarray, margin_mm: float = 0.0) -> float:
    rel = np.asarray(rel_points, float).reshape(-1, 3)
    if len(rel) == 0:
        return float("nan")
    half = np.asarray(spec.size_mm) / 2.0 - margin_mm
    inside = np.all(np.abs(rel - np.asarray(spec.offset_mm)) <= half, axis=1)
    return float(inside.mean())


def fit_crop_spec(
    rel_points: np.ndarray,
    *,
    min_size_mm=(120.0, 120.0, 100.0),
    target_coverage: float = 0.995,
    margin_mm: float = 5.0,
    spacing_xyz=(0.375, 0.375, 1.0),
    typical_head_height_mm: float = 200.0,
    max_size_mm=(180.0, 180.0, 160.0),
) -> Tuple[CropSpec, Dict[str, object]]:
    """Choose a box (size and offset from the anchor) holding >= target_coverage of points.

    rel_points: (N, 3) localizer positions minus each series' anchor, LPS mm,
    from series whose anchor rule is "top". A margin keeps points away from the
    box edge so augmentation shifts don't push them out.
    """
    rel = np.asarray(rel_points, float).reshape(-1, 3)
    if len(rel) == 0:
        raise ValueError("no localizer points to fit the crop")
    tail = (1.0 - target_coverage) / 2.0
    lo = np.quantile(rel, tail, axis=0)
    hi = np.quantile(rel, 1.0 - tail, axis=0)
    centre = (lo + hi) / 2.0
    size = np.maximum(np.asarray(min_size_mm, float), (hi - lo) + 2 * margin_mm)
    spec = CropSpec(tuple(size), tuple(centre), tuple(spacing_xyz), typical_head_height_mm)
    # Grow the axis with the most misses until the joint coverage is reached.
    while coverage(spec, rel, margin_mm) < target_coverage:
        half = np.asarray(spec.size_mm) / 2.0 - margin_mm
        out = np.abs(rel - np.asarray(spec.offset_mm)) > half
        axis = int(np.argmax(out.sum(0)))
        new = list(spec.size_mm)
        if new[axis] >= max_size_mm[axis]:
            break
        new[axis] += 2.0
        spec.size_mm = tuple(new)
    # Snap sizes to whole voxels.
    sp = np.asarray(spacing_xyz)
    spec.size_mm = tuple(float(v) for v in np.ceil(np.asarray(spec.size_mm) / sp - 1e-9) * sp)
    spec.coverage = coverage(spec, rel, 0.0)
    spec.n_points = int(len(rel))
    stats = {
        "n_points": int(len(rel)),
        "quantile_lo": lo.tolist(), "quantile_hi": hi.tolist(),
        "size_mm": list(spec.size_mm), "offset_mm": list(spec.offset_mm),
        "coverage": spec.coverage,
        "coverage_with_margin": coverage(spec, rel, margin_mm),
        "shape_kji": list(spec.shape_kji),
    }
    return spec, stats
