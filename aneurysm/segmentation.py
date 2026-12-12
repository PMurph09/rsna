"""Vessel masks for the auxiliary head.

Masks are `segmentations/<uid>_cowseg.nii`; the release also ships the image they
were drawn on, `segmentations/<uid>.nii`, on the same voxel grid. Alignment is
decided by matching that image against the DICOM volume we build: if a voxel-grid
transform (axis flips, row/column swap) reproduces the DICOM volume exactly
(correlation >= 0.99; true for 111 of 177 series, usually NIfTI's flipped row
order), the label map is placed with it, voxel for voxel. Otherwise the NIfTI
affine is used if the image still correlates (>= 0.5), and below that the mask
is rejected. Unlike an intensity-inside-the-mask score, this distinguishes
left/right flips too. Masks are training targets only; inference never sees them.

Values are remapped from NIfTI labels (1..13) to LABEL_COLS index + 1, so a
stored mask reads directly in dataset.csv column order (0 = background).
"""

from __future__ import annotations

import itertools
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .constants import SEGMENTATION_LABEL_MAPPING
from .geometry import Volume, resample_to_grid

LPS_FROM_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])

_REMAP_LUT = np.zeros(256, dtype=np.uint8)
for _nifti, _col in SEGMENTATION_LABEL_MAPPING.items():
    _REMAP_LUT[_nifti] = _col + 1


def remap_labels(nifti_labels: np.ndarray) -> np.ndarray:
    """NIfTI label values -> LABEL_COLS index + 1 (0 stays background, unknown values -> 0)."""
    return _REMAP_LUT[np.clip(nifti_labels, 0, 255).astype(np.uint8)]


def find_mask_path(series_uid: str, seg_dir: str) -> Optional[str]:
    """The label map for a series. segmentations/ holds `<uid>.nii` (the image
    volume) and `<uid>_cowseg.nii` (the labels); only the latter is a mask."""
    for name in (f"{series_uid}_cowseg.nii.gz", f"{series_uid}_cowseg.nii"):
        p = os.path.join(seg_dir, name)
        if os.path.exists(p):
            return p
    return None


def load_nifti_lps(path: str, dtype=np.int16) -> Volume:
    """Load a NIfTI as a Volume: array in (k, j, i) order, affine in LPS. Labels by default
    (rounded to int16); pass dtype=np.float32 for an image."""
    import nibabel as nib

    img = nib.load(path)
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4:
        data = data[..., 0]
    data = np.rint(data) if np.issubdtype(np.dtype(dtype), np.integer) else data
    arr = np.ascontiguousarray(data.astype(dtype).transpose(2, 1, 0))
    return Volume(arr, LPS_FROM_RAS @ img.affine)


@dataclass
class MaskAlignment:
    route: str                         # "grid:<transform>", "affine", or "rejected"
    corr_affine: float                 # NIfTI image vs DICOM volume, through the NIfTI affine
    corr_grid: float                   # ... through the best voxel-grid transform (flips / row-column swap)
    best_grid_transform: str
    same_shape: bool


EXACT_GRID_CORR = 0.99      # the NIfTI image reproduces the DICOM volume voxel for voxel
MIN_AFFINE_CORR = 0.5       # below this the image does not match the series: the mask is not used


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a)[::2, ::4, ::4].ravel().astype(np.float64)
    b = np.asarray(b)[::2, ::4, ::4].ravel().astype(np.float64)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _grid_variants(arr_kji: np.ndarray, image_shape_kji: Tuple[int, int, int]):
    """(name, transform) pairs of flips and a row/column swap that give the image's shape."""
    for swap in (False, True):
        shape = arr_kji.shape if not swap else (arr_kji.shape[0], arr_kji.shape[2], arr_kji.shape[1])
        if shape != tuple(image_shape_kji):
            continue
        for flips in itertools.product((False, True), repeat=3):
            name = ("swap_ij," if swap else "") + "flip_" + "".join("kji"[a] for a, f in enumerate(flips) if f)
            yield name, (swap, flips)


def _apply_grid(arr: np.ndarray, t) -> np.ndarray:
    swap, flips = t
    out = arr.transpose(0, 2, 1) if swap else arr
    for ax, fl in enumerate(flips):
        if fl:
            out = np.flip(out, axis=ax)
    return np.ascontiguousarray(out)


def align_mask_to_image(mask: Volume, image: Volume, nifti_image: Volume) -> Tuple[Optional[Volume], MaskAlignment]:
    """Put the label map on the DICOM volume's grid, choosing the route by matching the release's
    own image volume (segmentations/<uid>.nii, same grid as the labels) against the DICOM volume.

    An exact voxel-grid match wins (it is voxel-precise); otherwise the NIfTI affine is used if the
    image correlates at all; otherwise the mask is rejected (returned as None).
    """
    via_affine = resample_to_grid(nifti_image, image.affine, image.array.shape, order=1)
    c_aff = _corr(via_affine.array, image.array)
    best_name, best_t, c_grid = "none", None, float("-inf")
    for name, t in _grid_variants(nifti_image.array, image.array.shape):
        c = _corr(_apply_grid(nifti_image.array, t), image.array)
        if c > c_grid:
            best_name, best_t, c_grid = name, t, c
    same = mask.array.shape == nifti_image.array.shape
    if best_t is not None and same and c_grid >= EXACT_GRID_CORR:
        out, route = Volume(_apply_grid(mask.array, best_t), image.affine.copy()), f"grid:{best_name}"
    elif np.isfinite(c_aff) and c_aff >= MIN_AFFINE_CORR:
        out, route = resample_to_grid(mask, image.affine, image.array.shape, order=0, out_dtype=np.int16), "affine"
    else:
        out, route = None, "rejected"
    return out, MaskAlignment(route, c_aff, c_grid if np.isfinite(c_grid) else float("nan"), best_name, same)


def image_path_for_mask(mask_path: str) -> str:
    """segmentations/<uid>_cowseg.nii -> segmentations/<uid>.nii (the image on the same grid)."""
    return mask_path.replace("_cowseg", "")


def mask_to_crop(mask_on_image: Volume, crop_affine: np.ndarray, crop_shape_kji) -> np.ndarray:
    """Nearest-neighbour resample onto the crop grid and remap values to LABEL_COLS order."""
    m = resample_to_grid(mask_on_image, crop_affine, crop_shape_kji, order=0, out_dtype=np.int16)
    return remap_labels(m.array)
