"""Intensity normalization per modality.

CT: stored as uint8 over a wide HU range; windows (one or several, as channels)
are cut from it at load time, so the window ablation needs no re-cache.
MR (MRA, T2, T1 post-contrast): optional N4 bias-field correction, then a
z-score using voxels inside the head mask, stored as fp16.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

# HU range stored in the uint8 CT cache (~3.9 HU per level).
CT_STORE_RANGE = (-100.0, 900.0)

# Named CT windows (centre, width) in HU.
CT_WINDOWS: Dict[str, Tuple[float, float]] = {
    "vessel": (200.0, 600.0),     # -100 .. 500 HU: contrast-filled arteries
    "soft": (40.0, 120.0),        # -20 .. 100 HU: brain / thrombus
    "wide": (400.0, 1000.0),      # -100 .. 900 HU: calcification and bone
}

# MR z-scores are clipped to this range when stored and when fed to the network.
MR_Z_RANGE = (-3.0, 7.0)


def ct_to_uint8(hu: np.ndarray) -> np.ndarray:
    lo, hi = CT_STORE_RANGE
    v = (np.clip(hu, lo, hi) - lo) / (hi - lo)
    return np.round(v * 255.0).astype(np.uint8)


def uint8_to_hu(u8: np.ndarray) -> np.ndarray:
    lo, hi = CT_STORE_RANGE
    return u8.astype(np.float32) / 255.0 * (hi - lo) + lo


def ct_window01(hu: np.ndarray, window: str | Tuple[float, float]) -> np.ndarray:
    c, w = CT_WINDOWS[window] if isinstance(window, str) else window
    lo, hi = c - w / 2.0, c + w / 2.0
    return ((np.clip(hu, lo, hi) - lo) / (hi - lo)).astype(np.float32)


def n4_correct(arr: np.ndarray, mask: Optional[np.ndarray], shrink: int = 4,
               iterations: Sequence[int] = (50, 50, 30)) -> np.ndarray:
    """N4 bias-field correction with SimpleITK on a shrunken copy; the field is applied at full size."""
    import SimpleITK as sitk

    img = sitk.GetImageFromArray(np.maximum(arr, 0).astype(np.float32) + 1.0)
    msk = sitk.GetImageFromArray((mask if mask is not None else arr > 0).astype(np.uint8))
    small = sitk.Shrink(img, [shrink] * 3)
    small_m = sitk.Shrink(msk, [shrink] * 3)
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations(list(iterations))
    n4.Execute(small, small_m)
    log_field = n4.GetLogBiasFieldAsImage(img)
    field = np.exp(sitk.GetArrayFromImage(log_field)).astype(np.float32)
    return ((arr.astype(np.float32) + 1.0) / np.maximum(field, 1e-3) - 1.0).astype(np.float32)


def mr_zscore(arr: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    vals = arr[mask] if mask is not None and mask.any() else arr[arr > 0]
    if vals.size < 10:
        vals = arr.ravel()
    mu, sd = float(vals.mean()), float(vals.std())
    return ((arr - mu) / max(sd, 1e-6)).astype(np.float32)


def mr_to_store(z: np.ndarray) -> np.ndarray:
    return np.clip(z, -5.0, 15.0).astype(np.float16)


def mr_window01(z: np.ndarray) -> np.ndarray:
    lo, hi = MR_Z_RANGE
    return ((np.clip(z.astype(np.float32), lo, hi) - lo) / (hi - lo)).astype(np.float32)
