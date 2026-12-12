"""Whole-volume augmentation (Phase 0 fixes 1 and 2).

One set of random parameters is drawn per volume and applied to every slice, so
the 3D structure stays intact. A left/right flip also swaps the sided labels,
the sided vessel-mask values and the localizer points.

Conventions
-----------
Volumes are (S, H, W). Columns (the last axis) run along the patient's
left-right axis. In the v2 cache that axis points to patient Left (LPS +x).
Points are (N, 3) arrays in voxel order (i = column, j = row, k = slice).
Vessel label maps store LABEL_COLS index + 1 (0 = background).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

from .constants import LR_PAIRS, LR_PERM

# Label-map value (col + 1) -> value after a left/right flip.
_LABELMAP_LUT = np.arange(256, dtype=np.uint8)
for _a, _b in LR_PAIRS:
    _LABELMAP_LUT[_a + 1], _LABELMAP_LUT[_b + 1] = _b + 1, _a + 1


def flip_lr(volume: np.ndarray, labels: np.ndarray):
    """volume: (S, H, W) axial; columns run along the patient's left-right axis."""
    vol = volume[:, :, ::-1].copy()
    lab = labels.copy()
    for a, b in LR_PAIRS:
        lab[[a, b]] = lab[[b, a]]
    return vol, lab


def swap_lr_labels(labels: np.ndarray) -> np.ndarray:
    """Swap sided columns of a (..., 14) label/prediction array."""
    return np.asarray(labels)[..., LR_PERM]


def swap_lr_labelmap(label_map: np.ndarray) -> np.ndarray:
    """Swap sided values (col + 1 encoding) of a vessel label map. Does not flip pixels."""
    return _LABELMAP_LUT[label_map]


def swap_lr_onehot(onehot: np.ndarray, channel_axis: int) -> np.ndarray:
    """Swap sided channels of a 13-channel one-hot target."""
    perm = LR_PERM[:13]
    return np.take(onehot, perm, axis=channel_axis)


@dataclass
class AugParams:
    flip: bool = False
    angle_deg: float = 0.0
    scale: float = 1.0
    shift_frac: tuple = (0.0, 0.0)          # (x, y) as a fraction of width/height
    brightness: float = 0.0                  # additive, in units of the [0, 1] range
    contrast: float = 1.0                    # multiplicative around 0.5
    gamma: float = 1.0
    noise_std: float = 0.0
    seed: int = 0

    @property
    def is_spatial_identity(self) -> bool:
        return (self.angle_deg == 0.0 and self.scale == 1.0 and self.shift_frac == (0.0, 0.0))


@dataclass
class VolumeAugmenter:
    """Draws one AugParams per volume. Probabilities and ranges follow v1's albumentations setup."""

    p_flip: float = 0.5
    p_affine: float = 0.5
    max_angle: float = 10.0
    scale_range: tuple = (0.95, 1.05)
    max_shift: float = 0.05
    p_intensity: float = 0.3
    brightness_limit: float = 0.1
    contrast_limit: float = 0.1
    gamma_range: tuple = (0.9, 1.1)
    p_noise: float = 0.2
    noise_range: tuple = (0.01, 0.04)
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    def draw(self) -> AugParams:
        r = self.rng
        p = AugParams(seed=int(r.integers(2**31)))
        p.flip = bool(r.random() < self.p_flip)
        if r.random() < self.p_affine:
            p.angle_deg = float(r.uniform(-self.max_angle, self.max_angle))
            p.scale = float(r.uniform(*self.scale_range))
            p.shift_frac = (float(r.uniform(-self.max_shift, self.max_shift)),
                            float(r.uniform(-self.max_shift, self.max_shift)))
        if r.random() < self.p_intensity:
            p.brightness = float(r.uniform(-self.brightness_limit, self.brightness_limit))
            p.contrast = float(r.uniform(1 - self.contrast_limit, 1 + self.contrast_limit))
            p.gamma = float(r.uniform(*self.gamma_range))
        if r.random() < self.p_noise:
            p.noise_std = float(r.uniform(*self.noise_range))
        return p


def affine_matrix(params: AugParams, h: int, w: int) -> np.ndarray:
    """2x3 matrix (cv2 convention, maps (x, y) source -> destination) for an (h, w) grid."""
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    m = cv2.getRotationMatrix2D(center, params.angle_deg, params.scale)
    m[0, 2] += params.shift_frac[0] * w
    m[1, 2] += params.shift_frac[1] * h
    return m


def _warp_stack(stack: np.ndarray, m: np.ndarray, interp: int, border_value: float) -> np.ndarray:
    """Apply one 2x3 matrix to every 2D plane of (..., H, W)."""
    h, w = stack.shape[-2:]
    flat = stack.reshape(-1, h, w)
    out = np.empty_like(flat)
    for n in range(flat.shape[0]):
        out[n] = cv2.warpAffine(
            np.ascontiguousarray(flat[n]), m, (w, h), flags=interp,
            borderMode=cv2.BORDER_CONSTANT, borderValue=border_value,
        )
    return out.reshape(stack.shape)


def apply_spatial(
    params: AugParams,
    stack: np.ndarray,
    *,
    is_label: bool = False,
    border_value: float = 0.0,
    ref_hw: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Flip (columns) then rotate/scale/shift every plane of (..., H, W).

    ref_hw: the grid size the shift fractions refer to. A lower-resolution map
    (e.g. a 1/4-resolution target) passes the image size so the same physical
    transform is applied; the fractions make that automatic, so ref_hw is only
    used for a sanity check.
    """
    out = stack[..., ::-1].copy() if params.flip else stack
    if params.is_spatial_identity:
        return np.ascontiguousarray(out)
    h, w = out.shape[-2:]
    if ref_hw is not None:
        assert abs(ref_hw[0] / ref_hw[1] - h / w) < 1e-6, "aspect ratio must match the image grid"
    m = affine_matrix(params, h, w)
    interp = cv2.INTER_NEAREST if is_label else cv2.INTER_LINEAR
    if out.dtype == np.float16:
        out = out.astype(np.float32)
    return _warp_stack(np.ascontiguousarray(out), m, interp, border_value)


def apply_points(params: AugParams, points_ijk: np.ndarray, h: int, w: int) -> np.ndarray:
    """Transform (N, 3) voxel points (i, j, k) on an (h, w) grid the same way as apply_spatial."""
    pts = np.asarray(points_ijk, dtype=np.float64).reshape(-1, 3).copy()
    if len(pts) == 0:
        return pts
    if params.flip:
        pts[:, 0] = (w - 1) - pts[:, 0]
    if not params.is_spatial_identity:
        m = affine_matrix(params, h, w)
        xy1 = np.c_[pts[:, 0], pts[:, 1], np.ones(len(pts))]
        pts[:, :2] = xy1 @ m.T
    return pts


def apply_intensity(params: AugParams, vol01: np.ndarray) -> np.ndarray:
    """Brightness/contrast/gamma/noise on a float volume scaled to roughly [0, 1]."""
    v = vol01.astype(np.float32, copy=True)
    if params.gamma != 1.0:
        v = np.clip(v, 0.0, 1.0) ** params.gamma
    if params.contrast != 1.0 or params.brightness != 0.0:
        v = (v - 0.5) * params.contrast + 0.5 + params.brightness
    if params.noise_std > 0:
        v += np.random.default_rng(params.seed).normal(0.0, params.noise_std, v.shape).astype(np.float32)
    return v


def apply_labels(params: AugParams, labels: np.ndarray) -> np.ndarray:
    return swap_lr_labels(labels) if params.flip else np.asarray(labels).copy()


def apply_labelmap_values(params: AugParams, label_map: np.ndarray) -> np.ndarray:
    return swap_lr_labelmap(label_map) if params.flip else label_map
