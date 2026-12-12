"""2.5D training dataset over the cache.

Each volume becomes P positions (every `position_stride` slices, i.e. every 2 mm
at 1 mm slices). A position's channels are the slice 1 mm below, at and 1 mm
above it (times the number of CT windows), so the pretrained RGB backbone sees
depth context. Augmentation draws one set of parameters per volume; a left/right
flip also swaps sided labels, vessel-mask values and points.

Auxiliary targets are built at 1/4 in-plane resolution after augmentation:
  * vessel: (13, P, H/4, W/4) uint8, 1 where any full-resolution pixel of the
    cell belongs to that artery (block max keeps thin vessels)
  * heatmap: (P, H/4, W/4) float, 3D Gaussian (sigma 2 mm) sliced at each position
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .augment import (AugParams, VolumeAugmenter, apply_intensity, apply_labelmap_values,
                      apply_labels, apply_points, apply_spatial)
from .cache import load_arrays, read_meta
from .constants import DICOM_MODALITY_TO_FLAG, ID_COL, LABEL_COLS, SUBTYPE_TO_IDX
from .localizers import downsample_points, heatmap_planes

INPUT_MEAN = 0.45
INPUT_STD = 0.225


@dataclass
class DataConfig:
    cache_dir: str = "cache"
    image_size: int = 320                 # in-plane pixels fed to the backbone (ablation: 256/320/384)
    position_stride: int = 2              # slices between positions (2 = every 2 mm at 1 mm slices)
    context: int = 1                      # neighbours on each side; 0 = single-slice ablation
    context_step: int = 1                 # slices between neighbours
    ct_windows: Tuple[str, ...] = ("vessel",)
    target_stride: int = 4
    heatmap_sigma_mm: float = 2.0
    augment: bool = True
    aug: Dict[str, float] = field(default_factory=dict)   # overrides for VolumeAugmenter

    @property
    def in_chans(self) -> int:
        return len(self.ct_windows) * (2 * self.context + 1)


def position_indices(n_slices: int, stride: int) -> np.ndarray:
    """Slice indices of the 2.5D positions, centred in the stack."""
    n = max(1, n_slices // stride)
    start = (n_slices - (n - 1) * stride - 1) // 2
    return start + stride * np.arange(n)


def _to_unit(slab: np.ndarray, modality: str, windows: Sequence[str]) -> List[np.ndarray]:
    from .normalize import ct_window01, mr_window01, uint8_to_hu
    if modality == "CT":
        hu = uint8_to_hu(slab)
        return [ct_window01(hu, w) for w in windows]
    m = mr_window01(slab)
    return [m] * len(windows)


def make_input(
    image: np.ndarray,
    modality: str,
    cfg: DataConfig,
    params: Optional[AugParams] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cached (K, J, I) image -> (P, C, H, W) float32 network input and the position indices.

    Used by the dataset (with augmentation params) and by inference (params=None),
    so both build inputs identically.
    """
    K = image.shape[0]
    pos = position_indices(K, cfg.position_stride)
    offs = np.arange(-cfg.context, cfg.context + 1) * cfg.context_step
    need = np.unique(np.clip((pos[:, None] + offs[None, :]).ravel(), 0, K - 1))
    vol = np.asarray(image[need])                                   # only the slices used
    border = 0.0
    if modality != "CT":
        vol = vol.astype(np.float32)
        border = float(vol.min())
    if params is not None:
        vol = apply_spatial(params, vol, border_value=border)
    if vol.shape[-1] != cfg.image_size or vol.shape[-2] != cfg.image_size:
        vol = np.stack([cv2.resize(np.asarray(s, dtype=np.float32), (cfg.image_size, cfg.image_size),
                                   interpolation=cv2.INTER_AREA if s.shape[-1] > cfg.image_size
                                   else cv2.INTER_LINEAR) for s in vol])
        if modality == "CT":
            vol = np.clip(np.round(vol), 0, 255).astype(np.uint8)
    chans = _to_unit(vol, modality, cfg.ct_windows)                 # list of (len(need), H, W)
    if params is not None:
        chans = [apply_intensity(params, c) for c in chans]
    lut = {k: n for n, k in enumerate(need)}
    rows = []
    for p in pos:
        idx = [lut[int(np.clip(p + o, 0, K - 1))] for o in offs]
        rows.append(np.concatenate([c[idx] for c in chans], axis=0))   # (C, H, W): window-major
    x = np.stack(rows).astype(np.float32)
    x = (x - INPUT_MEAN) / INPUT_STD
    return x, pos


def _block_max_onehot(labels: np.ndarray, stride: int, n_classes: int = 13) -> np.ndarray:
    P, H, W = labels.shape
    h, w = H // stride, W // stride
    lab = labels[:, : h * stride, : w * stride].reshape(P, h, stride, w, stride)
    out = np.zeros((n_classes, P, h, w), dtype=np.uint8)
    for c in range(1, n_classes + 1):
        out[c - 1] = (lab == c).any(axis=(2, 4))
    return out


class AneurysmCacheDataset(Dataset):
    """df: rows of dataset.csv (SeriesInstanceUID, label columns, Modality) restricted to one split."""

    def __init__(self, df: pd.DataFrame, cfg: DataConfig, train: bool, seed: int = 0):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.train = train
        self.seed = seed
        self._rng = None
        if cfg.image_size % 32:
            raise ValueError("image_size must be a multiple of 32")

    def __len__(self) -> int:
        return len(self.df)

    def _augmenter(self) -> VolumeAugmenter:
        if self._rng is None:                    # one generator per worker process
            info = torch.utils.data.get_worker_info()
            wid = info.id if info is not None else 0
            self._rng = np.random.default_rng([self.seed, wid, torch.initial_seed() % 2**31])
        return VolumeAugmenter(rng=self._rng, **self.cfg.aug)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        uid = row[ID_COL]
        cfg = self.cfg
        meta = read_meta(cfg.cache_dir, uid)
        arrs = load_arrays(cfg.cache_dir, uid, mmap=True)
        image = arrs["image"]
        modality = meta["modality"]
        K, J, I = image.shape

        params = self._augmenter().draw() if (self.train and cfg.augment) else None
        x, pos = make_input(image, modality, cfg, params)
        H = W = cfg.image_size
        s = cfg.target_stride
        scale = np.array([W / I, H / J, 1.0])

        labels = row[LABEL_COLS].values.astype(np.float32)
        if params is not None:
            labels = apply_labels(params, labels)

        # Points: augment on the cache grid, then rescale to the input grid.
        pts = meta["points_ijk"]
        if params is not None and len(pts):
            pts = apply_points(params, pts, J, I)
        pts_in = np.asarray(pts, float).reshape(-1, 3).copy()
        if len(pts_in):                               # pixel centres: (p + 0.5) * scale - 0.5
            pts_in[:, :2] = (pts_in[:, :2] + 0.5) * scale[:2] - 0.5
        sp = np.asarray(meta["spacing_ijk"], float) / scale
        q = downsample_points(pts_in, s)
        hm = heatmap_planes(q, pos.astype(float), (H // s, W // s), sp * np.array([s, s, 1.0]),
                            cfg.heatmap_sigma_mm)
        present = labels[-1] > 0.5
        has_hm = bool(len(pts) > 0 or not present)        # negatives supervise an empty heatmap

        has_seg = arrs["vessel"] is not None
        if has_seg:
            lab = np.asarray(arrs["vessel"][pos])
            if params is not None:
                lab = apply_labelmap_values(params, apply_spatial(params, lab, is_label=True))
            if lab.shape[-1] != W:
                lab = np.stack([cv2.resize(l, (W, H), interpolation=cv2.INTER_NEAREST) for l in lab])
            seg = _block_max_onehot(lab, s)
        else:
            seg = np.zeros((13, len(pos), H // s, W // s), dtype=np.uint8)

        sub = SUBTYPE_TO_IDX.get(str(row.get("Modality", "")), -1)
        flag = DICOM_MODALITY_TO_FLAG.get(modality, 1)
        meta_vec = np.zeros(2, np.float32)
        meta_vec[flag] = 1.0
        return {
            "x": torch.from_numpy(x),                          # (P, C, H, W)
            "meta": torch.from_numpy(meta_vec),                # CT / MR one-hot from the DICOM tag
            "labels": torch.from_numpy(labels),                # (14,)
            "seg": torch.from_numpy(seg),                      # (13, P, H/4, W/4) uint8
            "has_seg": has_seg,
            "hm": torch.from_numpy(hm),                        # (P, H/4, W/4)
            "has_hm": has_hm,
            "subtype": int(sub),
            "series_uid": uid,
            "flipped": bool(params.flip) if params is not None else False,
        }
