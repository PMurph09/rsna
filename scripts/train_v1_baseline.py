"""
RSNA Intracranial Aneurysm Detection — v1 training script with the Phase 0 fixes.

Same architecture as v1 (2D backbone per slice, 3D aggregation, auxiliary
segmentation and attention heads, metadata branch). It is kept as the baseline
that v2 must beat, so the model and preprocessing stay v1-shaped; only the bugs
are fixed:

  1. Augmentation draws one set of parameters per volume and applies it to every
     slice and to the auxiliary targets (aneurysm.augment).
  2. A left/right flip swaps the sided labels and segmentation channels.
  3. Normalization happens once: [0, 1] floats, then (x - 0.485) / 0.229.
  4. Localizer coordinates are mapped through DICOM geometry onto the feature
     grid (column * fm / columns, row * fm / rows), on the right slice.
  5. Validation, early stopping and checkpoint choice use the competition metric.
  6. Splits come from the grouped 5-fold file (scripts/make_folds.py).
  7. Focal loss weights positives by alpha and negatives by 1 - alpha.
  8. Pixels and SOP UIDs are read together; a failed file drops both.
  9. Only test-set inputs: tags are stripped to the allow-list, age and sex are
     gone, and modality (CT/MR) comes from the DICOM Modality tag.
 10. Localizer coordinates parse dict and list formats and fail loudly otherwise.
 11. Multi-frame files are split into frames with per-frame geometry.

The per-series preprocessing (DICOM -> 48 x 224 x 224 uint8 plus targets) is
deterministic, so it is memoized to --memo on first use; augmentation is still
drawn fresh every time. Only the decoding is saved, not v1's behaviour.

Usage:
    python scripts/train_v1_baseline.py --data-dir rsna-2026-intracranial-aneurysm-detection --folds work/folds.csv --fold 0
    python scripts/train_v1_baseline.py --data-dir rsna-2026-intracranial-aneurysm-detection --folds work/folds.csv --fold all
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch.utils.data import DataLoader, Dataset

import _common  # noqa: F401  (puts the repository root on sys.path)

from aneurysm.augment import (VolumeAugmenter, apply_intensity, apply_labels, apply_spatial,
                              swap_lr_onehot)
from aneurysm.constants import ID_COL, LABEL_COLS, SEGMENTATION_LABEL_MAPPING
from aneurysm.data import load_labels, load_localizer_table
from aneurysm.dicom_io import read_series
from aneurysm.geometry import Volume, build_volume, patient_to_voxel
from aneurysm.localizers import LocalizerRecord, load_localizers, localizer_to_lps
from aneurysm.metrics import competition_score, per_class_auc
from aneurysm.segmentation import align_mask_to_image, find_mask_path, image_path_for_mask, load_nifti_lps
from aneurysm.splits import HOLDOUT_FOLD, load_folds

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class CFG:
    # Data
    num_slices = 48
    image_size = 224
    use_windowing = True
    num_seg_classes = 13

    # Training
    batch_size = 4
    learning_rate = 1e-4
    weight_decay = 1e-5
    num_epochs = 100
    patience = 15

    # Model
    backbone = "efficientnet_b3"
    pretrained = True
    num_classes = 14
    dropout_rate = 0.3
    metadata_dim = 2          # CT / MR one-hot from the DICOM Modality tag (fix 9)

    # Multi-task loss weights
    loss_weight_cls = 1.0
    loss_weight_seg = 0.3
    loss_weight_attn = 0.1

    # Loss
    focal_loss_alpha = 0.25
    focal_loss_gamma = 2.0

    # Input normalization, applied once to [0, 1] floats (fix 3)
    norm_mean = 0.485
    norm_std = 0.229

    feature_map_size = 7      # set by the model at init

    # Paths
    data_dir = "data"
    series_dir = "series"
    segmentation_dir = "segmentations"
    out_dir = "runs/v1_fixed"
    memo_dir = "work/v1_memo"


# ---------------------------------------------------------------------------
# DICOM processing
# ---------------------------------------------------------------------------

def apply_dicom_windowing(img: np.ndarray, window_center: float, window_width: float) -> np.ndarray:
    img_min = window_center - window_width / 2
    img_max = window_center + window_width / 2
    img = np.clip(img, img_min, img_max)
    img = (img - img_min) / (img_max - img_min + 1e-7)
    return (img * 255).astype(np.uint8)


# v1 always treated CT series as CTA (the label file's Modality). The DICOM tag says
# "CT", so use the CTA window for CT directly.
CT_WINDOW = (50, 350)


def _normalize_percentile(img: np.ndarray) -> np.ndarray:
    p1, p99 = np.percentile(img, (1, 99))
    if p99 - p1 > 0:
        img = np.clip(img, p1, p99)
        return ((img - p1) / (p99 - p1) * 255).astype(np.uint8)
    return np.zeros_like(img, dtype=np.uint8)


def slice_selection(n_orig: int, n_out: int) -> np.ndarray:
    """Source slice index for each output slice (linspace down, edge-pad up)."""
    if n_orig >= n_out:
        return np.linspace(0, n_orig - 1, n_out).round().astype(int)
    return np.r_[np.arange(n_orig), np.full(n_out - n_orig, n_orig - 1)]


def source_to_output_slice(k: float, n_orig: int, n_out: int) -> Optional[int]:
    """Nearest output slice for a continuous source slice index."""
    sel = slice_selection(n_orig, n_out)
    if k < -0.5 or k > n_orig - 0.5:
        return None
    return int(np.argmin(np.abs(sel - k)))


def process_series(series_path: str):
    """Read a series through the test-mode loader and build the v1 input volume.

    Returns (volume (S, H, W) uint8, modality "CT"/"MR", acquisition Volume,
    frame map for localizers). Pixels and SOP UIDs come from the same frame
    records, so they cannot fall out of step (fix 8); multi-frame files are
    split with per-frame geometry (fix 11).
    """
    series = read_series(series_path, test_mode=True)
    acq, frame_map, _ = build_volume(series)
    modality = series.modality if series.modality in ("CT", "MR") else (
        "CT" if np.percentile(acq.array, 1) < -500 else "MR")
    slices = []
    for img in acq.array:
        if CFG.use_windowing and modality == "CT":
            img = apply_dicom_windowing(img, *CT_WINDOW)
        else:
            img = _normalize_percentile(img)
        slices.append(cv2.resize(img, (CFG.image_size, CFG.image_size)))
    vol = np.stack(slices)
    sel = slice_selection(len(vol), CFG.num_slices)
    return vol[sel], modality, acq, frame_map


def localizer_targets(records: List[LocalizerRecord], acq: Volume, frame_map, fm: int
                      ) -> List[Tuple[int, float, float]]:
    """(output slice, x, y) on the fm × fm feature grid for every localizer (fix 4)."""
    K, J, I = acq.array.shape
    out = []
    for rec in records:
        try:
            p = localizer_to_lps(rec, frame_map)
        except KeyError:
            continue
        i, j, k = patient_to_voxel(p, acq.affine)
        s = source_to_output_slice(k, K, CFG.num_slices)
        if s is None:
            continue
        # pixel centres: (x + 0.5) * fm / width - 0.5
        out.append((s, (i + 0.5) * fm / I - 0.5, (j + 0.5) * fm / J - 0.5))
    return out


def build_localizer_heatmap(points, fm: int, num_slices: int, sigma: float) -> np.ndarray:
    heatmap = np.zeros((num_slices, fm, fm), dtype=np.float32)
    yy, xx = np.mgrid[:fm, :fm]
    for s, cx, cy in points:
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        heatmap[s] = np.maximum(heatmap[s], g)
    return heatmap


def seg_targets(mask_path: Optional[str], acq: Volume, fm: int) -> Optional[np.ndarray]:
    """(S, 13, fm, fm) one-hot vessel targets on the same slices as the input."""
    if not mask_path:
        return None
    mask, _ = align_mask_to_image(load_nifti_lps(mask_path), acq,
                                  load_nifti_lps(image_path_for_mask(mask_path), dtype=np.float32))
    if mask is None:
        return None
    sel = slice_selection(mask.array.shape[0], CFG.num_slices)
    out = np.zeros((CFG.num_slices, CFG.num_seg_classes, fm, fm), dtype=np.float32)
    for n, k in enumerate(sel):
        sl = cv2.resize(mask.array[k].astype(np.int16), (fm, fm), interpolation=cv2.INTER_NEAREST)
        for nifti_label, col in SEGMENTATION_LABEL_MAPPING.items():
            out[n, col] = sl == nifti_label
    return out


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class AneurysmDataset(Dataset):
    def __init__(self, df: pd.DataFrame, localizers: Dict[str, List[LocalizerRecord]],
                 data_dir: str, mode: str = "train", seed: int = 0):
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.series_dir = self.data_dir / CFG.series_dir
        self.segmentation_dir = self.data_dir / CFG.segmentation_dir
        self.mode = mode
        self.localizers = localizers
        self.seed = seed
        self._rng = None

    def __len__(self):
        return len(self.df)

    def _augmenter(self) -> VolumeAugmenter:
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            self._rng = np.random.default_rng([self.seed, info.id if info else 0,
                                               torch.initial_seed() % 2**31])
        return VolumeAugmenter(rng=self._rng)

    def _prepared(self, series_id: str):
        """Deterministic per-series preprocessing, memoized on disk."""
        fm = CFG.feature_map_size
        memo = os.path.join(CFG.memo_dir, f"{CFG.num_slices}x{CFG.image_size}_fm{fm}", f"{series_id}.npz")
        if os.path.exists(memo):
            z = np.load(memo)
            seg = z["seg"] if z["has_seg"] else None
            return z["volume"], str(z["modality"]), seg, [tuple(p) for p in z["pts"]]
        volume, modality, acq, frame_map = process_series(str(self.series_dir / series_id))
        seg = seg_targets(find_mask_path(series_id, str(self.segmentation_dir)), acq, fm)
        pts = localizer_targets(self.localizers.get(series_id, []), acq, frame_map, fm)
        os.makedirs(os.path.dirname(memo), exist_ok=True)
        tmp = memo + ".tmp.npz"
        np.savez(tmp, volume=volume, modality=modality, has_seg=seg is not None,
                 seg=seg.astype(np.uint8) if seg is not None else np.zeros(0, np.uint8),
                 pts=np.array(pts, np.float64).reshape(-1, 3))
        os.replace(tmp, memo)
        return volume, modality, seg, pts

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        series_id = row[ID_COL]
        volume, modality, seg, pts = self._prepared(series_id)
        pts = [(int(s), x, y) for s, x, y in pts]
        fm = CFG.feature_map_size

        has_seg = seg is not None
        if seg is None:
            seg = np.zeros((CFG.num_slices, CFG.num_seg_classes, fm, fm), dtype=np.float32)
        seg = seg.astype(np.float32)
        attn = build_localizer_heatmap(pts, fm, CFG.num_slices,
                                       sigma=max(1.0, 10.0 * fm / CFG.image_size))
        present = float(row["Aneurysm Present"]) > 0.5
        has_attn = len(pts) > 0 or not present

        labels = row[LABEL_COLS].values.astype(np.float32)
        vol01 = volume.astype(np.float32) / 255.0

        # Fixes 1 and 2: one draw per volume, applied to image and targets alike.
        if self.mode == "train":
            p = self._augmenter().draw()
            vol01 = apply_intensity(p, apply_spatial(p, vol01))
            seg = apply_spatial(p, seg, is_label=True)
            if p.flip:
                seg = swap_lr_onehot(seg, channel_axis=1)
            attn = apply_spatial(p, attn)
            labels = apply_labels(p, labels)

        # Fix 3: one normalization.
        x = (vol01 - CFG.norm_mean) / CFG.norm_std

        meta = np.zeros(CFG.metadata_dim, np.float32)
        meta[0 if modality == "CT" else 1] = 1.0
        return {
            "volume": torch.from_numpy(np.ascontiguousarray(x[:, None])),   # (S, 1, H, W)
            "labels": torch.from_numpy(labels),
            "metadata": torch.from_numpy(meta),
            "series_id": series_id,
            "seg_target": torch.from_numpy(np.ascontiguousarray(seg)),
            "has_seg": has_seg,
            "attn_target": torch.from_numpy(np.ascontiguousarray(attn)),
            "has_attn": has_attn,
        }


# ---------------------------------------------------------------------------
# Model (unchanged structure; metadata input is the CT/MR flag)
# ---------------------------------------------------------------------------

class Attention3D(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(in_channels, in_channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels // 8, in_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.attention(x)


class FocalLoss(nn.Module):
    """Fix 7: alpha weights positives, 1 - alpha weights negatives."""

    def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha, self.gamma, self.reduction = alpha, gamma, reduction

    def forward(self, inputs, targets):
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        p = torch.sigmoid(inputs)
        pt = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * (1 - pt) ** self.gamma * bce
        return loss.mean() if self.reduction == "mean" else loss.sum()


class MultiModalAneurysmModel(nn.Module):
    def __init__(self, backbone_name="efficientnet_b2", num_classes=14, num_seg_classes=13,
                 dropout_rate=0.3, pretrained=True):
        super().__init__()
        self.backbone_2d = timm.create_model(backbone_name, pretrained=pretrained, in_chans=1,
                                             num_classes=0, global_pool="")
        with torch.no_grad():
            feat = self.backbone_2d(torch.randn(1, 1, CFG.image_size, CFG.image_size))
            self.feature_channels = feat.shape[1]
            self.feature_size = feat.shape[-1]
            CFG.feature_map_size = self.feature_size

        self.seg_decoder = nn.Conv2d(self.feature_channels, num_seg_classes, 1)
        self.attn_head = nn.Sequential(nn.Conv2d(self.feature_channels, 1, 1), nn.Sigmoid())

        self.conv3d_1 = nn.Conv3d(self.feature_channels, 256, kernel_size=3, padding=1)
        self.bn3d_1 = nn.BatchNorm3d(256)
        self.conv3d_2 = nn.Conv3d(256, 128, kernel_size=3, padding=1)
        self.bn3d_2 = nn.BatchNorm3d(128)
        self.attention_1 = Attention3D(256)
        self.attention_2 = Attention3D(128)
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.metadata_fc = nn.Linear(CFG.metadata_dim, 32)
        self.classifier = nn.Sequential(
            nn.Linear(128 + 32, 512), nn.ReLU(inplace=True), nn.Dropout(dropout_rate),
            nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes),
        )
        for m in [self.conv3d_1, self.conv3d_2, self.seg_decoder, self.metadata_fc, *self.classifier]:
            if isinstance(m, (nn.Conv3d, nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _backbone_forward(self, slices):
        return self.backbone_2d(slices)

    def forward(self, volume, metadata):
        b, s = volume.shape[:2]
        slices = volume.view(b * s, *volume.shape[2:])
        feats = []
        for i in range(0, slices.shape[0], 16):
            chunk = slices[i: i + 16]
            feats.append(grad_checkpoint(self._backbone_forward, chunk, use_reentrant=False)
                         if self.training else self._backbone_forward(chunk))
        f2 = torch.cat(feats)
        seg_logits = self.seg_decoder(f2)
        attn_map = self.attn_head(f2)
        f2 = f2 * attn_map
        c, h, w = f2.shape[1:]
        f3 = f2.view(b, s, c, h, w).permute(0, 2, 1, 3, 4)
        x = self.attention_1(F.relu(self.bn3d_1(self.conv3d_1(f3))))
        x = self.attention_2(F.relu(self.bn3d_2(self.conv3d_2(x))))
        x = self.global_pool(x).view(b, -1)
        cls_logits = self.classifier(torch.cat([x, F.relu(self.metadata_fc(metadata))], dim=1))
        return {"cls_logits": cls_logits, "seg_logits": seg_logits, "attn_map": attn_map}


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

def _pos_weights_from_df(df: pd.DataFrame, device: torch.device) -> torch.Tensor:
    counts = df[LABEL_COLS].sum(axis=0).values.astype(np.float32)
    weights = np.clip((len(df) - counts) / (counts + 1e-8), 1.0, 50.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)


class Trainer:
    def __init__(self, model, train_loader, val_loader, device, out_dir: str, train_df: pd.DataFrame):
        self.model = model.to(device)
        self.raw_model = model
        self.train_loader, self.val_loader = train_loader, val_loader
        self.device = device
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.focal_loss = FocalLoss(CFG.focal_loss_alpha, CFG.focal_loss_gamma)
        self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=_pos_weights_from_df(train_df, device))
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.learning_rate,
                                           weight_decay=CFG.weight_decay)
        self.warmup_epochs = 5
        self.cosine = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2, eta_min=1e-6)
        self.use_amp = device.type == "cuda"
        # bf16 autocast (plan: hardware settings): fp16 overflowed to NaN at validation on real data.
        # bf16 has fp32's range, so no GradScaler is needed; it is kept, disabled, for the same code path.
        self.scaler = GradScaler("cuda", enabled=False)
        self.history = {"train_losses": [], "val_losses": [], "val_aucs": [], "val_scores": []}
        self.best_score = -1.0
        self.patience_counter = 0

    def _cls_loss(self, logits, labels):
        return 0.7 * self.focal_loss(logits, labels) + 0.3 * self.bce_loss(logits, labels)

    def _loss(self, out, batch):
        labels = batch["labels"].to(self.device)
        logits = out["cls_logits"].float()
        total = CFG.loss_weight_cls * self._cls_loss(logits, labels)
        has_seg = batch["has_seg"].to(self.device).bool()
        if has_seg.any():
            tgt = batch["seg_target"].to(self.device)
            B, S = tgt.shape[:2]
            m = has_seg[:, None].expand(-1, S).reshape(B * S)
            total = total + CFG.loss_weight_seg * F.binary_cross_entropy_with_logits(
                out["seg_logits"].float()[m], tgt.reshape(B * S, *tgt.shape[2:])[m])
        has_attn = batch["has_attn"].to(self.device).bool()
        if has_attn.any():
            tgt = batch["attn_target"].to(self.device)
            B, S = tgt.shape[:2]
            m = has_attn[:, None].expand(-1, S).reshape(B * S)
            total = total + CFG.loss_weight_attn * F.mse_loss(
                out["attn_map"].float()[m], tgt.reshape(B * S, 1, *tgt.shape[2:])[m])
        return total

    def train_epoch(self) -> float:
        self.model.train()
        total, n = 0.0, 0
        for bi, batch in enumerate(self.train_loader):
            self.optimizer.zero_grad()
            with autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                out = self.model(batch["volume"].to(self.device), batch["metadata"].to(self.device))
            loss = self._loss(out, batch)
            if not torch.isfinite(loss):
                print(f"  WARNING: non-finite loss at batch {bi}, skipping")
                continue
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            total += loss.item()
            n += 1
            if bi % 10 == 0:
                print(f"  Batch {bi}/{len(self.train_loader)}  loss={loss.item():.4f}")
        return total / max(n, 1)

    @torch.no_grad()
    def predict(self) -> Tuple[pd.DataFrame, float]:
        self.model.eval()
        preds, labels, uids, loss_sum = [], [], [], 0.0
        for batch in self.val_loader:
            y = batch["labels"].to(self.device)
            with autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                out = self.model(batch["volume"].to(self.device), batch["metadata"].to(self.device))
            logits = out["cls_logits"].float()
            loss_sum += float(self._cls_loss(logits, y))
            preds.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(y.cpu().numpy())
            uids += list(batch["series_id"])
        p, y = np.concatenate(preds), np.concatenate(labels)
        bad = ~np.isfinite(p).all(1)
        if bad.any():
            raise FloatingPointError(f"{bad.sum()} validation series have non-finite predictions, "
                                     f"e.g. {[u for u, b in zip(uids, bad) if b][:3]}")
        df = pd.DataFrame(p, columns=LABEL_COLS)
        df.insert(0, ID_COL, uids)
        for i, c in enumerate(LABEL_COLS):
            df[f"true::{c}"] = y[:, i]
        return df, loss_sum / max(len(self.val_loader), 1)

    def train(self):
        for epoch in range(CFG.num_epochs):
            print(f"\nEpoch {epoch + 1}/{CFG.num_epochs}\n" + "-" * 50)
            tr = self.train_epoch()
            val, vloss = self.predict()
            y = val[[f"true::{c}" for c in LABEL_COLS]].values
            p = val[LABEL_COLS].values
            score = competition_score(y, p)                 # fix 5
            aucs = per_class_auc(y, p)
            if epoch < self.warmup_epochs:
                for pg in self.optimizer.param_groups:
                    pg["lr"] = CFG.learning_rate * (epoch + 1) / self.warmup_epochs
            else:
                self.cosine.step()
            self.history["train_losses"].append(tr)
            self.history["val_losses"].append(vloss)
            self.history["val_aucs"].append(float(np.nanmean(aucs)))
            self.history["val_scores"].append(score)
            print(f"Train loss {tr:.4f}  Val loss {vloss:.4f}  Competition score {score:.4f}")
            best_path = os.path.join(self.out_dir, "best.pth")
            if score > self.best_score or not os.path.exists(best_path):
                self.best_score = score if np.isfinite(score) else self.best_score
                self.patience_counter = 0
                torch.save({"epoch": epoch, "model_state_dict": self.raw_model.state_dict(),
                            "score": score, "class_aucs": aucs.tolist()}, best_path)
                val.to_csv(os.path.join(self.out_dir, "oof.csv"), index=False)
                print(f"  -> new best (score {score:.4f})")
            else:
                self.patience_counter += 1
                if self.patience_counter >= CFG.patience:
                    print(f"Early stopping after {epoch + 1} epochs")
                    break
            with open(os.path.join(self.out_dir, "history.json"), "w") as f:
                json.dump({**self.history, "best_score": self.best_score}, f, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_fold(fold: int, train_df: pd.DataFrame, folds: pd.DataFrame, localizers, device, workers: int):
    fmap = dict(zip(folds[ID_COL], folds["fold"]))
    df = train_df[train_df[ID_COL].isin(fmap)].copy()
    df["fold"] = df[ID_COL].map(fmap)
    df = df[df["fold"] != HOLDOUT_FOLD]                    # held-out series never train or select
    tr, va = df[df["fold"] != fold], df[df["fold"] == fold]
    print(f"\nFold {fold}: train {len(tr)}, val {len(va)} "
          f"(val positive rate {va['Aneurysm Present'].mean():.3f})")
    model = MultiModalAneurysmModel(CFG.backbone, CFG.num_classes, CFG.num_seg_classes, CFG.dropout_rate,
                                    pretrained=CFG.pretrained)
    train_loader = DataLoader(AneurysmDataset(tr, localizers, CFG.data_dir, "train", seed=fold),
                              batch_size=CFG.batch_size, shuffle=True, num_workers=workers,
                              pin_memory=device.type == "cuda", drop_last=True, persistent_workers=workers > 0)
    val_loader = DataLoader(AneurysmDataset(va, localizers, CFG.data_dir, "val"),
                            batch_size=CFG.batch_size, shuffle=False, num_workers=workers,
                            pin_memory=device.type == "cuda")
    if device.type == "cuda":
        model = torch.compile(model)
    trainer = Trainer(model, train_loader, val_loader, device,
                      os.path.join(CFG.out_dir, f"fold{fold}"), tr)
    trainer.raw_model = getattr(model, "_orig_mod", model)
    trainer.train()
    return trainer.best_score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=CFG.data_dir)
    ap.add_argument("--folds", required=True, help="fold file from scripts/make_folds.py")
    ap.add_argument("--fold", default="0", help="fold index or 'all'")
    ap.add_argument("--out-dir", default=CFG.out_dir)
    ap.add_argument("--epochs", type=int, default=CFG.num_epochs)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--backbone", default=CFG.backbone)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--num-slices", type=int, default=CFG.num_slices)
    ap.add_argument("--image-size", type=int, default=CFG.image_size)
    ap.add_argument("--memo", default=CFG.memo_dir, help="where the decoded per-series inputs are kept")
    ap.add_argument("--patience", type=int, default=CFG.patience)
    ap.add_argument("--batch-size", type=int, default=CFG.batch_size,
                    help="v1 used 4 (~18 GB); 2 fits next to a v2 run on a 24 GB card")
    args = ap.parse_args()
    CFG.memo_dir, CFG.patience, CFG.batch_size = args.memo, args.patience, args.batch_size
    CFG.data_dir, CFG.out_dir, CFG.num_epochs = args.data_dir, args.out_dir, args.epochs
    CFG.backbone, CFG.num_slices, CFG.image_size = args.backbone, args.num_slices, args.image_size
    CFG.pretrained = not args.no_pretrained

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_df = load_labels(CFG.data_dir)
    localizers, stats = load_localizers(load_localizer_table(CFG.data_dir))
    print(f"Localizers: {stats}")                           # fix 10: rows should equal points
    if stats["rows_failed"]:
        raise SystemExit(f"{stats['rows_failed']} localizer rows failed to parse")
    folds = load_folds(args.folds)
    fold_ids = sorted(f for f in folds["fold"].unique() if f != HOLDOUT_FOLD) if args.fold == "all" \
        else [int(args.fold)]
    scores = {f: run_fold(f, train_df, folds, localizers, device, args.workers) for f in fold_ids}
    print("\nBest competition score per fold:", scores)
    print("Score the out-of-fold predictions with: python scripts/evaluate.py --run "
          f"v1='{CFG.out_dir}/fold*/oof.csv' --data-dir {CFG.data_dir}")


if __name__ == "__main__":
    main()
