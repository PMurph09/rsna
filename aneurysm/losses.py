"""Losses: each does what it's meant to.

* classification: class-weighted BCE (default) or class-balanced focal loss with
  alpha applied to positives and 1 - alpha to negatives
* vessel segmentation: soft Dice + BCE, only on series that have a mask
* heatmap: balanced BCE: the mean over positive cells (target > 0.05, weighted
  by the target) plus the mean over the rest, so the ~0.01% positive cells carry
  half the loss. A plain positive weight (20x) let the head collapse to all-zero
  on real data. Applied on series with localizers and on negatives (only the
  background term); skipped for positives that lack localizers
* subtype: cross-entropy (CTA / MRA / T2 / T1 post)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import LABEL_COLS, PRESENCE_IDX


@dataclass
class LossConfig:
    cls: str = "bce"                  # "bce" or "focal"
    pos_weight_clip: float = 50.0
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    w_seg: float = 0.2                # few series have masks: keep it low
    w_hm: float = 0.5
    hm_pos_threshold: float = 0.05
    hm_loss: str = "balanced"         # "balanced" (BCE) or "centernet" (penalty-reduced focal loss)
    hm_focal_alpha: float = 2.0
    hm_focal_beta: float = 4.0
    presence_weight: float = 5.0      # the metric weights presence 13x; BCE weighted it 1/14
    w_subtype: float = 0.1


def pos_weights(df: pd.DataFrame, clip: float = 50.0) -> torch.Tensor:
    y = df[LABEL_COLS].values.astype(np.float64)
    pos = y.sum(0)
    neg = len(y) - pos
    return torch.tensor(np.clip(neg / np.maximum(pos, 1.0), 1.0, clip), dtype=torch.float32)


def focal_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float, gamma: float) -> torch.Tensor:
    """Class-balanced focal loss: alpha for positives, (1 - alpha) for negatives."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (alpha_t * (1 - pt) ** gamma * bce).mean()


def dice_bce(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """logits/target: (N, 13, ...). Dice per sample and class, averaged, plus BCE."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits).flatten(2)
    t = target.flatten(2)
    inter = (p * t).sum(-1)
    denom = p.sum(-1) + t.sum(-1)
    dice = 1 - (2 * inter + eps) / (denom + eps)
    return bce + dice.mean()


def heatmap_loss(logits: torch.Tensor, target: torch.Tensor, pos_threshold: float = 0.05) -> torch.Tensor:
    """Balanced BCE: mean over positive cells (target-weighted) + mean over background cells."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pos = target > pos_threshold
    neg_term = bce[~pos].mean() if (~pos).any() else bce.sum() * 0
    if not pos.any():
        return neg_term
    w = target[pos]
    return neg_term + (bce[pos] * w).sum() / w.sum()


def centernet_heatmap_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0,
                           beta: float = 4.0, peak_min: float = 0.5) -> torch.Tensor:
    """Penalty-reduced focal loss (CenterNet, Zhou et al. 2019), per series, normalized by its peaks.

    Positives are the local maxima of the target (one cell per aneurysm). Every other cell is a
    negative whose penalty is reduced by (1 - target)^beta near a peak, so firing *at* the aneurysm
    is rewarded and firing on a vessel 10 mm away costs nearly full price: the balanced BCE
    averaged negatives over ~500k cells, which made "light up every vessel" a cheap optimum.
    logits, target: (B, P, h, w).
    """
    logits, target = logits.float(), target.float()
    pooled = F.max_pool3d(target[:, None], 3, stride=1, padding=1)[:, 0]
    pos = (target >= pooled) & (target >= peak_min)
    logp = F.logsigmoid(logits)
    log1mp = F.logsigmoid(-logits)
    p = torch.sigmoid(logits)
    pos_l = -((1 - p) ** alpha) * logp * pos
    neg_l = -((1 - target) ** beta) * (p ** alpha) * log1mp * (~pos)
    n_pos = pos.flatten(1).sum(1).clamp(min=1).float()
    return ((pos_l.flatten(1).sum(1) + neg_l.flatten(1).sum(1)) / n_pos).mean()


class MultiTaskLoss(nn.Module):
    def __init__(self, cfg: LossConfig, pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else torch.ones(14))

    def classification(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        if self.cfg.cls == "focal":
            return focal_loss(logits, labels, self.cfg.focal_alpha, self.cfg.focal_gamma)
        per = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=self.pos_weight, reduction="none")
        w = torch.ones(per.shape[1], device=per.device)
        w[PRESENCE_IDX] = self.cfg.presence_weight
        return (per * w).sum(1).mean() / w.sum()

    def forward(self, out: Dict[str, Optional[torch.Tensor]], batch: Dict[str, torch.Tensor]):
        labels = batch["labels"].float()
        parts: Dict[str, torch.Tensor] = {"cls": self.classification(out["cls_logits"], labels)}
        total = parts["cls"]

        if out.get("seg_logits") is not None and self.cfg.w_seg > 0:
            m = batch["has_seg"].bool()
            if m.any():
                seg = dice_bce(out["seg_logits"][m].float(), batch["seg"][m].float())
                parts["seg"] = seg
                total = total + self.cfg.w_seg * seg

        if out.get("hm_logits") is not None and self.cfg.w_hm > 0:
            m = batch["has_hm"].bool()
            if m.any():
                if self.cfg.hm_loss == "centernet":
                    hm = centernet_heatmap_loss(out["hm_logits"][m], batch["hm"][m],
                                                self.cfg.hm_focal_alpha, self.cfg.hm_focal_beta)
                else:
                    hm = heatmap_loss(out["hm_logits"][m].float(), batch["hm"][m].float(), self.cfg.hm_pos_threshold)
                parts["hm"] = hm
                total = total + self.cfg.w_hm * hm

        if out.get("subtype_logits") is not None and self.cfg.w_subtype > 0:
            sub = batch["subtype"].long()
            if (sub >= 0).any():
                st = F.cross_entropy(out["subtype_logits"].float(), sub, ignore_index=-1)
                parts["subtype"] = st
                total = total + self.cfg.w_subtype * st

        parts["total"] = total
        return total, parts
