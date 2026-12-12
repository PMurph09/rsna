"""v2 network.

Same structure as v1 (2D backbone per slice -> 3D aggregation -> classifier with
a metadata branch, plus auxiliary vessel and attention heads), with these changes:

* multi-scale backbone features (timm features_only, strides 4-32)
* a small FPN-style decoder at 1/4 resolution feeding the vessel head (13
  arteries) and the aneurysm heatmap head
* the heatmap gates the deep features residually, f * (1 + a), so a wrong map
  cannot zero them out
* 3D aggregation with GroupNorm (safe at batch 2-4) and SE attention, then
  average and max pooling concatenated (max keeps small lesions)
* metadata is only the CT/MR flag from the DICOM Modality tag; an auxiliary
  head predicts the subtype (CTA, MRA, T2, T1 post) from the image
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .constants import NUM_CLASSES, SUBTYPES


@dataclass
class ModelConfig:
    backbone: str = "efficientnet_b3"
    pretrained: bool = True
    in_chans: int = 3
    decoder_channels: int = 64
    agg_channels: tuple = (256, 128)
    gn_groups: int = 16
    pool: str = "avgmax"               # "avg" or "avgmax" (ablation)
    use_seg_head: bool = True          # ablation: auxiliary heads on/off
    use_heatmap_head: bool = True
    heatmap_gate: bool = True
    use_subtype_head: bool = True
    dropout: float = 0.3
    chunk_size: int = 16               # slices per backbone call
    grad_checkpoint: bool = True
    freeze_backbone_bn: bool = False
    channels_last: bool = True
    # How probabilities are read out (aneurysm.tta.readout_probs): "classifier" (the pooled head) or
    # "heatmap" (presence = heatmap peak, each location = its classifier probability x that peak).
    readout: str = "classifier"
    meta_dim: int = 2


def _gn(c: int, groups: int) -> nn.GroupNorm:
    g = groups
    while c % g:
        g //= 2
    return nn.GroupNorm(max(g, 1), c)


class SE3d(nn.Module):
    def __init__(self, c: int, r: int = 8):
        super().__init__()
        self.fc1 = nn.Conv3d(c, max(c // r, 4), 1)
        self.fc2 = nn.Conv3d(max(c // r, 4), c, 1)

    def forward(self, x):
        w = F.adaptive_avg_pool3d(x, 1)
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(w), inplace=True)))


class FPNDecoder(nn.Module):
    """Top-down feature pyramid ending at stride 4."""

    def __init__(self, in_channels: List[int], ch: int, groups: int):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c, ch, 1) for c in in_channels])
        self.smooth = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), _gn(ch, groups),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(ch, ch, 3, padding=1, bias=False), _gn(ch, groups),
                                    nn.ReLU(inplace=True))

    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        x = self.lateral[-1](feats[-1])
        for lat, f in zip(reversed(self.lateral[:-1]), reversed(feats[:-1])):
            x = F.interpolate(x, size=f.shape[-2:], mode="nearest") + lat(f)
        return self.smooth(x)


class AneurysmNetV2(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.backbone = timm.create_model(
            cfg.backbone, pretrained=cfg.pretrained, features_only=True,
            out_indices=(1, 2, 3, 4), in_chans=cfg.in_chans,
        )
        chs = self.backbone.feature_info.channels()
        red = self.backbone.feature_info.reduction()
        assert red[0] == 4 and red[-1] == 32, f"unexpected reductions {red}"
        self.deep_channels = chs[-1]

        need_decoder = cfg.use_seg_head or cfg.use_heatmap_head
        self.decoder = FPNDecoder(chs, cfg.decoder_channels, cfg.gn_groups) if need_decoder else None
        self.seg_head = nn.Conv2d(cfg.decoder_channels, 13, 1) if cfg.use_seg_head else None
        self.hm_head = nn.Conv2d(cfg.decoder_channels, 1, 1) if cfg.use_heatmap_head else None
        if self.hm_head is not None:
            nn.init.constant_(self.hm_head.bias, -4.0)      # start near "no aneurysm"

        c1, c2 = cfg.agg_channels
        self.agg = nn.Sequential(
            nn.Conv3d(self.deep_channels, c1, 3, padding=1, bias=False), _gn(c1, cfg.gn_groups),
            nn.ReLU(inplace=True), SE3d(c1),
            nn.Conv3d(c1, c2, 3, padding=1, bias=False), _gn(c2, cfg.gn_groups),
            nn.ReLU(inplace=True), SE3d(c2),
        )
        pooled = c2 * (2 if cfg.pool == "avgmax" else 1)
        self.meta_fc = nn.Sequential(nn.Linear(cfg.meta_dim, 16), nn.ReLU(inplace=True))
        self.classifier = nn.Sequential(
            nn.Linear(pooled + 16, 512), nn.ReLU(inplace=True), nn.Dropout(cfg.dropout),
            nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(cfg.dropout),
            nn.Linear(256, NUM_CLASSES),
        )
        self.subtype_head = nn.Linear(pooled, len(SUBTYPES)) if cfg.use_subtype_head else None

        for m in [*self.agg.modules(), *self.classifier.modules(), *self.meta_fc.modules()]:
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # -- backbone BN handling -------------------------------------------------
    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.cfg.freeze_backbone_bn:
            for m in self.backbone.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    # -- per-chunk 2D pass ----------------------------------------------------
    def _slice_pass(self, x: torch.Tensor):
        if self.cfg.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        feats = self.backbone(x)
        deep = feats[-1]
        seg = hm = None
        if self.decoder is not None:
            d = self.decoder(feats)
            if self.seg_head is not None:
                seg = self.seg_head(d)
            if self.hm_head is not None:
                hm = self.hm_head(d)
                if self.cfg.heatmap_gate:
                    a = F.adaptive_max_pool2d(torch.sigmoid(hm.float()), deep.shape[-2:]).to(deep.dtype)
                    deep = deep * (1.0 + a)
        return deep, seg, hm

    def forward(self, x: torch.Tensor, meta: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        """x: (B, P, C, H, W); meta: (B, 2)."""
        B, P = x.shape[:2]
        flat = x.reshape(B * P, *x.shape[2:])
        deeps, segs, hms = [], [], []
        for i in range(0, flat.shape[0], self.cfg.chunk_size):
            chunk = flat[i: i + self.cfg.chunk_size]
            if self.training and self.cfg.grad_checkpoint:
                deep, seg, hm = checkpoint(self._slice_pass, chunk, use_reentrant=False)
            else:
                deep, seg, hm = self._slice_pass(chunk)
            deeps.append(deep)
            if seg is not None:
                segs.append(seg)
            if hm is not None:
                hms.append(hm)
        deep = torch.cat(deeps)                                    # (B*P, C, h, w)
        C, h, w = deep.shape[1:]
        f3 = deep.reshape(B, P, C, h, w).permute(0, 2, 1, 3, 4).contiguous()   # (B, C, P, h, w)
        z = self.agg(f3)
        pooled = F.adaptive_avg_pool3d(z, 1).flatten(1)
        if self.cfg.pool == "avgmax":
            pooled = torch.cat([pooled, F.adaptive_max_pool3d(z, 1).flatten(1)], dim=1)
        logits = self.classifier(torch.cat([pooled, self.meta_fc(meta)], dim=1))
        out: Dict[str, Optional[torch.Tensor]] = {"cls_logits": logits, "seg_logits": None,
                                                  "hm_logits": None, "subtype_logits": None}
        if segs:
            s = torch.cat(segs)
            out["seg_logits"] = s.reshape(B, P, 13, *s.shape[-2:]).permute(0, 2, 1, 3, 4)  # (B,13,P,h,w)
        if hms:
            m = torch.cat(hms)
            out["hm_logits"] = m.reshape(B, P, *m.shape[-2:])                              # (B,P,h,w)
        if self.subtype_head is not None:
            out["subtype_logits"] = self.subtype_head(pooled)
        return out
