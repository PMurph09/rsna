"""Training loop for one fold.

bf16 autocast on CUDA (no GradScaler), channels-last, gradient checkpointing in
the model, batch 2 with accumulation 4, AdamW with warmup + cosine per optimizer
step, early stopping and checkpoint choice on the competition metric. Writes:

runs/<name>/fold<k>/
    best.pth             model state + configs + epoch + score
    last.pth             the same, for the last finished epoch (diagnostics, resuming)
    history.json         per-epoch losses, score, per-class AUCs, lr, time
    oof.csv              out-of-fold predictions of the best epoch (with TTA if enabled)
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .constants import ID_COL, LABEL_COLS, SHORT_NAMES
from .losses import LossConfig, MultiTaskLoss
from .metrics import competition_score, per_class_auc
from .tta import predict_probs


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 2                                  # recorded only; the DataLoader sets it
    accum_steps: int = 4
    lr_backbone: float = 1e-4
    lr_head: float = 3e-4
    weight_decay: float = 1e-4
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    patience: int = 8
    bf16: bool = True
    compile: bool = False
    val_tta: Sequence[str] = ("none",)
    max_train_steps_per_epoch: Optional[int] = None      # for quick trials and timing
    max_val_batches: Optional[int] = None
    seed: int = 42                                       # recorded only; seeded by the caller
    log_every: int = 20


def seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to_device(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, (list, tuple)) and v and isinstance(v[0], bool):
            out[k] = torch.tensor(v, device=device)
        else:
            out[k] = v
    return out


class Trainer:
    def __init__(self, model: torch.nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                 device: torch.device, out_dir: str, cfg: TrainConfig, loss_cfg: LossConfig,
                 pos_weight: Optional[torch.Tensor] = None, extra_meta: Optional[dict] = None):
        self.model = model.to(device)
        self.raw_model = model
        self.train_loader, self.val_loader = train_loader, val_loader
        self.device, self.cfg = device, cfg
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.loss_fn = MultiTaskLoss(loss_cfg, pos_weight).to(device)
        self.loss_cfg = loss_cfg
        self.extra_meta = extra_meta or {}

        bb = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
        hd = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            [{"params": bb, "lr": cfg.lr_backbone}, {"params": hd, "lr": cfg.lr_head}],
            weight_decay=cfg.weight_decay)
        steps_per_epoch = cfg.max_train_steps_per_epoch or len(train_loader)
        self.total_steps = max(1, math.ceil(steps_per_epoch / cfg.accum_steps) * cfg.epochs)
        warm = max(1, int(cfg.warmup_frac * self.total_steps))

        def lr_lambda(step):
            if step < warm:
                return (step + 1) / warm
            t = (step - warm) / max(1, self.total_steps - warm)
            return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        self.amp = cfg.bf16 and device.type == "cuda"
        if cfg.compile and device.type == "cuda":
            self.model = torch.compile(self.model)
        self.history: List[Dict[str, object]] = []
        self.best_score = -1.0
        self.bad_epochs = 0

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        sums: Dict[str, float] = {}
        n = 0
        self.optimizer.zero_grad(set_to_none=True)
        limit = self.cfg.max_train_steps_per_epoch
        t0 = time.perf_counter()
        for step, batch in enumerate(self.train_loader):
            if limit is not None and step >= limit:
                break
            b = _to_device(batch, self.device)
            with self._autocast():
                out = self.model(b["x"], b["meta"])
            loss, parts = self.loss_fn(out, b)
            if not torch.isfinite(loss):
                print(f"  non-finite loss at step {step}; batch skipped ({b['series_uid']})")
                self.optimizer.zero_grad(set_to_none=True)
                continue
            (loss / self.cfg.accum_steps).backward()
            if (step + 1) % self.cfg.accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            n += 1
            if step % self.cfg.log_every == 0:
                print(f"  ep {epoch} step {step}  " + "  ".join(f"{k}={float(v.detach()):.4f}" for k, v in parts.items()))
        res = {f"train_{k}": v / max(n, 1) for k, v in sums.items()}
        res["train_time_s"] = time.perf_counter() - t0
        res["train_steps"] = n
        return res

    @torch.no_grad()
    def predict(self, loader: DataLoader, flips: Sequence[str] = ("none",),
                max_batches: Optional[int] = None) -> pd.DataFrame:
        self.model.eval()
        rows, uids, labels = [], [], []
        for bi, batch in enumerate(loader):
            if max_batches is not None and bi >= max_batches:
                break
            b = _to_device(batch, self.device)
            with self._autocast():
                p = predict_probs(self.model, b["x"], b["meta"], flips)
            rows.append(p.float().cpu().numpy())
            labels.append(b["labels"].cpu().numpy())
            uids += list(b["series_uid"])
        pred = np.concatenate(rows) if rows else np.zeros((0, 14))
        lab = np.concatenate(labels) if labels else np.zeros((0, 14))
        df = pd.DataFrame(pred, columns=LABEL_COLS)
        df.insert(0, ID_COL, uids)
        for i, c in enumerate(LABEL_COLS):
            df[f"true::{c}"] = lab[:, i]
        return df

    @staticmethod
    def score_frame(df: pd.DataFrame) -> Dict[str, object]:
        y = df[[f"true::{c}" for c in LABEL_COLS]].values
        p = df[LABEL_COLS].values
        aucs = per_class_auc(y, p)
        return {"score": competition_score(y, p),
                "per_class_auc": {SHORT_NAMES[i]: float(a) for i, a in enumerate(aucs)}}

    def _save(self, path: str, epoch: int, score: float) -> None:
        torch.save({
            "model_state_dict": self.raw_model.state_dict(),
            "model_cfg": asdict(self.raw_model.cfg) if hasattr(self.raw_model, "cfg") else None,
            "train_cfg": asdict(self.cfg), "loss_cfg": asdict(self.loss_cfg),
            "epoch": epoch, "score": score, **self.extra_meta,
        }, path)

    def fit(self) -> float:
        for epoch in range(self.cfg.epochs):
            rec: Dict[str, object] = {"epoch": epoch}
            rec.update(self.train_epoch(epoch))
            t0 = time.perf_counter()
            val = self.predict(self.val_loader, self.cfg.val_tta, self.cfg.max_val_batches)
            s = self.score_frame(val)
            rec.update(val_score=s["score"], val_auc=s["per_class_auc"],
                       val_time_s=time.perf_counter() - t0,
                       lr=[g["lr"] for g in self.optimizer.param_groups])
            if self.device.type == "cuda":
                rec["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            self.history.append(rec)
            print(f"epoch {epoch}: val score {s['score']:.4f}  train cls {rec.get('train_cls', float('nan')):.4f}")
            best_path = os.path.join(self.out_dir, "best.pth")
            # Keep the first epoch even if its score is undefined (a tiny fold with one class).
            improved = (np.isfinite(s["score"]) and s["score"] > self.best_score) or not os.path.exists(best_path)
            if improved:
                self.best_score = float(s["score"]) if np.isfinite(s["score"]) else self.best_score
                self.bad_epochs = 0
                self._save(best_path, epoch, self.best_score)
                val.to_csv(os.path.join(self.out_dir, "oof.csv"), index=False)
            else:
                self.bad_epochs += 1
            self._save(os.path.join(self.out_dir, "last.pth"), epoch, float(s["score"]))
            with open(os.path.join(self.out_dir, "history.json"), "w") as f:
                json.dump({"history": self.history, "best_score": self.best_score}, f, indent=1)
            if self.bad_epochs >= self.cfg.patience:
                print(f"early stop at epoch {epoch}")
                break
        return self.best_score
