"""One command trains a fold.

    python scripts/train_fold.py --data-dir rsna-2026-intracranial-aneurysm-detection --cache cache \
        --folds work/folds.csv --fold 0 --name v2_final

Ablation switches (one change at a time, same folds):
    --image-size 256|320|384      crop resolution across the same box
    --context 0                   single slice instead of 2.5D
    --no-seg / --no-heatmap       auxiliary heads off (each separately)
    --pool avg                    average pooling only
    --ct-windows vessel soft wide CTA: several windows as channels
    --val-tta none lr             TTA on validation
    --no-subtype                  modality-subtype head off
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

import _common  # noqa: F401
import torch
from torch.utils.data import DataLoader

from aneurysm.cache import verify_entry
from aneurysm.constants import ID_COL
from aneurysm.crop import CropSpec
from aneurysm.data import load_labels
from aneurysm.dataset import AneurysmCacheDataset, DataConfig
from aneurysm.losses import LossConfig, pos_weights
from aneurysm.model import AneurysmNetV2, ModelConfig
from aneurysm.splits import HOLDOUT_FOLD, load_folds
from aneurysm.trainer import TrainConfig, Trainer, seed_everything


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--folds", default="work/folds.csv")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--name", default="v2_final")
    ap.add_argument("--runs", default="runs")
    # data
    ap.add_argument("--image-size", type=int, default=320)
    ap.add_argument("--position-stride", type=int, default=2)
    ap.add_argument("--context", type=int, default=1)
    ap.add_argument("--ct-windows", nargs="+", default=["vessel"])
    ap.add_argument("--no-augment", action="store_true")
    # model
    ap.add_argument("--backbone", default="efficientnet_b3")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--pool", choices=["avg", "avgmax"], default="avgmax")
    ap.add_argument("--no-seg", action="store_true")
    ap.add_argument("--no-heatmap", action="store_true")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--no-subtype", action="store_true")
    ap.add_argument("--freeze-bn", action="store_true")
    ap.add_argument("--chunk", type=int, default=16)
    # loss
    ap.add_argument("--cls-loss", choices=["bce", "focal"], default="bce")
    ap.add_argument("--w-seg", type=float, default=0.2)
    ap.add_argument("--w-hm", type=float, default=0.5)
    ap.add_argument("--hm-loss", choices=["balanced", "centernet"], default="balanced")
    ap.add_argument("--readout", choices=["classifier", "heatmap"], default="classifier",
                    help="how validation (checkpoint selection) and later inference read out probabilities")
    ap.add_argument("--w-subtype", type=float, default=0.1)
    ap.add_argument("--presence-weight", type=float, default=5.0)
    # training
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--val-tta", nargs="+", default=["none"])
    ap.add_argument("--max-steps", type=int, default=None, help="cap steps per epoch (quick trial/timing)")
    ap.add_argument("--max-val-batches", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-verify", action="store_true", help="skip cache hash verification")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    seed_everything(args.seed + args.fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    labels = load_labels(args.data_dir)
    folds = load_folds(args.folds)
    cached = {d for d in os.listdir(args.cache) if os.path.exists(os.path.join(args.cache, d, "meta.json"))}
    df = labels.merge(folds[[ID_COL, "fold"]], on=ID_COL)
    df = df[df["fold"] != HOLDOUT_FOLD]                    # the held-out test set never trains or selects
    n_before = len(df)
    df = df[df[ID_COL].isin(cached)]
    if len(df) < n_before:
        print(f"warning: {n_before - len(df)} series in the folds are not cached and are left out")

    spec = CropSpec.load(os.path.join(args.cache, "crop_spec.json"))
    if not args.skip_verify:
        bad = [u for u in df[ID_COL] if not all(verify_entry(args.cache, u, spec).values())]
        if bad:
            raise SystemExit(f"{len(bad)} cache entries fail hash/version/spec checks, e.g. {bad[:3]}; "
                             "rebuild the cache")

    tr, va = df[df["fold"] != args.fold], df[df["fold"] == args.fold]
    dcfg = DataConfig(cache_dir=args.cache, image_size=args.image_size, position_stride=args.position_stride,
                      context=args.context, ct_windows=tuple(args.ct_windows), augment=not args.no_augment)
    mcfg = ModelConfig(backbone=args.backbone, pretrained=not args.no_pretrained, in_chans=dcfg.in_chans, readout=args.readout,
                       pool=args.pool, use_seg_head=not args.no_seg, use_heatmap_head=not args.no_heatmap,
                       heatmap_gate=not (args.no_gate or args.no_heatmap), use_subtype_head=not args.no_subtype,
                       freeze_backbone_bn=args.freeze_bn, chunk_size=args.chunk)
    lcfg = LossConfig(cls=args.cls_loss, w_seg=args.w_seg, w_hm=args.w_hm, w_subtype=args.w_subtype, hm_loss=args.hm_loss,
                      presence_weight=args.presence_weight)
    tcfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, accum_steps=args.accum,
                       lr_backbone=args.lr_backbone, lr_head=args.lr_head, patience=args.patience,
                       bf16=not args.no_bf16, compile=args.compile,
                       val_tta=tuple(args.val_tta), max_train_steps_per_epoch=args.max_steps,
                       max_val_batches=args.max_val_batches, seed=args.seed)

    kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
              persistent_workers=args.workers > 0)
    train_loader = DataLoader(AneurysmCacheDataset(tr, dcfg, train=True, seed=args.seed + args.fold),
                              batch_size=args.batch_size, shuffle=True, drop_last=True, **kw)
    val_loader = DataLoader(AneurysmCacheDataset(va, dcfg, train=False), batch_size=args.batch_size,
                            shuffle=False, **kw)
    model = AneurysmNetV2(mcfg)
    if device.type == "cuda" and mcfg.channels_last:
        model.backbone.to(memory_format=torch.channels_last)     # 2D weights only (Conv3d can't)
    out_dir = os.path.join(args.runs, args.name, f"fold{args.fold}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({"args": vars(args), "data": asdict(dcfg), "model": asdict(mcfg), "loss": asdict(lcfg),
                   "train": asdict(tcfg), "crop_spec": asdict(spec)}, f, indent=1, default=str)
    print(f"fold {args.fold}: train {len(tr)}, val {len(va)}; in_chans={dcfg.in_chans}; device={device}")
    trainer = Trainer(model, train_loader, val_loader, device, out_dir, tcfg, lcfg,
                      pos_weight=pos_weights(tr, lcfg.pos_weight_clip), extra_meta={"data_cfg": asdict(dcfg), "crop_spec": asdict(spec)})
    best = trainer.fit()
    print(f"best competition score on fold {args.fold}: {best:.4f}  ->  {out_dir}")
    return best


if __name__ == "__main__":
    main()
