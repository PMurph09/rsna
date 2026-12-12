"""Predict the held-out post-challenge series once, with the final model.

    python scripts/predict_holdout.py --data-dir rsna-2026-intracranial-aneurysm-detection --cache cache \\
        --folds work/folds.csv --checkpoints 'runs/v2_final/fold*/best.pth' --out runs/v2_final/holdout.csv

Averages the fold models (and TTA views) on every series with fold == -1. The
cache holds the same preprocessing `aneurysm.inference.Predictor` runs on raw
DICOM, so this is the inference path minus re-reading the files. Score the
output with scripts/evaluate.py; do not tune anything on it.
"""

from __future__ import annotations

import argparse
import glob
import os

import _common  # noqa: F401
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from aneurysm.constants import ID_COL, LABEL_COLS
from aneurysm.data import load_labels
from aneurysm.dataset import AneurysmCacheDataset
from aneurysm.inference import load_checkpoint
from aneurysm.splits import HOLDOUT_FOLD, load_folds
from aneurysm.tta import predict_probs

FALLBACK = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--folds", default="work/folds.csv")
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--tta", nargs="+", default=["none", "lr"])
    ap.add_argument("--readout", choices=["classifier", "heatmap"], default=None,
                    help="override the checkpoints' own readout (ModelConfig.readout)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = [p for pat in args.checkpoints for p in sorted(glob.glob(pat))]
    if not ckpts:
        raise SystemExit("no checkpoints match")
    folds = load_folds(args.folds)
    labels = load_labels(args.data_dir)
    hold = labels.merge(folds[[ID_COL, "fold"]], on=ID_COL)
    hold = hold[hold["fold"] == HOLDOUT_FOLD]
    cached = hold[ID_COL].map(lambda u: os.path.exists(os.path.join(args.cache, u, "meta.json"))).values
    missing = hold.loc[~cached, ID_COL].tolist()
    if missing:
        print(f"{len(missing)} held-out series could not be preprocessed; they get the inference fallback "
              f"({FALLBACK}) as aneurysm.inference.kaggle_predict_fn would give them: {missing}")
    hold = hold[cached]

    acc = None
    for p in ckpts:
        model, dcfg = load_checkpoint(p, device)
        dcfg.cache_dir = args.cache
        loader = DataLoader(AneurysmCacheDataset(hold, dcfg, train=False), batch_size=1,
                            num_workers=args.workers, pin_memory=device.type == "cuda")
        preds, uids = [], []
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for b in loader:
                x, meta = b["x"].to(device, non_blocking=True), b["meta"].to(device, non_blocking=True)
                preds.append(predict_probs(model, x, meta, args.tta, args.readout).float().cpu().numpy())
                uids += list(b["series_uid"])
        pr = np.concatenate(preds)
        acc = pr if acc is None else acc + pr
        print(f"{p}: {len(uids)} series")
        del model
    df = pd.DataFrame(acc / len(ckpts), columns=LABEL_COLS)
    df.insert(0, ID_COL, uids)
    if missing:
        fb = pd.DataFrame(FALLBACK, index=range(len(missing)), columns=LABEL_COLS)
        fb.insert(0, ID_COL, missing)
        df = pd.concat([df, fb], ignore_index=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} held-out series, {len(ckpts)} models x {len(args.tta)} views -> {args.out}")


if __name__ == "__main__":
    main()
