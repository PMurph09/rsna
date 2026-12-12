"""Grouped, stratified 5-fold split. Run once; the file is never regenerated.

    python scripts/make_folds.py --data-dir rsna-2026-intracranial-aneurysm-detection --out work/folds.csv

Groups by PatientGroupID; stratifies by modality and aneurysm presence. The
post-challenge series (SITE_19..SITE_21) get fold -1: the held-out test set.
"""

from __future__ import annotations

import argparse
import os

import _common  # noqa: F401

from aneurysm.data import load_labels
from aneurysm.splits import HOLDOUT_FOLD, assign_folds, check_no_group_leak, fold_table, save_folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="work/folds.csv")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args()

    labels = load_labels(args.data_dir)
    folds = assign_folds(labels, args.n_splits, args.seed)
    assert check_no_group_leak(folds["PatientGroupID"], folds["fold"])
    save_folds(args.out, folds, overwrite=args.overwrite)
    cv = folds[folds["fold"] != HOLDOUT_FOLD]
    print(f"{len(folds)} series: {len(cv)} in {args.n_splits} folds ({cv['PatientGroupID'].nunique()} patients), "
          f"{len(folds) - len(cv)} held out "
          f"({folds.attrs.get('moved_to_holdout', 0)} challenge-era series moved there to keep patients whole) "
          f"-> {args.out}")
    print(fold_table(folds).to_string(index=False))

    from aneurysm.viz import plot_fold_balance
    print(plot_fold_balance(folds, os.path.join(args.figures, "fold_balance.png")))


if __name__ == "__main__":
    main()
