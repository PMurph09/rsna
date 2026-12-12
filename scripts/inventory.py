"""Inventory every series from its headers.

    python scripts/inventory.py --data-dir rsna-2026-intracranial-aneurysm-detection --out work/inventory.csv

Writes the inventory CSV (modality, orientation, slice count, spacing, gaps,
tilt, multi-frame files and where their geometry lives, read failures, and a
keep/fix/exclude proposal per series) and figures/inventory.png.
"""

from __future__ import annotations

import argparse
import os

import _common  # noqa: F401
import pandas as pd

from aneurysm.data import load_labels
from aneurysm.inventory import inventory_series, series_dirs


def _one(args):
    uid, path = args
    return inventory_series(path, uid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="work/inventory.csv")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=None, help="first N series only")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args()

    labels = load_labels(args.data_dir)
    dirs = series_dirs(os.path.join(args.data_dir, "series"))
    missing = sorted(set(labels["SeriesInstanceUID"]) - set(dirs))
    if missing:
        print(f"warning: {len(missing)} series in the label file have no folder, e.g. {missing[:2]}")
    items = [(u, dirs[u]) for u in labels["SeriesInstanceUID"] if u in dirs][: args.limit]
    rows = _common.parallel_map(_one, items, args.workers)
    inv = pd.DataFrame(rows).merge(labels[["SeriesInstanceUID", "Modality", "Site_ID", "holdout"]],
                                   on="SeriesInstanceUID", how="left")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    inv.to_csv(args.out, index=False)

    print(f"{len(inv)} series -> {args.out}")
    print(inv["decision"].value_counts().to_string())
    if "orientation" in inv:
        print(pd.crosstab(inv["Modality"], inv["orientation"].fillna("unreadable")).to_string())
    if "multiframe_files" in inv:
        mf = inv[inv["multiframe_files"].fillna(0) > 0]
        print(f"series with multi-frame files: {len(mf)} (sites: {mf['Site_ID'].value_counts().to_dict()})")
    ex = inv[inv["decision"] == "exclude"]
    if len(ex):
        print("excluded:\n" + ex["reason"].value_counts().head(15).to_string())

    from aneurysm.viz import plot_inventory
    print(plot_inventory(inv, os.path.join(args.figures, "inventory.png")))


if __name__ == "__main__":
    main()
