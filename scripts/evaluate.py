"""One script scores everything on the same out-of-fold predictions.

    python scripts/evaluate.py --data-dir rsna-2026-intracranial-aneurysm-detection \
        --run v1=runs/v1_fixed/fold*/oof.csv --run v2=runs/v2_final/fold*/oof.csv \
        --inventory work/inventory.csv --out reports/v2_final

Each --run is name=glob of prediction CSVs (SeriesInstanceUID + 14 prediction
columns; labels come from dataset.csv). Reports, per run:
  * competition score, presence AUC, mean location AUC, presence PR AUC,
    sensitivity at fixed false-positive rates
  * the same per modality, per acquisition orientation, thick vs. thin slices,
    and per aneurysm size band (<3 mm vs >=3 mm, from size_grade in
    dataset_localizers.csv; every negative is in both bands)
  * the 20 worst false negatives and false positives (error review list)
Writes report.json, report.md and figures in --out.

The first run is the reference; series missing from any run are dropped from
all runs so the comparison is on identical series.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict

import _common  # noqa: F401
import numpy as np
import pandas as pd

from aneurysm.constants import ID_COL, LABEL_COLS, PRESENCE_IDX, SHORT_NAMES
from aneurysm.data import load_labels, series_size_band
from aneurysm.metrics import full_report, per_class_auc, subset_reports

CAVEATS = ("Folds are grouped by PatientGroupID. Some sites oversampled positives, so these numbers will not "
           "match real-world performance.")


def load_run(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no files match {pattern}")
    df = pd.concat([pd.read_csv(f)[[ID_COL] + LABEL_COLS] for f in files], ignore_index=True)
    dup = df[ID_COL].duplicated().sum()
    if dup:
        print(f"warning: {dup} duplicated series in {pattern}; averaging them")
        df = df.groupby(ID_COL, as_index=False)[LABEL_COLS].mean()
    return df


def subset_masks(base: pd.DataFrame, inv: pd.DataFrame | None, sizes: pd.DataFrame) -> Dict[str, np.ndarray]:
    g: Dict[str, np.ndarray] = {}
    for m in sorted(base["Modality"].dropna().unique()):
        g[f"modality: {m}"] = (base["Modality"] == m).values
    if inv is not None:
        x = base[[ID_COL]].merge(inv, on=ID_COL, how="left")
        for o in sorted(x["orientation"].dropna().unique()):
            g[f"orientation: {o}"] = (x["orientation"] == o).values
        thick = np.maximum(x["slice_spacing"].fillna(0), x["slice_thickness"].fillna(0)) > 2.0
        g["slices > 2 mm"] = thick.values
        g["slices <= 2 mm"] = (~thick).values
    x = base[[ID_COL, "Aneurysm Present"]].merge(sizes, on=ID_COL, how="left")
    neg = x["Aneurysm Present"].values == 0
    g["size < 3 mm (+ all negatives)"] = neg | (x["size_band"] == "<3 mm").values
    g["size >= 3 mm (+ all negatives)"] = neg | (x["size_band"] == ">=3 mm").values
    return g


def error_review(base: pd.DataFrame, pred: np.ndarray, n: int = 20) -> Dict[str, list]:
    y = base["Aneurysm Present"].values
    p = pred[:, PRESENCE_IDX]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    fn = pos[np.argsort(p[pos])][:n]
    fp = neg[np.argsort(-p[neg])][:n]

    def rows(idx):
        out = []
        for i in idx:
            r = base.iloc[i]
            locs = [SHORT_NAMES[c] for c in range(13) if r[LABEL_COLS[c]] == 1]
            top = int(np.argmax(pred[i, :13]))
            out.append({ID_COL: r[ID_COL], "Modality": r["Modality"], "p_present": float(p[i]),
                        "true_locations": ", ".join(locs), "top_predicted_location": SHORT_NAMES[top]})
        return out
    return {"false_negatives": rows(fn), "false_positives": rows(fp)}


def _md_table(rep: Dict[str, dict], keys) -> str:
    head = "| run | " + " | ".join(k.replace("_", " ") for k in keys) + " |"
    sep = "| --- |" + " --- |" * len(keys)
    lines = [head, sep]
    for name, r in rep.items():
        lines.append(f"| {name} | " + " | ".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k])
                                                for k in keys) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="name=glob of oof csv files")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--inventory", default="work/inventory.csv")
    ap.add_argument("--title", default="Out-of-fold evaluation")
    ap.add_argument("--out", default="reports/eval")
    ap.add_argument("--note", default=None, help="caption added to every figure")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    truth = load_labels(args.data_dir)
    runs = {}
    for spec in args.run:
        name, pattern = spec.split("=", 1)
        runs[name] = load_run(pattern)
    common = set(truth[ID_COL])
    for df in runs.values():
        common &= set(df[ID_COL])
    base = truth[truth[ID_COL].isin(common)].sort_values(ID_COL).reset_index(drop=True)
    y = base[LABEL_COLS].values.astype(float)
    preds = {n: df.set_index(ID_COL).loc[base[ID_COL], LABEL_COLS].values for n, df in runs.items()}
    inv = pd.read_csv(args.inventory) if args.inventory and os.path.exists(args.inventory) else None
    sizes = series_size_band(args.data_dir)
    masks = subset_masks(base, inv, sizes)

    report = {"n_series": len(base), "caveats": CAVEATS, "runs": {}}
    for name, p in preds.items():
        report["runs"][name] = {"overall": full_report(y, p), "subsets": subset_reports(y, p, masks),
                                "error_review": error_review(base, p)}
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)

    keys = ["competition_score", "presence_auc", "mean_location_auc", "presence_pr_auc",
            "sensitivity_at_fpr_0.10"]
    md = [f"# {args.title} ({len(base)} series)", "", f"_{CAVEATS}_", "",
          "## Overall", "", _md_table({n: r["overall"] for n, r in report["runs"].items()}, keys), ""]
    for name, r in report["runs"].items():
        md += [f"## {name}: subsets", ""]
        sub = {k: v for k, v in r["subsets"].items() if v is not None}
        md += [_md_table(sub, ["n_series", "n_positive"] + keys), ""]
        md += [f"### {name}: worst false negatives", "", "| series | modality | p(present) | true location |",
               "| --- | --- | --- | --- |"]
        md += [f"| {e[ID_COL]} | {e['Modality']} | {e['p_present']:.3f} | {e['true_locations']} |"
               for e in r["error_review"]["false_negatives"]]
        md += ["", f"### {name}: worst false positives", "", "| series | modality | p(present) | top location |",
               "| --- | --- | --- | --- |"]
        md += [f"| {e[ID_COL]} | {e['Modality']} | {e['p_present']:.3f} | {e['top_predicted_location']} |"
               for e in r["error_review"]["false_positives"]]
        md.append("")
    with open(os.path.join(args.out, "report.md"), "w") as f:
        f.write("\n".join(md))

    from aneurysm.viz import plot_per_class_auc, plot_roc_pr, plot_subset_scores
    note = args.note
    plot_roc_pr(y[:, PRESENCE_IDX], {n: p[:, PRESENCE_IDX] for n, p in preds.items()},
                os.path.join(args.out, "presence_roc_pr.png"), note=note)
    plot_per_class_auc({n: per_class_auc(y, p) for n, p in preds.items()},
                       os.path.join(args.out, "per_label_auc.png"), note=note)
    for name in preds:
        plot_subset_scores(report["runs"][name]["subsets"], os.path.join(args.out, f"subsets_{name}.png"),
                           title=f"{name}: competition score by subset", note=note)
    print("\n".join(md[:8 + len(runs)]))
    print(f"\nwrote {args.out}/report.md, report.json and figures")


if __name__ == "__main__":
    main()
