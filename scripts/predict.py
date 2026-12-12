"""Predict series one at a time, as the evaluation API does, and time each one.

    python scripts/predict.py --checkpoints runs/v2_final/fold*/best.pth --spec cache/crop_spec.json \
        --series data/series/<uid> [--series ...] [--budget-s 9.0]

--budget-s: the competition's runtime limit divided by ~2,500 series. Every
series over budget is reported.
"""

from __future__ import annotations

import argparse
import glob
import json

import _common  # noqa: F401

from aneurysm.inference import Predictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--series", nargs="+", required=True)
    ap.add_argument("--tta", nargs="+", default=["none", "lr"])
    ap.add_argument("--budget-s", type=float, default=None)
    ap.add_argument("--no-n4", action="store_true")
    args = ap.parse_args()
    ckpts = [p for pat in args.checkpoints for p in sorted(glob.glob(pat))]
    pred = Predictor(ckpts, args.spec, tta=args.tta, n4=not args.no_n4)
    over = 0
    for s in args.series:
        probs = pred.predict_series(s)
        t = pred.last_timing
        flag = ""
        if args.budget_s and t["total_s"] > args.budget_s:
            over += 1
            flag = "  OVER BUDGET"
        print(json.dumps({"series": s, "present": round(probs["Aneurysm Present"], 4),
                          **{k: round(v, 3) for k, v in t.items()}}) + flag)
    if args.budget_s:
        print(f"{over}/{len(args.series)} series over the {args.budget_s:.1f} s budget")


if __name__ == "__main__":
    main()
