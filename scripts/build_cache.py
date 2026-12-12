"""Phase 1: one command rebuilds the cache.

    python scripts/build_cache.py --data-dir rsna-2026-intracranial-aneurysm-detection --cache cache

Pass 1 finds every head box and maps every localizer to LPS; the crop box is
fitted to hold >= 99.5% of localizers of the challenge-era series (the
held-out post-challenge series are cached too, but never used to fit
anything), or loaded with --spec. Pass 2 builds
each series (geometry, reorientation, crop, normalization, masks, heatmaps),
runs the checks and writes the cache. Outputs next to the cache:

    crop_spec.json          the fitted box (reused for inference)
    crop_fit.json           fit statistics
    scan.csv                pass-1 head boxes, anchors and localizer offsets
    checks.csv              every check for every series
    overlays/               axial/coronal/sagittal PNGs for a random sample
"""

from __future__ import annotations

import argparse
import json
import os
import random
import traceback

import _common  # noqa: F401
import numpy as np
import pandas as pd

from aneurysm.cache import is_current, write_cache
from aneurysm.checks import blocking_failures, run_all
from aneurysm.crop import CropSpec, HeadInfo, crop_box_min, fit_crop_spec
from aneurysm.data import load_labels, load_localizer_table
from aneurysm.inventory import series_dirs
from aneurysm.localizers import load_localizers
from aneurysm.preprocess import PreprocessConfig, preprocess_series, scan_series
from aneurysm.segmentation import find_mask_path

_STATE = {}


def _init(state):
    _STATE.update(state)


def _scan(uid):
    try:
        r = scan_series(_STATE["dirs"][uid], uid, _STATE["loc"].get(uid, []), _STATE["cfg"])
        return {"uid": uid, "ok": True, "modality": r.modality, "anchor_rule": r.anchor_rule,
                "anchor": r.anchor.tolist(), "head_lo": r.head.lo.tolist(), "head_hi": r.head.hi.tolist(),
                "rel_points": r.rel_points().tolist(), "points_lps": r.points_lps.tolist(),
                "scan_lo": r.head.scan_lo.tolist(), "scan_hi": r.head.scan_hi.tolist(),
                "top_truncated": r.head.top_truncated, "bottom_truncated": r.head.bottom_truncated,
                "point_errors": r.point_errors,
                "orientation": r.geometry.orientation}
    except Exception as e:
        return {"uid": uid, "ok": False, "error": f"{type(e).__name__}: {e}"}


def _build(uid):
    st = _STATE
    try:
        if not st["force"] and is_current(st["cache"], uid, st["spec"]):
            with open(os.path.join(st["cache"], uid, "meta.json")) as f:
                checks = json.load(f).get("checks", [])
            return {"uid": uid, "ok": True, "skipped": True, "checks": checks,
                    "blocking": len(blocking_failures(checks))}
        recs = st["loc"].get(uid, [])
        res = preprocess_series(st["dirs"][uid], uid, st["spec"], records=recs,
                                mask_path=find_mask_path(uid, st["seg_dir"]), cfg=st["cfg"])
        checks = run_all(res, expected_points=len(recs))
        write_cache(st["cache"], res, st["spec"], checks)
        if uid in st["overlay_uids"]:
            from aneurysm.viz import plot_overlays
            plot_overlays(res.image.astype(np.float32), np.linalg.norm(res.affine[:3, :3], axis=0),
                          res.points_ijk, os.path.join(st["cache"], "_overlays", f"{uid}.png"),
                          vessel=res.vessel, title=f"{uid[:40]}… ({res.modality}, {res.geometry.orientation})",
                          point_labels=res.point_locations)
        return {"uid": uid, "ok": True, "skipped": False, "checks": checks,
                "blocking": len(blocking_failures(checks)), "timings": res.timings}
    except Exception as e:
        return {"uid": uid, "ok": False, "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc(limit=3)}


def _head(s) -> HeadInfo:
    return HeadInfo(np.array(s["head_lo"]), np.array(s["head_hi"]), np.array(s["scan_lo"]),
                    np.array(s["scan_hi"]), s["top_truncated"], s["bottom_truncated"])


def fit_scan_top_offset(spec: CropSpec, scans, target: float):
    """Fit the z offset used when the scan cuts the top of the head, then measure coverage over
    every scanned series with the final placement rule (not only vertex-anchored ones)."""
    size = np.asarray(spec.size_mm)
    d = [p[2] - s["head_hi"][2] for s in scans for p in s["points_lps"]
         if s["anchor_rule"] != "top" and s["head_hi"][2] - s["head_lo"][2] > size[2]]
    if len(d) >= 10:
        tail = (1 - target) / 2
        lo, hi = np.quantile(d, [tail, 1 - tail])
        spec.z_offset_from_scan_top = float((lo + hi) / 2)
    inside, by_rule = [], {}
    for s in scans:
        box_min, rule = crop_box_min(spec, _head(s))
        for p in s["points_lps"]:
            ok = bool(np.all(np.asarray(p) >= box_min) and np.all(np.asarray(p) <= box_min + size))
            inside.append(ok)
            by_rule.setdefault(rule, []).append(ok)
    out = {"z_offset_from_scan_top": spec.z_offset_from_scan_top, "n_points_scan_top_fit": len(d),
           "coverage_all_series": float(np.mean(inside)) if inside else float("nan"),
           "coverage_by_z_rule": {r: [float(np.mean(v)), len(v)] for r, v in by_rule.items()}}
    spec.coverage = out["coverage_all_series"]
    return spec, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--spec", default=None, help="use this crop spec instead of fitting one")
    ap.add_argument("--spacing", type=float, nargs=3, default=(0.375, 0.375, 1.0))
    ap.add_argument("--min-size", type=float, nargs=3, default=(120.0, 120.0, 100.0))
    ap.add_argument("--coverage", type=float, default=0.995)
    ap.add_argument("--no-n4", action="store_true")
    ap.add_argument("--n-overlays", type=int, default=50)
    ap.add_argument("--workers", type=int, default=16, help="each worker can hold several GB for a large CTA")
    ap.add_argument("--limit", type=int, default=None, help="first N series only (quick trial)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--scan-only", action="store_true", help="stop after pass 1 (fit the crop, write the spec)")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args()

    os.makedirs(args.cache, exist_ok=True)
    dirs = series_dirs(os.path.join(args.data_dir, "series"))
    labels = load_labels(args.data_dir)
    uids = [u for u in labels["SeriesInstanceUID"] if u in dirs]
    missing = len(labels) - len(uids)
    if args.limit:
        uids = uids[: args.limit]
    holdout = set(labels.loc[labels["holdout"], "SeriesInstanceUID"])
    loc, stats = load_localizers(load_localizer_table(args.data_dir))
    print(f"{len(uids)} series ({missing} in the label file without a folder; "
          f"{len(holdout & set(uids))} held out); localizers {stats}")
    if stats["rows_failed"]:
        raise SystemExit("some localizer rows failed to parse; fix the format before caching")
    cfg = PreprocessConfig(n4=not args.no_n4)
    state = {"dirs": dirs, "loc": loc, "cfg": cfg}

    # ---- pass 1: head boxes and localizer offsets ----
    spec_path = os.path.join(args.cache, "crop_spec.json")
    scan_path = os.path.join(args.cache, "scan.csv")
    if args.spec:
        spec = CropSpec.load(args.spec)
        print(f"using crop spec {args.spec}")
    else:
        from concurrent.futures import ProcessPoolExecutor
        fit_uids = [u for u in uids if u not in holdout]
        if args.workers > 1:
            with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(state,)) as ex:
                scans = list(ex.map(_scan, fit_uids, chunksize=1))
        else:
            _init(state)
            scans = [_scan(u) for u in fit_uids]
        pd.DataFrame(scans).to_csv(scan_path, index=False)
        bad = [s for s in scans if not s["ok"]]
        print(f"pass 1: {len(scans) - len(bad)} ok, {len(bad)} failed")
        for s in bad[:10]:
            print("   ", s["uid"], s["error"])
        fit_scans = [s for s in scans if s["ok"]]
        rel = np.array([p for s in fit_scans if s["anchor_rule"] == "top" for p in s["rel_points"]])
        n_fallback = sum(1 for s in fit_scans if s["anchor_rule"] != "top")
        print(f"fitting the crop on {len(rel)} localizers ({n_fallback} series use a fallback anchor)")
        spec, fit = fit_crop_spec(rel, min_size_mm=args.min_size, target_coverage=args.coverage,
                                  spacing_xyz=args.spacing)
        heights = [s["head_hi"][2] - s["head_lo"][2] for s in fit_scans if s["anchor_rule"] == "top"]
        if heights:
            spec.typical_head_height_mm = float(np.median(heights))
        fit["n_fallback_series"] = n_fallback
        spec, z_fit = fit_scan_top_offset(spec, fit_scans, args.coverage)
        fit.update(z_fit)
        with open(os.path.join(args.cache, "crop_fit.json"), "w") as f:
            json.dump(fit, f, indent=2)
        print(json.dumps(fit, indent=1))
        from aneurysm.viz import plot_crop_fit
        print(plot_crop_fit(rel, spec.size_mm, spec.offset_mm, os.path.join(args.figures, "crop_fit.png"),
                            spec.coverage))
    spec.save(spec_path)
    if args.scan_only:
        return

    # ---- pass 2: build, check, write ----
    rnd = random.Random(0)
    state.update(cache=args.cache, spec=spec, seg_dir=os.path.join(args.data_dir, "segmentations"),
                 force=args.force, overlay_uids=set(rnd.sample(uids, min(args.n_overlays, len(uids)))))
    from concurrent.futures import ProcessPoolExecutor
    if args.workers > 1:
        built = []
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(state,)) as ex:
            for n, b in enumerate(ex.map(_build, uids, chunksize=1), 1):
                built.append(b)
                if n % 250 == 0 or n == len(uids):
                    print(f"  pass 2: {n}/{len(uids)} ({sum(not x['ok'] for x in built)} failed)", flush=True)
    else:
        _init(state)
        built = [_build(u) for u in uids]

    rows = []
    for b in built:
        for c in b.get("checks", []):
            rows.append({"SeriesInstanceUID": b["uid"], **c})
        if not b["ok"]:
            rows.append({"SeriesInstanceUID": b["uid"], "name": "build", "passed": False,
                         "severity": "error", "detail": b["error"]})
    checks = pd.DataFrame(rows, columns=["SeriesInstanceUID", "name", "passed", "severity", "detail"])
    checks.to_csv(os.path.join(args.cache, "checks.csv"), index=False)
    n_fail = sum(not b["ok"] for b in built)
    n_block = sum(b.get("blocking", 0) > 0 for b in built)
    print(f"pass 2: {len(built) - n_fail} built ({sum(b.get('skipped', False) for b in built)} already current), "
          f"{n_fail} failed, {n_block} with blocking check failures")
    if len(checks):
        summary = checks.groupby(["name", "severity"])["passed"].agg(["count", "sum"])
        summary["failed"] = summary["count"] - summary["sum"]
        print(summary[["count", "failed"]].to_string())
    print(f"overlays for review: {os.path.join(args.cache, '_overlays')}")


if __name__ == "__main__":
    main()
