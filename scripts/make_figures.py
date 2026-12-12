"""Pipeline figures from real series (the cache and the release).

    python scripts/make_figures.py --data-dir rsna-2026-intracranial-aneurysm-detection --cache cache --out figures

    v1_training_history.png       v1 training curves (docs/v1_training_history.json)
    architecture.png              the v2 architecture
    overlay_ct.png                a cached CTA with a vessel label map: localizers in three views
    crop_scale_comparison.png     the same aneurysm as v1 (whole slice at 224) and v2 (fixed crop) see it
    flip_check.png                left/right flip: image, vessel labels and sided labels together
    input_25d.png                 one 2.5D position as the backbone sees it
    aux_targets.png               vessel and heatmap targets at 1/4 resolution
    reorientation.png             a coronal or sagittal acquisition reoriented to axial

The series are chosen deterministically (first qualifying challenge-era series).
"""

from __future__ import annotations

import argparse
import json
import os

import _common  # noqa: F401
import cv2
import numpy as np
import pandas as pd

from aneurysm import viz
from aneurysm.augment import AugParams, apply_labelmap_values, apply_labels, apply_spatial
from aneurysm.cache import load_arrays, read_meta
from aneurysm.constants import ID_COL, LABEL_COLS
from aneurysm.data import load_labels
from aneurysm.dataset import DataConfig, _block_max_onehot, make_input
from aneurysm.dicom_io import read_series
from aneurysm.geometry import build_volume, patient_to_voxel, reorient_axial
from aneurysm.localizers import downsample_points, heatmap_planes
from aneurysm.normalize import uint8_to_hu


def fig_v1_history(out):
    with open(os.path.join(_common.ROOT, "docs", "v1_training_history.json")) as f:
        h = json.load(f)
    return viz.plot_training_curves(
        h, os.path.join(out, "v1_training_history.png"),
        title="v1 training history (unified model, random 80/20 split)",
        score_label="Validation mean AUC (14 labels)",
        note="From docs/v1_training_history.json. Mean AUC, not the competition metric; split not grouped by patient.")


def pick_ct_with_mask(labels: pd.DataFrame, cache: str) -> str:
    """First positive challenge-era CTA whose cache entry has a vessel map and every localizer inside."""
    for uid in labels.loc[(~labels["holdout"]) & (labels["Modality"] == "CTA")
                          & (labels["Aneurysm Present"] == 1), ID_COL]:
        p = os.path.join(cache, uid, "meta.json")
        if not os.path.exists(p):
            continue
        m = read_meta(cache, uid)
        if m["has_vessel"] and len(m["points_ijk"]) and all(c["passed"] for c in m["checks"]
                                                            if c["name"].startswith("localizers")):
            return uid
    raise SystemExit("no cached CTA with a vessel map and localizers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--inventory", default="work/inventory.csv")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print(fig_v1_history(args.out))
    print(viz.plot_architecture(os.path.join(args.out, "architecture.png")))

    labels = load_labels(args.data_dir)
    uid = pick_ct_with_mask(labels, args.cache)
    row = labels.set_index(ID_COL).loc[uid]
    m = read_meta(args.cache, uid)
    arr = load_arrays(args.cache, uid, mmap=False)
    hu = uint8_to_hu(arr["image"])
    vessel = arr["vessel"]
    sp = np.asarray(m["spacing_ijk"], float)
    pts = m["points_ijk"]
    tag = f"Series …{uid[-8:]} ({row['Modality']}, {row['Site_ID']})"

    # --- localizers in the cached crop ------------------------------------
    print(viz.plot_overlays(hu, sp, pts, os.path.join(args.out, "overlay_ct.png"), vessel=vessel,
                            vmin=-100, vmax=500, point_labels=m["point_locations"],
                            title=f"Localizers in the cached crop, with the vessel label map · {tag}"))

    # --- v1 vs v2 scale: the acquisition slice through the first localizer --
    series_dir = os.path.join(args.data_dir, "series", uid)
    acq, _, rep = build_volume(read_series(series_dir))
    ijk = patient_to_voxel(m["points_lps"][0], acq.affine)
    k = int(np.clip(round(ijk[2]), 0, acq.array.shape[0] - 1))
    rows, cols = acq.array.shape[1:]
    v1_slice = cv2.resize(np.clip((acq.array[k] + 125) / 350, 0, 1).astype(np.float32), (224, 224))
    v1_xy = ((ijk[0] + 0.5) * 224 / cols - 0.5, (ijk[1] + 0.5) * 224 / rows - 0.5)
    i, j, kk = pts[0]
    v2_slice = np.clip((hu[int(round(kk))] + 100) / 600, 0, 1)
    print(viz.plot_scale_comparison(v1_slice, v1_xy, v2_slice, (i, j), 3.0, rep.pixel_spacing[1] * cols / 224,
                                    sp[0], os.path.join(args.out, "crop_scale_comparison.png"),
                                    note=f"{tag}. The circle marks 3 mm at each scale."))

    # --- flip check -----------------------------------------------------------
    kk_i = int(round(kk))
    img = hu[kk_i]
    ves = vessel[max(kk_i - 4, 0): kk_i + 5].max(0)
    p = AugParams(flip=True)
    lab = row[LABEL_COLS].values.astype(np.float32)
    flipped = apply_spatial(p, img[None])[0]
    ves_f = apply_labelmap_values(p, apply_spatial(p, ves[None], is_label=True))[0]
    print(viz.plot_flip_check(np.clip((img + 100) / 600, 0, 1), np.clip((flipped + 100) / 600, 0, 1),
                              lab, apply_labels(p, lab), ves, ves_f, os.path.join(args.out, "flip_check.png"),
                              title=f"Left/right flip: image, vessel labels and sided labels together · {tag}"))

    # --- 2.5D input and targets ------------------------------------------------
    dcfg = DataConfig(image_size=320, context=1)
    xin, pos = make_input(arr["image"], "CT", dcfg, None)
    pidx = int(np.argmin(np.abs(pos - kk)))
    print(viz.plot_25d_input(xin, pidx, os.path.join(args.out, "input_25d.png"),
                             ["slice − 1 mm", "slice", "slice + 1 mm"],
                             title=f"2.5D input: one position, three channels · {tag}"))
    s, H = dcfg.target_stride, dcfg.image_size
    scale = H / arr["image"].shape[-1]
    p_in = pts.copy()
    p_in[:, :2] = (p_in[:, :2] + 0.5) * scale - 0.5
    hm = heatmap_planes(downsample_points(p_in, s), pos.astype(float), (H // s, H // s),
                        np.array([sp[0] / scale * s, sp[1] / scale * s, sp[2]]))
    labm = vessel[pos]
    if labm.shape[-1] != H:
        labm = np.stack([cv2.resize(l, (H, H), interpolation=cv2.INTER_NEAREST) for l in labm])
    seg = _block_max_onehot(labm, s)
    print(viz.plot_targets(xin[pidx, 1], seg[:, pidx], hm[pidx], os.path.join(args.out, "aux_targets.png"),
                           title=f"Auxiliary targets at ¼ resolution · {tag}"))

    # --- a non-axial acquisition reoriented to axial -----------------------------
    if os.path.exists(args.inventory):
        inv = pd.read_csv(args.inventory)
        inv = inv[inv["orientation"].isin(["coronal", "sagittal"]) & (inv["decision"] != "exclude")
                  & (inv["slice_spacing"] <= 1.0)].sort_values("n_files")
        if len(inv):
            r = inv.iloc[0]
            vol, _, rep_c = build_volume(read_series(os.path.join(args.data_dir, "series", r[ID_COL])))
            ax = reorient_axial(vol, (1.0, 1.0, 1.0), cval=float(vol.array.min()))
            print(viz.plot_reorientation(
                vol.array, f"Acquired {rep_c.orientation}: middle slice", ax.array, ax.spacing_ijk,
                os.path.join(args.out, "reorientation.png"),
                title=f"{rep_c.orientation.capitalize()} acquisition reoriented to axial · "
                      f"Series …{r[ID_COL][-8:]} ({r['Modality']})"))


if __name__ == "__main__":
    main()
