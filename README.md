# RSNA Intracranial Aneurysm Detection — pipeline v2

Detects and localizes intracranial aneurysms (13 locations + presence) from CTA, MRA and MRI series in the
RSNA-ICA v2.0 release. This repository implements
[the v2 implementation plan](docs/RSNA_Aneurysm_Pipeline_v2_Implementation_Plan.md): v1's architecture, fed with
correct DICOM geometry and only the inputs the test set provides, sized for one RTX 4090.

```
correct geometry → fixed physical crop around the Circle of Willis → 2.5D slices through one 2D backbone
→ 3D aggregation → 14 scores, with auxiliary vessel and aneurysm heads trained at ¼ resolution
```

![v2 architecture](figures/architecture.png)

## Data

The MIRA release, unpacked next to the repository (read-only; nothing is written into it):

```
rsna-2026-intracranial-aneurysm-detection/
  dataset.csv                 one row per series (Kaggle's train.csv, renamed; adds PatientGroupID, Site_ID, ...)
  dataset_localizers.csv      one row per aneurysm (coordinates, location, size_grade)
  series/<SeriesInstanceUID>/*.dcm
  segmentations/<uid>.nii     image volume       <uid>_cowseg.nii   vessel label map (178 series)
```

`aneurysm/data.py` is the only place that knows these names. Derived files go to `work/` (inventory, folds,
v1's decoded inputs), `cache/`, `runs/` and `reports/`, all git-ignored.

**Held-out test set.** The 695 post-challenge series (Site_ID SITE_19–SITE_21) get fold −1: they never train,
never select a checkpoint, and are scored once at the end (`make holdout`). No patient has series on both sides.

## Workflow

Each step is one command (see `Makefile`; Python is `.venv/bin/python`).

| Step | Command | Output |
| --- | --- | --- |
| Install | `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt` | |
| Tests (real series; need the release) | `make test` | |
| Inventory every series | `make inventory` | `work/inventory.csv`, `figures/inventory.png` |
| Grouped 5-fold split + holdout (once) | `make folds` | `work/folds.csv`, `figures/fold_balance.png` |
| Phase 0 baseline: v1 with fixes | `make baseline` | `runs/v1_fixed/fold*/oof.csv` |
| Rebuild the cache | `make cache` | `cache/<uid>/`, `crop_spec.json`, `checks.csv`, overlay PNGs, `figures/crop_fit.png` |
| Measure the hardware budget | `make benchmark` | `reports/benchmark.json`, `figures/benchmark.png` |
| Train a fold / all folds | `make train FOLD=0` / `make train-all` | `runs/v2_final/fold*/{best.pth,last.pth,oof.csv,history.json}` |
| Score out-of-fold (v1 vs v2) | `make score` | `reports/v2_final/report.md` + figures |
| Score the holdout once | `make holdout` | `reports/v2_final_holdout/report.md` |
| Figures from real series | `make figures` | `figures/` |

`make train` uses the configuration behind the results below (`TRAIN_FLAGS` in the `Makefile`: frozen backbone
BatchNorm, CenterNet heatmap loss, heatmap readout, 15 epochs, patience 5). Ablations are flags on
`scripts/train_fold.py` (`--image-size`, `--context 0`, `--no-seg`, `--no-heatmap`, `--pool avg`,
`--ct-windows vessel soft wide`, `--val-tta none lr`, `--no-subtype`, `--hm-loss balanced`, `--readout classifier`);
run each on the same folds and score them together with `scripts/evaluate.py --run name=glob ...`.

## Results

Competition metric = 0.5 × presence AUC + 0.5 × mean of the 13 location AUCs. "Within-modality" presence AUC is
computed inside one modality, so it cannot be earned by learning that modalities differ in positive rate; the
pooled score can, and early models did exactly that.

**Out-of-fold, 4,346 challenge-era series, 5 folds grouped by patient** (`reports/v2_final/report.md`):

| model | score | presence AUC | mean location AUC | sens. @ 10% FPR | presence AUC within CTA / MRA / T2 / T1post |
| --- | --- | --- | --- | --- | --- |
| v1 with fixes (`scripts/train_v1_baseline.py`) | 0.589 | 0.595 | 0.583 | 0.21 | 0.55 / 0.48 / 0.48 / 0.50 |
| **v2** (`runs/v2_final`) | **0.759** | **0.824** | **0.695** | **0.59** | **0.86 / 0.80 / 0.75 / 0.70** |

Per fold, v2 scored 0.763 / 0.772 / 0.796 / 0.775 / 0.770 against v1's 0.599 / 0.631 / 0.556 / 0.606 / 0.624.
Presence AUC is 0.85 for aneurysms ≥ 3 mm and 0.74 below 3 mm, and 0.83 on ≤ 2 mm slices against 0.77 on thicker
ones.

**Held-out post-challenge sites SITE_19–21, scored once** (695 series; 5-fold ensemble with left/right TTA;
`reports/v2_final_holdout/report.md`): **score 0.830**, presence AUC 0.912, mean location AUC 0.747, sensitivity
0.78 at 10% FPR; within-modality presence AUC 0.94 / 0.86 / 0.90 / 0.88. Only 6% of holdout positives are < 3 mm
(23% in the training pool), and it is an ensemble, so the out-of-fold 0.759 is the better estimate for data with
the training pool's mix of aneurysm sizes.

### How v2 got there (fold 0, same split throughout)

| change | fold-0 score |
| --- | --- |
| v1 with fixes | 0.601 |
| v2 as planned | 0.623 |
| + CT intensity fix, frozen backbone BatchNorm | 0.642 |
| + CenterNet heatmap loss, presence read from the heatmap | 0.763 |

The diagnostics behind each step (scripts in `work/diag/`; superseded runs in `archive/`):

- **CT stored in HU with a −1024 intercept** (462 CTAs, 22%; SITE_04/07/08/09/10/18): applying the tags again put
  brain at about −980 HU, so the vessel window showed only bone. Detected from the physics (stored air near −1000
  under a −1024 intercept is impossible) and decided once per series.
- **BatchNorm.** Each backbone batch is 16 slices of one volume, so running statistics did not match training:
  on a perfectly fitted batch, eval mode cut the heatmap at the aneurysm from 0.86 to 0.38. The backbone's
  BatchNorm is now frozen at its ImageNet statistics (`--freeze-bn`).
- **Heatmap loss.** Balanced BCE averaged the negatives over ~500k cells, so lighting up every vessel was a cheap
  optimum: the model could not even memorize 64 training series (22% of aneurysms localized). The
  penalty-reduced focal loss of CenterNet (`--hm-loss centernet`) charges full price for firing next to the
  aneurysm; the same test then localized 91%, and full training localizes 65–69% of CTA/MRA validation
  aneurysms within 10 mm (median error 2.5 mm).
- **Readout.** The pooled classifier did not use what the heatmap learned (within-modality presence AUC ~0.57
  against 0.77–0.83 from the heatmap peak). Presence is now the heatmap peak and each location probability is
  scaled by it (`--readout heatmap`; `aneurysm.tta.readout_probs`), in validation, the holdout script and the
  `Predictor`.

## What the real data changed

- **Labels and grouping.** `dataset.csv` / `dataset_localizers.csv` replace Kaggle's names. Folds are grouped by
  `PatientGroupID` (2,821 patients in the 4,346 challenge-era series); the FrameOfReferenceUID proxy is gone.
- **Vessel masks.** `segmentations/<uid>.nii` is the *image*; the labels are `<uid>_cowseg.nii`. The loader used
  to pick the image.
- **Enhanced MR (SITE_11, 322 series, one multi-frame file each).** Orientation and pixel spacing live only in
  `SharedFunctionalGroupsSequence`, which the test allow-list strips. The test-mode loader recovers orientation
  from the per-frame positions and uses 0.5 mm pixels; the inventory confirms both match the shared groups in all
  322 files. Localizers on these files carry a 0-indexed frame `f`.
- **Thick MRI T2 (5–7 mm).** Kept, with a warning, instead of being excluded: the test set has them too.
- **Corrupt frames.** Some series contain blank (all-zero) slices or slices of ±16,000 "HU" noise, and stray
  reformats of another orientation; those frames are dropped and recorded.
- **CT stored in HU with a −1024 intercept** (462 CTAs): see Results; fixed in `dicom_io._rescale_is_bogus`.
- **Vessel masks are placed by matching their own image.** Each `<uid>.nii` image is compared with the DICOM
  volume: 111 of 177 masks match a voxel-grid transform exactly (correlation ≥ 0.99), 59 use the NIfTI affine and
  7 are rejected. Localizers agree with the labelled artery in 129 of 136 checked series (113 of 143 before).
- **One series without geometry** (a holdout Secondary Capture) cannot be preprocessed; it gets the inference
  fallback (0.5) when the holdout is scored.

## Layout

```
README.md, Makefile, requirements.txt
docs/
  RSNA_Aneurysm_Pipeline_v2_Implementation_Plan.md   the plan this repository implements
  v1_training_history.json                           curves of the original v1 run (for one figure)
aneurysm/          the library (map below)
scripts/           command-line entry points, one per Makefile step
  inventory.py  make_folds.py  build_cache.py        data preparation
  train_fold.py  train_v1_baseline.py                training: v2 (one fold) and the v1 baseline
  evaluate.py  predict_holdout.py  predict.py        scoring and inference
  benchmark.py  make_figures.py  _common.py          hardware budget, figures, shared helpers
tests/             pytest on real series (test_phase0..3 follow the plan's phases)
figures/           generated figures used in this README

# generated, git-ignored
cache/             one folder per series: cropped image, vessel mask, heatmap points, meta.json (+ crop_spec.json, checks.csv)
work/              inventory.csv, folds.csv, crop_spec.json, v1_memo/ (v1's decoded inputs)
  logs/            cache/ and train/ logs of the reported runs
  diag/            diagnostic scripts and the overfit experiments (see work/diag/README.md)
runs/              v1_fixed/ and v2_final/: per fold best.pth, last.pth, oof.csv, history.json; v2_final/holdout.csv
reports/           v2_final/ (out-of-fold, v1 vs v2), v2_final_holdout/, v1_fixed/, benchmark.json
archive/           superseded runs, reports, logs and the pre-fix CT cache (see archive/README.md; safe to delete)
```

**`aneurysm/` by stage** (the module docstrings give the details):

| stage | modules |
| --- | --- |
| release and splits | `data` (file names, labels, holdout), `splits` (grouped folds), `inventory`, `constants` |
| reading DICOM | `dicom_io` (test-mode loader, rescale fixes), `geometry` (slice order, affines, reorientation) |
| preprocessing | `preprocess` (series → cropped volume), `crop`, `normalize`, `segmentation`, `localizers` |
| cache | `cache` (format, hashes), `checks` (per-series checks) |
| training | `dataset` (2.5D inputs), `augment`, `model`, `losses`, `trainer` |
| evaluation and inference | `metrics`, `tta` (TTA and the heatmap readout), `inference` (`Predictor`), `viz` |

## Caveats to quote with any result

- Some sites oversampled positives, so scores will not match real-world performance.
- Checkpoints are selected on each fold's validation set, so per-fold scores are slightly optimistic; the pooled
  out-of-fold and holdout scores are the ones to quote.
- v1 (`scripts/train_v1_baseline.py`) is trained with bf16 autocast (fp16 overflowed to NaN on real data) and batch 2.
- The 0.5 mm pixel-spacing fallback for multi-frame files without shared groups is exact for this release; a
  test set from another scanner would need checking.
