# RSNA Aneurysm Pipeline v2 — Implementation Plan

Dec 8, 2026 · Parker Murphy

Rebuild the aneurysm detector on the v1 architecture, with correct DICOM geometry and only the inputs the test set provides, sized for one RTX 4090.

## Goal and success criteria

Keep the v1 architecture (a pretrained 2D backbone per slice, 3D aggregation, auxiliary segmentation and attention heads, and a metadata branch) and fix what it's fed and how it's supervised. The biggest gains should come from correct geometry, a crop that keeps aneurysms large enough to see, auxiliary heads at a useful resolution, and left/right-aware augmentation.

**Approach in one line:** correct geometry → fixed physical crop around the Circle of Willis → 2.5D slices through the same 2D backbone → 3D aggregation → 14 scores, with auxiliary vessel and aneurysm heads trained at ¼ resolution.

**Success criteria**

| Criterion | Target | How it's checked |
| --- | --- | --- |
| Geometry is correct | Every series passes automated checks: sorted along the slice normal, spacing measured from positions, consistent affine, no mirroring | Unit tests plus overlay screenshots for a random 50 series |
| Labels line up | Every localizer point lands on a vessel in the resampled volume | Automated distance check; review outliers by hand |
| Honest validation | 5-fold cross-validation grouped by PatientGroupID, scored with the competition metric; one final score on the held-out post-challenge series | Out-of-fold predictions for all series |
| Beats v1 | Out-of-fold score above your v1 number, re-measured with the same metric and the same folds | Same evaluation script for both |
| Reproducible | One command rebuilds the cache, one trains a fold, one scores | Fresh clone on the 4090 box |
| Train matches test | The model uses only inputs present in test-set DICOMs | Validation runs through a loader that strips every tag not on the test allow-list |

For reference, the 2nd-place final ensemble scored 0.90035 on the public leaderboard and 0.86727 on the private one, using a different, heavier design (full 3D segmentation on an 80 GB A100). It's a point of comparison, not a target.

**Estimated effort:** about 4–6 weeks part-time, mostly on Phase 1. That's my estimate, not a measurement.

## Phase 0: fix the current script (about 1 day)

Fix these before building v2. Re-run v1 with them so you have a true baseline to compare against. Each fix ships with a test.

- [ ] **Augment whole volumes, not slices.** Draw one set of random parameters per volume and apply it to every slice, for example by flipping or rotating the whole array in numpy or with a 3D library such as MONAI or TorchIO. Test: a flipped volume's slices all match the flipped original.
- [ ] **Swap left/right labels when flipping.** Test: a left-MCA label becomes right MCA, and flipping twice returns the original.
- [ ] **Remove the double normalization.** Either keep uint8 and let `A.Normalize` divide by 255, or pass floats with `max_pixel_value=1.0`. Test: assert that the input tensor's standard deviation is near 1, not near 0.
- [ ] **Scale the localizer coordinates** from original pixels to the feature grid (multiply by fm / original width), or turn off the attention head until Phase 1 replaces it. Test: a known point lands in the expected cell.
- [ ] **Validate with the competition metric:** weighted AUC with presence × 13. Use it for early stopping and checkpoint choice.
- [ ] **Split by patient** using PatientGroupID from dataset.csv in the MIRA release. Don't use the DICOM PatientID or StudyInstanceUID: they were anonymized per series, so every series looks like a different patient.
- [ ] **Fix the focal loss** to weight by class (α for positives, 1 − α for negatives), or drop it and keep only the class-weighted BCE.
- [ ] **Keep slice indices aligned:** when a slice fails to read, drop it from the SOP list too, or fail the whole series.
- [ ] **Use only inputs the test set has.** Test DICOMs are limited to a fixed tag list with no PatientAge or PatientSex. v1 also reads Modality from train.csv ("MRA", "MRI T2"), but a DICOM's Modality tag only says CT or MR. Drop age and sex, and take modality from the DICOM. Test: run the dataset class on a copy of a series with every non-allowed tag removed.
- [ ] **Check the localizer coordinate format.** v1's parser expects a list of (x, y) pairs. If the CSV stores something else, such as a dict like `{'x': …, 'y': …}`, the parser's exception handler returns an empty list without warning, and v1 trained with no localizer targets at all. Test: count the series with parsed coordinates against the rows in train_localizers.csv.
- [ ] **Handle multi-frame files.** For a multi-frame DICOM, `pixel_array` has shape (frames, rows, columns). v1's `img[:, :, 0]` then takes the first column of every frame, not an image. Split the frames instead, and read each frame's geometry (Phase 1). Test: a multi-frame series yields the same number of slices as it has frames.

**Tested code** (numpy and scikit-learn):

```python
LR_PAIRS = [(0, 1), (2, 3), (4, 5), (7, 8), (9, 10)]   # sided label columns

def flip_lr(volume, labels):
    """volume: (S, H, W) axial; columns run along the patient's left-right axis."""
    vol = volume[:, :, ::-1].copy()
    lab = labels.copy()
    for a, b in LR_PAIRS:
        lab[[a, b]] = lab[[b, a]]
    return vol, lab

def competition_score(y_true, y_pred):
    aucs = [roc_auc_score(y_true[:, i], y_pred[:, i]) for i in range(14)]
    w = np.array([1] * 13 + [13.0])                    # presence counts 13x
    return float(np.sum(w * aucs) / w.sum())
```

The score matches the published form, ½ × (presence AUC + mean of the 13 location AUCs).

**Gate:** v1 re-scored with grouped 5-fold cross-validation and the competition metric. Write that number down; it's the baseline v2 has to beat.

## Phase 1: data pipeline (about 2 weeks)

This phase matters most. The goal is one cached, tested volume per series, in a known orientation and spacing, with dense labels. Everything downstream trusts it.

**Data source: the RSNA-ICA release on MIRA** ([imaging.rsna.org/dataset/7](https://imaging.rsna.org/dataset/7); registration and a research use agreement required).

- One Zip64 archive of about 356 GB, stored uncompressed, so unpacking needs about the same again. Unpack with 7-Zip.
- 5,041 DICOM series: the 4,346 challenge training series plus 695 post-challenge series.
- `dataset.csv` and `dataset_localizers.csv`, which include PatientGroupID and StudyGroupID. Column names may differ from Kaggle's train.csv, so map them once in code.
- 356 segmentation NIfTI files in `segmentations/`, plus `CHECKSUMS.txt`.
- Verify the zip's SHA-256 against the MIRA page before unpacking, and the files against CHECKSUMS.txt after.
- **Hold out the 695 post-challenge series** as a final test set, if dataset.csv marks them. Never tune on them; score them once at the end.

1. **Inventory every series.** Record modality, orientation (axial, coronal or sagittal, from ImageOrientationPatient), slice count, spacing, gaps, gantry tilt, multi-frame files (one file holding many frames, with per-frame geometry in PerFrameFunctionalGroupsSequence), and read failures. The dataset paper warns that some sites contributed coronal or sagittal reconstructions, and that slice-thickness rules differed by site. Decide per category: keep, fix, or exclude.
2. **Build each volume from its geometry.** Group files by SeriesInstanceUID, sort slices along the normal, measure spacing from positions, and build the affine. Use SimpleITK's `ImageSeriesReader` or your own numpy code from the study guide, and cross-check the two on a sample. For multi-frame files, take each frame's position and orientation from PerFrameFunctionalGroupsSequence. Read only tags on the test set's allow-list, so training and inference build volumes the same way.
3. **Reorient to axial and resample.** Reorient every series to the same axial orientation (RAS or LPS; pick one and enforce it), so "slice" means the same thing to the 2D backbone for every scan, including coronal and sagittal acquisitions. Resample to fixed physical spacing: about 0.4–0.5 mm in-plane and 1.0 mm between slices to start. The 2.5D input (Phase 2) gives the backbone a little depth context.
4. **Crop a fixed physical box instead of shrinking the head.** No extra model needed:
   - Find the head's bounding box with a simple intensity threshold and the largest connected component.
   - Map every training localizer into coordinates relative to that box, and look at where they fall.
   - Choose a fixed-size box in millimeters (likely about 120 × 120 × 100 mm) positioned relative to the head box so it holds at least 99.5% of localizers. Apply it to every series.
   - At 0.375 mm in-plane, a 120 mm box is 320 pixels wide, so a 3 mm aneurysm spans about 8 pixels instead of about 1–2 in v1.
5. **Normalize per modality.** CTA: clip to a vessel window in Hounsfield units, or stack several windows. MRA and MRI: N4 bias-field correction, then a z-score using voxels inside the head mask.
6. **Turn the point labels into 3D targets.** Each localizer is an (x, y) pixel, meaning column and row, on one image identified by SOPInstanceUID. Check the stored format first: a multi-frame file may also need a frame index. Map it to patient millimeters through that slice's geometry, then into the cropped grid. Store the point plus a 3D Gaussian heatmap (σ about 2 mm). This becomes the attention head's target, correctly placed this time.
7. **Vessel labels for the auxiliary head.** Use the series that have a mask in segmentations/, one NIfTI file per series. The MIRA release has 356 NIfTI files, matching your README. Check each mask's orientation against its image. The NIfTI label values (1 = Other Posterior Circulation … 13 = Anterior Communicating Artery) don't follow train.csv's column order, so keep v1's remapping table. Series without masks simply skip the segmentation loss, as v1 already does. Pseudo-labeling the rest is a later option.
8. **Splits.** 5-fold, grouped by PatientGroupID from dataset.csv (scikit-learn's StratifiedGroupKFold), stratified by modality and aneurysm presence. Each series belongs to one study and each study to one patient; per the release wiki, splitting by series leaks the same patient across folds. Save the fold assignment and never regenerate it.
9. **Cache.** One file per series holding the cropped volume (uint8 or fp16), masks, heatmap, affine and metadata. Record a content hash and the pipeline version.

**Tested code: localizer point to voxel**

```python
def pixel_to_patient(x, y, ipp, iop, pixel_spacing):
    """(x = column, y = row) on one slice -> patient mm (LPS)."""
    r, c = np.asarray(iop[:3], float), np.asarray(iop[3:], float)
    dr, dc = map(float, pixel_spacing)                  # [row spacing, column spacing]
    return np.asarray(ipp, float) + x * dc * r + y * dr * c

def patient_to_voxel(p_lps, affine):                    # affine of the resampled volume
    return (np.linalg.inv(affine) @ np.append(p_lps, 1.0))[:3]
```

**Checks that run on every cached series**

- [ ] Handedness: the affine's determinant has the expected sign (no mirroring).
- [ ] Spacing is within expected limits, and all gaps between slices are equal.
- [ ] Mask and image have the same shape and affine.
- [ ] Every localizer point falls inside the volume and within a few millimeters of a vessel voxel (once vessel predictions exist).
- [ ] Overlay PNGs (axial, coronal and sagittal views through each localizer) for a random sample. Look at them.

**Gate:** all checks pass or failures are explained, and a hand review of 50 random overlays shows no misalignment.

## Phase 2: model (about 1–2 weeks)

The structure stays the same as v1. What changes is the input, the resolution of the auxiliary heads, and a few choices that don't work at a batch size of 2–4.

**Architecture** (a diagram in the doc version):

```
Fixed physical crop        ~120 mm box, ~0.4 mm pixels, 1 mm slices
        │  reoriented to axial, resampled
        ▼
2.5D slices                each slice plus neighbors as 3 channels
        │  ~50 positions per volume
        ▼
2D backbone per slice      pretrained EfficientNet, multi-scale features ──► Auxiliary decoder (training)
        │  features gated by attention map                                    small FPN-style decoder at 1/4 resolution
        ▼                                                                     vessel segmentation (13 arteries)
3D aggregation             3D convs, GroupNorm, SE attention                  aneurysm heatmap from localizer points
        │  pooled, joined with metadata
        ▼
Classifier + metadata      14 scores; CT or MR flag in, subtype predicted
```

**What changes from v1, and why**

| Part | v1 | v2 | Why |
| --- | --- | --- | --- |
| Input | Whole head at 224 × 224, 48 slices picked by index | Fixed ~120 mm crop at ~320 × 320 (~0.375 mm pixels) | A 3 mm aneurysm spans ~8 pixels instead of 1–2 |
| Slices | 1 grayscale channel | 2.5D: each position takes the slice 1 mm below, at, and 1 mm above as 3 channels; positions every 2 mm | Uses the backbone's pretrained RGB weights as designed, gives depth context, and covers every millimeter with half the backbone passes |
| Backbone output | Final 7 × 7 map only | Multi-scale features (timm `features_only=True`, strides 4–32) | The auxiliary heads need fine features |
| Vessel segmentation head | 1×1 conv on 7 × 7 | Small FPN-style decoder at ¼ resolution (80 × 80 for a 320 input, ~1.5 mm cells) | Fine enough to learn individual arteries |
| Attention head | Trained on corner-clipped targets; multiplies all features | Trained on correctly placed Gaussian heatmaps at ¼ resolution; downsampled to gate the deep features residually, f × (1 + a) | Gives a real localization signal, and can't zero out features if it's wrong |
| 3D aggregation | Conv3D + BatchNorm3d, then global average pooling | Conv3D + GroupNorm + SE (kept), then average and max pooling concatenated | Batch norm is noisy at batch 2–4. Average pooling dilutes a small lesion across the whole crop; max pooling keeps it |
| Metadata | Age, sex, modality | CT vs. MR flag from the DICOM Modality tag only. An auxiliary head predicts the subtype (CTA, MRA, T2, T1 post-contrast) from the image | Test DICOMs carry no age or sex, and their Modality tag can't tell MRA from T2. Inputs must match what inference sees |
| Augmentation | Random per slice | One draw per volume; flips swap left/right labels | Keeps the 3D structure and the labels correct |
| Losses | Focal with uniform α + weighted BCE; segmentation BCE; attention MSE | Weighted BCE (or class-balanced focal); segmentation Dice + BCE; heatmap with positive weighting | Each loss does what it's meant to |

**Compute.** With positions every 2 mm across a ~100 mm crop, each volume is about 50 backbone passes at 320 × 320. That's roughly 2× v1's cost per volume ((320/224)² × 50/48 ≈ 2.1). Keep gradient checkpointing, and add bf16 and channels-last (Hardware budget section).

**Optional, after the baseline works:** per-artery scores from the auxiliary heads, such as the highest aneurysm-heatmap value within a few mm of each predicted artery, averaged with the classifier's location outputs. Add it only if out-of-fold location AUCs are the weak point.

**Gate:** on fold 0, v2 beats the Phase 0 baseline on the competition metric, and the auxiliary heads visibly learn: the predicted vessel masks look like arteries, and heatmap peaks land near localizers on validation series.

## Phase 3: training, evaluation, TTA (about 1 week of compute)

One evaluation script scores everything (v1, every v2 run, every ablation) on the same out-of-fold predictions.

1. **Train fold 0 end to end first.** Only run all 5 folds once fold 0 clears the Phase 2 gate.
2. **Score with the competition metric** (Phase 0 code), plus the numbers that show how it behaves in use:
   - presence AUC, and the mean of the 13 location AUCs, reported separately
   - PR AUC for presence
   - sensitivity at a fixed false-positive rate
   - all of the above per modality, and for aneurysms under 3 mm vs. 3 mm or larger
3. **Test-time augmentation.** Average predictions over flips, swapping left/right labels on each left-right flip. The 2nd-place team's ablations credit TTA with roughly a 0.01–0.03 gain. Measure it on your own folds before relying on it.
4. **Label refinement loop.** Predict on all training data, review the disagreements by hand, fix labels, retrain. In the 2nd-place ablation, refined annotations were the largest single gain, though that row also included external vessel data.
5. **Ensembling last.** Average folds or a second architecture only after steps 1–4. It added the least in the 2nd-place ablations.
6. **Error review.** Sort out-of-fold misses by modality, location and size. Look at the 20 worst false negatives and false positives in 3D Slicer. Note the patterns: infundibula, bifurcations, MRI T2.

**Ablations to run** (one change at a time, same folds):

| Change | Question it answers |
| --- | --- |
| Crop resolution: 256 vs. 320 vs. 384 pixels across the same box | How much do small aneurysms gain from resolution, and what does it cost in time? |
| 2.5D (3 channels) vs. single slice | Is the depth context worth it? |
| Auxiliary heads on vs. off (each one separately) | Do vessel segmentation and heatmap supervision actually help classification? |
| Average pooling vs. average + max | Does max pooling help with small lesions? |
| CTA: one window vs. several windows as channels | Does extra contrast information help? |
| TTA on vs. off | Is the gain real on your folds? |
| Modality-subtype head on vs. off | Does predicting the scan type help the classifier? |

**Gate:** a 5-fold out-of-fold score above the Phase 0 baseline, with per-modality and per-size breakdowns, and a written error review. Then score the final model once on the held-out post-challenge series and report that number alongside the cross-validation score.

## Inference: what the test set allows

The evaluation API serves nearly 2,500 test series one at a time, in random order. Each series has to be processed on its own, from its DICOM files alone, using only these tags.

| Available | Tags |
| --- | --- |
| Geometry | ImagePositionPatient, ImageOrientationPatient, PixelSpacing, SliceThickness, SpacingBetweenSlices, PerFrameFunctionalGroupsSequence, FrameOfReferenceUID |
| Pixel decoding | Rows, Columns, BitsAllocated, BitsStored, HighBit, PixelRepresentation, PhotometricInterpretation, SamplesPerPixel, PlanarConfiguration, TransferSyntaxUID |
| Intensity | RescaleSlope, RescaleIntercept, RescaleType |
| Identity and type | Modality, InstanceNumber, SOPInstanceUID, SOPClassUID, StudyInstanceUID, PatientID |

**What's missing and what it means**

- **No PatientAge or PatientSex:** the metadata branch can't use them (Phase 0).
- **Modality is only CT or MR:** the MR subtype has to come from the image (Phase 2).
- **No SharedFunctionalGroupsSequence:** in multi-frame files, geometry that's normally stored once for all frames may be missing. Check where orientation and pixel spacing live in your multi-frame training files, and plan a fallback.
- **No WindowCenter or WindowWidth:** CT windows have to be fixed in your code, which v1 already does.

**Practices**

- **One loader for both:** a test-mode loader that deletes every non-allowed tag before preprocessing. Run validation through it.
- **Time per series:** check the competition's notebook runtime limit, divide by about 2,500, and keep preprocessing plus inference (with TTA) under that per series, with margin.
- **No assumptions across series:** don't rely on series order or on any other series.

## Hardware budget: RTX 4090 (24 GB), Ryzen 9 7950X, 96 GB RAM

The v1 bottleneck was likely the CPU re-decoding DICOM every epoch, not the GPU. Caching fixes that, and the crop keeps GPU cost at roughly 2× v1 per volume.

| Item | Estimate | Note |
| --- | --- | --- |
| Cached crop per series | 320 × 320 × 100 ≈ 10.2 M voxels | ~120 × 120 × 100 mm at 0.375 / 1 mm |
| Total cache, uint8 | ~45 GB | Fits on the 3.6 TB NVMe; most of it can stay in the OS page cache in 96 GB of RAM |
| Total cache, fp16 | ~89 GB | Store uint8 for CT after windowing. Consider fp16 only for MR if uint8 loses precision |
| Backbone passes per volume | ~50 at 320 × 320 × 3 | vs. 48 at 224 × 224 × 1 in v1 |

**Settings**

- bf16 autocast (supported on the 4090): no GradScaler needed, and fewer NaN batches than fp16.
- channels-last memory format, plus `torch.compile` once the code is stable.
- Keep gradient checkpointing over the backbone chunks.
- Batch size 2 with gradient accumulation of 4 (effective batch 8). GroupNorm makes small batches safe.
- Data loading: `np.load(..., mmap_mode="r")` on cached files, 12 workers, `persistent_workers=True`, `pin_memory=True`. Augment on the CPU in numpy. If the GPU is waiting on data, move augmentation onto the GPU.
- Optionally freeze the backbone's batch-norm statistics (pretrained), since its per-slice batches are correlated.

**Measure before committing:** time 50 training steps and record peak memory (`torch.cuda.max_memory_allocated`) at 256, 320 and 384 pixels. Then pick the largest that keeps one fold under about a day. I haven't measured these timings; they're the first thing to establish.

## Risks and open questions

| Risk | Effect | Mitigation |
| --- | --- | --- |
| The fixed crop misses some aneurysms (unusual anatomy, partial coverage) | Missed aneurysms the model can never see | Size the box from the localizer distribution (≥ 99.5% coverage); log every series where the head box looks abnormal |
| Partial head coverage | Some sites vary in neck and distal coverage, so the head-box heuristic can misplace the crop | Detect it (head box far smaller than typical) and fall back to centering on the skull base |
| Reorienting coronal and sagittal series to axial | Thick-slice reconstructions turn blurry along the new axis | Flag series with a slice thickness above about 2 mm; check per-orientation AUC |
| Few series have vessel masks | The segmentation head learns from a small fraction of series (count the files in segmentations/) | Keep its loss weight low; pseudo-label later if it helps |
| Small aneurysms (< 3 mm) vs. infundibula | The dataset paper notes they're hard to tell apart | Report AUC by size; review false positives at bifurcations |
| Curated prevalence | The paper says some sites oversampled positives, so scores won't match real-world performance | State this whenever you quote results |
| Train/test input mismatch | A model that leans on train.csv fields (age, sex, MR subtype) or tags missing at test scores well in validation, then fails at submission | Validate only through the test-mode loader; drop age and sex |

**Open questions**

- Does dataset.csv mark which series are post-challenge, so they can be held out cleanly?
- What format are the localizer coordinates stored in, and do multi-frame entries include a frame index?
- How many series are multi-frame, and where does their orientation and pixel spacing live without SharedFunctionalGroupsSequence?
- What's the notebook runtime limit, and therefore the time budget per test series?
- 2.5D positions every 2 mm vs. every 1 mm: decide from the timing measurements.

## Sources

- [The RSNA Intracranial Aneurysm (RSNA-ICA) Dataset](https://arxiv.org/pdf/2610.01135): series per patient and grouping IDs, the 178 vessel-mask series, site-dependent slice thickness, non-axial reconstructions, label rules
- [Intracranial Aneurysm Classification and Segmentation via Tri-Axial ROI and Multi-Task Learning](https://arxiv.org/pdf/2606.26706) (2nd place): competition metric, 2–5 mm seed boxes, loss weights, TTA with left/right swap, ablations, A100 training setup
- [Reproducibility and across-site transferability of an improved deep learning approach for aneurysm detection in TOF-MRA](https://pmc.ncbi.nlm.nih.gov/articles/PMC11322557/) (Sci. Rep. 2024): N4, resampling, cropping vs. skull stripping, 1 mm vs. 0.5 mm false positives
- [RSNA 2025 challenge page](https://www.rsna.org/artificial-intelligence/ai-image-challenge/intracranial-aneurysm-detection-ai-challenge): final rankings
- Your v1 `train.py` and the [rsna repo README](https://github.com/PMurph09/rsna)
- Kaggle competition data description (pasted by you): file layout, label columns, segmentation label values, the test-set DICOM tag allow-list, and the one-series-at-a-time evaluation API
- [RSNA-ICA dataset wiki](https://github.com/RSNA/AI-Challenge-Data/wiki/RSNA-Intracranial-Aneurysm-Detection-Dataset): MIRA access, archive size and contents, checksums, PatientGroupID grouping guidance
- [AWS Open Data registry entry](https://registry.opendata.aws/rsna-intracranial-aneurysm-detection-dataset/): the S3 copy is controlled access, linked to MIRA

The Phase 0 and Phase 1 code was run in Python with numpy and scikit-learn. Cache sizes and compute ratios are calculations; training times are not yet measured.
