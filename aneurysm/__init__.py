"""RSNA intracranial aneurysm pipeline v2.

Modules
-------
constants      label columns, left/right pairs, segmentation remap, test-set tag allow-list
metrics        competition metric and the extra evaluation numbers (Phase 0 / Phase 3)
augment        whole-volume augmentation with left/right label swapping (Phase 0)
dicom_io       test-mode DICOM loader: tag stripping, multi-frame splitting (Phase 0/1)
geometry       sorting along the slice normal, affines, reorientation, resampling (Phase 1)
localizers     coordinate parsing and point -> patient -> voxel mapping, heatmaps (Phase 1)
crop           head mask, head box, fixed physical crop fitted to localizers (Phase 1)
normalize      CT windows, MR N4 + z-score (Phase 1)
segmentation   NIfTI vessel masks: orientation check, remap, resample (Phase 1)
inventory      per-series header inventory and keep/fix/exclude decisions (Phase 1)
data           the RSNA-ICA release: file names, labels, holdout, size bands
splits         5-fold split grouped by PatientGroupID, plus the held-out sites (Phase 1)
preprocess     end-to-end series -> cropped volume (shared by cache build and inference)
cache          on-disk cache format with content hash and pipeline version (Phase 1)
checks         automated checks run on every cached series (Phase 1)
dataset        2.5D training dataset over the cache (Phase 2)
model          v2 network (Phase 2)
losses         classification, segmentation, heatmap and subtype losses (Phase 2)
trainer        bf16 training loop with accumulation and OOF prediction export (Phase 3)
tta            test-time augmentation with left/right swap (Phase 3)
inference      per-series predictor and the Kaggle predict() entry point
viz            figures for checks and reports
"""

PIPELINE_VERSION = "2.1.0"
