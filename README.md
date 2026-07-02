# RSNA 2024 Intracranial Aneurysm Detection

Multi-modal deep learning pipeline for detecting and localizing intracranial aneurysms across 13 anatomical locations from 3D medical imaging (CTA, MRA, MRI T2, MRI T1post).

Built for the [RSNA 2024 Intracranial Aneurysm Detection](https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection) Kaggle competition.

## Solution Overview

Four modality-specific specialist models (CTA, MRA, MRI T2, MRI T1post), each using a 2D pretrained backbone for per-slice feature extraction followed by 3D convolutional aggregation with channel attention. At inference time, each test series is routed to the appropriate specialist based on the DICOM `Modality` tag.

### Key Elements

- **Stage 1: DICOM Preprocessing** — Slices sorted by `ImagePositionPatient` z-coordinate, with modality-appropriate normalization (HU windowing for CT/CTA, percentile-based for MRI/MRA). Volumes resampled to a fixed 32 slices at 224x224 resolution.

- **Stage 2: Modality-Specific Training** — Each imaging modality gets a dedicated model with a tailored backbone, trained independently with stratified train/val splits preserving class balance.

- **Multi-task Classification** — 14 simultaneous binary predictions (13 anatomical locations + overall aneurysm presence) using combined focal loss (0.7) + class-weighted BCE loss (0.3) to handle severe label imbalance (0.9%–8.4% positive rates per location).

### Architecture

```
DICOM Series (variable slices)
    |
    v
Slice Sampling (32 equidistant slices, 224x224)
    |
    v
2D Backbone (EfficientNet-B2/B3 or ResNet-50, pretrained)
    + optional vessel segmentation as 2nd input channel
    |
    v
3D Conv Layers (BatchNorm + Squeeze-and-Excitation Attention)
    |
    v
Adaptive Global Pooling
    |
    v
Metadata MLP (age, sex, modality one-hot, localization count)
    |
    v
Classifier Head -> 14 sigmoid outputs
```

### Training Details

| Setting | Value |
|---------|-------|
| Optimizer | AdamW (lr=1e-4, weight_decay=1e-5) |
| Scheduler | Cosine annealing with warm restarts (T_0=10, T_mult=2) |
| Loss | 0.7 * Focal Loss (alpha=0.25, gamma=2.0) + 0.3 * Weighted BCE |
| Batch size | 4 |
| Precision | Mixed (FP16 autocast + GradScaler) |
| Gradient clipping | Max norm 1.0 |
| Gradient checkpointing | Backbone forward pass in chunks of 32 |
| Early stopping | Patience 15 epochs on validation AUC |
| Augmentation | HorizontalFlip, Affine (shift/scale/rotate), RandomBrightnessContrast, GaussNoise |
| Compilation | `torch.compile` for fused kernels |

## Results

### Validation AUC (per modality)

| Modality | Backbone | Train Samples | Val Samples | Best Val AUC | Epochs |
|----------|----------|--------------|-------------|-------------|--------|
| CTA | EfficientNet-B3 | 1,450 | 358 | 0.7896 | 25 |
| MRA | EfficientNet-B2 | 1,002 | 250 | 0.8056 | 25 |
| MRI T2 | ResNet-50 | 786 | 197 | 0.8754 | 25 |
| MRI T1post | EfficientNet-B2 | 244 | 61 | 0.8481 | 25 |

### Test Set Performance

_Pending submission results._

## Dataset

The competition provides 3D medical imaging series across multiple modalities:

| Modality | Series Count |
|----------|-------------|
| CTA | 1,808 |
| MRA | 1,252 |
| MRI T2 | 983 |
| MRI T1post | 305 |
| **Total** | **4,348** |

- **14 prediction targets:** 13 anatomical locations + overall aneurysm presence
- **356 NIfTI vessel segmentation masks** as auxiliary training data
- **1,863 series** with localization coordinate annotations
- Highly imbalanced: individual location labels range from 0.9% to 8.4% positive rate

## Hardware Used

- **GPU:** NVIDIA RTX 4090 (24GB VRAM)
- **Training time:** ~25 epochs per modality, ~2-3 hours total
- **Inference:** Kaggle T4 GPU environment

## Project Structure

```
rsna/
  train.py                        # Training script (run locally)
  inference.ipynb                 # Inference notebook (Kaggle submission)
  requirements.txt                # Python dependencies
  training_history_cta.json       # Training metrics per epoch
  training_history_mra.json
  training_history_mri t2.json
  training_history_mri t1post.json
```

## Installation

```bash
git clone https://github.com/PMurph09/rsna.git
cd rsna
pip install -r requirements.txt
```

For CUDA-specific PyTorch (if not auto-detected):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

## Training

Place competition data in `data/` with the following structure:
```
data/
  train.csv
  train_localizers.csv
  series/
    <SeriesInstanceUID>/
      *.dcm
  segmentations/
    <SeriesInstanceUID>.nii.gz
```

Run training:
```bash
python train.py
```

This trains specialist models for each modality sequentially. Outputs:
- `best_model_*.pth` — model checkpoints (state_dict + optimizer + metrics)
- `training_history_*.json` — per-epoch loss and AUC curves

## Inference

1. Upload `inference.ipynb` and the four `best_model_*.pth` checkpoints to Kaggle as a dataset
2. Create a new Kaggle notebook, attach the model dataset and competition data
3. Update `MODEL_PATHS` in the notebook to point to your uploaded checkpoint paths
4. Run all cells — the notebook starts the evaluation server which receives test series one at a time and returns per-series predictions

The predict function:
- Reads the DICOM series and detects modality from tags
- Routes to the appropriate specialist model
- Returns probabilities for all 14 targets

## Requirements

- Python 3.10+
- PyTorch 2.0+
- CUDA-capable GPU
- See `requirements.txt` for full dependency list
