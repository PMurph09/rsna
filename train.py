"""
RSNA Intracranial Aneurysm Detection — Training Script
Multi-task architecture: classification head + auxiliary vessel segmentation
decoder + localizer-guided spatial attention. Segmentation and attention
heads act as regularizers during training; only the classifier runs at
inference.
"""

import ast
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch.amp import autocast, GradScaler
import timm
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class CFG:
    # Data
    num_slices = 48
    image_size = 224
    use_windowing = True
    num_seg_classes = 13  # vessel anatomy classes from NIfTI masks

    # Training
    batch_size = 4
    learning_rate = 1e-4
    weight_decay = 1e-5
    num_epochs = 100
    patience = 15
    train_val_split = 0.8

    # Model
    backbone = "efficientnet_b3"
    num_classes = 14  # 13 location classes + 1 overall presence
    dropout_rate = 0.3

    # Multi-task loss weights
    loss_weight_cls = 1.0       # classification
    loss_weight_seg = 0.3       # vessel segmentation (auxiliary)
    loss_weight_attn = 0.1      # localizer attention (auxiliary)

    # Loss
    focal_loss_alpha = 0.25
    focal_loss_gamma = 2.0

    # Feature map size (set dynamically by model init, used by dataset for
    # downsampling auxiliary targets to save memory)
    feature_map_size = 7  # default for efficientnet_b3 @ 224

    # Paths
    data_dir = "data"
    series_dir = "series"
    segmentation_dir = "segmentations"


ID_COL = "SeriesInstanceUID"
LABEL_COLS = [
    "Left Infraclinoid Internal Carotid Artery",
    "Right Infraclinoid Internal Carotid Artery",
    "Left Supraclinoid Internal Carotid Artery",
    "Right Supraclinoid Internal Carotid Artery",
    "Left Middle Cerebral Artery",
    "Right Middle Cerebral Artery",
    "Anterior Communicating Artery",
    "Left Anterior Cerebral Artery",
    "Right Anterior Cerebral Artery",
    "Left Posterior Communicating Artery",
    "Right Posterior Communicating Artery",
    "Basilar Tip",
    "Other Posterior Circulation",
    "Aneurysm Present",
]

# Maps NIfTI seg label → LABEL_COLS index (0-12, the 13 location columns).
# Used both for multi-task seg target encoding and for aligning predictions.
SEGMENTATION_LABEL_MAPPING = {
    1: 12,   # Other Posterior Circulation
    2: 11,   # Basilar Tip
    3: 10,   # Right Posterior Communicating Artery
    4: 9,    # Left Posterior Communicating Artery
    5: 1,    # Right Infraclinoid Internal Carotid Artery
    6: 0,    # Left Infraclinoid Internal Carotid Artery
    7: 3,    # Right Supraclinoid Internal Carotid Artery
    8: 2,    # Left Supraclinoid Internal Carotid Artery
    9: 5,    # Right Middle Cerebral Artery
    10: 4,   # Left Middle Cerebral Artery
    11: 8,   # Right Anterior Cerebral Artery
    12: 7,   # Left Anterior Cerebral Artery
    13: 6,   # Anterior Communicating Artery
}

# ---------------------------------------------------------------------------
# DICOM Processing
# ---------------------------------------------------------------------------

def apply_dicom_windowing(
    img: np.ndarray, window_center: float, window_width: float
) -> np.ndarray:
    img_min = window_center - window_width // 2
    img_max = window_center + window_width // 2
    img = np.clip(img, img_min, img_max)
    img = (img - img_min) / (img_max - img_min + 1e-7)
    return (img * 255).astype(np.uint8)


def get_windowing_params(modality: str) -> Tuple[float, float]:
    windows = {
        "CT": (40, 80),
        "CTA": (50, 350),
    }
    return windows.get(modality, (40, 80))


def _normalize_percentile(img: np.ndarray) -> np.ndarray:
    """Percentile-based normalization — better suited for MRI/MRA where
    pixel intensities are arbitrary and vendor-dependent."""
    p1, p99 = np.percentile(img, (1, 99))
    if p99 - p1 > 0:
        img = np.clip(img, p1, p99)
        img = ((img - p1) / (p99 - p1) * 255).astype(np.uint8)
    else:
        img = np.zeros_like(img, dtype=np.uint8)
    return img


def process_dicom_series_with_sop_map(
    series_path: str,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Like process_dicom_series but also returns a mapping from
    SOPInstanceUID → slice index in the resampled volume. Needed to
    place localizer heatmaps on the correct slice."""
    series_path = Path(series_path)

    all_filepaths = [
        os.path.join(root, f)
        for root, _, files in os.walk(series_path)
        for f in files
        if f.endswith(".dcm")
    ]

    if len(all_filepaths) == 0:
        volume = np.zeros(
            (CFG.num_slices, CFG.image_size, CFG.image_size), dtype=np.uint8
        )
        return volume, {}

    # Read headers to sort by spatial position and capture SOP UIDs
    ds_list: list[Tuple[float, str, str]] = []
    for fp in all_filepaths:
        try:
            ds = pydicom.dcmread(fp, stop_before_pixels=True, force=True)
            z = float(getattr(ds, "ImagePositionPatient", [0, 0, 0])[2])
            sop_uid = getattr(ds, "SOPInstanceUID", Path(fp).stem)
            ds_list.append((z, fp, sop_uid))
        except Exception:
            ds_list.append((0.0, fp, Path(fp).stem))
    ds_list.sort(key=lambda t: t[0])

    sorted_filepaths = [fp for _, fp, _ in ds_list]
    sorted_sops = [sop for _, _, sop in ds_list]

    slices: list[np.ndarray] = []
    modality = "CTA"

    for i, filepath in enumerate(sorted_filepaths):
        try:
            ds = pydicom.dcmread(filepath, force=True)
            img = ds.pixel_array.astype(np.float32)

            if img.ndim == 3:
                if img.shape[-1] == 3:
                    img = cv2.cvtColor(
                        img.astype(np.uint8), cv2.COLOR_BGR2GRAY
                    ).astype(np.float32)
                else:
                    img = img[:, :, 0]

            if i == 0:
                modality = getattr(ds, "Modality", "CT")

            if hasattr(ds, "RescaleSlope") and hasattr(ds, "RescaleIntercept"):
                img = img * ds.RescaleSlope + ds.RescaleIntercept

            if CFG.use_windowing and modality in ("CT", "CTA"):
                wc, ww = get_windowing_params(modality)
                img = apply_dicom_windowing(img, wc, ww)
            else:
                img = _normalize_percentile(img)

            img = cv2.resize(img, (CFG.image_size, CFG.image_size))
            slices.append(img)
        except Exception:
            continue

    n_orig = len(slices)
    sop_to_slice: Dict[str, int] = {}

    if n_orig == 0:
        volume = np.zeros(
            (CFG.num_slices, CFG.image_size, CFG.image_size), dtype=np.uint8
        )
    else:
        volume = np.array(slices)
        if n_orig > CFG.num_slices:
            indices = np.linspace(0, n_orig - 1, CFG.num_slices).astype(int)
            volume = volume[indices]
            # Map SOPs to resampled indices
            for new_idx, orig_idx in enumerate(indices):
                if orig_idx < len(sorted_sops):
                    sop_to_slice[sorted_sops[orig_idx]] = new_idx
        elif n_orig < CFG.num_slices:
            pad_size = CFG.num_slices - n_orig
            volume = np.pad(volume, ((0, pad_size), (0, 0), (0, 0)), mode="edge")
            for orig_idx, sop in enumerate(sorted_sops[:n_orig]):
                sop_to_slice[sop] = orig_idx
        else:
            for orig_idx, sop in enumerate(sorted_sops[:n_orig]):
                sop_to_slice[sop] = orig_idx

    return volume, sop_to_slice


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_and_split_data(
    data_dir: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    localizers_df = pd.read_csv(os.path.join(data_dir, "train_localizers.csv"))

    # Build a composite stratification key from modality, sex, age bin, and label
    age_bins = pd.cut(
        train_df["PatientAge"].fillna(50),
        bins=[0, 40, 55, 65, 75, 100],
        labels=["<40", "40-54", "55-64", "65-74", "75+"],
    )
    strat_key = (
        train_df["Modality"].astype(str) + "_"
        + train_df["PatientSex"].fillna("U").astype(str) + "_"
        + age_bins.astype(str) + "_"
        + train_df["Aneurysm Present"].astype(str)
    )

    train_indices, val_indices = train_test_split(
        range(len(train_df)),
        test_size=1 - CFG.train_val_split,
        stratify=strat_key,
        random_state=42,
    )

    train_split = train_df.iloc[train_indices].reset_index(drop=True)
    val_split = train_df.iloc[val_indices].reset_index(drop=True)

    print("Dataset split (stratified by modality + sex + age + label):")
    print(f"  Training samples:       {len(train_split)}")
    print(f"  Validation samples:     {len(val_split)}")
    print(f"  Training positive rate:  {train_split['Aneurysm Present'].mean():.3f}")
    print(f"  Validation positive rate:{val_split['Aneurysm Present'].mean():.3f}")

    return train_split, val_split, localizers_df


def parse_coordinates(coord_str: str) -> List[Tuple[float, float]]:
    if pd.isna(coord_str) or coord_str == "":
        return []
    try:
        coords = ast.literal_eval(coord_str) if isinstance(coord_str, str) else coord_str
        if not isinstance(coords, list):
            coords = [coords]
        return [(float(x), float(y)) for x, y in coords]
    except Exception:
        return []


def load_segmentation_mask(
    series_id: str, segmentation_dir: str
) -> Optional[np.ndarray]:
    """Load NIfTI vessel segmentation. Returns raw label volume (H, W, D)."""
    for ext in (".nii.gz", ".nii"):
        seg_path = os.path.join(segmentation_dir, f"{series_id}{ext}")
        if os.path.exists(seg_path):
            try:
                return nib.load(seg_path).get_fdata().astype(np.uint8)
            except Exception as e:
                print(f"Error loading segmentation for {series_id}: {e}")
                return None
    return None


def remap_seg_to_target(seg_slice: np.ndarray) -> np.ndarray:
    """Convert a NIfTI label slice (H, W) with values 1-13 into a multi-channel
    target (13, H, W) aligned with LABEL_COLS[0:13]."""
    h, w = seg_slice.shape
    target = np.zeros((CFG.num_seg_classes, h, w), dtype=np.float32)
    for nifti_label, col_idx in SEGMENTATION_LABEL_MAPPING.items():
        target[col_idx] = (seg_slice == nifti_label).astype(np.float32)
    return target


def build_localizer_heatmap(
    localizations: list,
    sop_to_slice_idx: Dict[str, int],
    image_size: int,
    num_slices: int,
    sigma: float = 10.0,
) -> np.ndarray:
    """Build a (S, H, W) Gaussian heatmap from localizer coordinates.
    Each aneurysm center gets a Gaussian blob on the correct slice."""
    heatmap = np.zeros((num_slices, image_size, image_size), dtype=np.float32)
    if not localizations:
        return heatmap

    for loc in localizations:
        sop_id = loc["sop_id"]
        coords = loc["coordinates"]
        if sop_id not in sop_to_slice_idx or not coords:
            continue
        s_idx = sop_to_slice_idx[sop_id]
        if s_idx >= num_slices:
            continue
        for (cx, cy) in coords:
            # Coordinates are in original image space; scale to image_size
            # (they may already be in the right range — clamp to be safe)
            cx = np.clip(cx, 0, image_size - 1)
            cy = np.clip(cy, 0, image_size - 1)
            # Create Gaussian
            y_grid, x_grid = np.ogrid[:image_size, :image_size]
            g = np.exp(-((x_grid - cx) ** 2 + (y_grid - cy) ** 2) / (2 * sigma ** 2))
            heatmap[s_idx] = np.maximum(heatmap[s_idx], g)
    return heatmap

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def _get_train_transforms():
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Affine(
                translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
                scale=(0.95, 1.05),
                rotate=(-10, 10),
                p=0.5,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.1, contrast_limit=0.1, p=0.3
            ),
            A.GaussNoise(std_range=(0.02, 0.1), p=0.2),
            A.Normalize(mean=[0.485], std=[0.229]),
            ToTensorV2(),
        ],
    )


def _get_val_transforms():
    return A.Compose(
        [
            A.Normalize(mean=[0.485], std=[0.229]),
            ToTensorV2(),
        ],
    )


class AneurysmDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        localizers_df: pd.DataFrame,
        data_dir: str,
        mode: str = "train",
    ):
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.series_dir = self.data_dir / CFG.series_dir
        self.segmentation_dir = self.data_dir / CFG.segmentation_dir
        self.mode = mode

        # Pre-build localizer lookup
        self.localizers_lookup: Dict[str, list] = {}
        for _, row in localizers_df.iterrows():
            sid = row["SeriesInstanceUID"]
            self.localizers_lookup.setdefault(sid, []).append(
                {
                    "sop_id": row["SOPInstanceUID"],
                    "coordinates": parse_coordinates(row["coordinates"]),
                }
            )

        self.transforms = (
            _get_train_transforms() if mode == "train" else _get_val_transforms()
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        series_id = row[ID_COL]

        # Load volume with SOP→slice mapping for localizer heatmaps
        volume, sop_to_slice = process_dicom_series_with_sop_map(
            str(self.series_dir / series_id)
        )
        volume = volume.astype(np.float32) / 255.0

        # ---- Vessel segmentation target (13-class, for auxiliary head) ----
        # Store at feature map resolution to save ~3 GB/batch of GPU memory
        fm = CFG.feature_map_size
        seg_target = np.zeros(
            (CFG.num_slices, CFG.num_seg_classes, fm, fm),
            dtype=np.float32,
        )
        has_seg = False
        raw_seg = load_segmentation_mask(series_id, str(self.segmentation_dir))
        if raw_seg is not None:
            has_seg = True
            n_seg = raw_seg.shape[2]
            if n_seg > CFG.num_slices:
                seg_indices = np.linspace(0, n_seg - 1, CFG.num_slices).astype(int)
            else:
                seg_indices = list(range(n_seg)) + [n_seg - 1] * max(
                    0, CFG.num_slices - n_seg
                )
            for i, si in enumerate(seg_indices[:CFG.num_slices]):
                # Resize to feature map size directly (nearest for label maps)
                seg_slice = cv2.resize(
                    raw_seg[:, :, si],
                    (fm, fm),
                    interpolation=cv2.INTER_NEAREST,
                )
                seg_target[i] = remap_seg_to_target(seg_slice)

        # ---- Localizer attention heatmap (at feature map resolution) ----
        localizations = self.localizers_lookup.get(series_id, [])
        attn_heatmap = build_localizer_heatmap(
            localizations, sop_to_slice, fm, CFG.num_slices,
            sigma=max(1.0, 10.0 * fm / CFG.image_size),
        )
        has_attn = len(localizations) > 0

        # ---- Apply slice-wise augmentations ----
        # Note: seg_target and attn_heatmap are at feature map resolution (fm×fm),
        # so they skip spatial augmentations (which operate at image_size).
        aug_slices = []
        for s in range(volume.shape[0]):
            transformed = self.transforms(image=volume[s])
            aug_slices.append(transformed["image"])

        volume_t = torch.stack(aug_slices)                      # (S, 1, H, W)
        attn_target_t = torch.as_tensor(attn_heatmap)           # (S, fm, fm)
        seg_target_t = torch.as_tensor(seg_target)              # (S, 13, fm, fm)

        # Labels
        labels = torch.as_tensor(row[LABEL_COLS].values.astype(np.float32))

        # Metadata vector: [age_norm, sex, CTA, MRA, MRI]  (5-dim, no leaked features)
        try:
            age = float(row["PatientAge"]) if pd.notna(row.get("PatientAge")) else 50.0
            age_norm = min(age, 100.0) / 100.0
        except Exception:
            age_norm = 0.5
        try:
            sex = 1.0 if row["PatientSex"] == "M" else 0.0
        except Exception:
            sex = 0.0

        modality_enc = torch.zeros(3)
        # Covers both CSV labels and raw DICOM Modality tags
        mod_map = {"CTA": 0, "CT": 0, "MRA": 1, "MR": 2, "MRI T2": 2, "MRI T1post": 2}
        if row["Modality"] in mod_map:
            modality_enc[mod_map[row["Modality"]]] = 1.0

        metadata = torch.cat(
            [
                torch.tensor([age_norm, sex], dtype=torch.float32),
                modality_enc,
            ]
        )

        return {
            "volume": volume_t,
            "labels": labels,
            "metadata": metadata,
            "series_id": series_id,
            "seg_target": seg_target_t,
            "has_seg": has_seg,
            "attn_target": attn_target_t,
            "has_attn": has_attn,
        }

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class Attention3D(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(in_channels, in_channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels // 8, in_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.attention(x)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        pt = torch.exp(-bce)
        loss = self.alpha * (1 - pt) ** self.gamma * bce
        return loss.mean() if self.reduction == "mean" else loss.sum()


class MultiModalAneurysmModel(nn.Module):
    """Multi-task model with three outputs:
    1. Classification head → (B, 14) aneurysm presence/location logits
    2. Vessel segmentation decoder (auxiliary) → (B*S, 13, h, w)
    3. Spatial attention head (auxiliary) → (B*S, 1, h, w)

    The seg decoder and attention head are only supervised during training
    (when ground-truth masks / localizer heatmaps are available). At
    inference only the classification head is used.
    """
    def __init__(
        self,
        backbone_name: str = "efficientnet_b2",
        num_classes: int = 14,
        num_seg_classes: int = 13,
        dropout_rate: float = 0.3,
    ):
        super().__init__()

        self.backbone_2d = timm.create_model(
            backbone_name,
            pretrained=True,
            in_chans=1,
            num_classes=0,
            global_pool="",
        )

        with torch.no_grad():
            dummy = torch.randn(1, 1, CFG.image_size, CFG.image_size)
            feat = self.backbone_2d(dummy)
            self.feature_channels = feat.shape[1]
            self.feature_size = feat.shape[-1]
            CFG.feature_map_size = self.feature_size  # update for dataset

        # --- Auxiliary: vessel segmentation decoder (lightweight 1x1 conv) ---
        self.seg_decoder = nn.Conv2d(self.feature_channels, num_seg_classes, 1)

        # --- Auxiliary: spatial attention head ---
        self.attn_head = nn.Sequential(
            nn.Conv2d(self.feature_channels, 1, 1),
            nn.Sigmoid(),
        )

        # --- 3D aggregation ---
        self.conv3d_1 = nn.Conv3d(self.feature_channels, 256, kernel_size=3, padding=1)
        self.bn3d_1 = nn.BatchNorm3d(256)
        self.conv3d_2 = nn.Conv3d(256, 128, kernel_size=3, padding=1)
        self.bn3d_2 = nn.BatchNorm3d(128)

        self.attention_1 = Attention3D(256)
        self.attention_2 = Attention3D(128)

        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.metadata_fc = nn.Linear(5, 32)  # age, sex, 3 modality flags

        # --- Classification head ---
        self.classifier = nn.Sequential(
            nn.Linear(128 + 32, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes),
        )

        # Init added layers — leave pretrained backbone alone
        for m in [self.conv3d_1, self.conv3d_2, self.bn3d_1, self.bn3d_2,
                  self.seg_decoder, self.metadata_fc, *self.classifier]:
            if isinstance(m, (nn.Conv3d, nn.Conv2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.constant_(m.bias, 0)

    def _backbone_forward(self, slices):
        """Wrapper for gradient checkpointing."""
        return self.backbone_2d(slices)

    def forward(self, volume, metadata):
        batch_size, num_slices = volume.shape[:2]

        # (B*S, 1, H, W)
        slices = volume.view(batch_size * num_slices, *volume.shape[2:])

        # Chunked backbone forward (smaller chunks = lower peak memory)
        chunk_size = 16
        feat_chunks = []
        for i in range(0, slices.shape[0], chunk_size):
            chunk = slices[i : i + chunk_size]
            if self.training:
                feat = grad_checkpoint(self._backbone_forward, chunk, use_reentrant=False)
            else:
                feat = self._backbone_forward(chunk)
            feat_chunks.append(feat)

        features_2d = torch.cat(feat_chunks, dim=0)  # (B*S, C, h, w)

        # --- Auxiliary heads (operate on 2D per-slice features) ---
        seg_logits = self.seg_decoder(features_2d)     # (B*S, 13, h, w)
        attn_map = self.attn_head(features_2d)         # (B*S, 1, h, w)

        # Apply learned attention to features before 3D aggregation
        features_2d = features_2d * attn_map

        # --- 3D aggregation ---
        C, h, w = features_2d.shape[1:]
        features_3d = features_2d.view(batch_size, num_slices, C, h, w)
        features_3d = features_3d.permute(0, 2, 1, 3, 4)  # (B, C, S, h, w)

        x = F.relu(self.bn3d_1(self.conv3d_1(features_3d)))
        x = self.attention_1(x)
        x = F.relu(self.bn3d_2(self.conv3d_2(x)))
        x = self.attention_2(x)

        x = self.global_pool(x).view(batch_size, -1)

        meta_feat = F.relu(self.metadata_fc(metadata))
        combined = torch.cat([x, meta_feat], dim=1)
        cls_logits = self.classifier(combined)

        return {
            "cls_logits": cls_logits,    # (B, 14)
            "seg_logits": seg_logits,    # (B*S, 13, h, w)
            "attn_map": attn_map,        # (B*S, 1, h, w)
        }

# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

def _pos_weights_from_df(df: pd.DataFrame, device: torch.device) -> torch.Tensor:
    """Compute positive-class weights directly from the DataFrame labels."""
    counts = df[LABEL_COLS].sum(axis=0).values.astype(np.float32)
    total = len(df)
    neg = total - counts
    weights = neg / (counts + 1e-8)
    weights = np.clip(weights, 1.0, 50.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        modality_name: str = "general",
        train_df: Optional[pd.DataFrame] = None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.modality_name = modality_name

        pos_weights = (
            _pos_weights_from_df(train_df, device)
            if train_df is not None
            else torch.ones(CFG.num_classes, device=device)
        )

        self.focal_loss = FocalLoss(
            alpha=CFG.focal_loss_alpha, gamma=CFG.focal_loss_gamma
        )
        self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weights)

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=CFG.learning_rate, weight_decay=CFG.weight_decay
        )
        # Linear warmup for 5 epochs, then cosine annealing
        self.warmup_epochs = 5
        self.cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )

        self.use_amp = device.type == "cuda"
        self.scaler = GradScaler("cuda", enabled=self.use_amp)

        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self.val_aucs: list[float] = []
        self.best_val_auc = 0.0
        self.best_val_loss = float("inf")
        self.patience_counter = 0

    def _compute_multitask_loss(self, out_dict, batch):
        """Compute combined classification + auxiliary losses."""
        labels = batch["labels"].to(self.device)
        cls_logits = out_dict["cls_logits"].float()

        # --- Primary: classification loss ---
        cls_loss = (
            0.7 * self.focal_loss(cls_logits, labels)
            + 0.3 * self.bce_loss(cls_logits, labels)
        )
        total_loss = CFG.loss_weight_cls * cls_loss

        # --- Auxiliary: vessel segmentation loss ---
        has_seg = batch["has_seg"]  # bool tensor (B,)
        if has_seg.any():
            seg_target = batch["seg_target"].to(self.device)  # (B, S, 13, fm, fm)
            seg_logits = out_dict["seg_logits"]               # (B*S, 13, fm, fm)
            B = seg_target.shape[0]
            S = seg_target.shape[1]
            fm = seg_target.shape[-1]
            # Flatten seg_target to (B*S, 13, fm, fm)
            seg_target_flat = seg_target.view(B * S, CFG.num_seg_classes, fm, fm)
            # Mask: only compute loss for samples with seg ground truth
            has_seg_expanded = has_seg.unsqueeze(1).expand(-1, S).reshape(B * S)
            seg_logits_masked = seg_logits[has_seg_expanded]
            seg_target_masked = seg_target_flat[has_seg_expanded]
            if seg_logits_masked.numel() > 0:
                seg_loss = F.binary_cross_entropy_with_logits(
                    seg_logits_masked, seg_target_masked
                )
                total_loss = total_loss + CFG.loss_weight_seg * seg_loss

        # --- Auxiliary: localizer attention loss ---
        has_attn = batch["has_attn"]  # bool tensor (B,)
        if has_attn.any():
            attn_target = batch["attn_target"].to(self.device)  # (B, S, fm, fm)
            attn_map = out_dict["attn_map"]                     # (B*S, 1, fm, fm)
            B = attn_target.shape[0]
            S = attn_target.shape[1]
            fm = attn_target.shape[-1]
            # Flatten to (B*S, 1, fm, fm)
            attn_target_flat = attn_target.view(B * S, 1, fm, fm)
            has_attn_expanded = has_attn.unsqueeze(1).expand(-1, S).reshape(B * S)
            attn_map_masked = attn_map[has_attn_expanded]
            attn_target_masked = attn_target_flat[has_attn_expanded]
            if attn_map_masked.numel() > 0:
                attn_loss = F.mse_loss(attn_map_masked, attn_target_masked)
                total_loss = total_loss + CFG.loss_weight_attn * attn_loss

        return total_loss, cls_logits

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)

        for batch_idx, batch in enumerate(self.train_loader):
            volume = batch["volume"].to(self.device)
            metadata = batch["metadata"].to(self.device)

            self.optimizer.zero_grad()

            with autocast("cuda", enabled=self.use_amp):
                out_dict = self.model(volume, metadata)
                loss, _ = self._compute_multitask_loss(out_dict, batch)

            if torch.isnan(loss):
                print(f"  WARNING: NaN loss at batch {batch_idx}, skipping")
                self.optimizer.zero_grad()
                continue

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            if batch_idx % 10 == 0:
                print(f"  Batch {batch_idx}/{num_batches}  loss={loss.item():.4f}")

        return total_loss / num_batches

    @torch.no_grad()
    def validate_epoch(self) -> Tuple[float, float, list]:
        """Validate using classification loss and AUC only."""
        self.model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []

        for batch in self.val_loader:
            volume = batch["volume"].to(self.device)
            labels = batch["labels"].to(self.device)
            metadata = batch["metadata"].to(self.device)

            with autocast("cuda", enabled=self.use_amp):
                out_dict = self.model(volume, metadata)
                cls_logits = out_dict["cls_logits"].float()
                loss = (
                    0.7 * self.focal_loss(cls_logits, labels)
                    + 0.3 * self.bce_loss(cls_logits, labels)
                )
            if not torch.isnan(loss):
                total_loss += loss.item()
            preds = torch.sigmoid(cls_logits.clamp(-20, 20)).cpu()
            preds = torch.nan_to_num(preds, nan=0.5)
            all_preds.append(preds)
            all_labels.append(labels.cpu())

        avg_loss = total_loss / len(self.val_loader)
        preds = torch.cat(all_preds).numpy()
        labels = torch.cat(all_labels).numpy()

        aucs = []
        for i in range(labels.shape[1]):
            if len(np.unique(labels[:, i])) > 1:
                aucs.append(roc_auc_score(labels[:, i], preds[:, i]))
        mean_auc = float(np.mean(aucs)) if aucs else 0.5
        return avg_loss, mean_auc, aucs

    def train(self):
        print(f"Starting training for {self.modality_name} model ...")
        for epoch in range(CFG.num_epochs):
            print(f"\nEpoch {epoch + 1}/{CFG.num_epochs}")
            print("-" * 50)

            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)

            val_loss, val_auc, class_aucs = self.validate_epoch()
            self.val_losses.append(val_loss)
            self.val_aucs.append(val_auc)

            # LR schedule: linear warmup then cosine
            if epoch < self.warmup_epochs:
                warmup_factor = (epoch + 1) / self.warmup_epochs
                for pg in self.optimizer.param_groups:
                    pg["lr"] = CFG.learning_rate * warmup_factor
            else:
                self.cosine_scheduler.step()

            print(f"Train loss: {train_loss:.4f}")
            print(f"Val   loss: {val_loss:.4f}  AUC: {val_auc:.4f}")
            print(f"LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            for i, auc_val in enumerate(class_aucs):
                print(f"  {LABEL_COLS[i]}: {auc_val:.3f}")

            if val_auc > self.best_val_auc:
                self.best_val_auc = val_auc
                self.best_val_loss = val_loss
                self.patience_counter = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "val_loss": val_loss,
                        "val_auc": val_auc,
                        "class_aucs": class_aucs,
                    },
                    f"best_model_{self.modality_name.lower()}.pth",
                )
                print(f"  -> New best model saved (AUC {val_auc:.4f})")
            else:
                self.patience_counter += 1
                if self.patience_counter >= CFG.patience:
                    print(f"Early stopping after {epoch + 1} epochs")
                    break

        print(
            f"Training complete for {self.modality_name}. "
            f"Best val AUC: {self.best_val_auc:.4f}"
        )

# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_model() -> MultiModalAneurysmModel:
    return MultiModalAneurysmModel(
        backbone_name=CFG.backbone,
        num_classes=CFG.num_classes,
        num_seg_classes=CFG.num_seg_classes,
        dropout_rate=CFG.dropout_rate,
    )

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df, val_df, localizers_df = load_and_split_data(CFG.data_dir)

    print(f"\nDataset Statistics:")
    print(f"  Total series: {len(train_df) + len(val_df)}")
    print(
        f"  Series with localizations: "
        f"{localizers_df['SeriesInstanceUID'].nunique()}"
    )

    seg_dir = Path(CFG.data_dir) / CFG.segmentation_dir
    if seg_dir.exists():
        print(f"  Available segmentations: {len(list(seg_dir.glob('*.nii*')))}")

    print("\nModality distribution (train):")
    for mod in train_df["Modality"].value_counts().items():
        print(f"  {mod[0]}: {mod[1]}")

    print("\nLabel distribution (train):")
    for label in LABEL_COLS:
        pos = train_df[label].sum()
        print(f"  {label}: {pos}/{len(train_df)} ({pos / len(train_df):.3f})")

    print(f'\n{"=" * 60}')
    print(f"Training single unified model  "
          f"(train={len(train_df)}, val={len(val_df)})")
    print("=" * 60)

    train_ds = AneurysmDataset(
        train_df, localizers_df, CFG.data_dir, mode="train",
    )
    val_ds = AneurysmDataset(
        val_df, localizers_df, CFG.data_dir, mode="val",
    )

    train_loader = DataLoader(
        train_ds, batch_size=CFG.batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=CFG.batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    model = create_model()
    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Backbone: {CFG.backbone}")
    print(f"Parameters: {total_p:,} (trainable: {train_p:,})")

    if device.type == "cuda":
        model = torch.compile(model)
        print("Model compiled with torch.compile")

    trainer = Trainer(
        model, train_loader, val_loader, device, "unified",
        train_df=train_df,
    )
    trainer.train()

    with open("training_history.json", "w") as f:
        json.dump(
            {
                "train_losses": trainer.train_losses,
                "val_losses": trainer.val_losses,
                "val_aucs": trainer.val_aucs,
                "best_val_auc": trainer.best_val_auc,
                "best_val_loss": trainer.best_val_loss,
            },
            f,
            indent=2,
        )

    print(f'\n{"=" * 60}')
    print("Training complete. Checkpoint: best_model_unified.pth")
    print("=" * 60)


if __name__ == "__main__":
    main()
