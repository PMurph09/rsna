"""
RSNA Intracranial Aneurysm Detection — Training Script
Trains modality-specific models (CTA / MRA / MRI) with optional vessel
segmentation input, then saves the best checkpoint per modality.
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
    num_slices = 64
    image_size = 224
    use_windowing = True

    # Training
    batch_size = 8
    learning_rate = 1e-4
    weight_decay = 1e-5
    num_epochs = 100
    patience = 15
    train_val_split = 0.8

    # Model
    backbone = "efficientnet_b2"
    num_classes = 14  # 13 location classes + 1 overall presence
    dropout_rate = 0.3
    use_segmentation = True

    # Ensemble
    modality_specific_models = ["CTA", "MRA", "MRI"]

    # Loss
    pos_weight_factor = 2.0
    focal_loss_alpha = 0.25
    focal_loss_gamma = 2.0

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


def process_dicom_series(series_path: str) -> Tuple[np.ndarray, Dict]:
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
        return volume, {"age": 50, "sex": 0, "modality": "CT"}

    # --- Read all DICOM headers to sort by spatial position ----------------
    ds_list: list[Tuple[float, str]] = []
    for fp in all_filepaths:
        try:
            ds = pydicom.dcmread(fp, stop_before_pixels=True, force=True)
            z = float(getattr(ds, "ImagePositionPatient", [0, 0, 0])[2])
            ds_list.append((z, fp))
        except Exception:
            ds_list.append((0.0, fp))
    ds_list.sort(key=lambda t: t[0])
    sorted_filepaths = [fp for _, fp in ds_list]

    slices: list[np.ndarray] = []
    metadata: Dict = {}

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
                metadata["modality"] = getattr(ds, "Modality", "CT")
                try:
                    age_str = getattr(ds, "PatientAge", "050Y")
                    age = int("".join(filter(str.isdigit, age_str[:3])) or "50")
                    metadata["age"] = min(age, 100)
                except Exception:
                    metadata["age"] = 50
                try:
                    sex = getattr(ds, "PatientSex", "M")
                    metadata["sex"] = 1 if sex == "M" else 0
                except Exception:
                    metadata["sex"] = 0

            if hasattr(ds, "RescaleSlope") and hasattr(ds, "RescaleIntercept"):
                img = img * ds.RescaleSlope + ds.RescaleIntercept

            modality = metadata.get("modality", "CT")
            if CFG.use_windowing and modality in ("CT", "CTA"):
                wc, ww = get_windowing_params(modality)
                img = apply_dicom_windowing(img, wc, ww)
            else:
                img = _normalize_percentile(img)

            img = cv2.resize(img, (CFG.image_size, CFG.image_size))
            slices.append(img)
        except Exception as e:
            print(f"Error processing {filepath}: {e}")
            continue

    if len(slices) == 0:
        volume = np.zeros(
            (CFG.num_slices, CFG.image_size, CFG.image_size), dtype=np.uint8
        )
    else:
        volume = np.array(slices)
        if len(slices) > CFG.num_slices:
            indices = np.linspace(0, len(slices) - 1, CFG.num_slices).astype(int)
            volume = volume[indices]
        elif len(slices) < CFG.num_slices:
            pad_size = CFG.num_slices - len(slices)
            volume = np.pad(volume, ((0, pad_size), (0, 0), (0, 0)), mode="edge")

    return volume, metadata

# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_and_split_data(
    data_dir: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    localizers_df = pd.read_csv(os.path.join(data_dir, "train_localizers.csv"))

    train_indices, val_indices = train_test_split(
        range(len(train_df)),
        test_size=1 - CFG.train_val_split,
        stratify=train_df["Aneurysm Present"],
        random_state=42,
    )

    train_split = train_df.iloc[train_indices].reset_index(drop=True)
    val_split = train_df.iloc[val_indices].reset_index(drop=True)

    print("Dataset split:")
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
    for ext in (".nii.gz", ".nii"):
        seg_path = os.path.join(segmentation_dir, f"{series_id}{ext}")
        if os.path.exists(seg_path):
            try:
                return nib.load(seg_path).get_fdata().astype(np.uint8)
            except Exception as e:
                print(f"Error loading segmentation for {series_id}: {e}")
                return None
    return None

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
        additional_targets={"seg": "mask"},
    )


def _get_val_transforms():
    return A.Compose(
        [
            A.Normalize(mean=[0.485], std=[0.229]),
            ToTensorV2(),
        ],
        additional_targets={"seg": "mask"},
    )


class AneurysmDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        localizers_df: pd.DataFrame,
        data_dir: str,
        mode: str = "train",
        target_modality: Optional[str] = None,
    ):
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.series_dir = self.data_dir / CFG.series_dir
        self.segmentation_dir = self.data_dir / CFG.segmentation_dir
        self.mode = mode

        if target_modality:
            self.df = self.df[self.df["Modality"] == target_modality].reset_index(
                drop=True
            )

        # Pre-build localizer lookup
        self.localizers_lookup: Dict[str, list] = {}
        for _, row in localizers_df.iterrows():
            sid = row["SeriesInstanceUID"]
            self.localizers_lookup.setdefault(sid, []).append(
                {
                    "sop_id": row["SOPInstanceUID"],
                    "coordinates": parse_coordinates(row["coordinates"]),
                    "location": row["location"],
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

        # Load volume
        volume, _ = process_dicom_series(str(self.series_dir / series_id))
        volume = volume.astype(np.float32) / 255.0

        # Load segmentation
        seg_volume = None
        if CFG.use_segmentation:
            seg_mask = load_segmentation_mask(series_id, str(self.segmentation_dir))
            if seg_mask is not None:
                seg_volume = np.zeros_like(volume, dtype=np.float32)
                for i in range(volume.shape[0]):
                    if i < seg_mask.shape[2]:
                        seg_slice = cv2.resize(
                            seg_mask[:, :, i].astype(np.uint8),
                            (CFG.image_size, CFG.image_size),
                            interpolation=cv2.INTER_NEAREST,
                        ).astype(np.float32)
                        seg_volume[i] = seg_slice

        # Apply slice-wise augmentations (image + seg share same random state)
        aug_slices, aug_seg_slices = [], []
        for s in range(volume.shape[0]):
            seg_in = (
                seg_volume[s] if seg_volume is not None
                else np.zeros((CFG.image_size, CFG.image_size), dtype=np.float32)
            )
            transformed = self.transforms(image=volume[s], seg=seg_in)
            aug_slices.append(transformed["image"])            # (1, H, W) tensor
            seg_out = transformed["seg"]
            if isinstance(seg_out, torch.Tensor):
                aug_seg_slices.append(seg_out.detach().clone().float())
            else:
                aug_seg_slices.append(torch.as_tensor(seg_out, dtype=torch.float32))

        volume_t = torch.stack(aug_slices)                     # (S, 1, H, W)
        seg_t = torch.stack(aug_seg_slices)                    # (S, H, W)

        # Labels
        labels = torch.as_tensor(row[LABEL_COLS].values.astype(np.float32))

        # Metadata vector: [age_norm, sex, CTA, MRA, MRI, num_loc_norm]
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
        mod_map = {"CTA": 0, "MRA": 1, "MRI": 2}
        if row["Modality"] in mod_map:
            modality_enc[mod_map[row["Modality"]]] = 1.0

        localizations = self.localizers_lookup.get(series_id, [])
        metadata = torch.cat(
            [
                torch.tensor([age_norm, sex], dtype=torch.float32),
                modality_enc,
                torch.tensor([len(localizations) / 10.0], dtype=torch.float32),
            ]
        )

        result = {
            "volume": volume_t,
            "labels": labels,
            "metadata": metadata,
            "series_id": series_id,
        }
        if CFG.use_segmentation:
            result["segmentation"] = seg_t
        return result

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
    def __init__(
        self,
        backbone_name: str = "efficientnet_b2",
        num_classes: int = 14,
        dropout_rate: float = 0.3,
        use_segmentation: bool = False,
    ):
        super().__init__()
        self.use_segmentation = use_segmentation
        input_channels = 2 if use_segmentation else 1

        self.backbone_2d = timm.create_model(
            backbone_name,
            pretrained=True,
            in_chans=input_channels,
            num_classes=0,
            global_pool="",
        )

        with torch.no_grad():
            dummy = torch.randn(1, input_channels, CFG.image_size, CFG.image_size)
            feat = self.backbone_2d(dummy)
            self.feature_channels = feat.shape[1]
            self.feature_size = feat.shape[-1]

        self.conv3d_1 = nn.Conv3d(self.feature_channels, 256, kernel_size=3, padding=1)
        self.bn3d_1 = nn.BatchNorm3d(256)
        self.conv3d_2 = nn.Conv3d(256, 128, kernel_size=3, padding=1)
        self.bn3d_2 = nn.BatchNorm3d(128)

        self.attention_1 = Attention3D(256)
        self.attention_2 = Attention3D(128)

        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.metadata_fc = nn.Linear(6, 32)

        self.classifier = nn.Sequential(
            nn.Linear(128 + 32, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes),
        )

        # Only init the layers we added — leave pretrained backbone alone
        for m in [self.conv3d_1, self.conv3d_2, self.bn3d_1, self.bn3d_2,
                  self.metadata_fc, *self.classifier]:
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.constant_(m.bias, 0)

    def _backbone_forward(self, slices):
        """Wrapper for gradient checkpointing."""
        return self.backbone_2d(slices)

    def forward(self, volume, metadata, segmentation=None):
        batch_size, num_slices = volume.shape[:2]

        # Build (B*S, C_in, H, W) input
        slices = volume.view(batch_size * num_slices, *volume.shape[2:])

        if self.use_segmentation and segmentation is not None:
            seg = segmentation.view(batch_size * num_slices, 1,
                                    segmentation.shape[-2], segmentation.shape[-1])
            slices = torch.cat([slices, seg], dim=1)
        elif self.use_segmentation:
            zeros = torch.zeros(
                batch_size * num_slices, 1, volume.shape[-2], volume.shape[-1],
                device=volume.device,
            )
            slices = torch.cat([slices, zeros], dim=1)

        # Process in chunks to limit peak memory
        chunk_size = 32
        feat_chunks = []
        for i in range(0, slices.shape[0], chunk_size):
            chunk = slices[i : i + chunk_size]
            if self.training:
                feat = grad_checkpoint(self._backbone_forward, chunk, use_reentrant=False)
            else:
                feat = self._backbone_forward(chunk)
            feat_chunks.append(feat)

        features_2d = torch.cat(feat_chunks, dim=0)  # (B*S, C_feat, h, w)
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
        return self.classifier(combined)

# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

def _pos_weights_from_df(df: pd.DataFrame, device: torch.device) -> torch.Tensor:
    """Compute positive-class weights directly from the DataFrame labels."""
    counts = df[LABEL_COLS].sum(axis=0).values.astype(np.float32)
    total = len(df)
    neg = total - counts
    weights = neg / (counts + 1e-8)
    weights = np.clip(weights, 1.0, 10.0)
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
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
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

    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)

        for batch_idx, batch in enumerate(self.train_loader):
            volume = batch["volume"].to(self.device)
            labels = batch["labels"].to(self.device)
            metadata = batch["metadata"].to(self.device)
            seg = batch.get("segmentation")
            if seg is not None:
                seg = seg.to(self.device)

            self.optimizer.zero_grad()

            with autocast("cuda", enabled=self.use_amp):
                outputs = self.model(volume, metadata, seg)
                loss = (
                    0.7 * self.focal_loss(outputs, labels)
                    + 0.3 * self.bce_loss(outputs, labels)
                )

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
        self.model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []

        for batch in self.val_loader:
            volume = batch["volume"].to(self.device)
            labels = batch["labels"].to(self.device)
            metadata = batch["metadata"].to(self.device)
            seg = batch.get("segmentation")
            if seg is not None:
                seg = seg.to(self.device)

            with autocast("cuda", enabled=self.use_amp):
                outputs = self.model(volume, metadata, seg)
                loss = (
                    0.7 * self.focal_loss(outputs, labels)
                    + 0.3 * self.bce_loss(outputs, labels)
                )
            total_loss += loss.item()
            all_preds.append(torch.sigmoid(outputs.float()).cpu())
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
            self.scheduler.step()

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

MODALITY_BACKBONES = {
    "CTA": "efficientnet_b3",
    "MRA": "efficientnet_b2",
    "MRI": "resnet50",
}


def create_modality_specific_model(
    modality: str,
    backbone: Optional[str] = None,
    use_segmentation: bool = False,
) -> MultiModalAneurysmModel:
    backbone_name = backbone or MODALITY_BACKBONES.get(modality, "efficientnet_b2")
    return MultiModalAneurysmModel(
        backbone_name=backbone_name,
        num_classes=CFG.num_classes,
        dropout_rate=CFG.dropout_rate,
        use_segmentation=use_segmentation,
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
    for mod in ["CTA", "MRA", "MRI"]:
        print(f"  {mod}: {(train_df['Modality'] == mod).sum()}")

    print("\nLabel distribution (train):")
    for label in LABEL_COLS:
        pos = train_df[label].sum()
        print(f"  {label}: {pos}/{len(train_df)} ({pos / len(train_df):.3f})")

    for modality in CFG.modality_specific_models:
        mod_train = train_df[train_df["Modality"] == modality]
        mod_val = val_df[val_df["Modality"] == modality]
        if len(mod_train) == 0:
            print(f"\nSkipping {modality} — no training samples")
            continue

        print(f'\n{"=" * 60}')
        print(f"Training {modality} specialist  "
              f"(train={len(mod_train)}, val={len(mod_val)})")
        print("=" * 60)

        train_ds = AneurysmDataset(
            mod_train, localizers_df, CFG.data_dir,
            mode="train", target_modality=modality,
        )
        val_ds = AneurysmDataset(
            mod_val, localizers_df, CFG.data_dir,
            mode="val", target_modality=modality,
        )

        train_loader = DataLoader(
            train_ds, batch_size=CFG.batch_size, shuffle=True,
            num_workers=4, pin_memory=True, drop_last=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=CFG.batch_size, shuffle=False,
            num_workers=4, pin_memory=True,
        )

        model = create_modality_specific_model(
            modality, use_segmentation=CFG.use_segmentation
        )
        total_p = sum(p.numel() for p in model.parameters())
        train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Parameters: {total_p:,} (trainable: {train_p:,})")

        if device.type == "cuda":
            model = torch.compile(model)
            print("Model compiled with torch.compile")

        trainer = Trainer(
            model, train_loader, val_loader, device, modality,
            train_df=mod_train,
        )
        trainer.train()

        with open(f"training_history_{modality.lower()}.json", "w") as f:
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
    print("All modalities trained. Checkpoints saved.")
    print("=" * 60)


if __name__ == "__main__":
    main()
