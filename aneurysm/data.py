"""The RSNA-ICA v2.0 release (MIRA): file names, label table, holdout, size bands.

Every script reads the release through this module, so the mapping from the
release's names to the pipeline's is done once:

    dataset.csv              one row per series (Kaggle's train.csv, renamed)
    dataset_localizers.csv   one row per aneurysm (Kaggle's train_localizers.csv, renamed)
    series/<uid>/*.dcm       DICOM
    segmentations/<uid>.nii  image volume; <uid>_cowseg.nii is the label map

The 695 post-challenge series (Site_ID SITE_19..SITE_21) are the held-out final
test set: they never enter the folds, are never tuned on, and are scored once.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .constants import ID_COL, LABEL_COLS

LABELS_CSV = "dataset.csv"
LOCALIZERS_CSV = "dataset_localizers.csv"
HOLDOUT_SITES = ("SITE_19", "SITE_20", "SITE_21")

# Columns the pipeline needs from dataset.csv. Grouping and site columns are used
# only for splitting and reporting; none of them is a model input.
REQUIRED_COLS = [ID_COL, "PatientGroupID", "StudyGroupID", "Modality", "Site_ID", *LABEL_COLS]


def load_labels(data_dir: str) -> pd.DataFrame:
    """dataset.csv with a boolean `holdout` column (post-challenge sites)."""
    df = pd.read_csv(os.path.join(data_dir, LABELS_CSV))
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise KeyError(f"{LABELS_CSV} lacks columns {missing}")
    if df[ID_COL].duplicated().any():
        raise ValueError(f"{LABELS_CSV} has duplicated {ID_COL}")
    df["holdout"] = df["Site_ID"].isin(HOLDOUT_SITES)
    return df


def load_localizer_table(data_dir: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(data_dir, LOCALIZERS_CSV))


def series_size_band(data_dir: str) -> pd.DataFrame:
    """Per positive series: '<3 mm' if every aneurysm is <3 mm, else '>=3 mm'.

    From dataset_localizers.csv's size_grade. Series whose aneurysms have no
    size grade are left out (band unknown).
    """
    loc = load_localizer_table(data_dir)
    g = loc.dropna(subset=["size_grade"]).copy()
    g["large"] = g["size_grade"].astype(str).str.startswith(">=")
    out = g.groupby(ID_COL)["large"].max().reset_index()
    out["size_band"] = np.where(out["large"], ">=3 mm", "<3 mm")
    return out[[ID_COL, "size_band"]]

