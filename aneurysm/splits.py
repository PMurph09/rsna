"""Grouped, stratified 5-fold split.

Folds are grouped by PatientGroupID from dataset.csv (StratifiedGroupKFold),
stratified by modality and aneurysm presence. The DICOM PatientID and
StudyInstanceUID are anonymized per series at SITE_01..SITE_18 and must not be
used. Held-out post-challenge series get fold = -1 and never enter training or
model selection.

The fold file is written once. `save_folds` refuses to overwrite it.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .constants import ID_COL

HOLDOUT_FOLD = -1


def strat_labels(df: pd.DataFrame) -> np.ndarray:
    key = df["Modality"].astype(str) + "_" + df["Aneurysm Present"].astype(int).astype(str)
    _, y = np.unique(key.values, return_inverse=True)
    return y


def make_folds(df: pd.DataFrame, groups: np.ndarray, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1, dtype=int)
    for f, (_, val_idx) in enumerate(sgkf.split(np.zeros(len(df)), strat_labels(df), groups)):
        fold[val_idx] = f
    assert (fold >= 0).all()
    return fold


def assign_folds(labels: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Fold per series: 0..n_splits-1 for challenge-era series, HOLDOUT_FOLD for the holdout.

    A patient with series on both sides of the holdout boundary would leak, so
    any such challenge-era series are moved to the holdout as well.
    """
    df = labels.reset_index(drop=True)
    hold = df["holdout"].values.astype(bool).copy()
    hold_patients = set(df.loc[hold, "PatientGroupID"])
    spill = (~hold) & df["PatientGroupID"].isin(hold_patients).values
    hold |= spill
    fold = np.full(len(df), HOLDOUT_FOLD, dtype=int)
    cv = ~hold
    fold[cv] = make_folds(df[cv], df.loc[cv, "PatientGroupID"].values, n_splits, seed)
    out = pd.DataFrame({ID_COL: df[ID_COL].values, "fold": fold,
                        "PatientGroupID": df["PatientGroupID"].values,
                        "StudyGroupID": df["StudyGroupID"].values,
                        "Site_ID": df["Site_ID"].values,
                        "Modality": df["Modality"].values,
                        "Aneurysm Present": df["Aneurysm Present"].values})
    out.attrs["moved_to_holdout"] = int(spill.sum())
    return out


def fold_table(folds: pd.DataFrame) -> pd.DataFrame:
    t = folds.groupby(["fold", "Modality"])["Aneurysm Present"].agg(["count", "sum"])
    return t.rename(columns={"count": "series", "sum": "positive"}).reset_index()


def check_no_group_leak(groups, fold) -> bool:
    g = pd.DataFrame({"g": np.asarray(groups), "f": np.asarray(fold)}).groupby("g")["f"].nunique()
    return bool((g == 1).all())


def save_folds(path: str, folds: pd.DataFrame, overwrite: bool = False) -> None:
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} exists. Folds are generated once; pass overwrite=True deliberately.")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    folds.to_csv(path, index=False)


def load_folds(path: str) -> pd.DataFrame:
    return pd.read_csv(path)
