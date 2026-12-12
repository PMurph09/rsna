"""Fixtures on real series from the RSNA-ICA release.

The release path comes from $DATA_DIR (default: rsna-2026-intracranial-aneurysm-detection
next to the repository). Tests that need it are skipped when it is absent; the
pure-function tests always run. Series are picked deterministically (smallest
qualifying challenge-era series), so the suite stays fast and repeatable.
"""

import os
import sys
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))     # scripts/train_v1_baseline.py, scripts/_common.py

from aneurysm.crop import CropSpec  # noqa: E402

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(ROOT, "rsna-2026-intracranial-aneurysm-detection"))
if not os.path.isabs(DATA_DIR):
    DATA_DIR = os.path.join(ROOT, DATA_DIR)
INVENTORY = os.environ.get("INVENTORY", os.path.join(ROOT, "work", "inventory.csv"))
HAVE_DATA = os.path.exists(os.path.join(DATA_DIR, "dataset.csv"))

CACHE_DIR = os.environ.get("CACHE_DIR", os.path.join(ROOT, "cache"))
if not os.path.isabs(CACHE_DIR):
    CACHE_DIR = os.path.join(ROOT, CACHE_DIR)


def _test_spec() -> CropSpec:
    """The fitted crop box when the cache has one, at a coarse 0.75 mm so tests stay fast."""
    p = os.path.join(CACHE_DIR, "crop_spec.json")
    spec = CropSpec.load(p) if os.path.exists(p) else CropSpec()
    spec.spacing_xyz = (0.75, 0.75, 1.0)
    return spec


TEST_SPEC = _test_spec()


@dataclass
class RealSeries:
    uid: str
    series_dir: str
    records: list                     # LocalizerRecord
    labels: np.ndarray                # (14,) in LABEL_COLS order
    modality: str                     # dataset.csv Modality (CTA / MRA / MRI T2 / MRI T1post)
    mask_path: Optional[str]
    n_files: int


@pytest.fixture(scope="session")
def release():
    if not HAVE_DATA:
        pytest.skip(f"RSNA-ICA release not found at {DATA_DIR} (set DATA_DIR)")
    from aneurysm.data import load_labels, load_localizer_table
    from aneurysm.localizers import load_localizers
    labels = load_labels(DATA_DIR)
    loc, stats = load_localizers(load_localizer_table(DATA_DIR))
    return labels, loc, stats


def _make(release, uid) -> RealSeries:
    from aneurysm.constants import LABEL_COLS
    from aneurysm.segmentation import find_mask_path
    labels, loc, _ = release
    row = labels.set_index("SeriesInstanceUID").loc[uid]
    d = os.path.join(DATA_DIR, "series", uid)
    return RealSeries(uid, d, loc.get(uid, []), row[LABEL_COLS].values.astype(np.float32), row["Modality"],
                      find_mask_path(uid, os.path.join(DATA_DIR, "segmentations")), len(os.listdir(d)))


def _smallest(release, uids: List[str], min_files: int = 20) -> RealSeries:
    sizes = [(len(os.listdir(os.path.join(DATA_DIR, "series", u))), u) for u in uids]
    sizes = sorted(s for s in sizes if s[0] >= min_files)
    if not sizes:
        pytest.skip("no qualifying series")
    return _make(release, sizes[0][1])


def _clean_uids():
    """Series the inventory keeps unchanged (axial, uniform gaps, <= 1 mm slices), if there is one."""
    import pandas as pd
    if not os.path.exists(INVENTORY):
        return None
    inv = pd.read_csv(INVENTORY)
    inv = inv[(inv["decision"] == "keep") & (inv["slice_spacing"] <= 1.0) & (inv["n_failed"] == 0)]
    return set(inv["SeriesInstanceUID"])


def _candidates(release, modality=None, site=None, not_site=None, need_mask=False, multiframe_loc=False,
                clean=False):
    from aneurysm.segmentation import find_mask_path
    labels, loc, _ = release
    df = labels[(~labels["holdout"]) & (labels["Aneurysm Present"] == 1)]
    keep = _clean_uids() if clean else None
    if keep is not None:
        df = df[df["SeriesInstanceUID"].isin(keep)]
    if modality:
        df = df[df["Modality"] == modality]
    if site:
        df = df[df["Site_ID"] == site]
    if not_site:
        df = df[df["Site_ID"] != not_site]
    out = []
    for u in df["SeriesInstanceUID"]:
        recs = loc.get(u, [])
        if not recs:
            continue
        if multiframe_loc and recs[0].point.frame is None:
            continue
        if need_mask and not find_mask_path(u, os.path.join(DATA_DIR, "segmentations")):
            continue
        out.append(u)
    return out


@pytest.fixture(scope="session")
def ct_masked(release):
    """Positive CTA with localizers and a vessel label map."""
    return _smallest(release, _candidates(release, "CTA", need_mask=True, clean=True), min_files=40)


@pytest.fixture(scope="session")
def mra(release):
    """Positive single-frame TOF-MRA with localizers."""
    return _smallest(release, _candidates(release, "MRA", not_site="SITE_11", clean=True), min_files=60)


@pytest.fixture(scope="session")
def mr_multiframe(release):
    """SITE_11 Enhanced MR: one multi-frame file, geometry only in shared groups, localizer 'f'."""
    return _make(release, _candidates(release, "MRA", site="SITE_11", multiframe_loc=True)[0])


@pytest.fixture(scope="session")
def non_axial(release):
    """A coronal or sagittal acquisition, found through the inventory."""
    import pandas as pd
    if not os.path.exists(INVENTORY):
        pytest.skip(f"no inventory at {INVENTORY}; run make inventory")
    inv = pd.read_csv(INVENTORY)
    inv = inv[inv["orientation"].isin(["coronal", "sagittal"]) & (inv["decision"] != "exclude")]
    if inv.empty:
        pytest.skip("no non-axial series in the inventory")
    inv = inv.sort_values("n_files")
    return _make(release, inv["SeriesInstanceUID"].iloc[0])


@pytest.fixture
def rng():
    return np.random.default_rng(0)
