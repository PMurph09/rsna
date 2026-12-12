"""Each fix to the v1 script ships with a test."""

import os
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from aneurysm.augment import (AugParams, VolumeAugmenter, apply_labels, apply_points, apply_spatial,
                              flip_lr, swap_lr_labelmap, swap_lr_onehot)
from aneurysm.constants import LABEL_COLS, LR_PAIRS, TEST_ALLOWED_TAGS
from aneurysm.dicom_io import read_series, strip_series_copy
from aneurysm.geometry import build_volume
from aneurysm.localizers import CoordinateFormatError, LocalizerRecord, LocPoint, localizer_to_lps, parse_coordinates
from aneurysm.metrics import competition_score, per_class_auc
from aneurysm.splits import HOLDOUT_FOLD, assign_folds, check_no_group_leak

LMCA, RMCA = LABEL_COLS.index("Left Middle Cerebral Artery"), LABEL_COLS.index("Right Middle Cerebral Artery")


# 1. Augment whole volumes, not slices --------------------------------------

def test_flipped_volume_slices_all_match_flipped_original(rng):
    vol = rng.random((12, 32, 40)).astype(np.float32)
    out, _ = flip_lr(vol, np.zeros(14))
    for s in range(vol.shape[0]):
        np.testing.assert_array_equal(out[s], vol[s][:, ::-1])


def test_one_draw_applies_identically_to_every_slice(rng):
    sl = rng.random((32, 32)).astype(np.float32)
    vol = np.repeat(sl[None], 10, axis=0)                      # every slice identical
    aug = VolumeAugmenter(p_flip=1.0, p_affine=1.0, rng=np.random.default_rng(3))
    p = aug.draw()
    out = apply_spatial(p, vol)
    for s in range(1, 10):
        np.testing.assert_allclose(out[s], out[0])
    assert not np.allclose(out[0], sl)


# 2. Swap left/right labels when flipping -------------------------------------

def test_left_mca_becomes_right_and_double_flip_is_identity():
    lab = np.zeros(14, np.float32)
    lab[LMCA] = 1
    _, once = flip_lr(np.zeros((1, 2, 2)), lab)
    assert once[RMCA] == 1 and once[LMCA] == 0
    _, twice = flip_lr(np.zeros((1, 2, 2)), once)
    np.testing.assert_array_equal(twice, lab)
    p = AugParams(flip=True)
    np.testing.assert_array_equal(apply_labels(p, apply_labels(p, lab)), lab)


def test_vessel_masks_and_points_follow_the_flip():
    lm = np.zeros((1, 4, 6), np.uint8)
    lm[0, 1, 1] = LMCA + 1                                     # left MCA voxel at column 1
    p = AugParams(flip=True)
    out = swap_lr_labelmap(apply_spatial(p, lm, is_label=True))
    assert out[0, 1, 4] == RMCA + 1                            # moved to column 6-1-1 and relabelled
    onehot = np.zeros((13, 2, 2))
    onehot[LMCA] = 1
    assert swap_lr_onehot(onehot, 0)[RMCA].all()
    pts = apply_points(p, np.array([[1.0, 1.0, 0.0]]), 4, 6)
    np.testing.assert_allclose(pts, [[4.0, 1.0, 0.0]])
    for a, b in LR_PAIRS:                                      # every pair is left/right of one artery
        assert LABEL_COLS[a].replace("Left", "") == LABEL_COLS[b].replace("Right", "")


# 3. Remove the double normalization ------------------------------------------

def test_v1_input_std_is_near_one(ct_masked):
    import train_v1_baseline as v1
    vol, modality, _, _ = v1.process_series(ct_masked.series_dir)
    x = (vol.astype(np.float32) / 255.0 - v1.CFG.norm_mean) / v1.CFG.norm_std
    assert modality == "CT"
    assert 0.5 < x.std() < 2.0, x.std()                        # v1 double-normalized to ~0.017


# 4. Scale localizer coordinates to the feature grid ---------------------------

def test_known_point_lands_in_expected_cell(ct_masked):
    import train_v1_baseline as v1
    s = read_series(ct_masked.series_dir)
    acq, fmap, _ = build_volume(s)
    K, rows, cols = acq.array.shape
    sops = sorted({f.sop_uid for f in s.frames})
    mid = next(f for f in s.frames if f.sop_uid == sops[len(sops) // 2])
    # A point at the image centre must land in the centre cell of a 7x7 grid.
    rec = LocalizerRecord("x", mid.sop_uid, LocPoint((cols - 1) / 2, (rows - 1) / 2))
    (sl, cx, cy), = v1.localizer_targets([rec], acq, fmap, 7)
    assert round(cx) == 3 and round(cy) == 3
    # and a point near the top-left corner of the lowest slice in cell (0, 0) on output slice 0
    lowest = min(s.frames, key=lambda f: float(np.dot(f.ipp - acq.affine[:3, 3], acq.affine[:3, 2])))
    rec = LocalizerRecord("x", lowest.sop_uid, LocPoint(2.0, 2.0))
    (sl, cx, cy), = v1.localizer_targets([rec], acq, fmap, 7)
    assert round(cx) == 0 and round(cy) == 0 and sl == 0


# 5. Validate with the competition metric --------------------------------------

def test_competition_score_matches_published_form(rng):
    y = (rng.random((300, 14)) < 0.3).astype(float)
    p = rng.random((300, 14)) + 0.4 * y
    aucs = per_class_auc(y, p)
    assert competition_score(y, p) == pytest.approx(0.5 * (aucs[13] + aucs[:13].mean()))
    assert competition_score(y, y) == pytest.approx(1.0)


# 6. Split by patient (PatientGroupID) -------------------------------------------

def test_groups_never_straddle_folds_and_holdout_is_separate(rng):
    n = 300
    pg = [f"P{i // 3}" for i in range(n)]                       # three series per patient
    df = pd.DataFrame({"SeriesInstanceUID": [f"s{i}" for i in range(n)], "PatientGroupID": pg,
                       "StudyGroupID": [f"S{i // 2}" for i in range(n)], "Site_ID": "SITE_01",
                       "Modality": rng.choice(["CTA", "MRA"], n), "Aneurysm Present": rng.integers(0, 2, n),
                       "holdout": [i >= 240 for i in range(n)]})
    df.loc[240, "holdout"] = False                              # P80 (240-242) straddles the boundary
    f = assign_folds(df)
    assert check_no_group_leak(f["PatientGroupID"], f["fold"])
    assert (f.loc[df["holdout"], "fold"] == HOLDOUT_FOLD).all()
    assert f.loc[240, "fold"] == HOLDOUT_FOLD and f.attrs["moved_to_holdout"] == 1
    assert set(f.loc[f["fold"] != HOLDOUT_FOLD, "fold"]) == {0, 1, 2, 3, 4}


def test_real_folds_group_by_patient(release):
    labels = release[0]
    f = assign_folds(labels)
    assert check_no_group_leak(f["PatientGroupID"], f["fold"])
    hold = f["fold"] == HOLDOUT_FOLD
    assert set(f.loc[hold, "Site_ID"]) == {"SITE_19", "SITE_20", "SITE_21"}
    assert hold.sum() == 695


# 7. Focal loss weights by class -----------------------------------------------

def test_focal_alpha_weights_positives_and_negatives():
    import train_v1_baseline as v1
    fl = v1.FocalLoss(alpha=0.25, gamma=0.0)                    # gamma 0 -> alpha-weighted BCE
    z = torch.zeros(1)
    bce = float(torch.log(torch.tensor(2.0)))
    assert float(fl(z, torch.ones(1))) == pytest.approx(0.25 * bce, rel=1e-5)
    assert float(fl(z, torch.zeros(1))) == pytest.approx(0.75 * bce, rel=1e-5)


# 8. Keep slice indices aligned --------------------------------------------------

def test_failed_file_drops_pixels_and_sop_together(ct_masked, tmp_path):
    import pydicom
    d = str(tmp_path / "series")
    shutil.copytree(ct_masked.series_dir, d)
    bad = sorted(os.listdir(d))[len(os.listdir(d)) // 2]
    with open(os.path.join(d, bad), "r+b") as fh:                # truncate one file mid-header
        fh.truncate(200)
    s = read_series(d)
    assert len(s.failures) == 1 and bad in s.failures[0][0]
    assert len(s.frames) == ct_masked.n_files - 1
    for f in s.frames[::10]:                                     # each frame's pixels come from its own file
        ds = pydicom.dcmread(f.path)
        assert str(ds.SOPInstanceUID) == f.sop_uid
        ref = ds.pixel_array.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1)) \
            + float(getattr(ds, "RescaleIntercept", 0))
        np.testing.assert_allclose(f.pixels, ref)


# 9. Only inputs the test set has ------------------------------------------------

def test_stripped_copy_gives_identical_volume(ct_masked, tmp_path):
    import pydicom
    dst = str(tmp_path / "stripped")
    strip_series_copy(ct_masked.series_dir, dst)
    ds = pydicom.dcmread(os.path.join(dst, os.listdir(dst)[0]))
    present = {e.keyword for e in ds}
    assert present <= set(TEST_ALLOWED_TAGS)
    assert "PatientAge" not in present and "WindowCenter" not in present
    a, _, _ = build_volume(read_series(ct_masked.series_dir, test_mode=True))
    b, _, _ = build_volume(read_series(dst, test_mode=True))
    np.testing.assert_array_equal(a.array, b.array)
    np.testing.assert_allclose(a.affine, b.affine)


def test_modality_comes_from_dicom_and_metadata_has_no_age_or_sex(ct_masked, mra):
    import train_v1_baseline as v1
    assert v1.CFG.metadata_dim == 2
    assert read_series(ct_masked.series_dir, with_pixels=False).modality == "CT"
    assert read_series(mra.series_dir, with_pixels=False).modality == "MR"


# 10. Localizer coordinate format ---------------------------------------------------

def test_coordinate_formats():
    assert parse_coordinates("{'x': 258.36, 'y': 261.36}")[0].x == pytest.approx(258.36)
    p = parse_coordinates("{'x': 1, 'y': 2, 'f': 7}")[0]
    assert (p.x, p.y, p.frame) == (1.0, 2.0, 7)
    assert len(parse_coordinates("[(1, 2), (3, 4)]")) == 2
    assert parse_coordinates("[{'x': 1, 'y': 2}]")[0].y == 2.0
    assert parse_coordinates("") == [] and parse_coordinates(float("nan")) == []
    with pytest.raises(CoordinateFormatError):
        parse_coordinates("{'row': 1}")


def test_localizer_rows_equal_parsed_points(release):
    _, loc, stats = release
    assert stats["rows"] == stats["points"] == 2609 and stats["rows_failed"] == 0
    assert stats["series"] == 2153
    frames = [r.point.frame for recs in loc.values() for r in recs if r.point.frame is not None]
    assert len(frames) == 143                                    # SITE_11 multi-frame localizers carry 'f'


# 11. Multi-frame files ---------------------------------------------------------------

def test_multiframe_yields_one_slice_per_frame(mr_multiframe):
    import pydicom
    path = os.path.join(mr_multiframe.series_dir, os.listdir(mr_multiframe.series_dir)[0])
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    n = len(ds.PerFrameFunctionalGroupsSequence)
    s = read_series(mr_multiframe.series_dir)
    assert s.multiframe_files == 1 and not s.failures
    assert len(s.frames) == n
    vol, _, rep = build_volume(s)
    assert vol.array.shape == (n, int(ds.Rows), int(ds.Columns))     # images, not first columns
    assert vol.array[n // 2].std() > 0


def test_multiframe_fallback_geometry_matches_shared_groups(mr_multiframe):
    """Test mode strips SharedFunctionalGroupsSequence; the fallback must reproduce it."""
    import pydicom
    path = os.path.join(mr_multiframe.series_dir, os.listdir(mr_multiframe.series_dir)[0])
    sf = pydicom.dcmread(path, stop_before_pixels=True).SharedFunctionalGroupsSequence[0]
    iop = np.array([float(v) for v in sf.PlaneOrientationSequence[0].ImageOrientationPatient])
    ps = np.array([float(v) for v in sf.PixelMeasuresSequence[0].PixelSpacing])
    s = read_series(mr_multiframe.series_dir, with_pixels=False)
    assert s.geometry_sources.get("orientation_from_positions") == len(s.frames)
    for f in s.frames[::25]:
        np.testing.assert_allclose(f.iop, iop, atol=1e-6)
        np.testing.assert_allclose(f.pixel_spacing, ps)


def test_multiframe_localizer_uses_its_frame(mr_multiframe):
    s = read_series(mr_multiframe.series_dir, with_pixels=False)
    rec = mr_multiframe.records[0]
    p = localizer_to_lps(rec, {(f.sop_uid, f.frame_index): f for f in s.frames})
    f = next(fr for fr in s.frames if fr.frame_index == rec.point.frame)
    assert p[2] == pytest.approx(f.ipp[2])                       # on that frame's plane (axial)
