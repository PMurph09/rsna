"""Shared constants: label order, left/right pairs, segmentation remap, tag allow-list."""

from __future__ import annotations

ID_COL = "SeriesInstanceUID"

LABEL_COLS = [
    "Left Infraclinoid Internal Carotid Artery",    # 0
    "Right Infraclinoid Internal Carotid Artery",   # 1
    "Left Supraclinoid Internal Carotid Artery",    # 2
    "Right Supraclinoid Internal Carotid Artery",   # 3
    "Left Middle Cerebral Artery",                  # 4
    "Right Middle Cerebral Artery",                 # 5
    "Anterior Communicating Artery",                # 6
    "Left Anterior Cerebral Artery",                # 7
    "Right Anterior Cerebral Artery",               # 8
    "Left Posterior Communicating Artery",          # 9
    "Right Posterior Communicating Artery",         # 10
    "Basilar Tip",                                  # 11
    "Other Posterior Circulation",                  # 12
    "Aneurysm Present",                             # 13
]
PRESENCE_IDX = 13
NUM_CLASSES = 14

# Short names for figures and logs.
SHORT_NAMES = [
    "L ICA infra", "R ICA infra", "L ICA supra", "R ICA supra",
    "L MCA", "R MCA", "ACom", "L ACA", "R ACA",
    "L PCom", "R PCom", "Basilar tip", "Other post.", "Present",
]

# Sided label columns (left, right). Indices into LABEL_COLS.
LR_PAIRS = [(0, 1), (2, 3), (4, 5), (7, 8), (9, 10)]

# Permutation that swaps left and right: LR_PERM[i] is the column that holds
# column i's value after a left/right flip.
LR_PERM = list(range(NUM_CLASSES))
for _a, _b in LR_PAIRS:
    LR_PERM[_a], LR_PERM[_b] = _b, _a

# NIfTI label value -> LABEL_COLS index. The NIfTI order does not follow dataset.csv.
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

# dataset.csv "Modality" values -> subtype class index (auxiliary target only, never an input).
SUBTYPES = ["CTA", "MRA", "MRI T2", "MRI T1post"]
SUBTYPE_TO_IDX = {s: i for i, s in enumerate(SUBTYPES)}

# DICOM Modality tag -> CT/MR flag (the only modality information the test set has).
DICOM_MODALITY_TO_FLAG = {"CT": 0, "MR": 1}

# Tags the test-set DICOMs keep. Everything else is deleted by the test-mode loader.
TEST_ALLOWED_TAGS = frozenset({
    # geometry
    "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing",
    "SliceThickness", "SpacingBetweenSlices", "PerFrameFunctionalGroupsSequence",
    "FrameOfReferenceUID",
    # pixel decoding
    "Rows", "Columns", "BitsAllocated", "BitsStored", "HighBit",
    "PixelRepresentation", "PhotometricInterpretation", "SamplesPerPixel",
    "PlanarConfiguration", "TransferSyntaxUID",
    # intensity
    "RescaleSlope", "RescaleIntercept", "RescaleType",
    # identity and type
    "Modality", "InstanceNumber", "SOPInstanceUID", "SOPClassUID",
    "StudyInstanceUID", "PatientID",
    # the pixels themselves
    "PixelData",
})
