"""Centralised configuration: paths, sample rates, and pipeline constants."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# ---------------------------------------------------------------------------
# Subjects  (S12 does not exist in WESAD)
# ---------------------------------------------------------------------------
SUBJECTS: list[int] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]

# ---------------------------------------------------------------------------
# Empatica E4 wrist sample rates (Hz)
# ---------------------------------------------------------------------------
FS_BVP: int = 64
FS_EDA: int = 4
FS_TEMP: int = 4
FS_ACC: int = 32

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Label mapping
# WESAD labels: 0=transient, 1=baseline, 2=stress, 3=amusement, 4=meditation
# Binary task: stress=1, non-stress=0; everything else is discarded.
# ---------------------------------------------------------------------------
LABEL_MAP: dict[int, int] = {
    1: 0,  # baseline  → non-stress
    2: 1,  # stress    → stress
    3: 0,  # amusement → non-stress
    4: 0,  # meditation→ non-stress
}

# Schmidt et al. 2018 definition: meditation windows are discarded (label==4 absent).
# Use this for an apple-to-apple comparison with the paper baseline.
LABEL_MAP_SCHMIDT: dict[int, int] = {
    1: 0,  # baseline  → non-stress
    2: 1,  # stress    → stress
    3: 0,  # amusement → non-stress
    # 4 (meditation) intentionally absent → windows discarded
}

# ---------------------------------------------------------------------------
# Label sample rate (chest RespiBAN, used for WESAD label array)
# ---------------------------------------------------------------------------
FS_LABELS: int = 700

# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
WINDOW_SEC: int = 60
OVERLAP: float = 0.5
