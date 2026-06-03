"""WESAD dataset loader — reads subject .pkl files and extracts wrist signals."""

import logging
import pickle

import numpy as np

from src.config import DATA_RAW

logger = logging.getLogger(__name__)


def load_subject(subject_id: int) -> dict:
    """Load raw WESAD data for a single subject.

    Parameters
    ----------
    subject_id : int
        Subject number (e.g. 2 for S2). Valid range: 2–17, excluding 12.

    Returns
    -------
    dict
        Raw subject dictionary with keys ``signal``, ``label``, ``subject``.

    Raises
    ------
    FileNotFoundError
        If the expected .pkl file does not exist under ``DATA_RAW``.
    """
    pkl_path = DATA_RAW / f"S{subject_id}" / f"S{subject_id}.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(
            f"WESAD file not found: {pkl_path}\n"
            "Download WESAD and extract it into data/raw/ so that "
            "data/raw/S2/S2.pkl, data/raw/S3/S3.pkl … are present."
        )

    with pkl_path.open("rb") as fh:
        # encoding='latin1' required: WESAD was pickled with Python 2
        data = pickle.load(fh, encoding="latin1")

    labels = data["label"]
    logger.info(
        "Loaded S%d — label shape: %s, unique labels: %s",
        subject_id,
        labels.shape,
        np.unique(labels).tolist(),
    )
    return data


def get_wrist_signals(subject_data: dict) -> dict[str, np.ndarray]:
    """Extract Empatica E4 wrist signals from a loaded subject dict.

    Parameters
    ----------
    subject_data : dict
        Dictionary returned by :func:`load_subject`.

    Returns
    -------
    dict
        Keys: ``bvp``, ``eda``, ``temp``, ``acc``.
        Values: numpy arrays with shape ``(n_samples,)`` for scalar signals
        and ``(n_samples, 3)`` for the accelerometer.
    """
    wrist = subject_data["signal"]["wrist"]

    signals = {
        "bvp": wrist["BVP"].squeeze(),
        "eda": wrist["EDA"].squeeze(),
        "temp": wrist["TEMP"].squeeze(),
        "acc": wrist["ACC"],  # (n, 3)
    }

    for name, arr in signals.items():
        logger.info("  wrist/%s — shape: %s, dtype: %s", name, arr.shape, arr.dtype)

    return signals


def get_labels(subject_data: dict) -> np.ndarray:
    """Return the raw WESAD label array (700 Hz).

    Parameters
    ----------
    subject_data : dict
        Dictionary returned by :func:`load_subject`.

    Returns
    -------
    np.ndarray
        1-D integer array of shape ``(n_samples,)`` at 700 Hz.
        Values: 0=transient, 1=baseline, 2=stress, 3=amusement,
        4=meditation, 5–7=ignore.
    """
    labels = subject_data["label"].squeeze().astype(int)
    logger.info(
        "Labels — shape: %s, value counts: %s",
        labels.shape,
        {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))},
    )
    return labels
