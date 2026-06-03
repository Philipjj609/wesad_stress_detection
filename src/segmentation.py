"""Sliding-window segmentation of preprocessed wrist signals.

Segmentation strategy
---------------------
BVP (64 Hz) is used as the temporal reference axis because it has the highest
sample rate among wrist signals and its sample count most closely matches the
label array length in real time.  Windows are defined in *seconds*; sample
indices for every other signal are derived from their respective ``fs`` values.

Label assignment
----------------
Labels are at 700 Hz (RespiBAN / WESAD convention).  For each window:

1. Extract the label sub-array covering ``[t_start, t_end]``.
2. Count samples that belong to valid WESAD classes (1, 2, 3, 4).
3. **Discard rule**: if > 20 % of samples fall outside the valid set
   (transients, 0, 5, 6, 7 …), the window is discarded (returns None).
4. **Majority vote**: the most frequent valid class determines the window label,
   which is then mapped to binary {0, 1} via ``label_map``.
5. **Mixed-window log**: if the window contains more than one valid class
   (e.g. baseline + stress), a DEBUG message is emitted but the window is kept.
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import (
    DATA_PROCESSED,
    FS_ACC,
    FS_BVP,
    FS_EDA,
    FS_LABELS,
    FS_TEMP,
    LABEL_MAP,
    OVERLAP,
    SUBJECTS,
    WINDOW_SEC,
    LABEL_MAP_SCHMIDT,  # noqa: F401 — re-exported for callers
)
from src.loader import get_labels, get_wrist_signals, load_subject
from src.preprocessing import preprocess_subject_wrist, preprocess_subject_wrist_no_zscore

logger = logging.getLogger(__name__)


def compute_window_label(
    label_window: np.ndarray,
    label_map: dict,
) -> Optional[int]:
    """Derive a binary label for a single window via majority vote.

    The function filters the raw WESAD label array to the classes present in
    ``label_map`` (1 = baseline, 2 = stress, 3 = amusement, 4 = meditation),
    applies a discard rule for noisy/transient windows, and maps the majority
    class to the binary target.

    Discard rule (threshold = 20 %)
    --------------------------------
    If more than 20 % of samples in ``label_window`` are *outside*
    ``label_map`` (e.g. label 0 = transient, 5, 6, 7), the window is
    considered too contaminated and ``None`` is returned.

    Mixed-window policy
    -------------------
    If the window contains more than one *valid* class after discarding
    invalid samples (e.g. 40 % stress + 60 % baseline), the majority class
    wins and a DEBUG message records the class distribution.  The threshold
    for what counts as "mixed" is the presence of at least two distinct valid
    classes — no minimum per-class fraction is enforced beyond the 20 %
    discard rule.

    Parameters
    ----------
    label_window : np.ndarray
        1-D integer array of raw WESAD labels at 700 Hz covering the window.
    label_map : dict
        Mapping from raw WESAD label to binary target (e.g. ``{1:0, 2:1, 3:0,
        4:0}``).

    Returns
    -------
    int or None
        Binary label (0 or 1) for the window, or ``None`` if the window is
        discarded.
    """
    valid_classes = np.array(list(label_map.keys()), dtype=int)
    valid_mask = np.isin(label_window, valid_classes)

    invalid_fraction = float(np.sum(~valid_mask)) / len(label_window)
    if invalid_fraction > 0.20:
        logger.debug(
            "Window discarded: %.1f %% invalid samples (threshold 20 %%)",
            invalid_fraction * 100,
        )
        return None

    valid_labels = label_window[valid_mask]
    if len(valid_labels) == 0:
        return None

    unique_vals, counts = np.unique(valid_labels, return_counts=True)
    majority_raw = int(unique_vals[np.argmax(counts)])

    if len(unique_vals) > 1:
        distribution = {
            int(v): f"{100 * c / len(valid_labels):.1f}%"
            for v, c in zip(unique_vals, counts)
        }
        logger.debug(
            "Mixed window: raw class distribution %s → majority class %d",
            distribution,
            majority_raw,
        )

    return label_map[majority_raw]


def segment_signal(
    signal: np.ndarray,
    fs: float,
    window_sec: float,
    overlap: float,
) -> list[np.ndarray]:
    """Split a 1-D signal into overlapping windows.

    Uses a plain Python loop for clarity; vectorisation is deferred to feature
    extraction where performance matters more.  Incomplete trailing windows
    are discarded.

    Parameters
    ----------
    signal : np.ndarray
        1-D signal array.
    fs : float
        Sampling frequency in Hz.
    window_sec : float
        Window length in seconds.
    overlap : float
        Fractional overlap in [0, 1).  ``0.5`` means 50 % overlap (30 s step
        for a 60 s window).

    Returns
    -------
    list of np.ndarray
        List of windows, each of length ``round(window_sec * fs)`` samples.
    """
    window_samples = round(window_sec * fs)
    step_samples = round(window_samples * (1.0 - overlap))
    windows: list[np.ndarray] = []
    start = 0
    while start + window_samples <= len(signal):
        windows.append(signal[start : start + window_samples])
        start += step_samples
    return windows


def segment_subject(
    preprocessed_wrist: dict,
    labels_700hz: np.ndarray,
    subject_id: int,
    window_sec: float = WINDOW_SEC,
    overlap: float = OVERLAP,
    label_map: dict = LABEL_MAP,
) -> pd.DataFrame:
    """Segment all wrist signals for one subject into labelled windows.

    BVP (64 Hz) defines the time axis.  For each window ``[t_start, t_end]``
    in seconds, sample indices for EDA, TEMP, ACC and the label array are
    computed from their respective sample rates.  Windows with ``None`` label
    (transient-contaminated) are silently dropped.

    Parameters
    ----------
    preprocessed_wrist : dict
        Output of :func:`src.preprocessing.preprocess_subject_wrist`.
        Keys: ``bvp`` ``(N_bvp,)``, ``eda`` ``(N_eda,)``, ``temp``
        ``(N_temp,)``, ``acc`` ``(N_acc,)`` (already magnitude + filtered).
    labels_700hz : np.ndarray
        Raw WESAD label array at 700 Hz.
    subject_id : int
        Used to populate the ``subject_id`` column.
    window_sec : float, optional
        Window length in seconds (default ``WINDOW_SEC`` = 60).
    overlap : float, optional
        Fractional overlap (default ``OVERLAP`` = 0.5).
    label_map : dict, optional
        Mapping from raw WESAD label to binary target.  Defaults to
        ``LABEL_MAP`` (includes meditation as non-stress).  Pass
        ``LABEL_MAP_SCHMIDT`` to replicate Schmidt et al. 2018 (excludes
        meditation windows entirely).

    Returns
    -------
    pd.DataFrame
        One row per accepted window.  Columns: ``subject_id``,
        ``window_idx``, ``t_start_sec``, ``t_end_sec``, ``label``,
        ``bvp_window``, ``eda_window``, ``temp_window``, ``acc_window``.
        Signal columns store raw numpy arrays (object dtype).
    """
    bvp = preprocessed_wrist["bvp"]
    eda = preprocessed_wrist["eda"]
    temp = preprocessed_wrist["temp"]
    acc = preprocessed_wrist["acc"]

    total_sec = len(bvp) / FS_BVP
    step_sec = window_sec * (1.0 - overlap)

    bvp_win_samples  = round(window_sec * FS_BVP)
    eda_win_samples  = round(window_sec * FS_EDA)
    temp_win_samples = round(window_sec * FS_TEMP)
    acc_win_samples  = round(window_sec * FS_ACC)
    lbl_win_samples  = round(window_sec * FS_LABELS)

    rows: list[dict] = []
    window_idx = 0
    t_start = 0.0

    while t_start + window_sec <= total_sec:
        bvp_start  = round(t_start * FS_BVP)
        eda_start  = round(t_start * FS_EDA)
        temp_start = round(t_start * FS_TEMP)
        acc_start  = round(t_start * FS_ACC)
        lbl_start  = round(t_start * FS_LABELS)

        bvp_end  = bvp_start  + bvp_win_samples
        eda_end  = eda_start  + eda_win_samples
        temp_end = temp_start + temp_win_samples
        acc_end  = acc_start  + acc_win_samples
        lbl_end  = lbl_start  + lbl_win_samples

        # Guard against array bounds (rounding edge cases at end of recording)
        if bvp_end > len(bvp) or lbl_end > len(labels_700hz):
            break

        lbl_slice = labels_700hz[lbl_start:lbl_end]
        label = compute_window_label(lbl_slice, label_map)

        if label is not None:
            rows.append(
                {
                    "subject_id":  subject_id,
                    "window_idx":  window_idx,
                    "t_start_sec": t_start,
                    "t_end_sec":   t_start + window_sec,
                    "label":       label,
                    "bvp_window":  bvp[bvp_start:bvp_end].copy(),
                    "eda_window":  eda[eda_start:eda_end].copy(),
                    "temp_window": temp[temp_start:temp_end].copy(),
                    "acc_window":  acc[acc_start:acc_end].copy(),
                }
            )

        window_idx += 1
        t_start += step_sec

    df = pd.DataFrame(rows)
    return df


def segment_all_subjects(
    subject_ids: list[int],
    label_map: dict = LABEL_MAP,
    output_suffix: str = "",
) -> pd.DataFrame:
    """Load, preprocess, and segment every subject; save combined DataFrame.

    The result is saved as a pickle to
    ``DATA_PROCESSED/windows_all_subjects{output_suffix}.pkl``
    because the DataFrame contains numpy arrays inside cells (object dtype).

    Parameters
    ----------
    subject_ids : list of int
        Subject IDs to process (e.g. ``SUBJECTS`` from config).
    label_map : dict, optional
        Mapping from raw WESAD labels to binary target.  Defaults to
        ``LABEL_MAP`` (baseline+amusement+meditation = non-stress).  Pass
        ``LABEL_MAP_SCHMIDT`` to replicate Schmidt et al. 2018.
    output_suffix : str, optional
        Appended to the output filename before ``.pkl`` (e.g. ``'_schmidt'``
        produces ``windows_all_subjects_schmidt.pkl``).  Default ``''``.

    Returns
    -------
    pd.DataFrame
        Concatenated windowed DataFrame for all subjects.
    """
    all_dfs: list[pd.DataFrame] = []

    for sid in subject_ids:
        logger.info("=== Processing S%d ===", sid)
        try:
            subject_data = load_subject(sid)
        except FileNotFoundError:
            logger.warning("S%d: .pkl not found — skipping.", sid)
            continue

        wrist_signals = get_wrist_signals(subject_data)
        labels        = get_labels(subject_data)
        preprocessed  = preprocess_subject_wrist(wrist_signals)
        df_subj       = segment_subject(
            preprocessed, labels, subject_id=sid, label_map=label_map
        )

        n_total  = len(df_subj)
        n_stress = int((df_subj["label"] == 1).sum()) if n_total > 0 else 0
        n_ns     = n_total - n_stress

        logger.info(
            "S%d: %d windows  (stress=%d, non-stress=%d, %%stress=%.1f%%)",
            sid,
            n_total,
            n_stress,
            n_ns,
            100.0 * n_stress / n_total if n_total > 0 else 0.0,
        )
        all_dfs.append(df_subj)

    combined = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()

    out_path = DATA_PROCESSED / f"windows_all_subjects{output_suffix}.pkl"
    with out_path.open("wb") as fh:
        pickle.dump(combined, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Saved %d total windows to %s", len(combined), out_path)

    return combined


def segment_all_subjects_no_zscore(subject_ids: list[int]) -> pd.DataFrame:
    """Load, filter (no z-score), and segment every subject.

    Identical to :func:`segment_all_subjects` but calls
    :func:`src.preprocessing.preprocess_subject_wrist_no_zscore` instead of
    the z-scored version.  Used for ablation studies.

    Saves to ``DATA_PROCESSED/windows_all_subjects_no_zscore.pkl``.

    Parameters
    ----------
    subject_ids : list of int
        Subject IDs to process.

    Returns
    -------
    pd.DataFrame
        Concatenated windowed DataFrame with raw-scale (filtered only) signals.
    """
    all_dfs: list[pd.DataFrame] = []

    for sid in subject_ids:
        logger.info("=== Processing S%d (no z-score) ===", sid)
        try:
            subject_data = load_subject(sid)
        except FileNotFoundError:
            logger.warning("S%d: .pkl not found — skipping.", sid)
            continue

        wrist_signals = get_wrist_signals(subject_data)
        labels        = get_labels(subject_data)
        preprocessed  = preprocess_subject_wrist_no_zscore(wrist_signals)
        df_subj       = segment_subject(preprocessed, labels, subject_id=sid)

        n_total  = len(df_subj)
        n_stress = int((df_subj["label"] == 1).sum()) if n_total > 0 else 0

        logger.info(
            "S%d: %d windows  (stress=%d, %%stress=%.1f%%)",
            sid, n_total, n_stress,
            100.0 * n_stress / n_total if n_total > 0 else 0.0,
        )
        all_dfs.append(df_subj)

    combined = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()

    out_path = DATA_PROCESSED / "windows_all_subjects_no_zscore.pkl"
    with out_path.open("wb") as fh:
        pickle.dump(combined, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Saved %d total windows (no z-score) to %s", len(combined), out_path)

    return combined


def segment_all_subjects_grossi_schmidt(subject_ids: list[int]) -> pd.DataFrame:
    """Load, preprocess with Grossi BVP normalisation, and segment every subject.

    Applies the Grossi/Gasparini (Signals 2022) time-scale normalisation to the
    BVP channel: each subject's BVP is resampled so that the average interbeat
    interval equals TARGET_SAMPLES_PER_BEAT = 100 samples.  EDA, TEMP, and ACC
    receive the standard filter + z-score pipeline unchanged.

    Because the BVP is resampled, its length changes per subject.  The temporal
    reference axis is therefore EDA (4 Hz, unmodified) rather than BVP.  The
    BVP window for each 60-second slot has ``round(60 × effective_fs)`` samples,
    where ``effective_fs = 100 × resting_hr / 60``.  This value varies by
    subject and is stored in the ``effective_fs`` column of the output DataFrame.

    Label assignment uses ``LABEL_MAP_SCHMIDT`` (baseline + amusement = 0,
    stress = 1; meditation discarded), so the output is directly comparable
    with the Schmidt-aligned results from Step 6.6.

    Saves to ``DATA_PROCESSED/windows_all_subjects_grossi_schmidt.pkl``.

    Parameters
    ----------
    subject_ids : list of int
        Subject IDs to process.

    Returns
    -------
    pd.DataFrame
        Same columns as :func:`segment_all_subjects` plus ``effective_fs``
        (float, Hz) and ``resting_hr`` (float, bpm) per row.
    """
    from src.ppg_normalization import (
        preprocess_subject_wrist_grossi,
        TARGET_SAMPLES_PER_BEAT,
    )

    all_dfs: list[pd.DataFrame] = []

    for sid in subject_ids:
        logger.info("=== Processing S%d (Grossi) ===", sid)
        try:
            subject_data = load_subject(sid)
        except FileNotFoundError:
            logger.warning("S%d: .pkl not found — skipping.", sid)
            continue

        wrist_signals = get_wrist_signals(subject_data)
        labels        = get_labels(subject_data)

        preprocessed, resting_hr = preprocess_subject_wrist_grossi(
            wrist_signals, labels
        )

        # effective_fs: after resampling, BVP has this many samples per second
        # effective_fs = TARGET_SAMPLES_PER_BEAT * resting_hr / 60
        if not np.isnan(resting_hr):
            effective_fs = float(TARGET_SAMPLES_PER_BEAT * resting_hr / 60.0)
        else:
            effective_fs = float(FS_BVP)

        bvp  = preprocessed["bvp"]
        eda  = preprocessed["eda"]
        temp = preprocessed["temp"]
        acc  = preprocessed["acc"]

        # Use EDA as the time reference (unmodified 4 Hz axis)
        total_sec = len(eda) / FS_EDA
        step_sec  = WINDOW_SEC * (1.0 - OVERLAP)

        bvp_win_samples  = round(WINDOW_SEC * effective_fs)
        eda_win_samples  = round(WINDOW_SEC * FS_EDA)
        temp_win_samples = round(WINDOW_SEC * FS_TEMP)
        acc_win_samples  = round(WINDOW_SEC * FS_ACC)
        lbl_win_samples  = round(WINDOW_SEC * FS_LABELS)

        rows: list[dict] = []
        window_idx = 0
        t_start    = 0.0

        while t_start + WINDOW_SEC <= total_sec:
            bvp_start  = round(t_start * effective_fs)
            eda_start  = round(t_start * FS_EDA)
            temp_start = round(t_start * FS_TEMP)
            acc_start  = round(t_start * FS_ACC)
            lbl_start  = round(t_start * FS_LABELS)

            bvp_end  = bvp_start  + bvp_win_samples
            eda_end  = eda_start  + eda_win_samples
            temp_end = temp_start + temp_win_samples
            acc_end  = acc_start  + acc_win_samples
            lbl_end  = lbl_start  + lbl_win_samples

            if bvp_end > len(bvp) or lbl_end > len(labels):
                break

            lbl_slice = labels[lbl_start:lbl_end]
            label = compute_window_label(lbl_slice, LABEL_MAP_SCHMIDT)

            if label is not None:
                rows.append({
                    "subject_id":  sid,
                    "window_idx":  window_idx,
                    "t_start_sec": t_start,
                    "t_end_sec":   t_start + WINDOW_SEC,
                    "label":       label,
                    "bvp_window":  bvp[bvp_start:bvp_end].copy(),
                    "eda_window":  eda[eda_start:eda_end].copy(),
                    "temp_window": temp[temp_start:temp_end].copy(),
                    "acc_window":  acc[acc_start:acc_end].copy(),
                    "effective_fs": effective_fs,
                    "resting_hr":  resting_hr,
                })

            window_idx += 1
            t_start += step_sec

        n_total  = len(rows)
        n_stress = sum(1 for r in rows if r["label"] == 1)
        logger.info(
            "S%d (Grossi): %d windows  resting_HR=%.1f bpm  "
            "effective_fs=%.1f Hz  stress=%d (%.1f%%)",
            sid, n_total, resting_hr, effective_fs, n_stress,
            100.0 * n_stress / n_total if n_total > 0 else 0.0,
        )
        all_dfs.append(pd.DataFrame(rows))

    combined = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()

    out_path = DATA_PROCESSED / "windows_all_subjects_grossi_schmidt.pkl"
    with out_path.open("wb") as fh:
        pickle.dump(combined, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Saved %d Grossi windows to %s", len(combined), out_path)

    return combined
