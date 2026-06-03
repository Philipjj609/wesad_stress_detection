"""Feature extraction from preprocessed Empatica E4 wrist signals.

Each extractor is a pure function: takes a 1-D signal window (already
filtered and z-scored) plus its sample rate, returns ``dict[str, float]``.
NaN is returned for any feature that cannot be computed (too few peaks,
flat signal, neurokit2 internal error).  All failures are logged at DEBUG.

Feature prefixes
----------------
bvp_   BVP/PPG — 17 features (7 raw-stats + 8 HRV-time + 3 HRV-freq)
eda_   EDA     — 12 features (6 signal-stats + 2 SCL + 4 SCR)
temp_  TEMP    —  6 features
acc_   ACC     —  6 features
─────────────────────────────
Total             41 features  + 3 metadata columns (subject_id, window_idx, label)
"""

import logging
import time
import warnings
from pathlib import Path

import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, linregress, skew

from src.config import DATA_PROCESSED, FS_ACC, FS_BVP, FS_EDA, FS_TEMP

logger = logging.getLogger(__name__)

_NAN = float("nan")


# ---------------------------------------------------------------------------
# A.1 BVP / PPG — 17 features
# ---------------------------------------------------------------------------

def extract_bvp_features(
    bvp_window: np.ndarray,
    fs: float = FS_BVP,
    _ctx: str = "",
) -> dict[str, float]:
    """Extract BVP/PPG features from a single window.

    Uses ``neurokit2.ppg_process`` for peak detection and HRV computation.
    All peak-derived features return NaN when fewer than 3 peaks are found.
    HRV frequency-domain features return NaN if the interpolation required
    by neurokit2 fails (typically when IBI series is too short or irregular).

    Parameters
    ----------
    bvp_window : np.ndarray
        1-D BVP signal, z-scored, sampled at ``fs`` Hz.
    fs : float, optional
        Sampling frequency in Hz (default 64).
    _ctx : str, optional
        Context string for debug logging (e.g. ``"S2/w12"``).

    Returns
    -------
    dict[str, float]
        Keys: ``bvp_mean``, ``bvp_std``, ``bvp_min``, ``bvp_max``,
        ``bvp_range``, ``bvp_skew``, ``bvp_kurtosis``,
        ``bvp_hr_mean``, ``bvp_hr_std``,
        ``bvp_ibi_mean``, ``bvp_ibi_std``,
        ``bvp_rmssd``, ``bvp_sdnn``, ``bvp_pnn50``,
        ``bvp_lf``, ``bvp_hf``, ``bvp_lf_hf_ratio``.
    """
    feat: dict[str, float] = {}

    # Raw-signal statistics (always computable) --------------------------
    feat["bvp_mean"]     = float(np.mean(bvp_window))
    feat["bvp_std"]      = float(np.std(bvp_window))
    feat["bvp_min"]      = float(np.min(bvp_window))
    feat["bvp_max"]      = float(np.max(bvp_window))
    feat["bvp_range"]    = float(np.ptp(bvp_window))
    feat["bvp_skew"]     = float(skew(bvp_window))
    feat["bvp_kurtosis"] = float(kurtosis(bvp_window))

    # NaN template for all peak-derived features
    _nan_peak = {
        "bvp_hr_mean":    _NAN, "bvp_hr_std":    _NAN,
        "bvp_ibi_mean":   _NAN, "bvp_ibi_std":   _NAN,
        "bvp_rmssd":      _NAN, "bvp_sdnn":      _NAN,
        "bvp_pnn50":      _NAN,
        "bvp_lf":         _NAN, "bvp_hf":        _NAN,
        "bvp_lf_hf_ratio": _NAN,
    }

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            signals, _ = nk.ppg_process(bvp_window, sampling_rate=int(fs))

        peaks_idx = np.where(signals["PPG_Peaks"].values == 1)[0]

        if len(peaks_idx) < 3:
            logger.debug(
                "BVP: only %d peaks %s — returning NaN for peak features",
                len(peaks_idx), _ctx,
            )
            feat.update(_nan_peak)
            return feat

        ibi_ms = np.diff(peaks_idx) / fs * 1000.0   # (n_peaks-1,) in ms
        hr_bpm = 60_000.0 / ibi_ms

        feat["bvp_hr_mean"]  = float(np.mean(hr_bpm))
        feat["bvp_hr_std"]   = float(np.std(hr_bpm))
        feat["bvp_ibi_mean"] = float(np.mean(ibi_ms))
        feat["bvp_ibi_std"]  = float(np.std(ibi_ms))
        # SDNN is by definition std(NN intervals) — same value as ibi_std;
        # kept as a separate named feature for canonical HRV nomenclature.
        feat["bvp_sdnn"]     = float(np.std(ibi_ms))

        if len(ibi_ms) >= 2:
            succ_diff = np.diff(ibi_ms)
            feat["bvp_rmssd"] = float(np.sqrt(np.mean(succ_diff ** 2)))
            feat["bvp_pnn50"] = float(
                100.0 * np.sum(np.abs(succ_diff) > 50.0) / len(succ_diff)
            )
        else:
            feat["bvp_rmssd"] = _NAN
            feat["bvp_pnn50"] = _NAN

        # Frequency-domain HRV -----------------------------------------
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                hrv_freq = nk.hrv_frequency(peaks_idx, sampling_rate=int(fs), show=False)
            feat["bvp_lf"]          = float(hrv_freq["HRV_LF"].values[0])
            feat["bvp_hf"]          = float(hrv_freq["HRV_HF"].values[0])
            feat["bvp_lf_hf_ratio"] = float(hrv_freq["HRV_LFHF"].values[0])
        except Exception as exc:
            logger.debug("BVP HRV freq failed %s: %s", _ctx, exc)
            feat["bvp_lf"]          = _NAN
            feat["bvp_hf"]          = _NAN
            feat["bvp_lf_hf_ratio"] = _NAN

    except Exception as exc:
        logger.debug("BVP ppg_process failed %s: %s", _ctx, exc)
        feat.update(_nan_peak)

    return feat


# ---------------------------------------------------------------------------
# A.2 EDA — 12 features
# ---------------------------------------------------------------------------

def extract_eda_features(
    eda_window: np.ndarray,
    fs: float = FS_EDA,
) -> dict[str, float]:
    """Extract EDA features from a single window.

    Uses ``neurokit2.eda_process`` for tonic/phasic decomposition.
    Returns all-NaN if ``eda_process`` fails (e.g. flat or near-flat signal).

    Parameters
    ----------
    eda_window : np.ndarray
        1-D EDA signal, z-scored, sampled at ``fs`` Hz.
    fs : float, optional
        Sampling frequency in Hz (default 4).

    Returns
    -------
    dict[str, float]
        Keys: ``eda_mean``, ``eda_std``, ``eda_min``, ``eda_max``,
        ``eda_range``, ``eda_slope``,
        ``eda_scl_mean``, ``eda_scl_std``,
        ``eda_scr_count``, ``eda_scr_amplitude_mean``,
        ``eda_scr_amplitude_sum``, ``eda_scr_rise_time_mean``.
    """
    feat: dict[str, float] = {}
    t = np.arange(len(eda_window)) / fs

    # Signal statistics (always computable) ------------------------------
    feat["eda_mean"]  = float(np.mean(eda_window))
    feat["eda_std"]   = float(np.std(eda_window))
    feat["eda_min"]   = float(np.min(eda_window))
    feat["eda_max"]   = float(np.max(eda_window))
    feat["eda_range"] = float(np.ptp(eda_window))
    try:
        slope, *_ = linregress(t, eda_window)
        feat["eda_slope"] = float(slope)
    except Exception:
        feat["eda_slope"] = _NAN

    _nan_eda = {
        "eda_scl_mean":            _NAN,
        "eda_scl_std":             _NAN,
        "eda_scr_count":           _NAN,
        "eda_scr_amplitude_mean":  _NAN,
        "eda_scr_amplitude_sum":   _NAN,
        "eda_scr_rise_time_mean":  _NAN,
    }

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eda_signals, _ = nk.eda_process(eda_window, sampling_rate=int(fs))

        feat["eda_scl_mean"] = float(eda_signals["EDA_Tonic"].mean())
        feat["eda_scl_std"]  = float(eda_signals["EDA_Tonic"].std())

        n_peaks = int((eda_signals["SCR_Peaks"] == 1).sum())
        feat["eda_scr_count"] = float(n_peaks)

        if n_peaks > 0:
            amps = eda_signals.loc[eda_signals["SCR_Amplitude"] > 0, "SCR_Amplitude"]
            rts  = eda_signals.loc[eda_signals["SCR_RiseTime"]  > 0, "SCR_RiseTime"]
            feat["eda_scr_amplitude_mean"] = float(amps.mean()) if len(amps) > 0 else _NAN
            feat["eda_scr_amplitude_sum"]  = float(amps.sum())  if len(amps) > 0 else _NAN
            feat["eda_scr_rise_time_mean"] = float(rts.mean())  if len(rts)  > 0 else _NAN
        else:
            feat["eda_scr_amplitude_mean"] = _NAN
            feat["eda_scr_amplitude_sum"]  = _NAN
            feat["eda_scr_rise_time_mean"] = _NAN

    except Exception as exc:
        logger.debug("EDA eda_process failed: %s", exc)
        feat.update(_nan_eda)

    return feat


# ---------------------------------------------------------------------------
# A.3 TEMP — 6 features
# ---------------------------------------------------------------------------

def extract_temp_features(
    temp_window: np.ndarray,
    fs: float = FS_TEMP,
) -> dict[str, float]:
    """Extract skin temperature features from a single window.

    Parameters
    ----------
    temp_window : np.ndarray
        1-D TEMP signal, z-scored, sampled at ``fs`` Hz.
    fs : float, optional
        Sampling frequency in Hz (default 4).

    Returns
    -------
    dict[str, float]
        Keys: ``temp_mean``, ``temp_std``, ``temp_min``, ``temp_max``,
        ``temp_range``, ``temp_slope``.
    """
    t = np.arange(len(temp_window)) / fs
    try:
        slope, *_ = linregress(t, temp_window)
        slope_val = float(slope)
    except Exception:
        slope_val = _NAN

    return {
        "temp_mean":  float(np.mean(temp_window)),
        "temp_std":   float(np.std(temp_window)),
        "temp_min":   float(np.min(temp_window)),
        "temp_max":   float(np.max(temp_window)),
        "temp_range": float(np.ptp(temp_window)),
        "temp_slope": slope_val,
    }


# ---------------------------------------------------------------------------
# A.4 ACC — 6 features
# ---------------------------------------------------------------------------

def extract_acc_features(
    acc_window: np.ndarray,
    fs: float = FS_ACC,
) -> dict[str, float]:
    """Extract accelerometer features from the pre-computed magnitude window.

    Parameters
    ----------
    acc_window : np.ndarray
        1-D ACC magnitude signal (already bandpass-filtered, z-scored).
    fs : float, optional
        Sampling frequency in Hz (default 32).

    Returns
    -------
    dict[str, float]
        Keys: ``acc_mean``, ``acc_std``, ``acc_min``, ``acc_max``,
        ``acc_range``, ``acc_energy``.
    """
    return {
        "acc_mean":   float(np.mean(acc_window)),
        "acc_std":    float(np.std(acc_window)),
        "acc_min":    float(np.min(acc_window)),
        "acc_max":    float(np.max(acc_window)),
        "acc_range":  float(np.ptp(acc_window)),
        "acc_energy": float(np.sum(acc_window ** 2)),
    }


# ---------------------------------------------------------------------------
# A.5 Row-level and table-level helpers
# ---------------------------------------------------------------------------

def extract_features_from_row(row: pd.Series) -> dict[str, float]:
    """Extract all features for one window row from the segmentation DataFrame.

    Parameters
    ----------
    row : pd.Series
        A row from the windowed DataFrame produced by
        :func:`src.segmentation.segment_subject`.  Must contain columns
        ``bvp_window``, ``eda_window``, ``temp_window``, ``acc_window``,
        ``subject_id``, ``window_idx``, ``label``.

    Returns
    -------
    dict[str, float]
        Merged feature dict with metadata keys prepended.
    """
    ctx = f"S{int(row['subject_id'])}/w{int(row['window_idx'])}"

    feat: dict[str, float] = {
        "subject_id": float(row["subject_id"]),
        "window_idx": float(row["window_idx"]),
        "label":      float(row["label"]),
    }
    feat.update(extract_bvp_features(row["bvp_window"],  _ctx=ctx))
    feat.update(extract_eda_features(row["eda_window"]))
    feat.update(extract_temp_features(row["temp_window"]))
    feat.update(extract_acc_features(row["acc_window"]))

    return feat


def build_feature_table(windows_df: pd.DataFrame) -> pd.DataFrame:
    """Compute features for every window and save as a Parquet file.

    Iterates row-by-row (neurokit2 is not vectorisable; 1406 rows takes
    ~5 minutes).  Logs progress every 100 windows and prints a NaN summary
    at the end.

    Parameters
    ----------
    windows_df : pd.DataFrame
        Output of :func:`src.segmentation.segment_all_subjects`.

    Returns
    -------
    pd.DataFrame
        One row per window; columns are feature names plus ``subject_id``,
        ``window_idx``, ``label``.  Saved to
        ``DATA_PROCESSED/features_window60s_overlap50.parquet``.
    """
    n_rows = len(windows_df)
    logger.info("Building feature table for %d windows …", n_rows)
    t0 = time.time()

    records: list[dict] = []
    for i, (_, row) in enumerate(windows_df.iterrows()):
        if i % 100 == 0:
            elapsed = time.time() - t0
            eta = (elapsed / (i + 1)) * (n_rows - i - 1) if i > 0 else 0
            logger.info(
                "  [%d/%d]  elapsed %.0fs  ETA ~%.0fs",
                i, n_rows, elapsed, eta,
            )
        records.append(extract_features_from_row(row))

    df_feat = pd.DataFrame(records)
    elapsed_total = time.time() - t0
    logger.info(
        "Feature extraction done: %d rows × %d cols in %.1f s",
        len(df_feat), df_feat.shape[1], elapsed_total,
    )

    # NaN diagnostics
    feat_cols = [c for c in df_feat.columns if c not in ("subject_id", "window_idx", "label")]
    nan_pct = (df_feat[feat_cols].isna().mean() * 100).sort_values(ascending=False)
    high_nan = nan_pct[nan_pct > 5.0]
    if len(high_nan) > 0:
        logger.warning(
            "%d features with >5%% NaN:\n%s",
            len(high_nan),
            high_nan.round(1).to_string(),
        )
    else:
        logger.info("No features with >5%% NaN — good.")

    out_path = DATA_PROCESSED / "features_window60s_overlap50.parquet"
    df_feat.to_parquet(out_path, index=False)
    logger.info("Saved feature table to %s", out_path)

    return df_feat


# ---------------------------------------------------------------------------
# Grossi normalization: variable-fs BVP features and dedicated table builder
# ---------------------------------------------------------------------------

def extract_bvp_features_grossi(
    bvp_window: np.ndarray,
    effective_fs: float,
) -> dict[str, float]:
    """Extract BVP features from a Grossi-normalized window.

    After Grossi time-scale normalisation the BVP is sampled at
    ``effective_fs`` Hz (= ``TARGET_SAMPLES_PER_BEAT × resting_hr / 60``),
    which varies per subject.  This wrapper calls :func:`extract_bvp_features`
    with the appropriate sampling rate.

    Interpretation of features after normalisation
    -----------------------------------------------
    - ``bvp_hr_mean`` for a baseline window ≈ resting HR (by construction).
    - ``bvp_hr_mean`` for a stress window reflects the **relative** HR
      increase above resting, not an absolute value.
    - Shape features (``bvp_skew``, ``bvp_kurtosis``) and variability
      features (``bvp_rmssd``, ``bvp_pnn50``) are now computed in a
      subject-normalised time domain, making them directly comparable across
      subjects with different baseline heart rates.

    Parameters
    ----------
    bvp_window : np.ndarray
        Grossi-normalised BVP window.  Length ≈ ``round(60 × effective_fs)``.
    effective_fs : float
        Effective sampling rate in Hz for this subject's normalised BVP.

    Returns
    -------
    dict[str, float]
        Same keys as :func:`extract_bvp_features`.
    """
    return extract_bvp_features(bvp_window, fs=effective_fs)


def build_feature_table_grossi(windows_df: pd.DataFrame) -> pd.DataFrame:
    """Compute features for Grossi-normalised windows.

    Identical to :func:`build_feature_table` except that the BVP channel is
    processed with :func:`extract_bvp_features_grossi` (passing the per-row
    ``effective_fs`` from the segmentation DataFrame), while EDA, TEMP, and
    ACC use the standard extractors.

    Parameters
    ----------
    windows_df : pd.DataFrame
        Output of :func:`src.segmentation.segment_all_subjects_grossi_schmidt`.
        Must contain column ``effective_fs`` in addition to the standard
        window signal columns.

    Returns
    -------
    pd.DataFrame
        Feature table saved to
        ``DATA_PROCESSED/features_window60s_overlap50_grossi_schmidt.parquet``.
    """
    n_rows = len(windows_df)
    logger.info("Building Grossi feature table for %d windows ...", n_rows)
    t0 = time.time()

    records: list[dict] = []
    for i, (_, row) in enumerate(windows_df.iterrows()):
        if i % 100 == 0:
            elapsed = time.time() - t0
            eta = (elapsed / (i + 1)) * (n_rows - i - 1) if i > 0 else 0
            logger.info("  [%d/%d]  elapsed %.0fs  ETA ~%.0fs", i, n_rows, elapsed, eta)

        eff_fs = float(row.get("effective_fs", FS_BVP))
        feat: dict[str, float] = {
            "subject_id": float(row["subject_id"]),
            "window_idx": float(row["window_idx"]),
            "label":      float(row["label"]),
        }
        feat.update(extract_bvp_features_grossi(row["bvp_window"], eff_fs))
        feat.update(extract_eda_features(row["eda_window"]))
        feat.update(extract_temp_features(row["temp_window"]))
        feat.update(extract_acc_features(row["acc_window"]))
        records.append(feat)

    df_feat = pd.DataFrame(records)
    elapsed_total = time.time() - t0
    logger.info(
        "Grossi feature extraction done: %d rows x %d cols in %.1f s",
        len(df_feat), df_feat.shape[1], elapsed_total,
    )

    feat_cols = [c for c in df_feat.columns if c not in ("subject_id", "window_idx", "label")]
    nan_pct   = (df_feat[feat_cols].isna().mean() * 100).sort_values(ascending=False)
    high_nan  = nan_pct[nan_pct > 5.0]
    if len(high_nan) > 0:
        logger.warning("%d features with >5%% NaN:\n%s", len(high_nan), high_nan.round(1).to_string())
    else:
        logger.info("No features with >5%% NaN in Grossi table.")

    out_path = DATA_PROCESSED / "features_window60s_overlap50_grossi_schmidt.parquet"
    df_feat.to_parquet(out_path, index=False)
    logger.info("Saved Grossi feature table to %s", out_path)

    return df_feat
