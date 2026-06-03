"""PPG time-scale normalisation — Grossi & Gasparini, Signals 2022.

Conceptual motivation
---------------------
Z-scoring normalises inter-subject differences in signal *amplitude*, but not
in *temporal scale*.  Subjects with resting HR of 55 bpm vs 90 bpm have
heartbeat waveforms separated by very different numbers of samples at the same
ADC sampling rate.  Features computed on raw windows therefore mix amplitude
variation (within a subject, stress-related) with baseline-rate variation
(across subjects, identity-related).

Grossi's method
---------------
1. Estimate each subject's resting HR from their baseline recording.
2. Resample the BVP signal so that the *average* interbeat interval equals
   exactly ``TARGET_SAMPLES_PER_BEAT`` = 100 samples for every subject.
3. EDA, TEMP, and ACC are left on their original time scale (no resampling
   is applied to the non-PPG signals).

After normalisation, heartbeat-shape features and IBI variability are directly
comparable across subjects.  The effective sampling rate of the normalised BVP
becomes ``effective_fs = TARGET_SAMPLES_PER_BEAT × resting_hr_bpm / 60``.
"""

import fractions
import logging
import warnings

import neurokit2 as nk
import numpy as np
from scipy.signal import resample_poly

from src.config import FS_BVP, FS_LABELS
from src.preprocessing import (
    clean_acc,
    clean_bvp,
    clean_eda,
    clean_temp,
    zscore_normalize,
)

logger = logging.getLogger(__name__)

TARGET_SAMPLES_PER_BEAT: int = 100


def compute_resting_hr(
    bvp_signal: np.ndarray,
    labels_700hz: np.ndarray,
    fs_bvp: float = FS_BVP,
    fs_labels: float = FS_LABELS,
) -> float:
    """Estimate resting heart rate from the baseline segment of a recording.

    The baseline corresponds to WESAD label == 1 (seated rest before the
    stress induction).  The BVP signal is mapped to the label time-axis using
    a proportional index mapping, then the baseline sub-signal is extracted,
    filtered, and peak-detected via neurokit2.

    Parameters
    ----------
    bvp_signal : np.ndarray
        Full-session raw BVP signal at ``fs_bvp`` Hz.
    labels_700hz : np.ndarray
        Full-session WESAD label array at ``fs_labels`` Hz.
    fs_bvp : float, optional
        BVP sample rate in Hz (default 64).
    fs_labels : float, optional
        Label array sample rate in Hz (default 700).

    Returns
    -------
    float
        Resting HR in bpm, or ``float('nan')`` if estimation fails
        (< 30 s of baseline or < 10 detected peaks).
    """
    # Map each BVP sample to its corresponding label
    n_bvp = len(bvp_signal)
    label_idx = np.round(np.arange(n_bvp) * fs_labels / fs_bvp).astype(int)
    label_idx = np.clip(label_idx, 0, len(labels_700hz) - 1)
    bvp_labels = labels_700hz[label_idx]

    # Extract baseline samples (WESAD label == 1)
    baseline_mask = bvp_labels == 1
    bvp_baseline  = bvp_signal[baseline_mask]

    duration_sec = len(bvp_baseline) / fs_bvp
    if duration_sec < 30.0:
        logger.warning(
            "Baseline BVP too short (%.1f s < 30 s minimum) — "
            "resting HR cannot be estimated reliably.",
            duration_sec,
        )
        return float("nan")

    # Filter the baseline segment
    try:
        bvp_clean = clean_bvp(bvp_baseline, fs=fs_bvp)
    except Exception as exc:
        logger.warning("clean_bvp failed on baseline segment: %s", exc)
        return float("nan")

    # Peak detection
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            signals, _ = nk.ppg_process(bvp_clean, sampling_rate=int(fs_bvp))
        peaks_idx = np.where(signals["PPG_Peaks"].values == 1)[0]
    except Exception as exc:
        logger.warning("ppg_process failed in compute_resting_hr: %s", exc)
        return float("nan")

    if len(peaks_idx) < 10:
        logger.warning(
            "Too few peaks in baseline (%d < 10 required) — "
            "resting HR estimate unreliable.",
            len(peaks_idx),
        )
        return float("nan")

    ibi_samples = np.diff(peaks_idx)
    hr_bpm = float(60.0 * fs_bvp / np.mean(ibi_samples))

    logger.info(
        "Resting HR: %.1f bpm  (baseline %.0f s, %d peaks detected)",
        hr_bpm, duration_sec, len(peaks_idx),
    )
    return hr_bpm


def normalize_ppg_by_heartbeat(
    bvp_signal: np.ndarray,
    resting_hr_bpm: float,
    fs: float = FS_BVP,
    target_samples_per_beat: int = TARGET_SAMPLES_PER_BEAT,
) -> tuple[np.ndarray, float]:
    """Resample BVP so every heartbeat occupies ``target_samples_per_beat`` samples.

    The resampling factor is computed as::

        samples_per_beat_original = 60 * fs / resting_hr_bpm
        resample_factor = target_samples_per_beat / samples_per_beat_original
        effective_fs    = fs * resample_factor
                        = target_samples_per_beat * resting_hr_bpm / 60

    ``scipy.signal.resample_poly`` is used with a rational approximation of the
    resample factor (``fractions.Fraction.limit_denominator(100)``).

    Parameters
    ----------
    bvp_signal : np.ndarray
        Filtered (but not yet z-scored) BVP signal.
    resting_hr_bpm : float
        Subject's resting heart rate in bpm from :func:`compute_resting_hr`.
    fs : float, optional
        Input sampling rate in Hz (default 64).
    target_samples_per_beat : int, optional
        Desired interbeat interval in samples after resampling (default 100).

    Returns
    -------
    tuple[np.ndarray, float]
        ``(resampled_signal, effective_fs)`` where ``effective_fs`` is the
        number of samples per second of real time in the resampled signal.
    """
    samples_per_beat_orig = 60.0 * fs / resting_hr_bpm
    resample_factor       = target_samples_per_beat / samples_per_beat_orig
    effective_fs          = fs * resample_factor  # == 100 * resting_hr_bpm / 60

    frac = fractions.Fraction(resample_factor).limit_denominator(100)
    up   = frac.numerator
    down = frac.denominator

    resampled = resample_poly(bvp_signal, up, down)

    logger.debug(
        "Grossi resample: resting_HR=%.1f bpm, samp/beat=%.1f -> %d, "
        "factor=%.4f (approx %d/%d), len %d -> %d, eff_fs=%.2f Hz",
        resting_hr_bpm, samples_per_beat_orig, target_samples_per_beat,
        resample_factor, up, down,
        len(bvp_signal), len(resampled), effective_fs,
    )
    return resampled, effective_fs


def preprocess_subject_wrist_grossi(
    wrist_signals: dict,
    labels_700hz: np.ndarray,
) -> tuple[dict, float]:
    """Filter and normalise wrist signals with Grossi BVP time-scale normalisation.

    Only the BVP channel is resampled.  EDA, TEMP, and ACC receive the standard
    Butterworth filter and z-score pipeline.  If resting-HR estimation fails,
    the BVP falls back to the standard pipeline (no resampling) and a WARNING is
    logged.

    Parameters
    ----------
    wrist_signals : dict
        Raw wrist signals from :func:`src.loader.get_wrist_signals`.
    labels_700hz : np.ndarray
        Raw label array at 700 Hz (needed to identify baseline samples).

    Returns
    -------
    tuple[dict, float]
        ``(preprocessed_signals, resting_hr_bpm)``.
        ``preprocessed_signals`` has keys ``bvp``, ``eda``, ``temp``, ``acc``.
        ``resting_hr_bpm`` is ``float('nan')`` when estimation failed.
    """
    resting_hr = compute_resting_hr(wrist_signals["bvp"], labels_700hz)

    # Filter BVP (before Grossi resampling)
    bvp_filtered = clean_bvp(wrist_signals["bvp"])

    if not np.isnan(resting_hr):
        bvp_normalised, _ = normalize_ppg_by_heartbeat(bvp_filtered, resting_hr)
    else:
        logger.warning(
            "Resting HR unavailable — BVP processed without time-scale normalisation."
        )
        bvp_normalised = bvp_filtered

    preprocessed: dict[str, np.ndarray] = {
        "bvp":  zscore_normalize(bvp_normalised),
        "eda":  zscore_normalize(clean_eda(wrist_signals["eda"])),
        "temp": zscore_normalize(clean_temp(wrist_signals["temp"])),
        "acc":  zscore_normalize(clean_acc(wrist_signals["acc"])),
    }

    return preprocessed, resting_hr
