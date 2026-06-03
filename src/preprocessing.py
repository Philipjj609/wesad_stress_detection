"""Signal preprocessing for Empatica E4 wrist data.

All functions are pure (input → output, no side effects).
Filtering uses SOS (second-order sections) format for numerical stability
at the low frequencies and modest sample rates of wrist physiological signals.
"""

import logging

import numpy as np
from scipy.signal import butter, sosfiltfilt

logger = logging.getLogger(__name__)


def bandpass_filter(
    signal: np.ndarray,
    fs: float,
    lowcut: float,
    highcut: float,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter using SOS representation.

    Parameters
    ----------
    signal : np.ndarray
        1-D input signal.
    fs : float
        Sampling frequency in Hz.
    lowcut : float
        Lower cutoff frequency in Hz.
    highcut : float
        Upper cutoff frequency in Hz.
    order : int, optional
        Filter order (default 4).

    Returns
    -------
    np.ndarray
        Filtered signal, same shape as input.

    Raises
    ------
    ValueError
        If ``lowcut >= highcut`` or ``highcut >= fs/2``.
    """
    if lowcut >= highcut:
        raise ValueError(
            f"lowcut ({lowcut} Hz) must be strictly less than highcut ({highcut} Hz)"
        )
    nyq = fs / 2.0
    if highcut >= nyq:
        raise ValueError(
            f"highcut ({highcut} Hz) must be strictly less than Nyquist ({nyq} Hz)"
        )
    sos = butter(order, [lowcut / nyq, highcut / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, signal)


def lowpass_filter(
    signal: np.ndarray,
    fs: float,
    cutoff: float,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter using SOS representation.

    Parameters
    ----------
    signal : np.ndarray
        1-D input signal.
    fs : float
        Sampling frequency in Hz.
    cutoff : float
        Cutoff frequency in Hz.
    order : int, optional
        Filter order (default 4).

    Returns
    -------
    np.ndarray
        Filtered signal, same shape as input.

    Raises
    ------
    ValueError
        If ``cutoff >= fs/2``.
    """
    nyq = fs / 2.0
    if cutoff >= nyq:
        raise ValueError(
            f"cutoff ({cutoff} Hz) must be strictly less than Nyquist ({nyq} Hz)"
        )
    sos = butter(order, cutoff / nyq, btype="low", output="sos")
    return sosfiltfilt(sos, signal)


def clean_bvp(bvp: np.ndarray, fs: float = 64.0) -> np.ndarray:
    """Bandpass-filter a BVP/PPG signal at 0.5–8 Hz.

    Removes baseline wander (< 0.5 Hz) and high-frequency noise (> 8 Hz).

    Parameters
    ----------
    bvp : np.ndarray
        Raw BVP signal from Empatica E4.
    fs : float, optional
        Sampling frequency in Hz (default 64).

    Returns
    -------
    np.ndarray
        Filtered BVP signal.
    """
    return bandpass_filter(bvp, fs, lowcut=0.5, highcut=8.0)


def clean_eda(eda: np.ndarray, fs: float = 4.0) -> np.ndarray:
    """Low-pass filter an EDA signal at 1 Hz.

    EDA is a slow signal; frequencies above 1 Hz are noise.
    Tonic/phasic decomposition is NOT performed here — that is handled
    by neurokit2 during feature extraction (Step 3).

    Parameters
    ----------
    eda : np.ndarray
        Raw EDA signal from Empatica E4.
    fs : float, optional
        Sampling frequency in Hz (default 4).

    Returns
    -------
    np.ndarray
        Filtered EDA signal.
    """
    return lowpass_filter(eda, fs, cutoff=1.0)


def clean_temp(temp: np.ndarray, fs: float = 4.0) -> np.ndarray:
    """Low-pass filter a skin temperature signal at 0.1 Hz.

    Temperature is an extremely slow physiological signal.

    Parameters
    ----------
    temp : np.ndarray
        Raw TEMP signal from Empatica E4.
    fs : float, optional
        Sampling frequency in Hz (default 4).

    Returns
    -------
    np.ndarray
        Filtered TEMP signal.
    """
    return lowpass_filter(temp, fs, cutoff=0.1)


def clean_acc(acc: np.ndarray, fs: float = 32.0) -> np.ndarray:
    """Compute ACC magnitude and bandpass-filter at 0.1–10 Hz.

    Parameters
    ----------
    acc : np.ndarray
        Raw 3-axis accelerometer array of shape ``(N, 3)``.
    fs : float, optional
        Sampling frequency in Hz (default 32).

    Returns
    -------
    np.ndarray
        Filtered ACC magnitude of shape ``(N,)``.
    """
    magnitude = np.sqrt(np.sum(acc**2, axis=1))
    return bandpass_filter(magnitude, fs, lowcut=0.1, highcut=10.0)


def zscore_normalize(signal: np.ndarray) -> np.ndarray:
    """Z-score normalise a signal to zero mean and unit variance.

    Parameters
    ----------
    signal : np.ndarray
        Input signal.

    Returns
    -------
    np.ndarray
        Normalised signal. If the input has zero standard deviation
        (constant signal), returns an array of zeros and logs a warning.
    """
    std = float(np.std(signal))
    if std == 0.0:
        logger.warning(
            "zscore_normalize: signal has std=0 (constant), returning zeros. "
            "Shape: %s, mean: %.6f",
            signal.shape,
            float(np.mean(signal)),
        )
        return np.zeros_like(signal, dtype=float)
    return (signal - np.mean(signal)) / std


def preprocess_subject_wrist_no_zscore(wrist_signals: dict) -> dict:
    """Filter all wrist signals without the final z-score normalisation step.

    Identical to :func:`preprocess_subject_wrist` except that
    ``zscore_normalize`` is **not** applied.  Used for ablation studies to
    measure the contribution of per-subject z-scoring to model performance.

    Parameters
    ----------
    wrist_signals : dict
        Dictionary with keys ``bvp``, ``eda``, ``temp``, ``acc`` as
        returned by :func:`src.loader.get_wrist_signals`.

    Returns
    -------
    dict
        Same keys as input; values are filtered (but **not** z-scored) 1-D arrays.
    """
    pipeline: dict[str, tuple] = {
        "bvp":  (clean_bvp,  "BVP",  64),
        "eda":  (clean_eda,  "EDA",   4),
        "temp": (clean_temp, "TEMP",  4),
        "acc":  (clean_acc,  "ACC",  32),
    }

    result: dict[str, np.ndarray] = {}
    for key, (clean_fn, label, _fs) in pipeline.items():
        raw = wrist_signals[key]
        filtered = clean_fn(raw)
        logger.info(
            "%s — raw shape: %s  filtered [mean=%.4f, std=%.4f]  (no z-score applied)",
            label,
            raw.shape,
            float(np.mean(filtered)),
            float(np.std(filtered)),
        )
        result[key] = filtered

    return result


def preprocess_subject_wrist(wrist_signals: dict) -> dict:
    """Filter and z-score all wrist signals for a single subject.

    Applies the modality-specific filter (``clean_*``) followed by
    ``zscore_normalize`` to each signal.  The ACC input is ``(N, 3)``
    and its output is ``(N,)`` (magnitude, then filtered, then normalised).

    Parameters
    ----------
    wrist_signals : dict
        Dictionary with keys ``bvp``, ``eda``, ``temp``, ``acc`` as
        returned by :func:`src.loader.get_wrist_signals`.

    Returns
    -------
    dict
        Same keys as input; values are filtered + z-scored 1-D arrays.
    """
    pipeline: dict[str, tuple] = {
        "bvp":  (clean_bvp,  "BVP",  64),
        "eda":  (clean_eda,  "EDA",   4),
        "temp": (clean_temp, "TEMP",  4),
        "acc":  (clean_acc,  "ACC",  32),
    }

    result: dict[str, np.ndarray] = {}
    for key, (clean_fn, label, _fs) in pipeline.items():
        raw = wrist_signals[key]
        filtered = clean_fn(raw)
        normalised = zscore_normalize(filtered)

        logger.info(
            "%s — raw shape: %s  pre-filter [mean=%.4f, std=%.4f]  "
            "→ post-norm [mean=%.4f, std=%.4f]",
            label,
            raw.shape,
            float(np.mean(raw)),
            float(np.std(raw)),
            float(np.mean(normalised)),
            float(np.std(normalised)),
        )
        result[key] = normalised

    return result
