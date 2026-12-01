"""Waveform similarity and fetal QRS detection scores."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks


def pearson_corr(pred: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    """Pearson correlation (PCC), averaged over channels if needed."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.ndim == 1:
        pred = pred[None, :]
        target = target[None, :]
    vals = []
    for i in range(pred.shape[0]):
        a = pred[i] - pred[i].mean()
        b = target[i] - target[i].mean()
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom < eps:
            vals.append(0.0)
        else:
            vals.append(float(np.dot(a, b) / denom))
    return float(np.mean(vals))


def percent_rms_distortion(pred: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    """PRD = 100 * ||y - yhat|| / ||y|| (lower is better)."""
    pred = np.asarray(pred, dtype=np.float64).ravel()
    target = np.asarray(target, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(target))
    if denom < eps:
        return 0.0 if float(np.linalg.norm(pred)) < eps else 1e6
    return 100.0 * float(np.linalg.norm(target - pred) / denom)


def rmse(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(pred - target))))


def align_polarity(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """Flip prediction sign if it is anti-correlated with the target.

    Useful when comparing an extracted abdominal fetal ECG against a scalp
    electrode, which views the heart from a different angle.
    """
    pred = np.asarray(pred)
    pcc = pearson_corr(pred, target)
    if pcc < 0:
        return -pred, -1.0
    return pred, 1.0


def detect_peaks_from_heatmap(
    heatmap: np.ndarray,
    fs: float,
    refractory_ms: float = 250.0,
    height: float = 0.3,
    prominence: float | None = 0.1,
) -> np.ndarray:
    """Peak-pick a sigmoid heatmap. Refractory ~250 ms avoids double-counting QRS."""
    heatmap = np.asarray(heatmap, dtype=np.float64).ravel()
    distance = max(int(round(refractory_ms * 1e-3 * fs)), 1)
    kwargs = {"distance": distance, "height": height}
    if prominence is not None:
        kwargs["prominence"] = prominence
    peaks, _ = find_peaks(heatmap, **kwargs)
    return peaks.astype(np.int64)


def match_peaks(
    reference: np.ndarray,
    detected: np.ndarray,
    tol_samples: int,
) -> tuple[int, int, int]:
    """Greedy nearest-neighbour matching within ±tol_samples.

    Returns (tp, fp, fn). Each reference and each detection may be used once.
    Pairs are considered in order of increasing absolute distance.
    """
    reference = np.asarray(reference, dtype=np.int64)
    detected = np.asarray(detected, dtype=np.int64)
    if reference.size == 0 and detected.size == 0:
        return 0, 0, 0
    if reference.size == 0:
        return 0, int(detected.size), 0
    if detected.size == 0:
        return 0, 0, int(reference.size)

    pairs = []
    for i, r in enumerate(reference):
        d = np.abs(detected - int(r))
        js = np.where(d <= tol_samples)[0]
        for j in js:
            pairs.append((int(d[j]), i, int(j)))
    pairs.sort()

    used_r = np.zeros(reference.size, dtype=bool)
    used_d = np.zeros(detected.size, dtype=bool)
    tp = 0
    for _, i, j in pairs:
        if used_r[i] or used_d[j]:
            continue
        used_r[i] = True
        used_d[j] = True
        tp += 1
    fp = int(detected.size - tp)
    fn = int(reference.size - tp)
    return tp, fp, fn


def qrs_scores(tp: int, fp: int, fn: int, eps: float = 1e-12) -> dict[str, float]:
    """Sensitivity, PPV and F1 from accumulated peak-match counts."""
    se = tp / (tp + fn + eps)
    ppv = tp / (tp + fp + eps)
    if se + ppv <= eps:
        f1 = 0.0
    else:
        f1 = 2.0 * se * ppv / (se + ppv)
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "se": float(se),
        "ppv": float(ppv),
        "f1": float(f1),
    }


def filter_border_peaks(peaks: np.ndarray, n_samples: int, border: int) -> np.ndarray:
    """Ignore peaks within `border` samples of a window edge (split-beat artefact)."""
    peaks = np.asarray(peaks, dtype=np.int64)
    if border <= 0 or peaks.size == 0:
        return peaks
    return peaks[(peaks >= border) & (peaks < n_samples - border)]


def waveform_metrics(pred: np.ndarray, target: np.ndarray, flip_if_negative: bool = False) -> dict[str, float]:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    sign = 1.0
    if flip_if_negative:
        pred, sign = align_polarity(pred, target)
    return {
        "pcc": pearson_corr(pred, target),
        "prd": percent_rms_distortion(pred, target),
        "rmse": rmse(pred, target),
        "polarity": sign,
    }
