"""Resampling, filtering, normalisation, quality checks, and R-peak heatmaps."""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy import signal


def nyquist_safe_highcut(fs: float, high_hz: float, margin: float = 0.95) -> float:
    """Clip a low-pass / band-pass high cutoff so it stays below Nyquist."""
    return float(min(high_hz, margin * (fs / 2.0)))


def resample_signal(x: np.ndarray, fs_in: float, fs_out: float, axis: int = -1) -> np.ndarray:
    """Resample along `axis` with polyphase filtering. No-op if rates match."""
    if abs(fs_in - fs_out) < 1e-9:
        return x
    fs_in_i = int(round(fs_in))
    fs_out_i = int(round(fs_out))
    if fs_in_i <= 0 or fs_out_i <= 0:
        raise ValueError(f"Invalid sampling rates: fs_in={fs_in}, fs_out={fs_out}")
    g = gcd(fs_in_i, fs_out_i)
    return signal.resample_poly(x, fs_out_i // g, fs_in_i // g, axis=axis)


def resample_peaks(peaks: np.ndarray, fs_in: float, fs_out: float, n_out: int) -> np.ndarray:
    """Map sample indices from fs_in to fs_out and clip to the resampled length."""
    if peaks is None or len(peaks) == 0:
        return np.zeros(0, dtype=np.int64)
    if abs(fs_in - fs_out) < 1e-9:
        out = np.round(peaks).astype(np.int64)
    else:
        out = np.round(np.asarray(peaks, dtype=np.float64) * (fs_out / fs_in)).astype(np.int64)
    return out[(out >= 0) & (out < n_out)]


def bandpass_filter(
    x: np.ndarray,
    fs: float,
    low_hz: float = 1.0,
    high_hz: float = 100.0,
    order: int = 4,
    axis: int = -1,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass. High cutoff is clipped below Nyquist."""
    high = nyquist_safe_highcut(fs, high_hz)
    low = float(low_hz)
    if low <= 0 or high <= low:
        return x
    sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=axis)


def notch_filter(
    x: np.ndarray,
    fs: float,
    freq_hz: float = 50.0,
    q: float = 30.0,
    axis: int = -1,
) -> np.ndarray:
    """Zero-phase IIR notch (e.g. 50 Hz mains). Skipped if freq is at/above Nyquist."""
    if freq_hz <= 0 or freq_hz >= 0.95 * (fs / 2.0):
        return x
    b, a = signal.iirnotch(freq_hz, q, fs)
    return signal.filtfilt(b, a, x, axis=axis)


def preprocess_record(
    signals: np.ndarray,
    fs_in: float,
    fs_out: float,
    bandpass: tuple[float, float] = (1.0, 100.0),
    notch_hz: float = 50.0,
    peaks: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample, band-pass, then notch.

    Parameters
    ----------
    signals:
        Array shaped (n_channels, n_samples).
    peaks:
        Optional peak sample indices at fs_in.

    Returns
    -------
    filtered signals (n_channels, n_out), resampled peaks, fs_out.
    """
    x = np.asarray(signals, dtype=np.float64)
    x = resample_signal(x, fs_in, fs_out, axis=-1)
    x = bandpass_filter(x, fs_out, low_hz=bandpass[0], high_hz=bandpass[1], axis=-1)
    if notch_hz and notch_hz > 0:
        x = notch_filter(x, fs_out, freq_hz=notch_hz, axis=-1)
    x = np.asarray(x, dtype=np.float32)
    n_out = x.shape[-1]
    peak_out = resample_peaks(peaks if peaks is not None else np.zeros(0), fs_in, fs_out, n_out)
    return x, peak_out, float(fs_out)


def compute_scale(x: np.ndarray, mode: str = "std", eps: float = 1e-6) -> float:
    """Single scalar scale estimated from the *input* window only.

    The same scale must later be applied to the fetal-ECG target so the
    network sees the true amplitude relationship between the mixture and
    the fetal component.
    """
    x = np.asarray(x, dtype=np.float64)
    if mode == "std":
        scale = float(np.std(x))
    elif mode == "rms":
        scale = float(np.sqrt(np.mean(np.square(x))))
    elif mode == "maxabs":
        scale = float(np.max(np.abs(x)))
    else:
        raise ValueError(f"Unknown scale mode: {mode}")
    return max(scale, eps)


def normalize_pair(
    x: np.ndarray,
    y: np.ndarray,
    mode: str = "std",
    eps: float = 1e-6,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Divide input and target by the same per-window input scale."""
    if scale is None:
        scale = compute_scale(x, mode=mode, eps=eps)
    return (x / scale).astype(np.float32), (y / scale).astype(np.float32), float(scale)


def window_quality_ok(
    x: np.ndarray,
    max_sat_frac: float = 0.05,
    min_std: float = 1e-6,
    max_jump: float | None = None,
) -> bool:
    """Drop windows that are flat, clipped, or contain huge step artefacts."""
    x = np.asarray(x)
    if x.size == 0:
        return False
    chan_std = np.std(x, axis=-1)
    if np.any(chan_std < min_std):
        return False
    # Saturation: a large fraction of samples sit at a channel's min or max.
    for c in range(x.shape[0]):
        lo, hi = np.min(x[c]), np.max(x[c])
        if hi <= lo:
            return False
        sat = np.mean((x[c] <= lo) | (x[c] >= hi))
        # Only treat as saturation if the amplitude range is non-trivial and
        # many samples pile up at the extremes.
        if sat >= max_sat_frac and (hi - lo) > 1e-8:
            # A healthy ECG rarely spends 5% of a window exactly at the rail.
            # Use a tighter check: exact min/max repeats.
            n_lo = np.mean(x[c] == lo)
            n_hi = np.mean(x[c] == hi)
            if n_lo + n_hi >= max_sat_frac:
                return False
    if max_jump is not None:
        jumps = np.max(np.abs(np.diff(x, axis=-1)))
        if jumps > max_jump:
            return False
    return True


def make_rpeak_heatmap(
    n_samples: int,
    peaks: np.ndarray,
    fs: float,
    sigma_ms: float = 12.5,
) -> np.ndarray:
    """Gaussian-smoothed fetal R-peak target, values in [0, 1].

    sigma_ms of 10-15 ms is a typical QRS half-width at abdominal SNR,
    so the heatmap is peaked but still a few samples wide at 250 Hz.
    Overlapping Gaussians are combined with a pointwise maximum.
    """
    heat = np.zeros(int(n_samples), dtype=np.float32)
    if peaks is None or len(peaks) == 0 or n_samples <= 0:
        return heat
    sigma = max(float(sigma_ms) * float(fs) / 1000.0, 0.5)
    radius = int(np.ceil(3.0 * sigma))
    for p in np.asarray(peaks, dtype=np.int64):
        lo = max(0, int(p) - radius)
        hi = min(n_samples, int(p) + radius + 1)
        if lo >= hi:
            continue
        t = np.arange(lo, hi, dtype=np.float32) - float(p)
        bump = np.exp(-0.5 * (t / sigma) ** 2).astype(np.float32)
        heat[lo:hi] = np.maximum(heat[lo:hi], bump)
    return heat


def iter_window_starts(n_samples: int, window: int, hop: int) -> list[int]:
    """Return start indices for fixed-length windows. The last partial frame is dropped."""
    if n_samples < window or window <= 0 or hop <= 0:
        return []
    starts = list(range(0, n_samples - window + 1, hop))
    return starts
