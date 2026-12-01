#!/usr/bin/env python3
"""Write a tiny FECGSYNDB-like (and optional ADFECGDB-like) dataset for smoke tests.

The files follow the official PhysioNet naming and WFDB conventions, but are
short (a few seconds) and have fewer channels so they are cheap to generate
and train on.  They are *not* a substitute for the real databases.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import wfdb


def synthetic_ecg(
    n: int,
    fs: float,
    bpm: float,
    amplitude: float,
    qrs_width_ms: float = 40.0,
    t_amp: float = 0.25,
    p_amp: float = 0.12,
    jitter: float = 0.05,
    start_offset: int | None = None,
    invert: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Simple P-QRS-T pulse train.  Returns (signal, rpeak_indices)."""
    period = fs * 60.0 / bpm
    t0 = int(period * 0.3) if start_offset is None else int(start_offset)
    peaks = []
    t = t0
    rng_scale = period * jitter
    while t < n - int(0.1 * period):
        peaks.append(int(round(t)))
        t = t + period + np.random.uniform(-rng_scale, rng_scale)
    peaks = np.asarray(peaks, dtype=np.int64)
    sig = np.zeros(n, dtype=np.float64)
    qrs_w = max(fs * qrs_width_ms * 1e-3, 1.0)
    t_w = 2.2 * qrs_w
    p_w = 1.4 * qrs_w
    tt = np.arange(n, dtype=np.float64)
    for p in peaks:
        # Approximate Mexican-hat QRS plus smaller P and T waves.
        sig += amplitude * (1.0 - ((tt - p) / qrs_w) ** 2) * np.exp(-0.5 * ((tt - p) / qrs_w) ** 2)
        sig += amplitude * t_amp * np.exp(-0.5 * ((tt - (p + 3.0 * qrs_w)) / t_w) ** 2)
        sig += amplitude * p_amp * np.exp(-0.5 * ((tt - (p - 2.4 * qrs_w)) / p_w) ** 2)
    if invert:
        sig = -sig
    return sig.astype(np.float32), peaks


def write_component(
    write_dir: Path,
    record_name: str,
    signal: np.ndarray,
    fs: float,
    peaks: np.ndarray | None,
    comments: list[str],
) -> None:
    """Write a WFDB record shaped (n_samples, n_channels) plus optional .qrs."""
    write_dir.mkdir(parents=True, exist_ok=True)
    sig = np.asarray(signal, dtype=np.float64)
    if sig.ndim != 2:
        raise ValueError("signal must be (n_samples, n_channels)")
    n_sig = sig.shape[1]
    # Clip to a range that fits fmt 16 at gain 3000 (like FECGSYNDB).
    gain = 3000.0
    max_adc = 32767 / gain
    sig = np.clip(sig, -max_adc, max_adc)
    wfdb.wrsamp(
        record_name=record_name,
        fs=int(round(fs)),
        units=["nu"] * n_sig,
        sig_name=[f"ECG{i+1}" for i in range(n_sig)],
        p_signal=sig,
        fmt=["16"] * n_sig,
        adc_gain=[gain] * n_sig,
        baseline=[0] * n_sig,
        comments=comments,
        write_dir=str(write_dir),
    )
    if peaks is not None and len(peaks) > 0:
        peaks = np.asarray(peaks, dtype=np.int64)
        peaks = peaks[(peaks >= 0) & (peaks < sig.shape[0])]
        wfdb.wrann(
            record_name,
            "qrs",
            sample=peaks,
            symbol=["N"] * len(peaks),
            fs=int(round(fs)),
            write_dir=str(write_dir),
        )


def make_fecgsyn_subject(
    root: Path,
    subject: str,
    snr_db: int,
    case: str,
    rep: int,
    fs: float,
    duration_s: float,
    n_abd: int,
    n_ref: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    n = int(round(duration_s * fs))
    n_ch = n_abd + n_ref
    # Subject-specific rates and projection vectors.
    mhr = float(rng.uniform(70, 95))
    fhr = float(rng.uniform(120, 160))
    mecg_1d, mqrs = synthetic_ecg(n, fs, mhr, amplitude=1.0, qrs_width_ms=50.0, jitter=0.03)
    fecg_1d, fqrs = synthetic_ecg(n, fs, fhr, amplitude=0.25, qrs_width_ms=30.0, jitter=0.04, invert=bool(rng.integers(0, 2)))

    # Spatial projections: chest leads see almost only maternal ECG.
    m_gain = rng.uniform(0.6, 1.3, size=n_ch)
    f_gain = rng.uniform(0.15, 0.7, size=n_ch)
    m_gain[-n_ref:] = rng.uniform(1.2, 1.8, size=n_ref)
    f_gain[-n_ref:] = rng.uniform(0.01, 0.05, size=n_ref)
    # Some abdominal channels are weaker.
    f_gain[:n_abd] *= rng.uniform(0.5, 1.0, size=n_abd)

    mecg = (m_gain[None, :] * mecg_1d[:, None]).astype(np.float64)
    fecg = (f_gain[None, :] * fecg_1d[:, None]).astype(np.float64)
    # SNR: noise std relative to fetal component on abdominal channels.
    f_rms = float(np.sqrt(np.mean(np.square(fecg[:, :n_abd]))))
    noise_rms = f_rms / (10 ** (snr_db / 20.0)) if snr_db < 40 else 0.0
    noise = rng.normal(0.0, noise_rms, size=(n, n_ch))
    # Slightly coloured noise.
    if noise_rms > 0:
        kernel = np.array([0.25, 0.5, 0.25])
        for c in range(n_ch):
            noise[:, c] = np.convolve(noise[:, c], kernel, mode="same")

    if case in {"0", "1", "2", "3", "4"}:
        # Keep a noise file so the loader has to sum components, as in the real DB.
        noise_component = noise
    else:
        noise_component = None

    case_token = "" if case == "baseline" else f"_c{case}"
    stem = f"{subject}_snr{snr_db:02d}dB_l{rep}{case_token}"
    out_dir = root / subject / f"snr{snr_db:02d}dB"
    comments = [
        f"nfetus:1",
        f"nnoise:{1 if noise_component is not None else 0}",
        f"fhr:{fhr:.4f}",
        f"mhr:{mhr:.4f}",
        f"demo:1",
        f"nabd:{n_abd}",
        f"nref:{n_ref}",
    ]
    write_component(out_dir, stem + "_mecg", mecg, fs, mqrs, comments)
    write_component(out_dir, stem + "_fecg1", fecg, fs, fqrs, comments)
    if noise_component is not None:
        write_component(out_dir, stem + "_noise1", noise_component, fs, None, comments)


def make_adfecgdb_record(
    root: Path,
    name: str,
    fs: float,
    duration_s: float,
    seed: int,
) -> None:
    """Write a 5-channel MIT/WFDB record: ch0 = direct fECG, ch1-4 = abdominal (no chest lead)."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    n = int(round(duration_s * fs))
    mhr = float(rng.uniform(70, 95))
    fhr = float(rng.uniform(125, 155))
    mecg_1d, _ = synthetic_ecg(n, fs, mhr, amplitude=1.0, qrs_width_ms=50.0)
    fecg_1d, fqrs = synthetic_ecg(n, fs, fhr, amplitude=0.3, qrs_width_ms=28.0, invert=True)
    # Direct scalp channel: clean-ish fetal ECG plus a little noise, no maternal.
    direct = 1.4 * fecg_1d + rng.normal(0, 0.02, size=n)
    abd = []
    for _ in range(4):
        mg, fg = rng.uniform(0.7, 1.2), rng.uniform(0.2, 0.5)
        abd.append(mg * mecg_1d + fg * fecg_1d + rng.normal(0, 0.05, size=n))
    sig = np.stack([direct, *abd], axis=1)
    root.mkdir(parents=True, exist_ok=True)
    # Official ADFECGDB is 1 kHz; demo may use 250 or 1000.  Keep channel names obvious.
    wfdb.wrsamp(
        record_name=name,
        fs=int(round(fs)),
        units=["uV"] * 5,
        sig_name=["direct_fecg", "abd1", "abd2", "abd3", "abd4"],
        p_signal=np.clip(sig, -10, 10),
        fmt=["16"] * 5,
        adc_gain=[1000] * 5,
        baseline=[0] * 5,
        comments=["demo ADFECGDB-like record; no maternal chest lead"],
        write_dir=str(root),
    )
    wfdb.wrann(
        name,
        "qrs",
        sample=fqrs,
        symbol=["N"] * len(fqrs),
        fs=int(round(fs)),
        write_dir=str(root),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate a tiny demo dataset that mimics FECGSYNDB / ADFECGDB.")
    p.add_argument("--output", type=Path, default=Path("demo_data/fecgsyndb"))
    p.add_argument("--adfecgdb-dir", type=Path, default=None, help="Also write 2 ADFECGDB-like records here.")
    p.add_argument("--subjects", type=int, default=3)
    p.add_argument("--duration", type=float, default=16.0, help="Seconds per simulation.")
    p.add_argument("--fs", type=float, default=250.0)
    p.add_argument("--n-abdominal", type=int, default=4)
    p.add_argument("--n-ref", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--snr",
        type=str,
        default="0,6",
        help=(
            "Comma-separated fetal SNR values in dB. "
            "One value writes two simulations (cases c0 and c1) at that SNR. "
            "Two or more values write one simulation per value (c0, c1, ...). "
            "Default 0,6 matches the original smoke data."
        ),
    )
    return p.parse_args()


def parse_snr_jobs(snr: str) -> list[tuple[int, str]]:
    """Return (snr_db, case) pairs. A single SNR is repeated for cases c0 and c1."""
    parts = [p.strip() for p in snr.split(",") if p.strip()]
    if not parts:
        raise SystemExit("--snr must list at least one value, e.g. 3 or 0,6")
    try:
        values = [int(p) for p in parts]
    except ValueError as exc:
        raise SystemExit(f"--snr values must be integers (got {snr!r})") from exc
    if len(values) == 1:
        values = [values[0], values[0]]
    return [(snr_db, str(i)) for i, snr_db in enumerate(values)]


def main() -> None:
    args = parse_args()
    if args.subjects < 1:
        raise SystemExit("--subjects must be >= 1")
    jobs = parse_snr_jobs(args.snr)
    print(f"Writing demo FECGSYNDB under {args.output} (fs={args.fs:g} Hz, snr={args.snr})")
    for i in range(args.subjects):
        subject = f"sub{i+1:02d}"
        # At least two simulations per subject so a 1,1,1 subject split still has data.
        for j, (snr_db, case) in enumerate(jobs):
            make_fecgsyn_subject(
                args.output, subject, snr_db=snr_db, case=case, rep=1,
                fs=args.fs, duration_s=args.duration,
                n_abd=args.n_abdominal, n_ref=args.n_ref,
                seed=args.seed + 10 * i + j,
            )
        print(f"  wrote {subject}")
    if args.adfecgdb_dir is not None:
        print(f"Writing demo ADFECGDB-like records under {args.adfecgdb_dir}")
        make_adfecgdb_record(args.adfecgdb_dir, "r01", args.fs, args.duration, seed=args.seed + 100)
        make_adfecgdb_record(args.adfecgdb_dir, "r04", args.fs, args.duration, seed=args.seed + 101)
        print("  wrote r01 and r04 (MIT/WFDB; channel 0 = direct fECG, 1-4 = abdominal, no chest lead)")
    print("Done.")


if __name__ == "__main__":
    main()
