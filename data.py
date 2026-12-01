"""FECGSYNDB / ADFECGDB loaders, subject-wise splits, windowing and augmentation.

FECGSYNDB layout (PhysioNet fecgsyndb 1.0.0)
--------------------------------------------
The official database does *not* store a pre-computed abdominal mixture.
Each simulation is a set of separate 34-channel WFDB records::

    subXX/snrYYdB/subXX_snrYYdB_lZ[_cW]_<component>.{dat,hea[,qrs]}

where component is ``mecg``, ``fecg1`` (and ``fecg2`` for twin case c5),
and ``noise1`` / ``noise2`` / ...  Baseline (no-event, no-noise) records
omit the ``_cW`` token and have no noise files.

Each record has 34 channels at 250 Hz, 75_000 samples (5 min), 16-bit,
gain 3000, units ``nu``:
  - channels 1-32 (indices 0-31): abdominal electrodes
  - channels 33-34 (indices 32-33): maternal chest reference leads

QRS annotations in the published PhysioNet dump are ``.qrs`` files
attached to *each component* (``..._fecg1.qrs``, ``..._mecg.qrs``).
(The FECGSYN MATLAB exporter can also write ``.fqrs1`` / ``.mqrs`` on
the mecg record; the loader accepts both.)

The abdominal mixture is reconstructed as::

    mixture = mecg + fecg1 [+ fecg2] [+ noise1 + noise2 + ...]

Input  = selected abdominal mixture channels [+ maternal reference]
Target = clean ``fecg1`` on the same abdominal channels
Peaks  = samples from ``fecg1.qrs`` (else detected on clean fecg1)
"""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from preprocess import (
    compute_scale,
    iter_window_starts,
    make_rpeak_heatmap,
    normalize_pair,
    preprocess_record,
    window_quality_ok,
)

# Official FECGSYNDB constants.
FECGSYN_FS = 250.0
FECGSYN_N_CHANNELS = 34
FECGSYN_N_ABDOMINAL = 32
FECGSYN_ABDOMINAL = list(range(32))
FECGSYN_MATERNAL_REF = [32, 33]

_STEM_RE = re.compile(
    r"^(?P<sub>sub\d+)_snr(?P<snr>\d+)dB_l(?P<rep>\d+)(?:_c(?P<case>\d+))?$",
    re.IGNORECASE,
)


@dataclass
class SimulationRef:
    """One FECGSYN simulation (one 5-minute run, all components)."""

    subject: str
    snr: str
    repetition: int
    case: str  # "baseline" or "0".."5"
    stem: str
    directory: Path
    components: dict[str, Path] = field(default_factory=dict)

    @property
    def prefix(self) -> Path:
        return self.directory / self.stem


class RecordCache:
    """LRU cache of preprocessed recordings so windows do not re-read WFDB files."""

    def __init__(self, max_size: int = 8):
        self.max_size = max_size
        self._store: OrderedDict[str, dict] = OrderedDict()

    def get(self, key: str) -> dict | None:
        if key in self._store:
            self._store.move_to_end(key)
            return self._store[key]
        return None

    def put(self, key: str, value: dict) -> None:
        if key in self._store:
            self._store.move_to_end(key)
            self._store[key] = value
            return
        self._store[key] = value
        if len(self._store) > self.max_size:
            self._store.popitem(last=False)


def _record_stem(path: Path) -> Path:
    """Absolute record path without .hea/.dat; keep .edf because that *is* the record name."""
    path = Path(path)
    if path.suffix.lower() in {".hea", ".dat"}:
        path = path.with_suffix("")
    return path.resolve() if path.parent.exists() else path


def _try_rdrecord(path: Path):
    import wfdb

    # wfdb 5.x treats pn_dir as a PhysioNet database slug, so never pass a
    # local folder as pn_dir.  Give it an absolute local record path instead.
    path = Path(path)
    if path.suffix.lower() == ".edf" or str(path).endswith(".edf"):
        # Official ADFECGDB files are EDF; wfdb.rdrecord() looks for a .hea
        # and will fail.  Use the EDF reader.  rdedfann_flag=True only
        # suppresses a warning about EDF+ text annotations; fetal QRS are
        # in the separate PhysioNet ``.qrs`` file.
        from wfdb.io.convert.edf import read_edf

        return read_edf(str(path.resolve() if path.exists() else path), rdedfann_flag=True)
    return wfdb.rdrecord(str(_record_stem(path)))


def _try_rdann(record_path: Path, extension: str):
    import wfdb

    path = Path(record_path)
    if path.suffix.lower() == ".edf" or str(path).endswith(".edf"):
        rec = str(path.resolve() if path.exists() else path)
        # Official ADFECGDB annotations live in "<record>.edf.qrs".
        return wfdb.rdann(rec, extension)
    return wfdb.rdann(str(_record_stem(path)), extension)


def read_qrs_annotations(record_path: Path, extensions: Sequence[str]) -> np.ndarray | None:
    """Try a list of WFDB annotation extensions; return sample indices or None."""
    for ext in extensions:
        try:
            ann = _try_rdann(record_path, ext)
        except Exception:
            continue
        if ann is None or getattr(ann, "sample", None) is None:
            continue
        samples = np.asarray(ann.sample, dtype=np.int64)
        if samples.size:
            return samples
        return samples
    return None


def detect_peaks_on_signal(x: np.ndarray, fs: float, refractory_ms: float = 250.0) -> np.ndarray:
    """Fallback fetal R-peak detector on a clean fetal ECG channel."""
    from scipy.signal import find_peaks

    if x.ndim == 2:
        # Use the abdominal channel with the largest RMS (strongest fetal projection).
        energy = np.sqrt(np.mean(np.square(x), axis=-1))
        sig = x[int(np.argmax(energy))]
    else:
        sig = np.asarray(x)
    sig = np.asarray(sig, dtype=np.float64)
    # Peak on a moderately high-passed copy so P/T waves are less tempting.
    distance = max(int(round(refractory_ms * 1e-3 * fs)), 1)
    height = np.percentile(np.abs(sig), 90) * 0.5
    peaks_pos, _ = find_peaks(sig, distance=distance, height=height)
    peaks_neg, _ = find_peaks(-sig, distance=distance, height=height)
    # Keep the polarity that found more (or higher) peaks.
    if peaks_neg.size > peaks_pos.size:
        peaks = peaks_neg
    else:
        peaks = peaks_pos
    return peaks.astype(np.int64)


def discover_fecgsyn_simulations(root: str | Path) -> list[SimulationRef]:
    """Find simulations by locating ``*_mecg.hea`` files under ``root``."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"FECGSYN root does not exist: {root}")

    sims: list[SimulationRef] = []
    for hea in sorted(root.rglob("*_mecg.hea")):
        stem = hea.name[: -len("_mecg.hea")]
        match = _STEM_RE.match(stem)
        if not match:
            # Still accept oddly named records if fecg1 exists beside them.
            subject = hea.parent.parent.name if hea.parent.name.startswith("snr") else "unknown"
            snr = hea.parent.name.replace("snr", "").replace("dB", "") if "snr" in hea.parent.name else "na"
            case = "unknown"
            rep = 1
        else:
            subject = match.group("sub")
            snr = match.group("snr")
            rep = int(match.group("rep"))
            case = match.group("case") if match.group("case") is not None else "baseline"

        directory = hea.parent
        components: dict[str, Path] = {}
        for path in directory.glob(stem + "_*.hea"):
            comp = path.name[len(stem) + 1 : -len(".hea")]
            components[comp] = path.with_suffix("")  # path without extension

        if "mecg" not in components or "fecg1" not in components:
            continue

        sims.append(
            SimulationRef(
                subject=subject,
                snr=str(snr).zfill(2) if str(snr).isdigit() else str(snr),
                repetition=rep,
                case=str(case),
                stem=stem,
                directory=directory,
                components=components,
            )
        )
    return sims


def _sum_components(signals: list[np.ndarray]) -> np.ndarray:
    out = np.zeros_like(signals[0], dtype=np.float64)
    for s in signals:
        if s.shape != signals[0].shape:
            raise ValueError(f"Component shape mismatch: {s.shape} vs {signals[0].shape}")
        out += s.astype(np.float64, copy=False)
    return out


def resolve_channel_indices(
    n_sig: int,
    abdominal_channels: Sequence[int] | None,
    maternal_ref_channels: Sequence[int] | None,
    use_maternal_ref: bool,
) -> tuple[list[int], list[int]]:
    """Map requested channels onto a record, including short demo recordings.

    Official 34-channel FECGSYNDB: abdominal 0-31, chest 32-33.
    Shorter layouts (demo data, Sheba exports): last channel(s) are treated
    as the maternal reference when a reference is requested.
    """
    if n_sig <= 0:
        raise ValueError("Record has no channels")

    if n_sig >= FECGSYN_N_CHANNELS:
        abd = list(abdominal_channels) if abdominal_channels else [0, 1, 2, 3]
        if use_maternal_ref:
            ref = list(maternal_ref_channels) if maternal_ref_channels else [32]
        else:
            ref = []
    else:
        if use_maternal_ref:
            if maternal_ref_channels and max(maternal_ref_channels) < n_sig:
                ref = list(maternal_ref_channels)
            else:
                n_ref = len(maternal_ref_channels) if maternal_ref_channels else 1
                n_ref = min(n_ref, max(n_sig - 1, 0))
                ref = list(range(n_sig - n_ref, n_sig)) if n_ref else []
            default_abd = [i for i in range(n_sig) if i not in ref]
            if abdominal_channels and max(abdominal_channels) < n_sig:
                abd = list(abdominal_channels)
            else:
                abd = default_abd
        else:
            ref = []
            if abdominal_channels and max(abdominal_channels) < n_sig:
                abd = list(abdominal_channels)
            else:
                abd = list(range(n_sig))

    for idx in abd + ref:
        if idx < 0 or idx >= n_sig:
            raise IndexError(f"Channel index {idx} is outside 0..{n_sig - 1}")
    if not abd:
        raise ValueError("No abdominal channels selected")
    return abd, ref


def load_fecgsyn_simulation(
    sim: SimulationRef,
    abdominal_channels: Sequence[int] | None = None,
    maternal_ref_channels: Sequence[int] | None = None,
    use_maternal_ref: bool = True,
    maternal_ref_source: Literal["mixture", "clean_mecg"] = "mixture",
    include_twin_in_mixture: bool = True,
    fs_out: float = 250.0,
    bandpass: tuple[float, float] = (1.0, 100.0),
    notch_hz: float = 50.0,
) -> dict:
    """Load one simulation, build mixture / target, preprocess, return arrays.

    Returns a dict with keys: input (C_in, T), target (C_abd, T), peaks,
    fs, subject, stem, abd_idx, ref_idx, channel_names.
    """
    mecg_rec = _try_rdrecord(sim.components["mecg"])
    fecg1_rec = _try_rdrecord(sim.components["fecg1"])
    mecg = np.asarray(mecg_rec.p_signal, dtype=np.float64).T  # (C, T)
    fecg1 = np.asarray(fecg1_rec.p_signal, dtype=np.float64).T
    if mecg.shape != fecg1.shape:
        raise ValueError(f"{sim.stem}: mecg shape {mecg.shape} != fecg1 shape {fecg1.shape}")

    parts = [mecg, fecg1]
    if include_twin_in_mixture and "fecg2" in sim.components:
        fecg2 = np.asarray(_try_rdrecord(sim.components["fecg2"]).p_signal, dtype=np.float64).T
        parts.append(fecg2)

    for name, path in sorted(sim.components.items()):
        if name.startswith("noise"):
            noise = np.asarray(_try_rdrecord(path).p_signal, dtype=np.float64).T
            parts.append(noise)

    mixture = _sum_components(parts)
    fs_in = float(mecg_rec.fs)

    abd_idx, ref_idx = resolve_channel_indices(
        mixture.shape[0],
        abdominal_channels,
        maternal_ref_channels,
        use_maternal_ref,
    )

    # Fetal QRS: official PhysioNet files use ..._fecg1.qrs.  Also try
    # the MATLAB-exporter names (.fqrs / .fqrs1 on the mecg record).
    peaks = read_qrs_annotations(sim.components["fecg1"], extensions=("qrs", "fqrs", "fqrs1"))
    if peaks is None:
        peaks = read_qrs_annotations(sim.components["mecg"], extensions=("fqrs1", "fqrs", "qrs"))
    if peaks is None:
        peaks = detect_peaks_on_signal(fecg1[abd_idx], fs=fs_in)

    # Preprocess mixture and clean fecg1 with the same filters.
    mix_f, peaks_f, fs = preprocess_record(mixture, fs_in, fs_out, bandpass, notch_hz, peaks)
    fecg_f, _, _ = preprocess_record(fecg1, fs_in, fs_out, bandpass, notch_hz, None)

    abd_mix = mix_f[abd_idx]
    target = fecg_f[abd_idx]
    if use_maternal_ref and ref_idx:
        if maternal_ref_source == "clean_mecg":
            mecg_f, _, _ = preprocess_record(mecg, fs_in, fs_out, bandpass, notch_hz, None)
            ref = mecg_f[ref_idx]
        else:
            ref = mix_f[ref_idx]
        inputs = np.concatenate([abd_mix, ref], axis=0)
    else:
        inputs = abd_mix

    return {
        "input": np.asarray(inputs, dtype=np.float32),
        "target": np.asarray(target, dtype=np.float32),
        "peaks": np.asarray(peaks_f, dtype=np.int64),
        "fs": fs,
        "subject": sim.subject,
        "stem": sim.stem,
        "case": sim.case,
        "snr": sim.snr,
        "abd_idx": abd_idx,
        "ref_idx": ref_idx,
        "n_sig_original": int(mixture.shape[0]),
    }


class WindowAugment:
    """On-the-fly training augmentations applied *after* windowing, *before* normalisation.

    Time shifts are applied to input, target and heatmap together.  Noise,
    baseline wander and channel dropout are applied to the input only, so
    the network has to denoise.  A global amplitude scale is applied to
    both input and target (and later cancelled by the shared input scale,
    except for the extra per-channel gain, which changes channel balance).
    """

    def __init__(
        self,
        fs: float,
        n_abdominal: int,
        amp_scale: tuple[float, float] = (0.8, 1.2),
        channel_gain: tuple[float, float] = (0.85, 1.15),
        baseline_amp: float = 0.15,
        baseline_hz: tuple[float, float] = (0.05, 0.5),
        noise_std: tuple[float, float] = (0.0, 0.05),
        emg_std: tuple[float, float] = (0.0, 0.04),
        shift_ms: float = 40.0,
        dropout_prob: float = 0.2,
        max_dropout_channels: int = 1,
    ):
        self.fs = fs
        self.n_abdominal = n_abdominal
        self.amp_scale = amp_scale
        self.channel_gain = channel_gain
        self.baseline_amp = baseline_amp
        self.baseline_hz = baseline_hz
        self.noise_std = noise_std
        self.emg_std = emg_std
        self.shift_ms = shift_ms
        self.dropout_prob = dropout_prob
        self.max_dropout_channels = max_dropout_channels

    def __call__(
        self, x: np.ndarray, y: np.ndarray, heat: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = x.copy()
        y = y.copy()
        heat = heat.copy()
        t = x.shape[-1]
        time = np.arange(t, dtype=np.float32) / float(self.fs)

        # Global amplitude (input + target).
        g = np.random.uniform(*self.amp_scale)
        x *= g
        y *= g

        # Mild per-channel gain on the input only.
        gains = np.random.uniform(*self.channel_gain, size=(x.shape[0], 1)).astype(np.float32)
        x *= gains

        # Baseline wander: one or two slow sinusoids, input only.
        if self.baseline_amp > 0:
            n_sines = 1 if np.random.rand() < 0.6 else 2
            wander = np.zeros(t, dtype=np.float32)
            rms = float(np.sqrt(np.mean(np.square(x))) + 1e-8)
            for _ in range(n_sines):
                freq = np.random.uniform(*self.baseline_hz)
                phase = np.random.uniform(0, 2 * np.pi)
                wander += np.sin(2 * np.pi * freq * time + phase)
            x = x + (self.baseline_amp * rms * wander)[None, :] / n_sines

        # White Gaussian noise, input only.
        nstd = np.random.uniform(*self.noise_std)
        if nstd > 0:
            rms = float(np.sqrt(np.mean(np.square(x))) + 1e-8)
            x = x + np.random.randn(*x.shape).astype(np.float32) * (nstd * rms)

        # EMG-like band-limited noise (roughly 20 Hz to almost Nyquist).
        estd = np.random.uniform(*self.emg_std)
        if estd > 0:
            rms = float(np.sqrt(np.mean(np.square(x))) + 1e-8)
            raw = np.random.randn(*x.shape).astype(np.float32)
            # Cheap one-pole high-pass via first difference, then scale.
            emg = np.diff(raw, axis=-1, prepend=raw[..., :1])
            emg = emg / (np.std(emg) + 1e-8)
            x = x + emg * (estd * rms)

        # Small circular time shift, applied consistently.
        max_shift = int(round(self.shift_ms * 1e-3 * self.fs))
        if max_shift > 0:
            sh = int(np.random.randint(-max_shift, max_shift + 1))
            if sh != 0:
                x = np.roll(x, sh, axis=-1)
                y = np.roll(y, sh, axis=-1)
                heat = np.roll(heat, sh, axis=-1)

        # Drop one or more abdominal input channels (never drop all of them).
        if self.dropout_prob > 0 and np.random.rand() < self.dropout_prob:
            n_drop = int(np.random.randint(1, self.max_dropout_channels + 1))
            n_drop = min(n_drop, max(self.n_abdominal - 1, 0))
            if n_drop > 0:
                idx = np.random.choice(self.n_abdominal, size=n_drop, replace=False)
                x[idx] = 0.0

        return x.astype(np.float32), y.astype(np.float32), heat.astype(np.float32)


def split_subjects(
    subjects: Sequence[str],
    split: tuple,
    seed: int,
) -> dict[str, list[str]]:
    """Split unique subject IDs.  Never split by window or by record."""
    rng = np.random.default_rng(seed)
    subs = sorted(set(subjects))
    rng.shuffle(subs)
    n = len(subs)
    if n == 0:
        return {"train": [], "val": [], "test": []}

    if all(isinstance(v, int) or (isinstance(v, float) and float(v).is_integer()) for v in split) and sum(split) >= 1:
        n_train, n_val, n_test = (int(v) for v in split)
        if n_train + n_val + n_test != n:
            # If the user passed official FECGSYN counts (e.g. 7,1,2) but
            # this folder has fewer subjects, fall back to fractions.
            if n_train + n_val + n_test > n:
                frac = (n_train, n_val, n_test)
                total = sum(frac) or 1
                n_train = int(round(n * frac[0] / total))
                n_val = int(round(n * frac[1] / total))
                n_test = n - n_train - n_val
                # Keep at least one val subject when possible.
                if n >= 3 and (n_train == 0 or n_val == 0 or n_test == 0):
                    n_train, n_val, n_test = n - 2, 1, 1
                elif n == 2:
                    n_train, n_val, n_test = 1, 1, 0
                elif n == 1:
                    n_train, n_val, n_test = 1, 0, 0
            else:
                # Fewer requested than available: leftover goes to train.
                leftover = n - (n_train + n_val + n_test)
                n_train += leftover
    else:
        f_train, f_val, f_test = (float(v) for v in split)
        n_train = int(round(n * f_train))
        n_val = int(round(n * f_val))
        n_test = n - n_train - n_val
        if n >= 3 and min(n_train, n_val, n_test) == 0:
            n_train, n_val, n_test = n - 2, 1, 1

    n_train = max(n_train, 0)
    n_val = max(n_val, 0)
    n_test = max(n - n_train - n_val, 0)
    return {
        "train": subs[:n_train],
        "val": subs[n_train : n_train + n_val],
        "test": subs[n_train + n_val :],
    }


@dataclass
class WindowIndex:
    sim_key: str
    subject: str
    start: int
    stem: str


class FECGSYNWindowDataset(Dataset):
    """Window-level dataset.  Subject membership is fixed at construction time."""

    def __init__(
        self,
        simulations: Sequence[SimulationRef],
        split_name: str,
        fs: float = 250.0,
        window: int = 1024,
        hop: int = 512,
        bandpass: tuple[float, float] = (1.0, 100.0),
        notch_hz: float = 50.0,
        abdominal_channels: Sequence[int] | None = None,
        maternal_ref_channels: Sequence[int] | None = None,
        use_maternal_ref: bool = True,
        maternal_ref_source: Literal["mixture", "clean_mecg"] = "mixture",
        include_twin_in_mixture: bool = True,
        heatmap_sigma_ms: float = 12.5,
        scale_mode: str = "std",
        drop_bad_windows: bool = True,
        augment: WindowAugment | None = None,
        cache_size: int = 8,
        max_records: int | None = None,
        max_windows_per_record: int | None = None,
    ):
        super().__init__()
        self.split_name = split_name
        self.fs = fs
        self.window = window
        self.hop = hop
        self.bandpass = bandpass
        self.notch_hz = notch_hz
        self.abdominal_channels = list(abdominal_channels) if abdominal_channels else None
        self.maternal_ref_channels = list(maternal_ref_channels) if maternal_ref_channels else None
        self.use_maternal_ref = use_maternal_ref
        self.maternal_ref_source = maternal_ref_source
        self.include_twin_in_mixture = include_twin_in_mixture
        self.heatmap_sigma_ms = heatmap_sigma_ms
        self.scale_mode = scale_mode
        self.drop_bad_windows = drop_bad_windows
        self.augment = augment
        self.cache = RecordCache(max_size=cache_size)

        sims = list(simulations)
        if max_records is not None:
            sims = sims[: max_records]
        self.simulations = {self._key(s): s for s in sims}

        # Probe the first record so we know tensor channel counts up front.
        if not sims:
            raise ValueError(f"No simulations available for split '{split_name}'")
        probe = self._load(sims[0])
        self.n_input = int(probe["input"].shape[0])
        self.n_output = int(probe["target"].shape[0])
        self.n_abdominal = self.n_output

        self.index: list[WindowIndex] = []
        for sim in sims:
            rec = self._load(sim)
            n = rec["input"].shape[-1]
            starts = iter_window_starts(n, window, hop)
            if max_windows_per_record is not None:
                starts = starts[: max_windows_per_record]
            for start in starts:
                sl = slice(start, start + window)
                if self.drop_bad_windows and not window_quality_ok(rec["input"][:, sl]):
                    continue
                self.index.append(
                    WindowIndex(sim_key=self._key(sim), subject=sim.subject, start=start, stem=sim.stem)
                )
        if not self.index:
            raise ValueError(
                f"Split '{split_name}' produced zero windows. "
                "Check window length, hop, quality filters and data root."
            )

    @staticmethod
    def _key(sim: SimulationRef) -> str:
        return str(sim.prefix)

    def _load(self, sim: SimulationRef) -> dict:
        key = self._key(sim)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        rec = load_fecgsyn_simulation(
            sim,
            abdominal_channels=self.abdominal_channels,
            maternal_ref_channels=self.maternal_ref_channels,
            use_maternal_ref=self.use_maternal_ref,
            maternal_ref_source=self.maternal_ref_source,
            include_twin_in_mixture=self.include_twin_in_mixture,
            fs_out=self.fs,
            bandpass=self.bandpass,
            notch_hz=self.notch_hz,
        )
        if rec["input"].shape[0] != getattr(self, "n_input", rec["input"].shape[0]):
            raise ValueError(
                f"{sim.stem}: expected {self.n_input} input channels, got {rec['input'].shape[0]}"
            )
        self.cache.put(key, rec)
        return rec

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        item = self.index[i]
        rec = self._load(self.simulations[item.sim_key])
        sl = slice(item.start, item.start + self.window)
        x = rec["input"][:, sl]
        y = rec["target"][:, sl]
        local_peaks = rec["peaks"] - item.start
        local_peaks = local_peaks[(local_peaks >= 0) & (local_peaks < self.window)]
        heat = make_rpeak_heatmap(self.window, local_peaks, rec["fs"], self.heatmap_sigma_ms)

        if self.augment is not None:
            x, y, heat = self.augment(x, y, heat)

        x, y, scale = normalize_pair(x, y, mode=self.scale_mode)

        return {
            "input": torch.from_numpy(np.ascontiguousarray(x)),
            "target": torch.from_numpy(np.ascontiguousarray(y)),
            "heatmap": torch.from_numpy(np.ascontiguousarray(heat)).unsqueeze(0),
            "scale": torch.tensor(scale, dtype=torch.float32),
            "subject": item.subject,
            "stem": item.stem,
            "start": item.start,
        }


def filter_simulations(
    sims: Sequence[SimulationRef],
    subjects: Sequence[str] | None = None,
    snrs: Sequence[str] | None = None,
    cases: Sequence[str] | None = None,
    skip_twins: bool = False,
    skip_baseline: bool = False,
) -> list[SimulationRef]:
    out = []
    subject_set = set(subjects) if subjects is not None else None
    snr_set = {str(s).zfill(2) if str(s).isdigit() else str(s) for s in snrs} if snrs is not None else None
    case_set = {str(c) for c in cases} if cases is not None else None
    for sim in sims:
        if subject_set is not None and sim.subject not in subject_set:
            continue
        if snr_set is not None and sim.snr not in snr_set:
            continue
        if case_set is not None and sim.case not in case_set:
            continue
        if skip_twins and sim.case == "5":
            continue
        if skip_baseline and sim.case == "baseline":
            continue
        out.append(sim)
    return out


# ---------------------------------------------------------------------------
# ADFECGDB
# ---------------------------------------------------------------------------

ADFECGDB_RECORDS = ("r01", "r04", "r07", "r08", "r10")


def discover_adfecgdb_records(root: str | Path) -> list[Path]:
    """Return record paths for official EDF files or MIT/WFDB demo files."""
    root = Path(root)
    found: list[Path] = []
    # Official PhysioNet dump: r01.edf + r01.edf.qrs
    for rec in ADFECGDB_RECORDS:
        edf = root / f"{rec}.edf"
        if edf.exists():
            found.append(edf)
            continue
        # Alternative: r01.dat / r01.hea (demo data, or a WFDB conversion)
        hea = root / f"{rec}.hea"
        if hea.exists():
            found.append(hea.with_suffix(""))
            continue
        # Recursively search
        matches = list(root.rglob(f"{rec}.edf")) + list(root.rglob(f"{rec}.hea"))
        if matches:
            p = matches[0]
            found.append(p if p.suffix.lower() == ".edf" else p.with_suffix(""))
    if found:
        return found
    # Fallback: any r*.edf or r*.hea
    extras = sorted(root.rglob("r*.edf")) + sorted(root.rglob("r*.hea"))
    seen = set()
    out = []
    for p in extras:
        key = p.stem
        if key in seen:
            continue
        seen.add(key)
        out.append(p if p.suffix.lower() == ".edf" else p.with_suffix(""))
    return out


def load_adfecgdb_record(
    record_path: Path,
    fs_out: float = 250.0,
    bandpass: tuple[float, float] = (1.0, 100.0),
    notch_hz: float = 50.0,
) -> dict:
    """Load one ADFECGDB recording.

    Official layout (PhysioNet adfecgdb 1.0.0): EDF files sampled at 1 kHz.
    Channel 0 is the direct (scalp) fetal ECG; channels 1-4 are abdominal.
    There is *no* maternal chest lead.  Cardiologist-verified fetal R-peaks
    are in ``<record>.edf.qrs`` (annotation extension ``qrs``).
    """
    record_path = Path(record_path)
    rec = _try_rdrecord(record_path)
    sig = np.asarray(rec.p_signal, dtype=np.float64).T  # (C, T)
    fs_in = float(rec.fs)
    names = list(getattr(rec, "sig_name", []) or [])

    # Heuristic: if a channel is clearly labelled "direct" / "fecg", use it.
    direct_idx = 0
    abd_idx = list(range(1, sig.shape[0])) if sig.shape[0] > 1 else []
    for i, name in enumerate(names):
        low = str(name).lower()
        if "direct" in low or low in {"fecg", "feecg", "scalp"}:
            direct_idx = i
    if names:
        abd_idx = [i for i in range(sig.shape[0]) if i != direct_idx]

    if sig.shape[0] >= 5 and not names:
        # Documented default: ch0 direct, ch1-4 abdominal.
        direct_idx, abd_idx = 0, [1, 2, 3, 4]

    peaks = None
    # Official: rdann("r01.edf", "qrs") because the file is r01.edf.qrs.
    # Demo MIT: rdann("r01", "qrs").
    ann_tries: list[tuple[Path, str]] = []
    if record_path.suffix.lower() == ".edf":
        ann_tries.append((record_path, "qrs"))
        ann_tries.append((Path(str(record_path) + ".edf"), "qrs"))  # unlikely
    else:
        # record_path may be stem (no suffix) or .hea
        stem = record_path.with_suffix("") if record_path.suffix else record_path
        ann_tries.append((stem, "qrs"))
        edf = stem.with_suffix(".edf")
        if edf.exists():
            ann_tries.append((edf, "qrs"))

    for path, ext in ann_tries:
        peaks = read_qrs_annotations(path, extensions=(ext,))
        if peaks is not None:
            break
    if peaks is None:
        peaks = detect_peaks_on_signal(sig[direct_idx], fs=fs_in)

    # Preprocess abdominal and direct with the same filters.
    all_f, peaks_f, fs = preprocess_record(sig, fs_in, fs_out, bandpass, notch_hz, peaks)
    abdominal = all_f[abd_idx]
    direct = all_f[[direct_idx]]

    rec_name = record_path.name
    if rec_name.endswith(".edf"):
        rec_name = rec_name[:-4]
    elif rec_name.endswith(".hea"):
        rec_name = rec_name[:-4]

    return {
        "abdominal": np.asarray(abdominal, dtype=np.float32),
        "direct": np.asarray(direct, dtype=np.float32),
        "peaks": np.asarray(peaks_f, dtype=np.int64),
        "fs": fs,
        "fs_in": fs_in,
        "record": rec_name,
        "sig_name": names,
        "direct_idx": direct_idx,
        "abd_idx": abd_idx,
        "n_sig_original": int(sig.shape[0]),
        "has_chest_lead": False,
    }


def adfecgdb_windows(
    rec: dict,
    window: int,
    hop: int,
    scale_mode: str = "std",
    in_channels: int | None = None,
    pad_ref_channels: int = 0,
) -> list[dict]:
    """Cut an ADFECGDB record into evaluation windows.

    If the model was trained with a maternal chest lead, ``pad_ref_channels``
    extra zero channels are appended and should be treated as a last resort
    (ADFECGDB has no chest lead).
    """
    x = rec["abdominal"]
    if pad_ref_channels > 0:
        zeros = np.zeros((pad_ref_channels, x.shape[-1]), dtype=np.float32)
        x = np.concatenate([x, zeros], axis=0)
    if in_channels is not None:
        if x.shape[0] > in_channels:
            x = x[:in_channels]
        elif x.shape[0] < in_channels:
            pad = np.zeros((in_channels - x.shape[0], x.shape[-1]), dtype=np.float32)
            x = np.concatenate([x, pad], axis=0)

    y = rec["direct"]
    peaks = rec["peaks"]
    out = []
    for start in iter_window_starts(x.shape[-1], window, hop):
        sl = slice(start, start + window)
        xw, yw = x[:, sl], y[:, sl]
        scale = compute_scale(xw, mode=scale_mode)
        local_peaks = peaks - start
        local_peaks = local_peaks[(local_peaks >= 0) & (local_peaks < window)]
        out.append(
            {
                "input": (xw / scale).astype(np.float32),
                "direct": (yw / scale).astype(np.float32),
                "direct_raw": yw.astype(np.float32),
                "scale": float(scale),
                "peaks": local_peaks.astype(np.int64),
                "start": start,
                "record": rec["record"],
            }
        )
    return out
