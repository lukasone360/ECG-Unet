#!/usr/bin/env python3
"""Evaluate a trained checkpoint on PhysioNet ADFECGDB (or a WFDB demo of the same layout).

ADFECGDB (https://physionet.org/content/adfecgdb/1.0.0/):
  - 5 labour recordings (r01, r04, r07, r08, r10), 1 kHz, 5 minutes
  - Channel 0: direct fetal scalp ECG (morphology ground truth)
  - Channels 1-4: abdominal mixtures
  - ``*.edf.qrs``: cardiologist-verified fetal R-peaks
  - There is *no maternal chest lead*.  A model trained with a chest-lead
    input will have its extra channel(s) zero-filled here; that is a
    domain shift, so prefer a no-reference checkpoint for this database.

The scalp electrode views the heart from a different angle than the
abdominal leads, so trust interval-style conclusions more than raw
sample-by-sample PCC.  Predictions are optionally polarity-aligned
before morphology scores (``--flip-polarity``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from data import adfecgdb_windows, discover_adfecgdb_records, load_adfecgdb_record
from metrics import (
    detect_peaks_from_heatmap,
    filter_border_peaks,
    match_peaks,
    qrs_scores,
    waveform_metrics,
)
from model import build_model_from_config
from utils import get_device, set_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate a fetal-ECG U-Net checkpoint on ADFECGDB.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True, help="Folder containing r01.edf (or r01.hea) etc.")
    p.add_argument("--output-dir", type=Path, default=Path("runs/adfecgdb_eval"))
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--flip-polarity", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--peak-height", type=float, default=0.3)
    p.add_argument("--qrs-tolerance-ms", type=float, default=50.0)
    p.add_argument("--refractory-ms", type=float, default=250.0)
    p.add_argument("--border-ms", type=float, default=50.0)
    p.add_argument("--plots", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def save_plot(path: Path, abd, direct, pred, heat, fs, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(abd.shape[-1]) / fs
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(t, abd[0], color="0.4", lw=0.8, label="abdominal ch 0")
    axes[0].legend(loc="upper right")
    axes[1].plot(t, direct[0], color="tab:blue", lw=0.9, label="direct scalp fECG")
    axes[1].plot(t, pred[0] if pred.ndim == 2 else pred, color="tab:red", lw=0.8, alpha=0.85, label="extracted (best ch)")
    axes[1].legend(loc="upper right")
    axes[2].plot(t, heat, color="tab:red", lw=0.8, label="R-peak heatmap")
    axes[2].set_xlabel("time (s)")
    axes[2].legend(loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config") or {}
    if "in_channels" not in cfg or "out_channels" not in cfg:
        raise SystemExit("Checkpoint is missing model config (in_channels / out_channels).")

    model = build_model_from_config(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    fs = float(cfg.get("fs", 250.0))
    window = int(cfg.get("window", 1024))
    hop = int(cfg.get("hop_eval", window))
    bandpass = (float(cfg.get("bandpass_low", 1.0)), float(cfg.get("bandpass_high", 100.0)))
    notch = float(cfg.get("notch", 50.0))
    scale_mode = "std"
    use_ref = bool(cfg.get("use_maternal_ref", False))
    in_ch = int(cfg["in_channels"])
    out_ch = int(cfg["out_channels"])

    print("NOTE: ADFECGDB has no maternal chest lead.")
    if use_ref:
        print(
            "WARNING: this checkpoint was trained WITH a maternal reference channel. "
            "Missing chest leads will be zero-filled.  For a fair ADFECGDB number, "
            "train a second model with --no-use-maternal-ref."
        )

    records = discover_adfecgdb_records(args.data_root)
    if not records:
        raise SystemExit(
            f"No ADFECGDB records found under {args.data_root}. "
            "Download from https://physionet.org/content/adfecgdb/1.0.0/ "
            "or generate a demo with: python generate_demo_data.py --adfecgdb-dir <dir>"
        )

    tol = int(round(args.qrs_tolerance_ms * 1e-3 * fs))
    border = int(round(args.border_ms * 1e-3 * fs))

    rows = []
    tot_tp = tot_fp = tot_fn = 0
    all_pcc, all_prd, all_rmse = [], [], []
    plots_done = 0

    for rec_path in records:
        rec = load_adfecgdb_record(rec_path, fs_out=fs, bandpass=bandpass, notch_hz=notch)
        n_abd = rec["abdominal"].shape[0]
        pad_ref = 0
        # If the model expects more channels than abdominal leads, pad zeros
        # (chest lead placeholder).  If it expects fewer, the window helper trims.
        if in_ch > n_abd:
            pad_ref = in_ch - n_abd
        windows = adfecgdb_windows(
            rec, window=window, hop=hop, scale_mode=scale_mode, in_channels=in_ch, pad_ref_channels=pad_ref
        )
        if not windows:
            print(f"  skip {rec['record']}: recording shorter than one window")
            continue

        tp = fp = fn = 0
        pccs, prds, rmses = [], [], []
        best_channel_votes = np.zeros(out_ch, dtype=np.int64)

        for wi, w in enumerate(windows):
            x = torch.from_numpy(w["input"]).unsqueeze(0).to(device)
            with torch.no_grad():
                pred_w, pred_h = model(x)
            pred_w = pred_w.squeeze(0).cpu().numpy() * w["scale"]  # (out_ch, T) denorm
            pred_h = pred_h.squeeze(0).squeeze(0).cpu().numpy()
            direct = w["direct_raw"]  # already unnormalised direct fECG

            # Compare each extracted abdominal channel to the single scalp lead;
            # keep the best-PCC channel (after optional polarity flip).
            channel_scores = []
            for c in range(pred_w.shape[0]):
                wm = waveform_metrics(pred_w[c], direct[0], flip_if_negative=args.flip_polarity)
                channel_scores.append(wm)
            best = int(np.argmax([s["pcc"] for s in channel_scores]))
            best_channel_votes[best] += 1
            wm = channel_scores[best]
            pccs.append(wm["pcc"])
            prds.append(wm["prd"])
            rmses.append(wm["rmse"])

            det = filter_border_peaks(
                detect_peaks_from_heatmap(pred_h, fs, args.refractory_ms, args.peak_height),
                window,
                border,
            )
            ref = filter_border_peaks(w["peaks"], window, border)
            tpi, fpi, fni = match_peaks(ref, det, tol)
            tp += tpi
            fp += fpi
            fn += fni

            if args.plots and plots_done < 8:
                # Polarity-align the plotted best channel for readability.
                pred_plot = pred_w[best] * wm["polarity"]
                save_plot(
                    args.output_dir / "plots" / f"{rec['record']}_{w['start']}.png",
                    w["input"] * w["scale"],
                    direct,
                    pred_plot[None, :],
                    pred_h,
                    fs,
                    f"{rec['record']} start={w['start']} PCC={wm['pcc']:.3f}",
                )
                plots_done += 1

        qrs = qrs_scores(tp, fp, fn)
        row = {
            "record": rec["record"],
            "n_windows": len(windows),
            "pcc": float(np.mean(pccs) if pccs else 0.0),
            "prd": float(np.mean(prds) if prds else 0.0),
            "rmse": float(np.mean(rmses) if rmses else 0.0),
            "se": qrs["se"],
            "ppv": qrs["ppv"],
            "f1": qrs["f1"],
            "tp": qrs["tp"],
            "fp": qrs["fp"],
            "fn": qrs["fn"],
            "best_channel_mode": int(np.argmax(best_channel_votes)) if best_channel_votes.sum() else 0,
        }
        rows.append(row)
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        all_pcc.extend(pccs)
        all_prd.extend(prds)
        all_rmse.extend(rmses)
        print(
            f"{row['record']:6s}  windows={row['n_windows']:3d}  "
            f"PCC {row['pcc']:.3f}  PRD {row['prd']:.1f}  RMSE {row['rmse']:.4g}  "
            f"SE {row['se']:.3f}  PPV {row['ppv']:.3f}  F1 {row['f1']:.3f}"
        )

    overall = qrs_scores(tot_tp, tot_fp, tot_fn)
    summary = {
        "n_records": len(rows),
        "pcc": float(np.mean(all_pcc) if all_pcc else 0.0),
        "prd": float(np.mean(all_prd) if all_prd else 0.0),
        "rmse": float(np.mean(all_rmse) if all_rmse else 0.0),
        **overall,
        "note": (
            "ADFECGDB has no maternal chest lead. Morphology is measured against the "
            "direct scalp electrode, which views the heart from a different angle than "
            "the abdominal sensors, so sample-wise PCC/PRD can be modest even when "
            "timing (F1) is good. Interval errors (PR, QT, ST) are more clinically "
            "meaningful than sample-wise amplitude match."
        ),
    }
    print(
        "OVERALL  "
        f"PCC {summary['pcc']:.3f}  PRD {summary['prd']:.1f}  RMSE {summary['rmse']:.4g}  "
        f"SE {summary['se']:.3f}  PPV {summary['ppv']:.3f}  F1 {summary['f1']:.3f}"
    )

    csv_path = args.output_dir / "adfecgdb_metrics.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["record"])
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "adfecgdb_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {csv_path} and {args.output_dir / 'adfecgdb_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
