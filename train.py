#!/usr/bin/env python3
"""Train a multichannel 1D U-Net for fetal ECG waveform extraction on FECGSYNDB."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import (
    FECGSYNWindowDataset,
    WindowAugment,
    discover_fecgsyn_simulations,
    filter_simulations,
    split_subjects,
)
from losses import CombinedFECGLoss, LossWeights
from metrics import (
    detect_peaks_from_heatmap,
    filter_border_peaks,
    match_peaks,
    qrs_scores,
    waveform_metrics,
)
from model import UNet1D
from utils import count_parameters, get_device, move_to_device, parse_int_list, parse_split, parse_str_list, set_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a 1D U-Net to extract fetal ECG waveforms from FECGSYN synthetic mixtures.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-root", type=Path, required=True, help="Root of FECGSYNDB (folder that contains sub01/...)")
    p.add_argument("--output-dir", type=Path, default=Path("runs/fecg_unet"))
    p.add_argument("--fs", type=float, default=250.0, help="Target sampling rate (Hz). FECGSYN is already 250 Hz.")
    p.add_argument("--bandpass-low", type=float, default=1.0)
    p.add_argument("--bandpass-high", type=float, default=100.0, help="Clipped automatically if it exceeds Nyquist.")
    p.add_argument("--notch", type=float, default=50.0, help="Mains notch frequency in Hz. Set 0 to disable.")
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--hop-train", type=int, default=512, help="Training hop (overlap). 512 = 50%% overlap at 1024.")
    p.add_argument("--hop-eval", type=int, default=1024, help="Validation/test hop (non-overlapping by default).")
    p.add_argument(
        "--abdominal-channels",
        type=str,
        default="0,1,2,3",
        help="Abdominal channel indices on 34-ch FECGSYN (0-31). 'auto' uses layout defaults.",
    )
    p.add_argument(
        "--use-maternal-ref",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append a maternal chest lead to the network input (recommended when you have one).",
    )
    p.add_argument(
        "--maternal-ref-channels",
        type=str,
        default="32",
        help="Chest-lead indices on 34-ch FECGSYN (32 and/or 33). Ignored on short demo layouts.",
    )
    p.add_argument(
        "--maternal-ref-source",
        choices=["mixture", "clean_mecg"],
        default="mixture",
        help="mixture = realistic chest lead (MECG+FECG+noise); clean_mecg = oracle maternal ECG.",
    )
    p.add_argument("--skip-twins", action="store_true", help="Drop FECGSYN case c5 (twin pregnancy).")
    p.add_argument("--snr", type=str, default="all", help="Comma-separated SNR values to include, e.g. 00,03,06.")
    p.add_argument("--cases", type=str, default="all", help="Comma-separated case ids, e.g. baseline,0,1,2,3,4.")
    p.add_argument("--split", type=parse_split, default=(7, 1, 2), help="Subject split: train,val,test counts or fractions.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--amp", action="store_true", help="Mixed precision (CUDA only).")
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--kernel-size", type=int, default=3)
    # Losses
    p.add_argument("--w-l1", type=float, default=1.0)
    p.add_argument("--w-mse", type=float, default=1.0)
    p.add_argument("--w-grad", type=float, default=0.5)
    p.add_argument("--w-stft", type=float, default=0.1)
    p.add_argument("--w-peak", type=float, default=1.0)
    p.add_argument("--w-dice", type=float, default=0.5)
    p.add_argument("--peak-loss", choices=["focal", "bce"], default="focal")
    p.add_argument("--overlap-loss", choices=["dice", "soft_f1", "none"], default="dice")
    p.add_argument("--heatmap-sigma-ms", type=float, default=12.5)
    p.add_argument("--peak-height", type=float, default=0.3, help="find_peaks height threshold on the heatmap.")
    p.add_argument("--qrs-tolerance-ms", type=float, default=50.0)
    p.add_argument("--refractory-ms", type=float, default=250.0)
    p.add_argument("--border-ms", type=float, default=50.0, help="Ignore peaks this close to a window edge.")
    p.add_argument("--best-metric", choices=["f1", "pcc", "combined"], default="f1")
    p.add_argument("--plots", action="store_true", help="Save a few validation plots each epoch.")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--cache-size", type=int, default=8)
    p.add_argument("--max-records", type=int, default=None, help="Debug: cap simulations after subject split.")
    p.add_argument("--max-windows-per-record", type=int, default=None, help="Debug: cap windows per recording.")
    p.add_argument("--include-twin-in-mixture", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", type=Path, default=None, help="Optional checkpoint to resume from.")
    return p.parse_args(argv)


def build_loaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader | None, DataLoader | None, dict]:
    sims = discover_fecgsyn_simulations(args.data_root)
    if not sims:
        raise SystemExit(
            f"No FECGSYN simulations found under {args.data_root}. "
            "Expected *_mecg.hea files, e.g. sub01/snr00dB/sub01_snr00dB_l1_c0_mecg.hea"
        )
    sims = filter_simulations(
        sims,
        snrs=parse_str_list(args.snr),
        cases=parse_str_list(args.cases),
        skip_twins=args.skip_twins,
    )
    if not sims:
        raise SystemExit("No simulations left after SNR/case filters.")

    subjects = sorted({s.subject for s in sims})
    groups = split_subjects(subjects, args.split, args.seed)
    print("Subject split:")
    for name, subs in groups.items():
        print(f"  {name:5s}: {', '.join(subs) if subs else '(empty)'}")

    abd = parse_int_list(args.abdominal_channels)
    ref = parse_int_list(args.maternal_ref_channels)

    def make_ds(split_name: str, hop: int, augment: WindowAugment | None) -> FECGSYNWindowDataset | None:
        subset = [s for s in sims if s.subject in groups[split_name]]
        if not subset:
            return None
        # Keep subject order stable; cap records across the split if requested.
        subset = sorted(subset, key=lambda s: (s.subject, s.snr, s.case, s.repetition, s.stem))
        return FECGSYNWindowDataset(
            subset,
            split_name=split_name,
            fs=args.fs,
            window=args.window,
            hop=hop,
            bandpass=(args.bandpass_low, args.bandpass_high),
            notch_hz=args.notch,
            abdominal_channels=abd,
            maternal_ref_channels=ref,
            use_maternal_ref=args.use_maternal_ref,
            maternal_ref_source=args.maternal_ref_source,
            include_twin_in_mixture=args.include_twin_in_mixture,
            heatmap_sigma_ms=args.heatmap_sigma_ms,
            augment=augment,
            cache_size=args.cache_size,
            max_records=args.max_records,
            max_windows_per_record=args.max_windows_per_record,
        )

    n_abd_guess = len(abd) if abd else 4
    augment = None if args.no_augment else WindowAugment(fs=args.fs, n_abdominal=n_abd_guess)
    train_ds = make_ds("train", args.hop_train, augment)
    if train_ds is None:
        raise SystemExit("Training split is empty. Adjust --split or add more subjects.")
    # Rebuild augment with the actual abdominal count from the probed record.
    if augment is not None:
        train_ds.augment.n_abdominal = train_ds.n_abdominal

    val_ds = make_ds("val", args.hop_eval, None)
    test_ds = make_ds("test", args.hop_eval, None)

    def loader(ds: FECGSYNWindowDataset | None, shuffle: bool) -> DataLoader | None:
        if ds is None:
            return None
        return DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.num_workers,
            pin_memory=args.device != "cpu",
            drop_last=False,
        )

    meta = {
        "n_input": train_ds.n_input,
        "n_output": train_ds.n_output,
        "subjects": groups,
        "n_train_windows": len(train_ds),
        "n_val_windows": len(val_ds) if val_ds else 0,
        "n_test_windows": len(test_ds) if test_ds else 0,
        "n_simulations": len(sims),
    }
    print(
        f"Windows: train={meta['n_train_windows']}  val={meta['n_val_windows']}  "
        f"test={meta['n_test_windows']}  |  in_ch={meta['n_input']}  out_ch={meta['n_output']}"
    )
    return loader(train_ds, True), loader(val_ds, False), loader(test_ds, False), meta


def save_example_plot(
    path: Path,
    mixture: np.ndarray,
    target: np.ndarray,
    pred: np.ndarray,
    heat_t: np.ndarray,
    heat_p: np.ndarray,
    fs: float,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(mixture.shape[-1]) / fs
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(t, mixture[0], color="0.4", lw=0.8, label="abdominal mixture (ch 0)")
    axes[0].set_ylabel("input")
    axes[0].legend(loc="upper right")
    axes[1].plot(t, target[0], color="tab:blue", lw=0.9, label="clean fECG target")
    axes[1].plot(t, pred[0], color="tab:red", lw=0.8, alpha=0.85, label="U-Net waveform")
    axes[1].set_ylabel("fECG")
    axes[1].legend(loc="upper right")
    axes[2].plot(t, heat_t, color="tab:blue", lw=0.9, label="target heatmap")
    axes[2].plot(t, heat_p, color="tab:red", lw=0.8, alpha=0.85, label="predicted heatmap")
    axes[2].set_ylabel("R-peak")
    axes[2].set_xlabel("time (s)")
    axes[2].legend(loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: CombinedFECGLoss,
    device: torch.device,
    args: argparse.Namespace,
    scaler_enabled: bool,
    plot_dir: Path | None = None,
    max_plots: int = 4,
) -> dict[str, float]:
    model.eval()
    losses = []
    pccs, prds, rmses = [], [], []
    tp = fp = fn = 0
    plots_done = 0
    tol = int(round(args.qrs_tolerance_ms * 1e-3 * args.fs))
    border = int(round(args.border_ms * 1e-3 * args.fs))

    for batch in loader:
        batch = move_to_device(batch, device)
        with torch.amp.autocast("cuda", enabled=scaler_enabled):
            pred_w, pred_h = model(batch["input"])
            loss, _ = criterion(pred_w, batch["target"], pred_h, batch["heatmap"])
        losses.append(float(loss.detach().cpu()))

        pred_w_np = pred_w.detach().cpu().numpy()
        tgt_np = batch["target"].detach().cpu().numpy()
        pred_h_np = pred_h.detach().cpu().numpy()
        tgt_h_np = batch["heatmap"].detach().cpu().numpy()
        scales = batch["scale"].detach().cpu().numpy()

        for i in range(pred_w_np.shape[0]):
            # Morphology in denormalised units (scale cancels for PCC/PRD).
            pw = pred_w_np[i] * scales[i]
            tw = tgt_np[i] * scales[i]
            wm = waveform_metrics(pw, tw, flip_if_negative=False)
            pccs.append(wm["pcc"])
            prds.append(wm["prd"])
            rmses.append(wm["rmse"])

            det = detect_peaks_from_heatmap(
                pred_h_np[i, 0],
                fs=args.fs,
                refractory_ms=args.refractory_ms,
                height=args.peak_height,
            )
            ref = detect_peaks_from_heatmap(
                tgt_h_np[i, 0],
                fs=args.fs,
                refractory_ms=args.refractory_ms,
                height=0.5,
                prominence=None,
            )
            # Prefer the original annotation peaks encoded in the heatmap:
            # recover them as local maxima of the *target* heatmap, then match.
            det = filter_border_peaks(det, args.window, border)
            ref = filter_border_peaks(ref, args.window, border)
            tpi, fpi, fni = match_peaks(ref, det, tol)
            tp += tpi
            fp += fpi
            fn += fni

            if plot_dir is not None and plots_done < max_plots:
                mix = batch["input"][i].detach().cpu().numpy()
                title = f"{batch['stem'][i]} @ {int(batch['start'][i])}  PCC={wm['pcc']:.3f}"
                save_example_plot(
                    plot_dir / f"{plots_done:02d}_{batch['stem'][i]}_{int(batch['start'][i])}.png",
                    mix,
                    tw,
                    pw,
                    tgt_h_np[i, 0],
                    pred_h_np[i, 0],
                    args.fs,
                    title,
                )
                plots_done += 1

    qrs = qrs_scores(tp, fp, fn)
    metrics = {
        "loss": float(np.mean(losses) if losses else 0.0),
        "pcc": float(np.mean(pccs) if pccs else 0.0),
        "prd": float(np.mean(prds) if prds else 0.0),
        "rmse": float(np.mean(rmses) if rmses else 0.0),
        "se": qrs["se"],
        "ppv": qrs["ppv"],
        "f1": qrs["f1"],
        "tp": qrs["tp"],
        "fp": qrs["fp"],
        "fn": qrs["fn"],
    }
    return metrics


def combined_score(m: dict[str, float]) -> float:
    # Bound PRD contribution so a single blow-up does not dominate.
    prd_term = 1.0 / (1.0 + max(m["prd"], 0.0) / 100.0)
    pcc_term = 0.5 * (m["pcc"] + 1.0)
    return 0.6 * m["f1"] + 0.25 * pcc_term + 0.15 * prd_term


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: CombinedFECGLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
) -> dict[str, float]:
    model.train()
    acc: dict[str, list[float]] = {}
    use_amp = scaler is not None
    for batch in loader:
        batch = move_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            pred_w, pred_h = model(batch["input"])
            loss, parts = criterion(pred_w, batch["target"], pred_h, batch["heatmap"])
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        for k, v in parts.items():
            acc.setdefault(k, []).append(float(v.detach().cpu()))
    return {k: float(np.mean(vs)) for k, vs in acc.items()}


def append_csv(path: Path, row: dict, fieldnames: list[str]) -> None:
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, meta = build_loaders(args)
    model = UNet1D(
        in_channels=meta["n_input"],
        out_channels=meta["n_output"],
        base_channels=args.base_channels,
        depth=args.depth,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
    ).to(device)
    print(f"Device: {device}  |  params: {count_parameters(model):,}  |  AMP: {use_amp}")

    criterion = CombinedFECGLoss(
        LossWeights(
            l1=args.w_l1,
            mse=args.w_mse,
            grad=args.w_grad,
            stft=args.w_stft,
            peak=args.w_peak,
            dice=args.w_dice,
            peak_kind=args.peak_loss,
            overlap_kind=args.overlap_loss,
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = {
        **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "in_channels": meta["n_input"],
        "out_channels": meta["n_output"],
        "subjects": meta["subjects"],
        "n_train_windows": meta["n_train_windows"],
        "n_val_windows": meta["n_val_windows"],
        "n_test_windows": meta["n_test_windows"],
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))

    start_epoch = 1
    best_score = -1e9
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", best_score))
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    log_fields = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_pcc",
        "val_prd",
        "val_rmse",
        "val_se",
        "val_ppv",
        "val_f1",
        "val_score",
        "lr",
        "seconds",
    ]
    log_path = args.output_dir / "metrics.csv"

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_stats = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler if use_amp else None)
        plot_dir = args.output_dir / "plots" / f"epoch_{epoch:03d}" if args.plots else None
        if val_loader is not None:
            val_stats = evaluate(model, val_loader, criterion, device, args, use_amp, plot_dir=plot_dir)
        else:
            val_stats = {"loss": train_stats.get("total", 0.0), "pcc": 0.0, "prd": 0.0, "rmse": 0.0, "se": 0.0, "ppv": 0.0, "f1": 0.0}
        if args.best_metric == "f1":
            score = val_stats["f1"]
        elif args.best_metric == "pcc":
            score = val_stats["pcc"]
        else:
            score = combined_score(val_stats)
        scheduler.step(score)
        dt = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        print(
            f"epoch {epoch:03d}/{args.epochs}  "
            f"train {train_stats.get('total', 0):.4f}  "
            f"val loss {val_stats['loss']:.4f}  PCC {val_stats['pcc']:.3f}  "
            f"PRD {val_stats['prd']:.1f}  RMSE {val_stats['rmse']:.4g}  "
            f"SE {val_stats['se']:.3f}  PPV {val_stats['ppv']:.3f}  F1 {val_stats['f1']:.3f}  "
            f"score {score:.3f}  lr {lr:.2e}  {dt:.1f}s"
        )
        append_csv(
            log_path,
            {
                "epoch": epoch,
                "train_loss": train_stats.get("total", 0.0),
                "val_loss": val_stats["loss"],
                "val_pcc": val_stats["pcc"],
                "val_prd": val_stats["prd"],
                "val_rmse": val_stats["rmse"],
                "val_se": val_stats["se"],
                "val_ppv": val_stats["ppv"],
                "val_f1": val_stats["f1"],
                "val_score": score,
                "lr": lr,
                "seconds": dt,
            },
            log_fields,
        )

        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_score": max(best_score, score),
            "val_metrics": val_stats,
            "config": config,
        }
        torch.save(ckpt, args.output_dir / "last.pt")
        if score >= best_score:
            best_score = score
            torch.save(ckpt, args.output_dir / "best.pt")
            print(f"  saved best checkpoint (score={best_score:.3f}) -> {args.output_dir / 'best.pt'}")

    if test_loader is not None:
        # Evaluate the best checkpoint when it exists.
        best_path = args.output_dir / "best.pt"
        if best_path.exists():
            ckpt = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            print(f"Loaded best checkpoint from epoch {ckpt['epoch']} for test evaluation.")
        test_stats = evaluate(
            model,
            test_loader,
            criterion,
            device,
            args,
            use_amp,
            plot_dir=args.output_dir / "plots" / "test" if args.plots else None,
        )
        print(
            "TEST  "
            f"PCC {test_stats['pcc']:.3f}  PRD {test_stats['prd']:.1f}  "
            f"RMSE {test_stats['rmse']:.4g}  SE {test_stats['se']:.3f}  "
            f"PPV {test_stats['ppv']:.3f}  F1 {test_stats['f1']:.3f}"
        )
        (args.output_dir / "test_metrics.json").write_text(json.dumps(test_stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
