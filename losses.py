"""Training losses for fetal ECG waveform extraction and R-peak localisation.

True QRS F1 (the clinical detection score) is *not* differentiable: it
depends on discrete peak picking and a hard ±50 ms matching rule, so it
cannot be used as a training loss.  The heatmap losses below are
differentiable *surrogates*:

- BCE or focal loss on a Gaussian-smoothed peak map encourages the
  network to place mass at fetal R-peaks.
- Soft-F1 / Dice on that same map is a set-overlap surrogate for F1.

The real (non-differentiable) F1 is reported only during validation,
after ``scipy.signal.find_peaks`` on the heatmap head.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def waveform_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(pred, target)


def waveform_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target)


def gradient_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """First-difference L1.  Penalises smoothed-away QRS edges and P/T waves."""
    dp = pred[..., 1:] - pred[..., :-1]
    dt = target[..., 1:] - target[..., :-1]
    return F.l1_loss(dp, dt)


def spectral_magnitude_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    n_fft: int = 64,
    hop_length: int = 16,
    win_length: int | None = None,
) -> torch.Tensor:
    """L1 on STFT magnitudes, which helps preserve QRS sharpness and mid-band shape."""
    if pred.shape[-1] < n_fft:
        n_fft = int(2 ** int(torch.floor(torch.log2(torch.tensor(pred.shape[-1])).item())))
        n_fft = max(n_fft, 8)
        hop_length = max(n_fft // 4, 1)
    win_length = win_length or n_fft
    window = torch.hann_window(win_length, device=pred.device, dtype=pred.dtype)
    b, c, t = pred.shape
    pred_f = pred.reshape(b * c, t)
    target_f = target.reshape(b * c, t)
    # torch.stft requires float32/64; AMP may feed float16, so upcast.
    pred_f = pred_f.float()
    target_f = target_f.float()
    window = window.float()
    sp = torch.stft(
        pred_f,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        return_complex=True,
        center=True,
        pad_mode="reflect",
    )
    st = torch.stft(
        target_f,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        return_complex=True,
        center=True,
        pad_mode="reflect",
    )
    return F.l1_loss(sp.abs(), st.abs())


def binary_cross_entropy_heatmap(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE on soft Gaussian peak maps (targets are in [0, 1], not hard labels)."""
    pred = pred.clamp(1e-6, 1.0 - 1e-6)
    return F.binary_cross_entropy(pred, target)


def focal_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 2.0,
    alpha: float = 0.25,
) -> torch.Tensor:
    """Focal loss for sparse R-peak heatmaps (most samples are background).

    Uses the soft target values themselves, not a 0/1 threshold, so nearby
    Gaussian tails still contribute.
    """
    pred = pred.clamp(1e-6, 1.0 - 1e-6)
    bce = F.binary_cross_entropy(pred, target, reduction="none")
    p_t = pred * target + (1.0 - pred) * (1.0 - target)
    # Alpha weights the rare peak class more heavily.
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    loss = alpha_t * (1.0 - p_t).pow(gamma) * bce
    return loss.mean()


def soft_dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice = 1 - 2<pred,target> / (|pred| + |target|).  Overlap surrogate for F1."""
    pred = pred.reshape(pred.shape[0], -1)
    target = target.reshape(target.shape[0], -1)
    intersection = (pred * target).sum(dim=1)
    denom = pred.sum(dim=1) + target.sum(dim=1)
    dice = (2.0 * intersection + eps) / (denom + eps)
    return 1.0 - dice.mean()


def soft_f1_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable F1 (1 - soft F1) on the heatmap.

    This is *not* the evaluation F1: it has no 50 ms tolerance and no
    discrete peak matching.  It only encourages the heatmap to overlap
    the Gaussian target.
    """
    pred = pred.reshape(pred.shape[0], -1)
    target = target.reshape(target.shape[0], -1)
    tp = (pred * target).sum(dim=1)
    fp = (pred * (1.0 - target)).sum(dim=1)
    fn = ((1.0 - pred) * target).sum(dim=1)
    f1 = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    return 1.0 - f1.mean()


@dataclass
class LossWeights:
    l1: float = 1.0
    mse: float = 1.0
    grad: float = 0.5
    stft: float = 0.1
    peak: float = 1.0
    dice: float = 0.5
    peak_kind: str = "focal"  # "bce", "focal"
    overlap_kind: str = "dice"  # "dice", "soft_f1", "none"
    stft_n_fft: int = 64
    stft_hop: int = 16
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25


class CombinedFECGLoss(torch.nn.Module):
    """Waveform morphology loss + differentiable R-peak heatmap loss."""

    def __init__(self, weights: LossWeights | None = None):
        super().__init__()
        self.weights = weights or LossWeights()

    def forward(
        self,
        pred_wave: torch.Tensor,
        target_wave: torch.Tensor,
        pred_heat: torch.Tensor,
        target_heat: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        w = self.weights
        parts: dict[str, torch.Tensor] = {}
        total = pred_wave.new_zeros(())

        if w.l1 > 0:
            parts["l1"] = waveform_l1(pred_wave, target_wave)
            total = total + w.l1 * parts["l1"]
        if w.mse > 0:
            parts["mse"] = waveform_mse(pred_wave, target_wave)
            total = total + w.mse * parts["mse"]
        if w.grad > 0:
            parts["grad"] = gradient_l1(pred_wave, target_wave)
            total = total + w.grad * parts["grad"]
        if w.stft > 0:
            parts["stft"] = spectral_magnitude_loss(
                pred_wave, target_wave, n_fft=w.stft_n_fft, hop_length=w.stft_hop
            )
            total = total + w.stft * parts["stft"]

        if w.peak > 0:
            if w.peak_kind == "focal":
                parts["peak"] = focal_loss(
                    pred_heat, target_heat, gamma=w.focal_gamma, alpha=w.focal_alpha
                )
            elif w.peak_kind == "bce":
                parts["peak"] = binary_cross_entropy_heatmap(pred_heat, target_heat)
            else:
                raise ValueError(f"Unknown peak loss: {w.peak_kind}")
            total = total + w.peak * parts["peak"]

        if w.dice > 0 and w.overlap_kind not in {"none", ""}:
            if w.overlap_kind == "dice":
                parts["dice"] = soft_dice_loss(pred_heat, target_heat)
            elif w.overlap_kind in {"soft_f1", "f1"}:
                parts["dice"] = soft_f1_loss(pred_heat, target_heat)
            else:
                raise ValueError(f"Unknown overlap loss: {w.overlap_kind}")
            total = total + w.dice * parts["dice"]

        parts["total"] = total
        return total, parts
