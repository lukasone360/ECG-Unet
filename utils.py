"""Shared helpers for device selection, seeding, and CLI parsing."""

from __future__ import annotations

import argparse
import random
from typing import Sequence

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Keep CPU/GPU runs as reproducible as reasonably possible.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(name: str = "auto") -> torch.device:
    name = (name or "auto").lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def parse_int_list(text: str | None) -> list[int] | None:
    if text is None:
        return None
    text = str(text).strip()
    if text == "" or text.lower() in {"none", "auto"}:
        return None
    return [int(x.strip()) for x in text.split(",") if x.strip() != ""]


def parse_split(text: str) -> tuple[float, float, float] | tuple[int, int, int]:
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "split must be three comma-separated values: train,val,test "
            "(integer subject counts or fractions that sum to 1)"
        )
    vals = [float(p) for p in parts]
    if all(v >= 0 and float(v).is_integer() and (v == 0 or v >= 1) for v in vals):
        return int(vals[0]), int(vals[1]), int(vals[2])
    total = sum(vals)
    if total <= 0:
        raise argparse.ArgumentTypeError("split values must sum to a positive number")
    return vals[0] / total, vals[1] / total, vals[2] / total


def parse_str_list(text: str | None) -> list[str] | None:
    if text is None:
        return None
    text = str(text).strip()
    if text == "" or text.lower() in {"none", "all"}:
        return None
    return [x.strip() for x in text.split(",") if x.strip() != ""]


def as_float_array(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def move_to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    return out


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def ensure_divisible(n: int, div: int) -> int:
    if n % div == 0:
        return n
    return n + (div - n % div)
