from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


_ZH = {
    # cat
    "cat": "\u732b",
    "cats": "\u732b",
    "mao": "\u732b",
    "\u732b": "\u732b",
    "\u6bdb": "\u732b",  # common typo seen in prompts
    # dog
    "dog": "\u72d7",
    "dogs": "\u72d7",
    "gou": "\u72d7",
    "\u72d7": "\u72d7",
    # bear
    "bear": "\u718a",
    "bears": "\u718a",
    "xiong": "\u718a",
    "\u718a": "\u718a",
}


def pretty_label(label: str) -> str:
    key = label.strip()
    low = key.lower()
    zh = _ZH.get(key) or _ZH.get(low)
    if zh and zh != label:
        return f"{label} ({zh})"
    return label


@torch.inference_mode()
def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    correct = (preds == targets).sum().item()
    return correct / max(1, targets.numel())


def to_jsonable(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = list(v)
        elif isinstance(v, dict):
            out[k] = to_jsonable(v)  # type: ignore[arg-type]
        else:
            out[k] = str(v)
    return out

