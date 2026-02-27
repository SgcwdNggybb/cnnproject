from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = lambda x, **_: x  # type: ignore[assignment]

from animal_cnn.data import build_transforms, processed_split_dir
from animal_cnn.model import create_model
from animal_cnn.utils import get_device, pretty_label


def _data_loader(ds, batch_size: int, num_workers: int):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


@torch.inference_mode()
def eval_split(model: nn.Module, loader: DataLoader, device: torch.device, n_classes: int):
    model.eval()
    correct = 0
    total = 0
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)

    for x, y in tqdm(loader, desc="eval", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        preds = torch.argmax(logits, dim=1)

        for t, p in zip(y.view(-1).tolist(), preds.view(-1).tolist()):
            cm[t, p] += 1

        correct += int((preds == y).sum().item())
        total += int(y.numel())

    acc = correct / max(1, total)
    return acc, cm


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    ap.add_argument("--data", type=str, default="data/processed")
    ap.add_argument("--ckpt", type=str, default="checkpoints/best.pt")
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", type=str, default="", help="cuda | cpu (default: auto)")
    args = ap.parse_args()

    device = get_device(args.device or None)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise SystemExit(f"[ERR] checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    idx_to_class = ckpt.get("idx_to_class")
    if not idx_to_class:
        raise SystemExit("[ERR] checkpoint missing idx_to_class.")

    n_classes = len(idx_to_class)
    img_size = int(ckpt.get("img_size", 224))
    model_name = ckpt.get("model_name", "resnet18")

    _, eval_tf = build_transforms(img_size=img_size)
    split_dir = processed_split_dir(args.data, args.split)
    if not Path(split_dir).exists():
        raise SystemExit(f"[ERR] split dir not found: {split_dir}")

    ds = ImageFolder(str(split_dir), transform=eval_tf)

    # If folder ordering differs from training, remap targets by class name.
    train_class_to_idx = ckpt.get("class_to_idx", {})
    if train_class_to_idx and ds.class_to_idx != train_class_to_idx:
        print("[WARN] class_to_idx differs from checkpoint; remapping targets by class name.")

        name_for_idx = {v: k for k, v in ds.class_to_idx.items()}
        map_idx = {ds_idx: train_class_to_idx.get(name, ds_idx) for ds_idx, name in name_for_idx.items()}

        class _Mapped(ImageFolder):
            def __getitem__(self, index):
                x, y = super().__getitem__(index)
                return x, map_idx.get(y, y)

        ds = _Mapped(str(split_dir), transform=eval_tf)

    loader = _data_loader(ds, batch_size=args.batch_size, num_workers=args.num_workers)

    model = create_model(num_classes=n_classes, model_name=model_name, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    acc, cm = eval_split(model, loader, device, n_classes=n_classes)
    print(f"[INFO] split={args.split} acc={acc:.4f}")

    # Print confusion matrix with labels.
    labels = [idx_to_class[i] for i in range(n_classes)]
    labels_pretty = [pretty_label(str(x)) for x in labels]
    print("[INFO] labels:", labels_pretty)
    print("[INFO] confusion_matrix (rows=true, cols=pred):")
    print(cm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

