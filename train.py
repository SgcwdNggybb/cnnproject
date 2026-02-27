from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = lambda x, **_: x  # type: ignore[assignment]

from animal_cnn.data import IMAGENET_MEAN, IMAGENET_STD, build_transforms, processed_split_dir
from animal_cnn.model import create_model, freeze_backbone
from animal_cnn.utils import accuracy_from_logits, get_device, set_seed, to_jsonable


def _num_workers_default() -> int:
    # Windows + small datasets often run best with 0 workers.
    return 0


def _data_loader(ds, batch_size: int, shuffle: bool, num_workers: int):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
) -> dict[str, float]:
    model.train()
    loss_sum = 0.0
    acc_sum = 0.0
    n_batches = 0

    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        loss_sum += float(loss.item())
        acc_sum += accuracy_from_logits(logits.detach(), y.detach())
        n_batches += 1

    return {
        "loss": loss_sum / max(1, n_batches),
        "acc": acc_sum / max(1, n_batches),
    }


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    acc_sum = 0.0
    n_batches = 0

    for x, y in tqdm(loader, desc="eval", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)

        loss_sum += float(loss.item())
        acc_sum += accuracy_from_logits(logits, y)
        n_batches += 1

    return {
        "loss": loss_sum / max(1, n_batches),
        "acc": acc_sum / max(1, n_batches),
    }


def save_checkpoint(
    out_path: Path,
    model: nn.Module,
    model_name: str,
    class_to_idx: dict[str, int],
    img_size: int,
    args_dict: dict,
) -> None:
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    payload = {
        "model_name": model_name,
        "img_size": img_size,
        "normalize_mean": IMAGENET_MEAN,
        "normalize_std": IMAGENET_STD,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "state_dict": model.state_dict(),
        "args": to_jsonable(args_dict),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train CNN (PyTorch) for cat/dog/bear classification.")
    ap.add_argument("--data", type=str, default="data/processed", help="Processed data root.")
    ap.add_argument("--model", type=str, default="resnet18", help="resnet18 | mobilenet_v3_small")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="", help="cuda | cpu (default: auto)")
    ap.add_argument("--num-workers", type=int, default=_num_workers_default())
    ap.add_argument("--no-pretrained", action="store_true", help="Do not use ImageNet pretrained weights.")
    ap.add_argument("--freeze-backbone", action="store_true", help="Train only the classifier head.")
    ap.add_argument("--no-amp", action="store_true", help="Disable mixed precision on CUDA.")
    ap.add_argument("--out", type=str, default="checkpoints/best.pt", help="Output checkpoint path.")
    ap.add_argument("--save-last", action="store_true", help="Also save last checkpoint.")
    args = ap.parse_args()

    set_seed(args.seed)

    device = get_device(args.device or None)
    print(f"[INFO] device={device}")

    data_root = Path(args.data)
    train_dir = processed_split_dir(data_root, "train")
    val_dir = processed_split_dir(data_root, "val")
    test_dir = processed_split_dir(data_root, "test")

    if not train_dir.exists():
        raise SystemExit(f"[ERR] train split not found: {train_dir}")

    train_tf, eval_tf = build_transforms(img_size=args.img_size)

    train_ds = ImageFolder(str(train_dir), transform=train_tf)
    val_ds = ImageFolder(str(val_dir), transform=eval_tf) if val_dir.exists() else None
    test_ds = ImageFolder(str(test_dir), transform=eval_tf) if test_dir.exists() else None

    num_classes = len(train_ds.classes)
    print(f"[INFO] classes={train_ds.classes}")
    print(f"[INFO] num_classes={num_classes}")

    train_loader = _data_loader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = _data_loader(val_ds, args.batch_size, shuffle=False, num_workers=args.num_workers) if val_ds else None
    test_loader = _data_loader(test_ds, args.batch_size, shuffle=False, num_workers=args.num_workers) if test_ds else None

    model = create_model(
        num_classes=num_classes,
        model_name=args.model,
        pretrained=(not args.no_pretrained),
    )
    if args.freeze_backbone:
        freeze_backbone(model)

    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    scaler = None
    if device.type == "cuda" and not args.no_amp:
        scaler = torch.cuda.amp.GradScaler()

    best_val_acc = -1.0
    best_path = Path(args.out)
    last_path = best_path.with_name(best_path.stem + "_last" + best_path.suffix)

    history: list[dict] = []

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        print(f"\n[INFO] Epoch {epoch}/{args.epochs}")
        tr = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)

        va = None
        if val_loader is not None:
            va = evaluate(model, val_loader, criterion, device)

        row = {"epoch": epoch, "train": tr, "val": va}
        history.append(row)

        msg = f"[INFO] train loss={tr['loss']:.4f} acc={tr['acc']:.4f}"
        if va is not None:
            msg += f" | val loss={va['loss']:.4f} acc={va['acc']:.4f}"
        print(msg)

        score = va["acc"] if va is not None else tr["acc"]
        if score > best_val_acc:
            best_val_acc = score
            save_checkpoint(best_path, model, args.model, train_ds.class_to_idx, args.img_size, vars(args))
            print(f"[OK] Saved best checkpoint: {best_path} (score={best_val_acc:.4f})")

        if args.save_last:
            save_checkpoint(last_path, model, args.model, train_ds.class_to_idx, args.img_size, vars(args))

    elapsed = time.time() - t0
    print(f"\n[INFO] Training done in {elapsed:.1f}s. Best score={best_val_acc:.4f}")

    # Evaluate best checkpoint on test split if available.
    if test_loader is not None and best_path.exists():
        print("\n[INFO] Evaluating best checkpoint on test split...")
        ckpt = torch.load(best_path, map_location="cpu")
        model2 = create_model(num_classes=num_classes, model_name=ckpt.get("model_name", args.model), pretrained=False)
        model2.load_state_dict(ckpt["state_dict"])
        model2.to(device)
        te = evaluate(model2, test_loader, criterion, device)
        print(f"[INFO] test loss={te['loss']:.4f} acc={te['acc']:.4f}")

    # Save history (optional)
    Path("runs").mkdir(parents=True, exist_ok=True)
    Path("runs/history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

