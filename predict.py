from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from animal_cnn.data import build_transforms
from animal_cnn.model import create_model
from animal_cnn.utils import get_device, pretty_label


@torch.inference_mode()
def main() -> int:
    ap = argparse.ArgumentParser(description="Predict one image (cat/dog/bear).")
    ap.add_argument("--ckpt", type=str, default="checkpoints/best.pt")
    ap.add_argument("--image", type=str, required=True)
    ap.add_argument("--device", type=str, default="", help="cuda | cpu (default: auto)")
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    device = get_device(args.device or None)
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise SystemExit(f"[ERR] checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    idx_to_class = ckpt.get("idx_to_class")
    if not idx_to_class:
        raise SystemExit("[ERR] checkpoint missing idx_to_class.")

    model_name = ckpt.get("model_name", "resnet18")
    img_size = int(ckpt.get("img_size", 224))
    n_classes = len(idx_to_class)

    model = create_model(num_classes=n_classes, model_name=model_name, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()

    _, eval_tf = build_transforms(img_size=img_size)

    img_path = Path(args.image)
    if not img_path.exists():
        raise SystemExit(f"[ERR] image not found: {img_path}")

    with Image.open(img_path) as im:
        im = im.convert("RGB")
        x = eval_tf(im).unsqueeze(0).to(device)

    logits = model(x)
    probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu()

    topk = max(1, min(int(args.topk), probs.numel()))
    vals, idxs = torch.topk(probs, k=topk)

    pred_idx = int(idxs[0].item())
    pred_label = str(idx_to_class[pred_idx])
    print(f"[PRED] {pretty_label(pred_label)}  prob={float(vals[0].item()):.4f}")

    if topk > 1:
        print("[TOPK]")
        for v, i in zip(vals.tolist(), idxs.tolist()):
            lab = str(idx_to_class[int(i)])
            print(f"  - {pretty_label(lab)}: {float(v):.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

