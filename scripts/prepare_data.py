from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = lambda x, **_: x  # type: ignore[assignment]


IMAGE_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}


def _canonical_label(name: str) -> str:
    n = name.strip()
    low = n.lower()

    # Keep this mapping ASCII-only (unicode escapes) to avoid encoding issues.
    cat = {"cat", "cats", "mao", "\u732b", "\u6bdb"}
    dog = {"dog", "dogs", "gou", "\u72d7"}
    bear = {"bear", "bears", "xiong", "\u718a"}

    if low in cat or n in cat:
        return "cat"
    if low in dog or n in dog:
        return "dog"
    if low in bear or n in bear:
        return "bear"
    return n


def _iter_image_files(class_dir: Path) -> Iterable[Path]:
    for p in class_dir.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() in IMAGE_EXTS:
            yield p


@dataclass
class PrepStats:
    total_files: int = 0
    ok_images: int = 0
    skipped_bad: int = 0
    skipped_small: int = 0


def _is_valid_image(path: Path, min_size: int) -> tuple[bool, str]:
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            w, h = img.size
            if min(w, h) < min_size:
                return False, "small"
    except (UnidentifiedImageError, OSError, ValueError):
        return False, "bad"
    return True, "ok"


def _safe_rmtree(p: Path) -> None:
    if p.exists():
        shutil.rmtree(p)


def _ensure_empty_dir(p: Path) -> None:
    _safe_rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean and split image dataset (cat/dog/bear).")
    ap.add_argument("--src", type=str, default="data/raw", help="Source folder with class subfolders.")
    ap.add_argument("--dst", type=str, default="data/processed", help="Destination folder for train/val/test.")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--test-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-size", type=int, default=32, help="Skip images with min(width,height) < min-size.")
    ap.add_argument(
        "--no-canonicalize",
        action="store_true",
        help="Do not map folder names (e.g. 猫/狗/熊) to cat/dog/bear.",
    )
    ap.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="If >0, cap number of images per class (after cleaning).",
    )
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    if not src.exists():
        raise SystemExit(f"[ERR] --src not found: {src}")

    if not (0.0 <= args.val_ratio < 1.0 and 0.0 <= args.test_ratio < 1.0):
        raise SystemExit("[ERR] val/test ratios must be in [0, 1).")
    if args.val_ratio + args.test_ratio >= 1.0:
        raise SystemExit("[ERR] val_ratio + test_ratio must be < 1.0.")

    rng = random.Random(args.seed)

    class_dirs = [p for p in src.iterdir() if p.is_dir()]
    if not class_dirs:
        raise SystemExit(f"[ERR] No class folders found under: {src}")

    # Build class -> files mapping, optionally canonicalizing labels.
    classes: dict[str, list[Path]] = {}
    for d in class_dirs:
        label = d.name if args.no_canonicalize else _canonical_label(d.name)
        classes.setdefault(label, [])
        classes[label].extend(list(_iter_image_files(d)))

    # Clean destination and prepare split dirs.
    _ensure_empty_dir(dst)
    for split in ("train", "val", "test"):
        (dst / split).mkdir(parents=True, exist_ok=True)

    stats = {
        "src": str(src.resolve()),
        "dst": str(dst.resolve()),
        "seed": args.seed,
        "min_size": args.min_size,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "classes": {},
    }

    for label, files in classes.items():
        rng.shuffle(files)

        # Validate images first (skip corrupted / too small).
        cleaned: list[Path] = []
        st = PrepStats(total_files=len(files))

        for p in tqdm(files, desc=f"check:{label}", leave=False):
            ok, reason = _is_valid_image(p, min_size=args.min_size)
            if ok:
                cleaned.append(p)
                st.ok_images += 1
            else:
                if reason == "small":
                    st.skipped_small += 1
                else:
                    st.skipped_bad += 1

        if args.max_per_class and args.max_per_class > 0:
            cleaned = cleaned[: args.max_per_class]

        n = len(cleaned)
        n_test = int(math.floor(n * args.test_ratio))
        n_val = int(math.floor(n * args.val_ratio))
        n_train = max(0, n - n_val - n_test)

        train_files = cleaned[:n_train]
        val_files = cleaned[n_train : n_train + n_val]
        test_files = cleaned[n_train + n_val :]

        for split, split_files in (("train", train_files), ("val", val_files), ("test", test_files)):
            out_dir = dst / split / label
            out_dir.mkdir(parents=True, exist_ok=True)

            for i, src_path in enumerate(tqdm(split_files, desc=f"copy:{label}:{split}", leave=False)):
                # Use stable, collision-free names.
                out_name = f"{label}_{i:06d}{src_path.suffix.lower()}"
                shutil.copy2(src_path, out_dir / out_name)

        stats["classes"][label] = {
            "total_files": st.total_files,
            "ok_images": st.ok_images,
            "skipped_bad": st.skipped_bad,
            "skipped_small": st.skipped_small,
            "train": len(train_files),
            "val": len(val_files),
            "test": len(test_files),
        }

    (dst / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[OK] Done. Output: {dst.resolve()}")
    print(f"[OK] Stats:  { (dst / 'stats.json').resolve() }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

