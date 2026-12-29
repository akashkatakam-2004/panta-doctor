import os, hashlib, shutil, random, json
from collections import defaultdict
from pathlib import Path
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "training" / "config.yaml"

with open(CFG_PATH, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

CLASS_MAP = cfg["class_map"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

def collect(src_dir):
    items = []
    src = Path(src_dir)
    if not src.exists():
        print(f"[warn] missing source dir: {src}")
        return items
    for cls_dir in sorted(src.iterdir()):
        if not cls_dir.is_dir():
            continue
        raw_name = cls_dir.name.strip()
        mapped = CLASS_MAP.get(raw_name)
        if not mapped:
            print(f"[skip unknown class] {raw_name}")
            continue
        n = 0
        for p in cls_dir.rglob("*"):
            if p.suffix.lower() in IMG_EXT:
                items.append((p, mapped))
                n += 1
        print(f"[found] {raw_name:24s} -> {mapped:24s} {n}")
    return items

def main():
    processed = Path(cfg["paths"]["processed_dir"])
    train_dir = processed / "train"
    val_dir = processed / "val"

    if processed.exists():
        print(f"[clean] removing {processed}")
        shutil.rmtree(processed)
    for d in (train_dir, val_dir):
        d.mkdir(parents=True, exist_ok=True)

    items = []
    items += collect(cfg["paths"]["raw_rice"])
    items += collect(cfg["paths"].get("extra_dir", ""))

    print(f"\nTotal raw images found: {len(items)}")

    seen = {}
    unique = []
    bad = 0
    for p, label in items:
        try:
            h = md5(p)
        except Exception as e:
            print(f"[bad file] {p}: {e}")
            bad += 1
            continue
        if h in seen:
            continue
        seen[h] = p
        unique.append((p, label))

    print(f"After dedupe: {len(unique)} (skipped bad: {bad})")

    by_class = defaultdict(list)
    for p, label in unique:
        by_class[label].append(p)

    random.seed(cfg["train_val_split"]["seed"])
    val_frac = float(cfg["train_val_split"]["val_fraction"])

    manifest = {"classes": sorted(by_class.keys()), "counts": {}}

    for label, paths in sorted(by_class.items()):
        random.shuffle(paths)
        n_val = max(1, int(len(paths) * val_frac))
        val_paths = paths[:n_val]
        train_paths = paths[n_val:]

        (train_dir / label).mkdir(parents=True, exist_ok=True)
        (val_dir / label).mkdir(parents=True, exist_ok=True)

        for p in train_paths:
            shutil.copy2(p, train_dir / label / f"{md5(p)}{p.suffix.lower()}")
        for p in val_paths:
            shutil.copy2(p, val_dir / label / f"{md5(p)}{p.suffix.lower()}")

        manifest["counts"][label] = {"train": len(train_paths), "val": len(val_paths), "total": len(paths)}
        print(f"{label:24s} train={len(train_paths):5d}  val={len(val_paths):5d}")

    with open(processed / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\nDone. Manifest written to", processed / "manifest.json")

if __name__ == "__main__":
    main()
