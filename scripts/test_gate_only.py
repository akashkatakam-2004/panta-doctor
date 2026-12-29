import sys
from pathlib import Path
from PIL import Image

ROOT = Path(r"C:\projects\farmer-v1")
sys.path.insert(0, str(ROOT))
from backend.gate import inspect_image

def show(folder: Path, title: str):
    print("\n" + title)
    for p in sorted(folder.glob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        g = inspect_image(Image.open(p))
        m = g["metrics"]
        print(f"{p.name:26s} ok={str(g['ok']):5s} status={g['status']:15s} "
              f"veg={m.get('veg_ratio_block')} noise={m.get('neighbor_diff')} "
              f"std={m.get('std_brightness')} blur={m.get('blur_score')} bright={m.get('mean_brightness')}")

show(ROOT / "data" / "reject_test" / "images", "REJECT SAMPLES (all must be ok=False)")
show(ROOT / "data" / "real_test" / "provisional", "PROVISIONAL RICE (must be ok=True)")

# Summary pass/fail
reject_files = [p for p in sorted((ROOT / "data" / "reject_test" / "images").glob("*"))
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
passed = 0
for p in reject_files:
    g = inspect_image(Image.open(p))
    if not g["ok"]:
        passed += 1
print(f"\nRejected correctly: {passed}/{len(reject_files)}")
