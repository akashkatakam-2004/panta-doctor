import shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

ROOT = Path(r"C:\projects\farmer-v1")
VAL_DIR = ROOT / "data" / "processed" / "val"
OUT_RICE = ROOT / "data" / "real_test" / "provisional"
OUT_REJECT = ROOT / "data" / "reject_test" / "images"
OUT_RICE.mkdir(parents=True, exist_ok=True)
OUT_REJECT.mkdir(parents=True, exist_ok=True)

for cls_dir in sorted(VAL_DIR.iterdir()):
    if not cls_dir.is_dir():
        continue
    imgs = [p for p in cls_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}][:2]
    for i, p in enumerate(imgs, 1):
        dst = OUT_RICE / f"prov_{cls_dir.name}_{i}{p.suffix.lower()}"
        shutil.copy2(p, dst)

rice_files = sorted(OUT_RICE.glob("*"))
base = Image.open(rice_files[0]).convert("RGB") if rice_files else Image.new("RGB", (512, 512), (60, 120, 50))

base.filter(ImageFilter.GaussianBlur(25)).save(OUT_REJECT / "reject_blurry.jpg")
ImageEnhance.Brightness(base).enhance(0.04).save(OUT_REJECT / "reject_dark.jpg")
Image.new("RGB", (512, 512), (240, 240, 240)).save(OUT_REJECT / "reject_white.jpg")

np.random.seed(42)
noise = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
Image.fromarray(noise).save(OUT_REJECT / "reject_noise.jpg")

h = w = 512
skin = np.zeros((h, w, 3), dtype=np.uint8)
for y in range(h):
    skin[y, :, 0] = 190 + int(40 * y / h)
    skin[y, :, 1] = 140 + int(30 * y / h)
    skin[y, :, 2] = 110 + int(20 * y / h)
Image.fromarray(skin).save(OUT_REJECT / "reject_skin.jpg")

sky = np.zeros((h, w, 3), dtype=np.uint8)
for y in range(h):
    sky[y, :, 0] = 80
    sky[y, :, 1] = 140 + int(20 * y / h)
    sky[y, :, 2] = 220
Image.fromarray(sky).save(OUT_REJECT / "reject_blue_sky.jpg")

soil = np.zeros((h, w, 3), dtype=np.uint8)
for y in range(h):
    soil[y, :, 0] = 120 + int(20 * y / h)
    soil[y, :, 1] = 80 + int(10 * y / h)
    soil[y, :, 2] = 50 + int(10 * y / h)
Image.fromarray(soil).save(OUT_REJECT / "reject_soil.jpg")

print("Provisional rice:", len(list(OUT_RICE.glob("*"))))
print("Reject samples:", len(list(OUT_REJECT.glob("*"))))
