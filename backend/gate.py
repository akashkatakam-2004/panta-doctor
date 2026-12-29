import numpy as np
from PIL import Image, ImageOps

def fix_orientation(img: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(img).convert("RGB")

def laplacian_var(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    lap = (-4*g[1:-1,1:-1] + g[:-2,1:-1] + g[2:,1:-1] + g[1:-1,:-2] + g[1:-1,2:])
    return float(lap.var())

def mean_neighbor_diff(gray: np.ndarray) -> float:
    gx = float(np.abs(np.diff(gray, axis=1)).mean())
    gy = float(np.abs(np.diff(gray, axis=0)).mean())
    return (gx + gy) / 2.0

def block_vegetation_ratio(img: Image.Image) -> float:
    block = img.resize((32, 32), Image.BILINEAR).convert("HSV")
    hsv = np.asarray(block)
    h, s, v = hsv[...,0], hsv[...,1], hsv[...,2]
    veg = (h >= 24) & (h <= 120) & (s > 40) & (v > 35)
    return float(veg.mean())

def inspect_image(img: Image.Image):
    img = fix_orientation(img)
    w, h = img.size
    if min(w, h) < 64:
        return {"ok": False, "status": "blurry_or_dark",
                "reason_en": "Photo is too small or unclear. Retake in daylight.",
                "reason_te": "\u0c2b\u0c4b\u0c1f\u0c4b \u0c1a\u0c3e\u0c32\u0c3e \u0c1a\u0c3f\u0c28\u0c4d\u0c28\u0c17\u0c3e \u0c32\u0c47\u0c26\u0c3e \u0c05\u0c38\u0c4d\u0c2a\u0c37\u0c4d\u0c1f\u0c02\u0c17\u0c3e \u0c09\u0c02\u0c26\u0c3f. \u0c2a\u0c17\u0c1f\u0c3f \u0c35\u0c46\u0c32\u0c41\u0c24\u0c41\u0c30\u0c41\u0c32\u0c4b \u0c2e\u0c33\u0c4d\u0c32\u0c40 \u0c24\u0c40\u0c2f\u0c02\u0c21\u0c3f.",
                "metrics": {"width": w, "height": h}}
    small = img.resize((256, 256))
    arr = np.asarray(small)
    r = arr[...,0].astype(np.int16); g = arr[...,1].astype(np.int16); b = arr[...,2].astype(np.int16)
    gray = 0.299*arr[...,0] + 0.587*arr[...,1] + 0.114*arr[...,2]
    mean_b = float(gray.mean()); std_b = float(gray.std())
    blur = laplacian_var(gray); nd = mean_neighbor_diff(gray)
    veg = block_vegetation_ratio(img)
    gr = float(((g > r-10) & (g > b+5) & (g > 45)).mean())
    metrics = {"mean_brightness": round(mean_b,2), "std_brightness": round(std_b,2),
               "blur_score": round(blur,2), "neighbor_diff": round(nd,2),
               "veg_ratio_block": round(veg,3), "green_ratio_pixel": round(gr,3)}
    if mean_b < 35:
        return {"ok": False, "status": "blurry_or_dark",
                "reason_en": "Photo is too dark. Take it in daylight.",
                "reason_te": "\u0c2b\u0c4b\u0c1f\u0c4b \u0c1a\u0c3e\u0c32\u0c3e \u0c1a\u0c40\u0c15\u0c1f\u0c3f\u0c17\u0c3e \u0c09\u0c02\u0c26\u0c3f. \u0c2a\u0c17\u0c1f\u0c3f \u0c35\u0c46\u0c32\u0c41\u0c24\u0c41\u0c30\u0c41\u0c32\u0c4b \u0c24\u0c40\u0c2f\u0c02\u0c21\u0c3f.",
                "metrics": metrics}
    if std_b < 8:
        if mean_b > 180:
            en = "Photo looks blank/white. Upload a clear rice leaf photo."
            te = "\u0c2b\u0c4b\u0c1f\u0c4b \u0c16\u0c3e\u0c33\u0c40\u0c17\u0c3e/\u0c24\u0c46\u0c32\u0c4d\u0c32\u0c17\u0c3e \u0c09\u0c02\u0c26\u0c3f. \u0c38\u0c4d\u0c2a\u0c37\u0c4d\u0c1f\u0c2e\u0c48\u0c28 \u0c35\u0c30\u0c3f \u0c06\u0c15\u0c41 \u0c2b\u0c4b\u0c1f\u0c4b \u0c05\u0c2a\u0c4d\u200c\u0c32\u0c4b\u0c21\u0c4d \u0c1a\u0c47\u0c2f\u0c02\u0c21\u0c3f."
        else:
            en = "Photo looks blank or uniform. Upload a clear rice leaf photo."
            te = "\u0c2b\u0c4b\u0c1f\u0c4b \u0c16\u0c3e\u0c33\u0c40\u0c17\u0c3e \u0c32\u0c47\u0c26\u0c3e \u0c12\u0c15\u0c47 \u0c30\u0c02\u0c17\u0c41\u0c32\u0c3e \u0c09\u0c02\u0c26\u0c3f. \u0c38\u0c4d\u0c2a\u0c37\u0c4d\u0c1f\u0c2e\u0c48\u0c28 \u0c35\u0c30\u0c3f \u0c06\u0c15\u0c41 \u0c2b\u0c4b\u0c1f\u0c4b \u0c05\u0c2a\u0c4d\u200c\u0c32\u0c4b\u0c21\u0c4d \u0c1a\u0c47\u0c2f\u0c02\u0c21\u0c3f."
        return {"ok": False, "status": "non_rice", "reason_en": en, "reason_te": te, "metrics": metrics}
    if nd > 55:
        return {"ok": False, "status": "non_rice",
                "reason_en": "Image looks noisy/unusable. Take a clear photo of one rice leaf in daylight.",
                "reason_te": "\u0c2b\u0c4b\u0c1f\u0c4b \u0c36\u0c2c\u0c4d\u0c26\u0c02\u0c17\u0c3e/\u0c05\u0c38\u0c4d\u0c2a\u0c37\u0c4d\u0c1f\u0c02\u0c17\u0c3e \u0c09\u0c02\u0c26\u0c3f. \u0c2a\u0c17\u0c1f\u0c3f \u0c35\u0c46\u0c32\u0c41\u0c24\u0c41\u0c30\u0c41\u0c32\u0c4b \u0c12\u0c15 \u0c35\u0c30\u0c3f \u0c06\u0c15\u0c41 \u0c38\u0c4d\u0c2a\u0c37\u0c4d\u0c1f\u0c02\u0c17\u0c3e \u0c2b\u0c4b\u0c1f\u0c4b \u0c24\u0c40\u0c2f\u0c02\u0c21\u0c3f.",
                "metrics": metrics}
    if veg < 0.10:
        return {"ok": False, "status": "non_rice",
                "reason_en": "This does not look like a rice leaf photo. Upload a rice leaf.",
                "reason_te": "\u0c08 \u0c2b\u0c4b\u0c1f\u0c4b \u0c35\u0c30\u0c3f \u0c06\u0c15\u0c41\u0c32\u0c3e \u0c15\u0c28\u0c3f\u0c2a\u0c3f\u0c02\u0c1a\u0c21\u0c02 \u0c32\u0c47\u0c26\u0c41. \u0c26\u0c2f\u0c1a\u0c47\u0c38\u0c3f \u0c35\u0c30\u0c3f \u0c06\u0c15\u0c41 \u0c2b\u0c4b\u0c1f\u0c4b\u0c28\u0c41 \u0c05\u0c2a\u0c4d\u200c\u0c32\u0c4b\u0c21\u0c4d \u0c1a\u0c47\u0c2f\u0c02\u0c21\u0c3f.",
                "metrics": metrics}
    if blur < 18.0:
        return {"ok": False, "status": "blurry_or_dark",
                "reason_en": "Photo is blurry. Hold steady and retake.",
                "reason_te": "\u0c2b\u0c4b\u0c1f\u0c4b \u0c05\u0c38\u0c4d\u0c2a\u0c37\u0c4d\u0c1f\u0c02\u0c17\u0c3e \u0c09\u0c02\u0c26\u0c3f. \u0c2b\u0c4b\u0c28\u0c4d \u0c15\u0c26\u0c32\u0c15\u0c41\u0c02\u0c21\u0c3e \u0c2a\u0c1f\u0c4d\u0c1f\u0c41\u0c15\u0c41\u0c28\u0c3f \u0c2e\u0c33\u0c4d\u0c32\u0c40 \u0c24\u0c40\u0c2f\u0c02\u0c21\u0c3f.",
                "metrics": metrics}
    return {"ok": True, "status": "ok", "reason_en": "", "reason_te": "", "metrics": metrics}
