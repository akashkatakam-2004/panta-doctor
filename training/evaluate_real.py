import argparse, json
from pathlib import Path
import yaml
import torch
import timm
import pandas as pd
from PIL import Image
from torchvision import transforms
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "training" / "config.yaml"

def load_cfg():
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def norm(s):
    return "".join(ch.lower() for ch in str(s) if ch.isalnum())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=None)
    ap.add_argument("--real_test_dir", default=None)
    args = ap.parse_args()

    cfg = load_cfg()
    T = cfg["training"]
    model_dir = Path(args.model_dir or cfg["paths"]["model_out"])
    real_dir = Path(args.real_test_dir or cfg["paths"]["real_test_dir"])
    reports = Path(cfg["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)

    ckpt_path = model_dir / "best.pt"
    if not ckpt_path.exists():
        print(f"[error] model not found: {ckpt_path}. Train first.")
        return

    labels_csv = real_dir / "labels.csv"
    if not labels_csv.exists():
        labels_csv.parent.mkdir(parents=True, exist_ok=True)
        labels_csv.write_text("filename,disease,confirmed_by,date,notes\n", encoding="utf-8")
        print(f"[info] created template {labels_csv}. Add your phone photos + labels, then rerun.")
        return

    df = pd.read_csv(labels_csv)
    if len(df) == 0:
        print(f"[info] {labels_csv} has no rows yet. Add at least 1 labeled photo to test.")
        return

    ckpt = torch.load(ckpt_path, map_location="cpu")
    classes = ckpt["classes"]
    img_size = ckpt.get("image_size", T["image_size"])
    model = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # reverse mapping to allow "Brown spot", "brown_spot", "brownspot", etc.
    rev = {}
    for k, v in cfg["class_map"].items():
        rev[norm(k)] = v
        rev[norm(v)] = v
    for c in classes:
        rev[norm(c)] = c

    rows = []
    confusion = defaultdict(Counter)
    confs = []
    missing = 0

    for _, r in df.iterrows():
        fname = str(r["filename"]).strip()
        img_path = real_dir / "images" / fname
        if not img_path.exists():
            # maybe path already includes images/
            alt = real_dir / fname
            if alt.exists():
                img_path = alt
            else:
                print(f"[missing] {img_path}")
                missing += 1
                continue

        true_raw = str(r["disease"]).strip()
        true_cls = rev.get(norm(true_raw), norm(true_raw))
        if true_cls not in classes:
            print(f"[skip] unknown true label '{true_raw}' for {fname}")
            continue

        x = tf(Image.open(img_path).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
        conf = float(probs.max().item())
        pred = classes[int(probs.argmax().item())]

        ok = (pred == true_cls)
        rows.append({"file": fname, "true": true_cls, "pred": pred, "conf": round(conf, 4), "ok": bool(ok)})
        confusion[true_cls][pred] += 1
        confs.append(conf)

    if not rows:
        print("No valid rows evaluated. Check labels.csv filenames and disease names.")
        return

    res = pd.DataFrame(rows)
    res.to_csv(reports / "real_test_predictions.csv", index=False)

    acc = res["ok"].mean()
    n = len(res)

    # threshold analysis
    thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]
    th_lines = []
    for th in thresholds:
        sub = res[res["conf"] >= th]
        if len(sub) == 0:
            th_lines.append(f"| {th:.2f} | 0/{n} | 0.0% | — |")
        else:
            th_lines.append(f"| {th:.2f} | {len(sub)}/{n} | {len(sub)/n*100:.1f}% | {sub['ok'].mean()*100:.1f}% |")

    # per class
    per_class = []
    for c in classes:
        sub = res[res["true"] == c]
        if len(sub) == 0:
            per_class.append(f"| {c} | 0 | — |")
        else:
            per_class.append(f"| {c} | {len(sub)} | {sub['ok'].mean()*100:.1f}% |")

    md = []
    md.append("# Real-photo test report\n")
    md.append(f"- Checkpoint: `{ckpt_path}`")
    md.append(f"- Dataset split val_acc (not real-world): `{ckpt.get('val_acc', 'n/a')}`")
    md.append(f"- Real photos evaluated: **{n}**")
    md.append(f"- Missing files skipped: **{missing}**")
    md.append(f"- **Overall real-photo accuracy: {acc*100:.1f}%**\n")
    md.append("## Per-class accuracy\n")
    md.append("| Class | N | Accuracy |")
    md.append("|---|---:|---:|")
    md.extend(per_class)
    md.append("\n## Confidence threshold analysis\n")
    md.append("| Threshold | Accepted | Coverage | Accuracy on accepted |")
    md.append("|---:|---:|---:|---:|")
    md.extend(th_lines)
    md.append("\n## Confusion matrix (true -> predicted)\n")
    md.append("| True \\ Pred | " + " | ".join(classes) + " |")
    md.append("|---|" + "---:|" * len(classes))
    for tc in classes:
        row = [str(confusion[tc][pc]) for pc in classes]
        md.append(f"| **{tc}** | " + " | ".join(row) + " |")

    report_path = reports / "real_test_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Real-photo accuracy: {acc*100:.1f}% on {n} images")
    print("Wrote:", report_path)
    print("Wrote:", reports / "real_test_predictions.csv")

if __name__ == "__main__":
    main()
