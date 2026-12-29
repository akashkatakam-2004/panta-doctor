import argparse, json
from pathlib import Path
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
import timm

ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "training" / "config.yaml"

def load_cfg():
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def build_tf(img_size):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed_dir", default=None)
    ap.add_argument("--model_out", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    cfg = load_cfg()
    T = cfg["training"]
    processed = Path(args.processed_dir or cfg["paths"]["processed_dir"])
    out_dir = Path(args.model_out or cfg["paths"]["model_out"])
    out_dir.mkdir(parents=True, exist_ok=True)

    epochs = args.epochs or T["epochs"]
    img_size = T["image_size"]

    train_tf, val_tf = build_tf(img_size)
    train_ds = datasets.ImageFolder(processed / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(processed / "val", transform=val_tf)

    classes = train_ds.classes
    print("Classes:", classes)
    print("Train size:", len(train_ds), "Val size:", len(val_ds))

    # class weights for imbalance
    counts = [0] * len(classes)
    for _, y in train_ds.samples:
        counts[y] += 1
    total = sum(counts)
    weights = [total / max(1, c) for c in counts]
    class_weights = torch.tensor(weights, dtype=torch.float)

    sample_weights = [weights[y] for _, y in train_ds.samples]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    batch_size = T["batch_size"]
    num_workers = T.get("num_workers", 0)
    if os.name == "nt" and num_workers == 0:
        pass

    train_dl = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    model = timm.create_model(T["model_name"], pretrained=True, num_classes=len(classes)).to(device)
    class_weights = class_weights.to(device)
    crit = nn.CrossEntropyLoss(weight=class_weights)
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"])

    use_amp = (device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running_loss += loss.item() * y.size(0)

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                pred = model(x).argmax(1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        acc = correct / max(1, total)
        print(f"Epoch {epoch:02d}/{epochs:02d} loss={running_loss/max(1,len(train_ds)):.4f} val_acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            ckpt = {
                "model_name": T["model_name"],
                "classes": classes,
                "state_dict": model.state_dict(),
                "val_acc": acc,
                "conf_threshold": T["conf_threshold"],
                "image_size": img_size,
            }
            torch.save(ckpt, out_dir / "best.pt")
            with open(out_dir / "classes.json", "w", encoding="utf-8") as f:
                json.dump(classes, f, indent=2)
            print(f"  saved best.pt val_acc={acc:.4f}")

    print("Done. Best val_acc:", best_acc)

if __name__ == "__main__":
    import os
    main()
