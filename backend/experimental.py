"""Opt-in research suggestions. These are never confirmed diagnoses."""
from pathlib import Path
import json
import numpy as np
from PIL import ImageOps

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "models/rice_classifier_robust"
_bundle = None

def load_experimental():
    global _bundle
    if _bundle is not None:
        return
    import torch, timm
    from torchvision import transforms
    torch.set_num_threads(min(6, torch.get_num_threads()))
    ck = torch.load(DIR / "best.pt", map_location="cpu", weights_only=True)
    model = timm.create_model(ck["model_name"], pretrained=False, num_classes=len(ck["classes"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    size = ck.get("image_size", 224)
    tf = transforms.Compose([transforms.Resize((size,size)), transforms.ToTensor(),
                             transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    with np.load(DIR / "rejector.npz", allow_pickle=False) as z:
        rejector = {k:z[k].copy() for k in z.files}
    policy = json.loads((DIR / "suggestion_policy.json").read_text(encoding="utf-8"))
    with np.load(DIR / "kernel.npz", allow_pickle=False) as z:
        probe = {k:z[k].copy() for k in z.files}
    if probe["vectors"].shape[1] != model.num_features or not set(ck["classes"]).issubset(probe["classes"]):
        raise ValueError("Invalid extended classifier dimensions")
    _bundle = model, tf, ck["classes"], rejector, policy, probe

def experimental_loaded():
    return _bundle is not None

def suggest(img):
    if _bundle is None:
        return None
    import torch
    model, tf, classes, rejector, policy, probe = _bundle
    with torch.inference_mode():
        x = tf(ImageOps.exif_transpose(img).convert("RGB")).unsqueeze(0)
        embedding = model.forward_head(model.forward_features(x), pre_logits=True)
        probs = model.classifier(embedding).softmax(1)[0]
        values, indices = probs.topk(2)
    name = classes[int(indices[0])]
    conf = float(values[0])
    margin = conf - float(values[1])
    passes = conf >= policy.get(name, 1.1) and margin >= .1
    features = (embedding.numpy()[0] - rejector["mean"]) / rejector["scale"]
    logit = float((rejector["coef"] @ features + rejector["intercept"])[0])
    threshold = float(rejector["threshold"])
    # Compare in log-odds space to avoid overflow.
    passes = passes and logit >= np.log(threshold / (1 - threshold))
    return rank_matches(name, passes, embedding.numpy()[0], probe)


def rank_matches(name, passes, vector, probe):
    """Rank by one-vs-one votes, using bounded margins only to break ties."""
    classes = probe["classes"]
    unit = vector.astype(np.float64) / max(float(np.linalg.norm(vector.astype(np.float64))), 1e-12)
    distances = np.maximum(2 - 2 * (probe["vectors"] @ unit), 0)
    kernel = np.exp(-probe["gamma"] * distances)
    scores = probe["weights"] @ kernel + probe["intercept"]
    left, right = probe["pairs"].T
    votes = np.bincount(np.where(scores > 0, left, right), minlength=len(classes))
    margins = (np.bincount(left, scores, minlength=len(classes))
               - np.bincount(right, scores, minlength=len(classes)))
    ranking = votes + margins / (3 * (1 + np.abs(margins)))
    matches = classes[np.argsort(-ranking)].tolist()
    return {"name":matches[0], "matches":matches,
            "passed_filter":bool(passes and matches[0] == name and name != "healthy")}
