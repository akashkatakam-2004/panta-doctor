import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "rice_classifier"
_MODEL = None
_CLASSES = None
IMG_SIZE = (224, 224)
CONF_MIN = 0.60
MARGIN_MIN = 0.10

def load_legacy_model_once():
    global _MODEL, _CLASSES
    if _MODEL is not None:
        return _MODEL, _CLASSES
    from tensorflow.keras.models import load_model
    _MODEL = load_model(MODEL_DIR / "rice_model.h5")
    with open(MODEL_DIR / "class_names.json", "r", encoding="utf-8") as f:
        _CLASSES = json.load(f)
    return _MODEL, _CLASSES

def preprocess(img: Image.Image):
    from tensorflow.keras.applications.resnet50 import preprocess_input
    img = img.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32)
    return preprocess_input(np.expand_dims(arr, axis=0))

def predict_legacy(img: Image.Image):
    model, classes = load_legacy_model_once()
    probs = model.predict(preprocess(img), verbose=0)[0]
    order = np.argsort(probs)[::-1]
    t1, t2 = int(order[0]), int(order[1])
    top1, top2 = float(probs[t1]), float(probs[t2])
    margin = top1 - top2
    top_cls = classes[t1]
    top3 = [{"class": classes[int(i)], "confidence": round(float(probs[int(i)]),4)} for i in order[:3]]
    if top1 < CONF_MIN or margin < MARGIN_MIN:
        return {"status": "uncertain", "class_name": None, "confidence": round(top1,4), "margin": round(margin,4), "top3": top3}
    if top_cls.lower() == "healthy":
        return {"status": "healthy", "class_name": "Healthy", "confidence": round(top1,4), "margin": round(margin,4), "top3": top3}
    return {"status": "disease", "class_name": top_cls, "confidence": round(top1,4), "margin": round(margin,4), "top3": top3}


def load_torch_model_once():
    global _TORCH_MODEL, _TORCH_CLASSES, _TORCH_TF, _THRESHOLD, _ACCEPTANCE_THRESHOLDS, _SECOND_MODEL
    if _TORCH_MODEL is not None:
        return
    path = MODEL_DIR / "best.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Required checkpoint missing: {path}. Run training/train.py first.")
    import torch
    import timm
    from torchvision import transforms
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    classes = ckpt["classes"]
    model = timm.create_model(ckpt["model_name"], pretrained=False, num_classes=len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    size = ckpt.get("image_size", 224)
    tf = transforms.Compose([transforms.Resize((size,size)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    _TORCH_CLASSES, _TORCH_TF = classes, tf
    _THRESHOLD = float(ckpt.get("conf_threshold", 0.6))
    policy_path = MODEL_DIR / "abstention_policy.json"
    _ACCEPTANCE_THRESHOLDS = json.loads(policy_path.read_text(encoding="utf-8")) if policy_path.exists() else {}
    ensemble_path = MODEL_DIR / "ensemble.json"
    if ensemble_path.is_file():
        config = json.loads(ensemble_path.read_text(encoding="utf-8"))
        second = torch.load(MODEL_DIR / config["candidate"], map_location="cpu", weights_only=True)
        if second["classes"] != classes or second["model_name"] != ckpt["model_name"] or second.get("image_size",224) != size:
            raise ValueError("Ensemble checkpoint metadata mismatch")
        other = timm.create_model(second["model_name"], pretrained=False, num_classes=len(classes))
        other.load_state_dict(second["state_dict"])
        other.eval()
        _SECOND_MODEL = other
        _ACCEPTANCE_THRESHOLDS = config["thresholds"]
    _TORCH_MODEL = model

def model_loaded():
    return _TORCH_MODEL is not None

def diagnoses_enabled():
    path = MODEL_DIR / "deployment_status.json"
    return bool(path.exists() and json.loads(path.read_text(encoding="utf-8")).get("diagnoses_enabled", False))

def predict_disease(img):
    import torch
    if not model_loaded():
        raise RuntimeError("Model has not been loaded at startup")
    if not diagnoses_enabled():
        return {"status":"uncertain", "class_name":None, "confidence":0.0,
                "margin":0.0, "top3":[], "reason":"validation_required"}
    with torch.no_grad():
        x = _TORCH_TF(ImageOps.exif_transpose(img).convert("RGB")).unsqueeze(0)
        probs = torch.softmax(_TORCH_MODEL(x)[0], dim=0)
        if _SECOND_MODEL is not None:
            probs = (probs + torch.softmax(_SECOND_MODEL(x)[0], dim=0)) / 2
    values, indices = probs.topk(min(3,len(_TORCH_CLASSES)))
    confidence = float(values[0])
    margin = confidence - float(values[1]) if len(values)>1 else confidence
    name = _TORCH_CLASSES[int(indices[0])]
    threshold = max(_THRESHOLD, _ACCEPTANCE_THRESHOLDS.get(name, 1.0))
    status = "uncertain" if confidence < threshold or margin < MARGIN_MIN else ("healthy" if name == "healthy" else "disease")
    return {"status":status,"class_name":None if status=="uncertain" else name,"confidence":round(confidence,4),"margin":round(margin,4),"top3":[{"class":_TORCH_CLASSES[int(i)],"confidence":round(float(v),4)} for v,i in zip(values,indices)]}

_TORCH_MODEL = None
_TORCH_CLASSES = None
_TORCH_TF = None
_THRESHOLD = 0.6

_ACCEPTANCE_THRESHOLDS = {}

_SECOND_MODEL = None
