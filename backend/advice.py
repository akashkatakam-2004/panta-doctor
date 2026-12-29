import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ADVICE_PATH = ROOT / "data" / "advice" / "rice_advice_en.json"
CLASS_TO_KEY = {
    **{key:key for key in ("bacterial_leaf_blight","hispa","leaf_scald","narrow_brown_leaf_spot")},
    "blast": "blast", "brown spot": "brown_spot", "brown_spot": "brown_spot",
    "healthy": "healthy", "leaf smut": "leaf_smut", "leaf_smut": "leaf_smut",
    "rice tungro": "tungro", "tungro": "tungro", "sheath blight": "sheath_blight",
    "sheath_blight": "sheath_blight",
}
CHEM_RE = re.compile(r"(?i)(tebuconazole|trifloxystrobin|nativo|propiconazole|hexaconazole|streptomycin|tetracycline|copper oxychloride|g/acre|ml/acre|kg/acre|mop)")

def load_advice():
    with open(ADVICE_PATH, "r", encoding="utf-8-sig") as f:
        return json.load(f)

def get_advice_for_class(class_name: str):
    data = load_advice()
    key = CLASS_TO_KEY.get(str(class_name).strip().lower())
    if not key or key not in data:
        return None
    item = dict(data[key])
    reviewed = bool(item.get("expert_reviewed", False))
    ae = list(item.get("advice_en") or [])
    at = list(item.get("advice_te") or [])
    if not reviewed:
        ae = [x for x in ae if not CHEM_RE.search(str(x))]
        at = [x for x in at if not CHEM_RE.search(str(x))]
    return {
        "disease_key": key,
        "guide": {field: item.get(field, "") for field in (
            "cause_en", "cause_te", "check_en", "check_te", "advice_en", "advice_te",
            "source", "reference", "vector_reference", "expert_reviewed"
        )} | {"advice_en": ae, "advice_te": at},
        "display_en": item.get("display_en", ""),
        "display_te": item.get("display_te", ""),
        "advice_en": ae,
        "advice_te": at,
        "chemical_advice_pending_review": item.get("chemical_advice_pending_review", []),
        "expert_reviewed": reviewed,
        "review_date": item.get("review_date"),
        "approved_by": item.get("approved_by"),
        "source": item.get("source", ""),
        "reference": item.get("reference", ""),
    }
