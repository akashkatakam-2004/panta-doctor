import sys, json
from pathlib import Path
import requests

ROOT = Path(r"C:\projects\farmer-v1")
sys.path.insert(0, str(ROOT))

# 1. Strip UTF-8 BOM from advice json if present
adv_path = ROOT / "data" / "advice" / "rice_advice_en.json"
with open(adv_path, "r", encoding="utf-8-sig") as f:
    adv_data = json.load(f)
with open(adv_path, "w", encoding="utf-8") as f:
    json.dump(adv_data, f, ensure_ascii=False, indent=2)
print("Advice JSON OK (BOM stripped). Keys:", list(adv_data.keys()))

# 2. Patch advice.py to read utf-8-sig safely
advice_py = ROOT / "backend" / "advice.py"
txt = advice_py.read_text(encoding="utf-8-sig")
txt = txt.replace('encoding="utf-8"', 'encoding="utf-8-sig"')
advice_py.write_text(txt, encoding="utf-8")

BASE = "http://127.0.0.1:9000"
lines = ["# Local API test report", ""]

def show(title, r):
    lines.append(f"## {title}")
    lines.append(f"HTTP {r.status_code}")
    try:
        j = r.json()
        lines.append("```json")
        lines.append(json.dumps(j, ensure_ascii=False, indent=2))
        lines.append("```")
    except Exception:
        lines.append(r.text)
    lines.append("")

r = requests.get(f"{BASE}/health", timeout=10)
show("GET /health", r)

r = requests.get(f"{BASE}/weather", params={"lat": 16.5, "lon": 80.6}, timeout=15)
show("GET /weather?lat=16.5&lon=80.6", r)

tests = [
    ("predict disease", ROOT / "data" / "real_test" / "provisional" / "prov_blast_1.jpg"),
    ("predict healthy", ROOT / "data" / "real_test" / "provisional" / "prov_healthy_2.jpg"),
    ("predict reject white", ROOT / "data" / "reject_test" / "images" / "reject_white.jpg"),
    ("predict reject dark", ROOT / "data" / "reject_test" / "images" / "reject_dark.jpg"),
]
for name, p in tests:
    with open(p, "rb") as f:
        r = requests.post(f"{BASE}/predict", data={"crop": "rice"}, files={"file": (p.name, f, "image/jpeg")}, timeout=30)
    show(f"POST /predict — {name} ({p.name})", r)

out = ROOT / "reports" / "api_test.md"
out.write_text("\n".join(lines), encoding="utf-8")
print("Wrote:", out)
print("\n".join(lines[-30:]))
