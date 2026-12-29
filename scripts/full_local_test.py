import json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(r"C:\projects\farmer-v1")
sys.path.insert(0, str(ROOT))

results = []
def check(name, ok, detail=""):
    results.append((name, bool(ok), str(detail)))
    print(("PASS" if ok else "FAIL"), "-", name, ("| "+str(detail) if detail else ""))

# 1 folders
req_dirs = ["data/advice","data/real_test/provisional","data/reject_test/images",
            "models/rice_classifier","training","scripts","backend","frontend","reports"]
missing = [d for d in req_dirs if not (ROOT/d).exists()]
check("required folders exist", not missing, f"missing={missing}")

# 2 i18n test
r = subprocess.run([sys.executable, str(ROOT/"frontend/test_i18n.py")],
                   capture_output=True, text=True)
check("frontend/test_i18n.py PASS", r.returncode == 0, (r.stdout+r.stderr).strip())

# 3 advice JSON clean safe state
adv_text = (ROOT/"data/advice/rice_advice_en.json").read_text(encoding="utf-8")
adv = json.loads(adv_text)
need_keys = {"blast","brown_spot","healthy","leaf_smut","sheath_blight","tungro"}
check("advice keys 6 present", need_keys.issubset(adv.keys()), f"keys={list(adv.keys())}")
check("all expert_reviewed False", all(v.get("expert_reviewed") is False for v in adv.values()))
check("all advice arrays empty", all(v.get("advice_en")==[] and v.get("advice_te")==[] for v in adv.values()))
check("no chemicals in advice json", not re.search(r"(?i)(tebuconazole|propiconazole|nativo|g/acre|ml/acre|nitrogenbalanceadvice|rendered below)", adv_text))
expected_display = {
    "blast": "\u0c05\u0c17\u0c4d\u0c17\u0c3f \u0c24\u0c46\u0c17\u0c41\u0c32\u0c41",
    "brown_spot": "\u0c06\u0c15\u0c41\u0c2e\u0c1a\u0c4d\u0c1a \u0c24\u0c46\u0c17\u0c41\u0c32\u0c41",
    "healthy": "\u0c06\u0c30\u0c4b\u0c17\u0c4d\u0c2f\u0c15\u0c30\u0c2e\u0c48\u0c28 \u0c06\u0c15\u0c41",
    "leaf_smut": "\u0c06\u0c15\u0c41 \u0c2e\u0c1a\u0c4d\u0c1a \u0c24\u0c46\u0c17\u0c41\u0c32\u0c41",
    "sheath_blight": "\u0c2a\u0c4a\u0c30 \u0c24\u0c46\u0c17\u0c41\u0c32\u0c41",
    "tungro": "\u0c1f\u0c41\u0c02\u0c17\u0c4d\u0c30\u0c4b \u0c24\u0c46\u0c17\u0c41\u0c32\u0c41"
}
check("display_te exact", all(adv[k]["display_te"] == expected_display[k] for k in need_keys))

# 4 advice.py returns empty arrays + no chemicals
from backend.advice import get_advice_for_class
b = get_advice_for_class("Blast")
s = get_advice_for_class("Sheath blight")
check("advice.py Blast empty", b and b["advice_en"]==[] and b["advice_te"]==[], b)
check("advice.py Sheath empty", s and s["advice_en"]==[] and s["advice_te"]==[], s)

# 5 weather direct mock clean Telugu
import backend.weather as w
orig_get = w.requests.get
class FakeR:
    def raise_for_status(self): pass
    def json(self):
        return {"current":{"temperature_2m":28.7,"relative_humidity_2m":50,"weather_code":1,"wind_speed_10m":8.3}}
w.requests.get = lambda *a, **k: FakeR()
wres = w.get_weather(16.5, 80.6)
w.requests.get = orig_get
exp_cond = "\u0c0e\u0c15\u0c4d\u0c15\u0c41\u0c35\u0c17\u0c3e \u0c38\u0c4d\u0c2a\u0c37\u0c4d\u0c1f\u0c02\u0c17\u0c3e"
check("weather cond exact Telugu", wres["condition_te"] == exp_cond, ascii(wres.get("condition_te")))
check("weather summary has Telugu + no mojibake",
      "\u0c24\u0c47\u0c2e 50%" in wres["summary_te"] and not re.search(r"[\u0600-\u06FF\u0900-\u097F\u0C80-\u0CFF\uAC00-\uD7AF\u4E00-\u9FFF]", wres["summary_te"]),
      ascii(wres.get("summary_te")))
check("weather attribution exact", wres.get("attribution") == "Weather data by Open-Meteo.com")

# 6 gate test
from backend.gate import inspect_image
reject_files = [p for p in (ROOT/"data/reject_test/images").glob("*") if p.suffix.lower() in {".jpg",".jpeg",".png",".webp"}]
rej_ok = all(not inspect_image(Image.open(p))["ok"] for p in reject_files)
check(f"gate rejects {len(reject_files)} reject samples", rej_ok)
prov_files = [p for p in (ROOT/"data/real_test/provisional").glob("*") if p.suffix.lower() in {".jpg",".jpeg",".png",".webp"}]
prov_ok = all(inspect_image(Image.open(p))["ok"] for p in prov_files)
check(f"gate accepts {len(prov_files)} provisional rice samples", prov_ok)

# 7 model test
from backend.model import predict_disease
p1 = predict_disease(Image.open(ROOT/"data/real_test/provisional/prov_Blast_1.jpg"))
p2 = predict_disease(Image.open(ROOT/"data/real_test/provisional/prov_Healthy_2.jpg"))
check("model blast -> disease Blast >=0.60", p1["status"]=="disease" and p1["class_name"]=="Blast" and p1["confidence"]>=0.60, p1)
check("model healthy -> healthy", p2["status"]=="healthy" and p2["class_name"]=="Healthy", p2)

# 8 API test via uvicorn on port 9010
import requests
proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "9010"],
                        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
up = False
for _ in range(60):
    try:
        if requests.get("http://127.0.0.1:9010/health", timeout=2).status_code == 200:
            up = True; break
    except Exception: pass
    time.sleep(1)
check("server starts on port 9010", up)
try:
    if up:
        r = requests.get("http://127.0.0.1:9010/health"); j=r.json()
        check("GET /health", r.status_code==200 and j.get("ok") is True, j)
        r = requests.get("http://127.0.0.1:9010/weather", params={"lat":16.5,"lon":80.6}, timeout=20); j=r.json()
        check("GET /weather attribution", j.get("attribution")=="Weather data by Open-Meteo.com", ascii(j))
        with open(ROOT/"data/real_test/provisional/prov_Blast_1.jpg","rb") as f:
            r = requests.post("http://127.0.0.1:9010/predict", data={"crop":"rice"}, files={"file":("prov_Blast_1.jpg", f, "image/jpeg")}, timeout=60)
        j = r.json()
        check("POST /predict disease blast + safe empty advice",
              r.status_code==200 and j.get("status")=="disease" and j.get("disease_key")=="blast" and j.get("display_te")=="\u0c05\u0c17\u0c4d\u0c17\u0c3f \u0c24\u0c46\u0c17\u0c41\u0c32\u0c41" and j.get("advice_en")==[] and j.get("advice_te")==[],
              ascii(j))
        with open(ROOT/"data/reject_test/images/reject_white.jpg","rb") as f:
            r = requests.post("http://127.0.0.1:9010/predict", data={"crop":"rice"}, files={"file":("reject_white.jpg", f, "image/jpeg")}, timeout=60)
        j = r.json()
        check("POST /predict reject_white -> non_rice no advice",
              j.get("status")=="non_rice" and j.get("advice_en")==[] and j.get("advice_te")==[], ascii(j))
        with open(ROOT/"data/reject_test/images/reject_dark.jpg","rb") as f:
            r = requests.post("http://127.0.0.1:9010/predict", data={"crop":"rice"}, files={"file":("reject_dark.jpg", f, "image/jpeg")}, timeout=60)
        j = r.json()
        check("POST /predict reject_dark -> blurry_or_dark no advice",
              j.get("status")=="blurry_or_dark" and j.get("advice_en")==[] and j.get("advice_te")==[], ascii(j))
        r = requests.get("http://127.0.0.1:9010/")
        check("GET / serves frontend with i18n", r.status_code==200 and "PD_I18N" in r.text and "data-i18n" in r.text)
finally:
    try:
        proc.terminate(); proc.wait(timeout=10)
    except Exception:
        try: proc.kill()
        except Exception: pass

failed = [x for x in results if not x[1]]
print(f"\nSUMMARY: {len(results)-len(failed)}/{len(results)} passed")
sys.exit(0 if not failed else 1)
