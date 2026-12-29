import io
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from backend.gate import inspect_image
from backend.model import predict_disease, load_torch_model_once, model_loaded, diagnoses_enabled
from backend.advice import get_advice_for_class
from backend.weather import get_weather
from backend.experimental import DIR as SCANNER_DIR, load_experimental, experimental_loaded, suggest

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"

class UTF8JSONResponse(JSONResponse):
    media_type = "application/json; charset=utf-8"

app = FastAPI(title="Panta Doctor Local", default_response_class=UTF8JSONResponse)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

FOOTER_EN = "Confirm with your local agriculture officer / KVK."
FOOTER_TE = "\u0c26\u0c2f\u0c1a\u0c47\u0c38\u0c3f \u0c2e\u0c40 \u0c38\u0c4d\u0c25\u0c3e\u0c28\u0c3f\u0c15 \u0c35\u0c4d\u0c2f\u0c35\u0c38\u0c3e\u0c2f \u0c05\u0c27\u0c3f\u0c15\u0c3e\u0c30\u0c3f / KVK \u0c24\u0c4b \u0c28\u0c3f\u0c30\u0c4d\u0c27\u0c3e\u0c30\u0c3f\u0c02\u0c1a\u0c41\u0c15\u0c4b\u0c02\u0c21\u0c3f."

@app.on_event("startup")
def startup():
    load_torch_model_once()
    load_experimental()

@app.get("/health")
def health():
    return {"ok": model_loaded(), "model_loaded": model_loaded(),
            "diagnoses_enabled": diagnoses_enabled(), "experimental_available": experimental_loaded(),
            "scanner":SCANNER_DIR.name, "app": "Panta Doctor local"}

@app.post("/predict")
async def predict(file: UploadFile = File(...), crop: str = Form("rice"), experimental: bool = Form(False)):
    def invalid(en, te):
        return UTF8JSONResponse({"status":"error", "message_en":en, "message_te":te,
            "footer_en":FOOTER_EN,"footer_te":FOOTER_TE},status_code=400)

    if crop.strip().lower() not in {"rice","paddy","వరి","రైస్"}:
        return invalid("Only rice is supported.", "వరి పంట మాత్రమే అందుబాటులో ఉంది.")
    raw = await file.read(15*1024*1024+1)
    if len(raw) > 15*1024*1024:
        return invalid("Choose a photo under 15 MB.", "15 MB కంటే చిన్న ఫోటో ఎంచుకోండి.")
    try:
        img = Image.open(io.BytesIO(raw))
        if img.width*img.height > 25000000:
            return invalid("Choose a smaller photo.", "చిన్న ఫోటో ఎంచుకోండి.")
        img.load()
        gate = inspect_image(img)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return invalid("Cannot read this photo.", "ఈ ఫోటో చదవలేకపోయాం.")
    base = {"disease_key":None, "advice_en":[], "advice_te":[], "uncertain":True,
            "footer_en":FOOTER_EN, "footer_te":FOOTER_TE}
    if not gate["ok"]:
        return dict(base,status=gate["status"],message_en=gate["reason_en"],
                    message_te=gate["reason_te"],metrics=gate["metrics"])
    if experimental:
        from starlette.concurrency import run_in_threadpool
        result = await run_in_threadpool(suggest,img)
        if not result:
            return dict(base,status="uncertain",reason="experimental_no_match",
                        message_en=FOOTER_EN,message_te=FOOTER_TE)
        return format_matches(result,base)
    pred = predict_disease(img)
    if pred["status"] == "uncertain":
        if pred.get("reason") == "validation_required":
            return {"status":"uncertain","reason":"validation_required","disease_key":None,
                    "display_en":None,"display_te":None,"confidence":0.0,"advice_en":[],"advice_te":[],
                    "message_en":"This model needs further validation before it can identify diseases. Please consult your local agriculture officer.",
                    "message_te":"వ్యాధిని గుర్తించే ముందు ఈ మోడల్‌కు మరింత ధృవీకరణ అవసరం. స్థానిక వ్యవసాయ అధికారిని సంప్రదించండి.",
                    "footer_en":FOOTER_EN,"footer_te":FOOTER_TE}
        return {"status":"uncertain","disease_key":None,"display_en":None,"display_te":None,
                "confidence":pred["confidence"],"margin":pred["margin"],"top3":pred["top3"],
                "message_en":"Unable to identify clearly. Retake in daylight or contact your local agriculture officer.",
                "message_te":"\u0c16\u0c1a\u0c4d\u0c1a\u0c3f\u0c24\u0c02\u0c17\u0c3e \u0c17\u0c41\u0c30\u0c4d\u0c24\u0c3f\u0c02\u0c1a\u0c32\u0c47\u0c15\u0c2a\u0c4b\u0c2f\u0c3e\u0c2e\u0c41. \u0c2a\u0c17\u0c1f\u0c3f \u0c35\u0c46\u0c32\u0c41\u0c24\u0c41\u0c30\u0c41\u0c32\u0c4b \u0c2e\u0c33\u0c4d\u0c32\u0c40 \u0c2b\u0c4b\u0c1f\u0c4b \u0c24\u0c40\u0c2f\u0c02\u0c21\u0c3f \u0c32\u0c47\u0c26\u0c3e \u0c38\u0c4d\u0c25\u0c3e\u0c28\u0c3f\u0c15 \u0c35\u0c4d\u0c2f\u0c35\u0c38\u0c3e\u0c2f \u0c05\u0c27\u0c3f\u0c15\u0c3e\u0c30\u0c3f\u0c28\u0c3f \u0c38\u0c02\u0c2a\u0c4d\u0c30\u0c26\u0c3f\u0c02\u0c1a\u0c02\u0c21\u0c3f.",
                "advice_en":[],"advice_te":[],"source":"","footer_en":FOOTER_EN,"footer_te":FOOTER_TE}
    adv = get_advice_for_class(pred["class_name"])
    if not adv:
        return {"status":"uncertain","disease_key":None,"confidence":pred["confidence"],
                "message_en":"Advice mapping missing. Contact agriculture officer.",
                "message_te":"\u0c38\u0c32\u0c39\u0c3e \u0c35\u0c3f\u0c35\u0c30\u0c3e\u0c32\u0c41 \u0c05\u0c02\u0c26\u0c41\u0c2c\u0c3e\u0c1f\u0c41\u0c32\u0c4b \u0c32\u0c47\u0c35\u0c41. \u0c35\u0c4d\u0c2f\u0c35\u0c38\u0c3e\u0c2f \u0c05\u0c27\u0c3f\u0c15\u0c3e\u0c30\u0c3f\u0c28\u0c3f \u0c38\u0c02\u0c2a\u0c4d\u0c30\u0c26\u0c3f\u0c02\u0c1a\u0c02\u0c21\u0c3f.",
                "advice_en":[],"advice_te":[],"footer_en":FOOTER_EN,"footer_te":FOOTER_TE}
    return {"status":pred["status"],"disease_key":adv["disease_key"],"guide":adv["guide"],
            "display_en":adv["display_en"],"display_te":adv["display_te"],
            "confidence":pred["confidence"],"margin":pred["margin"],"top3":pred["top3"],
            "advice_en":adv["advice_en"],"advice_te":adv["advice_te"],
            "source":adv.get("source",""),"reference":adv.get("reference",""),
            "footer_en":FOOTER_EN,"footer_te":FOOTER_TE}

def format_matches(result, base):
    name = result["name"]
    strong = result["passed_filter"] and name != "healthy"
    matches = []
    for key in result["matches"]:
        item = get_advice_for_class(key)
        if item:
            if key == "healthy":
                item.update(display_en="Can disease be ruled out?", display_te="వ్యాధి లేదని చెప్పగలమా?")
            matches.append(dict(key=key,display_en=item["display_en"],
                                display_te=item["display_te"],guide=item["guide"]))
    if not matches:
        return dict(base,status="uncertain",message_en=FOOTER_EN,message_te=FOOTER_TE)
    base = dict(base, library=[m for m in matches[3:] if m["key"] != "healthy"])
    matches = matches[:3]
    if strong:
        return dict(base,status="experimental",suggested_key=name,matches=matches,
                    passed_research_filter=True,display_en=matches[0]["display_en"],
                    display_te=matches[0]["display_te"],
                    message_en="Possible match only. Confirm with an agriculture officer before treatment.",
                    message_te="ఇది సాధ్యమైన పోలిక మాత్రమే. చికిత్సకు ముందు వ్యవసాయ అధికారితో నిర్ధారించుకోండి.")
    return dict(base,status="review",matches=matches,passed_research_filter=False,
                display_en="Compare these possible matches",display_te="ఈ పోలికలను పరిశీలించండి",
                message_en="No reliable diagnosis. Disease cannot be ruled out. Open a guide to compare symptoms before contacting your KVK.",
                message_te="వ్యాధి లేదని చెప్పలేం. క్రింది వివరాలను తెరిచి లక్షణాలను పోల్చి కృషి విజ్ఞాన కేంద్రాన్ని సంప్రదించండి.")


@app.get("/weather")
def weather(lat: float = Query(...,ge=-90,le=90), lon: float = Query(...,ge=-180,le=180)):
    res = get_weather(lat, lon)
    if not res.get("ok"):
        return {"ok":False,"weather_unavailable":True,
                "message_te":"\u0c35\u0c3e\u0c24\u0c3e\u0c35\u0c30\u0c23 \u0c38\u0c2e\u0c3e\u0c1a\u0c3e\u0c30\u0c02 \u0c2a\u0c4d\u0c30\u0c38\u0c4d\u0c24\u0c41\u0c24\u0c02 \u0c05\u0c02\u0c26\u0c41\u0c2c\u0c3e\u0c1f\u0c41\u0c32\u0c4b \u0c32\u0c47\u0c26\u0c41.",
                "message_en":"Weather unavailable right now.",
                "attribution":res.get("attribution","Weather data by Open-Meteo.com")}
    return res

app.mount("/", StaticFiles(directory=str(FRONTEND), html=True), name="frontend")
