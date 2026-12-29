import json, re, sys, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JS = ROOT / "i18n.js"
text = JS.read_text(encoding="ascii")
m = re.match(r"^\s*window\.PD_I18N\s*=\s*(\{.*\});\s*$", text, re.S)
if not m:
    print("FAIL: i18n.js must be window.PD_I18N = { ... };")
    sys.exit(1)
data = json.loads(m.group(1))
te = data["te"]; en = data["en"]

required = {
    "subtitle": ("\u0c35\u0c30\u0c3f \u0c30\u0c4b\u0c17\u0c3e\u0c32 \u0c17\u0c41\u0c30\u0c4d\u0c24\u0c3f\u0c02\u0c2a\u0c41", "Rice disease check"),
    "heading": ("\u0c2b\u0c4b\u0c1f\u0c4b \u0c24\u0c40\u0c2f\u0c02\u0c21\u0c3f", "Take a photo"),
    "tip": ("\u0c06\u0c15\u0c41\u0c28\u0c41 \u0c26\u0c17\u0c4d\u0c17\u0c30\u0c17\u0c3e, \u0c38\u0c4d\u0c2a\u0c37\u0c4d\u0c1f\u0c02\u0c17\u0c3e, \u0c2a\u0c17\u0c1f\u0c3f \u0c35\u0c46\u0c32\u0c41\u0c24\u0c41\u0c30\u0c41\u0c32\u0c4b \u0c2b\u0c4b\u0c1f\u0c4b \u0c24\u0c40\u0c2f\u0c02\u0c21\u0c3f.", "Take a close, clear photo of the leaf in daylight."),
    "warning": ("\u0c2e\u0c38\u0c15\u0c17\u0c3e \u0c32\u0c47\u0c26\u0c3e \u0c1a\u0c40\u0c15\u0c1f\u0c3f\u0c17\u0c3e \u0c09\u0c28\u0c4d\u0c28 \u0c2b\u0c4b\u0c1f\u0c4b \u0c35\u0c3e\u0c21\u0c15\u0c02\u0c21\u0c3f.", "Do not use blurry or dark photos."),
    "take": ("\u0c2b\u0c4b\u0c1f\u0c4b \u0c24\u0c40\u0c2f\u0c02\u0c21\u0c3f", "Take photo"),
    "choose": ("\u0c2b\u0c4b\u0c1f\u0c4b \u0c0e\u0c02\u0c1a\u0c41\u0c15\u0c4b\u0c02\u0c21\u0c3f", "Choose photo"),
    "voice": ("\u0c35\u0c3e\u0c2f\u0c3f\u0c38\u0c4d \u0c35\u0c3e\u0c21\u0c02\u0c21\u0c3f", "Use voice"),
    "weather": ("\u0c35\u0c3e\u0c24\u0c3e\u0c35\u0c30\u0c23\u0c02 \u0c1a\u0c42\u0c21\u0c02\u0c21\u0c3f", "Check weather"),
}
errors = []
for k, (et, ee) in required.items():
    if te.get(k) != et: errors.append(f"te.{k} mismatch: {te.get(k)!r}")
    if en.get(k) != ee: errors.append(f"en.{k} mismatch: {en.get(k)!r}")

if set(te.keys()) != set(en.keys()):
    errors.append("key mismatch between te and en")

placeholder_re = re.compile(r"\{[a-zA-Z0-9_]+\}")
for k, v in te.items():
    vals = v if isinstance(v, list) else [v]
    for s in vals:
        if not isinstance(s, str): continue
        cleaned = placeholder_re.sub("", s)
        for ch in cleaned:
            if ch in ("\u200c", "\u200d") or ch.isspace(): continue
            if unicodedata.category(ch).startswith("L"):
                if not (0x0C00 <= ord(ch) <= 0x0C7F):
                    errors.append(f"non-Telugu letter in te.{k}: {ch!r} U+{ord(ch):04X}")
                    break

if errors:
    print("FAIL:")
    for e in errors: print(" -", e)
    sys.exit(1)
print("PASS: exact required strings present; all te letters Telugu; key parity OK")
