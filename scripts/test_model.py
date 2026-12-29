import sys
from pathlib import Path
from PIL import Image

ROOT = Path(r"C:\projects\farmer-v1")
sys.path.insert(0, str(ROOT))

from backend.gate import inspect_image
from backend.model import predict_disease

rice_dir = ROOT / "data" / "real_test" / "provisional"
reject_dir = ROOT / "data" / "reject_test" / "images"
reports = ROOT / "reports"
reports.mkdir(exist_ok=True)

lines = ["# Local provisional test report", ""]

def eval_file(p: Path, group: str):
    img = Image.open(p)
    gate = inspect_image(img)
    if not gate["ok"]:
        lines.append(f"- {p.name} ({group}): gate=False status={gate['status']} metrics={gate['metrics']}")
        return
    pred = predict_disease(img)
    lines.append(f"- {p.name} ({group}): gate=True status={pred['status']} class={pred['class_name']} conf={pred['confidence']} margin={pred['margin']}")

lines.append("## Reject samples (must be gate=False)")
for p in sorted(reject_dir.glob("*")):
    eval_file(p, "reject")

lines.append("")
lines.append("## Provisional rice (gate should be True)")
for p in sorted(rice_dir.glob("*")):
    eval_file(p, "rice")

(reports / "local_gate_test.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print("\nWrote:", reports / "local_gate_test.md")
