import json
from backend import model

def test_missing_release_status_withholds_diagnoses(tmp_path, monkeypatch):
    monkeypatch.setattr(model, "MODEL_DIR", tmp_path)
    assert not model.diagnoses_enabled()

def test_disabled_release_withholds_diagnoses(tmp_path, monkeypatch):
    (tmp_path / "deployment_status.json").write_text(json.dumps({"diagnoses_enabled": False}))
    monkeypatch.setattr(model, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(model, "_TORCH_MODEL", object())
    result = model.predict_disease(None)
    assert result["status"] == "uncertain"
    assert result["reason"] == "validation_required"
    assert result["class_name"] is None

def test_explicit_release_flag(tmp_path, monkeypatch):
    (tmp_path / "deployment_status.json").write_text(json.dumps({"diagnoses_enabled": True}))
    monkeypatch.setattr(model, "MODEL_DIR", tmp_path)
    assert model.diagnoses_enabled()
