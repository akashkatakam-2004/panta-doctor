from backend.advice import get_advice_for_class
import pytest

@pytest.mark.parametrize("key", ["blast","brown_spot","sheath_blight","tungro","leaf_smut","healthy"])
def test_bilingual_guidance(key):
    guide = get_advice_for_class(key)["guide"]
    for lang in ("en","te"):
        assert guide["cause_"+lang] and guide["check_"+lang]
        assert guide["advice_"+lang]
    assert any("\u0c00" <= c <= "\u0c7f" for c in guide["cause_te"])
    if key not in {"healthy","leaf_smut"}:
        assert guide["reference"].startswith("https://icar-nrri.in/")
    assert not guide["expert_reviewed"]
