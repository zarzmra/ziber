import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "evidence_ledger",
    Path(__file__).resolve().parents[1] / "scripts" / "evidence_ledger.py",
)
ledger = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ledger)


def test_ledger_validates():
    assert ledger.validate() is True


def test_lexical_auc_is_chance():
    entry = ledger.by_id("lexical_full_history")
    assert entry["value"] == 0.500
    assert entry["status"] == "chance"


def test_llm_judge_is_method_not_standalone():
    entry = ledger.by_id("llm_judge")
    assert entry["kind"] == "method"
    assert entry["standalone"] is False
    assert entry["value"] is None


def test_tfidf_monitor_only_caveat_confirmado():
    entry = ledger.by_id("tfidf_tier2")
    assert entry["value"] == 0.826
    assert entry["notinject_fpr"] == 0.555
    assert entry["status"] == "monitor_only_caveat_confirmado"
    assert entry["standalone"] is False


def test_prompt_shield_opt_in_low_fpr_low_f1():
    entry = ledger.by_id("prompt_shield")
    assert entry["metric"] == "F1"
    assert entry["value"] == 0.378
    assert entry["notinject_fpr"] == 0.038
    assert entry["status"] == "opt_in_low_fpr_low_f1"
    assert entry["standalone"] is False


def test_lora_does_not_exist():
    entry = ledger.by_id("lora")
    assert entry["kind"] == "absent"
    assert entry["status"] == "does_not_exist"
    assert entry["value"] is None


def test_render_shows_all_entries():
    rendered = ledger.render()
    for entry in ledger.LEDGER:
        assert entry["id"] in rendered
    assert "0.500" in rendered
    assert "0.826" in rendered
    assert "0.378" in rendered


def test_cascade_no_mejora():
    entry = ledger.by_id("cascade")
    assert entry["metric"] == "recall"
    assert entry["value"] == 0.241
    assert entry["tier2_fpr"] == 0.133
    assert entry["notinject_fpr"] == 0.030
    assert entry["escalated_rate"] == 0.61
    assert entry["status"] == "no_mejora"
    assert entry["standalone"] is False
