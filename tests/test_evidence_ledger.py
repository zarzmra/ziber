import json
from pathlib import Path

import pytest

from scripts import evidence_ledger as ledger

ROOT = Path(__file__).resolve().parents[1]


def entry(entry_id="a", value=0.5, status="measured"):
    return {"id": entry_id, "metric": "AUC", "value": value,
            "status": status, "source": "scripts/x.py"}


def test_values_come_from_the_result_files(tmp_path):
    (tmp_path / "r.json").write_text(json.dumps({"x": {"auc": 0.25}}))
    built = ledger.build(tmp_path, [("a", "AUC", "r.json", ("x", "auc"), "s.py")],
                         [("b", "retired", "t.py")])
    assert [e["value"] for e in built] == [0.25, None]
    assert "| a | AUC | 0.250 |" in ledger.render(built)


@pytest.mark.parametrize("bad", [
    [entry(), entry()],
    [entry(value=1.5)],
    [entry(value=None)],
    [entry(status="retired")],
])
def test_validate_rejects_inconsistent_ledgers(bad):
    with pytest.raises(ValueError):
        ledger.validate(bad)


def test_repo_ledger_builds_and_its_sources_exist():
    built = ledger.build()
    ledger.validate(built)
    assert all((ROOT / e["source"]).is_file() for e in built)
