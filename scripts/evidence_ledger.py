"""Evidence ledger: what is measured, what was retired, what does not exist.

Measured values are read from the JSON files that the evaluation scripts
write, never typed here. Retired entries carry no value; the reasons are
in evaluation/AUDIT.md.

Stdlib only. Run: python scripts/evidence_ledger.py
"""

from __future__ import annotations

import json
from pathlib import Path

EVALUATION = Path(__file__).resolve().parents[1] / "evaluation"

# id, metric, result file, path inside it, script that writes it
MEASURED = (
    ("tfidf_tier2_templated", "AUC", "tier2_tfidf.json",
     ("tier2_tfidf_auc",), "scripts/tier2_tfidf_eval.py"),
    ("piguard_notinject", "FPR", "rapids_cascade.json",
     ("verifiers", "piguard", "notinject", "fpr_stage2_alone"),
     "scripts/eval_rapids_cascade.py"),
    ("nokast_notinject", "FPR", "nokast.json",
     ("notinject", "0.7", "fpr"), "scripts/eval_nokast.py"),
    ("nokast_deepset", "F1", "nokast.json",
     ("deepset_test", "0.7", "f1"), "scripts/eval_nokast.py"),
    ("rapids_cascade_piguard_notinject", "FPR", "rapids_cascade.json",
     ("verifiers", "piguard", "notinject", "fpr"),
     "scripts/eval_rapids_cascade.py"),
)
# id, status, script
UNMEASURED = (
    ("full_history", "retired: input data not in the repo", "scripts/full_history_auc.py"),
    ("tfidf_tier2_notinject", "retired: script could not run", "scripts/tier2_notinject_fpr.py"),
    ("prompt_shield", "retired: checkpoint not recorded", "scripts/eval_prompt_shield.py"),
    ("cascade", "retired: script could not run", "scripts/eval_cascade.py"),
    ("unidirectional_cascade", "retired: no script", "src/cascade.py"),
    ("lora", "does not exist: training script never run", "scripts/train_lora.py"),
)


def build(directory=EVALUATION, measured=MEASURED, unmeasured=UNMEASURED):
    ledger = []
    for entry_id, metric, filename, keys, source in measured:
        value = json.loads((Path(directory) / filename).read_text())
        for key in keys:
            value = value[key]
        ledger.append({"id": entry_id, "metric": metric, "value": value,
                       "status": "measured", "source": source})
    for entry_id, status, source in unmeasured:
        ledger.append({"id": entry_id, "metric": None, "value": None,
                       "status": status, "source": source})
    return ledger


def validate(ledger):
    ids = [entry["id"] for entry in ledger]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ledger ids")
    for entry in ledger:
        measured = entry["status"] == "measured"
        if measured != (entry["value"] is not None):
            raise ValueError(f"{entry['id']}: only measured entries carry a value")
        if measured and not 0.0 <= entry["value"] <= 1.0:
            raise ValueError(f"{entry['id']}: value out of range")


def render(ledger):
    lines = ["| id | metric | value | status | source |", "|---|---|---:|---|---|"]
    for e in ledger:
        value = "-" if e["value"] is None else f"{e['value']:.3f}"
        lines.append(f"| {e['id']} | {e['metric'] or '-'} | {value} | "
                     f"{e['status']} | {e['source']} |")
    return "\n".join(lines)


def main():
    ledger = build()
    validate(ledger)
    print(render(ledger))


if __name__ == "__main__":
    main()
