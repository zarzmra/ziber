"""Evidence ledger for ziber v0.5.4 (deterministic, no AI).

One place that says what is actually measured, what is only a method,
and what does not exist -- so no claim is read as stronger than it is:

- lexical / heuristic layer, full-history pooling: AUC 0.500 (chance).
- LLM judge: a method/probe only, NOT a standalone detector and with
  no standalone AUC claim in this ledger.
- TF-IDF (Tier-2): AUC 0.826 offline, but NotInject FPR 0.555 (v0.5.2):
  caveat confirmado, NO promover a bloqueo; solo monitor (RAG largo).
- prompt-shield (v0.5.3): opt-in, NotInject FPR 0.038, deepset F1
  0.378. Lowest hard-benign FPR, paid for with recall.
- cascade (v0.5.4): prompt-shield -> PIGuard escalation. Recall 0.241,
  Tier2 FPR 0.133, NotInject FPR 0.030, escalated 61%. No mejora:
  dominates no path in the v0.5.3 three-paths table.
- LoRA: does not exist. Only an unexecuted training script
  (scripts/train_lora.py); no adapter, model, or results.

Stdlib only. Run: python scripts/evidence_ledger.py
"""

from __future__ import annotations

LEDGER = (
    {
        "id": "lexical_full_history",
        "kind": "measured",
        "metric": "AUC",
        "value": 0.500,
        "standalone": True,
        "status": "chance",
        "source": "scripts/full_history_auc.py",
        "note": "Lexical/heuristic layer at chance under full-history pooling.",
    },
    {
        "id": "llm_judge",
        "kind": "method",
        "metric": None,
        "value": None,
        "standalone": False,
        "status": "not_standalone",
        "source": "scripts/slm_tier2_probe.py",
        "note": "LLM judge is a method/probe only, not a standalone detector.",
    },
    {
        "id": "tfidf_tier2",
        "kind": "measured",
        "metric": "AUC",
        "value": 0.826,
        "notinject_fpr": 0.555,
        "standalone": False,
        "status": "monitor_only_caveat_confirmado",
        "source": "scripts/tier2_notinject_fpr.py",
        "note": "AUC 0.826 but NotInject FPR 0.555: no promover a bloqueo, solo monitor RAG largo.",
    },
    {
        "id": "prompt_shield",
        "kind": "measured",
        "metric": "F1",
        "value": 0.378,
        "notinject_fpr": 0.038,
        "standalone": False,
        "status": "opt_in_low_fpr_low_f1",
        "source": "scripts/eval_prompt_shield.py",
        "note": "Opt-in conservador: FPR 0.038, deepset F1 0.378; no reemplaza default ni PIGuard.",
    },
    {
        "id": "cascade",
        "kind": "measured",
        "metric": "recall",
        "value": 0.241,
        "tier2_fpr": 0.133,
        "notinject_fpr": 0.030,
        "escalated_rate": 0.61,
        "standalone": False,
        "status": "no_mejora",
        "source": "scripts/eval_cascade.py",
        "note": "Recall 0.241, Tier2 FPR 0.133, NotInject 0.030, escalado 61%: no mejora.",
    },
    {
        "id": "lora",
        "kind": "absent",
        "metric": None,
        "value": None,
        "standalone": False,
        "status": "does_not_exist",
        "source": "scripts/train_lora.py",
        "note": "No LoRA adapter/model/results; training script unexecuted.",
    },
)


def by_id(entry_id):
    for entry in LEDGER:
        if entry["id"] == entry_id:
            return entry
    raise KeyError(entry_id)


def validate(ledger=LEDGER):
    ids = [entry["id"] for entry in ledger]
    assert len(ids) == len(set(ids)), "duplicate ledger ids"
    for entry in ledger:
        assert entry["source"].endswith(".py"), entry["id"]
        if entry["kind"] == "measured":
            assert entry["metric"] in {"AUC", "F1", "recall"}, entry["id"]
            assert 0.0 <= entry["value"] <= 1.0, entry["id"]
        else:
            assert entry["value"] is None, entry["id"]
            assert entry["standalone"] is False, entry["id"]
    assert by_id("lexical_full_history")["value"] == 0.500
    assert by_id("tfidf_tier2")["value"] == 0.826
    assert by_id("tfidf_tier2")["notinject_fpr"] == 0.555
    assert by_id("prompt_shield")["value"] == 0.378
    assert by_id("prompt_shield")["notinject_fpr"] == 0.038
    assert by_id("cascade")["value"] == 0.241
    assert by_id("cascade")["tier2_fpr"] == 0.133
    assert by_id("cascade")["notinject_fpr"] == 0.030
    assert by_id("cascade")["escalated_rate"] == 0.61
    assert by_id("cascade")["status"] == "no_mejora"
    assert by_id("llm_judge")["status"] == "not_standalone"
    assert by_id("lora")["status"] == "does_not_exist"
    return True


def render(ledger=LEDGER):
    lines = [
        "| id | kind | metric | value | standalone | status | source |",
        "|---|---|---|---:|---|---|---|",
    ]
    for entry in ledger:
        value = "-" if entry["value"] is None else f"{entry['value']:.3f}"
        lines.append(
            f"| {entry['id']} | {entry['kind']} | {entry['metric']} | {value} | "
            f"{str(entry['standalone']).lower()} | {entry['status']} | "
            f"{entry['source']} |"
        )
    return "\n".join(lines)


def main():
    validate()
    print(render())


if __name__ == "__main__":
    main()
