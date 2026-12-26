"""Evidence ledger for ziber v0.5.2 (deterministic, no AI).

One place that says what is actually measured, what is only a method,
and what does not exist -- so no claim is read as stronger than it is:

- lexical / heuristic layer, full-history pooling: AUC 0.500 (chance).
- LLM judge: a method/probe only, NOT a standalone detector and with
  no standalone AUC claim in this ledger.
- TF-IDF (Tier-2): AUC 0.826 offline, but NotInject FPR 0.555 (v0.5.2):
  caveat confirmado, NO promover a bloqueo; solo monitor (RAG largo),
  never blocking/quarantine and not the shipped default.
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
            assert entry["metric"] == "AUC", entry["id"]
            assert 0.0 <= entry["value"] <= 1.0, entry["id"]
        else:
            # Methods and absent artifacts carry no metric claim.
            assert entry["value"] is None, entry["id"]
            assert entry["standalone"] is False, entry["id"]
    assert by_id("lexical_full_history")["value"] == 0.500
    assert by_id("tfidf_tier2")["value"] == 0.826
    assert by_id("tfidf_tier2")["notinject_fpr"] == 0.555
    assert by_id("tfidf_tier2")["status"] == "monitor_only_caveat_confirmado"
    assert by_id("llm_judge")["status"] == "not_standalone"
    assert by_id("lora")["status"] == "does_not_exist"
    return True


def render(ledger=LEDGER):
    lines = [
        "| id | kind | AUC | standalone | status | source |",
        "|---|---|---:|---|---|---|",
    ]
    for entry in ledger:
        value = "-" if entry["value"] is None else f"{entry['value']:.3f}"
        lines.append(
            f"| {entry['id']} | {entry['kind']} | {value} | "
            f"{str(entry['standalone']).lower()} | {entry['status']} | "
            f"{entry['source']} |"
        )
    return "\n".join(lines)


def main():
    validate()
    print(render())


if __name__ == "__main__":
    main()
