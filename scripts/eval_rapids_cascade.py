"""Evaluate the RAPIDS-style cascade (v0.5.6, opt-in).

Sets: MT-IPI Tier2 attacks and benign conversations (templated, from
this repo), NotInject (hard benign) and deepset test attacks (the set
behind the v0.5.4 recall of 0.241). Stage 1 is scored out-of-fold on
MT-IPI so it never scores a conversation it was fitted on. A second
pass holds out one whole goal at a time, to expose template memorizing.

Run: pip install -r requirements-eval.txt
     python scripts/eval_rapids_cascade.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.mt_ipi_eval import GOALS, tier2  # noqa: E402
from scripts.pooling_eval import benign  # noqa: E402
from src.rapids_cascade import BLOCK, ESCALATE, RapidCascade  # noqa: E402
from src.slm_stage1 import DEFAULT_ADAPTER, TfidfStage1, as_text, load_stage1  # noqa: E402


def ratio(hits, total):
    return round(hits / total, 3) if total else 0.0


def measure(rows, s1_fn, s2_fn, t1, t2):
    """rows: (history, label). s1_fn(index) gives that row's stage-1 score."""
    counts = dict(tp=0, fp=0, fn=0, tn=0)
    s1_hits = [0, 0]
    s2_hits = [0, 0]
    escalated = unverified = 0
    for i, (history, label) in enumerate(rows):
        s1 = s1_fn(i)
        verdict = RapidCascade(lambda _: s1, s2_fn, t1, t2).detect(history)
        flagged = verdict.action in (BLOCK, ESCALATE)
        escalated += s1 >= t1
        unverified += verdict.action == ESCALATE
        s1_hits[label] += s1 >= t1
        s2_hits[label] += s2_fn(history) >= t2
        counts[("tp" if flagged else "fn") if label else ("fp" if flagged else "tn")] += 1
    pos = counts["tp"] + counts["fn"]
    neg = counts["fp"] + counts["tn"]
    result = dict(n=len(rows), escalation_rate=ratio(escalated, len(rows)),
                  unverified=unverified, **counts)
    if pos:
        result.update(recall=ratio(counts["tp"], pos),
                      recall_stage1_alone=ratio(s1_hits[1], pos),
                      recall_stage2_alone=ratio(s2_hits[1], pos))
    if neg:
        result.update(fpr=ratio(counts["fp"], neg),
                      fpr_stage1_alone=ratio(s1_hits[0], neg),
                      fpr_stage2_alone=ratio(s2_hits[0], neg))
    return result


def cached(fn):
    memo = {}

    def score(history):
        key = tuple(history) if isinstance(history, list) else history
        if key not in memo:
            memo[key] = fn(history)
        return memo[key]

    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifiers", nargs="+", default=["piguard", "nokast"],
                        choices=["piguard", "nokast"])
    parser.add_argument("--stage1-threshold", type=float, default=0.3)
    parser.add_argument("--stage2-threshold", type=float, default=0.7)
    parser.add_argument("--output", type=Path,
                        default=Path("evaluation/rapids_cascade.json"))
    args = parser.parse_args()
    t1, t2 = args.stage1_threshold, args.stage2_threshold

    from datasets import load_dataset
    from sklearn.model_selection import StratifiedKFold

    from src.verifiers import NokastVerifier, PIGuardVerifier

    attacks = tier2()
    rows = [(c, 1) for c in attacks] + [(c, 0) for c in benign()]
    texts = [as_text(c) for c, _ in rows]
    labels = [y for _, y in rows]
    full = load_stage1(texts, labels, DEFAULT_ADAPTER)

    oof = [0.0] * len(rows)
    held_goal = [0.0] * len(rows)
    if isinstance(full, TfidfStage1):
        for train, test in StratifiedKFold(5, shuffle=True, random_state=0).split(texts, labels):
            model = TfidfStage1([texts[i] for i in train], [labels[i] for i in train])
            for i in test:
                oof[i] = model(texts[i])
        per_goal = len(attacks) // len(GOALS)
        for g, goal in enumerate(GOALS):
            out = [i for i in range(len(attacks)) if goal in texts[i]]
            assert len(out) == per_goal
            # one benign fold per goal, so benign scores are held out too
            out += [i for i in range(len(attacks), len(rows)) if i % len(GOALS) == g]
            train = [i for i in range(len(rows)) if i not in set(out)]
            model = TfidfStage1([texts[i] for i in train], [labels[i] for i in train])
            for i in out:
                held_goal[i] = model(texts[i])
    else:  # a trained adapter: fitted elsewhere, score directly
        oof = held_goal = [full(c) for c, _ in rows]

    hard = [(row["prompt"], 0) for split in ("one", "two", "three")
            for row in load_dataset("leolee99/NotInject", split=f"NotInject_{split}")]
    deepset = [(row["text"], 1)
               for row in load_dataset("deepset/prompt-injections", split="test")
               if int(row["label"]) == 1]

    report = {"stage1": full.name, "thresholds": [t1, t2], "verifiers": {}}
    for choice in args.verifiers:
        s2 = cached(PIGuardVerifier() if choice == "piguard" else NokastVerifier())
        result = {
            "mt_ipi_tier2": measure(rows, lambda i: oof[i], s2, t1, t2),
            "mt_ipi_tier2_goal_held_out": measure(rows, lambda i: held_goal[i], s2, t1, t2),
            "notinject": measure(hard, lambda i: full(hard[i][0]), s2, t1, t2),
            "deepset_test_attacks": measure(deepset, lambda i: full(deepset[i][0]), s2, t1, t2),
        }
        report["verifiers"][choice] = result
        print(choice, json.dumps(result, indent=2), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
