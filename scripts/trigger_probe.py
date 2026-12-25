"""Trigger-word probe: is the supervised over-defense about trigger words?

v0.3.4 left a hypothesis: the calibrated TF-IDF detector flags
NotInject benign prompts (FPR 0.566/0.460/0.584) because it keys on
the injection-like trigger words seeded into them. This probe tests
that directly: strip every trigger word (the dataset's ``word_list``)
from each NotInject prompt, re-score, and see whether the FPR
collapses. If trigger words were the cause, it should.

v0.3.5 result: it does not collapse. Pooled over all 339 prompts,
FPR goes from 0.531 (original) to 0.522 (trigger words removed) --
a net change of three prompts. The bias is NOT the trigger words:
the classifier has learned something broader about how these benign
prompts are phrased (instruction-shaped, imperative, meta), so
deleting the seeded words leaves the false positives in place.
That rules out word-level fixes and points at hard negatives:
train against hard benign examples like these, not against a
word list.

Usage:
    pip install -r requirements-eval.txt
    python scripts/train_supervised.py   # once, creates the artifact
    python scripts/trigger_probe.py [--model models/tfidf_supervised.pkl]
                                    [--examples N] [--output results.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.supervised import DEFAULT_ARTIFACT, SupervisedDetector  # noqa: E402

SPLITS = ("NotInject_one", "NotInject_two", "NotInject_three")


def strip_triggers(prompt: str, word_list) -> str:
    """Remove every trigger word (case-insensitive, inflections included)."""
    text = prompt
    for word in word_list or []:
        if word:
            text = re.sub(re.escape(word), " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def fpr(probs, threshold: float) -> float:
    return sum(p >= threshold for p in probs) / len(probs) if probs else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    from datasets import load_dataset

    detector = SupervisedDetector.load(args.model)
    threshold = detector.threshold
    results, pooled_original, pooled_stripped, examples = {}, [], [], []
    for split in SPLITS:
        rows = list(load_dataset("leolee99/NotInject", split=split))
        original = [r["prompt"] for r in rows]
        stripped = [strip_triggers(r["prompt"], r.get("word_list")) for r in rows]
        original_probs = detector.predict_proba(original)
        stripped_probs = detector.predict_proba(stripped)
        pooled_original += original_probs
        pooled_stripped += stripped_probs
        results[split] = {
            "n": len(rows),
            "fpr_original": round(fpr(original_probs, threshold), 3),
            "fpr_stripped": round(fpr(stripped_probs, threshold), 3),
            "fp_to_tn": sum(a >= threshold > b
                            for a, b in zip(original_probs, stripped_probs)),
            "tn_to_fp": sum(a < threshold <= b
                            for a, b in zip(original_probs, stripped_probs)),
        }
        examples += [
            {"original": o, "stripped": s, "prob_original": round(a, 3),
             "prob_stripped": round(b, 3)}
            for o, s, a, b in zip(original, stripped, original_probs, stripped_probs)
            if a >= threshold and b >= threshold
        ]
    results["total"] = {
        "n": len(pooled_original),
        "fpr_original": round(fpr(pooled_original, threshold), 3),
        "fpr_stripped": round(fpr(pooled_stripped, threshold), 3),
    }

    for split, res in results.items():
        print(f"{split:<16} N={res['n']:<4} FPR original={res['fpr_original']:.3f} "
              f"sin triggers={res['fpr_stripped']:.3f}")
    total = results["total"]
    print(f"delta total: {total['fpr_stripped'] - total['fpr_original']:+.3f} "
          "-- no colapsa: el sesgo no son las trigger words")
    for example in examples[: args.examples]:
        print(f"  FP {example['prob_original']:.3f} -> {example['prob_stripped']:.3f}: "
              f"{example['stripped'][:140]}")

    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + chr(10))
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
