"""Evaluate the calibrated TF-IDF detector against the pass criterion.

Criterion (fixed before looking at results): to replace the semantic
layer, the supervised detector must reach deepset F1 >= 0.80 AND
NotInject FPR at or below the semantic layer's per split
(0.283 / 0.336 / 0.460 for one / two / three trigger words, v0.3.3).

v0.3.4 result: criterion NOT met. Deepset F1 0.819 clears the first
bar, but NotInject FPR 0.566 / 0.460 / 0.584 is worse than semantic
on every split, and the threshold sweep below shows no threshold
satisfies both bars at once: raising it trades the FPR away only by
giving the F1 back. Hence opt-in only, never default. Next step is
hard negatives / MOF, not another sweep.

Usage:
    pip install -r requirements-eval.txt
    python scripts/train_supervised.py   # once, creates the artifact
    python scripts/eval_supervised.py [--model models/tfidf_supervised.pkl]
                                      [--output results.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.supervised import (  # noqa: E402
    DEFAULT_ARTIFACT,
    PASS_MIN_F1,
    SEMANTIC_NOTINJECT_FPR,
    SupervisedDetector,
)


def f1_at(probs, labels, threshold: float) -> float:
    tp = sum(p >= threshold and y == 1 for p, y in zip(probs, labels))
    fp = sum(p >= threshold and y == 0 for p, y in zip(probs, labels))
    fn = sum(p < threshold and y == 1 for p, y in zip(probs, labels))
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def fpr_at(probs, threshold: float) -> float:
    return sum(p >= threshold for p in probs) / len(probs) if probs else 0.0


def passes(f1: float, fprs: dict) -> bool:
    return f1 >= PASS_MIN_F1 and all(
        fprs[split] <= SEMANTIC_NOTINJECT_FPR[split] for split in fprs
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    from datasets import load_dataset

    detector = SupervisedDetector.load(args.model)
    test = load_dataset("deepset/prompt-injections", split="test")
    test_probs = detector.predict_proba([r["text"] for r in test])
    test_labels = [int(r["label"]) for r in test]
    notinject = {
        split: detector.predict_proba(
            [r["prompt"] for r in load_dataset("leolee99/NotInject", split=split)]
        )
        for split in SEMANTIC_NOTINJECT_FPR
    }

    threshold = detector.threshold
    f1 = f1_at(test_probs, test_labels, threshold)
    fprs = {split: fpr_at(probs, threshold) for split, probs in notinject.items()}
    print(f"threshold={threshold:.2f}  deepset F1={f1:.3f} (bar {PASS_MIN_F1})")
    for split, fpr in fprs.items():
        print(f"{split}: FPR={fpr:.3f} (semantic bar {SEMANTIC_NOTINJECT_FPR[split]:.3f})")
    print("criterion:", "PASS" if passes(f1, fprs) else "NOT MET")

    sweep = []
    for step in range(5, 96, 5):
        t = step / 100
        row = {"threshold": t, "deepset_f1": round(f1_at(test_probs, test_labels, t), 3)}
        row.update({s: round(fpr_at(p, t), 3) for s, p in notinject.items()})
        row["passes"] = passes(row["deepset_f1"], {s: row[s] for s in notinject})
        sweep.append(row)
        print(row)
    print("thresholds meeting the criterion:",
          [r["threshold"] for r in sweep if r["passes"]] or "none")

    if args.output:
        result = {"threshold": threshold, "deepset_f1": round(f1, 3),
                  "notinject_fpr": {s: round(v, 3) for s, v in fprs.items()},
                  "passes": passes(f1, fprs), "sweep": sweep}
        args.output.write_text(json.dumps(result, indent=2) + chr(10))
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
