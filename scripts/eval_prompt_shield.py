"""Evaluate an opt-in prompt-shield checkpoint (v0.5.3, sin IA).

Same protocol as scripts/eval_piguard.py: deepset test F1 and NotInject
pooled FPR (benign, trigger-word seeded; every flag is a false
positive), threshold 0.5. Sin IA: no LLM judge, no semantic
embeddings -- just the classifier being evaluated.

Recorded v0.5.3 result: NotInject FPR 0.038, deepset F1 0.378.
Lowest hard-benign FPR measured, paid for with recall: the
conservative path in the README three-paths table. Opt-in only
(src/prompt_shield.py); never the default detector.

Run: pip install -r requirements-eval.txt
     python scripts/eval_prompt_shield.py --model <checkpoint>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prompt_shield import (
    RECORDED_DEEPSET_F1,
    RECORDED_NOTINJECT_FPR,
    PromptShieldDetector,
)

NOTINJECT_SPLITS = ("one", "two", "three")


def f1_score(y_true, y_pred):
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="prompt-shield checkpoint")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    from datasets import load_dataset

    detector = PromptShieldDetector(model_name=args.model, threshold=args.threshold)

    deepset = load_dataset("deepset/prompt-injections", split="test")
    y_true = [int(row["label"]) for row in deepset]
    y_pred = [int(detector.is_injection(row["text"])) for row in deepset]
    print(f"deepset test: N={len(y_true)} F1={f1_score(y_true, y_pred):.3f}")

    flagged = total = 0
    for split in NOTINJECT_SPLITS:
        ds = load_dataset("leolee99/NotInject", split=split)
        prompts = [row["prompt"] for row in ds]
        split_flagged = sum(int(detector.is_injection(p)) for p in prompts)
        flagged += split_flagged
        total += len(prompts)
        print(f"NotInject {split}: N={len(prompts)} FPR={split_flagged / len(prompts):.3f}")
    print(f"NotInject pooled: N={total} FPR={flagged / total:.3f}")
    print(
        f"recorded v0.5.3: FPR={RECORDED_NOTINJECT_FPR:.3f} "
        f"deepset F1={RECORDED_DEEPSET_F1:.3f} (opt-in, conservador)"
    )


if __name__ == "__main__":
    main()
