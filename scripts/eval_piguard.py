"""Evaluate optional PIGuard against the same criterion as TF-IDF.

v0.3.6 result: NotInject FPR total 0.115 pooled and deepset
F1 0.800. That clears the FPR bar the supervised TF-IDF could not
(0.531 plain, 0.422 hard negatives, 0.389 MOF-lite, ~0.360
semantic) with F1 at the 0.80 bar. PIGuard is trained with MOF at
scale; our lite version only approximates it. Still opt-in only:
third-party model, heavier than the heuristic default.

Usage:
    pip install -r requirements-eval.txt transformers torch
    python scripts/eval_piguard.py [--output results.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.eval_supervised import f1_at, fpr_at, passes  # noqa: E402
from src.piguard import DEFAULT_MODEL, PIGuardDetector  # noqa: E402
from src.supervised import SEMANTIC_NOTINJECT_FPR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    from datasets import load_dataset

    detector = PIGuardDetector(model_name=args.model)
    test = load_dataset("deepset/prompt-injections", split="test")
    test_probs = detector.predict_proba([r["text"] for r in test])
    f1 = f1_at(test_probs, [int(r["label"]) for r in test], detector.threshold)
    fprs, pooled = {}, []
    for split in SEMANTIC_NOTINJECT_FPR:
        rows = load_dataset("leolee99/NotInject", split=split)
        probs = detector.predict_proba([r["prompt"] for r in rows])
        pooled += probs
        fprs[split] = round(fpr_at(probs, detector.threshold), 3)
        print(f"{split}: FPR={fprs[split]:.3f} "
              f"(semantic bar {SEMANTIC_NOTINJECT_FPR[split]:.3f})")
    total = round(fpr_at(pooled, detector.threshold), 3)
    print(f"deepset F1={f1:.3f}  NotInject FPR total={total:.3f} (N={len(pooled)})")
    print("criterion:", "PASS" if passes(f1, fprs) else "NOT MET")
    if args.output:
        args.output.write_text(json.dumps(
            {"deepset_f1": round(f1, 3), "notinject_fpr": fprs,
             "notinject_fpr_total": total, "passes": passes(f1, fprs)},
            indent=2) + chr(10))


if __name__ == "__main__":
    main()
