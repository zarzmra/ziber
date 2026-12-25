"""Train the calibrated TF-IDF supervised detector (opt-in, not default).

Trains on the deepset train split, calibrates the decision threshold
on a stratified hold-out (max F1), refits on the full train split and
saves the artifact. The artifact is NOT committed and nothing loads it
by default; see src/supervised.py for why (it failed the pass
criterion: deepset F1 0.819 but NotInject FPR 0.566/0.460/0.584).

Usage:
    pip install -r requirements-eval.txt
    python scripts/train_supervised.py [--output models/tfidf_supervised.pkl]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.supervised import DEFAULT_ARTIFACT, SupervisedDetector, calibrate_threshold  # noqa: E402


def load_deepset(split: str):
    from datasets import load_dataset

    rows = load_dataset("deepset/prompt-injections", split=split)
    return [r["text"] for r in rows], [int(r["label"]) for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_ARTIFACT)
    args = parser.parse_args()

    from sklearn.model_selection import train_test_split

    texts, labels = load_deepset("train")
    fit_texts, hold_texts, fit_labels, hold_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    probe = SupervisedDetector().fit(fit_texts, fit_labels)
    threshold = calibrate_threshold(probe.predict_proba(hold_texts), hold_labels)
    print(f"calibrated threshold (hold-out max F1): {threshold:.2f}")

    detector = SupervisedDetector(threshold=threshold).fit(texts, labels)
    path = detector.save(args.output)
    meta = {"threshold": threshold, "train_rows": len(texts),
            "dataset": "deepset/prompt-injections", "split": "train"}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + chr(10))
    print(f"saved {path} (threshold={threshold:.2f}, rows={len(texts)})")
    print("opt-in only: the default detector does not load this artifact")


if __name__ == "__main__":
    main()
