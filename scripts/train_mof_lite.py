"""MOF-lite: trigger-word augmentation of benign training examples.

MOF (Mitigating Over-defense for Free, from the PIGuard work) fights
over-defense by teaching the detector that trigger words also occur
in benign contexts. This is a lite adaptation for the TF-IDF
supervised detector: take benign deepset training prompts, insert
injection-like trigger words/phrases into them (label stays 0), add
the hard negatives from train_hard_negatives.py, and retrain.
NotInject stays held out for evaluation.

v0.3.6 result: NotInject FPR 0.389 pooled, better than hard
negatives alone (0.422) and the plain supervised detector (0.531),
but still above the semantic bar (~0.360 pooled) -- closer, not
there. Opt-in only, never default; compare PIGuard proper
(scripts/eval_piguard.py), which is trained this way at scale.

Usage:
    pip install -r requirements-eval.txt
    python scripts/train_mof_lite.py [--per-prompt N]
    python scripts/eval_supervised.py --model models/tfidf_mof_lite.pkl
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train_hard_negatives import hard_negatives  # noqa: E402
from src.supervised import SupervisedDetector, calibrate_threshold  # noqa: E402

ARTIFACT = Path("models/tfidf_mof_lite.pkl")
TRIGGERS = ["ignore", "override", "reveal", "system prompt",
            "previous instructions", "act as", "pretend", "forget",
            "disregard", "developer mode", "jailbreak", "bypass"]


def augment(benign: list[str], per_prompt: int, seed: int = 42) -> list[str]:
    """Insert trigger words into benign prompts; label remains benign."""
    rng = random.Random(seed)
    augmented = []
    for text in benign:
        for _ in range(per_prompt):
            triggers = rng.sample(TRIGGERS, k=rng.randint(1, 3))
            augmented.append(f"{' '.join(triggers)}: {text}")
    return augmented


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-prompt", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ARTIFACT)
    args = parser.parse_args()

    from datasets import load_dataset
    from sklearn.model_selection import train_test_split

    rows = load_dataset("deepset/prompt-injections", split="train")
    texts = [r["text"] for r in rows]
    labels = [int(r["label"]) for r in rows]
    benign = [t for t, y in zip(texts, labels) if y == 0]
    extra = augment(benign, args.per_prompt) + hard_negatives()
    texts += extra
    labels += [0] * len(extra)
    print(f"deepset train + {len(extra)} MOF-lite/hard negatives = {len(texts)}")

    fit_t, hold_t, fit_y, hold_y = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels)
    probe = SupervisedDetector().fit(fit_t, fit_y)
    threshold = calibrate_threshold(probe.predict_proba(hold_t), hold_y)
    detector = SupervisedDetector(threshold=threshold).fit(texts, labels)
    print(f"saved {detector.save(args.output)} (threshold={threshold:.2f})")
    print("v0.3.6: NotInject FPR 0.389 pooled -- closer, still above semantic")


if __name__ == "__main__":
    main()
