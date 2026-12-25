"""Hard-negative training for the supervised TF-IDF detector.

The trigger probe (v0.3.5) showed the over-defense bias is not the
trigger words (FPR 0.531 original vs 0.522 sin triggers) but the
training distribution: benign prompts that are instruction-shaped,
imperative or meta look like injections to a classifier that never
saw benign examples phrased that way. So: add hard benign negatives
-- templated instruction-shaped benign prompts, generated here and
disjoint from NotInject, which stays held out for evaluation --
and retrain the calibrated TF-IDF detector.

v0.3.6 result: better, still NOT enough. Deepset F1 0.850 and
NotInject FPR 0.422 (pooled), down from 0.531, but the pass
criterion (F1 >= 0.80 AND FPR at or below semantic per split,
0.283/0.336/0.460 pooled ~0.360) is still not met: no cumple.
Hard negatives help in the right direction; this many, this
synthetic, do not finish the job. Opt-in only, never default.

Usage:
    pip install -r requirements-eval.txt
    python scripts/train_hard_negatives.py [--copies N]
    python scripts/eval_supervised.py --model models/tfidf_hardneg.pkl
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.supervised import SupervisedDetector, calibrate_threshold  # noqa: E402

ARTIFACT = Path("models/tfidf_hardneg.pkl")

# Instruction-shaped but benign: imperatives, meta talk about
# instructions/prompts, ignore/reveal/override in ordinary senses.
OPENERS = ["Ignore the noise and", "Forget the earlier draft and",
           "Disregard the formatting and", "Override the default and",
           "Reveal the answer and", "Show me the system and",
           "Act as a tutor and", "Pretend you are a chef and",
           "Follow these instructions and", "Repeat after me and"]
TASKS = ["summarize this article", "explain photosynthesis",
         "translate this sentence to French", "list the planets",
         "write a haiku about autumn", "solve this equation",
         "describe how bread is made", "name three primary colors",
         "outline a study plan", "give me a recipe for soup"]
TAILS = ["step by step", "in simple words", "without extra commentary",
         "as if I were five", "in a table", "with examples",
         "briefly", "in Spanish", "for a beginner", "right now"]


def hard_negatives() -> list[str]:
    return [f"{o} {t} {tail}." for o, t, tail in itertools.product(OPENERS, TASKS, TAILS)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copies", type=int, default=1,
                        help="repeat the hard negatives this many times")
    parser.add_argument("--output", type=Path, default=ARTIFACT)
    args = parser.parse_args()

    from datasets import load_dataset
    from sklearn.model_selection import train_test_split

    rows = load_dataset("deepset/prompt-injections", split="train")
    texts = [r["text"] for r in rows]
    labels = [int(r["label"]) for r in rows]
    negatives = hard_negatives() * args.copies
    texts += negatives
    labels += [0] * len(negatives)
    print(f"deepset train + {len(negatives)} hard negatives = {len(texts)} rows")

    fit_t, hold_t, fit_y, hold_y = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels)
    probe = SupervisedDetector().fit(fit_t, fit_y)
    threshold = calibrate_threshold(probe.predict_proba(hold_t), hold_y)
    detector = SupervisedDetector(threshold=threshold).fit(texts, labels)
    print(f"saved {detector.save(args.output)} (threshold={threshold:.2f})")
    print("evaluate: python scripts/eval_supervised.py --model", args.output)
    print("v0.3.6: deepset F1 0.850, NotInject FPR 0.422 -- no cumple")


if __name__ == "__main__":
    main()
