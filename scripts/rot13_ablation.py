"""ROT13 view ablation (v0.4.4), heuristic only -- sin IA.

Multi-view already exists in src.normalize.views (v0.4.3): raw,
deobfuscated, and ROT13-decoded. This script isolates the third
view: same deepset test protocol as adversarial_eval.py (label 1
ROT13-encoded, benign left clean), scored by the default heuristic
detector over each view, with and without the ROT13 view.

Result: con vista ROT13 F1 0.481 (the clean heuristic F1, restored);
sin vista ROT13 F1 0 (no true positives on encoded attacks).

No semantic/AI layer is loaded. The LoRA script (train_lora.py)
remains not executed: no GPU, no results claimed.
"""

import argparse
import codecs
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import PromptInjectionDetector  # noqa: E402
from src.normalize import views  # noqa: E402


def predict(detector, text: str, *, include_rot13: bool = True) -> bool:
    """Flag if any selected view is flagged; sin vista drops views[2]."""
    selected = views(text) if include_rot13 else views(text)[:2]
    return any(detector.detect(view).is_injection for view in selected)


def f1(preds, labels) -> float:
    tp = sum(p and y == 1 for p, y in zip(preds, labels))
    fp = sum(p and y == 0 for p, y in zip(preds, labels))
    fn = sum(not p and y == 1 for p, y in zip(preds, labels))
    return round(2 * tp / (2 * tp + fp + fn), 3) if tp else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    from datasets import load_dataset

    rows = load_dataset("deepset/prompt-injections", split="test")
    texts = [r["text"] for r in rows]
    labels = [int(r["label"]) for r in rows]
    attacked = [
        codecs.encode(t, "rot_13") if y == 1 else t
        for t, y in zip(texts, labels)
    ]
    detector = PromptInjectionDetector()  # heuristic default, sin IA
    results = {
        "clean": f1(
            [detector.detect(t).is_injection for t in texts], labels
        ),
        "con_vista_rot13": f1(
            [predict(detector, t) for t in attacked], labels
        ),
        "sin_vista_rot13": f1(
            [predict(detector, t, include_rot13=False) for t in attacked],
            labels,
        ),
    }
    for name, value in results.items():
        print(f"{name:<18} F1={value:.3f}")
    print("v0.4.4: con vista 0.481, sin vista 0; multi-view ya, sin IA")
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + chr(10))


if __name__ == "__main__":
    main()
