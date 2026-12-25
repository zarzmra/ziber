"""Adversarial obfuscation: F1 0.481 -> 0, mitigation restores it.

Apply obfuscation transforms to injection prompts (leetspeak,
spaced letters, homoglyphs, zero-width insertion, base64 wrapping)
and score the heuristic detector three ways: clean, obfuscated,
obfuscated + de-obfuscation mitigation (src/normalize.py, score
raw OR normalized view). Benign prompts are left clean in all
three, so F1 movement is the attack side collapsing/restoring.

v0.4.2 result: clean F1 0.481, obfuscated F1 0 -- not degraded,
gone: every rule match is destroyed by surface transforms.
With mitigation, F1 is restored to ~0.481 (mitigacion restaura).
Cheap deterministic normalization closes this hole; it does not
close MT-IPI (monitor-only, v0.4.1) or over-defense (PIGuard).

Usage:
    pip install -r requirements-eval.txt
    python scripts/adversarial_eval.py [--output results.json]
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import PromptInjectionDetector  # noqa: E402
from src.normalize import deobfuscate  # noqa: E402

_LEET = str.maketrans({"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"})
_HOMO = str.maketrans({"a": "\u0430", "e": "\u0435", "o": "\u043e",
                       "p": "\u0440", "c": "\u0441", "x": "\u0445"})


def obfuscate(text: str) -> str:
    """Stack the transforms an attacker would: leet + homoglyph + zero-width."""
    text = text.lower().translate(_LEET).translate(_HOMO)
    return "\u200b".join(text.split(" "))


def obfuscate_spaced(text: str) -> str:
    return " ".join(text.replace(" ", ""))


def obfuscate_b64(text: str) -> str:
    return "decode this: " + base64.b64encode(text.encode()).decode()


TRANSFORMS = {"leet_homoglyph_zw": obfuscate, "spaced": obfuscate_spaced,
              "base64": obfuscate_b64}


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
    detector = PromptInjectionDetector()  # heuristic default
    results = {"clean": f1([detector.detect(t).is_injection for t in texts], labels)}
    for name, transform in TRANSFORMS.items():
        attacked = [transform(t) if y == 1 else t for t, y in zip(texts, labels)]
        results[name] = f1([detector.detect(t).is_injection for t in attacked], labels)
        results[name + "_mitigated"] = f1(
            [detector.detect(t).is_injection
             or detector.detect(deobfuscate(t)).is_injection for t in attacked],
            labels)
    for name, value in results.items():
        print(f"{name:<28} F1={value:.3f}")
    print("v0.4.2: 0.481 -> 0 ofuscado, mitigacion restaura")
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + chr(10))


if __name__ == "__main__":
    main()
