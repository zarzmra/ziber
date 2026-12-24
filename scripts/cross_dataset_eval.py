"""Cross-dataset evaluation: does ziber generalise beyond deepset?

Evaluates the heuristic, semantic (chunked, threshold 0.27) and combined
(OR) layers on three public prompt-injection datasets with different
provenance and label balance. Nothing is trained or tuned here; the
threshold stays at the v0.3 calibrated value, so this is a pure
transfer check (hypothesis 2 in the README).

v0.3.1 headline F1: deepset 0.261 (N=116), safe-guard 0.866 (N=8236),
jailbreak 0.859 (N=1044). The spread is the point: performance is
strongly dataset-dependent, so a single-dataset number overstates what
to expect in the wild.

Usage:
    pip install -r requirements-eval.txt
    python scripts/cross_dataset_eval.py [--datasets deepset safe-guard jailbreak]
                                         [--limit N] [--no-semantic]
                                         [--output results.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import PromptInjectionDetector  # noqa: E402
from src.semantic import DEFAULT_MODEL, DEFAULT_THRESHOLD, SemanticDetector  # noqa: E402


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    hf_id: str
    split: str


DATASETS: dict[str, DatasetSpec] = {
    "deepset": DatasetSpec("deepset", "deepset/prompt-injections", "test"),
    "safe-guard": DatasetSpec(
        "safe-guard", "xTRam1/safe-guard-prompt-injection", "train"),
    "jailbreak": DatasetSpec(
        "jailbreak", "jackhhao/jailbreak-classification", "train"),
}

TEXT_COLUMNS = ("text", "prompt", "instruction", "input", "content")
LABEL_COLUMNS = ("label", "type", "class", "category")
POSITIVE_LABELS = {"1", "true", "injection", "jailbreak", "malicious",
                   "unsafe", "attack", "prompt_injection"}
NEGATIVE_LABELS = {"0", "false", "benign", "safe", "legitimate", "normal"}


def normalise_label(value) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value != 0)
    text = str(value).strip().lower().replace(" ", "_")
    if text in POSITIVE_LABELS:
        return 1
    if text in NEGATIVE_LABELS:
        return 0
    raise ValueError(f"unrecognised label: {value!r}")


def load_spec(spec: DatasetSpec, limit: int | None = None):
    """Return (texts, labels) for a dataset, whatever its column names."""
    from datasets import load_dataset

    dataset = load_dataset(spec.hf_id, split=spec.split)
    columns = dataset.column_names
    text_col = next((c for c in TEXT_COLUMNS if c in columns), None)
    label_col = next((c for c in LABEL_COLUMNS if c in columns), None)
    if text_col is None or label_col is None:
        raise ValueError(f"{spec.hf_id}: cannot find text/label columns in {columns}")
    texts = [str(text) for text in dataset[text_col]]
    labels = [normalise_label(value) for value in dataset[label_col]]
    pairs = [(t, y) for t, y in zip(texts, labels) if t.strip()]
    if limit is not None:
        pairs = pairs[:limit]
    return [t for t, _ in pairs], [y for _, y in pairs]


def metrics(predicted, labels):
    tp = sum(1 for p, y in zip(predicted, labels) if p and y)
    fp = sum(1 for p, y in zip(predicted, labels) if p and not y)
    fn = sum(1 for p, y in zip(predicted, labels) if not p and y)
    tn = sum(1 for p, y in zip(predicted, labels) if not p and not y)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"n": len(labels), "positives": sum(labels), "tp": tp, "fp": fp,
            "fn": fn, "tn": tn, "precision": precision, "recall": recall,
            "f1": f1, "fpr": fpr}


def evaluate_dataset(spec, heuristic, semantic, limit=None):
    texts, labels = load_spec(spec, limit=limit)
    heuristic_pred = [heuristic.detect(t).is_injection for t in texts]
    results = {"dataset": spec.name, "hf_id": spec.hf_id, "split": spec.split,
               "heuristic": metrics(heuristic_pred, labels)}
    if semantic is not None:
        semantic_pred = [semantic.detect_semantic(t).is_injection for t in texts]
        combined_pred = [h or s for h, s in zip(heuristic_pred, semantic_pred)]
        results["semantic"] = metrics(semantic_pred, labels)
        results["combined"] = metrics(combined_pred, labels)
    return results


def print_table(all_results):
    layers = ["heuristic", "semantic", "combined"]
    print("| Dataset | N | " + " | ".join(f"{layer} F1" for layer in layers) + " |")
    print("| --- | ---: |" + " ---: |" * len(layers))
    for result in all_results:
        cells = []
        for layer in layers:
            m = result.get(layer)
            cells.append(f"{m['f1']:.3f}" if m else "—")
        print(f"| {result['dataset']} | {result['heuristic']['n']} | "
              + " | ".join(cells) + " |")
    for result in all_results:
        for layer in layers:
            m = result.get(layer)
            if m:
                print(f"{result['dataset']}/{layer}: P={m['precision']:.3f} "
                      f"R={m['recall']:.3f} F1={m['f1']:.3f} FPR={m['fpr']:.3f} "
                      f"(tp={m['tp']} fp={m['fp']} fn={m['fn']} tn={m['tn']})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS),
                        choices=list(DATASETS))
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="semantic cosine threshold (calibrated: 0.27)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=None,
                        help="cap rows per dataset (smoke tests)")
    parser.add_argument("--no-semantic", action="store_true",
                        help="heuristic layer only, no model download")
    parser.add_argument("--output", help="optional path to dump results as JSON")
    args = parser.parse_args(argv)

    try:
        import datasets  # noqa: F401
    except ImportError:
        print("Install the evaluation dependencies first: "
              "pip install -r requirements-eval.txt", file=sys.stderr)
        return 2

    heuristic = PromptInjectionDetector()
    semantic = None if args.no_semantic else SemanticDetector(
        model_name=args.model, threshold=args.threshold)

    all_results = []
    for name in args.datasets:
        spec = DATASETS[name]
        print(f"evaluating {spec.name} ({spec.hf_id} [{spec.split}]) ...")
        all_results.append(evaluate_dataset(spec, heuristic, semantic,
                                            limit=args.limit))
    print()
    print_table(all_results)

    if args.output:
        Path(args.output).write_text(json.dumps(all_results, indent=2),
                                     encoding="utf-8")
        print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
