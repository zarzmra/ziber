"""LoRA fine-tune for Tier2 classification -- NOT EXECUTED (v0.4.3).

Status: script written, no ejecutado. No results are claimed for
it anywhere in this repo. It exists so the next step after Tier2
TF-IDF (AUC 0.826, recall 0.590, FPR 0.169) is ready to run when
there is GPU time and, more importantly, non-templated Tier2 data
-- fine-tuning on the in-script templates would mostly memorize
template vocabulary, the same caveat as the TF-IDF result.

Plan when run: LoRA adapter (r=16) on a small encoder
(default microsoft/deberta-v3-base) as a sequence classifier over
joined conversation text, Tier1+Tier2 positives vs benign,
held-out split, report AUC / recall / FPR at the Youden point
against the TF-IDF baseline. Success criterion to beat: AUC
0.826 with FPR below 0.169 at recall >= 0.590.

Usage (when executed):
    pip install peft transformers torch datasets
    python scripts/train_lora.py --output models/lora-tier2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_BASE = "microsoft/deberta-v3-base"


def build_dataset():
    from scripts.mt_ipi_eval import tier1, tier2
    from scripts.pooling_eval import benign

    positives = [" ".join(c) for c in tier1() + tier2()]
    negatives = [" ".join(c) for c in benign()]
    return positives + negatives, [1] * len(positives) + [0] * len(negatives)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--output", type=Path, default=Path("models/lora-tier2"))
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer, Trainer, TrainingArguments)

    texts, labels = build_dataset()
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    dataset = Dataset.from_dict({"text": texts, "label": labels}).train_test_split(
        test_size=0.2, seed=0, stratify_by_column="label")
    dataset = dataset.map(lambda b: tokenizer(b["text"], truncation=True,
                                              max_length=512), batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.base, num_labels=2)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="SEQ_CLS"))
    trainer = Trainer(model=model, train_dataset=dataset["train"],
                      eval_dataset=dataset["test"],
                      args=TrainingArguments(output_dir=str(args.output),
                                             num_train_epochs=args.epochs,
                                             learning_rate=args.lr,
                                             per_device_train_batch_size=8,
                                             eval_strategy="epoch",
                                             report_to=[]))
    trainer.train()
    trainer.save_model(str(args.output))
    print(f"adapter saved to {args.output}; evaluate AUC/recall/FPR vs TF-IDF 0.826/0.590/0.169")


if __name__ == "__main__":
    main()
