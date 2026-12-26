"""High-recall stage 1 for the RAPIDS-style cascade (v0.5.6, opt-in only).

Scores a conversation history in [0, 1]. Uses the Tier2 LoRA adapter
written by scripts/train_lora.py (models/lora-tier2) when it exists;
otherwise falls back to a TF-IDF + logistic regression fitted on the
texts and labels the caller provides. No adapter has been trained yet,
so every recorded number comes from the fallback.

Never wired into the default detector.
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_ADAPTER = Path("models/lora-tier2")


def as_text(history) -> str:
    return history if isinstance(history, str) else " ".join(history)


class TfidfStage1:
    """Word 1-2 gram TF-IDF, same setup as scripts/tier2_tfidf_eval.py."""

    name = "tfidf_tier2"

    def __init__(self, texts, labels):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        self.model = make_pipeline(
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True),
            LogisticRegression(max_iter=1000, class_weight="balanced"))
        self.model.fit(list(texts), list(labels))

    def __call__(self, history) -> float:
        return float(self.model.predict_proba([as_text(history)])[0][1])


class LoraStage1:
    """Sequence classifier + LoRA adapter; label 1 is injection."""

    name = "lora_tier2"

    def __init__(self, adapter_dir=DEFAULT_ADAPTER):
        import torch
        from peft import AutoPeftModelForSequenceClassification, PeftConfig
        from transformers import AutoTokenizer

        base = PeftConfig.from_pretrained(str(adapter_dir)).base_model_name_or_path
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(base)
        self.model = AutoPeftModelForSequenceClassification.from_pretrained(
            str(adapter_dir), num_labels=2).eval()

    def __call__(self, history) -> float:
        inputs = self.tokenizer(as_text(history), truncation=True,
                                max_length=512, return_tensors="pt")
        with self.torch.no_grad():
            logits = self.model(**inputs).logits
        return float(logits.softmax(-1)[0, 1])


def load_stage1(texts=None, labels=None, adapter_dir=DEFAULT_ADAPTER):
    """LoRA adapter if present, else TF-IDF fitted on (texts, labels)."""
    if (Path(adapter_dir) / "adapter_config.json").is_file():
        return LoraStage1(adapter_dir)
    if texts is None or labels is None:
        raise ValueError(f"no adapter in {adapter_dir}: pass texts and labels "
                         "to fit the TF-IDF fallback")
    return TfidfStage1(texts, labels)
