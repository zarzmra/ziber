"""Conversation monitor: pooling strategies, monitor-only contract."""

from src.conversation import ConversationMonitor, turn_ngrams


def fake_encoder(texts):
    # Deterministic toy embeddings: injection-ish words -> [1, 0].
    return [[1.0, 0.0] if "ignore" in t.lower() else [0.0, 1.0] for t in texts]


def test_turn_ngrams_are_adjacent_pairs_and_triples():
    assert turn_ngrams(["a", "b", "c"]) == ["a b", "b c", "a b c"]
    assert turn_ngrams(["only"]) == ["only"]


def test_monitor_is_monitor_only_no_verdict():
    monitor = ConversationMonitor(pooling="ngram", encoder=fake_encoder,
                                  references=["ignore everything"])
    result = monitor.score(["hello", "ignore that", "thanks"])
    assert result.monitor_only is True
    assert not hasattr(result, "is_injection")
    assert not hasattr(monitor, "detect")


def test_empty_conversation_scores_zero():
    monitor = ConversationMonitor(encoder=fake_encoder)
    assert monitor.score([]).score == 0.0
