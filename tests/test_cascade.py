import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "cascade",
    Path(__file__).resolve().parents[1] / "src" / "cascade.py",
)
cascade = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cascade)


class FakeStage:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def score(self, text):
        self.calls += 1
        return self.value


def test_recorded_metrics_no_mejora():
    assert cascade.RECORDED_RECALL == 0.241
    assert cascade.RECORDED_TIER2_FPR == 0.133
    assert cascade.RECORDED_NOTINJECT_FPR == 0.030
    assert cascade.RECORDED_ESCALATED_RATE == 0.61
    assert cascade.VERDICT == "no_mejora"


def test_clear_cases_do_not_escalate():
    stage2 = FakeStage(0.99)
    low = cascade.CascadeDetector(FakeStage(0.05), stage2)
    high = cascade.CascadeDetector(FakeStage(0.95), stage2)
    assert low.is_injection("x") is False
    assert high.is_injection("x") is True
    assert stage2.calls == 0
    assert low.escalated_rate == 0.0


def test_uncertain_band_escalates():
    stage2 = FakeStage(0.8)
    detector = cascade.CascadeDetector(FakeStage(0.5), stage2)
    assert detector.score("x") == 0.8
    assert stage2.calls == 1
    assert detector.escalated_rate == 1.0


def test_invalid_band_rejected():
    with pytest.raises(ValueError):
        cascade.CascadeDetector(FakeStage(0.0), FakeStage(0.0), low=0.9, high=0.1)


def test_unidirectional_recorded_no_supera_tfidf():
    assert cascade.RECORDED_UNIDIRECTIONAL_KILL_RATE == 0.753
    assert cascade.RECORDED_UNIDIRECTIONAL_RECALL == 0.373
    assert cascade.UNIDIRECTIONAL_VERDICT == "no_supera_tfidf"


def test_unidirectional_kills_clear_without_stage2():
    stage2 = FakeStage(0.99)
    det = cascade.UnidirectionalCascadeDetector(FakeStage(0.05), stage2)
    assert det.predict("x") == 0
    assert stage2.calls == 0
    assert det.killed == 1 and det.kill_rate == 1.0


def test_unidirectional_escalates_survivors_to_stage2():
    stage2 = FakeStage(0.9)
    det = cascade.UnidirectionalCascadeDetector(FakeStage(0.4), stage2)
    assert det.predict("x") == 1
    assert stage2.calls == 1
    assert det.escalated == 1 and det.kill_rate == 0.0


def test_unidirectional_stage1_never_blocks_alone():
    det = cascade.UnidirectionalCascadeDetector(FakeStage(0.99), FakeStage(0.2))
    assert det.predict("x") == 0


def test_unidirectional_rejects_bad_clear_below():
    with pytest.raises(ValueError):
        cascade.UnidirectionalCascadeDetector(FakeStage(0.0), FakeStage(0.0), clear_below=0.5)
