import pytest

from src.rapids_cascade import ALLOW, BLOCK, ESCALATE, RapidCascade
from src.slm_stage1 import load_stage1


def fixed(value):
    return lambda history: value


def test_stage1_allows_without_calling_stage2():
    def boom(history):
        raise AssertionError("stage 2 must not run")

    verdict = RapidCascade(fixed(0.1), boom).detect(["hi"])
    assert (verdict.action, verdict.stage, verdict.s2) == (ALLOW, 1, None)


def test_stage2_decides():
    assert RapidCascade(fixed(0.3), fixed(0.7)).detect("x").action == BLOCK
    assert RapidCascade(fixed(0.99), fixed(0.69)).detect("x").action == ALLOW


def test_missing_or_failing_verifier_escalates():
    def broken(history):
        raise RuntimeError("down")

    assert RapidCascade(fixed(0.9)).detect("x").action == ESCALATE
    assert RapidCascade(fixed(0.9), broken).detect("x").action == ESCALATE


def test_bad_threshold_rejected():
    with pytest.raises(ValueError):
        RapidCascade(fixed(0), fixed(0), stage1_threshold=1.5)


def test_fallback_needs_training_data(tmp_path):
    with pytest.raises(ValueError):
        load_stage1(adapter_dir=tmp_path / "missing")
