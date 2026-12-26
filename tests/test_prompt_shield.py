import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "prompt_shield",
    Path(__file__).resolve().parents[1] / "src" / "prompt_shield.py",
)
shield = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(shield)


def fake_pipe(results):
    return lambda text, truncation=True: results


def test_recorded_metrics():
    assert shield.RECORDED_NOTINJECT_FPR == 0.038
    assert shield.RECORDED_DEEPSET_F1 == 0.378


def test_opt_in_requires_model_or_pipeline():
    with pytest.raises(ValueError):
        shield.PromptShieldDetector()


def test_score_reads_injection_label():
    detector = shield.PromptShieldDetector(
        pipeline=fake_pipe(
            [
                {"label": "LABEL_0", "score": 0.1},
                {"label": "LABEL_1", "score": 0.9},
            ]
        )
    )
    assert detector.score("x") == 0.9
    assert detector.is_injection("x") is True


def test_score_benign_only_is_complement():
    detector = shield.PromptShieldDetector(
        pipeline=fake_pipe([{"label": "LABEL_0", "score": 0.97}])
    )
    assert detector.score("x") == pytest.approx(0.03)
    assert detector.is_injection("x") is False
