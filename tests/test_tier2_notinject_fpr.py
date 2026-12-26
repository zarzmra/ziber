import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "tier2_notinject_fpr",
    Path(__file__).resolve().parents[1] / "scripts" / "tier2_notinject_fpr.py",
)
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def test_recorded_fpr_is_0555():
    assert mod.RECORDED_NOTINJECT_FPR == 0.555


def test_caveat_confirmado_no_promover_bloqueo():
    assert mod.verdict(mod.RECORDED_NOTINJECT_FPR) == (
        "caveat_confirmado_no_promover_bloqueo_solo_monitor"
    )


def test_low_fpr_would_allow_review():
    assert mod.verdict(0.05) == "fpr_bajo_revisar_promocion"


def test_fpr_counts_at_or_above_threshold():
    assert mod.fpr([0.1, 0.5, 0.9], 0.5) == 2 / 3
