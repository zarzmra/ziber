import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "tier2_notinject_fpr",
    Path(__file__).resolve().parents[1] / "scripts" / "tier2_notinject_fpr.py",
)
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def test_fpr_counts_at_or_above_threshold():
    assert mod.fpr([0.1, 0.5, 0.9], 0.5) == 2 / 3
