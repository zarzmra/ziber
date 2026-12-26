import src.verifiers as verifiers


def test_no_verifier_by_default():
    assert verifiers.load_verifier() is None


def test_nokast_is_opt_in(monkeypatch):
    monkeypatch.setattr(verifiers, "NokastVerifier", lambda: "nokast")
    assert verifiers.load_verifier(use_nokast=True) == "nokast"
