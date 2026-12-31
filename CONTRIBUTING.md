# Contributing to ziber

Thank you for improving prompt-injection detection.

## Before you start

1. Read [CLA.md](CLA.md). Every pull request must include:

   > I have read CLA.md and I agree to it.

2. Open an issue for larger changes (especially new rules or evaluation changes).

## Development setup

```bash
git clone https://github.com/zarzmra/ziber.git
cd ziber
pip install -r requirements.txt
pip install -r requirements-eval.txt   # optional, for evaluation scripts
python -m pytest
```

## Architecture guidelines

- Heuristic rules live in pure data + scoring functions. Keep them deterministic.
- Semantic layer is optional and off by default. Do not make it required.
- Never hardcode model paths, API keys or absolute system paths.
- Evaluation scripts must be reproducible and document the dataset version used.
- Prefer small, testable modules over large coupled detectors.

## Pull request checklist

- [ ] CLA sentence in the PR body
- [ ] Tests pass
- [ ] No secrets or hardcoded credentials
- [ ] Evaluation numbers updated only when the change is intentional and documented
