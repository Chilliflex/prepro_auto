# Contributing to PrePro Auto

Thank you for considering a contribution. This is an early-stage project and contributions of all sizes are welcome.

## Quickest ways to help right now

- **Try it on your own dataset** and open an issue if something breaks or behaves unexpectedly
- **Fix a bug** — see issues labelled `bug`
- **Add a test** — see issues labelled `needs-tests`
- **Improve a doc string or error message** — no PR is too small

## Setup

```bash
git clone https://github.com/Chilliflex/prepro_auto.git
cd prepro_auto
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
pip install -e ".[dev]"
```

## Running the tests

```bash
pytest -v
```

All 200+ tests must pass before opening a PR. If you add a feature, add a test for it.

## Opening a PR

1. Fork the repo and create a branch: `git checkout -b fix/your-fix-name`
2. Make your change
3. Run `pytest -v` and confirm all tests pass
4. Push and open a PR against `main`
5. Describe **what** changed and **why** in the PR description

## What makes a good issue

- For bugs: Python version, OS, the exact command you ran, the full traceback
- For features: the use case ("I want X so that Y"), not just the feature name
- For questions: check the README and existing issues first

## Code style

- Standard Python — no formatter enforced yet, but follow the style of the file you're editing
- No comments explaining *what* the code does — only *why* when the reason isn't obvious
- New functions need a one-line docstring

## License

By contributing, you agree your contributions are licensed under the MIT License.
