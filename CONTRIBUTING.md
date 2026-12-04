# Contributing to LiveDeck

Thank you for your interest in contributing to **LiveDeck**!

## Development Setup

LiveDeck targets **Python 3.12** and uses [`uv`](https://github.com/astral-sh/uv) for environment management.

```bash
git clone https://github.com/yuutaro/livedeck.git
cd livedeck
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[test]'
```

Launch the desktop app from source:

```bash
PYTHONPATH=src .venv/bin/python -m livedeck
```

## Running Tests

Run the test suite (unit + headless Qt GUI tests):

```bash
PYTHONPATH=.:src QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q
```

### Localization Parity

All user-facing UI strings live in:

- `src/livedeck/locales/en.yaml`
- `src/livedeck/locales/ja.yaml`

Both files must keep identical key sets. `tests/unit/test_i18n.py` automatically verifies key parity.

## Submitting Changes

1. Fork the repository and create a feature branch from `master`.
2. Keep pull requests focused and include unit or GUI tests for behavioral changes.
3. Ensure `pytest` passes cleanly before opening a PR.
4. For major architectural or UX changes, please open an issue first to discuss the design.

## License

By contributing to LiveDeck, you agree that your contributions will be licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** (see [LICENSE](LICENSE)).
