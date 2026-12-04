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

### Developer Mode (`LIVEDECK_ENV=dev`) vs. In-App Developer Views

LiveDeck intentionally separates two concepts:

1. **Developer Mode (`LIVEDECK_ENV=dev`)** — **Environment isolation** controlled by an environment variable.
   - Isolates all runtime files under `<repo>/.dev/` so development never touches your production `~/.config/LiveDeck` or `~/.local/share/LiveDeck`.
   - Isolates OS Keyring secrets under the `LiveDeck-dev` service name.
   - Appends `[DEV]` to the main window title.
2. **Developer Views (`ui/show_developer_views`)** — **In-app UI toggle** in **Settings → Developer Views** (default: **OFF** so you can verify the production UI appearance first).
   - Reveals evaluation tabs (STT / Refiner / Analyzer / Answer / Replay) and the live pipeline status panel.

Launch in isolated Developer Mode:

```bash
./launch.sh
# or directly:
LIVEDECK_ENV=dev PYTHONPATH=src .venv/bin/python -m livedeck
```

### `.dev/` Directory Layout (Git-Ignored)

All development runtime data and external dependencies are consolidated under `.dev/` (entirely git-ignored so `rm -rf .dev` safely resets your local dev state):

```text
.dev/
├── config/config.toml      # LIVEDECK_CONFIG_DIR
├── data/
│   ├── workspaces/         # Working dev workspaces (isolated from examples/workspaces/)
│   └── stt-venv/           # Managed local STT venv (LIVEDECK_STT_VENV_DIR)
├── cache/                  # LIVEDECK_CACHE_DIR
└── models/                 # Downloaded local STT models (LIVEDECK_MODELS_DIR)
```

Starter templates (git-tracked outside `.dev/`):

- [`.env.example`](.env.example) — environment variables and path overrides
- [`examples/dev/config.toml.example`](examples/dev/config.toml.example) — copy to `.dev/config/config.toml` if you want a pre-filled dev config

`examples/workspaces/` holds the immutable sample workspace templates shipped to users. During development, always work on copies inside `.dev/data/workspaces/`.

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
