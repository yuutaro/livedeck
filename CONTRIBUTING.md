# Contributing to LiveDeck

Thank you for your interest in contributing to **LiveDeck**!

## Development Setup

LiveDeck supports **Python 3.12–3.15** (**Python 3.14** is the primary development, build, and STT runtime version pinned via `.python-version`) and uses [`uv`](https://github.com/astral-sh/uv) (`uv.lock` + `uv sync`) for environment management.

```bash
git clone https://github.com/yuutaro/livedeck.git
cd livedeck
uv sync --extra test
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
LIVEDECK_ENV=dev uv run livedeck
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
QT_QPA_PLATFORM=offscreen uv run pytest -q
```

### Localization Parity

All user-facing UI strings live in:

- `src/livedeck/locales/en.yaml`
- `src/livedeck/locales/ja.yaml`

Both files must keep identical key sets. `tests/unit/test_i18n.py` automatically verifies key parity.

## Branching, PR & Release Workflow

LiveDeck uses a simple **GitHub Flow** tailored for a small OSS project:

### Branching & Pull Requests

- **`master`** is the single long-lived, always-releasable branch. Direct pushes, force-pushes, and branch deletion are blocked by GitHub branch rules.
- Create a short-lived topic branch from `master` for every change using prefixes such as `feat/*`, `fix/*`, `docs/*`, `chore/*`, `ci/*`, or `refactor/*`.
- Open a Pull Request targeting `master` (referencing any related issue with `Closes #<id>` or `Refs #<id>`).
- **CI must pass** across all required checks (`Offline Retrieval Eval` and the full test suite on Linux/Windows × Python 3.14) before merging. Other supported Python versions (3.12, 3.13, 3.15) run a dependency-resolution + import smoke test on both OSes.
- PRs are merged using **Squash and merge only**, and merged topic branches are automatically deleted.

### Releases (Tag-Triggered CD)

1. Bump `version` in `pyproject.toml` (and `uv.lock` via `uv lock`) on a topic branch (e.g., `chore/release-v0.1.0`) and Squash-merge the PR into `master` once CI passes.
2. Tag the merged `master` commit with a semantic version tag (`vX.Y.Z`) and push the tag:
   ```bash
   git checkout master && git pull
   git tag v0.1.0
   git push origin v0.1.0
   ```
3. Pushing a `v*` tag automatically triggers the release CD workflows (GitHub Releases desktop bundles and PyPI publishing).

## Submitting Changes

1. Fork the repository (or create a topic branch if you have write access) from `master`.
2. Keep pull requests focused and include unit or GUI tests for behavioral changes.
3. Ensure `QT_QPA_PLATFORM=offscreen uv run pytest -q` passes cleanly before opening a PR.
4. For major architectural or UX changes, please open an issue first to discuss the design.

## License

By contributing to LiveDeck, you agree that your contributions will be licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** (see [LICENSE](LICENSE)).
