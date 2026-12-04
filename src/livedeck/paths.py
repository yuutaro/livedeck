"""OS-standard application paths, LIVEDECK_ENV=dev isolation, and TOML-backed settings store."""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import tomllib
from typing import Any

APP_DIR_NAME = 'LiveDeck'


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller frozen bundle."""
    return bool(getattr(sys, 'frozen', False))


def bundle_root() -> Path:
    """Return the bundled resource root (`sys._MEIPASS` when frozen, otherwise repo root)."""
    meipass = getattr(sys, '_MEIPASS', None)
    if meipass:
        return Path(meipass).resolve()
    return Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    """Return the source checkout root directory (or bundle root when frozen)."""
    return bundle_root()


def is_dev_env(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    return source.get('LIVEDECK_ENV', '').strip().lower() == 'dev'


def _override_dir(env: Mapping[str, str], var: str) -> Path | None:
    raw = env.get(var, '').strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def _abs_or_fallback(raw: str, fallback: Path, *, platform: str = '') -> Path:
    if raw:
        p = Path(raw).expanduser()
        if p.is_absolute() or (platform != 'win32' and raw.startswith('/')):
            return p
    return fallback


def config_dir(
    env: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
    repo: Path | None = None,
    home: Path | None = None,
) -> Path:
    source = os.environ if env is None else env
    override = _override_dir(source, 'LIVEDECK_CONFIG_DIR')
    if override is not None:
        return override
    if is_dev_env(source):
        return (repo if repo is not None else repo_root()) / '.dev' / 'config'
    plat = sys.platform if platform is None else platform
    h = Path.home() if home is None else home
    if plat == 'win32':
        base = _abs_or_fallback(source.get('APPDATA', ''), h / 'AppData' / 'Roaming', platform=plat)
        return base / APP_DIR_NAME
    base = _abs_or_fallback(source.get('XDG_CONFIG_HOME', ''), h / '.config', platform=plat)
    return base / APP_DIR_NAME


def config_file(
    env: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
    repo: Path | None = None,
    home: Path | None = None,
) -> Path:
    return config_dir(env, platform=platform, repo=repo, home=home) / 'config.toml'


def data_dir(
    env: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
    repo: Path | None = None,
    home: Path | None = None,
) -> Path:
    source = os.environ if env is None else env
    override = _override_dir(source, 'LIVEDECK_DATA_DIR')
    if override is not None:
        return override
    if is_dev_env(source):
        return (repo if repo is not None else repo_root()) / '.dev' / 'data'
    plat = sys.platform if platform is None else platform
    h = Path.home() if home is None else home
    if plat == 'win32':
        base = _abs_or_fallback(source.get('LOCALAPPDATA', ''), h / 'AppData' / 'Local', platform=plat)
        return base / APP_DIR_NAME
    base = _abs_or_fallback(source.get('XDG_DATA_HOME', ''), h / '.local' / 'share', platform=plat)
    return base / APP_DIR_NAME


def workspaces_dir(
    env: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
    repo: Path | None = None,
    home: Path | None = None,
) -> Path:
    return data_dir(env, platform=platform, repo=repo, home=home) / 'workspaces'


def cache_dir(
    env: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
    repo: Path | None = None,
    home: Path | None = None,
) -> Path:
    source = os.environ if env is None else env
    override = _override_dir(source, 'LIVEDECK_CACHE_DIR')
    if override is not None:
        return override
    if is_dev_env(source):
        return (repo if repo is not None else repo_root()) / '.dev' / 'cache'
    plat = sys.platform if platform is None else platform
    h = Path.home() if home is None else home
    if plat == 'win32':
        base = _abs_or_fallback(source.get('LOCALAPPDATA', ''), h / 'AppData' / 'Local', platform=plat)
        return base / APP_DIR_NAME / 'Cache'
    base = _abs_or_fallback(source.get('XDG_CACHE_HOME', ''), h / '.cache', platform=plat)
    return base / APP_DIR_NAME


def models_dir(
    env: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
    repo: Path | None = None,
    home: Path | None = None,
) -> Path:
    source = os.environ if env is None else env
    override = _override_dir(source, 'LIVEDECK_MODELS_DIR')
    if override is not None:
        return override
    if is_dev_env(source):
        return (repo if repo is not None else repo_root()) / '.dev' / 'models'
    return cache_dir(source, platform=platform, repo=repo, home=home) / 'models'


def stt_venv_dir(
    env: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
    repo: Path | None = None,
    home: Path | None = None,
) -> Path:
    """Return the app-managed local STT virtual environment directory."""
    source = os.environ if env is None else env
    override = _override_dir(source, 'LIVEDECK_STT_VENV_DIR')
    if override is not None:
        return override
    return data_dir(source, platform=platform, repo=repo, home=home) / 'stt-venv'


def stt_venv_python(
    venv_dir: Path | None = None,
    *,
    platform: str | None = None,
) -> Path:
    """Return the Python executable path inside an STT virtual environment."""
    base = stt_venv_dir() if venv_dir is None else Path(venv_dir)
    plat = sys.platform if platform is None else platform
    if plat == 'win32':
        return base / 'Scripts' / 'python.exe'
    return base / 'bin' / 'python'


def bundled_uv_path(*, root: Path | None = None, platform: str | None = None) -> Path | None:
    """Locate a bundled `uv` binary inside the application bundle, if present."""
    base = bundle_root() if root is None else Path(root)
    plat = sys.platform if platform is None else platform
    exe_name = 'uv.exe' if plat == 'win32' else 'uv'
    for candidate in (base / 'bin' / exe_name, base / exe_name):
        if candidate.is_file():
            return candidate
    return None


def stt_worker_pythonpath(
    root: Path | None = None,
    *,
    pkg_dir: Path | None = None,
    shim_root: Path | None = None,
) -> Path:
    """Return a clean `PYTHONPATH` directory exposing only the `livedeck` package.

    - Source checkouts and PyInstaller bundles have `<root>/src/livedeck` (no third-party packages).
    - Pure Python wheel installs live in `site-packages/livedeck`, where exposing `site-packages`
      directly on `PYTHONPATH` could shadow `stt-venv`'s own C extensions (e.g. `numpy`/`torch`
      across Python versions). For wheel installs, expose an isolated `<cache_dir>/stt-pythonpath`
      directory containing only `livedeck`.
    """
    base = bundle_root() if root is None else Path(root)
    src_dir = base / 'src'
    if (src_dir / 'livedeck').is_dir():
        return src_dir

    actual_pkg = Path(__file__).resolve().parent if pkg_dir is None else Path(pkg_dir).resolve()
    pkg_parent = actual_pkg.parent
    if pkg_parent.name == 'src' and (pkg_parent / 'livedeck').is_dir():
        return pkg_parent

    shim_dir = (cache_dir() / 'stt-pythonpath') if shim_root is None else Path(shim_root)
    shim_dir.mkdir(parents=True, exist_ok=True)
    link_path = shim_dir / 'livedeck'
    try:
        if link_path.is_symlink():
            if link_path.resolve() == actual_pkg:
                return shim_dir
            link_path.unlink()
        elif link_path.exists():
            import shutil
            shutil.rmtree(link_path)
        os.symlink(actual_pkg, link_path, target_is_directory=True)
        return shim_dir
    except OSError:
        # Windows without Developer Mode / symlink privilege: mirror only `.py` files into shim dir.
        import shutil

        if link_path.exists():
            shutil.rmtree(link_path)
        shutil.copytree(
            actual_pkg,
            link_path,
            ignore=shutil.ignore_patterns(
                '__pycache__', '*.pyc', 'locales', 'assets', 'sample_workspaces',
            ),
        )
        return shim_dir


def _toml_key(name: str) -> str:
    if name and all(c.isalnum() or c in '_-' for c in name):
        return name
    return json.dumps(name, ensure_ascii=False)


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return 'true' if val else 'false'
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(val)
    if isinstance(val, str):
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, (list, tuple)):
        return '[' + ', '.join(_toml_value(item) for item in val) + ']'
    return json.dumps(str(val), ensure_ascii=False)


def _dump_toml(data: Mapping[str, Any]) -> str:
    lines: list[str] = []
    scalars: list[tuple[str, Any]] = []
    tables: list[tuple[str, Mapping[str, Any]]] = []
    for k in sorted(data):
        v = data[k]
        if isinstance(v, Mapping):
            tables.append((k, v))
        elif v is not None:
            scalars.append((k, v))
    for k, v in scalars:
        lines.append(f'{_toml_key(k)} = {_toml_value(v)}')
    for section, mapping in tables:
        entries = [(k, v) for k, v in sorted(mapping.items()) if v is not None]
        if not entries:
            continue
        if lines:
            lines.append('')
        lines.append(f'[{_toml_key(section)}]')
        for k, v in entries:
            lines.append(f'{_toml_key(k)} = {_toml_value(v)}')
    return '\n'.join(lines) + ('\n' if lines else '')


class TomlSettings:
    """TOML-backed settings store implementing the QSettings subset used by the desktop app."""

    def __init__(self, path: Path | str):
        self.path = Path(path).expanduser()
        self._data: dict[str, Any] = {}
        self._error = False
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            self._data = {}
            self._error = False
            return
        try:
            raw = tomllib.loads(self.path.read_text(encoding='utf-8'))
            self._data = dict(raw) if isinstance(raw, dict) else {}
            self._error = False
        except (OSError, tomllib.TOMLDecodeError):
            self._data = {}
            self._error = True

    def _split_key(self, key: str) -> tuple[str | None, str]:
        if '/' in key:
            section, field = key.split('/', 1)
            return section, field
        return None, key

    def value(self, key: str, default: Any = None, type: type | None = None) -> Any:  # noqa: A002
        section, field = self._split_key(key)
        if section is None:
            found = field in self._data
            val = self._data.get(field, default)
        else:
            table = self._data.get(section)
            if isinstance(table, dict) and field in table:
                found = True
                val = table[field]
            else:
                found = False
                val = default
        if not found:
            return default
        if type is bool:
            if isinstance(val, bool):
                return val
            if isinstance(val, str):
                return val.strip().lower() in ('1', 'true', 'yes', 'on')
            return bool(val)
        if type is int:
            try:
                return int(val)
            except (TypeError, ValueError):
                return default
        if type is float:
            try:
                return float(val)
            except (TypeError, ValueError):
                return default
        if type is str:
            return str(val)
        return val

    def setValue(self, key: str, val: Any) -> None:  # noqa: N802
        section, field = self._split_key(key)
        if val is None:
            self.remove(key)
            return
        if section is None:
            self._data[field] = val
        else:
            table = self._data.setdefault(section, {})
            if not isinstance(table, dict):
                table = {}
                self._data[section] = table
            table[field] = val
        self.sync()

    def remove(self, key: str) -> None:
        section, field = self._split_key(key)
        changed = False
        if section is None:
            changed = self._data.pop(field, None) is not None
        else:
            table = self._data.get(section)
            if isinstance(table, dict) and field in table:
                del table[field]
                if not table:
                    del self._data[section]
                changed = True
        if changed:
            self.sync()

    def sync(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            content = _dump_toml(self._data)
            tmp = None
            try:
                with NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent, delete=False) as f:
                    tmp = Path(f.name)
                    f.write(content)
                    f.flush()
                os.replace(tmp, self.path)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
            self._error = False
        except OSError:
            self._error = True

    def status(self):
        from PySide6.QtCore import QSettings

        return QSettings.Status.AccessError if self._error else QSettings.Status.NoError
