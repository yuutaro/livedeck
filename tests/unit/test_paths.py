"""Unit tests for OS-standard paths, LDC_ENV=dev isolation, and TomlSettings."""

from pathlib import Path
import tomllib

from PySide6.QtCore import QSettings

from cheetsheet.paths import (
    TomlSettings,
    cache_dir,
    config_dir,
    config_file,
    data_dir,
    is_dev_env,
    models_dir,
    workspaces_dir,
)


def test_paths_linux_defaults_and_xdg():
    home = Path('/home/alice')
    assert is_dev_env({}) is False
    assert config_file({}, platform='linux', home=home) == Path('/home/alice/.config/LDC/config.toml')
    assert workspaces_dir({}, platform='linux', home=home) == Path('/home/alice/.local/share/LDC/workspaces')
    assert models_dir({}, platform='linux', home=home) == Path('/home/alice/.cache/LDC/models')

    xdg = {
        'XDG_CONFIG_HOME': '/srv/cfg',
        'XDG_DATA_HOME': '/srv/data',
        'XDG_CACHE_HOME': '/srv/cache',
    }
    assert config_dir(xdg, platform='linux', home=home) == Path('/srv/cfg/LDC')
    assert data_dir(xdg, platform='linux', home=home) == Path('/srv/data/LDC')
    assert cache_dir(xdg, platform='linux', home=home) == Path('/srv/cache/LDC')


def test_paths_windows_defaults():
    home = Path('/Users/alice')
    win_env = {
        'APPDATA': '/Users/alice/AppData/Roaming',
        'LOCALAPPDATA': '/Users/alice/AppData/Local',
    }
    assert config_file(win_env, platform='win32', home=home) == Path('/Users/alice/AppData/Roaming/LDC/config.toml')
    assert workspaces_dir(win_env, platform='win32', home=home) == Path('/Users/alice/AppData/Local/LDC/workspaces')
    assert models_dir(win_env, platform='win32', home=home) == Path('/Users/alice/AppData/Local/LDC/Cache/models')


def test_paths_dev_env_and_explicit_overrides():
    repo = Path('/work/ldc-repo')
    dev_env = {'LDC_ENV': 'dev'}
    assert is_dev_env(dev_env) is True
    assert config_file(dev_env, repo=repo) == Path('/work/ldc-repo/.dev/config/config.toml')
    assert workspaces_dir(dev_env, repo=repo) == Path('/work/ldc-repo/.dev/data/workspaces')
    assert cache_dir(dev_env, repo=repo) == Path('/work/ldc-repo/.dev/cache')
    assert models_dir(dev_env, repo=repo) == Path('/work/ldc-repo/models')

    override_env = {
        'LDC_ENV': 'dev',
        'LDC_CONFIG_DIR': '/tmp/custom-cfg',
        'LDC_DATA_DIR': '/tmp/custom-data',
        'LDC_CACHE_DIR': '/tmp/custom-cache',
        'LDC_MODELS_DIR': '/tmp/custom-models',
    }
    assert config_file(override_env, repo=repo) == Path('/tmp/custom-cfg/config.toml')
    assert workspaces_dir(override_env, repo=repo) == Path('/tmp/custom-data/workspaces')
    assert cache_dir(override_env, repo=repo) == Path('/tmp/custom-cache')
    assert models_dir(override_env, repo=repo) == Path('/tmp/custom-models')


def test_toml_settings_roundtrip_and_qsettings_compat(tmp_path):
    cfg = tmp_path / 'config' / 'config.toml'
    s = TomlSettings(cfg)
    assert s.status() == QSettings.Status.NoError
    assert s.value('llm/url', 'http://default') == 'http://default'
    assert s.value('ui/developer_mode', False, type=bool) is False

    s.setValue('llm/url', 'http://127.0.0.1:8000/v1')
    s.setValue('llm/disable_thinking', True)
    s.setValue('interview/interviewer_silence_ms', 500)
    s.setValue('interview/workspace', '/tmp/新浜飲料')
    s.setValue('interview/recent_workspaces', '["/tmp/a", "/tmp/b"]')
    s.setValue('ui/developer_mode', False)
    s.sync()

    assert cfg.is_file()
    parsed = tomllib.loads(cfg.read_text(encoding='utf-8'))
    assert parsed['llm']['url'] == 'http://127.0.0.1:8000/v1'
    assert parsed['llm']['disable_thinking'] is True
    assert parsed['interview']['interviewer_silence_ms'] == 500
    assert parsed['interview']['workspace'] == '/tmp/新浜飲料'

    reloaded = TomlSettings(cfg)
    assert reloaded.value('llm/url') == 'http://127.0.0.1:8000/v1'
    assert reloaded.value('llm/disable_thinking', False, type=bool) is True
    assert reloaded.value('interview/interviewer_silence_ms', 900, type=int) == 500
    assert reloaded.value('ui/developer_mode', True, type=bool) is False

    reloaded.remove('llm/url')
    assert reloaded.value('llm/url', 'fallback') == 'fallback'
    reloaded2 = TomlSettings(cfg)
    assert reloaded2.value('llm/url', 'fallback') == 'fallback'
