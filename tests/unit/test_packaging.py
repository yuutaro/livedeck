"""Unit tests for PyInstaller frozen runtime support, STT worker launcher, and CI/build configs."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import yaml

from livedeck import paths, stt_client


def _load_build_module():
    spec = importlib.util.spec_from_file_location(
        'ldc_packaging_build',
        Path(__file__).resolve().parents[2] / 'packaging' / 'build.py',
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bundle_root_and_frozen_flag(tmp_path: Path, monkeypatch):
    assert paths.is_frozen() is False
    assert (paths.bundle_root() / 'src' / 'livedeck').is_dir()

    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, '_MEIPASS', str(tmp_path), raising=False)
    assert paths.is_frozen() is True
    assert paths.bundle_root() == tmp_path.resolve()


def test_stt_worker_launcher_resolution(qt_app, tmp_path: Path, monkeypatch):
    monkeypatch.setenv('LIVEDECK_DATA_DIR', str(tmp_path / 'data'))
    # 1. LIVEDECK_STT_PYTHON takes highest precedence
    monkeypatch.setenv('LIVEDECK_STT_PYTHON', '/custom/python')
    stt = stt_client.LocalSTT(tmp_path)
    assert stt.command[:3] == ('/custom/python', '-m', 'livedeck.stt_worker')
    monkeypatch.delenv('LIVEDECK_STT_PYTHON', raising=False)

    # 2. Frozen mode falls back to self-exec `--stt-worker` when .venv-stt is absent
    monkeypatch.setattr(stt_client, 'is_frozen', lambda: True)
    stt_frozen = stt_client.LocalSTT(tmp_path)
    assert stt_frozen.command[:2] == (sys.executable, '--stt-worker')

    # 3. Windows .venv-stt/Scripts/python.exe is detected when present
    monkeypatch.setattr(sys, 'platform', 'win32')
    win_py = tmp_path / '.venv-stt' / 'Scripts' / 'python.exe'
    win_py.parent.mkdir(parents=True)
    win_py.write_text('', encoding='utf-8')
    stt_win = stt_client.LocalSTT(tmp_path)
    assert stt_win.command[:3] == (str(win_py), '-m', 'livedeck.stt_worker')


def test_archive_name_formatting():
    build_mod = _load_build_module()
    assert build_mod.archive_name(system='Linux', machine='x86_64') == 'LiveDeck-linux-x86_64'
    assert build_mod.archive_name(system='Windows', machine='AMD64', version='v1.0.0') == 'LiveDeck-v1.0.0-windows-x86_64'


def test_github_workflows_are_valid_yaml():
    root = Path(__file__).resolve().parents[2]
    for name in ('ci.yml', 'build.yml', 'publish.yml'):
        data = yaml.safe_load((root / '.github' / 'workflows' / name).read_text(encoding='utf-8'))
        assert isinstance(data, dict) and 'jobs' in data


def test_sample_workspace_source_dir_falls_back_to_wheel_package_data(tmp_path: Path, monkeypatch):
    from livedeck import sample_catalog

    # Simulate wheel install: repo_root has no `examples/workspaces`, while package dir has `sample_workspaces/`
    fake_repo = tmp_path / 'site-parent'
    fake_repo.mkdir()
    fake_pkg = tmp_path / 'site-packages' / 'livedeck'
    bundled_ja = fake_pkg / 'sample_workspaces' / 'niihama-beverage-ja'
    bundled_ja.mkdir(parents=True)
    (bundled_ja / 'workspace.json').write_text('{}', encoding='utf-8')

    monkeypatch.setattr(sample_catalog, 'repo_root', lambda: fake_repo)
    monkeypatch.setattr(sample_catalog, '__file__', str(fake_pkg / 'sample_catalog.py'))

    resolved = sample_catalog.sample_workspace_source_dir('niihama-beverage-ja')
    assert resolved == bundled_ja


def test_stt_worker_pythonpath_uses_clean_shim_for_wheel_install(tmp_path: Path):
    fake_site = tmp_path / 'site-packages'
    fake_pkg = fake_site / 'livedeck'
    fake_pkg.mkdir(parents=True)
    (fake_pkg / '__init__.py').write_text('"""pkg"""\n', encoding='utf-8')
    (fake_site / 'numpy').mkdir()
    shim_root = tmp_path / 'cache' / 'stt-pythonpath'

    pp = paths.stt_worker_pythonpath(root=tmp_path / 'nonexistent', pkg_dir=fake_pkg, shim_root=shim_root)
    assert pp == shim_root
    assert (pp / 'livedeck' / '__init__.py').is_file()
    assert not (pp / 'numpy').exists()
