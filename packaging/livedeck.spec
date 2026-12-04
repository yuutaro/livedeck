# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for LiveDeck desktop bundle (Linux & Windows)."""

import os
from pathlib import Path
import shutil
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
SRC = ROOT / 'src'
SAMPLE_WS_DIRS = (
    ROOT / 'examples' / 'workspaces' / 'niihama-beverage-ja',
    ROOT / 'examples' / 'workspaces' / 'niihama-beverage-en',
)

datas = [
    (str(SRC / 'livedeck' / 'locales'), os.path.join('livedeck', 'locales')),
    (str(SRC / 'livedeck' / 'assets'), os.path.join('livedeck', 'assets')),
]
for _legal_file in ('LICENSE', 'THIRD_PARTY_LICENSES.md'):
    _legal_path = ROOT / _legal_file
    if _legal_path.is_file():
        datas.append((str(_legal_path), '.'))

# Copy livedeck Python sources into `<bundle_root>/src/livedeck` so the managed
# external `stt-venv` subprocess can run `python -m livedeck.stt_worker` via PYTHONPATH.
for py_file in (SRC / 'livedeck').rglob('*.py'):
    rel = py_file.relative_to(SRC)
    datas.append((str(py_file), os.path.join('src', str(rel.parent))))

# Bundle the `uv` binary so portable installs can auto-build `<data_dir>/stt-venv` on demand.
binaries = []
_uv_bin = os.getenv('LIVEDECK_UV_BIN', '').strip() or shutil.which('uv')
if _uv_bin and Path(_uv_bin).is_file():
    binaries.append((str(Path(_uv_bin).resolve()), 'bin'))

# Include JA/EN sample workspaces (including completed demo session JSONs, excluding large WAV files).
for sample_dir in SAMPLE_WS_DIRS:
    if not sample_dir.is_dir():
        continue
    for item in sample_dir.rglob('*'):
        if not item.is_file():
            continue
        if item.suffix.lower() == '.wav':
            continue
        rel = item.relative_to(ROOT)
        datas.append((str(item), str(rel.parent)))

try:
    datas += collect_data_files('bunkai')
except Exception:
    pass
try:
    # janome mmaps sysdic/*.py directly from disk rather than importing them.
    datas += collect_data_files('janome', include_py_files=True)
except Exception:
    pass

hiddenimports = [
    'livedeck.stt_worker',
    'livedeck.stt_runtime',
    'livedeck.stt_runtime_view',
    'livedeck.audio_playback',
    'livedeck.audio_wasapi',
    'livedeck.sample_catalog',
    'livedeck.demo_audio_dialog',
    'livedeck.setup_wizard',
    'livedeck.model_manager',
    'livedeck.model_manager_view',
    'yaml',
    'huggingface_hub',
    'keyring',
    *collect_submodules('keyring.backends'),
    *collect_submodules('livedeck.analyzers'),
    *collect_submodules('livedeck.refiners'),
    *collect_submodules('livedeck.responders'),
    *collect_submodules('livedeck.stt'),
    *collect_submodules('livedeck.preparation'),
]
if sys.platform == 'win32':
    hiddenimports.append('pyaudiowpatch')

excludes = [
    'tkinter',
    'pytest',
    'IPython',
    'jupyter',
    'notebook',
]

block_cipher = None

a = Analysis(
    [str(ROOT / 'packaging' / 'entry.py')],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

if sys.platform.startswith('linux'):
    # Do not bundle distro-specific libfontconfig so host /etc/fonts rules match cleanly.
    a.binaries = [b for b in a.binaries if not os.path.basename(b[0]).startswith('libfontconfig')]

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

console_mode = os.getenv('LIVEDECK_BUILD_CONSOLE', '').strip() == '1'

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='LiveDeck',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=console_mode,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='LiveDeck',
)
