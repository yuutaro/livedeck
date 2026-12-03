# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for LDC (LLM Dynamic Cheetsheet) desktop bundle (Linux & Windows)."""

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
    (str(SRC / 'cheetsheet' / 'locales'), os.path.join('cheetsheet', 'locales')),
    (str(SRC / 'cheetsheet' / 'assets'), os.path.join('cheetsheet', 'assets')),
]

# Copy cheetsheet Python sources into `<bundle_root>/src/cheetsheet` so the managed
# external `stt-venv` subprocess can run `python -m cheetsheet.stt_worker` via PYTHONPATH.
for py_file in (SRC / 'cheetsheet').rglob('*.py'):
    rel = py_file.relative_to(SRC)
    datas.append((str(py_file), os.path.join('src', str(rel.parent))))

# Bundle the `uv` binary so portable installs can auto-build `<data_dir>/stt-venv` on demand.
binaries = []
_uv_bin = os.getenv('LDC_UV_BIN', '').strip() or shutil.which('uv')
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
    'cheetsheet.stt_worker',
    'cheetsheet.stt_runtime',
    'cheetsheet.stt_runtime_view',
    'cheetsheet.audio_playback',
    'cheetsheet.audio_wasapi',
    'cheetsheet.sample_catalog',
    'cheetsheet.demo_audio_dialog',
    'cheetsheet.setup_wizard',
    'cheetsheet.model_manager',
    'cheetsheet.model_manager_view',
    'yaml',
    'huggingface_hub',
    *collect_submodules('cheetsheet.analyzers'),
    *collect_submodules('cheetsheet.refiners'),
    *collect_submodules('cheetsheet.responders'),
    *collect_submodules('cheetsheet.stt'),
    *collect_submodules('cheetsheet.preparation'),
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

console_mode = os.getenv('LDC_BUILD_CONSOLE', '').strip() == '1'

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='LDC',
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
    name='LDC',
)
