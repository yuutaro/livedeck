"""Cross-platform PyInstaller build & archive helper for LiveDeck (Linux & Windows)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / 'packaging' / 'livedeck.spec'
DIST_DIR = ROOT / 'dist'
BUILD_DIR = ROOT / 'build'


def archive_name(*, system: str | None = None, machine: str | None = None, version: str = '') -> str:
    sys_name = (system or platform.system()).lower()
    os_tag = 'windows' if sys_name.startswith('win') else ('macos' if sys_name == 'darwin' else 'linux')
    arch_raw = (machine or platform.machine()).lower()
    arch_tag = 'x86_64' if arch_raw in ('amd64', 'x86_64', 'x64') else arch_raw
    ver = f'-{version}' if version else ''
    return f'LiveDeck{ver}-{os_tag}-{arch_tag}'


def build_bundle(*, console: bool = False, make_archive: bool = True, version: str = '') -> Path:
    env = dict(os.environ)
    if console:
        env['LIVEDECK_BUILD_CONSOLE'] = '1'
    cmd = [
        sys.executable, '-m', 'PyInstaller',
        '--clean', '--noconfirm',
        '--distpath', str(DIST_DIR),
        '--workpath', str(BUILD_DIR),
        str(SPEC),
    ]
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    bundle_dir = DIST_DIR / 'LiveDeck'
    if not bundle_dir.is_dir():
        raise RuntimeError(f'Expected PyInstaller bundle directory at {bundle_dir}')
    if not make_archive:
        return bundle_dir

    base = DIST_DIR / archive_name(version=version)
    fmt = 'zip' if sys.platform == 'win32' else 'gztar'
    archive_path = Path(shutil.make_archive(str(base), fmt, root_dir=DIST_DIR, base_dir='LiveDeck'))
    print(f'Created archive: {archive_path}')
    return archive_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Build standalone LiveDeck desktop package via PyInstaller.')
    parser.add_argument('--console', action='store_true', help='Enable console window (useful for debugging).')
    parser.add_argument('--no-archive', action='store_true', help='Skip creating .tar.gz / .zip archive.')
    parser.add_argument('--version', default='', help='Optional version tag embedded in archive filename.')
    args = parser.parse_args(argv)
    build_bundle(console=args.console, make_archive=not args.no_archive, version=args.version)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
