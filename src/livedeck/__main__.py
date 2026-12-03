"""Run the desktop app from its source checkout."""

import argparse
import logging
import os
import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from .audio import create_audio_capture
from .gui import MainWindow
from .session import Session
from .stt_client import LocalSTT


def _has_fcitx_qt_plugin(plugin_dirs: tuple[Path, ...] | None = None) -> bool:
    """Return True if a Qt6 fcitx/fcitx5 platforminputcontexts plugin exists in PySide6 or QT_PLUGIN_PATH."""
    dirs: list[Path] = []
    if plugin_dirs is not None:
        dirs.extend(plugin_dirs)
    else:
        try:
            import PySide6
            dirs.append(Path(PySide6.__file__).resolve().parent / 'Qt' / 'plugins' / 'platforminputcontexts')
        except Exception:
            pass
        for raw in os.environ.get('QT_PLUGIN_PATH', '').split(os.pathsep):
            if raw:
                dirs.append(Path(raw) / 'platforminputcontexts')
    for d in dirs:
        if d.is_dir() and any('fcitx' in p.name.lower() for p in d.glob('*.so')):
            return True
    return False


def _configure_wayland_ime(
    env: dict[str, str] | None = None,
    *,
    platform: str | None = None,
    has_fcitx_plugin: bool | None = None,
) -> bool:
    """Unset QT_IM_MODULE=fcitx on Linux Wayland when PySide6 lacks the fcitx plugin.

    Qt6 on Wayland natively uses the Wayland text-input protocol (which Fcitx5 supports)
    when QT_IM_MODULE is unset; leaving QT_IM_MODULE=fcitx without the bundled plugin
    breaks Japanese IME input across all QLineEdit/QPlainTextEdit widgets.
    """
    target_env = os.environ if env is None else env
    plat = sys.platform if platform is None else platform
    if plat != 'linux':
        return False
    qpa = target_env.get('QT_QPA_PLATFORM', '').strip().lower()
    if qpa and not qpa.startswith('wayland'):
        return False
    is_wayland = target_env.get('XDG_SESSION_TYPE', '').strip().lower() == 'wayland' or bool(
        target_env.get('WAYLAND_DISPLAY', '').strip()
    )
    if not is_wayland:
        return False
    im = target_env.get('QT_IM_MODULE', '').strip().lower()
    if im not in ('fcitx', 'fcitx5'):
        return False
    plugin_present = _has_fcitx_qt_plugin() if has_fcitx_plugin is None else has_fcitx_plugin
    if plugin_present:
        return False
    target_env.pop('QT_IM_MODULE', None)
    return True


def main():
    # Frozen PyInstaller bundles invoke themselves with `--stt-worker` to spawn the STT subprocess.
    if len(sys.argv) >= 2 and sys.argv[1] == '--stt-worker':
        from .stt_worker import main as stt_worker_main
        return stt_worker_main(sys.argv[2:])

    logging.basicConfig(level=logging.INFO)
    _configure_wayland_ime()
    from .paths import TomlSettings, bundle_root, config_file
    root = bundle_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--setup', action='store_true', help='Launch the guided setup wizard on startup.')
    parser.add_argument('--smoke-test', action='store_true', help='Initialize MainWindow and exit (CI verification).')
    args, qt_args = parser.parse_known_args()
    app = QApplication([sys.argv[0], *qt_args])
    from .i18n import set_language
    from .setup_wizard import SetupWizard, needs_initial_setup

    storage = TomlSettings(config_file())
    set_language(str(storage.value('ui/language', 'auto') or 'auto'))
    workspace_path = args.workspace
    if not args.smoke_test and (args.setup or needs_initial_setup(storage)):
        wizard = SetupWizard(storage)
        wizard.exec()
        if workspace_path is None and wizard.created_workspace_path is not None:
            workspace_path = wizard.created_workspace_path
    stt = LocalSTT(root)
    capture = create_audio_capture(stt.audio, stt.flush)
    session = Session(stt, capture)
    window = MainWindow(session, workspace_path=workspace_path)
    if args.smoke_test:
        session.close()
        return 0
    app.aboutToQuit.connect(session.close)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
