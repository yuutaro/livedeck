"""Unit tests for desktop entrypoint helpers (`cheetsheet.__main__`)."""

from cheetsheet.__main__ import _configure_wayland_ime


def test_configure_wayland_ime_unsets_fcitx_when_plugin_missing():
    env = {
        'XDG_SESSION_TYPE': 'wayland',
        'WAYLAND_DISPLAY': 'wayland-1',
        'QT_IM_MODULE': 'fcitx',
    }
    assert _configure_wayland_ime(env, platform='linux', has_fcitx_plugin=False) is True
    assert 'QT_IM_MODULE' not in env


def test_configure_wayland_ime_preserves_when_plugin_present_or_non_wayland():
    env_with_plugin = {
        'XDG_SESSION_TYPE': 'wayland',
        'QT_IM_MODULE': 'fcitx5',
    }
    assert _configure_wayland_ime(env_with_plugin, platform='linux', has_fcitx_plugin=True) is False
    assert env_with_plugin['QT_IM_MODULE'] == 'fcitx5'

    env_x11 = {
        'XDG_SESSION_TYPE': 'x11',
        'QT_IM_MODULE': 'fcitx',
    }
    assert _configure_wayland_ime(env_x11, platform='linux', has_fcitx_plugin=False) is False
    assert env_x11['QT_IM_MODULE'] == 'fcitx'

    env_win = {
        'WAYLAND_DISPLAY': 'wayland-1',
        'QT_IM_MODULE': 'fcitx',
    }
    assert _configure_wayland_ime(env_win, platform='win32', has_fcitx_plugin=False) is False
    assert env_win['QT_IM_MODULE'] == 'fcitx'
