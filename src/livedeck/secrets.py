"""OS-native encrypted secret storage (Keyring) for API keys with safe fallback.

Stores LLM and STT API keys in the OS credential store (Windows Credential Manager,
Linux Secret Service / KWallet / GNOME Keyring, macOS Keychain) so plaintext secrets
are never written to `config.toml`.

When running under pytest or in headless environments without an unlocked keyring,
operations degrade safely to in-memory only without raising errors.
"""

from __future__ import annotations

import os

from .paths import is_dev_env

SERVICE_NAME = 'LiveDeck'
DEV_SERVICE_NAME = 'LiveDeck-dev'
LLM_API_KEY_NAME = 'llm_api_key'
STT_API_KEY_NAME = 'stt_api_key'


def service_name() -> str:
    """Return the OS keyring service name, isolated when `LIVEDECK_ENV=dev`."""
    return DEV_SERVICE_NAME if is_dev_env() else SERVICE_NAME


def _keyring_disabled() -> bool:
    if os.environ.get('LIVEDECK_DISABLE_KEYRING', '').strip() in ('1', 'true', 'yes'):
        return True
    if os.environ.get('PYTEST_CURRENT_TEST'):
        return True
    return False


def load_secret(name: str) -> str:
    """Load a secret from the OS keyring, returning '' if unavailable or unset."""
    if _keyring_disabled():
        return ''
    try:
        import keyring

        val = keyring.get_password(service_name(), name)
        return (val or '').strip()
    except Exception:
        return ''


def save_secret(name: str, value: str) -> bool:
    """Persist a secret in the OS keyring (or delete it if blank). Returns True on success."""
    if _keyring_disabled():
        return False
    cleaned = (value or '').strip()
    if not cleaned:
        return delete_secret(name)
    try:
        import keyring

        keyring.set_password(service_name(), name, cleaned)
        return True
    except Exception:
        return False


def delete_secret(name: str) -> bool:
    """Delete a secret from the OS keyring if present."""
    if _keyring_disabled():
        return False
    try:
        import keyring

        keyring.delete_password(service_name(), name)
        return True
    except Exception:
        return False


def resolve_secret(env_var: str, secret_name: str, *, legacy_storage=None, legacy_key: str = '') -> str:
    """Resolve an API key in priority order: OS keyring -> legacy plaintext migration -> env var."""
    stored = load_secret(secret_name)
    if stored:
        if legacy_storage is not None and legacy_key:
            try:
                if legacy_storage.value(legacy_key, ''):
                    legacy_storage.remove(legacy_key)
            except Exception:
                pass
        return stored
    if legacy_storage is not None and legacy_key:
        try:
            legacy = str(legacy_storage.value(legacy_key, '') or '').strip()
        except Exception:
            legacy = ''
        if legacy:
            save_secret(secret_name, legacy)
            try:
                legacy_storage.remove(legacy_key)
            except Exception:
                pass
            return legacy
    return os.environ.get(env_var, '').strip()
