"""API keys: from an environment variable, else the macOS login Keychain.

Keys never live in the project or in Git. To store one:

    security add-generic-password -U -a "$USER" -s macro-dsge.fred-api-key -w
    security add-generic-password -U -a "$USER" -s macro-dsge.llm-api-key -w

(``-w`` last, without a value, makes ``security`` prompt for it, so the key stays
out of shell history.)

Every lookup returns ``None`` when the key is missing, so callers can fall
back to the keyless path.
"""

from __future__ import annotations

import os
import subprocess

KEYS = {
    "fred": ("FRED_API_KEY", "macro-dsge.fred-api-key"),
    "llm": ("LLM_API_KEY", "macro-dsge.llm-api-key"),            # any OpenAI-compatible chat API
    "deepseek": ("DEEPSEEK_API_KEY", "macro-dsge.deepseek-api-key"),  # used when no LLM key is set
    "alpaca_id": ("APCA_API_KEY_ID", "macro-dsge.alpaca-key-id"),
    "alpaca_secret": ("APCA_API_SECRET_KEY", "macro-dsge.alpaca-secret-key"),
}


def api_key(name: str) -> str | None:
    return _lookup(name)[0]


def key_source(name: str) -> str | None:
    """'env', 'keychain' or None: where a key comes from, without returning it."""
    return _lookup(name)[1]


def _lookup(name: str) -> tuple[str | None, str | None]:
    env, service = KEYS[name]
    if os.environ.get(env, "").strip():
        return os.environ[env].strip(), "env"
    try:
        out = subprocess.run(["/usr/bin/security", "find-generic-password", "-s", service, "-w"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None, None
    key = out.stdout.strip()
    return (key, "keychain") if out.returncode == 0 and key else (None, None)


def scrub(text: str, *secrets: str | None) -> str:
    """Remove key values from an error message before it is logged."""
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text
