"""The pre-registered backtest settings (config/backtest.toml) and their fingerprint."""

from __future__ import annotations

import hashlib
import tomllib

from macro_dsge.paths import CONFIG_DIR

CONFIG_FILE = CONFIG_DIR / "backtest.toml"


def load_config() -> dict:
    return tomllib.loads(CONFIG_FILE.read_text(encoding="utf-8"))


def config_hash() -> str:
    return hashlib.sha256(CONFIG_FILE.read_bytes()).hexdigest()[:12]
