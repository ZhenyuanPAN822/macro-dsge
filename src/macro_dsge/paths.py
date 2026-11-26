"""Project directories. Override the data/output root with MACRO_DSGE_HOME."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
BUNDLE_DIR = PROJECT_ROOT / "bundle"

_home = Path(os.environ.get("MACRO_DSGE_HOME", PROJECT_ROOT))
DATA_DIR = _home / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = _home / "output"
SNAPSHOT_DIR = OUTPUT_DIR / "snapshots"
