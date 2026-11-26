"""Settings, all overridable with environment variables."""
from __future__ import annotations

import os
from pathlib import Path


def _env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


# Where analyses, labels and trained models live. Not a disposable cache: labels/ holds your annotations.
HOME = _env_path("BEATTAGGER_HOME", "~/.local/share/beattagger")

# BPM convention used when writing tags:
#   "beat"  quarter-note beats per minute (what the model measures, e.g. salsa ~180-200)
#   "half"  half-time / cut-time (salsa ~90-100, cha cha ~60-65)
#   "auto"  learned from your existing tags by `beattagger train` (falls back to "beat")
BPM_MODE = os.environ.get("BEATTAGGER_BPM_MODE", "auto")


def home() -> Path:
    HOME.mkdir(parents=True, exist_ok=True)
    return HOME
