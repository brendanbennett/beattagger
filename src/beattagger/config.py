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

# Which model's beats, downbeats and activations drive the beat grid, bars and phrasing:
#   "allin1"    All-In-One (trained on pop; also provides sections and embeddings, which are always used)
#   "beatthis"  Beat This! (CPJKU, 2024), run on the full mix alongside allin1
#   "salsa"     Beat This! fine-tuned on your hand marks (`beattagger finetune-beats`), downbeats = the 1s and 5s
# All are stored at analysis time, so switching needs no re-analysis.
BEAT_MODELS = ("allin1", "beatthis", "salsa")
# Prefix of each model's stored results: meta "<p>beats"/"<p>downbeats", arrays "<p>beat"/"<p>downbeat"
# (allin1's are meta "beats"/"downbeats" and arrays "act_beat"/"act_downbeat").
MODEL_PREFIX = {"beatthis": "bt_", "salsa": "bs_"}
# Default: the fine-tuned model. A track without its results (not analysed since it was trained) falls back to
# Beat This!, then allin1.
BEAT_MODEL = os.environ.get("BEATTAGGER_BEAT_MODEL", "salsa")
FALLBACK = {"salsa": "beatthis", "beatthis": None}


def home() -> Path:
    HOME.mkdir(parents=True, exist_ok=True)
    return HOME
