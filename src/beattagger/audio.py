"""ffmpeg helpers: tag-independent audio hashing, decoding and encoding."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

SR = 44100


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found on PATH")
    return exe


def audio_hash(path: Path) -> str:
    """Hash of the encoded audio packets only, so it survives tag edits. Fast: no decoding."""
    out = subprocess.run(
        [_ffmpeg(), "-v", "error", "-i", str(path), "-map", "0:a:0", "-c", "copy",
         "-f", "hash", "-hash", "sha256", "-"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return out.split("=", 1)[1][:32]


def decode(path: Path, sr: int = SR, start: float = 0.0, duration: float | None = None) -> np.ndarray:
    """Decode to float32 stereo, shape (n, 2)."""
    cmd = [_ffmpeg(), "-v", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-map", "0:a:0", "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)


def encode(samples: np.ndarray, out: Path, sr: int = SR) -> None:
    """Encode float32 stereo samples to any format ffmpeg infers from the extension."""
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [_ffmpeg(), "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "-"]
    if out.suffix.lower() == ".opus":
        cmd += ["-c:a", "libopus", "-b:a", "160k"]
    cmd.append(str(out))
    subprocess.run(cmd, input=np.ascontiguousarray(samples, dtype=np.float32).tobytes(), check=True)


def duration(path: Path) -> float:
    exe = shutil.which("ffprobe")
    out = subprocess.run(
        [exe or "ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return float(out)
