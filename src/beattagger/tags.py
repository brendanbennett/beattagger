"""Reading and writing the tags we care about, across mp3 / opus / ogg / flac / m4a."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mutagen
from mutagen.id3 import COMM, TBPM, TCON, TXXX
from mutagen.mp4 import MP4, MP4FreeForm

AUTO_MARK = "bpm-auto"


@dataclass
class TagInfo:
    title: str = ""
    artist: str = ""
    album: str = ""
    albumartist: str = ""
    bpm: float | None = None
    genres: list[str] = field(default_factory=list)
    comment: str = ""
    phrasing: str = ""

    @property
    def bpm_is_auto(self) -> bool:
        return AUTO_MARK in self.comment


def split_genres(values: list[str]) -> list[str]:
    out = []
    for v in values:
        for g in str(v).replace("/", ";").split(";"):
            g = g.strip()
            if g and g not in out:
                out.append(g)
    return out


def _float(v) -> float | None:
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return None


def read(path: Path) -> TagInfo:
    info = TagInfo()
    try:
        easy = mutagen.File(path, easy=True)
    except Exception:
        return info
    if easy is None or easy.tags is None:
        return info
    t = easy.tags
    first = lambda k: (t.get(k) or [""])[0]  # noqa: E731
    info.title, info.artist, info.album = first("title"), first("artist"), first("album")
    info.albumartist = first("albumartist") or info.artist
    info.bpm = _float(first("bpm"))
    info.genres = split_genres(t.get("genre") or [])

    raw = mutagen.File(path)
    suffix = path.suffix.lower()
    if suffix == ".mp3":
        info.comment = " ".join(str(f.text[0]) for k, f in raw.tags.items() if k.startswith("COMM") and f.text)
        txxx = raw.tags.get("TXXX:PHRASING")
        info.phrasing = str(txxx.text[0]) if txxx else ""
    elif suffix == ".m4a":
        info.comment = " ".join(raw.tags.get("\xa9cmt", []))
        ff = raw.tags.get("----:com.apple.iTunes:PHRASING")
        info.phrasing = bytes(ff[0]).decode() if ff else ""
    else:
        info.comment = " ".join(raw.tags.get("comment", []))
        info.phrasing = (raw.tags.get("phrasing") or [""])[0]
    return info


def write(path: Path, *, bpm: float | None = None, genres: list[str] | None = None,
          phrasing: str | None = None) -> None:
    """Write any of bpm / genres / phrasing. BPM writes also add the 'bpm-auto' comment marker."""
    suffix = path.suffix.lower()
    if suffix == ".mp3":
        audio = mutagen.File(path)
        if audio.tags is None:
            audio.add_tags()
        tags = audio.tags
        if bpm is not None:
            tags["TBPM"] = TBPM(encoding=3, text=[str(round(bpm))])
            comm_key = next((k for k in tags if k.startswith("COMM")), None)
            if comm_key:
                existing = str(tags[comm_key].text[0]) if tags[comm_key].text else ""
                if AUTO_MARK not in existing:
                    tags[comm_key].text = [(existing + " " + AUTO_MARK).strip()]
            else:
                tags["COMM::eng"] = COMM(encoding=3, lang="eng", desc="", text=[AUTO_MARK])
        if genres is not None:
            tags["TCON"] = TCON(encoding=3, text=["; ".join(genres)])
        if phrasing is not None:
            tags["TXXX:PHRASING"] = TXXX(encoding=3, desc="PHRASING", text=[phrasing])
        audio.save()
    elif suffix == ".m4a":
        audio = MP4(path)
        if bpm is not None:
            audio["tmpo"] = [round(bpm)]
            existing = (audio.get("\xa9cmt") or [""])[0]
            if AUTO_MARK not in existing:
                audio["\xa9cmt"] = [(existing + " " + AUTO_MARK).strip()]
        if genres is not None:
            audio["\xa9gen"] = ["; ".join(genres)]
        if phrasing is not None:
            audio["----:com.apple.iTunes:PHRASING"] = [MP4FreeForm(phrasing.encode())]
        audio.save()
    else:  # Vorbis-comment formats: opus, ogg, flac
        audio = mutagen.File(path)
        if audio.tags is None:
            audio.add_tags()
        if bpm is not None:
            audio["bpm"] = [str(round(bpm))]
            existing = (audio.get("comment") or [""])[0]
            if AUTO_MARK not in existing:
                audio["comment"] = [(existing + " " + AUTO_MARK).strip()]
        if genres is not None:
            audio["genre"] = ["; ".join(genres)]
        if phrasing is not None:
            audio["phrasing"] = [phrasing]
        audio.save()
