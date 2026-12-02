"""Reading and writing the tags we care about, across mp3 / opus / ogg / flac / m4a."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mutagen
from mutagen.id3 import COMM, TBPM, TCON, TXXX
from mutagen.mp4 import MP4, MP4FreeForm

AUTO_MARK = "bpm-auto"

# Words written into the comment for smart playlists (e.g. Symfonium "comment contains phr-steady").
# Only these are ever removed from a comment; anything else you typed there is kept.
KEYWORDS = {
    "phr-steady", "phr-shifts",          # the 8-count never / sometimes resets (PHRASING tag has the times)
    "cnt-sure", "cnt-unsure",            # 8-count certainty >= / < certainty.COUNT_SURE
    "beat-sure", "beat-unsure",          # beat certainty >= / < certainty.BEAT_SURE
    "tempo-steady", "tempo-change",      # largest sustained tempo change < / >= certainty.TEMPO_CHANGE
}


def edit_comment(existing: str, add: list[str] = (), remove=()) -> str:
    """Drop the words in `remove`, then append those in `add` not already present; other text is untouched."""
    words = existing.split()
    new = [w for w in dict.fromkeys(add) if w not in words or w in remove]
    if not any(w in remove for w in words):  # only appending: keep the original spacing / line breaks
        return " ".join([existing.strip()] + new).strip() if new else existing
    return " ".join([w for w in words if w not in remove] + new)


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

    @property
    def keywords(self) -> list[str]:
        return [w for w in self.comment.split() if w in KEYWORDS]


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
          phrasing: str | None = None, keywords: list[str] | None = None, auto: bool = True) -> None:
    """Write any of bpm / genres / phrasing / comment keywords. BPM writes also add the 'bpm-auto' comment marker,
    unless `auto` is False (a BPM someone chose): then the marker is removed, so `tag` won't overwrite it later.
    `keywords` replaces whichever KEYWORDS the comment already has."""
    suffix = path.suffix.lower()
    add = ([AUTO_MARK] if bpm is not None and auto else []) + (keywords or [])
    remove = set(KEYWORDS if keywords is not None else ()) | ({AUTO_MARK} if bpm is not None and not auto else set())
    edit = add or remove
    if suffix == ".mp3":
        audio = mutagen.File(path)
        if audio.tags is None:
            audio.add_tags()
        tags = audio.tags
        if bpm is not None:
            tags["TBPM"] = TBPM(encoding=3, text=[str(round(bpm))])
        if edit:
            # Files can carry several COMM frames (e.g. an extra "ID3v1 Comment"). Strip old keywords from all of
            # them, and add to the main one (empty description, which is what players show as the comment).
            comms = sorted(k for k in tags if k.startswith("COMM"))
            main = next((k for k in comms if not tags[k].desc), comms[0] if comms else None)
            for k in comms:
                existing = str(tags[k].text[0]) if tags[k].text else ""
                tags[k].text = [edit_comment(existing, add if k == main else (), remove)]
            if main is None and add:
                tags["COMM::eng"] = COMM(encoding=3, lang="eng", desc="", text=[edit_comment("", add)])
        if genres is not None:
            tags["TCON"] = TCON(encoding=3, text=["; ".join(genres)])
        if phrasing is not None:
            tags["TXXX:PHRASING"] = TXXX(encoding=3, desc="PHRASING", text=[phrasing])
        audio.save()
    elif suffix == ".m4a":
        audio = MP4(path)
        if bpm is not None:
            audio["tmpo"] = [round(bpm)]
        if edit:
            audio["\xa9cmt"] = [edit_comment((audio.get("\xa9cmt") or [""])[0], add, remove)]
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
        if edit:
            audio["comment"] = [edit_comment((audio.get("comment") or [""])[0], add, remove)]
        if genres is not None:
            audio["genre"] = ["; ".join(genres)]
        if phrasing is not None:
            audio["phrasing"] = [phrasing]
        audio.save()
