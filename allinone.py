import argparse
import numpy as np
from pathlib import Path

from mutagen.mp3 import MP3
from mutagen.id3 import TBPM, COMM
from mutagen.oggopus import OggOpus
from mutagen.mp4 import MP4
import allin1

AUDIO_FORMATS = [".mp3", ".opus", ".m4a"]

def get_tagged_bpm(file: Path):
    suffix = file.suffix.lower()
    try:
        if suffix == ".mp3":
            tags = MP3(file).tags
            if tags and "TBPM" in tags:
                return float(tags["TBPM"].text[0])
        elif suffix == ".opus":
            tags = OggOpus(file)
            for key in ("bpm", "tempo"):
                if key in tags:
                    return float(tags[key][0])
        elif suffix == ".m4a":
            tags = MP4(file)
            if "tmpo" in tags and tags["tmpo"]:
                return float(tags["tmpo"][0])
    except Exception:
        pass
    return None

def update_tags(file: Path, bpm: float):
    suffix = file.suffix.lower()
    bpm_int = round(bpm)
    try:
        if suffix == ".mp3":
            audio = MP3(file)
            if audio.tags is None:
                audio.add_tags()
            audio.tags["TBPM"] = TBPM(encoding=3, text=[str(bpm_int)])
            comm_key = next((k for k in audio.tags if k.startswith("COMM")), None)
            if comm_key:
                existing = audio.tags[comm_key].text[0]
                if "bpm-auto" not in existing:
                    audio.tags[comm_key].text[0] = (existing + " bpm-auto").strip()
            else:
                audio.tags["COMM::eng"] = COMM(encoding=3, lang="eng", desc="", text=["bpm-auto"])
            audio.save()
        elif suffix == ".opus":
            audio = OggOpus(file)
            audio["bpm"] = [str(bpm_int)]
            existing = audio.get("comment", [""])[0]
            if "bpm-auto" not in existing:
                audio["comment"] = [(existing + " bpm-auto").strip()]
            audio.save()
        elif suffix == ".m4a":
            audio = MP4(file)
            audio["tmpo"] = [bpm_int]
            existing = audio.get("\xa9cmt", [""])[0]
            if "bpm-auto" not in existing:
                audio["\xa9cmt"] = [(existing + " bpm-auto").strip()]
            audio.save()
    except Exception as e:
        print(f"  Error updating tags for {file.name}: {e}")

def get_tempo(beats):
    times = beats[:, 0]
    avg_delta = np.mean(np.diff(times))

    return 60/avg_delta

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dir", type=Path)
    parser.add_argument("--all", action="store_true", dest="analyze_all",
                        help="Analyse all tracks, not just those missing a BPM tag")
    args = parser.parse_args()
    dir = args.dir

    results = {}
    files_to_analyze = []
    for file in sorted(dir.iterdir()):
        if file.suffix.lower() not in AUDIO_FORMATS:
            continue
        print(f"Found {file.name}")

        tagged_bpm = get_tagged_bpm(file)
        if tagged_bpm is not None:
            print(f"  Tagged BPM: {tagged_bpm:.1f}")
        else:
            print("  Tagged BPM: none")

        results[file.name] = {"tagged_bpm": tagged_bpm, "detected_bpm": None}
        if args.analyze_all or tagged_bpm is None:
            files_to_analyze.append(file)

    if not results:
        raise FileNotFoundError(f"No valid audio files found in {dir}!")

    if not files_to_analyze:
        print("All tracks already have a BPM tag. Use --all to analyse anyway.")
    else:
        analysis_result = allin1.analyze(files_to_analyze)
        for res in analysis_result:
            results[res.path.name]["detected_bpm"] = res.bpm
            if results[res.path.name]["tagged_bpm"] is None:
                update_tags(res.path, res.bpm)
                print(f"  Updated tags for {res.path.name} with BPM {round(res.bpm)}")

    for name in sorted(results.keys()):
        result = results[name]
        print(name)
        print(f"  tagged: {result['tagged_bpm']}")
        print(f"  detected: {result['detected_bpm']}")
