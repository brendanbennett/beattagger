# beattagger

Tempo, genre and salsa-phrasing analysis for a music library, as a CLI plus a watcher service.

```
analyze (GPU, cached)  ->  report / scan / listen  ->  label what you hear  ->  tune / train  ->  tag
```

* **analyze**: Demucs stems -> All-In-One (beats, downbeats, sections, embeddings) -> frame-level stem
  features, plus [Beat This!](https://github.com/CPJKU/beat_this) beats/downbeats on the full mix. Results are cached in `BEATTAGGER_HOME`, keyed by a hash of the audio data alone, so tag edits
  and moves don't invalidate them. **Never touches your files.**
* Everything after that is pure numpy, runs in milliseconds, and works on the host:
  * **Beat re-tracking.** allin1 often tracks fast salsa at half or quarter speed and switches octave
    mid-song. The grid is re-tracked at one consistent tempo octave (`report` shows `re-tracked x2`).
  * **Bar tracking that allows irregular bars** (2, 3, 5 or 6 beats). allin1's own tracker can't
    represent them.
  * **Learned 8-count model** (once trained with `train-phrase`). A small dilated-conv network reads per-beat
    features: bass and piano constant-Q chroma for each half beat (so the tumbao's anticipated roots show),
    per-stem onsets and loudness, and both beat models' activations. It predicts the count 1-8 of every beat. A
    Viterbi decoder then keeps the counts advancing and charges for shifts. See `src/beattagger/phrase_net.py`.
  * **Hand-tuned phrasing model** (the fallback). Each bar is labelled "1" (counts 1-4) or "5" (counts 5-8). A
    shift is wherever the 8-count restarts unexpectedly. Cues: section boundaries, novelty, tonic chord, vocal
    entries, and 2-bar pattern consistency. See `src/beattagger/phrasing.py`.
* **tag** writes only when you ask it to. `--dry-run` shows what would change.

## Commands

| command | what it does |
|---|---|
| `analyze PATHS` | GPU analysis into the cache (Docker). `-f` re-analyses. Cached tracks from before Beat This! was added only get that pass; `--cached` does it for every cached track. |
| `report TRACK` | tempo, irregular bars, phrase shifts, bar-by-bar 1/5 grid. `--cues` shows cue scores, `--json` gives JSON. |
| `listen TRACK` | plays the track with a click track (ffplay). High click = 1, mid = 5, tick = beat, low thud = irregular bar, long ping = shift. `-s 1:30 -d 30`, `--mode bars` for raw allin1 downbeats, `--right` puts clicks in one ear, `-o file.wav` writes a file, `--marked` plays your hand marks. |
| `mark [TRACK]` | opens the web app's marking page on the host (or use the Docker service's `/mark`) for hand-marking beats and 8-counts. It starts from the model's grid: tap `1`/`5` on the real 1s while it plays, drag/nudge/double/halve beats, press `V` for "reviewed up to here", `U` … `U` around free-tempo stretches (left out of scoring), then Ctrl+S. Marks feed `eval` (beat F-measure, 1/5 and count accuracy) and `tune`. They will also be the training data for fine-tuning. |
| `label TRACK` | record what you heard: `--one 0:04.3` (where a real 1 is), `--shift 2:13`, `--no-shifts`, `--correct` (the prediction is right), `--bpm 190` (fix tempo octave), `--downbeat-offset 1`. |
| `features [TRACK]` | recompute the stem features (bass/piano chroma, onsets, loudness) without re-running allin1. `--labelled` does every marked track, and `--stale` does every track with old features. Uses cached stems, or runs Demucs (GPU) and caches them (about 10 MB per track). |
| `train-phrase` | train the learned 8-count model on your marked tracks and save it to `models/phrase_net.npz`. First it runs leave-one-track-out cross-validation against the cue model on both beat models (`--no-cv` skips it). `--curve` plots held-out accuracy against the number of training tracks. Needs torch: run it in Docker (GPU), or with `uv run --extra nn`. |
| `finetune-beats` | fine-tune Beat This! on your marked beats, with your 1s and 5s as its downbeats, giving the beat model `salsa`. Cross-validation holds out whole artists and compares raw beats, 1/5 downbeats, the re-tracked grid and 8-counts with allin1 and stock Beat This!, scoring counts with a phrase model that hasn't seen the held-out tracks either. Then it trains on everything, saves `models/beat_this_salsa.ckpt` and adds the model's beats to every cached track (`--no-apply` skips that; `--apply-only` just applies). New analyses run it automatically. GPU image only (about 12 min per 2000-step model on an RTX 2070). |
| `eval` | score the phrasing model against your labels (the learned one when it's trained). |
| `tune` | random-search the hand-tuned cue model's weights/penalties on your labels, saved to `models/phrasing.json`. |
| `scan PATHS` | table over many cached tracks. `--shifts` lists only tracks with shifts or odd bars. |
| `train PATHS` | learn from existing tags: genre classifier (multi-label, cross-validated by artist) and your BPM convention (your tags are half-time). Uses only already-analysed tracks unless `--analyse` is given. |
| `tag PATHS` | write BPM (only missing or `bpm-auto` ones unless `--force-bpm`), `--genre` (only empty unless `--force-genre`), `--phrasing` (a `PHRASING` tag plus comment keywords, below). `-n` is a dry run. |
| `serve` | the web app (Analyse, Tag and Mark pages, GPU job queue). `--watch` also runs the watcher; this is the Docker default. `--library DIR` sets the folders it can browse (default `$BEATTAGGER_LIBRARY`). |
| `watch` | the watcher alone: FLAC -> Opus, analyse, tag BPM, move to the output dir. |
| `info` | where things live and what's trained. |

TRACK is a file path or part of an analysed file name, e.g. `beattagger listen "linda mujer" -s 1:10`.

## Running

The Docker service is persistent: it runs the web app and the download watcher together.

```sh
docker compose up -d --build
```

Then open <http://localhost:8765>:

* **Analyse** (`/`): browse the library (`/music` and the watcher's output), tick tracks or a whole folder and
  queue them. Each file shows whether it's new, analysed or marked, with a link to mark it. Jobs run one at a
  time on the GPU, with progress, a log and a cancel button. Download batches from the watcher join the same
  queue. The Model panel runs `features --labelled`, `train-phrase`, `eval`, and so on.
* **Tag** (`/tag`): each analysed file's BPM tag next to the estimate, its genre, beat / 8-count certainty, regularity
  and whether it's marked. Halve or double (or type) the BPM and write it with the comment keywords (below), one
  row or a selection at a time. A BPM written here drops the `bpm-auto` marker, so `tag` and the watcher leave it alone.
  Needs the library mounted writable (the default; `LIBRARY_READONLY=true` makes it read-only).
* **Mark** (`/mark`): the beat-marking page (see `mark` above). Its Tags strip shows the track's Tag page row,
  updated as you edit, before saving: the marks decide the shift keyword, and once they're reviewed to the end the
  track counts as checked (sure keywords, tempo and BPM estimate from your beats). Click a score to jump to its
  weakest spot. Write tags from there too ("Save & write" saves the marks first).

GUI jobs run the CLI commands listed above, so anything you can queue there also works from a shell:

```sh
docker compose exec beattagger beattagger analyze "/music/collections/Salsa - Playlist/01 - Celia Cruz - Quimbara (Remastered 2024).mp3"
```

`LIBRARY_DIR` (`.env`) is mounted read-only at `/music`. It must be a mount the Docker daemon can see
(the NFS mount `/mnt/music/...`, not the sshfs one). The page is published on `127.0.0.1:8765`. Set `BIND`/`PORT`
in `.env` to change that, for example `BIND=0.0.0.0` to reach it from another machine (it has no login).

Everything else also runs on the host, sharing `BEATTAGGER_HOME`:

```sh
uv tool install --editable .        # light deps only: numpy, mutagen, typer, rich
beattagger report quimbara
beattagger listen quimbara -s 2:15 -d 40
```

`BEATTAGGER_HOME/path_map.json` maps container paths to host paths: `{"/music": "/mnt/music/navidrome"}`.

## Settings (env)

* `BEATTAGGER_HOME`: cache/labels/models (default `~/.local/share/beattagger`; `/data/beattagger` in Docker).
  `labels/` holds your annotations, so keep it.
* `BEATTAGGER_BEAT_MODEL`: `salsa` (default: Beat This! fine-tuned on your marks by `finetune-beats`;
  tracks without its results fall back to `beatthis`), `beatthis` or `allin1`: which model's beats, downbeats and activations drive the beat grid, bars, phrasing and the marking page. allin1 still supplies sections and embeddings either
  way. Override per command with `beattagger --beat-model beatthis eval`.
* Phrasing method (`models/phrasing.json`, `"method"`): `auto` (default) uses the learned model when
  `models/phrase_net.npz` exists and the track has new features (`features_version` 2), and the cue model
  otherwise. `cues` and `net` force one of them.
* `BEATTAGGER_BPM_MODE`: `auto` (default) follows the convention learned by `train`: a factor on the beat-grid tempo,
  per genre (x0.5 for half-time salsa); until then it writes the grid tempo as it is. Other values: `beat` (quarter
  notes) and `half`.
* Watcher: `TAG_GENRE`, `TAG_PHRASING` (default false), `OPUS_BITRATE`, `STABLE_SECS`.

### Comment keywords (for smart playlists)

`tag --phrasing` (and the watcher with `TAG_PHRASING=true`) adds these words to the comment tag, next to
`bpm-auto`, so players that filter on "comment contains" (e.g. Symfonium) can use them. Re-tagging replaces only
these words; anything else in the comment is kept. Thresholds are in `certainty.py`.

| keyword | meaning |
|---|---|
| `phr-steady` / `phr-shifts` | the 8-count never / sometimes resets (the `PHRASING` tag has the times) |
| `cnt-sure` / `cnt-unsure` | 8-count certainty >= / < 0.90 |
| `beat-sure` / `beat-unsure` | beat certainty >= / < 0.95 |
| `tempo-steady` / `tempo-change` | largest sustained tempo change < / >= 25% (a doubled/halved grid section, or a real time change) |

A score that can't be computed (e.g. no trained 8-count model) gets no keyword.
