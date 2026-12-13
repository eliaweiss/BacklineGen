# BacklineGen

Turn a **solo guitar or piano recording** into a **MIDI backing track** — bass, keys and drums —
that follows the recording's **own tempo, bars and chords**, and mix it back with the recording.

- **No metronome needed.** The backing follows a free, drifting tempo beat by beat.
- **Any meter.** 4/4, 3/4, 6/8, and odd meters like 3+2, 2+2+3.
- **Correct chords by construction.** The chords are detected once into an editable chart;
  the backing is written from that chart, so it never "guesses" harmony while playing.
- **Runs locally, no LLM, no API keys.** Two small open models (beat tracking, chord
  recognition) plus plain code. Everything is MIT-licensed.

```bash
backlinegen "my song.mp3" --meter 4
```

```
my_song_backline/
  my_song_backing.mid      # 3 tracks (Bass, Keys, Drums) + tempo map + chord markers
  my_song_backing.wav      # rendered backing
  my_song_mix.wav          # your recording + backing
  my_song_split.wav        # left: your recording, right: backing (for checking timing)
  chords.csv               # one chord per bar - edit it and re-run
  chart.txt                # readable chord chart
  bars.txt                 # bar labels for Audacity / DAW markers
  analysis.json            # cached beats + chord detection
```

## Install

Requirements: Python 3.10+, [ffmpeg](https://ffmpeg.org) and [FluidSynth](https://www.fluidsynth.org) (for audio rendering).

```bash
# macOS
brew install ffmpeg fluid-synth
# Debian/Ubuntu
sudo apt install ffmpeg fluidsynth

git clone https://github.com/<you>/BacklineGen.git
cd BacklineGen
uv venv && uv pip install -e .        # or: python -m venv .venv && .venv/bin/pip install -e .
```

Optional, for stem separation (`backlinegen-stems`, `--isolate`):

```bash
uv pip install -e ".[stems]"          # adds Demucs; YouTube URLs also need yt-dlp (brew install yt-dlp)
```

On first run the beat-tracking weights (~80 MB) and the GeneralUser GS soundfont (~31 MB)
are downloaded and cached.

## Use

```bash
backlinegen song.mp3                      # meter auto-detected (best effort)
backlinegen song.mp3 --meter 3+2          # say how the bar is grouped: 4, 3, 6/8, 3+2, 2+2+3 ...
backlinegen song.mp3 --style sparse       # basic | sparse | driving
backlinegen song.mp3 --keys-program 4     # GM program for keys (4 = electric piano)
backlinegen song.mp3 --stems              # also bass / keys / drums as separate files
backlinegen song.mp3 --no-render          # MIDI only (use your own instruments in a DAW)
backlinegen song.mp3 --chord-rate group   # one chord per beat group (auto/bar/group)
backlinegen song.mp3 --phase 2            # beat index (0-based) of the first "1" if detection is off
backlinegen band.mp3 --isolate guitar     # full-band song: separate the guitar first, back it up
backlinegen "https://youtu.be/..."        # any yt-dlp URL works as input
```

### Stem separation

`backlinegen-stems` splits a song into stems with [Demucs](https://github.com/adefossez/demucs)
(drums, bass, vocals, guitar, piano, other):

```bash
backlinegen-stems song.mp3                        # 6 stems -> song_stems/*.wav (htdemucs_6s)
backlinegen-stems "https://youtu.be/..."          # download with yt-dlp, then separate
backlinegen-stems song.mp3 --two-stems guitar     # guitar.wav + no_guitar.wav (the song without it)
backlinegen-stems song.mp3 -m htdemucs_ft -f mp3  # 4 stems, best quality (~4x slower), as mp3
```

All stems share one gain, so they still add up to the song. Results are cached in `stems.json`;
re-running with the same input and settings is instant. A 3-minute song takes about 2 minutes on
a laptop CPU (`--device mps` / `cuda` if your torch build supports it).

`backlinegen --isolate guitar` does the same as `--two-stems guitar` into `<out>/stems/`, then uses
the isolated guitar as the recording for detection and for the mix. `no_guitar.wav` is there too
if you want to play along with the original band.

**Fixing chords:** open `chords.csv`, change the `chord` column (e.g. `Dm` -> `D5`, `G` -> `G7`,
`C/E`, `N` for no chord, `Dm F` for one chord per beat group) and run the same command again. Your edits are kept; only the MIDI and
audio are regenerated (a few seconds). `--reanalyze` starts over from detection.

**In a DAW:** import the `.mid` *with its tempo map*. The bar lines then sit exactly on your
recording's bars. Bar 1 of the MIDI is a short pickup (the time before the first beat), so
song bar 1 = DAW bar 2. Each chord change has a marker.

## How it works

| Step | How | Code |
|---|---|---|
| Beats | [beat_this](https://github.com/CPJKU/beat_this) beat tracker, then a phase-locked grid at the dominant beat length: it snaps to tracked beats and ignores half-time, double-time and syncopated detections, so the grid stays continuous and follows the player | `beats.py` |
| Meter & "1" | Per-beat accents (onset strength, low end, loudness) matched against the bar grouping (strong 1, medium on group starts); auto meter = the bar length at which accents repeat most | `meter.py` |
| Chords | [lv-chordia](https://github.com/openmirlab/lv-chordia) large-vocabulary recogniser; per bar or per beat group (auto: split bars only if the song changes chords inside most bars); longest-sounding root wins. Power chords: a root the recogniser labels both major and minor, with a weak third in the audio, becomes a `5` chord | `chords.py` |
| Arrangement | Rule-based patterns derived from the grouping: group starts are strong beats, the last beat of each group carries the backbeat; keys use voice leading | `arrange.py` |
| MIDI | One MIDI beat per tracked beat; the tempo map changes every beat, so notes land at the exact recorded times | `midi.py` |
| Audio | FluidSynth + GeneralUser GS, mixed with the recording | `render.py` |
| Stems (optional) | [Demucs](https://github.com/adefossez/demucs) htdemucs_6s / htdemucs_ft source separation | `separate.py` |

**Why no LLM / AI audio model?** We tested audio LLMs and an audio-to-audio accompaniment model
(Magenta RealTime 3) on this task. Audio LLMs were unreliable at naming chords, and the
accompaniment model locked to the groove but improvised its own harmony. Dedicated beat and
chord recognisers plus explicit MIDI were far more reliable, and they run on a laptop.

## Limits

- Best on recordings with a clear pulse. Rubato passages without a beat will confuse the grid.
- Auto meter detection is best effort; for 3+2 vs 2+3 the "1" can be ambiguous — pass `--meter`
  and, if needed, `--phase`.
- At most one chord per beat group (e.g. per half bar in 4/4). Faster changes are reduced to the longest chord.
- One bar position for the whole song. If the player adds or drops beats (or the song has an odd bar), bars after that point are offset; fix with `--phase` for the main part. Section-wise re-sync is planned.
- When chords change every half bar, beat 1 vs beat 3 is a guess (it prefers the home chord on beat 1); check `chart.txt` and use `--phase` if needed.
- The arrangement is deliberately simple. Use the MIDI with your own instruments for a
  better sound.

## License

MIT. Models: beat_this (MIT), lv-chordia (MIT), Demucs (MIT, optional). Soundfont: GeneralUser GS by S. Christian
Collins (free to use, see its license).
