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

Requirements: Python 3.10+, [ffmpeg](https://ffmpeg.org) (decoding, preprocessing), [FluidSynth](https://www.fluidsynth.org) (audio rendering) and clang (builds the native frequency analyser on first use; macOS: `xcode-select --install`).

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

Optional, for AI noise reduction of music (`backlinegen-denoise`, MCP `denoise_music`). It runs in its own
environment because its dependency pins clash with the beat tracker's:

```bash
uv tool install "audio-separator[cpu]" --with audioread   # [gpu] instead of [cpu] with an NVIDIA GPU
```

Speech noise reduction (`--speech`, MCP `denoise_speech`) needs nothing: the DeepFilterNet program
(~28 MB) is downloaded on first use and checked against its SHA-256.

On first run the beat-tracking weights (~80 MB) and the GeneralUser GS soundfont (~31 MB)
are downloaded and cached.

## Use

```bash
backlinegen song.mp3                      # meter auto-detected (best effort)
backlinegen song.mp3 --meter 3+2          # say how the bar is grouped: 4, 3, 6/8, 3+2, 2+2+3 ...
backlinegen song.mp3 --style sparse       # basic | sparse | driving | son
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

### Noise reduction (local AI models)

```bash
backlinegen-denoise song.mp3                         # music -> song_denoised.wav + song_denoised_noise.wav
backlinegen-denoise song.mp3 --strength aggressive   # removes more hiss
backlinegen-denoise memo.m4a --speech                # spoken voice (DeepFilterNet 3)
backlinegen-denoise memo.m4a --speech --reduction-db 20   # keep a little room sound
```

- **Music**: [Mel-Band Roformer denoise](https://github.com/nomadkaraoke/python-audio-separator) models by
  aufr33 (normal / aggressive, ~0.9 GB each, downloaded once to `~/.cache/backlinegen/models`), trained on
  music, so note decays and harmonics stay. Handles hiss, hum, room and changing background noise, and
  needs no noise-only stretch. About 1.5x the audio length on an Apple M2 (GPU).
- **Speech**: [DeepFilterNet 3](https://github.com/Rikorose/DeepFilterNet), faster than real time on a
  CPU. It is trained on voice and removes instruments too, so don't use it on music.

Both keep the input's sample rate, channels, length and timing (a backing made from the original still
lines up), are cached in `denoise.json`, and also write `_noise` with what was removed, so you can hear
whether any music went with it. For steady hiss, `preprocess_audio`'s FFmpeg denoiser with a noise
sample (see `find_noise_sample`) is much faster.

### AI drum loops (local, Apple Silicon)

For drums the General MIDI kit can't play (a Persian tombak and daf, a darbuka, samba percussion),
BacklineGen can make them with [Stable Audio 3](https://github.com/Stability-AI/stable-audio-3)
Small-Music, on the Mac (MLX), and fit them to the song:

```bash
backlinegen song.mp3 --meter 3+2 --drum-loop "Persian tombak and daf"
backlinegen song.mp3 --drum-loop "Persian tombak and daf" --drum-loop-pick 2   # use loop 2 of the 4
backlinegen song.mp3 --drum-loop "Persian tombak and daf" --drum-loop-seed 10  # 4 new loops
```

1. Four 30 s percussion loops at the song's tempo, made in one Stable Audio 3 process (about 3 s each on
   an M2 after the first), kept in `<project>/loops/`. The prompt is your words plus the tempo, "solo hand
   drums" (when you name hand drums) or "solo percussion", "dry, no melody", and "6/8" when the song's
   meter has 3-beat groups (with it most loops have 8-16 beat phrases instead of a plain 4-beat pattern).
   `--drum-loop-raw` sends your prompt exactly as written.
2. Each loop's beats are found (beat_this), its pattern length, and its strong strokes (the "1" is the
   strongest low stroke: the tombak's "dum", a kick). Among the loops whose pattern repeats clearly, the
   richest is used: the longest pattern (up to 8 beats), then the most strong strokes.
3. Each bar is built from the loop group by group (3+2: a 3-beat and a 2-beat piece, each starting on a
   strong stroke), so odd meters work although the model only plays simple ones.
4. The pieces are joined and warped with a [Rubber Band](https://breakfastquay.com/rubberband/) time map,
   so every beat lands on the recording's beat; pitch is kept.

The loop replaces the MIDI drums in the audio (`_backing.wav`, `_mix.wav`, `_split.wav`,
`_loop_drums.wav`); the `.mid` keeps its drum track. Setup (its own environment) and Rubber Band:

```bash
git clone https://github.com/Stability-AI/stable-audio-3 ~/work/stable-audio-3
cd ~/work/stable-audio-3/optimized/mlx && ./install.sh -y --download sm-music   # ~1.7 GB of weights
brew install rubberband
```

Elsewhere set `BACKLINEGEN_SA3_DIR` to the `optimized/mlx` folder.

### Real-instrument samples (any part, any instrument)

Bass, keys and drums use a General MIDI soundfont. `instrument_sample` (MCP) plays a few bars of one part
with the closest MIDI sound and lets Stable Audio 3 re-play that audio as a described instrument: chords
("Hammond B3 organ with a rotary Leslie speaker", "Rhodes", "strings"), bass ("fretless bass", "upright
bass"), drums ("real jazz kit"), a melody written from the chords ("flute", "alto sax", "violin"), or the
recording itself ("my guitar as a flute"). Any instrument is accepted; the part follows from its name. How much the
model may change it ("strength"), measured on Hammond and fretless tests: 0.3 and 0.4 keep the notes and the
timing, 0.5 keeps the notes but not the timing, 0.6 and more changes the notes. Samples (MIDI version, 0.3,
0.4, each alone and mixed with the recording and the other parts, plus all in a row) go to
`<project>/samples/`; about 10 s for 8 bars on an M2. The project itself is not changed.

**Fixing chords:** open `chords.csv`, change the `chord` column (e.g. `Dm` -> `D5`, `G` -> `G7`,
`C/E`, `N` for no chord, `Dm F` for one chord per beat group) and run the same command again. Your edits are kept; only the MIDI and
audio are regenerated (a few seconds). `--reanalyze` starts over from detection.

**In a DAW:** import the `.mid` *with its tempo map*. The bar lines then sit exactly on your
recording's bars. Bar 1 of the MIDI is a short pickup (the time before the first beat), so
song bar 1 = DAW bar 2. Each chord change has a marker.

## Use with Claude Code (MCP + skill)

BacklineGen ships an MCP server and a Claude Code skill, so an agent can run the analysis, **review
it, fix it and render** in a loop: the models do the listening, the agent does the reasoning
(meter, downbeat, drift, odd bars, chord misreads), and you confirm by ear.

```bash
# 1. register the MCP server (user scope = available in every project)
claude mcp add backlinegen --scope user -- "$PWD/.venv/bin/backlinegen-mcp"
# 2. install the skill (the review guide the agent follows)
mkdir -p ~/.claude/skills && ln -s "$PWD/skills/backlinegen" ~/.claude/skills/backlinegen
```

Inside this repo, `.mcp.json` registers the server for the project automatically.
Then ask Claude Code e.g. *"make a backing track for ~/Music/song.mp3, it's in 3+2"*.

Tools:

| Group | Tools |
|---|---|
| Backing track | `analyze`, `diagnose`, `chart`, `chord_timeline`, `beats`, `set_timing` (meter, phase, chord rate, `resync`, downbeat `anchors`), `set_chords`, `render`, `project_info` |
| AI drum loops (Stable Audio 3, local) | `drum_loop` - drums of a kind from a text prompt, cut to the song's bars and warped onto its beats |
| Real-instrument samples (Stable Audio 3, local) | `instrument_sample` - a few bars of one part (chords, bass or drums) re-played as any described instrument (Hammond, Rhodes, fretless bass, jazz kit, ...), with the recording and the other parts |
| Stem separation (Demucs) | `separate_stems` (all stems or one stem + the rest; can feed a stem into a project), `set_source` |
| Audio preprocessing (FFmpeg) | `audio_info` (format, LUFS, true peak, clipping), `preprocess_audio` (trim, mono, resample, high/low-pass, denoise - fixed or learned from a noise sample of the file -, gain, loudness/peak normalise, pitch shift in cents, tempo, fades), `find_noise_sample` (quietest steady stretches as candidate noise samples, with a hiss / ringing notes / playing verdict) |
| AI noise reduction (local models) | `denoise_music` (Mel-Band Roformer, normal / aggressive; can feed the result into a project), `denoise_speech` (DeepFilterNet 3, voice only) |
| Mix export | `export_mix` - mixdown of the split file, or of any number of files (`audio=[...]`, one track each) (volume, pan, mute, solo per track, optional section) from the original audio, wav (24-bit) / flac / mp3; the player's mixer has an **Export mix** button doing the same (in the card via the host, in a browser tab via the server's local page) |
| Player card (MCP App) | `audio_player` - interactive card in hosts that support MCP Apps (waveform with bar lines and chords, play/pause, +-5 s, drag to select and loop a section, speed 25-200 % keeping pitch, two lanes for the split file with a mixer behind a Mixer button (volume, mute, solo, pan per lane; Web Audio, so speed still keeps pitch), or any number of files mixed (`audio=[file, ...]`: one lane and one audio element per file, padded to the longest, started together and kept sample-aligned), **Open in tab** to continue in a full browser tab with the same position/selection/speed - served by the MCP server on `127.0.0.1` (port 47613, or `$BACKLINEGEN_PLAYER_PORT`; a free port if taken) under an unguessable token, opened via the host's `ui/open-link`, or by the server itself as a fallback; the card asks the running server for the current URL, and players are remembered in `~/.cache/backlinegen/player/tabs/` for 30 days, so the button, audio and export keep working after the host restarts the server); other clients get a standalone HTML player file |
| Frequency analysis (native C, `clang -O3`) | `frequency_analysis` (tuning in cents, peaks with note names, band energies, centroid/rolloff/flatness, pitch classes), `pitch_classes` (notes heard per bar vs the chart chord) |
The first analysis of a song takes about a minute; if your MCP client times out, raise its tool
timeout (Claude Code: `MCP_TOOL_TIMEOUT=600000`).

### Fixing timing by hand (CLI)

```bash
backlinegen song.mp3 --diagnose                     # review report with suggested fixes
backlinegen song.mp3 --resync 33:2                  # bar 33 starts 2 beats later (bar 32 is 6 beats)
backlinegen song.mp3 --anchors 9.5,15.58,21.52      # "a bar starts here": beats between are re-counted
backlinegen song.mp3 --anchors none                 # clear anchors
```

## How it works

| Step | How | Code |
|---|---|---|
| Beats | [beat_this](https://github.com/CPJKU/beat_this) beat tracker, then a phase-locked grid at the dominant beat length: it snaps to tracked beats and ignores half-time, double-time and syncopated detections, so the grid stays continuous and follows the player | `beats.py` |
| Meter & "1" | Per-beat accents (onset strength, low end, loudness) matched against the bar grouping (strong 1, medium on group starts); auto meter = the bar length at which accents repeat most | `meter.py` |
| Chords | [lv-chordia](https://github.com/openmirlab/lv-chordia) large-vocabulary recogniser; per bar or per beat group (auto: split bars only if the song changes chords inside most bars); longest-sounding root wins. Power chords: a root the recogniser labels both major and minor, with a weak third in the audio, becomes a `5` chord | `chords.py` |
| Arrangement | Rule-based patterns derived from the grouping: group starts are strong beats, the last beat of each group carries the backbeat; keys use voice leading | `arrange.py` |
| MIDI | One MIDI beat per tracked beat; the tempo map changes every beat, so notes land at the exact recorded times | `midi.py` |
| Audio | FluidSynth + GeneralUser GS, mixed with the recording; bass/keys detuned (pitch bend) to the recording's measured tuning | `render.py` |
| Diagnosis | Grid confidence per section, downbeat evidence, home-chord landing positions (shift vs drift), chord decisions, suggested fixes | `diagnose.py` |
| Preprocessing | FFmpeg filter chain in one pass; two-pass linear loudness normalisation; `afftdn` denoiser with its ~25 ms latency removed, optionally learning the noise profile from a sample placed in front of the audio and cut off afterwards | `preprocess.py` |
| Frequency analysis | C (`native/freq.c`): radix-2 FFT, averaged Hann STFT, interpolated peaks, tuning estimate, band energy, pitch classes; built with `clang -O3`, loaded via ctypes, cached per source hash | `freq.py` |
| Instrument samples (optional) | the keys part of a section in a General MIDI source sound, re-played by Stable Audio 3 audio-to-audio at low strength (keeps notes and timing) | `instruments.py` |
| Drum loops (optional) | Stable Audio 3 Small-Music (MLX) loops; cycle and strong strokes from per-beat onset patterns and low-band energy; bars planned group by group; Rubber Band time map onto the beat grid | `loops.py` |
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
- If the player adds or drops beats, or the tracker loses the beat (syncopated or rubato playing), bars drift. `--diagnose` finds it; fix with `--resync` or `--anchors` (or let Claude Code do it via the MCP tools).
- When chords change every half bar, beat 1 vs beat 3 is a guess (it prefers the home chord on beat 1); check `chart.txt` and use `--phase` if needed.
- The arrangement is deliberately simple. Use the MIDI with your own instruments for a
  better sound.

## License

MIT. Models: beat_this (MIT), lv-chordia (MIT), Demucs (MIT, optional). Soundfont: GeneralUser GS by S. Christian
Collins (free to use, see its license).
