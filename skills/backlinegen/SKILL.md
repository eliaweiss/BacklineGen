---
name: backlinegen
description: Build a MIDI backing track (bass, keys, drums) that follows a solo guitar or piano recording - its free tempo, bars and chords - with the BacklineGen MCP tools, then review and fix the analysis (meter, downbeat, beat-grid drift, odd bars, chords) and render a mix. Also covers stem separation (Demucs), FFmpeg audio preprocessing, local AI noise reduction (music and speech) and native frequency analysis (tuning, notes per bar, spectrum). Use when the user asks for a backing track, backline, accompaniment or play-along for a recording, to isolate an instrument from a song, to clean up / normalise audio, to remove hiss or background noise (music or speech), or to check tuning and which notes sound.
---

# BacklineGen: backing tracks for free-tempo recordings

BacklineGen detects the beats, bars and chords of a recording, writes a MIDI backing (Bass, Keys,
Drums) on a tempo map that follows the player beat by beat, and renders a mix. The models are good
but not perfect; **your job is the review**: read the evidence, find what is wrong, fix it with the
tools, and confirm with the user. Everything runs locally (no API keys).

**You cannot hear the audio.** You reason from numbers (beats, chord timeline, diagnose report) and
music theory. The user's ears are the ground truth: ask them to listen to `*_split.wav` (left =
their recording, right = backing) at specific times, and to tell you how they count the song.

## Tools (MCP server `backlinegen`)

| Tool | Use it to |
|---|---|
| `analyze(audio, project_dir?, meter?, isolate?, reanalyze?)` | create the project, run detection (~1 min per 4-min song the first time, cached after) |
| `diagnose(project_dir)` | review report: grid confidence, downbeat evidence, home-chord landing positions, chord decisions, suggested fixes |
| `chart(project_dir, first_bar?, last_bar?)` | the chord chart, one row per bar (chord, detected label, coverage, note) |
| `chord_timeline(project_dir, start_s, end_s)` | raw chord segments with their `bar:beat` position - the main evidence for chords and bar lines |
| `beats(project_dir, start_s, end_s)` | grid beats (`+` = confirmed by the tracker), raw tracked beats, tracker downbeats |
| `set_timing(project_dir, meter?, phase?, chord_rate?, resync?, anchors?, beat_ms?)` | fix the bar layout (re-detects the chart) |
| `set_chords(project_dir, edits)` | fix chords per bar, e.g. `{"12": "Dm F", "13": "D5"}` |
| `render(project_dir, style?, keys_program?, bass_program?, ...)` | write `.mid` + `_backing.wav`, `_mix.wav`, `_split.wav` |
| `drum_loop(project_dir, prompt, variations?, seed?, pick?, gain_db?, raw_prompt?, off?)` | drums of a particular kind ("Persian tombak and daf", "samba batucada", any percussion the GM kit lacks) from a local AI model (Stable Audio 3): makes a few loops at the song's tempo, cuts the clearest one into bars that fit the meter (odd meters too) and warps it onto the recording's beats, then renders. The setting stays for later renders; `off=true` goes back to MIDI drums |
| `instrument_sample(project_dir, instrument, first_bar, last_bar, part?, strengths?, seed?)` | a short sample of one part on a real instrument - **any instrument, never refuse**: chords ("Hammond B3 organ with a Leslie", "Rhodes", "strings", "oud"), bass ("fretless bass", "upright bass"), drums ("real jazz kit"), a melody written from the chords ("flute", "sax", "violin"), or the user's recording itself ("my guitar as a flute"). Played by the local AI model at strength 0.3 and 0.4 (right notes and timing), with the recording and the other parts; nothing in the project changes |
| `project_info(project_dir)` | current settings and files |
| `audio_player(audio or project_dir, which?, start_s?, end_s?, speed?, open_in_browser?, labels?)` | show an interactive player card (waveform with bar lines and chords, play/pause, +-5 s, drag-to-select loop, speed 25-200 % keeping pitch, **Open in tab** button that continues in a full browser tab); `which` = mix, split (two lanes: recording / backing, with a **mixer** behind the Mixer button: volume, mute, solo, pan per lane), backing, source, bass, keys, drums. **Mix any number of files**: `audio=[file, file, ...]` plays them together from 0 s, one lane each with the same mixer and Export mix (`labels` names the lanes; add `project_dir` to draw that project's bars and chords over them). **Preset the mixer** with `lanes` (as in `export_mix`): `{"Rhodes": {"volume": 1.5}, "Guitar": {"volume": 0.7}, "Rhodes 0.4": {"mute": true}}` - the card opens with the mixer showing these settings. The card's **Copy mix** button copies a line like `Open the audio player with these mixer settings: audio_player({...})` for the user to paste later: call `audio_player` with exactly those arguments |
| `export_mix(project_dir or audio, lanes?, start_s?, end_s?, format?, labels?)` | render a mixdown of the split file (tracks `recording`, `backing`: volume 0-1.5, pan -1..1, mute, solo), or of `audio=[file, ...]` (one track per file, named by `labels` or the file names), from the original audio to wav/flac/mp3, optionally one section (use the chart's bar times). The player card's mixer has the same export as a button |
| `separate_stems(audio, stem?, model?, project_dir?, use_stem?)` | split a full-band song with Demucs (guitar, piano, vocals, bass, drums, other); optionally make a stem the project's audio |
| `audio_info(audio)` | ffprobe + loudness: format, duration, rate, channels, LUFS, true peak, clipping risk |
| `preprocess_audio(audio, ..., project_dir?)` | one FFmpeg pass: trim, mono, resample, high/low-pass, denoise (strength `denoise_db`, or learned from a noise sample `noise_start_s`/`noise_duration_s`), gain, loudness/peak normalise, pitch shift (cents), tempo, fades |
| `find_noise_sample(audio or project_dir, min_duration_s?, count?)` | quietest steady stretches (candidate noise samples) with level, steadiness, flatness and a verdict (plain hiss vs ringing notes/hum vs playing) |
| `denoise_music(audio and/or project_dir, strength?, output?, format?)` | local AI denoiser trained on music (Mel-Band Roformer, `normal` / `aggressive`): hiss, hum, room, changing background noise; no noise sample needed; writes the clean file + `_noise` (what was removed); with `project_dir` the clean file becomes the project's audio. ~1.5x the audio length on an M2 |
| `denoise_speech(audio, reduction_db?, post_filter?, output?)` | optional: local AI denoiser for spoken voice (DeepFilterNet 3), fast; removes instruments too - never on music |
| `set_source(project_dir, audio)` | point a project at another file (stem / preprocessed); detection re-runs |
| `frequency_analysis(audio or project_dir, start_s?, end_s?)` | native C spectrum (clang -O3): tuning in cents, peaks with note names, band energies, centroid/rolloff/flatness, pitch classes (full + bass) |
| `pitch_classes(project_dir, first_bar, last_bar)` | which notes sound in each bar next to the chart chord: missing chord tones, strong non-chord notes, bass note |

If the tools are missing, the same engine is available as a CLI: `backlinegen song.mp3 --meter 3+2
--diagnose` (flags mirror the tools: `--phase`, `--resync BAR:SHIFT`, `--anchors T1,T2`,
`--chord-rate`, `--style`; chords are edited in `<project>/chords.csv`).

## Workflow

1. **Ask before analysing** (one short question, skip what the user already said): how do they
   count a bar (4, 3, 6/8, 3+2, ...)? Is it a solo recording or a full band (then use
   `isolate="guitar"` / `"piano"`)? Do they know the key or chords?
2. **Prepare the audio if needed** (skip for a clean solo recording):
   - Full band / mixed song: `separate_stems(audio, stem="guitar")` (or piano, vocals...) and analyse
     the stem - or `analyze(..., isolate="guitar")` which does both. Check the stem is not empty
     (RMS above about -45 dBFS; `frequency_analysis` on it should show clear notes).
   - `audio_info` first when the file may be problematic: clipping (true peak > 0 dBTP), very quiet
     (below -30 LUFS), noisy, or very long. Then `preprocess_audio` (e.g. `normalize="loudness"`,
     `highpass_hz=70` for rumble, `denoise=true` for hiss/hum, `start_s`/`duration_s` to work on a
     section) with `project_dir=` to use the result.
   - **Noise removal** (when the user asks to remove hiss/noise, or it is clearly audible). Decide
     in this order:
     1. `find_noise_sample(audio)`. If a candidate's verdict is "good noise sample" and the noise
        is steady (hiss, hum), use it: `preprocess_audio(audio, noise_start_s=sample_start_s,
        noise_duration_s=sample_duration_s, project_dir=...)` (times in that file's own
        timeline). The FFmpeg denoiser learns that noise and removes it from the whole file in
        seconds. `denoise_db`: default 12, 20-30 for heavy hiss; higher sounds watery.
     2. Otherwise - no noise-only stretch (common: notes ring into every pause), noise that changes
        (traffic, fans, crowd, crackle), or step 1 left too much or sounds watery - use the AI
        denoiser `denoise_music(audio, strength="normal", project_dir=...)`. It is trained on music
        and needs no sample. Never use a candidate that is not "good noise sample" as a sample: it
        would remove part of the music. `"aggressive"` for heavy hiss.
     3. `denoise_music` is slow: ~1.5x the audio length on an Apple M2 (a 4-min song ~6 min; more
        when the machine is short of memory), cached afterwards; the first use downloads ~0.9 GB.
        Files up to about a minute: just run it. Longer: tell the user the time first, or try a
        30 s section (`preprocess_audio(start_s, duration_s)` -> `denoise_music` on that file).
        Plain `preprocess_audio(denoise=true)` is the quick, gentler fallback.
     4. Let the user listen to the clean file and to the `_noise` file it writes next to it (or
        to the stretch used as a sample, with `audio_player(audio, start_s, end_s)`): notes in the
        noise mean music was removed -> less strength. If audio-separator is missing, the error
        gives the one install command; pass it on rather than running it unasked.
   - `denoise_speech` only for spoken voice (a voice memo, a spoken intro, an interview); it
     removes instruments, so never use it on the recording to back.
3. `analyze` with the meter if known (`meter="auto"` otherwise).
4. `diagnose`. Read it fully (see "Reading the report").
5. **Fix timing first**, in this order: meter -> downbeat (`phase`) -> drift (`anchors`) ->
   single slips / odd bars (`resync`). After each change run `diagnose` again. Timing changes
   re-detect the chord chart, so chord edits made before are lost.
6. **Then fix chords** with `chart` + `chord_timeline` + `pitch_classes` + music theory, using `set_chords`.
7. `render`, then `audio_player(project_dir=..., which="split")` so the user can listen right away.
   When you ask them to check something, open the card on exactly that passage: `start_s`/`end_s`
   from the chart's bar times (it loops), and `speed=0.75` for fast passages. Ask concrete questions
   ("does the kick land on your 1 in this loop? does the bass change with you at bar 38?").
   Clients that cannot show cards (e.g. a terminal) get a standalone HTML player: pass
   `open_in_browser=true` there, or give the user the path from the result. The result also has a
   local "Browser tab" URL (valid while the server runs) - the card's **Open in tab** button uses it,
   keeping position, selection and speed.
8. Iterate on their feedback. Style/instrument changes (`render(style=...)`) do not need re-analysis.
   **Drums of a kind** ("Persian drums", "a darbuka", "samba percussion", "real hand drums"): use
   `drum_loop(project_dir, prompt=...)` after the timing is right. Write the prompt as instruments
   and style ("Persian tombak and daf", "Egyptian darbuka and riq", "Brazilian samba batucada"); the
   tempo, "percussion loop" and a meter hint are added for you; don't put the meter in it (the model
   only plays simple meters; BacklineGen fits the loop to the meter). The answer lists the loops it
   made with their pattern length, strong strokes and how clearly they repeat; the richest clear one
   is used. If the user doesn't like it, offer `pick=n` (another of them, e.g. one with a longer
   pattern) or another `seed` (new loops), `gain_db` for the level. `raw_prompt=true` sends a prompt
   exactly as written (to repeat a loop the user liked: same prompt and seed). The loop replaces the
   MIDI drums in the audio only; `render` keeps it until `drum_loop(off=true)`. If it reports that
   Stable Audio 3 is missing, pass on its install commands rather than running them unasked.

### Realistic sound (only when the user asks)

First build the backing as usual: MIDI bass, keys and drums (`render`). It is correct (beats, bars,
chords) but sounds like a cheap General MIDI soundfont. When the user wants a more realistic sound,
two tools use a local AI model (Stable Audio 3) on top of that MIDI backing:

- **Drums**: `drum_loop(project_dir, prompt="Persian tombak and daf")` - see step 8. Works for the
  whole song.
- **Any part on a real instrument**: `instrument_sample(project_dir, instrument=..., first_bar, last_bar)`
  - a **short sample** (usually 8 bars, at most 120 s), so the user can hear how it would sound. Pick bars
  that show the song (the first chord loop after the intro, from `chart`; skip bars with `N`). It plays that
  part of those bars with the closest MIDI sound and lets the model re-play it in the described sound.
  Nothing in the project changes.
  - **Any instrument and any part; never refuse.** The part comes from the name, or set `part`:
    - `keys`: the chords ("Hammond B3 organ with a rotary Leslie speaker", "warm Rhodes", "strings", "oud")
    - `bass`: the bass line ("fretless bass", "upright bass", "synth bass")
    - `drums`: the drum part ("real jazz kit, brushes")
    - `melody`: a melody over the song ("flute", "alto sax", "violin", "ney"): a simple line written from
      the chords, played by the AI in that sound; another `seed` writes another line
    - `recording`: the user's own recording re-played in another sound ("my guitar as a flute")
  - Describe the instrument and its sound. The tempo is added for you.
  - `strengths` = how much the model may change the part. 0.3 and 0.4 (the default, both) keep the right
    notes and the right timing. 0.5 keeps the notes but plays its own rhythm. 0.6 and more plays other
    notes: only if the user wants a freer part. Another `seed` = another tone.
  - Play the "all in a row" file (`audio_player(audio=...)`): version 1 is the normal MIDI sound, then the
    real-instrument versions, each with the recording and the other parts. Or put the files on lanes so the
    user can mix. Ask simply which one sounds best, and pass on the answer's notes.
  - **Bass is hard to hear on a laptop**: most of it is under 100 Hz, which laptop speakers and small
    earphones don't play. Tell the user to listen with headphones or speakers, or open the player with
    the bass lane louder (`lanes`).

When you explain results, keep the language simple: short sentences, one idea each, Yes/No tables.
Many users are not native English speakers. Say what a number means in words ("0.3 = small change,
keeps your chords and timing") instead of giving scores or percentages.

Keep changes minimal and evidence-based. When evidence conflicts or is weak, ask the user instead
of guessing - one precise question ("is the chord at 0:27 Dm or F?") beats a silent wrong fix.

## Reading the report

- **Tempo / grid confidence**: share of grid beats confirmed by the beat tracker. Below 50% in a
  section means the grid was extrapolated there and may gain or lose beats (common with syncopated
  playing, rubato, or a solo instrument that does not mark the beat).
- **Meter (auto scores)**: how strongly accents repeat every 3, 4, 5, ... beats. Close scores =
  uncertain; ask the user.
- **Downbeat**: which evidence placed bar 1 (accents, chord changes, tracker downbeats). In 4/4
  with chords changing every half bar, beat 1 vs beat 3 is often a coin flip.
- **Home chord arrivals** (`time/bar/offset`): where the music returns to the home chord, in
  beats from the bar line. In a loop-based song these should be steady (usually `+0`).
  - steady `0` -> bars are aligned.
  - `SHIFT` = a steady offset by whole beats from some point -> beats were gained/lost (or the
    song has an odd bar) -> `resync`.
  - `DRIFT` = the offset slides gradually -> the grid tempo was wrong (tracker lost the beat) ->
    downbeat `anchors`.
  - `Note ... beat-group start` = the home chord lands on another group start (e.g. beat 3 in 4/4,
    beat 4 in 3+2) without accent support: usually the song's harmonic rhythm or anticipation -
    leave it.
- **Sections table**: `change-offset` / `accent-offset` = how many beats later the bars would fit
  the chord changes / accents in that section. Only trust a non-zero offset when both agree.
- **Chord findings**: power chords (root heard both major and minor with a weak third -> `5`
  chord), rare labels replaced, low-coverage bars (mixed or passing chords), `N` bars.
- **Suggested fixes** are hypotheses. Verify each with `chord_timeline` / `beats` before applying.

## Problems and fixes

| Symptom | Check | Fix |
|---|---|---|
| Chart pattern has the wrong period (e.g. a 4-chord loop shows up as 3+2 bars, or repeats every 5 beats) | ask how the user counts; meter auto scores | `set_timing(meter="4")` (or `"3+2"`, `"6/8"`...) |
| The progression starts mid-bar everywhere (e.g. `A Dm / Dm G` instead of `Dm F / Gm A`); home chord sits on beat 3 | `chord_timeline`: does the home chord start at `:3.0`? | `set_timing(phase=...)` (grid beat index of bar 1; `phase=-1` = detect again) |
| `DRIFT`; low grid confidence; chart pattern changes shape mid-song | `beats` in that span: few `+`; `chord_timeline`: chord lengths stretch | `set_timing(anchors=[...])` - downbeat times, e.g. the home-chord arrivals the report suggests, plus one stable arrival on each side. Snapped to real beats; beats in between are re-counted. Anchors from both drift spans can be combined in one list. |
| `SHIFT` from one point on; an 8-beat loop measures 10 once | `chord_timeline` around that point: one chord 2 beats longer | `set_timing(resync={"33": 2})` = bar 33 starts 2 beats later (bar 32 becomes 6 beats). Negative = earlier. Real odd bars (2/4 bar, a held chord) are fixed the same way. Not used while anchors are set. |
| Beats tracked at half or double speed (e.g. 70 BPM for a 140 BPM song) | `beats`: tracked beats every other grid beat or vice versa | `set_timing(beat_ms=...)` with the true beat length, or `meter` with twice/half the beats |
| Two chords per bar shown as one (or noise split into two) | `chord_timeline`: chords last half a bar consistently? | `set_timing(chord_rate="group")` / `"bar"` |
| Wrong chord | see "Chord review" | `set_chords({...})` |

### Chord review

The recogniser is an audio model; it confuses chords that share notes and it hears only what is
played. `pitch_classes` gives you independent evidence per bar (notes heard, bass note, missing
chord tones, strong non-chord notes - from a native spectrum, tuning-corrected). Use it together
with repetition and theory:
- **F vs Dm**: both have F and A; F has C, Dm has D. **C vs Am**: C has G, Am has A. **G vs Em**:
  G has D, Em has E. The bass note usually decides.
- **Power chord vs triad**: `missing chord tones` lists the third if it is not played; a `5`
  chord shows root + fifth only.
- A strong non-chord note across a whole bar suggests a different chord, a 7th/sus chord, or a
  slash chord; one in a single bar is usually a melody or passing note - leave it.
- **Repetition**: songs repeat progressions. If 7 of 8 passes read `Dm F Gm A` and one reads
  `Dm Dm Gm A`, the odd one is almost surely a misread. Compare repeated sections bar by bar.
- **Shared-note confusions**: relative major/minor and third-related chords: F <-> Dm, C <-> Am,
  G <-> Em, Bb <-> Gm, A <-> F#m; also a chord vs its sus/7 version. A chord that lasts twice as
  long as the others in a steady loop often hides two chords (e.g. "Dm" for 4 beats = Dm + F).
- **Power chords** (`D5`): no third played. Keep `5` unless the user says the chord is major/minor;
  it sounds right with either third avoided.
- **Key**: the home chord (from the report) and the chord set tell the key; chords far outside it
  are suspicious (but modal/folk music borrows a lot - ask before "fixing" them).
- **Coverage < 0.55** = mixed bar: check `chord_timeline`; maybe two chords (`"Dm F"`) or a
  passing chord (keep the main one).
- **Anticipations** (chords changing half a beat before the bar line, common in Latin, folk and
  pop): not an error; bar-level chords are right.
- `N` bars at the start are usually a count-in or intro; keep `N` (the drums tick) unless the user
  wants the backing to start immediately.
- When the user tells you the progression, trust it over the detector and apply it with `set_chords`
  (all affected bars at once).

### Tuning and sound

- `frequency_analysis(project_dir=...)` reports the recording's tuning. `render` detunes the backing
  to match it automatically (pitch bend on bass/keys, shown as "backing tuned +x cents"); pass
  `tuning_cents=0` for A440. If an instrument is badly out of tune (more than ~25 cents) chord
  recognition can suffer: consider `preprocess_audio(pitch_cents=-tuning, project_dir=...)` and tell
  the user the mix will then use the pitch-corrected recording.
- Band energies / centroid tell you how bright or muddy a recording is (e.g. little energy above
  2 kHz = dull, large sub/bass = rumble -> `highpass_hz`).
- Preprocessing that changes timing (`start_s` trim, `tempo`) makes the backing follow the processed
  file, not the original - say so when you do it.

## Worked examples

**Solo guitar, 3+2 at ~165 BPM (Am / D5 / C / D5).** User says "it's 3+2". `analyze(meter="3+2")`.
Report: no fixes suggested; notes say the home chord Am sometimes arrives on beat 4 (start of the
"2" group) -> anticipation, leave it. Power chord D5 decided because the recogniser heard D 80% / Dm
20% with a weak third. Render; done.

**Son guitar stem in 4/4, syncopated (Dm F Gm A, two beats each).** Report: grid confidence 25-44%
in the intro and near the end, `DRIFT` 15-98 s and 179-250 s with suggested anchors at the Dm
arrivals. Apply all suggested anchors in one `set_timing(anchors=[...])`; diagnose again -> drift
and shift findings gone, chart reads `Dm | G5 A` consistently. The detector merged F into Dm (4-beat
Dm in a 2-beat loop) -> `set_chords` to `"Dm F"` / `"Gm A"` on the loop bars after checking with the
user. Render.

**Full-band song, guitar wanted.** `separate_stems(audio, stem="guitar", project_dir=..., use_stem="guitar")`
(or `analyze(audio, isolate="guitar")`), check the stem with `frequency_analysis`, then the normal
workflow. Beats are harder to find on a stem without drums: expect lower grid confidence and use
anchors.

## Notes

- Project files live in `<audio name>_backline/` next to the audio (or `project_dir`).
  `chords.csv` can also be edited by hand.
- Analysis of a 4-minute song takes about a minute on a laptop the first time; stem separation
  about 30 s per minute of audio on CPU (`device="mps"` on Apple Silicon is faster); both are cached.
  Everything else takes seconds. The native analyser is compiled once with clang (needs Xcode
  command line tools / `apt install clang`).
- Rendering uses a General MIDI soundfont, so it sounds basic; suggest importing the `.mid` into a
  DAW (with its tempo map) for real instruments.
