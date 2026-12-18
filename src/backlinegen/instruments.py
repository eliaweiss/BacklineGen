"""A real-instrument sound for one part, as a short sample: the chords (Hammond, Rhodes, strings, ...), the
bass (fretless, upright, ...), the drums (a real kit), a melody (flute, sax, violin, ...: a line written from
the chords) or the recording itself (e.g. your guitar played as a flute). Any instrument is accepted.

Each part is played with a General MIDI soundfont, which sounds cheap. Stable Audio 3 (the local model
the drum loops use) can re-play that audio in another instrument's sound ("audio-to-audio"): it starts
from the part's audio, blurs it with noise, and rebuilds it following a text prompt. How much noise
("strength") decides what survives. Measured on Hammond (chords) and fretless (bass) tests, 3+2, 167 BPM:

    strength  right notes            right timing
    0.3       yes                    yes
    0.4       yes (bass: a few odd)  yes (a little looser)
    0.5       yes                    no (its own rhythm)
    0.6+      no                     no

So samples are made at 0.3 and 0.4 by default. For a few bars only (the model makes at most 120 s).

Steps: the part of the section is rendered with the closest General MIDI sound (held chords for organ,
strings, pads), cut and converted to what the model reads (44.1 kHz, 16-bit), re-played once per
strength, and mixed with the recording and the other parts of the same bars.
"""

import dataclasses
import json
import pathlib
import re
import shutil
import tempfile
import time

import numpy as np
import soundfile as sf

from .audio import decode
from .loops import prompt_bpm, run_sa3

SA3_SR = 44100
MAX_SECONDS = 120.0
PARTS = ("keys", "bass", "drums", "melody", "recording")
# words in the description -> (General MIDI program of the source sound, hold the chords); keys part
SOURCES = [
    (("hammond", "b3", "organ", "leslie"), 16, True),
    (("rhodes", "wurlitzer", "electric piano", "e-piano", "epiano"), 4, False),
    (("clav",), 7, False),
    (("string", "violin", "viola", "cello", "orchestra"), 48, True),
    (("choir", "voices", "vocal", "aah", "ooh"), 52, True),
    (("pad", "synth"), 89, True),
    (("brass", "horn", "trumpet", "trombone", "sax"), 61, False),
    (("flute", "recorder", "ney", "duduk"), 73, True),
    (("clarinet", "oboe", "bassoon"), 71, True),
    (("harmonica",), 22, True),
    (("accordion", "bandoneon", "harmonium"), 21, True),
    (("oud", "saz", "bouzouki", "mandolin", "banjo", "sitar", "lute"), 24, False),
    (("nylon", "classical guitar", "spanish guitar"), 24, False),
    (("guitar",), 25, False),
    (("vibraphone", "vibes", "marimba", "xylophone"), 11, False),
    (("piano",), 0, False),
]
# bass part
BASS_SOURCES = [
    (("fretless",), 35), (("upright", "double bass", "contrabass", "acoustic bass", "jazz bass"), 32),
    (("slap",), 36), (("synth", "808", "moog"), 38), (("pick",), 34),
]
DRUM_WORDS = ("drum", "kit", "percussion", "cajon", "conga", "bongo", "tabla", "darbuka", "doumbek", "tombak",
              "daf", "riq", "snare", "cymbal", "groove", "beat")
MELODY_WORDS = ("flute", "recorder", "piccolo", "ney", "duduk", "clarinet", "oboe", "bassoon", "harmonica",
                "trumpet", "sax", "violin", "voice", "vocal", "whistle", "melody", "solo", "lead")
# middle of the melody range (MIDI note) per instrument; the line moves about -7..+9 around it
MELODY_CENTER = [(("flute", "recorder", "piccolo", "whistle"), 79), (("violin", "oboe"), 74),
                 (("trumpet", "clarinet", "harmonica"), 70), (("sax", "ney", "duduk", "voice", "vocal"), 67),
                 (("bassoon", "cello", "trombone"), 55)]


def part_for(instrument: str) -> str:
    """Which part an instrument plays: bass, drums, melody (flute, sax, violin, ...) or keys (chords; also
    for anything else)."""
    low = instrument.lower()
    if re.search(r"\bbass\b|upright|contrabass|\b808\b", low) and "bassoon" not in low:
        return "bass"
    if any(w in low for w in DRUM_WORDS):
        return "drums"
    if any(w in low for w in MELODY_WORDS):
        return "melody"
    return "keys"


def source_for(instrument: str, part: str = "keys") -> tuple[int | None, bool]:
    """(General MIDI program of the source sound, hold chords) closest to the described instrument.
    keys: piano otherwise; bass: fingered bass otherwise; drums: None (the project's kit)."""
    low = instrument.lower()
    if part == "bass":
        return next((prog for words, prog in BASS_SOURCES if any(w in low for w in words)), 33), False
    if part in ("drums", "recording"):
        return None, False
    for words, program, hold in SOURCES:
        if any(w in low for w in words):
            return program, hold
    return 0, False


def instrument_prompt(instrument: str, bpm: float, part: str = "keys") -> str:
    """'Hammond B3 organ' -> 'Hammond B3 organ playing chords, 167 BPM, solo instrument, no drums, no melody'."""
    p = instrument.strip().rstrip(".")
    low = p.lower()
    if part == "bass":
        if "line" not in low:
            p += " playing a bass line"
        return f"{p}, {bpm:.0f} BPM, solo bass, no drums, no melody"
    if part == "drums":
        if "groove" not in low and "beat" not in low:
            p += " playing a groove"
        return f"{p}, {bpm:.0f} BPM, drums only, no melody"
    if part in ("melody", "recording"):
        if "melod" not in low and "playing" not in low:
            p += " playing a melody"
        return f"{p}, {bpm:.0f} BPM, solo instrument, no drums"
    if "chord" not in low:
        p += " playing chords"
    return f"{p}, {bpm:.0f} BPM, solo instrument, no drums, no melody"


def melody_line(project, first_bar: int, last_bar: int, instrument: str, seed: int = 0) -> list:
    """A simple melody for the bars, written from the chord chart: a chord tone on each beat-group start,
    steps of the song's scale between them, a longer note at the end of every 4-bar phrase. Notes as
    arrange.Note on the "keys" track (global grid beats)."""
    from .arrange import Note, bar_groups
    from .chords import QUALITIES, parse_cell

    lay, rows = project.layout(), project.chart()
    low = instrument.lower()
    center = next((c for words, c in MELODY_CENTER if any(w in low for w in words)), 72)
    lo, hi = center - 7, center + 9
    bars = list(range(first_bar - 1, last_bar))
    chords = []
    for k in bars:
        groups = bar_groups(lay.grouping, lay.bars[k][1])
        chords.append((k, groups, parse_cell(rows[k]["chord"], len(groups))))
    pcs = {(c.root + i) % 12 for _, _, cs in chords for c in cs if c for i in QUALITIES.get(c.quality, [0, 4, 7])}
    major = [0, 2, 4, 5, 7, 9, 11]
    key = max(range(12), key=lambda r: (len(pcs & {(r + i) % 12 for i in major}), -r))
    scale = sorted(p for p in range(lo - 12, hi + 13) if (p - key) % 12 in major)
    rng = np.random.default_rng(seed)
    out, prev = [], center

    def tones(c):
        if c is None:
            return []
        return [p for p in range(lo, hi + 1) if (p - c.root) % 12 in [i % 12 for i in QUALITIES.get(c.quality, [0, 4, 7])]]

    def step(p, target):
        i = int(np.searchsorted(scale, p))
        if target > p:
            return scale[min(i + 1, len(scale) - 1)] if i < len(scale) and scale[i] == p else scale[min(i, len(scale) - 1)]
        return scale[max(i - 1, 0)]

    for n, (k, groups, cs) in enumerate(chords):
        b0 = lay.bars[k][0]
        pos = 0
        phrase_end = (n % 4 == 3) or n == len(chords) - 1
        for gi, (g, c) in enumerate(zip(groups, cs)):
            ts = tones(c)
            if not ts:  # no chord: rest
                pos += g
                continue
            # the chord tone nearest the previous note, now and then a leap to another chord tone
            near = sorted(ts, key=lambda p: (abs(p - prev), p))
            target = near[0] if rng.random() < 0.7 or len(near) < 2 else near[1]
            if phrase_end and gi == 0:  # end of a phrase: a long chord tone
                out.append(Note("keys", target, b0 + pos, b0 + pos + sum(groups[gi:]) - 0.1, 84))
                prev = target
                break
            nxt = target + (2 if rng.random() < 0.5 else -2)
            if g >= 3:
                rhythm = [(0, 1.5), (1.5, 0.5), (2, g - 2)] if rng.random() < 0.6 else [(0, 2.5), (2.5, g - 2.5)]
            elif g == 2:
                rhythm = [(0, 1), (1, 1)] if rng.random() < 0.6 else [(0, 1.5), (1.5, 0.5)]
            else:
                rhythm = [(0, g)]
            p = target
            for j, (o, d) in enumerate(rhythm):
                if j:
                    p = step(p, nxt)
                    p = min(max(p, lo), hi)
                out.append(Note("keys", int(p), b0 + pos + o, b0 + pos + o + d * 0.92, 86 if j == 0 else 74))
            prev = p
            pos += g
    return out


def _rms(x: np.ndarray) -> float:
    loud = x[np.abs(x).max(1) > 1e-4] if x.ndim == 2 else x
    return float(np.sqrt(np.mean(loud ** 2))) if len(loud) else 1e-9


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    import librosa

    return librosa.resample(x.T, orig_sr=sr_in, target_sr=sr_out).T


def _fade(x: np.ndarray, sr: int, s: float = 0.03) -> np.ndarray:
    n = min(int(s * sr), len(x) // 2)
    x = x.copy()
    x[:n] *= np.linspace(0, 1, n)[:, None]
    x[len(x) - n:] *= np.linspace(1, 0, n)[:, None]
    return x


def instrument_sample(project, instrument: str, first_bar: int = 1, last_bar: int = 8,
                      strengths: tuple[float, ...] = (0.3, 0.4), seed: int = 7, program: int | None = None,
                      hold: bool | None = None, part: str | None = None, log=print) -> dict:
    """Make the samples; returns a report (files, settings, notes). Nothing in the project's settings changes.
    Out-of-range input is adjusted (and said in the notes), never refused."""
    from .midi import single_track
    from .render import SR, default_soundfont, render

    notes = []
    lay = project.layout()
    rows = project.chart()
    n_bars = len(rows)
    fb, lb = max(1, min(int(first_bar), n_bars)), max(1, min(int(last_bar), n_bars))
    if lb < fb:
        fb, lb = lb, fb
    if (fb, lb) != (first_bar, last_bar):
        notes.append(f"bars {first_bar}-{last_bar} adjusted to {fb}-{lb} (the song has {n_bars} bars)")
    while lb > fb and lay.bar_end_s(lb - 1) - lay.bar_start_s(fb - 1) > MAX_SECONDS:
        lb -= 1
    if lb != min(max(int(last_bar), int(first_bar)), n_bars):
        notes.append(f"shortened to bars {fb}-{lb}: the model makes at most {MAX_SECONDS:.0f} s")
    first_bar, last_bar = fb, lb
    t0, t1 = lay.bar_start_s(first_bar - 1), lay.bar_end_s(last_bar - 1)
    given = tuple(float(x) for x in (strengths or (0.3, 0.4)))
    strengths = tuple(min(1.0, max(0.05, x)) for x in given)
    if strengths != given:
        notes.append("strengths kept within 0.05-1.0")
    part = (part or part_for(instrument)).lower()
    if part not in PARTS:
        notes.append(f"part {part!r} unknown; using the {part_for(instrument)} part")
        part = part_for(instrument)
    auto_program, auto_hold = source_for(instrument, part)
    program = auto_program if program is None or part in ("drums", "recording") else int(program)
    hold = (auto_hold if hold is None else bool(hold)) if part == "keys" else False
    if part == "melody":
        notes.append("the melody is a simple line written from the chords (chord tones on the strong beats, "
                     "scale steps between); the AI plays it in the instrument's sound")
    if part == "recording":
        notes.append("this re-plays the recording itself in the instrument's sound (0.3 keeps its notes best)")
    if part in ("keys", "melody") and all(r["chord"].strip() in ("N", "") for r in rows[first_bar - 1:last_bar]):
        notes.append(f"these bars have no chords (N), so the {part} part is silent there: choose bars with chords")
    if part == "bass":
        notes.append("most of a bass is under 100 Hz: laptop speakers play almost none of it - listen with "
                     "headphones or speakers, or raise the bass lane")
    s = project.settings
    bpm = prompt_bpm(float(np.median(np.diff(lay.grid))))
    prompt = instrument_prompt(instrument, bpm, part)
    slug = re.sub(r"[^a-z0-9]+", "_", instrument.lower()).strip("_")[:32] or "instrument"
    out_dir = project.dir / "samples"
    out_dir.mkdir(exist_ok=True)
    stem = f"{slug}_{part}_bars{first_bar}-{last_bar}"
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="bl_inst_"))
    t = time.perf_counter()
    sf2 = pathlib.Path(s.soundfont).expanduser() if s.soundfont else default_soundfont()
    a, b = int(t0 * SR), int(t1 * SR)

    def track(mid, name: str) -> np.ndarray:
        single_track(mid, name).save(tmp / f"{name}.mid")
        y = render(tmp / f"{name}.mid", tmp / f"{name}.wav", sf2)
        return np.pad(y, ((0, max(0, b - len(y))), (0, 0)))[a:b]

    # the part in its source sound (settings swapped in memory only; the project's .mid is not touched)
    real = project.settings
    rec = decode(project.source, SR, 2)
    rec = np.pad(rec, ((0, max(0, b - len(rec))), (0, 0)))[a:b]
    if part == "recording":
        source = rec
    elif part == "melody":
        from .midi import build_midi

        line = melody_line(project, first_bar, last_bar, instrument, seed)
        build_midi(line, lay.grid, lay.bars, [], {"keys": program}, project.backing_tuning()).save(tmp / "melody.mid")
        y = render(tmp / "melody.mid", tmp / "melody.wav", sf2)
        source = np.pad(y, ((0, max(0, b - len(y))), (0, 0)))[a:b]
    else:
        swap = ({"keys_program": program, "style": "sparse" if hold else real.style} if part == "keys" else
                {"bass_program": program} if part == "bass" else {})
        try:
            project.settings = dataclasses.replace(real, **swap)
            project.build(tmp / "source.mid")
            source = track(project._mid, part)
        finally:
            project.settings = real
    # the other parts as the user has them now
    project.build(tmp / "song.mid")
    others = {}
    for name in ("keys", "bass", "drums"):
        if name == part:
            continue
        loop = project.dir / f"{project.name}_loop_drums.wav"
        if name == "drums" and s.drum_loop and loop.exists():
            d, _ = sf.read(loop, always_2d=True, dtype="float32")
            others[name] = np.pad(d, ((0, max(0, b - len(d))), (0, 0)))[a:b]
        else:
            others[name] = track(project._mid, name)
    if _rms(source) < 1e-5:
        notes.append(f"the {part} part is silent in these bars; the samples will be (nearly) silent too")

    # what the model reads: 44.1 kHz, 16-bit, stereo, normal level
    src = _resample(source, SR, SA3_SR)
    src = src * min(0.8 / max(float(np.abs(src).max()), 1e-9), 10 ** (-16 / 20) / _rms(src))
    sf.write(tmp / "source.wav", src, SA3_SR, subtype="PCM_16")
    seconds = round(len(src) / SA3_SR, 3)
    jobs = [{"prompt": prompt, "seed": seed, "seconds": seconds, "out": str(tmp / f"s{x}.wav"),
             "init_audio": str(tmp / "source.wav"), "init_noise_level": x} for x in strengths]
    log(f"re-playing the {part} of bars {first_bar}-{last_bar} ({seconds:.1f} s) as {instrument!r} at strength "
        f"{', '.join(f'{x:g}' for x in strengths)} ...")
    run_sa3(jobs, log)

    gain = 10 ** (s.backing_gain_db / 20)
    # the song as it is, without this part (without the recording when the recording is re-played)
    bed = (0 if part == "recording" else rec) + sum(others.values()) * gain
    # about as loud as the recording (-7 dB was buried); a bass sounds quieter at the same level
    target = _rms(rec) * 10 ** ((0 if part in ("bass", "recording") else -2) / 20)
    src_label = ("the recording (the source)" if part == "recording" else
                 f"General MIDI sound (program {program}, the source)" if program is not None
                 else "General MIDI drum kit (the source)")
    versions = [("midi", src_label, source)]
    for x, job in zip(strengths, jobs):
        y, ysr = sf.read(job["out"], always_2d=True, dtype="float32")
        y = _resample(y, ysr, SR)[: b - a]
        versions.append((f"s{x:g}", f"strength {x:g}", np.pad(y, ((0, b - a - len(y)), (0, 0)))))
    files, row = [], []
    for tag, label, y in versions:
        y = y * target / _rms(y)
        alone, mix = out_dir / f"{stem}_{tag}.wav", out_dir / f"{stem}_{tag}_mix.wav"
        sf.write(alone, _fade(y / max(1.0, float(np.abs(y).max())), SR), SR)
        m = bed + y
        m = _fade(m / max(1.0, float(np.abs(m).max())), SR)
        sf.write(mix, m, SR)
        row += [m, np.zeros((SR, 2), np.float32)]
        files.append({"version": label, "instrument_only": str(alone), "mix": str(mix)})
    in_a_row = out_dir / f"{stem}_all_in_a_row.wav"
    sf.write(in_a_row, np.concatenate(row), SR)
    shutil.rmtree(tmp, ignore_errors=True)
    report = {"instrument": instrument, "part": part, "prompt": prompt, "bars": [first_bar, last_bar], "notes": notes,
              "time_s": [round(t0, 2), round(t1, 2)], "chords": [r["chord"] for r in rows[first_bar - 1:last_bar]],
              "source_program": program, "held_chords": hold, "seed": seed, "files": files,
              "all_in_a_row": str(in_a_row), "seconds": round(time.perf_counter() - t, 1)}
    (out_dir / f"{stem}.json").write_text(json.dumps(report, indent=1))
    log(f"instrument samples in {report['seconds']}s -> {in_a_row.name}")
    return report
