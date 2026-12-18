"""A real-instrument sound for the chords, as a short sample (Hammond, Rhodes, strings, ...).

The keys part is played with a General MIDI soundfont, which sounds cheap. Stable Audio 3 (the local
model the drum loops use) can re-play that audio in another instrument's sound ("audio-to-audio"): it
starts from the keys audio, blurs it with noise, and rebuilds it following a text prompt. How much
noise ("strength") decides what survives. Measured on a Hammond test (3+2, 167 BPM):

    strength  right chords  right timing
    0.3       yes           yes
    0.4       yes           yes (a little looser)
    0.5       yes           no (its own rhythm)
    0.6+      no            no

So samples are made at 0.3 and 0.4 by default. For a few bars only (the model makes at most 120 s).

Steps: the keys part of the section is rendered with the closest General MIDI sound (held chords for
organ, strings, pads), cut and converted to what the model reads (44.1 kHz, 16-bit), re-played once per
strength, and mixed with the recording, bass and drums of the same bars.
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
# words in the description -> (General MIDI program of the source sound, hold the chords)
SOURCES = [
    (("hammond", "b3", "organ", "leslie"), 16, True),
    (("rhodes", "wurlitzer", "electric piano", "e-piano", "epiano"), 4, False),
    (("clav",), 7, False),
    (("string", "violin", "viola", "cello", "orchestra"), 48, True),
    (("choir", "voices", "vocal", "aah", "ooh"), 52, True),
    (("pad", "synth"), 89, True),
    (("brass", "horn", "trumpet", "trombone", "sax"), 61, False),
    (("accordion", "bandoneon", "harmonium"), 21, True),
    (("nylon", "classical guitar", "spanish guitar"), 24, False),
    (("guitar",), 25, False),
    (("vibraphone", "vibes", "marimba"), 11, False),
    (("piano",), 0, False),
]


def source_for(instrument: str) -> tuple[int, bool]:
    """(General MIDI program, hold chords) closest to the described instrument; piano otherwise."""
    low = instrument.lower()
    for words, program, hold in SOURCES:
        if any(w in low for w in words):
            return program, hold
    return 0, False


def instrument_prompt(instrument: str, bpm: float) -> str:
    """'Hammond B3 organ with a Leslie' -> 'Hammond B3 organ with a Leslie playing chords, 167 BPM, solo, no drums'."""
    p = instrument.strip().rstrip(".")
    if "chord" not in p.lower():
        p += " playing chords"
    return f"{p}, {bpm:.0f} BPM, solo instrument, no drums, no melody"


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
                      hold: bool | None = None, log=print) -> dict:
    """Make the samples; returns a report (files, settings). Nothing in the project's settings changes."""
    from .midi import single_track
    from .render import SR, default_soundfont, render

    lay = project.layout()
    rows = project.chart()
    if not 1 <= first_bar <= last_bar <= len(rows):
        raise ValueError(f"bars must be within 1..{len(rows)} (first_bar <= last_bar)")
    t0, t1 = lay.bar_start_s(first_bar - 1), lay.bar_end_s(last_bar - 1)
    if t1 - t0 > MAX_SECONDS:
        raise ValueError(f"bars {first_bar}-{last_bar} last {t1 - t0:.0f} s; the model makes at most "
                         f"{MAX_SECONDS:.0f} s: choose fewer bars")
    strengths = tuple(float(x) for x in strengths)
    if not strengths or any(not 0.05 <= x <= 1.0 for x in strengths):
        raise ValueError("strengths must be between 0.05 and 1.0 (0.3-0.4 keep chords and timing)")
    auto_program, auto_hold = source_for(instrument)
    program = auto_program if program is None else int(program)
    hold = auto_hold if hold is None else bool(hold)
    s = project.settings
    bpm = prompt_bpm(float(np.median(np.diff(lay.grid))))
    prompt = instrument_prompt(instrument, bpm)
    slug = re.sub(r"[^a-z0-9]+", "_", instrument.lower()).strip("_")[:32] or "instrument"
    out_dir = project.dir / "samples"
    out_dir.mkdir(exist_ok=True)
    stem = f"{slug}_bars{first_bar}-{last_bar}"
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="bl_inst_"))
    t = time.perf_counter()
    sf2 = pathlib.Path(s.soundfont).expanduser() if s.soundfont else default_soundfont()
    a, b = int(t0 * SR), int(t1 * SR)

    def part(mid, name: str) -> np.ndarray:
        single_track(mid, name).save(tmp / f"{name}.mid")
        y = render(tmp / f"{name}.mid", tmp / f"{name}.wav", sf2)
        return np.pad(y, ((0, max(0, b - len(y))), (0, 0)))[a:b]

    # the keys part in the source sound (settings swapped in memory only; the project's .mid is not touched)
    real = project.settings
    try:
        project.settings = dataclasses.replace(real, keys_program=program, style="sparse" if hold else real.style)
        project.build(tmp / "source.mid")
        keys = part(project._mid, "keys")
    finally:
        project.settings = real
    # bass and drums as the user has them now
    project.build(tmp / "song.mid")
    bass = part(project._mid, "bass")
    loop = project.dir / f"{project.name}_loop_drums.wav"
    if s.drum_loop and loop.exists():
        d, dsr = sf.read(loop, always_2d=True, dtype="float32")
        drums = np.pad(d, ((0, max(0, b - len(d))), (0, 0)))[a:b]
    else:
        drums = part(project._mid, "drums")
    rec = decode(project.source, SR, 2)
    rec = np.pad(rec, ((0, max(0, b - len(rec))), (0, 0)))[a:b]

    # what the model reads: 44.1 kHz, 16-bit, stereo, normal level
    src = _resample(keys, SR, SA3_SR)
    src = src * min(0.8 / max(float(np.abs(src).max()), 1e-9), 10 ** (-16 / 20) / _rms(src))
    sf.write(tmp / "source.wav", src, SA3_SR, subtype="PCM_16")
    seconds = round(len(src) / SA3_SR, 3)
    jobs = [{"prompt": prompt, "seed": seed, "seconds": seconds, "out": str(tmp / f"s{x}.wav"),
             "init_audio": str(tmp / "source.wav"), "init_noise_level": x} for x in strengths]
    log(f"re-playing bars {first_bar}-{last_bar} ({seconds:.1f} s) as {instrument!r} at strength "
        f"{', '.join(f'{x:g}' for x in strengths)} ...")
    run_sa3(jobs, log)

    gain = 10 ** (s.backing_gain_db / 20)
    bed = rec + (bass + drums) * gain                      # the song as it is, without keys
    target = _rms(rec) * 10 ** (-2 / 20)                   # about as loud as the recording (-7 dB was buried)
    versions = [("midi", f"General MIDI sound (program {program}, the source)", keys)]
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
    report = {"instrument": instrument, "prompt": prompt, "bars": [first_bar, last_bar],
              "time_s": [round(t0, 2), round(t1, 2)], "chords": [r["chord"] for r in rows[first_bar - 1:last_bar]],
              "source_program": program, "held_chords": hold, "seed": seed, "files": files,
              "all_in_a_row": str(in_a_row), "seconds": round(time.perf_counter() - t, 1)}
    (out_dir / f"{stem}.json").write_text(json.dumps(report, indent=1))
    log(f"instrument samples in {report['seconds']}s -> {in_a_row.name}")
    return report
