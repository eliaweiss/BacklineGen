"""MIDI writing with a tempo map that follows the recording beat by beat."""

import pathlib

import mido
import numpy as np

from .arrange import Note

PPQ = 480
TRACKS = {  # name -> (channel, GM program or None for drums)
    "bass": (0, 33),   # fingered bass
    "keys": (1, 0),    # acoustic grand piano
    "drums": (9, None),
}


def beat_to_tick(beat: float) -> int:
    # Grid beat i sits at tick PPQ * (1 + i): one pickup beat spans 0 s .. first beat.
    return int(round(PPQ * (1 + beat)))


def build_midi(notes: list[Note], grid: np.ndarray, bars: list[tuple[int, int]],
               markers: list[tuple[int, str]], programs: dict[str, int] | None = None,
               tuning_cents: float = 0.0) -> mido.MidiFile:
    """grid: beat times (s). bars: (grid beat where the bar starts, length in beats).
    markers: (grid beat, text). The time signature follows the bar lengths, so
    re-synced (shorter/longer) bars show up as e.g. 2/4 or 6/4 bars in a DAW.
    tuning_cents: detune bass and keys (pitch bend, default +-2 semitone range) to match a
    recording that is not tuned to A440."""
    programs = programs or {}
    mid = mido.MidiFile(type=1, ticks_per_beat=PPQ)
    first = bars[0][0] if bars else 0

    meta = [(0, mido.MetaMessage("track_name", name="Tempo map (follows the recording)")),
            (0, mido.MetaMessage("set_tempo", tempo=max(1000, int(round(grid[0] * 1e6))))),
            (0, mido.MetaMessage("time_signature", numerator=1 + first, denominator=4))]
    for i in range(len(grid) - 1):
        meta.append((beat_to_tick(i), mido.MetaMessage("set_tempo", tempo=int(round((grid[i + 1] - grid[i]) * 1e6)))))
    prev_len = None
    for b0, length in bars:
        if length != prev_len:
            meta.append((beat_to_tick(b0), mido.MetaMessage("time_signature", numerator=length, denominator=4)))
            prev_len = length
    for beat, text in markers:
        meta.append((beat_to_tick(beat), mido.MetaMessage("marker", text=text)))
    mid.tracks.append(_track(meta))

    for name, (ch, prog) in TRACKS.items():
        prog = programs.get(name, prog)
        ev = [(0, mido.MetaMessage("track_name", name=name.capitalize()))]
        if prog is not None:
            ev.append((0, mido.Message("program_change", channel=ch, program=prog)))
            if tuning_cents and name != "drums":
                bend = int(round(max(-200.0, min(200.0, tuning_cents)) / 200 * 8192))
                ev.append((0, mido.Message("pitchwheel", channel=ch, pitch=max(-8192, min(8191, bend)))))
        for nt in notes:
            if nt.track != name:
                continue
            on, off = beat_to_tick(nt.start), beat_to_tick(nt.end)
            ev.append((on, mido.Message("note_on", channel=ch, note=nt.pitch, velocity=nt.velocity)))
            ev.append((max(off - 1, on + 1), mido.Message("note_off", channel=ch, note=nt.pitch, velocity=0)))
        mid.tracks.append(_track(ev))
    return mid


def _track(events) -> mido.MidiTrack:
    order = lambda m: 0 if m.is_meta else (1 if m.type == "note_off" else 2)
    events = sorted(events, key=lambda e: (e[0], order(e[1])))
    tr, last = mido.MidiTrack(), 0
    for t, m in events:
        tr.append(m.copy(time=t - last))
        last = t
    tr.append(mido.MetaMessage("end_of_track", time=0))
    return tr


def single_track(mid: mido.MidiFile, name: str) -> mido.MidiFile:
    """Tempo-map track + one instrument track (for rendering stems)."""
    one = mido.MidiFile(type=1, ticks_per_beat=mid.ticks_per_beat)
    one.tracks.append(mid.tracks[0])
    one.tracks.extend(t for t in mid.tracks[1:] if t.name.lower() == name)
    return one


def without_track(mid: mido.MidiFile, name: str) -> mido.MidiFile:
    """The file without the instrument track `name` (e.g. "drums")."""
    out = mido.MidiFile(type=1, ticks_per_beat=mid.ticks_per_beat)
    out.tracks.extend(t for i, t in enumerate(mid.tracks) if i == 0 or t.name.lower() != name)
    return out


def note_on_times(path: pathlib.Path) -> list[float]:
    """Note-on times in seconds, read back through the file's tempo map."""
    t, out = 0.0, []
    for msg in mido.MidiFile(path):
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            out.append(t)
    return out


def grid_time(grid: np.ndarray, beat: float) -> float:
    i = int(np.floor(beat))
    if i >= len(grid) - 1:
        return float(grid[-1] + (beat - (len(grid) - 1)) * (grid[-1] - grid[-2]))
    return float(grid[i] + (beat - i) * (grid[i + 1] - grid[i]))
