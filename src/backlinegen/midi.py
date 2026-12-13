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


def build_midi(notes: list[Note], grid: np.ndarray, phase: int, beats_per_bar: int,
               markers: list[tuple[int, str]], programs: dict[str, int] | None = None) -> mido.MidiFile:
    """grid: beat times (s). phase: grid beat index of bar 1. markers: (grid beat, text)."""
    programs = programs or {}
    mid = mido.MidiFile(type=1, ticks_per_beat=PPQ)

    meta = [(0, mido.MetaMessage("track_name", name="Tempo map (follows the recording)")),
            (0, mido.MetaMessage("set_tempo", tempo=max(1000, int(round(grid[0] * 1e6))))),
            (0, mido.MetaMessage("time_signature", numerator=1 + phase, denominator=4))]
    for i in range(len(grid) - 1):
        meta.append((beat_to_tick(i), mido.MetaMessage("set_tempo", tempo=int(round((grid[i + 1] - grid[i]) * 1e6)))))
    meta.append((beat_to_tick(phase), mido.MetaMessage("time_signature", numerator=beats_per_bar, denominator=4)))
    for beat, text in markers:
        meta.append((beat_to_tick(beat), mido.MetaMessage("marker", text=text)))
    mid.tracks.append(_track(meta))

    for name, (ch, prog) in TRACKS.items():
        prog = programs.get(name, prog)
        ev = [(0, mido.MetaMessage("track_name", name=name.capitalize()))]
        if prog is not None:
            ev.append((0, mido.Message("program_change", channel=ch, program=prog)))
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
