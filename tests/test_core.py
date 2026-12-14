"""Fast tests (no models, no audio): chord names, meters, arrangement, MIDI timing."""

import mido
import numpy as np
import pytest

from backlinegen.arrange import STYLES, arrange, keys_voicing
from backlinegen.chords import Chord, bar_cell, parse_cell, parse_harte, parse_name
from backlinegen.meter import change_scores, find_phase, parse_meter, template
from backlinegen.midi import build_midi, grid_time, note_on_times


@pytest.mark.parametrize("name,root,quality,bass", [
    ("Am", 9, "m", None), ("D5", 2, "5", None), ("G7", 7, "7", None), ("Fmaj7", 5, "maj7", None),
    ("C/E", 0, "", 4), ("Bbm7b5", 10, "m7b5", None), ("F#sus4", 6, "sus4", None),
])
def test_parse_name(name, root, quality, bass):
    ch = parse_name(name)
    assert (ch.root, ch.quality, ch.bass) == (root, quality, bass)


def test_parse_name_roundtrip_and_none():
    assert parse_name("N") is None
    for n in ["Am", "D5", "C/E", "Eb7", "F#m"]:
        assert parse_name(n).name == n
    with pytest.raises(ValueError):
        parse_name("H7")


def test_parse_harte():
    assert parse_harte("A:min") == Chord(9, "m")
    assert parse_harte("D:maj") == Chord(2, "")
    assert parse_harte("D:min/5") == Chord(2, "m", 9)
    assert parse_harte("G:7") == Chord(7, "7")
    assert parse_harte("N") is None


def test_parse_meter():
    assert parse_meter("auto") is None
    assert parse_meter("4") == [2, 2]
    assert parse_meter("3+2") == [3, 2]
    assert parse_meter("6/8") == [3, 3]
    assert parse_meter("2+2+3") == [2, 2, 3]


def test_find_phase_recovers_downbeat():
    grouping = [3, 2]
    rng = np.random.default_rng(0)
    acc = np.tile(template(grouping), 40) + rng.normal(0, 0.3, 200)
    acc = np.roll(acc, 2)  # first "1" is at beat 2
    phase, sections = find_phase(acc, grouping)
    assert phase == 2 and set(sections) == {2}


def test_power_chord_voicing_has_no_third():
    v = keys_voicing(parse_name("D5"), None)
    assert {p % 12 for p in v} == {2, 9}


def test_groove_follows_grouping():
    for grouping, kicks, snares in (([3, 2], [0, 3], [2, 4]), ([2, 2], [0, 2], [1, 3])):
        bars = [[parse_name("Am")] * len(grouping)]
        notes = arrange(bars, [(0, grouping)], STYLES["basic"], humanize=0)
        assert sorted(n.start for n in notes if n.track == "drums" and n.pitch == 36) == kicks
        assert sorted(n.start for n in notes if n.track == "drums" and n.pitch == 37) == snares


def test_midi_tempo_map_follows_free_tempo(tmp_path):
    rng = np.random.default_rng(1)
    grid = 0.37 + np.cumsum(rng.uniform(0.30, 0.45, 60))  # drifting tempo, first beat at ~0.7 s
    chords = [[parse_name(c)] * 2 for c in ["Am", "D5", "C", "D5"] * 3]
    bar_beat0 = list(range(0, 60, 5))
    notes = arrange(chords, [(b, [3, 2]) for b in bar_beat0], STYLES["basic"])
    mid = build_midi(notes, grid, [(b, 5) for b in bar_beat0], [(0, "bar 1: Am")])
    path = tmp_path / "t.mid"
    mid.save(path)
    got = np.array(sorted(note_on_times(path)))
    want = np.array(sorted(grid_time(grid, n.start) for n in notes))
    assert len(got) == len(want)
    assert np.max(np.abs(got - want)) < 0.002  # < 2 ms (tick rounding)
    ts = [m for m in mido.MidiFile(path).tracks[0] if m.type == "time_signature"]
    assert (ts[-1].numerator, ts[-1].denominator) == (5, 4)


def test_cells():
    assert parse_cell("Am", 2) == [parse_name("Am")] * 2
    assert parse_cell("Dm F", 2) == [parse_name("Dm"), parse_name("F")]
    assert parse_cell("N", 2) == [None, None]
    with pytest.raises(ValueError):
        parse_cell("Dm F Gm", 2)
    assert bar_cell(["Am", "Am"]) == "Am" and bar_cell(["Dm", "F"]) == "Dm F"


def test_split_bar_bass_follows_chord_change():
    notes = arrange([parse_cell("Dm F", 2)], [(0, [2, 2])], STYLES["basic"], humanize=0)
    bass = sorted((n.start, n.pitch % 12) for n in notes if n.track == "bass")
    assert bass == [(0, 2), (2, 5)]  # D root on 1, F root on 3 (not the fifth of D)


def test_chord_changes_vote_for_bar_starts():
    sc = change_scores(np.array([2.0, 6.0, 10.0, 14.0]), [2, 2])  # changes every 4 beats from beat 2
    assert int(np.argmax(sc)) == 2


def test_backing_tuning_pitch_bend(tmp_path):
    grid = np.arange(20) * 0.5 + 0.2
    notes = arrange([[parse_name("Am")] * 2] * 4, [(b, [2, 2]) for b in range(0, 16, 4)], STYLES["basic"])
    mid = build_midi(notes, grid, [(b, 4) for b in range(0, 16, 4)], [], tuning_cents=10)
    bends = {m.channel: m.pitch for t in mid.tracks for m in t if m.type == "pitchwheel"}
    assert bends == {0: 410, 1: 410}  # bass + keys, not drums (channel 9)


def test_bass_line_walk_up():
    from backlinegen.arrange import bass_line_pitches
    from backlinegen.chords import parse_bass_line

    line = parse_bass_line("G A B C C", 5)
    assert line == [7, 9, 11, 0, 0]
    assert parse_bass_line("", 5) is None and parse_bass_line(None, 5) is None
    assert parse_bass_line("G - - C -", 5) == [7, None, None, 0, None]
    for bad in ("G A B C", "- A B C C", "G A H C C"):
        with pytest.raises(ValueError):
            parse_bass_line(bad, 5)
    assert bass_line_pitches(line, None) == [31, 33, 35, 36, 36]   # steps up, no octave jump to C
    assert bass_line_pitches(line, 45) == [31, 33, 35, 36, 36]     # same octave after a high note
    chords = [[Chord(7, ""), Chord(0, "")]] * 2
    notes = arrange(chords, [(0, [3, 2]), (5, [3, 2])], STYLES["basic"], humanize=0,
                    bass_lines=[parse_bass_line("G A B C C", 5), parse_bass_line("G - - C -", 5)])
    bass = sorted((n.start, n.pitch, round(n.end - n.start, 2)) for n in notes if n.track == "bass")
    assert [(s, p) for s, p, _ in bass] == [(0, 31), (1, 33), (2, 35), (3, 36), (4, 36), (5, 31), (8, 36)]
    assert bass[5][2] == 2.85 and bass[6][2] == 1.85  # '-' holds the note
    assert any(n.track == "keys" for n in notes)       # keys still follow the chords


def test_son_style_anticipates_the_mid_bar_chord():
    # Dm F in 4/4: F lands on the "and" of 2 (beat 1.5), tied over beat 3, in bass, keys and kick.
    notes = arrange([parse_cell("Dm F", 2)], [(0, [2, 2])], STYLES["son"], humanize=0)
    bass = sorted((n.start, n.pitch % 12) for n in notes if n.track == "bass")
    assert bass[0] == (0.0, 2)          # D on 1
    assert bass[1] == (1.5, 5)          # F on the "and" of 2
    assert bass[2] == (3.0, 0)          # C (fifth of F) on 4
    keys_starts = sorted({n.start for n in notes if n.track == "keys"})
    assert keys_starts == [0.0, 1.5]
    assert all(n.end <= 4 for n in notes if n.track == "keys")
    kicks = sorted(n.start for n in notes if n.track == "drums" and n.pitch == 36)
    assert kicks == [0.0, 1.5]
