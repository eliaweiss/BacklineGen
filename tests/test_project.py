"""Project layout with re-sync points, irregular bars, and the diagnose report (synthetic, no models)."""

import json

import mido
import numpy as np
import soundfile as sf

from backlinegen.arrange import bar_groups
from backlinegen.audio import fingerprint
from backlinegen.diagnose import diagnose, format_report
from backlinegen.project import Project

SR = 22050


def make_project(tmp_path, beat_s=0.5, n_beats=96, chords=None, slip_at=None):
    """A click track with chord segments; optional `slip_at` beat where 2 extra beats are inserted."""
    beats = np.arange(n_beats) * beat_s + 0.25
    prog = chords or ["A:min", "D:min", "C:maj", "G:maj"]  # one chord per 4-beat bar
    segs, downbeats, b, k = [], [], 0, 0
    while b < n_beats:
        length = 4 + (2 if slip_at is not None and b <= slip_at < b + 4 else 0)  # one 6-beat bar
        e = min(n_beats - 1, b + length)
        segs.append([float(beats[b]), float(beats[e]), prog[k % len(prog)]])
        downbeats.append(b)
        b, k = b + length, k + 1
    y = np.zeros(int((beats[-1] + 1) * SR), np.float32)
    for i, t in enumerate(beats):
        s = int(t * SR)
        y[s:s + 400] += (0.9 if i in downbeats else 0.4) * np.hanning(400)  # accent on the music's "1"
    wav = tmp_path / "song.wav"
    sf.write(wav, y, SR)
    d = tmp_path / "song_backline"
    d.mkdir()
    (d / "project.json").write_text(json.dumps({"input": str(wav), "source": str(wav), "name": "song",
                                                "isolate": None}))
    (d / "analysis.json").write_text(json.dumps({"source": fingerprint(wav), "beats": beats.tolist(),
                                                 "downbeats": beats[::4].tolist(), "segments": segs}))
    return Project(d, log=lambda m: None)


def test_bar_groups():
    assert bar_groups([3, 2], 5) == [3, 2]
    assert bar_groups([3, 2], 3) == [3]
    assert bar_groups([2, 2], 2) == [2]
    assert bar_groups([2, 2], 6) == [2, 2, 2]
    assert bar_groups([3, 2], 4) == [3, 1]


def test_resync_changes_bar_lengths(tmp_path):
    p = make_project(tmp_path)
    p.update(meter="4", phase=0, resync={"5": -2})
    bars = p.layout().bars
    assert bars[:5] == [(0, 4), (4, 4), (8, 4), (12, 2), (14, 4)]  # bar 4 shortened to 2 beats
    p.update(resync={})
    assert p.layout().bars[3] == (12, 4)


def test_chart_and_midi_with_irregular_bar(tmp_path):
    p = make_project(tmp_path)
    p.update(meter="4", phase=0, resync={"3": 2}, chord_rate="bar")
    rows = p.chart()
    assert [int(r["beats"]) for r in rows[:3]] == [4, 6, 4]
    try:  # bar 2 has 6 beats = 3 beat groups, so 2 chords is ambiguous
        p.set_chords({2: "Dm F"})
        raise AssertionError("expected a validation error")
    except ValueError:
        pass
    p.set_chords({2: "Dm F F"})
    path, n, err = p.build()
    assert n > 0 and err < 2
    ts = [(m.numerator) for m in mido.MidiFile(path).tracks[0] if m.type == "time_signature"]
    assert 6 in ts and ts[-1] == 4


def test_diagnose_finds_a_two_beat_slip(tmp_path):
    # Home chord Am every 2 bars; at beat 100 the music has one 6-beat bar, so later bars are 2 beats off.
    p = make_project(tmp_path, n_beats=160, chords=["A:min", "E:maj"], slip_at=100)
    p.update(meter="4", phase=0)
    rep = diagnose(p)
    text = format_report(rep)
    fixes = [s for s in rep["suggestions"] if s["action"] == "resync" and s["shift"] % 4 == 2]
    assert fixes and all(24 <= s["bar"] <= 28 for s in fixes), text
    p.update(resync={str(fixes[0]["bar"]): fixes[0]["shift"]})
    assert not [s for s in diagnose(p)["suggestions"] if s["action"] == "resync"], format_report(diagnose(p))


def test_downbeat_anchors_recount_beats(tmp_path):
    # Music: 4/4 with a 6-beat bar at beat 100; the tracker sees every beat.
    p = make_project(tmp_path, n_beats=160, chords=["A:min", "E:maj"], slip_at=100)
    beats = np.array(p.analyze()["beats"])
    p.update(meter="4", phase=0)
    # True downbeats from the generator: every 4 beats, +2 after the long bar.
    true_db = [beats[b] for b in list(range(0, 100, 4)) + list(range(106, 156, 4))]
    p.update(anchors=[true_db[20], true_db[28], true_db[36]])
    lay = p.layout()
    starts = [round(lay.bar_start_s(k), 2) for k in range(len(lay.bars))]
    for t in true_db[20:37]:
        assert round(t, 2) in starts  # every true downbeat between the anchors is a bar line
    assert any(length != 4 for _, length in lay.bars)  # the odd bar was absorbed
    assert "anchors" in lay.phase_method


def test_auto_reload_retries_after_a_failed_reload(tmp_path, monkeypatch):
    import importlib
    import os

    import pytest
    from mcp.server.mcpserver.exceptions import ToolError

    from backlinegen import server

    f = tmp_path / "chords.py"
    f.write_text("x = 1\n")
    monkeypatch.setattr(server, "_PKG_DIR", tmp_path)
    monkeypatch.setattr(server, "_RELOAD_ORDER", ["chords"])
    monkeypatch.setattr(server, "_mtimes", server._snapshot())
    calls = []

    def bump():
        st = f.stat()
        os.utime(f, (st.st_atime, st.st_mtime + 10))

    def broken(mod):
        calls.append("fail")
        raise SyntaxError("typo")

    def ok(mod):
        calls.append("ok")
        return mod

    server._maybe_reload()
    assert calls == []                     # nothing changed: no reload
    bump()
    monkeypatch.setattr(importlib, "reload", broken)
    with pytest.raises(ToolError):
        server._maybe_reload()             # the edit has an error: the call says so
    monkeypatch.setattr(importlib, "reload", ok)
    server._maybe_reload()                 # same files, error fixed: tries again
    assert calls == ["fail", "ok"]
    server._maybe_reload()                 # loaded: no more reloads until the next edit
    assert calls == ["fail", "ok"]
