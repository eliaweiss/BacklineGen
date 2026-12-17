"""Drum loops cut to the song's bars (synthetic loops: no Stable Audio 3, no beat_this)."""

import shutil

import numpy as np
import pytest
import soundfile as sf

from backlinegen import loops
from backlinegen.arrange import bar_groups

needs_rb = pytest.mark.skipif(not shutil.which("rubberband"), reason="needs rubberband")
SR = loops.SR


def synth_loop(path, beat_s=0.36, n_beats=80, cycle=8, dums=(0, 4)):
    """Hand-drum-like loop: a short high stroke on every beat, a low decaying 'dum' on `dums` of each cycle."""
    t = np.arange(int((n_beats * beat_s + 0.5) * SR)) / SR
    y = np.zeros_like(t)
    beats = 0.05 + np.arange(n_beats) * beat_s
    for i, b in enumerate(beats):
        s = int(b * SR)
        n = int(0.03 * SR)
        y[s:s + n] += 0.3 * np.random.default_rng(i).standard_normal(n) * np.hanning(n)
        if i % cycle in dums:
            m = int(0.25 * SR)
            y[s:s + m] += 0.8 * np.sin(2 * np.pi * 110 * t[:m]) * np.exp(-t[:m] / 0.08)
    sf.write(path, np.stack([y, y], 1), SR)
    return beats


def test_find_cycle_and_accent(tmp_path):
    beats = synth_loop(tmp_path / "loop.wav")
    lp = loops.analyze_loop(tmp_path / "loop.wav", 0.36, beats=beats)
    assert lp.cycle == 4  # dums on 0 and 4 of 8 = the same pattern every 4 beats
    assert lp.profile[0] == 1 and max(lp.profile[1:]) < 0.5  # the "1" is the dum
    assert lp.stretch == 1.0


def test_loop_at_double_tempo_is_subdivided(tmp_path):
    beats = synth_loop(tmp_path / "loop.wav")
    grid = loops.loop_grid(beats[::2], 0.36)  # tracker counted half time
    assert np.allclose(np.diff(grid), 0.36, atol=0.01)


@pytest.mark.parametrize("grouping", [[3, 2], [2, 2], [3, 3], [2, 2, 3]])
def test_plan_groups_start_on_strong_strokes(grouping):
    profile = np.array([1.0, 0.3, 0.25, 0.3, 0.7, 0.3, 0.2, 0.2])
    groups = [bar_groups(grouping, sum(grouping))] * 12
    plan = loops.plan(groups, profile, phase=0, n_loop_beats=80)
    first, L = 8, 8  # the first cycle is skipped
    for bar, gs in zip(plan, groups):
        assert len(bar) == sum(gs)
        assert profile[(bar[0] - first) % L] >= 0.8          # bars start on the "1"
        pos = 0
        for g in gs:
            assert profile[(bar[pos] - first) % L] >= 0.5     # every group starts on a strong stroke
            assert bar[pos:pos + g] == list(range(bar[pos], bar[pos] + g))  # and plays the loop straight on
            pos += g
        assert all(first <= b < 80 - 1 for b in bar)


def test_plan_4_4_plays_the_loop_through():
    profile = np.array([1.0, 0.3, 0.6, 0.3, 0.9, 0.3, 0.6, 0.3])
    plan = loops.plan([[2, 2]] * 4, profile, phase=0, n_loop_beats=80)
    flat = [b for bar in plan for b in bar]
    assert flat == list(range(8, 8 + 16))  # every group start is strong: no jumps


@needs_rb
def test_render_warped_lands_on_song_beats(tmp_path):
    beats = synth_loop(tmp_path / "loop.wav", n_beats=40)
    lp = loops.analyze_loop(tmp_path / "loop.wav", 0.36, beats=beats)
    rng = np.random.default_rng(0)
    song = 0.5 + np.cumsum(0.36 + rng.uniform(-0.04, 0.04, 41))  # a player who drifts
    bars = [(i, 5) for i in range(0, 35, 5)]
    plan = loops.plan([[3, 2]] * len(bars), lp.profile, lp.phase, len(lp.grid))
    out = loops.render_warped(song, bars, plan, lp.grid, lp.y, int((song[-1] + 1) * SR), tmp_path)
    import librosa

    on = librosa.onset.onset_detect(y=out.mean(1), sr=SR, units="time", hop_length=128)
    want = song[:35]
    err = np.array([np.min(np.abs(on - t)) for t in want])
    assert np.median(err) < 0.015 and np.mean(err < 0.03) > 0.9


def _fake(cycle, score, profile):
    return loops.Loop(path=None, y=None, grid=np.arange(10.0), cycle=cycle, phase=0,
                      accent=np.tile(profile, 40)[:200], score=score, stretch=1.0)


def test_choose_prefers_the_richer_pattern_over_the_clearest_repeat():
    plain4 = _fake(4, 0.98, [1, 0.2, 0.3, 0.2])
    rich8 = _fake(8, 0.92, [1, 0.3, 0.2, 0.3, 0.7, 0.3, 0.2, 0.2])
    vague8 = _fake(8, 0.64, [1, 0.3, 0.6, 0.3, 0.9, 0.3, 0.6, 0.3])
    two = _fake(2, 0.99, [1, 0.4])
    assert loops.choose([plain4, rich8, vague8, two]) == 1   # 8 beats, 2 strong, repeats clearly
    assert loops.choose([plain4, vague8, two]) == 0          # the vague 8-beat loop doesn't qualify
    assert loops.choose([None, two]) == 1                    # only a 2-beat loop: still usable
    flat4 = _fake(4, 0.88, [1, 0.9, 0.95, 0.9])               # every beat strong: no clear "1"
    assert loops.choose([flat4, plain4]) == 1
    with pytest.raises(RuntimeError):
        loops.choose([None, None])


def test_loop_prompt():
    assert loops.loop_prompt("Persian tombak and daf", 166.7) == \
        "Persian tombak and daf percussion loop, 167 BPM, solo hand drums, dry, no melody"
    assert loops.loop_prompt("dry funk drum kit loop.", 96) == "dry funk drum kit loop, 96 BPM, solo percussion, dry, no melody"
    assert loops.loop_prompt("anything, 6/8, 166 BPM", 120, raw=True) == "anything, 6/8, 166 BPM"
    assert loops.loop_prompt("Persian tombak and daf", 166.7, grouping=[3, 2]) == \
        "Persian tombak and daf percussion loop, 6/8, 167 BPM, solo hand drums, dry, no melody"
    assert ", 6/8" not in loops.loop_prompt("samba batucada", 100, grouping=[2, 2])
