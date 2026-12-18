"""Real-instrument samples of a part (the model is faked: it returns its input)."""

import json
import shutil

import pytest
import soundfile as sf

from backlinegen import instruments
from test_project import make_project

needs_fs = pytest.mark.skipif(not shutil.which("fluidsynth"), reason="needs fluidsynth")


def test_part_for():
    assert instruments.part_for("Hammond B3 organ with a Leslie") == "keys"
    assert instruments.part_for("fretless bass") == "bass"
    assert instruments.part_for("upright jazz bass") == "bass"
    assert instruments.part_for("bassoon") == "melody"          # not a bass
    assert instruments.part_for("real jazz drum kit, brushes") == "drums"
    assert instruments.part_for("something odd") == "keys"      # anything else: the chord part


def test_source_for():
    assert instruments.source_for("Hammond B3 organ with a Leslie") == (16, True)
    assert instruments.source_for("warm Rhodes electric piano") == (4, False)
    assert instruments.source_for("lush string section") == (48, True)
    assert instruments.source_for("something odd") == (0, False)
    assert instruments.source_for("fretless bass", "bass") == (35, False)
    assert instruments.source_for("upright bass", "bass") == (32, False)
    assert instruments.source_for("bass", "bass") == (33, False)
    assert instruments.source_for("jazz kit", "drums") == (None, False)


def test_instrument_prompt():
    assert instruments.instrument_prompt("Hammond B3 organ.", 166.7) == \
        "Hammond B3 organ playing chords, 167 BPM, solo instrument, no drums, no melody"
    assert instruments.instrument_prompt("organ chords, gospel", 90).startswith("organ chords, gospel, 90 BPM")
    assert instruments.instrument_prompt("fretless bass", 120, "bass") == \
        "fretless bass playing a bass line, 120 BPM, solo bass, no drums, no melody"
    assert instruments.instrument_prompt("jazz drum kit with brushes", 120, "drums") == \
        "jazz drum kit with brushes playing a groove, 120 BPM, drums only, no melody"


@pytest.fixture
def fake_sa3(monkeypatch):
    seen = {"jobs": [], "src": None}

    def run(jobs, log=print):  # "re-play" = copy the source
        seen["jobs"].extend(jobs)
        seen["src"] = sf.read(jobs[0]["init_audio"])
        for j in jobs:
            shutil.copyfile(j["init_audio"], j["out"])

    monkeypatch.setattr(instruments, "run_sa3", run)
    return seen


@needs_fs
def test_samples_are_written_and_project_unchanged(tmp_path, fake_sa3):
    p = make_project(tmp_path)
    before = (p.dir / "settings.json").read_text() if (p.dir / "settings.json").exists() else None
    r = instruments.instrument_sample(p, "Hammond organ", 2, 4, log=lambda m: None)
    assert [j["init_noise_level"] for j in fake_sa3["jobs"]] == [0.3, 0.4]
    x, sr = fake_sa3["src"]
    assert sr == 44100 and abs(len(x) / sr - (r["time_s"][1] - r["time_s"][0])) < 0.01
    assert r["part"] == "keys" and len(r["files"]) == 3 and r["source_program"] == 16 and r["held_chords"]
    for f in r["files"]:
        assert len(sf.read(f["mix"])[0]) > 0
    assert json.loads((p.dir / "samples" / "hammond_organ_keys_bars2-4.json").read_text())["chords"] == r["chords"]
    after = (p.dir / "settings.json").read_text() if (p.dir / "settings.json").exists() else None
    assert before == after and not (p.dir / "song_backing.mid").exists()


@needs_fs
def test_bass_and_drums_parts(tmp_path, fake_sa3):
    p = make_project(tmp_path)
    r = instruments.instrument_sample(p, "fretless bass", 1, 4, log=lambda m: None)
    assert r["part"] == "bass" and r["source_program"] == 35 and "bass line" in r["prompt"]
    assert any("headphones" in n for n in r["notes"])
    r = instruments.instrument_sample(p, "jazz drum kit", 1, 4, log=lambda m: None)
    assert r["part"] == "drums" and r["source_program"] is None and "drums only" in r["prompt"]


@needs_fs
def test_never_refuses(tmp_path, fake_sa3):
    p = make_project(tmp_path)
    n = len(p.chart())
    r = instruments.instrument_sample(p, "flute", 5, 900, strengths=(0.0, 3.0), part="tune", log=lambda m: None)
    assert r["bars"] == [5, n]                                   # bars kept within the song
    assert [j["init_noise_level"] for j in fake_sa3["jobs"]] == [0.05, 1.0]
    notes = " ".join(r["notes"])
    assert "adjusted" in notes and "within 0.05-1.0" in notes and "unknown" in notes and r["part"] == "melody"


def test_melody_instruments_play_a_melody():
    assert instruments.part_for("flute") == "melody"
    assert instruments.part_for("alto sax solo") == "melody"
    assert instruments.instrument_prompt("flute", 120, "melody") == "flute playing a melody, 120 BPM, solo instrument, no drums"


@needs_fs
def test_melody_and_recording_parts(tmp_path, fake_sa3):
    from backlinegen.arrange import bar_groups
    from backlinegen.chords import QUALITIES, parse_cell

    p = make_project(tmp_path)
    line = instruments.melody_line(p, 1, 8, "flute", seed=1)
    lay, rows = p.layout(), p.chart()
    assert line and all(73 - 1 <= n.pitch <= 88 for n in line)            # flute range around G5
    for k in range(8):                                                     # bar starts are chord tones
        b0 = lay.bars[k][0]
        c = parse_cell(rows[k]["chord"], len(bar_groups(lay.grouping, lay.bars[k][1])))[0]
        first = [n for n in line if abs(n.start - b0) < 1e-6]
        if c and first:
            assert (first[0].pitch - c.root) % 12 in [i % 12 for i in QUALITIES[c.quality]]
    r = instruments.instrument_sample(p, "flute", 1, 4, log=lambda m: None)
    assert r["part"] == "melody" and r["source_program"] == 73 and "melody" in r["prompt"]
    r = instruments.instrument_sample(p, "flute", 1, 4, part="recording", log=lambda m: None)
    assert r["part"] == "recording" and r["source_program"] is None
