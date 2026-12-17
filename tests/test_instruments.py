"""Real-instrument samples of the chords (the model is faked: it returns its input)."""

import json
import shutil

import pytest
import soundfile as sf

from backlinegen import instruments
from test_project import make_project


def test_source_for():
    assert instruments.source_for("Hammond B3 organ with a Leslie") == (16, True)
    assert instruments.source_for("warm Rhodes electric piano") == (4, False)
    assert instruments.source_for("lush string section") == (48, True)
    assert instruments.source_for("something odd") == (0, False)


def test_instrument_prompt():
    assert instruments.instrument_prompt("Hammond B3 organ.", 166.7) == \
        "Hammond B3 organ playing chords, 167 BPM, solo instrument, no drums, no melody"
    assert instruments.instrument_prompt("organ chords, gospel", 90).startswith("organ chords, gospel, 90 BPM")


def test_bar_range_is_checked(tmp_path):
    p = make_project(tmp_path)
    with pytest.raises(ValueError):
        instruments.instrument_sample(p, "organ", 5, 3)
    with pytest.raises(ValueError):
        instruments.instrument_sample(p, "organ", 1, 8, strengths=(0.0,))


@pytest.mark.skipif(not shutil.which("fluidsynth"), reason="needs fluidsynth")
def test_samples_are_written_and_project_unchanged(tmp_path, monkeypatch):
    p = make_project(tmp_path)
    jobs_seen, src = [], {}

    def fake_sa3(jobs, log=print):  # "re-play" = copy the source
        jobs_seen.extend(jobs)
        src["x"], src["sr"] = sf.read(jobs[0]["init_audio"])
        for j in jobs:
            shutil.copyfile(j["init_audio"], j["out"])

    monkeypatch.setattr(instruments, "run_sa3", fake_sa3)
    before = (p.dir / "settings.json").read_text() if (p.dir / "settings.json").exists() else None
    r = instruments.instrument_sample(p, "Hammond organ", 2, 4, log=lambda m: None)
    assert [j["init_noise_level"] for j in jobs_seen] == [0.3, 0.4]
    x, sr = src["x"], src["sr"]
    assert sr == 44100 and abs(len(x) / sr - (r["time_s"][1] - r["time_s"][0])) < 0.01
    assert len(r["files"]) == 3 and r["source_program"] == 16 and r["held_chords"]
    for f in r["files"]:
        y, _ = sf.read(f["mix"])
        assert len(y) > 0
    assert json.loads((p.dir / "samples" / "hammond_organ_bars2-4.json").read_text())["chords"] == r["chords"]
    after = (p.dir / "settings.json").read_text() if (p.dir / "settings.json").exists() else None
    assert before == after and not (p.dir / "song_backing.mid").exists()
