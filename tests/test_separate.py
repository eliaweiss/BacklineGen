"""Stem separation plumbing with a fake Demucs model (no download, no inference)."""

import sys
import types

import numpy as np
import pytest
import soundfile as sf
from ai_midi_backtrack import separate as sep_mod
from ai_midi_backtrack.audio import is_url
from ai_midi_backtrack.separate import model_for, separate

SR = 8000
SOURCES = ("drums", "bass", "guitar", "other")


class FakeSeparator:
    calls = 0

    def __init__(self, model, device, shifts, progress):
        FakeSeparator.calls += 1
        self.samplerate, self.audio_channels = SR, 2

    def separate_tensor(self, wav):
        # Each stem gets an equal share of the mix, so the stems add up to the input.
        return wav, {k: wav * (1.5 / len(SOURCES)) for k in SOURCES}


@pytest.fixture
def song(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "demucs.api", types.SimpleNamespace(Separator=FakeSeparator))
    monkeypatch.setitem(sys.modules, "demucs", types.ModuleType("demucs"))
    t = np.arange(SR) / SR
    x = np.stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 330 * t)], 1).astype(np.float32) * 0.8
    path = tmp_path / "song.wav"
    sf.write(path, x, SR)
    FakeSeparator.calls = 0
    return path


def test_all_stems_written_and_cached(song, tmp_path):
    out = tmp_path / "stems"
    paths = separate(song, out, model="fake", log=lambda m: None)
    assert set(paths) == set(SOURCES)
    total = sum(sf.read(p)[0] for p in paths.values())
    peak = max(np.abs(sf.read(p)[0]).max() for p in paths.values())
    assert peak < 1.0  # no stem clips
    x = sf.read(song)[0]
    np.testing.assert_allclose(total / np.abs(total).max(), x / np.abs(x).max(), atol=1e-3)  # one shared gain
    again = separate(song, out, model="fake", log=lambda m: None)
    assert again == paths and FakeSeparator.calls == 1  # second call hits the cache


def test_two_stems_is_stem_plus_rest(song, tmp_path):
    paths = separate(song, tmp_path / "two", model="fake", two_stems="guitar", prefix="song_", log=lambda m: None)
    assert set(paths) == {"guitar", "no_guitar"}
    assert paths["guitar"].name == "song_guitar.wav"
    g, rest = sf.read(paths["guitar"])[0], sf.read(paths["no_guitar"])[0]
    np.testing.assert_allclose(rest, 3 * g, atol=1e-3)  # 3 other stems, each equal to guitar


def test_unknown_stem_fails(song, tmp_path):
    with pytest.raises(SystemExit):
        separate(song, tmp_path / "x", model="htdemucs", two_stems="guitar", log=lambda m: None)


def test_model_choice_and_urls():
    assert model_for("guitar") == model_for("piano") == "htdemucs_6s"
    assert model_for("vocals") == "htdemucs_ft"
    assert is_url("https://youtu.be/abc") and not is_url("song.mp3")
    assert set(sep_mod.MODELS["htdemucs_6s"]) >= {"guitar", "piano", "vocals"}
