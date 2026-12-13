"""Native C frequency analysis (clang -O3) and FFmpeg preprocessing."""

import shutil

import numpy as np
import pytest
import soundfile as sf

from backlinegen import freq
from backlinegen.preprocess import info, preprocess

pytestmark = pytest.mark.skipif(not shutil.which("clang") or not shutil.which("ffmpeg"),
                                reason="needs clang and ffmpeg")
SR = 22050


def tone(midis_amps, seconds=3.0, sr=SR, cents=0.0):
    t = np.arange(int(seconds * sr)) / sr
    f = lambda m: 440 * 2 ** ((m - 69) / 12 + cents / 1200)
    return sum(a * np.sin(2 * np.pi * f(m) * t) for m, a in midis_amps).astype(np.float32)


def test_native_spectrum_matches_numpy():
    y = np.random.default_rng(0).normal(0, 0.2, SR * 2).astype(np.float32)
    n, hop = 4096, 1024
    w = np.hanning(n + 1)[:-1]
    frames = []
    for s in range(0, len(y), hop):
        seg = np.zeros(n)
        chunk = y[s:s + n]
        seg[:len(chunk)] = chunk
        frames.append(np.abs(np.fft.rfft(seg * w)) ** 2)
        if s + n >= len(y):
            break
    ref = np.sqrt(np.mean(frames, 0)) * 2 / w.sum()
    assert np.allclose(freq.avg_spectrum(y, n, hop), ref, rtol=1e-9, atol=1e-12)


def test_tuning_peaks_and_pitch_classes():
    r = freq.analyze(tone([(45, .6), (57, .4), (60, .35), (64, .35)], cents=-30), SR)  # Am, 30 cents flat
    assert abs(r["tuning_cents"] + 30) < 3
    assert r["peaks"][0]["note"].startswith("A2")
    top = sorted(r["pitch_classes"], key=lambda k: -r["pitch_classes"][k])[:3]
    assert set(top) == {"A", "C", "E"}
    assert max(r["bass_pitch_classes"], key=r["bass_pitch_classes"].get) == "A"


def test_power_chord_has_no_third():
    r = freq.analyze(tone([(38, .6), (50, .4), (57, .35), (62, .3)]), SR)  # D5
    pc = r["pitch_classes"]
    assert pc["D"] == 1.0 and pc["A"] > 0.3 and pc["F"] < 0.1 and pc["F#"] < 0.1


def test_bands_and_brightness():
    low, high = freq.analyze(tone([(33, .5)]), SR), freq.analyze(tone([(93, .5)]), SR)  # A1 vs A6
    assert low["bands_db"]["bass"] > low["bands_db"]["presence"]
    assert high["centroid_hz"] > 10 * low["centroid_hz"]


def test_preprocess_chain(tmp_path):
    src = tmp_path / "in.wav"
    sf.write(src, np.stack([tone([(57, .05)], 6, 44100)] * 2, 1), 44100)  # quiet stereo A3
    out = preprocess(src, tmp_path / "out.wav", start_s=1, duration_s=4, mono=True, sample_rate=22050,
                     highpass_hz=60, normalize="loudness", target_lufs=-16, pitch_cents=100, fade_out_s=0.5)
    i = out["info"]
    assert i["channels"] == 1 and i["sample_rate"] == 22050 and abs(i["duration_s"] - 4) < 0.1
    assert abs(i["integrated_lufs"] + 16) < 1.5
    y, sr = sf.read(out["output"])
    r = freq.analyze(y.astype(np.float32), sr)
    assert r["peaks"][0]["note"].startswith("Bb3")  # +100 cents = one semitone up, tempo kept


def test_tempo_and_peak_normalize(tmp_path):
    src = tmp_path / "in.wav"
    sf.write(src, tone([(60, .1)], 4, 44100), 44100)
    out = preprocess(src, tmp_path / "fast.flac", tempo=2.0, normalize="peak")
    assert abs(out["info"]["duration_s"] - 2.0) < 0.1
    assert -1.6 < out["info"]["sample_peak_db"] < -0.4
    assert info(src)["clipping_risk"] is False
