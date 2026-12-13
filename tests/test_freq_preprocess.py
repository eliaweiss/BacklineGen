"""Native C frequency analysis (clang -O3) and FFmpeg preprocessing."""

import shutil

import numpy as np
import pytest
import soundfile as sf

from backlinegen import freq
from backlinegen.preprocess import info, preprocess, quiet_parts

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


def _db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-12)


def _hissy_song(path, sr=44100, seconds=10):
    """Coloured hiss (-40 dBFS) all along, plucked notes 2-7 s, a faint ringing tail 7-8.5 s."""
    rng = np.random.default_rng(0)
    n = seconds * sr
    t = np.arange(n) / sr
    spec = np.fft.rfft(rng.normal(0, 1, n)) * (np.fft.rfftfreq(n, 1 / sr) / 4000 + 0.2)
    hiss = np.fft.irfft(spec, n)
    hiss *= 0.01 / hiss.std()
    sig = np.zeros(n)
    m = (t >= 2) & (t < 7)
    sig[m] = np.exp(-((t[m] - 2) % 1) * 2) * (0.3 * np.sin(2 * np.pi * 220 * t[m]) + 0.15 * np.sin(2 * np.pi * 330 * t[m]))
    m = (t >= 7) & (t < 8.5)
    sig[m] = 0.02 * np.exp(-(t[m] - 7) * 2) * np.sin(2 * np.pi * 220 * t[m])
    sf.write(path, (sig + hiss).astype(np.float32), sr, subtype="FLOAT")
    return sig, sr


@pytest.mark.parametrize("sr", [22050, 44100, 48000])
def test_denoise_keeps_timing_and_length(tmp_path, sr):
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.003, 4 * sr)
    burst = int(1.5 * sr)
    x[burst:burst + 4000] += rng.normal(0, 0.3, 4000)
    src = tmp_path / "in.wav"
    sf.write(src, x.astype(np.float32), sr, subtype="FLOAT")
    for kw in ({"denoise": True}, {"noise_start_s": 3.0, "noise_duration_s": 0.8, "denoise_db": 20}):
        y, _ = sf.read(preprocess(src, tmp_path / "out.wav", **kw)["output"])
        assert len(y) == len(x)
        c = np.correlate(y[burst - 3000:burst + 7000], x[burst:burst + 4000], "valid")
        assert abs(int(np.argmax(c)) - 3000) <= 2  # afftdn's ~25 ms latency is compensated


def test_denoise_learns_from_noise_sample(tmp_path):
    sig, sr = _hissy_song(tmp_path / "song.wav")
    music = slice(int(2.2 * sr), int(6.8 * sr))

    def run(name, **kw):
        r = preprocess(tmp_path / "song.wav", tmp_path / f"{name}.wav", **kw)
        y, _ = sf.read(r["output"])
        assert len(y) == len(sig)
        return r, _db(y[int(0.2 * sr):int(1.8 * sr)]), _db(y[music] - sig[music])

    _, before_fixed, resid_fixed = run("fixed", denoise=True, denoise_db=30)
    # the sample comes after the music: the noise before it must be removed too
    r, before, resid = run("learned", noise_start_s=8.7, noise_duration_s=1.2, denoise_db=30)
    assert r["noise_sample"] == {"start_s": 8.7, "end_s": 9.9}
    assert before < -58 and resid < -58  # input hiss is -40 dBFS
    assert resid < resid_fixed - 5  # the learned profile beats the fixed noise floor inside the music
    _, before12, _ = run("gentle", noise_start_s=8.7, noise_duration_s=1.2)
    assert before12 > before + 5  # denoise_db sets the strength

    r = preprocess(tmp_path / "song.wav", tmp_path / "trim.wav", start_s=1, duration_s=7, normalize="peak",
                   noise_start_s=0.2, noise_duration_s=1.0)
    assert abs(r["info"]["duration_s"] - 7) < 0.02 and -1.6 < r["info"]["sample_peak_db"] < -0.4
    with pytest.raises(ValueError, match="too short"):
        preprocess(tmp_path / "song.wav", tmp_path / "x.wav", noise_start_s=9.9, noise_duration_s=1)
    with pytest.raises(ValueError, match="both"):
        preprocess(tmp_path / "song.wav", tmp_path / "x.wav", noise_start_s=1)


def test_quiet_parts_finds_hiss_and_rejects_notes(tmp_path):
    _hissy_song(tmp_path / "song.wav")
    sf.write(tmp_path / "pad.wav", np.concatenate([np.zeros(44100), sf.read(tmp_path / "song.wav")[0]]), 44100)
    r = quiet_parts(tmp_path / "pad.wav", 1.0, 4)
    assert r["digital_silence_s"] == pytest.approx(1.0, abs=0.06)
    good = [c for c in r["candidates"] if c["verdict"].startswith("steady broadband")]
    assert len(good) == 2
    for c in good:  # 1-3 s and 8.2-11 s of the padded file are hiss only
        s, e = c["sample_start_s"], c["sample_start_s"] + c["sample_duration_s"]
        assert (1.0 <= s and e <= 3.0) or (8.2 <= s and e <= 11.0)
        assert c["below_music_db"] > 20 and c["flatness"] > 0.3
    assert all(c["verdict"].startswith("tonal") for c in r["candidates"] if c not in good)
