"""AI denoise wrappers: audio-separator (music) and deep-filter (speech).

The external programs are replaced by small fakes (no model download), except test_speech_real, which runs
the real DeepFilterNet binary when it is installed or already downloaded.
"""

import shutil
import stat
import sys

import numpy as np
import pytest
import soundfile as sf

from backlinegen import denoise

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")

FAKE_SEPARATOR = r'''#!{py}
import sys, pathlib, soundfile as sf
a = sys.argv[1:]
src, out = pathlib.Path(a[0]), pathlib.Path(a[a.index("--output_dir") + 1])
if pathlib.Path(sys.argv[0]).with_suffix(".fail").exists():
    sys.stderr.write("  0%|  | 0/7 [00:00<?, ?it/s]\rTraceback ...\nRuntimeError: MPS backend out of memory\n")
    sys.exit(1)
sys.stderr.write(" 43%|####   | 3/7 [00:12<00:16,  4.1s/it]\r100%|#######| 7/7 [00:29<00:00,  4.2s/it]\n")
assert a[a.index("--normalization") + 1] == "1.0"
x, sr = sf.read(src, always_2d=True)
assert sr == 44100 and x.shape[1] == 2
if abs(x).max() > 1.0:   # like audio-separator --normalization 1.0: scales down, never restores
    x = x / abs(x).max()
out.mkdir(parents=True, exist_ok=True)
model = a[a.index("-m") + 1]
sf.write(out / f"{{src.stem}}_(dry)_{{model[:-5]}}.wav", x * 0.5, sr)     # "clean" = half
sf.write(out / f"{{src.stem}}_(other)_{{model[:-5]}}.wav", x * 0.5, sr)
pathlib.Path(sys.argv[0]).with_suffix(".calls").open("a").write(model + "\n")
'''

FAKE_DEEP_FILTER = r'''#!{py}
import sys, pathlib, soundfile as sf
a = sys.argv[1:]
assert "-D" in a
out = pathlib.Path(a[a.index("-o") + 1]); src = pathlib.Path(a[-1])
x, sr = sf.read(src, always_2d=True)
assert sr == 48000
out.mkdir(parents=True, exist_ok=True)
sf.write(out / src.name, x[:-1440] * 0.25, sr)   # like the real one: 30 ms short at the end
pathlib.Path(sys.argv[0]).with_suffix(".args").write_text(" ".join(a))
'''


def _script(path, text):
    path.write_text(text.format(py=sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _noisy(path, sr, channels, seconds=3.0, amp=0.3):
    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * sr)) / sr
    chirp = np.sin(2 * np.pi * (100 * t + 600 * t ** 2))  # 100 Hz -> 3.7 kHz: no periodic match at a wrong lag
    x = amp * chirp[:, None] + rng.normal(0, 0.01, (len(t), channels))
    sf.write(path, x.astype(np.float32), sr, subtype="FLOAT")
    return x


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    sep = _script(tmp_path / "audio-separator", FAKE_SEPARATOR)
    dfn = _script(tmp_path / "deep-filter", FAKE_DEEP_FILTER)
    monkeypatch.setenv("BACKLINEGEN_AUDIO_SEPARATOR", str(sep))
    monkeypatch.setenv("BACKLINEGEN_DEEP_FILTER", str(dfn))
    monkeypatch.setattr(denoise, "CACHE", tmp_path / "cache")
    return sep, dfn


@pytest.mark.parametrize("sr,channels", [(44100, 2), (48000, 1), (22050, 1)])
def test_music_keeps_rate_channels_length_and_caches(tmp_path, fakes, sr, channels):
    src = tmp_path / "my song (live).wav"
    x = _noisy(src, sr, channels)
    dst = denoise.default_output(src)
    assert dst.name == "my_song_(live)_denoised.wav"
    logs = []
    r = denoise.denoise_music(src, dst, "aggressive", log=logs.append)
    assert any("denoising: 100% (7/7" in m for m in logs)
    y, ysr = sf.read(r["output"], always_2d=True)
    assert ysr == sr and y.shape == x.shape
    db = lambda v: 20 * np.log10(np.sqrt(np.mean(v ** 2)) + 1e-12)
    # same level and timing; the resampling round trip (to the model's 44.1 kHz) only loses noise above 22 kHz
    assert db(y - 0.5 * x) < db(0.5 * x) - 30
    assert sf.read(r["noise"])[0].shape[0] == len(x)
    calls = fakes[0].with_suffix(".calls")
    assert calls.read_text().split() == [denoise.MUSIC_MODELS["aggressive"]]
    assert denoise.denoise_music(src, dst, "aggressive", log=lambda m: None)["cached"]
    assert len(calls.read_text().split()) == 1
    denoise.denoise_music(src, dst, "normal", log=lambda m: None)  # other model -> runs again
    assert len(calls.read_text().split()) == 2


def test_music_keeps_level_of_hot_input(tmp_path, fakes):
    """Decoded mp3s often peak above 0 dBFS; the level must survive audio-separator's peak scaling."""
    src = tmp_path / "hot.wav"
    x = _noisy(src, 44100, 1, 2.0, amp=1.5)
    r = denoise.denoise_music(src, tmp_path / "hot_denoised.wav", log=lambda m: None)
    y, _ = sf.read(r["output"])
    assert np.abs(y).max() > 0.74  # 0.5 * 1.5: not clipped, not scaled down
    assert np.allclose(y, 0.5 * x[:, 0], atol=1e-4)


def test_music_errors(tmp_path, fakes, monkeypatch):
    src = tmp_path / "a.wav"
    _noisy(src, 44100, 1)
    with pytest.raises(ValueError, match="strength"):
        denoise.denoise_music(src, tmp_path / "b.wav", "max")
    with pytest.raises(ValueError, match="differ"):
        denoise.denoise_music(src, src)
    fakes[0].with_suffix(".fail").touch()
    with pytest.raises(RuntimeError, match="MPS backend out of memory") as e:
        denoise.denoise_music(src, tmp_path / "b.wav", log=lambda m: None)
    assert "it/s]" not in str(e.value)  # progress bars are not part of the error
    fakes[0].with_suffix(".fail").unlink()
    monkeypatch.setenv("BACKLINEGEN_AUDIO_SEPARATOR", "")
    monkeypatch.setattr(denoise.shutil, "which", lambda name: None)
    monkeypatch.setattr(denoise.pathlib.Path, "home", lambda: tmp_path)
    if not any((d / "audio-separator").exists() for d in (denoise.pathlib.Path("/opt/homebrew/bin"),
                                                         denoise.pathlib.Path("/usr/local/bin"))):
        with pytest.raises(RuntimeError, match="uv tool install"):
            denoise.denoise_music(src, tmp_path / "b.wav")


def test_speech_options_length_and_noise_file(tmp_path, fakes):
    src = tmp_path / "memo.wav"
    x = _noisy(src, 44100, 1, 2.0)
    r = denoise.denoise_speech(src, tmp_path / "memo_clean.flac", reduction_db=18, post_filter=True,
                               log=lambda m: None)
    assert "-a 18" in fakes[1].with_suffix(".args").read_text() and "--pf" in fakes[1].with_suffix(".args").read_text()
    y, sr = sf.read(r["output"])
    assert sr == 44100 and len(y) == len(x)  # padded back to the input length
    n, _ = sf.read(r["noise"])
    mid = slice(1000, len(x) - 3000)
    assert np.allclose(y[mid] + n[mid], x[mid, 0], atol=3e-3)  # noise file = input - output


def test_deep_filter_checksums_cover_all_targets():
    for target in ("aarch64-apple-darwin", "x86_64-apple-darwin", "aarch64-unknown-linux-gnu",
                   "x86_64-unknown-linux-musl", "x86_64-pc-windows-msvc.exe"):
        assert len(denoise.DFN_SHA256[target]) == 64


def _installed_deep_filter():
    try:
        return denoise.find_deep_filter(download=False)
    except RuntimeError:
        return None


@pytest.mark.skipif(not _installed_deep_filter(), reason="deep-filter not downloaded")
def test_speech_real(tmp_path):
    """Real DeepFilterNet: noise in the pauses goes down a lot, the timing stays."""
    sr = 48000
    rng = np.random.default_rng(3)
    t = np.arange(4 * sr) / sr
    voice = np.zeros_like(t)  # voiced-like bursts with harmonics at 1-1.6 s and 2.2-3 s
    for a, b in ((1.0, 1.6), (2.2, 3.0)):
        m = (t >= a) & (t < b)
        f0 = 140 + 20 * np.sin(2 * np.pi * 3 * t[m])
        ph = 2 * np.pi * np.cumsum(f0) / sr
        voice[m] = sum(0.1 / k * np.sin(k * ph) for k in range(1, 15)) * np.hanning(m.sum())
    noise = rng.normal(0, 0.02, len(t))
    src = tmp_path / "talk.wav"
    sf.write(src, (voice + noise).astype(np.float32), sr, subtype="FLOAT")
    r = denoise.denoise_speech(src, tmp_path / "talk_denoised.wav", log=lambda m: None)
    y, ysr = sf.read(r["output"])
    assert ysr == sr and len(y) == len(t)
    db = lambda v: 20 * np.log10(np.sqrt(np.mean(v ** 2)) + 1e-12)
    pause = slice(int(0.1 * sr), int(0.9 * sr))
    assert db(y[pause]) < db(noise[pause]) - 15
