"""Audio inspection and preprocessing with FFmpeg / ffprobe.

info()        format, duration, sample rate, channels, loudness (EBU R128), peak, clipping
preprocess()  one FFmpeg pass: trim, mono, resample, high/low-pass, denoise, gain,
              pitch shift (cents, e.g. tuning correction), tempo, loudness/peak normalisation, fades
              Denoise can learn its noise profile from a sample of the file (a stretch of hiss only).
quiet_parts() candidate noise samples: the quietest steady stretches, with how noise-like they are
"""

import json
import math
import pathlib
import re
import subprocess

import numpy as np

from .audio import decode, require

HINT = "Install it, e.g. `brew install ffmpeg` or `apt install ffmpeg`."
MIN_NOISE_SAMPLE_S = 0.25


def probe(path: str | pathlib.Path) -> dict:
    require("ffprobe", HINT)
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "format=duration,bit_rate,format_name:stream=codec_name,sample_rate,channels,bits_per_sample",
                          "-select_streams", "a:0", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    d = json.loads(out)
    st = (d.get("streams") or [{}])[0]
    fm = d.get("format", {})
    return {"path": str(path), "format": fm.get("format_name"), "codec": st.get("codec_name"),
            "duration_s": round(float(fm.get("duration", 0) or 0), 3),
            "sample_rate": int(st.get("sample_rate", 0) or 0), "channels": int(st.get("channels", 0) or 0),
            "bit_rate": int(fm.get("bit_rate", 0) or 0)}


def loudness(path: str | pathlib.Path) -> dict:
    """EBU R128 loudness (LUFS), true peak, loudness range, and sample peak / mean level."""
    require("ffmpeg", HINT)
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
                          "-af", "volumedetect,loudnorm=print_format=json", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    out = {}
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", err, re.S)
    if m:
        j = json.loads(m.group(0))
        out.update({"integrated_lufs": float(j["input_i"]), "true_peak_dbtp": float(j["input_tp"]),
                    "loudness_range_lu": float(j["input_lra"])})
    for key, name in (("max_volume", "sample_peak_db"), ("mean_volume", "mean_db")):
        mm = re.search(rf"{key}: (-?[\d.]+|-inf) dB", err)
        if mm:
            out[name] = float(mm.group(1)) if mm.group(1) != "-inf" else -math.inf
    out["clipping_risk"] = out.get("sample_peak_db", -99) >= -0.1
    return out


def info(path: str | pathlib.Path) -> dict:
    return {**probe(path), **loudness(path)}


def _ffmpeg_io(src: pathlib.Path, trim: list[str], filters: list[str], noise: tuple[int, int] | None) -> list[str]:
    """Input and filter arguments. With a noise sample (start, end sample of src) the sample is decoded as
    a second input and put in front of the audio, so the denoiser learns from it before the audio starts."""
    if noise is None:
        return [*trim, "-i", str(src), *(["-af", ",".join(filters)] if filters else [])]
    a, b = noise
    graph = (f"[1:a]atrim=start_sample={a}:end_sample={b},asetpts=PTS-STARTPTS[nz];"
             f"[nz][0:a]concat=n=2:v=0:a=1,{','.join(filters)}")
    return [*trim, "-i", str(src), "-i", str(src), "-filter_complex", graph]


def _measure(src: pathlib.Path, trim: list[str], filters: list[str], noise: tuple[int, int] | None = None) -> dict:
    """Loudness of src after trimming and the given filters (first pass of normalisation)."""
    io = _ffmpeg_io(src, trim, [*filters, "volumedetect", "loudnorm=print_format=json"], noise)
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *io, "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    j = json.loads(re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", err, re.S).group(0))
    peak = re.search(r"max_volume: (-?[\d.]+) dB", err)
    if j["input_i"] in ("-inf", "inf") or not peak:
        raise ValueError("audio is silent; nothing to normalise")
    return {"integrated_lufs": float(j["input_i"]), "true_peak_dbtp": float(j["input_tp"]),
            "sample_peak_db": float(peak.group(1))}


def _atempo_chain(factor: float) -> list[str]:
    """atempo only accepts 0.5..2.0 per instance: chain it."""
    parts = []
    while factor > 2.0:
        parts.append("atempo=2.0")
        factor /= 2.0
    while factor < 0.5:
        parts.append("atempo=0.5")
        factor /= 0.5
    parts.append(f"atempo={factor:.6f}")
    return parts


def _denoise_chain(sr: int, strength_db: float | None, floor_db: float | None, sample_len: int | None) -> list[str]:
    """afftdn with its latency removed. afftdn delays the audio by two hops (2 * sr // 80 samples, ~25 ms)
    and drops that much from the end: pad the end, then trim the delay off the start.
    sample_len: a noise sample of that many samples is in front of the audio; learn the noise profile from
    it (afftdn 'sample noise' mode), then cut it off."""
    lat = 2 * (sr // 80)
    opts = [f"nr={min(97.0, max(0.01, float(strength_db if strength_db is not None else 12))):g}"]
    if floor_db is not None or not sample_len:
        opts.append(f"nf={min(-20.0, max(-80.0, float(floor_db if floor_db is not None else -25))):g}")
    chain = [f"apad=pad_len={lat}"]
    if sample_len:
        chain.append(f"asendcmd=c='0 afftdn sn start; {sample_len / sr:.6f} afftdn sn stop'")
    return [*chain, "afftdn=" + ":".join(opts), f"atrim=start_sample={lat + (sample_len or 0)}", "asetpts=PTS-STARTPTS"]


def preprocess(src: str | pathlib.Path, dst: str | pathlib.Path, *, start_s: float | None = None,
               duration_s: float | None = None, mono: bool = False, sample_rate: int | None = None,
               highpass_hz: float | None = None, lowpass_hz: float | None = None, denoise: bool = False,
               denoise_db: float | None = None, noise_floor_db: float | None = None,
               noise_start_s: float | None = None, noise_duration_s: float | None = None,
               gain_db: float | None = None, pitch_cents: float | None = None, tempo: float | None = None,
               normalize: str | None = None, target_lufs: float = -16.0,
               fade_in_s: float | None = None, fade_out_s: float | None = None) -> dict:
    """Runs one FFmpeg pass and returns {output, filters, command, info}.

    denoise: FFT denoiser (afftdn). denoise_db: how much to reduce the noise (default 12 dB; 6 gentle,
               20-30 strong, more sounds watery). noise_floor_db: noise level to remove without a sample
               (-80..-20, default -25). noise_start_s + noise_duration_s: a stretch of the file (its own time,
               before start_s trimming) with only the noise (hiss, hum, room) - the denoiser learns the
               noise spectrum from it and removes it from the whole output. Setting them enables denoise.
    normalize: None | "loudness" (integrated EBU R128 loudness to target_lufs, true peak kept <= -1.5 dBTP)
               | "peak" (sample peak to -1 dBFS). Two passes, linear gain (no dynamic compression).
    pitch_cents: shift pitch without changing tempo (e.g. +25 to correct a guitar tuned 25 cents flat).
    tempo: speed factor without changing pitch (1.0 = unchanged). Changes the timing of the recording.
    The output format follows dst's extension (.wav 16-bit PCM, .flac, .mp3 192k).
    """
    require("ffmpeg", HINT)
    src, dst = pathlib.Path(src), pathlib.Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("output must differ from the input")
    meta = probe(src)
    sr_in = meta["sample_rate"] or 44100
    noise = None
    if noise_start_s is not None or noise_duration_s is not None:
        if noise_start_s is None or not noise_duration_s:
            raise ValueError("a noise sample needs both noise_start_s and noise_duration_s")
        ns = max(0.0, float(noise_start_s))
        ne = min(ns + float(noise_duration_s), meta["duration_s"] or math.inf)
        if ne - ns < MIN_NOISE_SAMPLE_S:
            raise ValueError(f"noise sample {ns:g}-{ne:g}s is too short (need at least {MIN_NOISE_SAMPLE_S} s "
                             f"inside the file, which is {meta['duration_s']:g} s long; 1-3 s is best)")
        noise = (round(ns * sr_in), round(ne * sr_in))
        denoise = True
    filters = []
    if highpass_hz:
        filters.append(f"highpass=f={float(highpass_hz):g}")
    if lowpass_hz:
        filters.append(f"lowpass=f={float(lowpass_hz):g}")
    if denoise or denoise_db is not None or noise_floor_db is not None:
        filters += _denoise_chain(sr_in, denoise_db, noise_floor_db, noise and noise[1] - noise[0])
    if pitch_cents:
        r = 2 ** (float(pitch_cents) / 1200)
        filters += [f"asetrate={sr_in * r:.3f}", f"aresample={sr_in}", *_atempo_chain(1 / r)]
    if tempo and abs(float(tempo) - 1.0) > 1e-6:
        filters += _atempo_chain(float(tempo))
    if gain_db:
        filters.append(f"volume={float(gain_db):g}dB")
    trim = (["-ss", f"{float(start_s):g}"] if start_s else []) + (["-t", f"{float(duration_s):g}"] if duration_s else [])
    if normalize in ("loudness", "peak"):
        # Two passes: measure the processed (trimmed/filtered) stream, then apply one linear gain.
        m = _measure(src, trim, filters, noise)
        if normalize == "loudness":
            g = float(target_lufs) - m["integrated_lufs"]
            g = min(g, -1.5 - m["true_peak_dbtp"])  # keep true peak <= -1.5 dBTP
        else:
            g = -1.0 - m["sample_peak_db"]
        filters.append(f"volume={g:.2f}dB")
    elif normalize not in (None, "", "none"):
        raise ValueError("normalize must be 'loudness', 'peak' or None")
    length = duration_s if duration_s else max(0.0, meta["duration_s"] - (start_s or 0))
    if tempo:
        length /= float(tempo)
    if fade_in_s:
        filters.append(f"afade=t=in:st=0:d={float(fade_in_s):g}")
    if fade_out_s:
        filters.append(f"afade=t=out:st={max(0.0, length - float(fade_out_s)):.3f}:d={float(fade_out_s):g}")

    cmd = ["ffmpeg", "-y", "-v", "error", *_ffmpeg_io(src, trim, filters, noise), "-vn"]
    if mono:
        cmd += ["-ac", "1"]
    if sample_rate:
        cmd += ["-ar", str(int(sample_rate))]
    ext = dst.suffix.lower()
    cmd += {".wav": ["-c:a", "pcm_s16le"], ".flac": ["-c:a", "flac"], ".mp3": ["-c:a", "libmp3lame", "-b:a", "192k"]
            }.get(ext, [])
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd.append(str(dst))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {res.stderr.strip()[-500:]}")
    out = {"output": str(dst), "filters": filters, "command": " ".join(cmd), "info": info(dst)}
    if noise:
        out["noise_sample"] = {"start_s": round(noise[0] / sr_in, 3), "end_s": round(noise[1] / sr_in, 3)}
    return out


def _flatness_centroid(seg: np.ndarray, sr: int, n: int = 4096) -> tuple[float, float]:
    """Spectral flatness (200 Hz-16 kHz) and centroid of the average power spectrum of seg.
    Averaged hiss is close to flat (flatness ~0.3-1); ringing notes or hum give sharp peaks (< ~0.15)."""
    if len(seg) < n:
        seg = np.pad(seg, (0, n - len(seg)))
    hop = max(n // 2, (len(seg) - n) // 200 or n // 2)
    w = np.hanning(n)
    spec = np.mean([np.abs(np.fft.rfft(seg[i:i + n] * w)) ** 2 for i in range(0, len(seg) - n + 1, hop)], 0)
    f = np.fft.rfftfreq(n, 1 / sr)
    band = (f >= 200) & (f <= min(16000, sr / 2 - 1))
    p = spec[band] + 1e-20
    flat = float(np.exp(np.mean(np.log(p))) / np.mean(p))
    cen = float(np.sum(f[band] * p) / np.sum(p))
    return flat, cen


def quiet_parts(path: str | pathlib.Path, min_duration_s: float = 1.0, count: int = 5, sr: int = 44100) -> dict:
    """The quietest steady stretches of a file: candidates for a noise sample (hiss only, no playing).

    Each candidate: start/end of the quiet region, its quietest min_duration_s window (sample_start_s,
    sample_duration_s: the suggested noise sample), RMS and peak (dBFS), how far below the music it is,
    steadiness (std of the 50 ms levels, dB), spectral flatness and centroid, and a verdict. Digital silence
    (below -90 dBFS) is skipped: there is no noise to learn from it.
    """
    y = decode(path, sr, 1)[:, 0].astype(np.float64)
    hop = int(0.05 * sr)
    nf = len(y) // hop
    if nf < 2:
        raise ValueError("file too short")
    e = np.mean(y[:nf * hop].reshape(nf, hop) ** 2, 1)
    db = 10 * np.log10(e + 1e-20)
    silent = db < -90
    music_db = float(np.percentile(db[~silent], 95)) if (~silent).any() else -120.0
    w = max(1, min(nf, int(round(min_duration_s / 0.05))))
    ce, cs = np.concatenate([[0], np.cumsum(e)]), np.concatenate([[0], np.cumsum(silent)])
    win_db = 10 * np.log10((ce[w:] - ce[:-w]) / w + 1e-20)
    win_db[(cs[w:] - cs[:-w]) > 0] = np.inf  # windows touching digital silence
    taken = np.zeros(nf, bool)
    out = []
    for i in np.argsort(win_db, kind="stable"):
        if len(out) >= count or not np.isfinite(win_db[i]):
            break
        if taken[i:i + w].any():
            continue
        a, b, lim = int(i), int(i + w), win_db[i] + 3.0  # grow while the level stays within 3 dB
        while a > 0 and not taken[a - 1] and not silent[a - 1] and db[a - 1] <= lim and b - a < 200:
            a -= 1
        while b < nf and not taken[b] and not silent[b] and db[b] <= lim and b - a < 200:
            b += 1
        taken[a:b] = True
        seg = y[a * hop:b * hop]
        rms = 10 * np.log10(np.mean(seg ** 2) + 1e-20)
        steady = float(np.std(db[a:b]))
        flat, cen = _flatness_centroid(seg, sr)
        if flat < 0.12:
            verdict = "tonal: notes ringing or hum - not plain hiss"
        elif steady > 3.0:
            verdict = "level moves: may contain playing, breaths or clicks"
        elif music_db - rms < 15:
            verdict = "not much quieter than the music - probably not a noise-only stretch"
        else:
            verdict = "steady broadband noise - good noise sample"
        out.append({"start_s": round(a * 0.05, 2), "end_s": round(b * 0.05, 2), "duration_s": round((b - a) * 0.05, 2),
                    "sample_start_s": round(i * 0.05, 2), "sample_duration_s": round(w * 0.05, 2),  # quietest core
                    "rms_db": round(float(rms), 1), "peak_db": round(float(20 * np.log10(np.max(np.abs(seg)) + 1e-12)), 1),
                    "below_music_db": round(music_db - float(rms), 1), "steadiness_db": round(steady, 1),
                    "flatness": round(flat, 3), "centroid_hz": round(cen), "verdict": verdict})
    return {"duration_s": round(len(y) / sr, 2), "music_level_db": round(music_db, 1),
            "digital_silence_s": round(float(silent.sum()) * 0.05, 2), "candidates": out}
