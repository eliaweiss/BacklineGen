"""Audio inspection and preprocessing with FFmpeg / ffprobe.

info()        format, duration, sample rate, channels, loudness (EBU R128), peak, clipping
preprocess()  one FFmpeg pass: trim, mono, resample, high/low-pass, denoise, gain,
              pitch shift (cents, e.g. tuning correction), tempo, loudness/peak normalisation, fades
"""

import json
import math
import pathlib
import re
import subprocess

from .audio import require

HINT = "Install it, e.g. `brew install ffmpeg` or `apt install ffmpeg`."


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


def _measure(src: pathlib.Path, trim: list[str], filters: list[str]) -> dict:
    """Loudness of src after trimming and the given filters (first pass of normalisation)."""
    af = ",".join([*filters, "volumedetect", "loudnorm=print_format=json"])
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *trim, "-i", str(src), "-af", af, "-f", "null", "-"],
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


def preprocess(src: str | pathlib.Path, dst: str | pathlib.Path, *, start_s: float | None = None,
               duration_s: float | None = None, mono: bool = False, sample_rate: int | None = None,
               highpass_hz: float | None = None, lowpass_hz: float | None = None, denoise: bool = False,
               gain_db: float | None = None, pitch_cents: float | None = None, tempo: float | None = None,
               normalize: str | None = None, target_lufs: float = -16.0,
               fade_in_s: float | None = None, fade_out_s: float | None = None) -> dict:
    """Runs one FFmpeg pass and returns {output, filters, command, info}.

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
    filters = []
    if highpass_hz:
        filters.append(f"highpass=f={float(highpass_hz):g}")
    if lowpass_hz:
        filters.append(f"lowpass=f={float(lowpass_hz):g}")
    if denoise:
        filters.append("afftdn=nf=-25")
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
        m = _measure(src, trim, filters)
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

    cmd = ["ffmpeg", "-y", "-v", "error", *trim, "-i", str(src), "-vn"]
    if filters:
        cmd += ["-af", ",".join(filters)]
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
    return {"output": str(dst), "filters": filters, "command": " ".join(cmd), "info": info(dst)}
