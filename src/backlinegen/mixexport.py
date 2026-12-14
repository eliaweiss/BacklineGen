"""Mixdown to a stereo file, of a multi-lane file (e.g. the split file: recording | backing; one lane
per channel) or of several files played together (one lane per file, mono or stereo).

Matches the player's Web Audio mixer, so the export sounds like what was heard: volume, mute, solo
and the StereoPannerNode pan law - for a mono lane equal-power: L = cos(x*pi/2), R = sin(x*pi/2),
x = (pan+1)/2; for a stereo lane a balance that keeps both channels at centre (see _pan_stereo).
Rendered from the original full-quality files, at the original speed.
"""

import hashlib
import json
import math
import pathlib
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from .audio import decode, require
from .preprocess import probe

FORMATS = ("wav", "flac", "mp3")


@dataclass
class Lane:
    volume: float = 1.0   # 0 .. 1.5
    pan: float = 0.0      # -1 (left) .. 1 (right)
    mute: bool = False
    solo: bool = False

    @classmethod
    def parse(cls, d: dict | None) -> "Lane":
        d = d or {}
        vol = float(d.get("volume", d.get("vol", 1.0)))
        if vol > 1.5 + 1e-9 or vol < 0:  # allow percent values (0-150) from people/models
            vol = vol / 100 if 1.5 < vol <= 150 else max(0.0, min(1.5, vol))
        pan = float(d.get("pan", 0.0))
        if abs(pan) > 1:
            pan = pan / 100 if abs(pan) <= 100 else math.copysign(1.0, pan)
        return cls(volume=max(0.0, min(1.5, vol)), pan=max(-1.0, min(1.0, pan)),
                   mute=bool(d.get("mute", False)), solo=bool(d.get("solo", False)))


def lane_gains(lanes: list[Lane]) -> np.ndarray:
    """(n_lanes, 2) gains into the left and right output."""
    any_solo = any(l.solo for l in lanes)
    g = np.zeros((len(lanes), 2))
    for i, l in enumerate(lanes):
        if l.mute or (any_solo and not l.solo):
            continue
        x = (l.pan + 1) / 2
        g[i] = [l.volume * math.cos(x * math.pi / 2), l.volume * math.sin(x * math.pi / 2)]
    return g


def describe(lanes: list[Lane], names: list[str]) -> str:
    any_solo = any(l.solo for l in lanes)
    parts = []
    for n, l in zip(names, lanes):
        if l.mute or (any_solo and not l.solo):
            parts.append(f"{n} off")
        else:
            side = "C" if abs(l.pan) < 0.005 else (f"L{round(-l.pan * 100)}" if l.pan < 0 else f"R{round(l.pan * 100)}")
            parts.append(f"{n} {round(l.volume * 100)}% {side}")
    return ", ".join(parts)


def _audible(lanes: list[Lane]) -> list[bool]:
    any_solo = any(l.solo for l in lanes)
    return [not (l.mute or (any_solo and not l.solo)) for l in lanes]


def _pan_stereo(x: np.ndarray, pan: float) -> np.ndarray:
    """StereoPannerNode on a stereo input (Web Audio spec): pan left moves the right channel into the
    left one, pan right the other way; centre leaves both channels as they are."""
    p = pan + 1 if pan <= 0 else pan
    gl, gr = math.cos(p * math.pi / 2), math.sin(p * math.pi / 2)
    left, right = x[:, 0], x[:, 1]
    if pan <= 0:
        return np.stack([left + right * gl, right * gr], 1)
    return np.stack([left * gl, right + left * gr], 1)


def mix_signals(signals: list[np.ndarray], lanes: list[Lane]) -> np.ndarray:
    """Stereo mix (n, 2) of one signal per lane, each (n, 1) mono or (n, 2) stereo, all the same length."""
    n = len(signals[0]) if signals else 0
    y = np.zeros((n, 2))
    for x, l, on in zip(signals, lanes, _audible(lanes)):
        if not on or l.volume <= 0:
            continue
        x = x.astype(np.float64)
        if x.shape[1] == 1:
            g = (l.pan + 1) / 2
            y += x[:, :1] * [math.cos(g * math.pi / 2), math.sin(g * math.pi / 2)] * l.volume
        else:
            y += _pan_stereo(x[:, :2], l.pan) * l.volume
    return y.astype(np.float32)


def _section(x: np.ndarray, sr: int, start_s: float | None, end_s: float | None) -> np.ndarray:
    if start_s is None and end_s is None:
        return x
    a = int(max(0.0, start_s or 0.0) * sr)
    b = int(end_s * sr) if end_s is not None else len(x)
    if b - a < int(0.05 * sr):
        raise ValueError("selection is too short")
    return x[a:b]


def export(src: pathlib.Path, lanes: list[Lane], out_dir: pathlib.Path, stem: str, names: list[str] | None = None,
           start_s: float | None = None, end_s: float | None = None, fmt: str = "wav") -> dict:
    """Mixes the channels of `src` (one lane per channel) to stereo and writes the file.

    Returns {path, duration_s, sample_rate, peak_db, normalized_db, mix, format}.
    """
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}")
    info = probe(src)
    sr, ch = info["sample_rate"] or 44100, info["channels"] or 1
    if len(lanes) != ch:
        raise ValueError(f"{src.name} has {ch} channel(s) but {len(lanes)} lane setting(s) were given")
    x = _section(decode(src, sr, ch), sr, start_s, end_s)  # (n, ch) float32, original rate
    y = (x.astype(np.float64) @ lane_gains(lanes)).astype(np.float32)  # (n, 2)
    return _write(y, sr, lanes, names or [f"track{i + 1}" for i in range(ch)], out_dir, stem, start_s, end_s, fmt)


def export_files(srcs: list[pathlib.Path], lanes: list[Lane], out_dir: pathlib.Path, stem: str,
                 names: list[str] | None = None, start_s: float | None = None, end_s: float | None = None,
                 fmt: str = "wav") -> dict:
    """Mixes several files played together from 0 s (one lane per file; shorter files end in silence)
    to stereo and writes the file. Mono files are mono lanes, others stereo (more channels: downmixed).
    The output rate is the highest of the files. Returns the same dict as export()."""
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {', '.join(FORMATS)}")
    if len(lanes) != len(srcs):
        raise ValueError(f"{len(srcs)} file(s) but {len(lanes)} lane setting(s) were given")
    infos = [probe(s) for s in srcs]
    sr = max(i["sample_rate"] or 44100 for i in infos)
    sigs = [decode(s, sr, 1 if (i["channels"] or 1) == 1 else 2) for s, i in zip(srcs, infos)]
    n = max(len(x) for x in sigs)
    sigs = [_section(np.pad(x, ((0, n - len(x)), (0, 0))), sr, start_s, end_s) for x in sigs]
    y = mix_signals(sigs, lanes)
    return _write(y, sr, lanes, names or [s.stem for s in srcs], out_dir, stem, start_s, end_s, fmt)


def _write(y: np.ndarray, sr: int, lanes: list[Lane], names: list[str], out_dir: pathlib.Path, stem: str,
           start_s: float | None, end_s: float | None, fmt: str) -> dict:
    peak = float(np.abs(y).max()) if len(y) else 0.0
    norm_db = 0.0
    if peak > 0.999:  # avoid clipping: scale the whole mix down
        y = y * (0.999 / peak)
        norm_db = 20 * math.log10(0.999 / peak)
    key = json.dumps([[l.volume, l.pan, l.mute, l.solo] for l in lanes] + [start_s, end_s], sort_keys=True)
    tag = hashlib.sha1(key.encode()).hexdigest()[:6]
    span = "" if start_s is None and end_s is None else f"_{(start_s or 0):.1f}-{(end_s if end_s is not None else len(y) / sr + (start_s or 0)):.1f}s"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{stem}_mixdown{span}-{tag}.{fmt}"
    if fmt == "wav":
        sf.write(out, y, sr, subtype="PCM_24")
    elif fmt == "flac":
        sf.write(out, y, sr, subtype="PCM_24")
    else:
        require("ffmpeg", "Install it, e.g. `brew install ffmpeg` or `apt install ffmpeg`.")
        with tempfile.TemporaryDirectory() as tmp:
            wav = pathlib.Path(tmp) / "mix.wav"
            sf.write(wav, y, sr, subtype="FLOAT")
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-c:a", "libmp3lame", "-b:a", "320k",
                            str(out)], check=True)
    return {"path": str(out), "duration_s": round(len(y) / sr, 3), "sample_rate": sr,
            "peak_db": round(20 * math.log10(max(peak, 1e-9)), 1), "normalized_db": round(norm_db, 1),
            "mix": describe(lanes, names), "format": fmt}
