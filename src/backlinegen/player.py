"""Audio player card: data for the MCP App view (ui/player.html) and a standalone HTML file.

The card shows the waveform (two lanes for the split file: recording / backing; one lane per file
when several files are played together, each with its own audio element), bar lines
with chords from the chart, a playhead, a draggable loop selection, play/pause, +-5 s, and
speed 25-200 % without pitch change. The audio is embedded as a compressed data: URI, so the
card works inside a sandboxed iframe without network access.
"""

import base64
import hashlib
import json
import pathlib
import subprocess
from importlib import resources

import numpy as np

from .audio import decode, require

PLAYER_URI = "ui://backlinegen/player.html"
DATA_PLACEHOLDER = "/*__BACKLINEGEN_DATA__*/null"
PEAK_BINS = 1600
# Some hosts do not let the card fetch audio (the Claude app refuses the card's tool calls), so all lanes together
# must fit in the one message that brings the card (server.INLINE_AUDIO_MAX, 3.6 MB of base64; a little below it).
CARD_AUDIO_MAX = 3_400_000
BITRATES = ((96, 64),)  # (stereo, mono) kb/s of the usual MP3 copies
OPUS_MIN_KBPS = 6  # lighter card copies are Opus at the rate that fits; below this the card fetches the MP3s
OPUS_STEREO_KBPS = 24  # below this a lighter copy is mono


def player_html() -> str:
    return resources.files("backlinegen").joinpath("ui/player.html").read_text(encoding="utf-8")


def encode_audio(path: pathlib.Path, cache: pathlib.Path, pad_to: float | None = None,
                 rate: tuple[int, int] = BITRATES[0]) -> tuple[pathlib.Path, int]:
    """Compressed copy for the browser (MP3; rate = kb/s for stereo, mono). Returns (file, channels).
    pad_to: end with silence up to this length (s), so the lanes of a multi-file player all end together."""
    require("ffmpeg", "Install it, e.g. `brew install ffmpeg` or `apt install ffmpeg`.")
    from .preprocess import probe

    ch = min(2, max(1, probe(path)["channels"] or 1))
    st = path.stat()
    pad = f"|pad{pad_to:.3f}" if pad_to else ""
    br = "" if rate == BITRATES[0] else f"|{rate}"
    key = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{ch}{pad}{br}".encode()).hexdigest()[:12]
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f"{path.stem[:40]}-{key}.mp3"
    if not out.exists():
        af = ["-af", f"apad=whole_dur={pad_to:.3f}"] if pad_to else []
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vn", "-ac", str(ch), "-ar", "44100", *af,
                        "-c:a", "libmp3lame", "-b:a", f"{rate[0] if ch == 2 else rate[1]}k", str(out)], check=True)
    return out, ch


def encode_opus(path: pathlib.Path, cache: pathlib.Path, kbps: int, pad_to: float | None = None) -> pathlib.Path:
    """Light Ogg Opus copy for the card (Opus keeps music listenable at rates where MP3 falls apart)."""
    require("ffmpeg", "Install it, e.g. `brew install ffmpeg` or `apt install ffmpeg`.")
    from .preprocess import probe

    ch = 2 if (probe(path)["channels"] or 1) >= 2 and kbps >= OPUS_STEREO_KBPS else 1
    st = path.stat()
    pad = f"|pad{pad_to:.3f}" if pad_to else ""
    key = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}|opus{kbps}|{ch}{pad}".encode()).hexdigest()[:12]
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f"{path.stem[:40]}-{key}.ogg"
    if not out.exists():
        af = ["-af", f"apad=whole_dur={pad_to:.3f}"] if pad_to else []
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vn", "-ac", str(ch), "-ar", "48000", *af,
                        "-c:a", "libopus", "-b:a", f"{kbps}k", "-vbr", "constrained", str(out)], check=True)
    return out


def data_uri(f: pathlib.Path) -> str:
    mime = "audio/ogg" if f.suffix == ".ogg" else "audio/mpeg"
    return f"data:{mime};base64," + base64.b64encode(f.read_bytes()).decode("ascii")


def card_uris(paths: list[pathlib.Path], files: list[pathlib.Path], cache: pathlib.Path,
              pad_to: float | None = None) -> list[str]:
    """data: URIs of the lanes, small enough to come with the card: the usual MP3s, or Opus copies of all lanes
    at the best bitrate that fits. Only past OPUS_MIN_KBPS (hours of audio) are the usual files returned, and the
    card has to fetch them."""
    from .preprocess import probe

    size = lambda fs: sum(4 * -(-f.stat().st_size // 3) + 32 for f in fs)
    if size(files) <= CARD_AUDIO_MAX:
        return [data_uri(f) for f in files]
    dur = pad_to or max(probe(p)["duration_s"] for p in paths) or 1.0
    raw = CARD_AUDIO_MAX * 3 / 4 - 4096 * len(paths)  # bytes of audio, less the Ogg headers
    kbps = raw * 8 / 1000 / (len(paths) * dur) * 0.95  # constrained VBR runs a little over
    while kbps >= OPUS_MIN_KBPS:
        light = [encode_opus(p, cache, min(96, int(kbps)), pad_to) for p in paths]
        if size(light) <= CARD_AUDIO_MAX:
            return [data_uri(f) for f in light]
        kbps *= 0.85
    return [data_uri(f) for f in files]


def peaks(path: pathlib.Path, lanes: int) -> tuple[list[list[float]], float]:
    """Max-abs envelope per channel (PEAK_BINS values each, 0..1 normalised) and duration."""
    sr = 8000
    x = decode(path, sr, lanes)
    dur = len(x) / sr
    n = max(1, len(x) // PEAK_BINS)
    usable = x[: n * PEAK_BINS] if len(x) >= PEAK_BINS else np.pad(x, ((0, PEAK_BINS - len(x)), (0, 0)))
    env = np.abs(usable).reshape(PEAK_BINS, -1, lanes).max(axis=1)  # (bins, lanes)
    top = float(env.max()) or 1.0
    return [[round(float(v), 3) for v in env[:, c] / top] for c in range(lanes)], dur


def lane_names(paths: list[pathlib.Path]) -> list[str]:
    """Track names for files played together: the file names without extension, made unique."""
    out: list[str] = []
    for p in paths:
        name, k = p.stem, 2
        while name in out:
            name, k = f"{p.stem} ({k})", k + 1
        out.append(name)
    return out


def build_multi(paths: list[pathlib.Path], cache: pathlib.Path, title: str, subtitle: str = "",
                selection: tuple[float, float] | None = None, speed: float = 1.0,
                lane_labels: list[str] | None = None, markers: list[dict] | None = None
                ) -> tuple[dict, list[str], list[pathlib.Path]]:
    """Several files played together from 0 s, one lane (and one audio element) each, with a mixer.
    Every lane's compressed audio is padded to the longest file. Returns (data, data: URIs, files)."""
    sr = 8000
    sigs = [decode(p, sr, 1)[:, 0] for p in paths]
    durs = [len(x) / sr for x in sigs]
    dur = max(durs)
    n = max(1, int(round(dur * sr)))
    env = []
    for x in sigs:
        x = np.pad(x[:n], (0, n - min(len(x), n)))
        if n < PEAK_BINS:
            x = np.pad(x, (0, PEAK_BINS - n))
        k = len(x) // PEAK_BINS
        env.append(np.abs(x[: k * PEAK_BINS]).reshape(PEAK_BINS, k).max(axis=1))
    top = float(max(e.max() for e in env)) or 1.0  # one scale for all lanes: quiet tracks look quiet
    names = list(lane_labels or [])[:len(paths)]
    names += lane_names(paths)[len(names):]
    files = [encode_audio(p, cache, pad_to=dur)[0] for p in paths]
    data = {
        "title": title, "subtitle": subtitle, "duration": round(dur, 3),
        "peaks": [[round(float(v), 3) for v in e / top] for e in env],
        "lane_labels": names, "lane_pan": [0.0] * len(paths), "lane_durations": [round(d, 3) for d in durs],
        "multi": True,  # one audio element per lane (lanes are separate files, not channels of one)
        "markers": markers or [], "speed": max(0.25, min(2.0, float(speed or 1.0))),
        "selection": [round(float(selection[0]), 3), round(float(selection[1]), 3)] if selection else None,
    }
    return data, card_uris(paths, files, cache, pad_to=dur), files


def build(path: pathlib.Path, cache: pathlib.Path, title: str, subtitle: str = "",
          markers: list[dict] | None = None, selection: tuple[float, float] | None = None,
          speed: float = 1.0, lane_labels: list[str] | None = None, split_lanes: bool = False
          ) -> tuple[dict, str, pathlib.Path]:
    """Returns (structured data for the view, audio data: URI, compressed audio file)."""
    mp3, ch = encode_audio(path, cache)
    lanes = 2 if (split_lanes and ch == 2) else 1
    pk, dur = peaks(path, lanes)
    data = {
        "title": title, "subtitle": subtitle, "duration": round(dur, 3), "peaks": pk,
        "lane_labels": (lane_labels or [])[:lanes] if lanes > 1 else [],
        # mixer default pans: a split file keeps its channels apart (recording left, backing right)
        "lane_pan": [-1.0, 1.0] if lanes == 2 else [0.0] * lanes if lanes > 2 else [],
        "markers": markers or [], "speed": max(0.25, min(2.0, float(speed or 1.0))),
        "selection": [round(float(selection[0]), 3), round(float(selection[1]), 3)] if selection else None,
    }
    return data, card_uris([path], [mp3], cache)[0], mp3


def write_standalone(data: dict, uri: str | list[str], out: pathlib.Path) -> pathlib.Path:
    """Self-contained HTML player (audio embedded) for hosts that cannot show MCP App cards.
    uri: the audio data: URI, or one per lane for a multi-file player."""
    extra = {"src": uri[0], "srcs": list(uri)} if isinstance(uri, list) else {"src": uri}
    payload = json.dumps({**data, **extra}).replace("</", "<\\/")
    html = player_html()
    if DATA_PLACEHOLDER not in html:
        raise RuntimeError("player.html has no data placeholder")
    out.write_text(html.replace(DATA_PLACEHOLDER, payload, 1), encoding="utf-8")
    return out


def bar_markers(rows: list[dict], meter_beats: int) -> list[dict]:
    """Bar lines from a chord chart: every bar carries its chord as label ("" for N; no bar numbers
    drawn). change = the chord differs from the bar before (drawn brighter than a repeat).
    bar / beats let the card report a position as "bar 12, beat 3.5"."""
    out, prev = [], None
    for k, r in enumerate(rows):
        chord = r["chord"]
        m = {"t": round(float(r["start_s"]), 3), "label": "" if chord == "N" else chord,
             "change": chord != prev and chord != "N", "bar": int(r.get("bar") or k + 1)}
        try:
            m["beats"] = int(r.get("beats") or meter_beats)
        except (TypeError, ValueError):
            m["beats"] = int(meter_beats)
        out.append(m)
        prev = chord
    return out
