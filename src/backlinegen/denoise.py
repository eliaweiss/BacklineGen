"""AI noise reduction that runs locally.

music   Mel-Band Roformer denoise models by aufr33 (trained on music; keeps note decays and harmonics),
        run with audio-separator in its own environment (its dependency pins clash with beat-this):
            uv tool install "audio-separator[cpu]" --with audioread
        Models (~0.9 GB each) are downloaded once to ~/.cache/backlinegen/models. Uses the Apple GPU (MPS)
        or CUDA when available; about 1.5x the audio length on an M2.
speech  DeepFilterNet 3, the standalone `deep-filter` program (MIT/Apache, ~28 MB), downloaded once to
        ~/.cache/backlinegen/bin. Real time on a laptop CPU. Made for voice: it removes instruments too.

    backlinegen-denoise song.mp3                       # music, normal strength -> song_denoised.wav
    backlinegen-denoise song.mp3 --strength aggressive # stronger (more hiss removed)
    backlinegen-denoise memo.m4a --speech              # spoken voice

Both keep the timing and length of the input (the backing still lines up) and write next to the output
a '<name>_noise' file with what was removed, so you can hear whether any music went with it.
"""

import argparse
import hashlib
import json
import os
import pathlib
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request

from .audio import fingerprint, require

CACHE = pathlib.Path(os.environ.get("BACKLINEGEN_CACHE", pathlib.Path.home() / ".cache" / "backlinegen"))
FFMPEG_HINT = "Install it, e.g. `brew install ffmpeg` or `apt install ffmpeg`."

MUSIC_MODELS = {
    "normal": "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt",
    "aggressive": "denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt",
}
SEPARATOR_HINT = ("Music denoising needs audio-separator, installed in its own environment:\n"
                  "  uv tool install \"audio-separator[cpu]\" --with audioread\n"
                  "(or: pipx install \"audio-separator[cpu]\" && pipx inject audio-separator audioread; "
                  "use [gpu] instead of [cpu] with an NVIDIA GPU). "
                  "Set BACKLINEGEN_AUDIO_SEPARATOR to its path if it is not found.")

DFN_VERSION = "0.5.6"
DFN_URL = "https://github.com/Rikorose/DeepFilterNet/releases/download/v{v}/deep-filter-{v}-{target}"
DFN_SHA256 = {  # SHA-256 of the v0.5.6 release binaries
    "aarch64-apple-darwin": "4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081",
    "x86_64-apple-darwin": "d3be84003acb7c23e738ad7f70a158ec779a8d233a82e7fa3e717d112eb5b50f",
    "aarch64-unknown-linux-gnu": "14e02a1c0028f3ca0bdf83b62b3336e56ba0556894ef295a95e8573f06557166",
    "x86_64-unknown-linux-musl": "70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da",
    "x86_64-pc-windows-msvc.exe": "75e11fa16445f560cb6b021521ddb89e89270d13b83089705d98776f58fd7915",
}
DFN_SR = 48000


def _codec(path: pathlib.Path) -> list[str]:
    # WAV as 32-bit float: decoded mp3s often peak above 0 dBFS (up to +4 dB); float keeps them unclipped.
    return {".wav": ["-c:a", "pcm_f32le"], ".flac": ["-c:a", "flac"], ".mp3": ["-c:a", "libmp3lame", "-b:a", "320k"]
            }.get(path.suffix.lower(), [])


def _ffmpeg(*args: str) -> None:
    require("ffmpeg", FFMPEG_HINT)
    res = subprocess.run(["ffmpeg", "-y", "-v", "error", *args], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {res.stderr.strip()[-500:]}")


def _finish(tmp: pathlib.Path, dst: pathlib.Path, sr: int, channels: int, samples: int, gain: float = 1.0) -> None:
    """tmp -> dst at the input's sample rate, channel count and exact length (pads or cuts the end).
    Stereo -> mono is the plain average (ffmpeg's -ac 1 would apply a -3 dB pan law)."""
    import soundfile as sf

    dst.parent.mkdir(parents=True, exist_ok=True)
    have = sf.info(str(tmp)).channels
    mix = ["pan=mono|c0=0.5*c0+0.5*c1"] if channels == 1 and have == 2 else []
    vol = [f"volume={gain:.9f}"] if abs(gain - 1) > 1e-9 else []
    _ffmpeg("-i", str(tmp), "-vn", "-af", ",".join([*mix, *vol, f"aresample={sr}", f"apad=whole_len={samples}",
                                                    f"atrim=end_sample={samples}"]),
            "-ac", str(1 if mix else min(channels, have)), *_codec(dst), str(dst))


def _probe(src: pathlib.Path) -> tuple[int, int, int]:
    """(sample rate, channels, number of samples) of the decoded audio."""
    require("ffprobe", FFMPEG_HINT)
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                          "stream=sample_rate,channels:format=duration", "-of", "json", str(src)],
                         check=True, capture_output=True, text=True).stdout
    d = json.loads(out)
    st = (d.get("streams") or [{}])[0]
    sr, ch = int(st.get("sample_rate", 0) or 44100), max(1, int(st.get("channels", 0) or 1))
    return sr, ch, round(float(d.get("format", {}).get("duration", 0) or 0) * sr)  # exact, not ms-rounded


def _cache_get(dst: pathlib.Path, key: dict) -> bool:
    f = dst.parent / "denoise.json"
    try:
        entry = json.loads(f.read_text()).get(dst.name)
    except (OSError, ValueError):
        return False
    return bool(entry and entry.get("key") == key and dst.exists()
                and all(pathlib.Path(p).exists() for p in entry.get("files", [])))


def _cache_put(dst: pathlib.Path, key: dict, files: list[pathlib.Path]) -> None:
    f = dst.parent / "denoise.json"
    try:
        saved = json.loads(f.read_text())
    except (OSError, ValueError):
        saved = {}
    saved[dst.name] = {"key": key, "files": [str(p) for p in files]}
    f.write_text(json.dumps(saved, indent=1))


def noise_path(dst: pathlib.Path) -> pathlib.Path:
    """Where the removed noise of `dst` goes: song_denoised.wav -> song_denoised_noise.wav."""
    return dst.with_name(f"{dst.stem}_noise{dst.suffix}")


# ── music: Mel-Band Roformer (audio-separator) ─────────────────────────────────

def find_audio_separator() -> str | None:
    """audio-separator usually lives in ~/.local/bin (uv tool / pipx), which an MCP server's PATH may lack."""
    env = os.environ.get("BACKLINEGEN_AUDIO_SEPARATOR")
    if env:
        return env
    found = shutil.which("audio-separator")
    if found:
        return found
    for d in (pathlib.Path.home() / ".local" / "bin", pathlib.Path("/opt/homebrew/bin"), pathlib.Path("/usr/local/bin")):
        p = d / ("audio-separator.exe" if os.name == "nt" else "audio-separator")
        if p.exists():
            return str(p)
    return None


def denoise_music(src: str | pathlib.Path, dst: str | pathlib.Path, strength: str = "normal", log=print) -> dict:
    """Removes noise (hiss, hum, room, crackle, background) from music with a Mel-Band Roformer model.

    Writes dst (the clean music) and noise_path(dst) (what was removed), at the input's sample rate,
    channels and length. Cached: the same input, strength and output return at once.
    """
    src, dst = pathlib.Path(src).resolve(), pathlib.Path(dst).resolve()
    if strength not in MUSIC_MODELS:
        raise ValueError(f"strength must be one of {', '.join(MUSIC_MODELS)}")
    if src == dst:
        raise ValueError("output must differ from the input")
    model = MUSIC_MODELS[strength]
    key = {"source": fingerprint(src), "model": model}
    noise = noise_path(dst)
    if _cache_get(dst, key):
        log(f"using cached denoised audio {dst.name} ({strength})")
        return {"output": str(dst), "noise": str(noise), "model": model, "cached": True}
    exe = find_audio_separator()
    if not exe:
        raise RuntimeError(SEPARATOR_HINT)
    sr, ch, n = _probe(src)
    models = CACHE / "models"
    models.mkdir(parents=True, exist_ok=True)
    first = not (models / model).exists()
    log(f"denoising {src.name} with Mel-Band Roformer ({strength})"
        + (" - downloading the model first (~0.9 GB)" if first else "") + " ...")
    t = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=dst.parent if dst.parent.exists() else None) as tmp:
        tmp = pathlib.Path(tmp)
        wav = tmp / "input.wav"  # plain name and format: no surprises with spaces, brackets or codecs
        to_stereo = "pan=stereo|c0=c0|c1=c0" if ch == 1 else "aformat=channel_layouts=stereo"  # mono: copy, no -3 dB
        _ffmpeg("-i", str(src), "-vn", "-af", f"{to_stereo},aresample=44100", "-c:a", "pcm_f32le", str(wav))
        # audio-separator scales input peaking above 1.0 down and never restores the level (and writes 16-bit):
        # do that scaling here, so its factor is known, and undo it on the outputs.
        scale = _headroom(wav)
        code, err = _run_with_progress([exe, str(wav), "-m", model, "--model_file_dir", str(models),
                                        "--output_dir", str(tmp / "out"), "--output_format", "WAV",
                                        "--normalization", "1.0", "--log_level", "warning"], log)
        outs = {p.name.split("_(")[1].split(")")[0]: p for p in (tmp / "out").glob("input_(*)*.wav")} \
            if (tmp / "out").exists() else {}
        if code != 0 or "dry" not in outs:
            err = [ln for ln in err.replace("\r", "\n").splitlines() if ln.strip() and "it/s]" not in ln
                   and "s/it]" not in ln and "iB/s]" not in ln]
            hint = ("\n" + SEPARATOR_HINT) if any("ModuleNotFoundError" in ln for ln in err) else ""
            raise RuntimeError("audio-separator failed: " + " | ".join(err[-4:]) + hint)
        _finish(outs["dry"], dst, sr, ch, n, 1 / scale)
        if "other" in outs:
            _finish(outs["other"], noise, sr, ch, n, 1 / scale)
    files = [noise] if noise.exists() else []
    _cache_put(dst, key, files)
    log(f"  done in {time.perf_counter() - t:.0f}s -> {dst}")
    return {"output": str(dst), "noise": str(noise) if files else None, "model": model, "cached": False,
            "seconds": round(time.perf_counter() - t, 1)}


def _headroom(wav: pathlib.Path, peak: float = 0.95) -> float:
    """Scales a float WAV in place so its peak is at most `peak`; returns the factor applied (<= 1)."""
    import numpy as np
    import soundfile as sf

    x, sr = sf.read(wav, dtype="float32", always_2d=True)
    top = float(np.abs(x).max()) if x.size else 0.0
    if top <= peak:
        return 1.0
    scale = peak / top
    sf.write(wav, x * scale, sr, subtype="FLOAT")
    return scale


def _run_with_progress(cmd: list[str], log, every_s: float = 30.0) -> tuple[int, str]:
    """Runs cmd, logging its tqdm progress ("12/90 ...") at most every every_s seconds.
    Returns (exit code, stderr + stdout)."""
    import re

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    buf, last, t0 = bytearray(), 0.0, time.perf_counter()
    while True:
        chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
        if not chunk:
            break
        buf += chunk
        now = time.perf_counter()
        if now - last >= every_s:
            m = re.findall(rb"(\d+)%\|[^|]*\|\s*([\d.]+[kMG]?)/([\d.]+[kMG]?)", bytes(buf[-400:]))
            if m:
                pct, done, total = (x.decode() for x in m[-1])
                what = "downloading model" if total[-1:] in "kMG" else "denoising"
                log(f"  {what}: {pct}% ({done}/{total}, {now - t0:.0f}s)")
                last = now
        if len(buf) > 200_000:
            del buf[:-50_000]
    return proc.wait(), buf.decode(errors="replace")


# ── speech: DeepFilterNet 3 (deep-filter binary) ──────────────────────────────

def _dfn_target() -> str:
    m = platform.machine().lower()
    arm = m in ("arm64", "aarch64")
    if sys.platform == "darwin":
        return "aarch64-apple-darwin" if arm else "x86_64-apple-darwin"
    if sys.platform.startswith("linux"):
        return "aarch64-unknown-linux-gnu" if arm else "x86_64-unknown-linux-musl"
    if sys.platform == "win32" and not arm:
        return "x86_64-pc-windows-msvc.exe"
    raise RuntimeError(f"no DeepFilterNet binary for {sys.platform}/{m}; build it from "
                       "https://github.com/Rikorose/DeepFilterNet and set BACKLINEGEN_DEEP_FILTER to its path")


def find_deep_filter(download: bool = True, log=print) -> str:
    """The deep-filter program: BACKLINEGEN_DEEP_FILTER, PATH, or the release binary (downloaded once)."""
    env = os.environ.get("BACKLINEGEN_DEEP_FILTER")
    if env:
        return env
    found = shutil.which("deep-filter")
    if found:
        return found
    target = _dfn_target()
    exe = CACHE / "bin" / f"deep-filter-{DFN_VERSION}-{target}"
    if exe.exists():
        return str(exe)
    if not download:
        raise RuntimeError("deep-filter not installed")
    url = DFN_URL.format(v=DFN_VERSION, target=target)
    log(f"downloading DeepFilterNet {DFN_VERSION} (~28 MB) from {url} ...")
    exe.parent.mkdir(parents=True, exist_ok=True)
    part = exe.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f)
    digest = hashlib.sha256(part.read_bytes()).hexdigest()
    want = DFN_SHA256[target]
    if digest != want:
        part.unlink()
        raise RuntimeError(f"checksum mismatch for {url}: got {digest}, expected {want}")
    part.chmod(part.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    part.rename(exe)
    return str(exe)


def denoise_speech(src: str | pathlib.Path, dst: str | pathlib.Path, reduction_db: float | None = None,
                   post_filter: bool = False, log=print) -> dict:
    """Removes background noise from spoken voice with DeepFilterNet 3.

    reduction_db: limit the noise reduction (e.g. 12-20 dB keeps some natural room sound; default:
    unlimited). post_filter: extra suppression between words (can sound slightly thinner).
    Writes dst and noise_path(dst) at the input's sample rate, channels and length.
    """
    src, dst = pathlib.Path(src).resolve(), pathlib.Path(dst).resolve()
    if src == dst:
        raise ValueError("output must differ from the input")
    key = {"source": fingerprint(src), "model": f"DeepFilterNet3 {DFN_VERSION}", "reduction_db": reduction_db,
           "post_filter": bool(post_filter)}
    noise = noise_path(dst)
    if _cache_get(dst, key):
        log(f"using cached denoised speech {dst.name}")
        return {"output": str(dst), "noise": str(noise), "model": key["model"], "cached": True}
    exe = find_deep_filter(log=log)
    sr, ch, n = _probe(src)
    log(f"denoising speech in {src.name} with DeepFilterNet 3 ...")
    t = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        wav = tmp / "input.wav"
        _ffmpeg("-i", str(src), "-vn", "-ar", str(DFN_SR), "-c:a", "pcm_f32le", str(wav))
        cmd = [exe, "-D", "-o", str(tmp / "out"), str(wav)]  # -D: compensate the model's delay
        if reduction_db is not None:
            cmd[1:1] = ["-a", f"{max(0.0, min(100.0, float(reduction_db))):g}"]
        if post_filter:
            cmd[1:1] = ["--pf"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        out = tmp / "out" / "input.wav"
        if res.returncode != 0 or not out.exists():
            raise RuntimeError("deep-filter failed: " + (res.stderr or res.stdout).strip()[-500:])
        _finish(out, dst, sr, ch, n)
        # what was removed = input - output, both at the original rate and length
        _ffmpeg("-i", str(src), "-i", str(dst), "-filter_complex",
                f"[0:a]aresample={sr},apad=whole_len={n},atrim=end_sample={n}[a];"
                f"[1:a]volume=-1[b];[a][b]amix=inputs=2:normalize=0", "-ac", str(ch), *_codec(noise), str(noise))
    _cache_put(dst, key, [noise])
    log(f"  done in {time.perf_counter() - t:.1f}s -> {dst}")
    return {"output": str(dst), "noise": str(noise), "model": key["model"], "cached": False,
            "seconds": round(time.perf_counter() - t, 1)}


def default_output(src: pathlib.Path, out_dir: pathlib.Path | None = None, fmt: str = "wav") -> pathlib.Path:
    return (out_dir or src.parent) / f"{src.stem.replace(' ', '_')}_denoised.{fmt}"


def main(argv=None) -> None:
    from .audio import download, is_url

    p = argparse.ArgumentParser(prog="backlinegen-denoise",
                                description="Remove background noise with a local AI model: music (Mel-Band "
                                            "Roformer) or speech (DeepFilterNet 3).")
    p.add_argument("input", help="audio file, or a YouTube / yt-dlp URL")
    p.add_argument("-o", "--output", help="output file (default: <input>_denoised.wav next to the input)")
    p.add_argument("--speech", action="store_true", help="spoken voice (DeepFilterNet 3) instead of music")
    p.add_argument("--strength", default="normal", choices=list(MUSIC_MODELS), help="music model (default normal)")
    p.add_argument("--reduction-db", type=float, help="speech: limit the reduction in dB (default unlimited)")
    p.add_argument("--post-filter", action="store_true", help="speech: extra suppression between words")
    args = p.parse_args(argv)
    src = download(args.input, pathlib.Path(".")) if is_url(args.input) else pathlib.Path(args.input).expanduser()
    if not src.exists():
        raise SystemExit(f"not found: {src}")
    dst = pathlib.Path(args.output).expanduser() if args.output else default_output(src.resolve())
    try:
        r = (denoise_speech(src, dst, args.reduction_db, args.post_filter) if args.speech
             else denoise_music(src, dst, args.strength))
    except (RuntimeError, ValueError) as e:
        raise SystemExit(str(e))
    print(f"  clean  {r['output']}\n  noise  {r['noise']}")


if __name__ == "__main__":
    main()
