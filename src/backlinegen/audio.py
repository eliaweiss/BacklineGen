"""Audio decoding via ffmpeg (handles mp3, m4a, wav, flac, ...)."""

import pathlib
import shutil
import subprocess

import numpy as np


def require(tool: str, hint: str) -> None:
    if shutil.which(tool) is None:
        raise SystemExit(f"'{tool}' not found. {hint}")


def decode(path: str | pathlib.Path, sr: int, channels: int = 1) -> np.ndarray:
    """Returns float32 samples, shape (n, channels)."""
    require("ffmpeg", "Install it, e.g. `brew install ffmpeg` or `apt install ffmpeg`.")
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", str(channels), "-ar", str(sr), "-f", "f32le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, channels).copy()


def fingerprint(path: pathlib.Path) -> dict:
    """Identifies an input file for cache checks (path, size, mtime)."""
    st = path.stat()
    return {"input": str(path), "size": st.st_size, "mtime": int(st.st_mtime)}


def is_url(s: str) -> bool:
    return s.startswith(("http://", "https://"))


def download(url: str, dst_dir: pathlib.Path, fmt: str = "mp3") -> pathlib.Path:
    """Downloads the audio of a YouTube (or any yt-dlp supported) URL; returns the file path."""
    require("yt-dlp", "Install it, e.g. `brew install yt-dlp` or `pip install yt-dlp`.")
    require("ffmpeg", "Install it, e.g. `brew install ffmpeg` or `apt install ffmpeg`.")
    dst_dir.mkdir(parents=True, exist_ok=True)
    print(f"downloading audio: {url}", flush=True)
    res = subprocess.run(
        ["yt-dlp", "--no-playlist", "-x", "--audio-format", fmt, "--audio-quality", "0",
         "--print", "after_move:filepath", "-o", str(dst_dir / "%(title)s.%(ext)s"), url],
        stdout=subprocess.PIPE, text=True)
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    if res.returncode != 0 or not lines:
        raise SystemExit(f"yt-dlp failed (exit {res.returncode}) for {url}")
    path = pathlib.Path(lines[-1].strip())
    print(f"  -> {path}", flush=True)
    return path


def to_wav(path: str | pathlib.Path, dst: pathlib.Path, sr: int = 44100, channels: int = 1) -> pathlib.Path:
    require("ffmpeg", "Install it, e.g. `brew install ffmpeg` or `apt install ffmpeg`.")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-ac", str(channels), "-ar", str(sr), str(dst)],
                   check=True)
    return dst
