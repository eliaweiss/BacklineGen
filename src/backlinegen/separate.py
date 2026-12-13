"""Stem separation with Demucs: split a song into vocals, drums, bass, guitar, piano, other.

    backlinegen-stems "song.mp3"                       # 6 stems with htdemucs_6s
    backlinegen-stems "https://youtu.be/..."           # download with yt-dlp, then separate
    backlinegen-stems song.mp3 --two-stems guitar      # guitar + no_guitar (the song without it)
    backlinegen-stems song.mp3 -m htdemucs_ft          # 4 stems, best quality, ~4x slower

Results are cached in <out>/stems.json; running again with the same input and settings is instant.
"""

import argparse
import json
import pathlib
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf

from .audio import decode, download, fingerprint, is_url, require

DEFAULT_MODEL = "htdemucs_6s"
# Demucs pretrained models and their stems.
MODELS = {
    "htdemucs_6s": ("drums", "bass", "other", "vocals", "guitar", "piano"),
    "htdemucs": ("drums", "bass", "other", "vocals"),
    "htdemucs_ft": ("drums", "bass", "other", "vocals"),
    "mdx_extra": ("drums", "bass", "other", "vocals"),
}
FORMATS = ("wav", "flac", "mp3")


def model_for(stem: str) -> str:
    """The model to use when only one stem is wanted: guitar and piano exist only in htdemucs_6s;
    for vocals/drums/bass the fine-tuned 4-stem model is cleaner."""
    return "htdemucs_6s" if stem in ("guitar", "piano", "other") else "htdemucs_ft"


def separate(src: pathlib.Path, out_dir: pathlib.Path, model: str = DEFAULT_MODEL, device: str = "cpu",
             two_stems: str | None = None, fmt: str = "wav", shifts: int = 1,
             prefix: str = "", log=print) -> dict[str, pathlib.Path]:
    """Separates `src` into stems written to `out_dir`; returns {stem name: file}.

    With `two_stems`, writes that stem and `no_<stem>` (the sum of all the others).
    All stems share one gain, so they still add up to the original mix."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "stems.json"
    key = {"source": fingerprint(src), "model": model, "two_stems": two_stems, "format": fmt,
           "shifts": shifts, "prefix": prefix}
    if cache.exists():
        saved = json.loads(cache.read_text())
        paths = {k: pathlib.Path(v) for k, v in saved.get("stems", {}).items()}
        if saved.get("key") == key and paths and all(p.exists() for p in paths.values()):
            log(f"using cached stems in {out_dir} ({model})")
            return paths

    try:
        import torch
        from demucs.api import Separator
    except ImportError:
        raise SystemExit("Stem separation needs Demucs. Install it with:\n"
                         "  uv pip install -e '.[stems]'     (or: pip install demucs)")
    if two_stems and model in MODELS and two_stems not in MODELS[model]:
        raise SystemExit(f"model {model} has no '{two_stems}' stem (it has: {', '.join(MODELS[model])})")

    log(f"separating stems with Demucs {model} on {device} (model is downloaded once) ...")
    t = time.perf_counter()
    sep = Separator(model=model, device=device, shifts=shifts, progress=True)
    x = decode(src, sep.samplerate, sep.audio_channels)  # (n, channels)
    _, stems = sep.separate_tensor(torch.from_numpy(np.ascontiguousarray(x.T)))
    stems = {k: v.cpu().numpy().T for k, v in stems.items()}  # (n, channels)
    if two_stems:
        if two_stems not in stems:
            raise SystemExit(f"model {model} has no '{two_stems}' stem (it has: {', '.join(stems)})")
        rest = sum(v for k, v in stems.items() if k != two_stems)
        stems = {two_stems: stems[two_stems], f"no_{two_stems}": rest}
    gain = 1 / max(1.0, 1.01 * max(float(np.abs(v).max()) for v in stems.values()))  # avoid clipping

    paths = {}
    for name, y in stems.items():
        p = out_dir / f"{prefix}{name}.{fmt}"
        write_audio(p, (y * gain).astype(np.float32), sep.samplerate)
        paths[name] = p
    cache.write_text(json.dumps({"key": key, "stems": {k: str(v) for k, v in paths.items()}}, indent=1))
    log(f"  {len(paths)} stems in {time.perf_counter() - t:.1f}s -> {out_dir}")
    return paths


def write_audio(path: pathlib.Path, y: np.ndarray, sr: int) -> None:
    if path.suffix == ".mp3":
        require("ffmpeg", "Install it, e.g. `brew install ffmpeg` or `apt install ffmpeg`.")
        with tempfile.TemporaryDirectory() as tmp:
            wav = pathlib.Path(tmp) / "x.wav"
            sf.write(wav, y, sr, subtype="PCM_24")
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-b:a", "320k", str(path)], check=True)
    else:
        sf.write(path, y, sr, subtype="PCM_24")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        prog="backlinegen-stems",
        description="Split a song (file or YouTube URL) into stems with Demucs: "
                    "vocals, drums, bass, guitar, piano, other.")
    p.add_argument("input", help="audio file, or a YouTube / yt-dlp URL")
    p.add_argument("-o", "--out-dir", help="output folder (default: <input name>_stems)")
    p.add_argument("-m", "--model", default=DEFAULT_MODEL,
                   help=f"Demucs model: {', '.join(MODELS)} (default {DEFAULT_MODEL}; "
                        "htdemucs_ft = best 4-stem quality, ~4x slower)")
    p.add_argument("--two-stems", metavar="STEM",
                   help="write only STEM and no_STEM (everything else), e.g. guitar -> guitar + no_guitar")
    p.add_argument("-f", "--format", default="wav", choices=FORMATS, help="output format (default wav)")
    p.add_argument("--shifts", type=int, default=1,
                   help="average N time-shifted passes: slightly better, N times slower (default 1)")
    p.add_argument("--device", default="cpu", help="torch device: cpu, mps, cuda (default cpu)")
    p.add_argument("--download-dir", default=".", help="where to save audio downloaded from a URL (default .)")
    args = p.parse_args(argv)

    src = download(args.input, pathlib.Path(args.download_dir).expanduser()) if is_url(args.input) \
        else pathlib.Path(args.input).expanduser().resolve()
    if not src.exists():
        raise SystemExit(f"not found: {src}")
    out = pathlib.Path(args.out_dir or f"{src.stem.replace(' ', '_')}_stems").resolve()
    paths = separate(src, out, args.model, args.device, args.two_stems, args.format, args.shifts)
    for name, path in paths.items():
        print(f"  {name:10s} {path}")


if __name__ == "__main__":
    main()
