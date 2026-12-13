"""Render MIDI to audio with FluidSynth and mix it with the original recording."""

import os
import pathlib
import subprocess
import urllib.request

import numpy as np
import soundfile as sf

from .audio import decode, require

SR = 48000
SOUNDFONT_URL = "https://github.com/mrbumpy409/GeneralUser-GS/raw/main/GeneralUser-GS.sf2"


def cache_dir() -> pathlib.Path:
    d = pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache")) / "ai-midi-backtrack"
    d.mkdir(parents=True, exist_ok=True)
    return d


def default_soundfont() -> pathlib.Path:
    """GeneralUser GS (free General MIDI soundfont, ~31 MB), downloaded once."""
    sf2 = cache_dir() / "GeneralUser-GS.sf2"
    if not sf2.exists() or sf2.stat().st_size < 1_000_000:
        print(f"downloading soundfont -> {sf2}")
        tmp = sf2.with_suffix(".part")
        urllib.request.urlretrieve(SOUNDFONT_URL, tmp)
        tmp.rename(sf2)
    return sf2


def render(mid_path: pathlib.Path, wav_path: pathlib.Path, soundfont: pathlib.Path) -> np.ndarray:
    require("fluidsynth", "Install it, e.g. `brew install fluid-synth` or `apt install fluidsynth`.")
    subprocess.run(["fluidsynth", "-ni", "-q", "-g", "0.9", "-r", str(SR), "-F", str(wav_path),
                    str(soundfont), str(mid_path)], check=True)
    x, _ = sf.read(wav_path, always_2d=True)
    return x.astype(np.float32)


def write_mixes(source: pathlib.Path, backing: np.ndarray, out_prefix: pathlib.Path, backing_gain_db: float):
    src = decode(source, SR, 2)
    n = max(len(src), len(backing))
    src = np.pad(src, ((0, n - len(src)), (0, 0)))
    bk = np.pad(backing, ((0, n - len(backing)), (0, 0))) * 10 ** (backing_gain_db / 20)
    paths = {}
    for suffix, x in (("mix", src + bk), ("split", np.stack([src.mean(1), bk.mean(1)], 1))):
        x = x / max(1.0, float(np.abs(x).max()))
        p = out_prefix.with_name(out_prefix.name + f"_{suffix}.wav")
        sf.write(p, x.astype(np.float32), SR)
        paths[suffix] = p
    return paths
