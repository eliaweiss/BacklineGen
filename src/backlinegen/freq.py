"""Frequency analysis backed by native C code (native/freq.c), compiled with `clang -O3`.

The library is built on first use and cached as ~/.cache/backlinegen/libbgfreq-<source hash>.(dylib|so),
so editing freq.c triggers a rebuild. Requires clang (macOS: `xcode-select --install`;
Debian/Ubuntu: `apt install clang`).
"""

import ctypes
import hashlib
import pathlib
import platform
import shutil
import subprocess

import numpy as np

from .chords import NOTE_NAMES

SRC = pathlib.Path(__file__).with_name("native") / "freq.c"
CFLAGS = ["-O3", "-shared", "-fPIC"]
BANDS = [("sub", 20, 60), ("bass", 60, 250), ("low-mid", 250, 500), ("mid", 500, 2000),
         ("high-mid", 2000, 4000), ("presence", 4000, 6000), ("brilliance", 6000, 20000)]

_lib = None
_D = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_F = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")


def library_path() -> pathlib.Path:
    from .render import cache_dir

    digest = hashlib.sha256(SRC.read_bytes() + " ".join(CFLAGS).encode()).hexdigest()[:12]
    ext = "dylib" if platform.system() == "Darwin" else "so"
    return cache_dir() / f"libbgfreq-{digest}.{ext}"


def build(force: bool = False) -> pathlib.Path:
    """Compiles native/freq.c with clang -O3 (once per source version). Returns the library path."""
    out = library_path()
    if out.exists() and not force:
        return out
    if shutil.which("clang") is None:
        raise RuntimeError("clang not found: install it (macOS: xcode-select --install; "
                           "Debian/Ubuntu: apt install clang) to build the frequency analyser")
    tmp = out.with_suffix(out.suffix + ".tmp")
    cmd = ["clang", *CFLAGS, "-o", str(tmp), str(SRC), "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"clang failed ({' '.join(cmd)}):\n{res.stderr}")
    tmp.rename(out)
    return out


def lib() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        L = ctypes.CDLL(str(build()))
        L.bg_version.restype = ctypes.c_int
        L.bg_avg_spectrum.argtypes = [_F, ctypes.c_int, ctypes.c_int, ctypes.c_int, _D]
        L.bg_avg_spectrum.restype = ctypes.c_int
        L.bg_spectral_features.argtypes = [_D, ctypes.c_int, ctypes.c_double, ctypes.c_int, _D]
        L.bg_band_energy.argtypes = [_D, ctypes.c_int, ctypes.c_double, ctypes.c_int, _D, ctypes.c_int, _D]
        L.bg_peaks.argtypes = [_D, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                               ctypes.c_int, ctypes.c_double, _D, _D]
        L.bg_peaks.restype = ctypes.c_int
        L.bg_tuning.argtypes = [_D, _D, ctypes.c_int]
        L.bg_tuning.restype = ctypes.c_double
        L.bg_chroma.argtypes = [_D, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                                ctypes.c_double, _D]
        _lib = L
    return _lib


def avg_spectrum(y: np.ndarray, fft_size: int = 8192, hop: int | None = None) -> np.ndarray:
    """Averaged magnitude spectrum (fft_size/2+1 bins) of mono audio."""
    if fft_size & (fft_size - 1) or fft_size < 64:
        raise ValueError("fft_size must be a power of two >= 64")
    x = np.ascontiguousarray(y, dtype=np.float32)
    mag = np.zeros(fft_size // 2 + 1)
    if lib().bg_avg_spectrum(x, len(x), fft_size, hop or fft_size // 4, mag) < 0:
        raise ValueError("spectrum failed (empty audio?)")
    return mag


def peaks(mag: np.ndarray, sr: int, fft_size: int, fmin: float = 30.0, fmax: float = 5000.0,
          max_peaks: int = 12, rel_db: float = 40.0) -> tuple[np.ndarray, np.ndarray]:
    f, d = np.zeros(max_peaks), np.zeros(max_peaks)
    n = lib().bg_peaks(mag, len(mag), float(sr), fft_size, fmin, fmax, max_peaks, rel_db, f, d)
    return f[:n], d[:n]


def tuning(freqs: np.ndarray, mags_db: np.ndarray) -> float:
    return float(lib().bg_tuning(np.ascontiguousarray(freqs, np.float64),
                                 np.ascontiguousarray(mags_db, np.float64), len(freqs)))


def chroma(mag: np.ndarray, sr: int, fft_size: int, fmin: float = 60.0, fmax: float = 2000.0,
           tuning_cents: float = 0.0) -> np.ndarray:
    out = np.zeros(12)
    lib().bg_chroma(mag, len(mag), float(sr), fft_size, fmin, fmax, tuning_cents, out)
    return out


def note_name(freq: float, tuning_cents: float = 0.0) -> str:
    """'A2 +7c' style name of a frequency (cents relative to the tuning-corrected grid)."""
    midi = 69 + 12 * np.log2(freq / 440.0) - tuning_cents / 100
    m = int(round(midi))
    cents = int(round((midi - m) * 100))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}{'' if cents == 0 else f' {cents:+d}c'}"


def analyze(y: np.ndarray, sr: int, fft_size: int = 8192, max_peaks: int = 12) -> dict:
    """Full frequency report of a mono signal (see native/freq.c)."""
    mag = avg_spectrum(y, fft_size)
    L = lib()
    feats = np.zeros(4)
    L.bg_spectral_features(mag, len(mag), float(sr), fft_size, feats)
    edges = np.array([BANDS[0][1]] + [b[2] for b in BANDS], dtype=np.float64)
    bands = np.zeros(len(BANDS))
    L.bg_band_energy(mag, len(mag), float(sr), fft_size, edges, len(BANDS), bands)
    f, d = peaks(mag, sr, fft_size, max_peaks=max(max_peaks, 24))
    tune = tuning(f, d)
    full = chroma(mag, sr, fft_size, 60, 2000, tune)
    bass = chroma(mag, sr, fft_size, 30, 260, tune)
    return {
        "tuning_cents": round(tune, 1),
        "peaks": [{"hz": round(float(fr), 2), "note": note_name(float(fr)), "db": round(float(db), 1)}
                  for fr, db in list(zip(f, d))[:max_peaks]],
        "bands_db": {name: round(float(v), 1) for (name, _, _), v in zip(BANDS, bands)},
        "centroid_hz": round(float(feats[0]), 1), "rolloff85_hz": round(float(feats[1]), 1),
        "flatness": round(float(feats[2]), 4),
        "pitch_classes": {NOTE_NAMES[i]: round(float(v), 2) for i, v in enumerate(full)},
        "bass_pitch_classes": {NOTE_NAMES[i]: round(float(v), 2) for i, v in enumerate(bass)},
    }


def top_notes(pcs: dict[str, float], k: int = 4, floor: float = 0.25) -> str:
    items = sorted(pcs.items(), key=lambda kv: -kv[1])
    return " ".join(f"{n} {v:.2f}" for n, v in items[:k] if v >= floor)
