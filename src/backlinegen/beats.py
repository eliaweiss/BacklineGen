"""Beat tracking that follows a free (non-metronome) tempo."""

import pathlib

import numpy as np


_trackers: dict = {}


def track_beats(wav: pathlib.Path, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """(beat times, downbeat times) in seconds from beat_this (CPJKU). Weights download on first use;
    the model is kept for the next call."""
    if device not in _trackers:
        from beat_this.inference import File2Beats

        _trackers[device] = File2Beats(checkpoint_path="final0", device=device, dbn=False)
    beats, downbeats = _trackers[device](str(wav))
    return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)


def dominant_period(beats: np.ndarray) -> float:
    """Most common beat interval (s): the tracker's main beat level."""
    ibi = np.diff(beats)
    ibi = ibi[(ibi > 0.2) & (ibi < 1.6)]
    hist, edges = np.histogram(ibi, bins=np.arange(0.2, 1.625, 0.025))
    hist = np.convolve(hist, [1, 2, 1], mode="same")  # light smoothing
    peak = edges[np.argmax(hist)] + 0.0125
    near = ibi[np.abs(ibi - peak) < 0.12 * peak]
    return float(np.median(near)) if len(near) else float(peak)


def fill_grid(beats: np.ndarray, beat_sec: float | None = None, tol: float = 0.25,
              adapt: float = 0.25) -> np.ndarray:
    """A continuous beat grid that follows the player's tempo (phase-locked loop).

    Steps one beat at a time from the first tracked beat. If a tracked beat lies
    within `tol` beats of where the next beat is expected, the grid snaps to it
    and the local tempo adapts by `adapt`; otherwise the beat is placed by the
    current tempo. This copes with trackers that switch to half time (missing
    beats), double time (extra beats) or follow syncopations for a while.
    """
    beats = np.sort(np.asarray(beats, dtype=float))
    if len(beats) < 3:
        raise SystemExit("Too few beats detected; is the recording rhythmic?")
    period = beat_sec or dominant_period(beats)
    p0 = period
    grid = [beats[0]]
    t, end = beats[0], beats[-1] + 0.5 * period
    while t + period <= end:
        expected = t + period
        i = int(np.searchsorted(beats, expected))
        cands = [beats[j] for j in (i - 1, i) if 0 <= j < len(beats)]
        best = min(cands, key=lambda b: abs(b - expected))
        if abs(best - expected) <= tol * period and best > t + 0.5 * period:
            period = (1 - adapt) * period + adapt * (best - t)
            period = float(np.clip(period, 0.7 * p0, 1.3 * p0))  # don't run away
            t = best
        else:
            t = expected
        grid.append(t)
    return np.array(grid)
