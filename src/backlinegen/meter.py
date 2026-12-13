"""Meter (beat grouping) and bar phase (which beat is "1")."""

import numpy as np

# Default grouping for a number of beats per bar.
DEFAULT_GROUPING = {2: [2], 3: [3], 4: [2, 2], 5: [3, 2], 6: [3, 3], 7: [2, 2, 3], 8: [3, 3, 2], 9: [2, 2, 2, 3]}


def parse_meter(s: str) -> list[int] | None:
    """'auto' -> None; '4' -> [2, 2]; '3+2' -> [3, 2]; '6/8' -> [3, 3]; '7/8' -> [2, 2, 3]."""
    s = s.strip().lower()
    if s == "auto":
        return None
    if not all(part.isdigit() for part in s.replace("+", "/").split("/")):
        raise ValueError(f"bad meter {s!r}: use auto, 3, 4, 6/8, 3+2, 2+2+3, ...")
    if "+" in s:
        g = [int(x) for x in s.split("+")]
        if any(x < 1 for x in g):
            raise ValueError(f"bad meter {s!r}")
        return g
    n = int(s.split("/")[0])
    if n not in DEFAULT_GROUPING:
        raise ValueError(f"unsupported meter {s!r}; give the grouping explicitly, e.g. 2+2+2+3")
    return list(DEFAULT_GROUPING[n])


def meter_name(grouping: list[int]) -> str:
    return "+".join(map(str, grouping))


def beat_accents(y: np.ndarray, sr: int, grid: np.ndarray) -> np.ndarray:
    """One accent value per beat: spectral flux + low-end flux + loudness, z-scored."""
    import librosa

    hop = 256
    S = np.abs(librosa.stft(y, hop_length=hop, n_fft=2048))
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    feats = [
        librosa.onset.onset_strength(S=librosa.amplitude_to_db(S), sr=sr, hop_length=hop),
        librosa.onset.onset_strength(S=librosa.amplitude_to_db(S[f < 250]), sr=sr, hop_length=hop),
        0.5 * librosa.feature.rms(S=S)[0],
    ]
    fr = librosa.time_to_frames(grid, sr=sr, hop_length=hop)
    acc = np.zeros(len(grid))
    for x in feats:
        v = np.array([x[max(0, i - 1):i + 3].max() if i < len(x) else 0.0 for i in fr])
        acc += (v - v.mean()) / (v.std() + 1e-9)
    return acc


def detect_beats_per_bar(acc: np.ndarray, candidates=(3, 4, 5, 6, 7)) -> tuple[int, dict]:
    """Best-effort: the bar length (in beats) at which the accent pattern repeats most.

    Uses the beat grid, so it works with a drifting tempo. Ties go to 4.
    """
    a = acc - acc.mean()
    scores = {}
    for n in candidates:
        if len(a) <= 2 * n:
            continue
        scores[n] = float(np.corrcoef(a[:-n], a[n:])[0, 1])
    if not scores:
        return 4, scores
    best = max(scores, key=scores.get)
    if 4 in scores and scores[4] >= scores[best] - 0.03:
        best = 4
    return best, scores


def template(grouping: list[int]) -> np.ndarray:
    """Expected accent per beat: strong on 1, medium on other group starts."""
    n = sum(grouping)
    t = np.full(n, -0.5)
    pos = 0
    for i, g in enumerate(grouping):
        t[pos] = 1.0 if i == 0 else 0.5
        pos += g
    return t


def change_scores(change_beats: np.ndarray, grouping: list[int], weights=None) -> np.ndarray:
    """Per candidate phase: how well chord changes fall on bar starts (1.0) / group starts (0.5)."""
    n = sum(grouping)
    tmpl = np.clip(template(grouping), -0.25, None)
    sc = np.zeros(n)
    weights = np.ones(len(change_beats)) if weights is None else np.asarray(weights)
    for b, w in zip(change_beats, weights):
        k = int(round(b))
        if abs(b - k) > 0.25:  # change between beats: ignore
            continue
        for p in range(n):
            sc[p] += w * tmpl[(k - p) % n]
    return sc


def downbeat_votes(tracker_downbeats: np.ndarray, n: int) -> tuple[np.ndarray, float]:
    """Per phase: share of the tracker's downbeats that fall on it. Also returns the best share."""
    votes = np.zeros(n)
    for b in tracker_downbeats:
        k = int(round(b))
        if abs(b - k) <= 0.25:
            votes[k % n] += 1
    total = votes.sum()
    return (votes / total, float(votes.max() / total)) if total else (votes, 0.0)


def find_downbeat(acc: np.ndarray, grouping: list[int], change_beats: np.ndarray | None = None,
                  tracker_downbeats: np.ndarray | None = None, min_tracker_share: float = 0.5,
                  change_weights=None
                  ) -> tuple[int, list[int], str]:
    """First "1" from up to three votes, each z-scored and summed:
    beat accents, chord changes (they mostly land on bar starts) and the beat
    tracker's own downbeats (used only if at least `min_tracker_share` of them
    agree on one position; trackers are trained mostly on 4/4 and get lost in odd meters).
    Returns (phase, accent phase per section, description).
    """
    phase_acc, sections = find_phase(acc, grouping)
    n = sum(grouping)
    idx = np.arange(len(acc))
    tmpl = template(grouping)
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9) if v.std() > 0 else v * 0
    total = z(np.array([np.array([acc[(idx - p) % n == k].mean() for k in range(n)]) @ tmpl for p in range(n)]))
    used = ["accents"]
    if change_beats is not None and len(change_beats) >= 4:
        total = total + z(change_scores(change_beats, grouping, change_weights))
        used.append("chord changes")
    if tracker_downbeats is not None and len(tracker_downbeats) >= 4:
        votes, share = downbeat_votes(tracker_downbeats, n)
        if share >= min_tracker_share:
            total = total + 2 * z(votes)
            used.append(f"tracker downbeats ({share:.0%} agree)")
    phase = int(np.argmax(total))
    desc = " + ".join(used) + ("" if phase == phase_acc else f" (accents alone: beat {phase_acc})")
    return phase, sections, desc


def find_phase(acc: np.ndarray, grouping: list[int], window: int | None = None) -> tuple[int, list[int]]:
    """Beat index (0..n-1) of the first "1", plus the phase found in each section (consistency check)."""
    n = sum(grouping)
    tmpl = template(grouping)
    idx = np.arange(len(acc))

    def scores(sl):
        out = []
        for p in range(n):
            pos = (idx[sl] - p) % n
            prof = np.array([acc[sl][pos == k].mean() if np.any(pos == k) else 0.0 for k in range(n)])
            out.append(prof @ tmpl)
        return out

    window = window or 10 * n
    per_section = [int(np.argmax(scores(slice(s, s + window))))
                   for s in range(0, max(1, len(acc) - window + 1), max(1, window // 2))]
    return int(np.argmax(scores(slice(None)))), per_section
