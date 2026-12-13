"""Chord recognition (lv-chordia), one chord per bar, and chord-name handling."""

import csv
import pathlib
import re
from dataclasses import dataclass

import numpy as np

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
PC = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "Fb": 4, "E#": 5, "F": 5, "F#": 6, "Gb": 6,
      "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11, "B#": 0}

# Chord-name suffix -> intervals above the root.
QUALITIES = {
    "": [0, 4, 7], "m": [0, 3, 7], "5": [0, 7], "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11],
    "m7": [0, 3, 7, 10], "6": [0, 4, 7, 9], "m6": [0, 3, 7, 9], "dim": [0, 3, 6], "dim7": [0, 3, 6, 9],
    "m7b5": [0, 3, 6, 10], "aug": [0, 4, 8], "sus2": [0, 2, 7], "sus4": [0, 5, 7], "9": [0, 4, 7, 10, 14],
    "add9": [0, 4, 7, 14], "m9": [0, 3, 7, 10, 14], "mmaj7": [0, 3, 7, 11],
}
# lv-chordia / Harte quality -> our suffix.
HARTE = {
    "maj": "", "min": "m", "5": "5", "7": "7", "maj7": "maj7", "min7": "m7", "maj6": "6", "min6": "m6",
    "dim": "dim", "dim7": "dim7", "hdim7": "m7b5", "aug": "aug", "sus2": "sus2", "sus4": "sus4",
    "9": "9", "maj9": "maj7", "min9": "m9", "minmaj7": "mmaj7", "1": "5",
}
DEGREE = {"1": 0, "b2": 1, "2": 2, "b3": 3, "3": 4, "4": 5, "b5": 6, "5": 7, "#5": 8, "6": 9, "b7": 10, "7": 11, "9": 2}

_NAME_RE = re.compile(r"^([A-G][#b]?)(" + "|".join(sorted(map(re.escape, QUALITIES), key=len, reverse=True))
                      + r")?(?:/([A-G][#b]?))?$")


@dataclass(frozen=True)
class Chord:
    root: int                 # pitch class 0-11
    quality: str              # key of QUALITIES
    bass: int | None = None   # pitch class of a slash bass, if any

    @property
    def name(self) -> str:
        s = NOTE_NAMES[self.root] + self.quality
        if self.bass is not None and self.bass != self.root:
            s += "/" + NOTE_NAMES[self.bass]
        return s

    @property
    def bass_pc(self) -> int:
        return self.root if self.bass is None else self.bass


def parse_name(name: str) -> Chord | None:
    """'Am', 'D5', 'G7', 'C/E', 'N' (no chord) -> Chord or None."""
    name = name.strip()
    if name in ("", "N", "X", "-"):
        return None
    m = _NAME_RE.match(name)
    if not m:
        raise ValueError(f"can't read chord {name!r}; use names like Am, D5, G7, Fmaj7, C/E, N")
    return Chord(PC[m.group(1)], m.group(2) or "", PC[m.group(3)] if m.group(3) else None)


def parse_harte(label: str) -> Chord | None:
    """lv-chordia labels: 'A:min', 'D:maj', 'D:min/5', 'G:7', 'N'."""
    if label in ("N", "X") or ":" not in label and label not in PC:
        return None
    root, _, rest = label.partition(":")
    qual, _, bass = (rest or "maj").partition("/")
    q = HARTE.get(qual, "m" if qual.startswith("min") else "")
    r = PC[root]
    b = (r + DEGREE[bass]) % 12 if bass in DEGREE else None
    return Chord(r, q, b)


def recognize(wav: pathlib.Path, device: str | None = None) -> list[tuple[float, float, str]]:
    """Time-stamped chord segments from lv-chordia (large-vocabulary ensemble, ISMIR 2019)."""
    import inspect
    import warnings

    import lv_chordia

    fn = lv_chordia.chord_recognition
    fn = getattr(fn, "chord_recognition", fn)  # module in newer releases, function in 1.1.0
    kwargs = {"chord_dict_name": "submission"}
    if device and "device" in inspect.signature(fn).parameters:  # only newer (git) releases
        kwargs["device"] = device
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # old regex escape warnings inside the package
        segs = fn(str(wav.resolve()), **kwargs)
    return [(float(s["start_time"]), float(s["end_time"]), str(s["chord"])) for s in segs]


def per_span(segments, bar_starts: np.ndarray, bar_ends: np.ndarray, y: np.ndarray, sr: int,
            flip_share: float = 0.1, weak_third: float = 0.4, rare_share: float = 0.25) -> list[dict]:
    """One chord per time span (a bar or a beat group): the root that sounds longest wins.

    Quality is decided per root across the whole song:
    - Power chords: with no third played, the recogniser flips between major and
      minor for that root. A root becomes a "5" chord when it is labelled both
      ways (minority >= `flip_share` of its maj+min time) AND the audio's third
      is weak in its bars (median third/root energy < `weak_third`). A song that
      really uses both D and Dm has strong thirds, so it keeps both.
    - Rare labels: an odd quality (e.g. one sus4) for a root that is otherwise
      always the same chord is replaced by that root's usual quality, unless it
      makes up at least `rare_share` of the root's time.
    """
    import librosa

    # Song-wide time per (root, quality).
    song: dict[int, dict[str, float]] = {}
    for a, b, lab in segments:
        ch = parse_harte(lab)
        if ch is not None:
            song.setdefault(ch.root, {})
            song[ch.root][ch.quality] = song[ch.root].get(ch.quality, 0) + (b - a)

    # Pass 1: root + raw quality per bar, and the third strength in the audio.
    hop = 512
    C = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    bars = []
    for s, e in zip(bar_starts, bar_ends):
        votes: dict[int, float] = {}
        quals: dict[int, dict[str, float]] = {}
        none = 0.0
        for a, b, lab in segments:
            ov = min(e, b) - max(s, a)
            if ov <= 0:
                continue
            ch = parse_harte(lab)
            if ch is None:
                none += ov
                continue
            votes[ch.root] = votes.get(ch.root, 0) + ov
            quals.setdefault(ch.root, {})
            quals[ch.root][ch.quality] = quals[ch.root].get(ch.quality, 0) + ov
        if not votes or none > 0.6 * (e - s):
            bars.append(None)
            continue
        root = max(votes, key=votes.get)
        cover = float(votes[root] / max(e - s, 1e-9))
        f0 = int(s * sr / hop)
        c = C[:, f0:max(f0 + 1, int(e * sr / hop))].mean(1)
        third = max(c[(root + 3) % 12], c[(root + 4) % 12]) / max(c[root], c[(root + 7) % 12], 1e-9)
        bars.append((root, max(quals[root], key=quals[root].get), float(third), cover))

    # Pass 2: decide each root's song-wide quality.
    thirds: dict[int, list[float]] = {}
    for bar in bars:
        if bar:
            thirds.setdefault(bar[0], []).append(bar[2])
    usual: dict[int, tuple[str, str]] = {}
    for root, q in song.items():
        maj, mi = q.get("", 0.0), q.get("m", 0.0)
        flip = min(maj, mi) / (maj + mi) if maj + mi else 0.0
        med = float(np.median(thirds.get(root, [1.0])))
        name = NOTE_NAMES[root]
        if flip >= flip_share and med < weak_third:
            usual[root] = ("5", f"power chord: heard as {name} {maj / (maj + mi):.0%} / {name}m {mi / (maj + mi):.0%}, "
                                f"weak third ({med:.2f})")
        else:
            best = max(q, key=q.get)
            usual[root] = (best, f"usual {Chord(root, best).name}")

    out = []
    for bar in bars:
        if bar is None:
            out.append({"chord": "N", "detected": "N", "note": "no chord", "coverage": 0.0})
            continue
        root, q, _third, cover = bar
        detected = Chord(root, q).name
        uq, why = usual[root]
        note = ""
        if uq == "5" and q in ("", "m", "5"):
            q, note = "5", why
        elif q not in ("", "m") and song[root].get(q, 0) / sum(song[root].values()) < rare_share:
            q, note = uq, f"rare {detected} -> {why}"
        if q not in QUALITIES:  # a label we can't voice: plain triad
            q = "m" if "m" in q else ""
        out.append({"chord": Chord(root, q).name, "detected": detected, "note": note,
                    "coverage": round(cover, 2)})
    return out


def tonic_root(segments) -> int | None:
    """Best guess for the home chord's root.

    Songs usually end on the home chord, so the root of the last chord wins unless
    it is rare (under half the time of the most-used root); then the most-used root.
    """
    t: dict[int, float] = {}
    last = None
    for a, b, lab in segments:
        ch = parse_harte(lab)
        if ch is not None:
            t[ch.root] = t.get(ch.root, 0) + (b - a)
            last = ch.root
    if not t:
        return None
    top = max(t, key=t.get)
    return last if last is not None and t[last] >= 0.5 * t[top] else top


def change_times(segments, tonic_weight: float = 2.0) -> tuple[list[float], list[float]]:
    """(times, weights) where the chord root changes, ignoring no-chord gaps.

    Arrivals on the tonic get `tonic_weight`: phrases tend to land on the home
    chord on beat 1, which tells beat 1 from beat 3 when chords change every half bar.
    """
    tonic = tonic_root(segments)
    times, weights, prev = [], [], None
    for a, _b, lab in segments:
        ch = parse_harte(lab)
        if ch is None:
            continue
        if prev is not None and ch.root != prev:
            times.append(a)
            weights.append(tonic_weight if ch.root == tonic else 1.0)
        prev = ch.root
    return times, weights


def bar_cell(names: list[str]) -> str:
    """Per-group chord names of one bar -> CSV cell: 'Am' if all equal, else 'Dm F'."""
    return names[0] if len(set(names)) == 1 else " ".join(names)


def parse_cell(cell: str, n_groups: int) -> list[Chord | None]:
    """CSV cell -> one chord per beat group. 'Am' fills the bar; 'Dm F' gives one per group."""
    parts = cell.split() or ["N"]
    if len(parts) == 1:
        parts = parts * n_groups
    if len(parts) != n_groups:
        raise ValueError(f"{cell!r}: give 1 chord or {n_groups} chords (one per beat group)")
    return [parse_name(x) for x in parts]


CSV_FIELDS = ["bar", "start_s", "beats", "chord", "bass", "detected", "coverage", "note"]


def parse_bass_line(cell: str | None, n_beats: int) -> list[int | None] | None:
    """Bass-line cell -> one pitch class per beat, or None (no line: the style plays the bass).
    'G A B C C' = one note per beat; '-' holds the note before it, e.g. 'G - - C -'."""
    parts = (cell or "").split()
    if not parts:
        return None
    if len(parts) != n_beats:
        raise ValueError(f"bass line {cell!r}: give {n_beats} notes, one per beat ('-' holds the previous note)")
    if parts[0] == "-":
        raise ValueError(f"bass line {cell!r}: the first beat needs a note")
    out = []
    for x in parts:
        if x == "-":
            out.append(None)
        elif x in PC:
            out.append(PC[x])
        else:
            raise ValueError(f"bass line {cell!r}: can't read note {x!r}; use C, C#, Db, ... B or '-'")
    return out


def write_csv(path: pathlib.Path, rows: list[dict], key: str) -> None:
    """rows: dicts with CSV_FIELDS. `key` identifies the bar layout the chart belongs to."""
    with open(path, "w", newline="") as f:
        f.write(f"# layout={key}  Edit 'chord' (Am, D5, G7, C/E, N = none; 'Dm F' = one chord per beat group)"
                " and re-run.\n")
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_csv(path: pathlib.Path) -> tuple[str | None, list[dict]]:
    """Returns (layout key from the header, rows)."""
    lines = path.read_text().splitlines()
    key = None
    if lines and lines[0].startswith("#"):
        m = re.search(r"(?:layout|meter)=(\S+)", lines[0])
        key = m.group(1) if m else None
        lines = lines[1:]
    return key, list(csv.DictReader(lines))
