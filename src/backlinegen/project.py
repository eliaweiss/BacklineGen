"""A BacklineGen project: one song, its analysis cache, settings, bar layout, chord chart and outputs.

Everything lives in one folder, so the steps can be run, inspected and corrected
separately (by the CLI, by hand, or by an agent through the MCP server):

  project.json    which audio the project is about
  settings.json   meter, phase, re-sync points, chord rate, style, ... (edit via update())
  analysis.json   cached model output: beats, downbeats, chord segments
  chords.csv      the chord chart, one row per bar (hand edits are kept while the layout is unchanged)
  chart.txt, bars.txt, <name>_backing.mid, <name>_backing.wav, <name>_mix.wav, <name>_split.wav
"""

import dataclasses
import json
import pathlib
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .arrange import STYLES, arrange, bar_groups
from .audio import decode, download, fingerprint, is_url, to_wav
from .beats import fill_grid, track_beats
from .chords import (bar_cell, change_times, parse_bass_line, parse_cell, per_span, read_csv, recognize,
                     write_csv)
from .meter import (DEFAULT_GROUPING, beat_accents, detect_beats_per_bar, find_downbeat, meter_name,
                    parse_meter)
from .midi import build_midi, grid_time, note_on_times, single_track, without_track

ANALYSIS_SR = 22050
Log = Callable[[str], None]


def _print_log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@dataclass
class Settings:
    meter: str = "auto"              # auto, 4, 3, 6/8, 3+2, 2+2+3, ...
    phase: int | None = None         # grid beat index of the first "1" (None = detect)
    chord_rate: str = "auto"         # auto | bar | group
    resync: dict[str, int] = field(default_factory=dict)  # {"bar": shift}: that bar starts `shift` beats later
    anchors: list[float] = field(default_factory=list)  # downbeat times (s): "a bar starts here"
    flip_share: float = 0.1          # power-chord detection threshold
    beat_ms: float | None = None     # force the beat length (ms) for the grid
    style: str = "basic"
    bass_program: int = 33
    keys_program: int = 0
    count_in: bool = True
    humanize: int = 6
    seed: int = 0
    backing_gain_db: float = -3.0
    soundfont: str | None = None
    tuning_cents: float | None = None  # backing detune; None = match the recording (measured), 0 = A440
    drum_loop: str | None = None     # prompt for AI drum loops (Stable Audio 3) that replace the MIDI drums in the audio
    drum_loop_seed: int = 0          # first seed; loops seed .. seed + variations - 1
    drum_loop_raw: bool = False      # send the prompt as written (no tempo / "no melody" added)
    drum_loop_variations: int = 4    # loops generated; the one whose pattern repeats most clearly is used
    drum_loop_pick: int | None = None  # use this loop (1-based) instead of the automatic choice
    drum_loop_gain_db: float = 0.0   # drum loop level (0 = about 4 dB under the recording in the mix)

    LAYOUT_FIELDS = ("meter", "phase", "chord_rate", "resync", "anchors", "flip_share", "beat_ms")


@dataclass
class Layout:
    grid: np.ndarray                  # beat times (s)
    accents: np.ndarray               # per-beat accent strength
    grouping: list[int]               # beat groups of a regular bar, e.g. [3, 2]
    phase: int                        # grid beat of bar 1 (before re-sync of bar 1)
    bars: list[tuple[int, int]]       # (start grid beat, length in beats) per bar
    meter_scores: dict | None         # auto-meter scores (None if the meter was given)
    phase_method: str
    accent_sections: list[int]        # accent-only phase per section (consistency)
    change_beats: np.ndarray          # chord-change positions in grid beats
    change_weights: list[float]
    tracker_downbeats: np.ndarray | None

    @property
    def meter(self) -> str:
        return meter_name(self.grouping)

    def bar_start_s(self, k: int) -> float:
        return grid_time(self.grid, self.bars[k][0])

    def bar_end_s(self, k: int) -> float:
        b0, length = self.bars[k]
        return grid_time(self.grid, b0 + length)

    def bar_of_beat(self, beat: float) -> int:
        """0-based bar index containing a (fractional) grid beat."""
        starts = [b for b, _ in self.bars]
        return max(0, int(np.searchsorted(starts, beat, side="right")) - 1)


class Project:
    def __init__(self, path: str | pathlib.Path, log: Log = _print_log):
        self.dir = pathlib.Path(path).expanduser().resolve()
        self.log = log
        meta_path = self.dir / "project.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"not a BacklineGen project (no project.json): {self.dir}")
        self.meta = json.loads(meta_path.read_text())
        self.settings = self._load_settings()
        self._analysis = None
        self._audio = None
        self._layout = None

    # ── creation / settings ─────────────────────────────────────────────────
    @classmethod
    def create(cls, audio: str, out_dir: str | None = None, isolate: str | None = None,
               sep_model: str | None = None, device: str = "cpu", log: Log = _print_log) -> "Project":
        """Creates (or reopens) the project folder for an audio file or URL."""
        src = download(audio, pathlib.Path(".")).resolve() if is_url(audio) \
            else pathlib.Path(audio).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"not found: {src}")
        stem = src.stem.replace(" ", "_")
        out = pathlib.Path(out_dir).expanduser().resolve() if out_dir else src.parent / f"{stem}_backline"
        out.mkdir(parents=True, exist_ok=True)
        source = src
        if isolate:
            from .separate import model_for, separate

            stems = separate(src, out / "stems", sep_model or model_for(isolate), device,
                             two_stems=isolate, prefix=f"{stem}_", log=log)
            source = stems[isolate]
            log(f"using isolated {isolate}: {source.name}")
        meta = {"input": str(src), "source": str(source), "name": stem, "isolate": isolate}
        (out / "project.json").write_text(json.dumps(meta, indent=1))
        return cls(out, log)

    def _load_settings(self) -> Settings:
        p = self.dir / "settings.json"
        if not p.exists():
            return Settings()
        data = json.loads(p.read_text())
        known = {f.name for f in dataclasses.fields(Settings)}
        return Settings(**{k: v for k, v in data.items() if k in known})

    def update(self, **changes) -> list[str]:
        """Changes settings (persisted). Returns the names that changed."""
        changed = []
        for k, v in changes.items():
            if not hasattr(self.settings, k):
                raise ValueError(f"unknown setting {k!r}")
            if k == "resync" and v is not None:
                v = {str(int(b)): int(s) for b, s in dict(v).items() if int(s) != 0}
            if k == "anchors" and v is not None:
                v = sorted({round(float(t), 3) for t in (v.values() if isinstance(v, dict) else v)})
            if k == "style" and v not in STYLES:
                raise ValueError(f"unknown style {v!r}; choose from {sorted(STYLES)}")
            if k == "meter" and v is not None:
                parse_meter(str(v))  # validate
            if getattr(self.settings, k) != v:
                setattr(self.settings, k, v)
                changed.append(k)
        (self.dir / "settings.json").write_text(json.dumps(dataclasses.asdict(self.settings), indent=1))
        if set(changed) & set(Settings.LAYOUT_FIELDS):
            self._layout = None
        return changed

    def set_source(self, audio: str | pathlib.Path, note: str = "") -> None:
        """Use another audio file for this project (e.g. a separated stem or a preprocessed version).
        The cached analysis no longer matches it, so the next step re-runs detection."""
        src = pathlib.Path(audio).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"not found: {src}")
        self.meta["source"] = str(src)
        self._tuning = None
        if note:
            self.meta.setdefault("source_history", []).append(f"{src.name}: {note}")
        (self.dir / "project.json").write_text(json.dumps(self.meta, indent=1))
        self._audio = self._layout = None

    @property
    def name(self) -> str:
        return self.meta["name"]

    @property
    def source(self) -> pathlib.Path:
        return pathlib.Path(self.meta["source"])

    # ── analysis (models, cached) ───────────────────────────────────────────
    def analyze(self, reanalyze: bool = False, device: str = "cpu") -> dict:
        path = self.dir / "analysis.json"
        if self._analysis is None and path.exists():
            self._analysis = json.loads(path.read_text())
        a = self._analysis
        if not reanalyze and a and a.get("source") == fingerprint(self.source) and "downbeats" in a:
            return a
        wav = to_wav(self.source, self.dir / "analysis_input.wav")
        self.log("tracking beats (beat_this) ...")
        t = time.perf_counter()
        beats, downbeats = track_beats(wav, device)
        self.log(f"  {len(beats)} beats, {len(downbeats)} downbeats in {time.perf_counter() - t:.1f}s")
        self.log("recognising chords (lv-chordia) ...")
        t = time.perf_counter()
        segments = recognize(wav, None if device == "cpu" else device)
        self.log(f"  {len(segments)} chord segments in {time.perf_counter() - t:.1f}s")
        wav.unlink(missing_ok=True)
        self._analysis = {"source": fingerprint(self.source), "beats": beats.tolist(),
                          "downbeats": downbeats.tolist(), "segments": segments}
        path.write_text(json.dumps(self._analysis))
        self._layout = None
        return self._analysis

    def audio(self) -> np.ndarray:
        if self._audio is None:
            self._audio = decode(self.source, ANALYSIS_SR, 1)[:, 0]
        return self._audio

    # ── layout: beat grid, meter, bars ──────────────────────────────────────
    def layout(self) -> Layout:
        if self._layout is not None:
            return self._layout
        a = self.analyze()
        s = self.settings
        grid = fill_grid(np.array(a["beats"]), s.beat_ms / 1000 if s.beat_ms else None)
        acc = beat_accents(self.audio(), ANALYSIS_SR, grid)
        grouping = parse_meter(s.meter)
        scores = None
        if grouping is None:
            nb, scores = detect_beats_per_bar(acc)
            grouping = list(DEFAULT_GROUPING[nb])
        n = sum(grouping)
        ch_times, ch_weights = change_times(a["segments"])
        change_beats = np.interp(ch_times, grid, np.arange(len(grid)))
        tracker_db = np.interp(a["downbeats"], grid, np.arange(len(grid))) if a.get("downbeats") else None
        phase_acc_sections: list[int] = []
        if s.phase is not None:
            phase, method = int(s.phase), "given"
        else:
            phase, phase_acc_sections, method = find_downbeat(acc, grouping, change_beats, tracker_db,
                                                              change_weights=ch_weights)
        if s.anchors:
            # Downbeat anchors: bars start at the given times; beats in between are re-counted.
            grid, bars = anchored_layout(grid, np.sort(np.array(a["beats"])), s.anchors, n, ch_times)
            acc = beat_accents(self.audio(), ANALYSIS_SR, grid)
            change_beats = np.interp(ch_times, grid, np.arange(len(grid)))
            if tracker_db is not None:
                tracker_db = np.interp(a["downbeats"], grid, np.arange(len(grid)))
            phase, method = bars[0][0], f"{len(s.anchors)} downbeat anchors" + (
                " (resync ignored while anchors are set)" if s.resync else "")
        else:
            # bars, with re-sync points: bar k starts `shift` beats later than the regular grid
            resync = {int(k): int(v) for k, v in s.resync.items()}
            starts, b, k = [], max(0, phase + resync.get(1, 0)), 1
            while b < len(grid):
                starts.append(b)
                k += 1
                b = b + n + resync.get(k, 0)
            lengths = [y - x for x, y in zip(starts, starts[1:])] + [n]
            bars = [(st, max(1, ln)) for st, ln in zip(starts, lengths)]
        self._layout = Layout(grid, acc, grouping, phase, bars, scores, method, phase_acc_sections,
                              change_beats, ch_weights, tracker_db)
        return self._layout

    def layout_key(self) -> str:
        lay, s = self.layout(), self.settings
        rs = ",".join(f"{k}:{v}" for k, v in sorted(s.resync.items(), key=lambda kv: int(kv[0])))
        an = ",".join(f"{t:g}" for t in s.anchors)
        return f"{lay.meter}@beat{lay.phase}/{s.chord_rate}/rs[{rs}]/an[{an}]/b{len(lay.bars)}"

    # ── chord chart ─────────────────────────────────────────────────────────
    def chart(self, redetect: bool = False) -> list[dict]:
        """One row per bar: bar, start_s, beats, chord, detected, coverage, note.

        Uses chords.csv when it matches the current layout (so hand edits survive);
        otherwise detects the chords again and rewrites it.
        """
        lay = self.layout()
        csv_path = self.dir / "chords.csv"
        key = self.layout_key()
        if csv_path.exists() and not redetect:
            old_key, rows = read_csv(csv_path)
            if old_key == key and len(rows) == len(lay.bars):
                return rows
        rows = self._detect_chart(lay)
        write_csv(csv_path, rows, key)
        self._write_aux(rows)
        return rows

    def _detect_chart(self, lay: Layout) -> list[dict]:
        a, s = self.analyze(), self.settings
        groups_per_bar = [bar_groups(lay.grouping, length) for _, length in lay.bars]
        span_s, span_e, owner = [], [], []
        for k, ((b0, _), groups) in enumerate(zip(lay.bars, groups_per_bar)):
            pos = 0
            for g in groups:
                span_s.append(grid_time(lay.grid, b0 + pos))
                span_e.append(grid_time(lay.grid, b0 + pos + g))
                owner.append(k)
                pos += g
        y = self.audio()
        g_rows = per_span(a["segments"], np.array(span_s), np.array(span_e), y, ANALYSIS_SR, s.flip_share)
        per_bar_rows: list[list[dict]] = [[] for _ in lay.bars]
        for k, r in zip(owner, g_rows):
            per_bar_rows[k].append(r)
        rate = s.chord_rate
        split_share = np.mean([len({r["chord"] for r in rs}) > 1 for rs in per_bar_rows]) if per_bar_rows else 0
        if rate == "auto":
            rate = "group" if len(lay.grouping) > 1 and split_share >= 0.4 else "bar"
            self.log(f"chord rate (auto): {rate} - {split_share:.0%} of bars change chord inside the bar")
        if rate == "bar":
            starts = np.array([lay.bar_start_s(k) for k in range(len(lay.bars))])
            ends = np.array([lay.bar_end_s(k) for k in range(len(lay.bars))])
            per_bar_rows = [[r] for r in per_span(a["segments"], starts, ends, y, ANALYSIS_SR, s.flip_share)]
        out = []
        for k, rs in enumerate(per_bar_rows):
            out.append({
                "bar": k + 1, "start_s": f"{lay.bar_start_s(k):.3f}", "beats": lay.bars[k][1],
                "chord": bar_cell([r["chord"] for r in rs]),
                "detected": bar_cell([r["detected"] for r in rs]),
                "coverage": f"{min(r['coverage'] for r in rs):.2f}",
                "note": "; ".join(dict.fromkeys(r["note"] for r in rs if r["note"])),
            })
        return out

    def set_chords(self, edits: dict) -> list[dict]:
        """edits: {bar number: chord cell}, e.g. {12: "Dm F", 13: "D5"}. Validated, saved, returned."""
        lay = self.layout()
        rows = self.chart()
        for bar, cell in edits.items():
            k = int(bar) - 1
            if not 0 <= k < len(rows):
                raise ValueError(f"bar {bar} out of range 1..{len(rows)}")
            parse_cell(str(cell), len(bar_groups(lay.grouping, lay.bars[k][1])))  # validate
            rows[k]["chord"] = str(cell).strip()
            rows[k]["note"] = "edited"
        write_csv(self.dir / "chords.csv", rows, self.layout_key())
        self._write_aux(rows)
        return [rows[int(b) - 1] for b in edits]

    def set_bass(self, edits: dict) -> list[dict]:
        """edits: {bar number: bass line}, e.g. {19: "G A B C C"} - one note per beat, '-' holds the
        note before, "" goes back to the style's bass. Validated, saved in chords.csv, returned."""
        lay = self.layout()
        rows = self.chart()
        for bar, cell in edits.items():
            k = int(bar) - 1
            if not 0 <= k < len(rows):
                raise ValueError(f"bar {bar} out of range 1..{len(rows)}")
            parse_bass_line(str(cell), lay.bars[k][1])  # validate
            rows[k]["bass"] = " ".join(str(cell).split())
        write_csv(self.dir / "chords.csv", rows, self.layout_key())
        return [rows[int(b) - 1] for b in edits]

    def _write_aux(self, rows: list[dict]) -> None:
        (self.dir / "chart.txt").write_text(chart_text(rows, self.layout().meter))
        with open(self.dir / "bars.txt", "w") as f:  # Audacity label track
            for r in rows:
                f.write(f"{float(r['start_s']):.4f}\t{float(r['start_s']):.4f}\t{r['bar']}: {r['chord']}\n")

    # ── MIDI + audio ────────────────────────────────────────────────────────
    def build(self, out: pathlib.Path | None = None) -> tuple[pathlib.Path, int, float]:
        """Writes <name>_backing.mid (or `out`). Returns (path, number of notes, max timing error in ms)."""
        lay, s = self.layout(), self.settings
        rows = self.chart()
        groups_per_bar = [bar_groups(lay.grouping, length) for _, length in lay.bars]
        chords, bass_lines = [], []
        for r, groups in zip(rows, groups_per_bar):
            try:
                chords.append(parse_cell(r["chord"], len(groups)))
                bass_lines.append(parse_bass_line(r.get("bass"), sum(groups)))
            except ValueError as e:
                raise ValueError(f"chords.csv bar {r['bar']}: {e}") from None
        notes = arrange(chords, [(b0, g) for (b0, _), g in zip(lay.bars, groups_per_bar)],
                        STYLES[s.style], s.count_in, s.seed, s.humanize, bass_lines)
        markers, prev = [], None
        for (b0, length), r in zip(lay.bars, rows):
            label = r["chord"] if length == sum(lay.grouping) else f"{r['chord']} ({length} beats)"
            if label != prev:
                markers.append((b0, f"bar {r['bar']}: {label}"))
                prev = label
        mid = build_midi(notes, lay.grid, lay.bars, markers, {"bass": s.bass_program, "keys": s.keys_program,
                          **({"drums": STYLES[s.style].kit} if STYLES[s.style].kit is not None else {})},
                         self.backing_tuning())
        path = out or self.dir / f"{self.name}_backing.mid"
        mid.save(path)
        got = np.array(sorted(note_on_times(path)))
        want = np.array(sorted(grid_time(lay.grid, nt.start) for nt in notes))
        err = float(np.max(np.abs(got - want))) * 1000 if len(got) and len(got) == len(want) else float("nan")
        self._mid = mid
        return path, len(notes), err

    def backing_tuning(self) -> float:
        """Cents to detune the backing by: the setting, or the recording's measured tuning (native C
        spectrum); small offsets (< 3 cents) are ignored. 0 if the analyser can't be built."""
        if self.settings.tuning_cents is not None:
            return float(self.settings.tuning_cents)
        if getattr(self, "_tuning", None) is None:
            try:
                from . import freq

                self._tuning = float(freq.analyze(self.audio(), ANALYSIS_SR)["tuning_cents"])
            except Exception as e:  # no clang etc.: play at A440
                self.log(f"tuning not measured ({e}); backing at A440")
                self._tuning = 0.0
        return self._tuning if abs(self._tuning) >= 3 else 0.0

    def render(self, stems: bool = False) -> dict[str, pathlib.Path]:
        """MIDI -> audio with FluidSynth, plus mix and split with the recording."""
        from .render import default_soundfont, render, write_mixes

        mid_path, _, _ = self.build()
        s = self.settings
        sf2 = pathlib.Path(s.soundfont).expanduser() if s.soundfont else default_soundfont()
        backing_wav = self.dir / f"{self.name}_backing.wav"
        loop = None
        if s.drum_loop:
            # the audio uses the AI drum loop instead of the MIDI drums (the .mid keeps its drum track)
            import soundfile as sf

            from .loops import loop_drums
            from .render import SR

            tmp_mid = self.dir / f"{self.name}_backing_nodrums.mid"
            without_track(self._mid, "drums").save(tmp_mid)
            backing = render(tmp_mid, backing_wav, sf2)
            tmp_mid.unlink(missing_ok=True)
            n = max(len(backing), int(round((self.layout().grid[-1] + 2) * SR)))
            loop, self.loop_report = loop_drums(self, n, self.log)
            backing = np.pad(backing, ((0, n - len(backing)), (0, 0))) + loop[:n]
            sf.write(backing_wav, backing, SR)
        else:
            backing = render(mid_path, backing_wav, sf2)
        paths = {"midi": mid_path, "backing": backing_wav}
        if loop is not None:
            paths["loop_drums"] = self.dir / f"{self.name}_loop_drums.wav"
        paths.update(write_mixes(self.source, backing, self.dir / self.name, s.backing_gain_db))
        if stems:
            for inst in ("bass", "keys", "drums"):
                if inst == "drums" and loop is not None:
                    import shutil

                    shutil.copyfile(self.dir / f"{self.name}_loop_drums.wav", self.dir / f"{self.name}_drums.wav")
                    paths[inst] = self.dir / f"{self.name}_drums.wav"
                    continue
                sm = self.dir / f"{self.name}_{inst}.mid"
                single_track(self._mid, inst).save(sm)
                render(sm, self.dir / f"{self.name}_{inst}.wav", sf2)
                paths[inst] = self.dir / f"{self.name}_{inst}.wav"
        return paths


def snap_to_beat(t: float, tracked: np.ndarray, period: float, tol: float = 0.3) -> float:
    """Nearest tracked beat within `tol` beats of t, else the next one after t (chords often
    anticipate the beat), else t itself."""
    i = int(np.searchsorted(tracked, t))
    near = [tracked[j] for j in (i - 1, i) if 0 <= j < len(tracked)]
    best = min(near, key=lambda b: abs(b - t)) if near else t
    if abs(best - t) <= tol * period:
        return float(best)
    after = tracked[i] if i < len(tracked) else None
    if after is not None and after - t <= 0.75 * period:
        return float(after)
    return float(t)


def anchored_layout(grid: np.ndarray, tracked: np.ndarray, anchors: list[float], n: int,
                    change_times: list[float] | None = None) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Beat grid and bars from downbeat anchors ("a bar starts at this time").

    Each anchor is snapped to a tracked beat. Between two anchors the number of beats is
    re-counted from the local tempo, the beats are spaced evenly and snapped to tracked
    beats where one is close; the beats fill bars of `n`, and a remainder becomes one
    shorter bar before the next anchor. Before the first and after the last anchor the
    original grid is kept and bars are counted from the anchor.
    """
    from .beats import dominant_period

    period = dominant_period(tracked)
    A = sorted({round(snap_to_beat(t, tracked, period), 4) for t in anchors})
    pre = [float(g) for g in grid if g < A[0] - 0.3 * period]
    new, starts_lengths = list(pre), []
    idx0 = len(new)
    m = idx0 // n
    starts_lengths += [(idx0 - n * (m - j), n) for j in range(m)]  # bars before the first anchor
    for t0, t1 in zip(A, A[1:]):
        # local beat length from the tracker's own beats near the main beat level
        # (syncopated / half-time detections are ignored), else the song's main beat
        ib = np.diff(tracked[(tracked >= t0 - 0.5 * period) & (tracked <= t1 + 0.5 * period)])
        ib = ib[np.abs(ib - period) < 0.15 * period]
        p_loc = float(np.median(ib)) if len(ib) >= 3 else period
        k = max(1, int(round((t1 - t0) / p_loc)))
        start_idx = len(new)
        for j in range(k):
            b = t0 + (t1 - t0) * j / k
            if j:  # snap inner beats to a close tracked beat
                i = int(np.searchsorted(tracked, b))
                near = [tracked[q] for q in (i - 1, i) if 0 <= q < len(tracked)]
                c = min(near, key=lambda x: abs(x - b)) if near else b
                b = float(c) if abs(c - b) < 0.2 * p_loc else b
            new.append(float(b))
        q, r = divmod(k, n)
        lengths = [n] * q + ([r] if r else [])
        if r and q and change_times:
            seg = new[start_idx:start_idx + k]
            ch = [c for c in change_times if t0 < c < t1]

            def score(lens):
                pos, hits = 0, 0
                for ln in lens[:-1]:  # inner bar lines
                    pos += ln
                    bt = seg[pos] if pos < len(seg) else t1
                    hits += sum(abs(c - bt) < 0.3 * p_loc for c in ch)
                return hits

            options = [[n] * j + [r] + [n] * (q - j) for j in range(q + 1)]
            lengths = max(reversed(options), key=score)  # ties -> remainder at the end
        pos = start_idx
        for ln in lengths:
            starts_lengths.append((pos, ln))
            pos += ln
    last_idx = len(new)
    new.append(A[-1])
    new += [float(g) for g in grid if g > A[-1] + 0.3 * period]
    pos = last_idx
    while pos < len(new):
        starts_lengths.append((pos, n))
        pos += n
    return np.array(new), starts_lengths


def chart_text(rows: list[dict], meter: str, per_line: int = 4, max_lines: int | None = None,
               first_bar: int = 1, last_bar: int | None = None) -> str:
    """Readable chart, 4 bars per line. Irregular bars show their length, e.g. 'Dm(2)'."""
    rows = [r for r in rows if first_bar <= int(r["bar"]) <= (last_bar or 10 ** 9)]
    n = sum(int(x) for x in meter.split("+"))
    lines = [f"meter {meter}, bars {rows[0]['bar']}-{rows[-1]['bar']}" if rows else f"meter {meter}, no bars"]
    for k in range(0, len(rows), per_line):
        if max_lines and len(lines) > max_lines:
            lines.append(f"  ... ({len(rows) - k} more bars)")
            break
        chunk = rows[k:k + per_line]
        cells = " | ".join(f"{r['chord'] + ('' if int(r['beats']) == n else '(' + str(r['beats']) + ')'):6s}"
                           for r in chunk)
        lines.append(f"{int(chunk[0]['bar']):4d} {float(chunk[0]['start_s']):7.2f}s | {cells} |")
    return "\n".join(lines) + "\n"
