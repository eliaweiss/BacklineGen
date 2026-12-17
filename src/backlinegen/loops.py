"""Drum loops from a local AI model, cut to the song's bars.

A text prompt ("Persian tombak and daf") becomes a few 30 s percussion loops at the song's tempo, made
on this computer by Stable Audio 3 Small-Music (Apple Silicon, MLX). The steadiest one is cut into
bars that fit the song's meter (the model only plays simple meters; a 3+2 bar is built from a 3-beat
and a 2-beat piece of the loop, each starting on a strong stroke), and warped so that every beat
lands on the recording's own beat. Pitch is kept.

Stable Audio 3 runs in its own environment (its dependencies are not BacklineGen's):
    git clone https://github.com/Stability-AI/stable-audio-3 ~/work/stable-audio-3
    cd ~/work/stable-audio-3/optimized/mlx && ./install.sh -y --download sm-music
or set BACKLINEGEN_SA3_DIR to its optimized/mlx folder. Placing the loop needs Rubber Band
(brew install rubberband).

Steps (each testable on its own):
  loop_grid      beats of the loop at the song's beat level, snapped to the strokes
  beat_features  per-beat stroke pattern (for the cycle) and accent (low "dum" stroke first)
  find_cycle     how many beats the pattern repeats after; its "1" is the strongest accent
  plan           which loop beat plays on each song beat, group by group
  render_warped  join the chosen beats in song order and warp them onto the song's beats
"""

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from .arrange import bar_groups
from .audio import decode
from .beats import dominant_period, fill_grid, track_beats

SR = 48000          # = render.SR (the backing's rate)
PRE = 0.012         # cut this long before each beat, so strokes stay whole
XFADE = 0.008       # crossfade where the plan jumps to another place in the loop (< PRE: ends before the stroke)
LOOP_SECONDS = 30
SA3_HINT = ("Drum loops need Stable Audio 3 (MLX, Apple Silicon) in its own environment:\n"
            "  git clone https://github.com/Stability-AI/stable-audio-3 ~/work/stable-audio-3\n"
            "  cd ~/work/stable-audio-3/optimized/mlx && ./install.sh -y --download sm-music\n"
            "or set BACKLINEGEN_SA3_DIR to its optimized/mlx folder.")


# ── generation (Stable Audio 3, separate process) ──────────────────────────────

def find_sa3() -> pathlib.Path | None:
    """The optimized/mlx folder of a Stable Audio 3 checkout with its venv installed."""
    cands = [os.environ.get("BACKLINEGEN_SA3_DIR"),
             "~/work/stable-audio-3/optimized/mlx",
             "~/.cache/backlinegen/stable-audio-3/optimized/mlx",
             "~/stable-audio-3/optimized/mlx"]
    for c in cands:
        if not c:
            continue
        d = pathlib.Path(c).expanduser()
        if (d / "scripts" / "sa3_mlx.py").exists() and (d / ".venv" / "bin" / "python").exists():
            return d
    return None


HAND_DRUMS = ("tombak", "zarb", "daf", "dayereh", "darbuka", "doumbek", "dumbek", "riq", "bendir", "frame drum",
              "tabla", "djembe", "conga", "bongo", "cajon", "hand drum", "dhol", "udu", "pandeiro", "tambourine")


def loop_prompt(prompt: str, bpm: float, raw: bool = False, grouping: list[int] | None = None) -> str:
    """The text sent to the model. The user's words describe the sound; the tempo and "no melody" are
    added ("solo hand drums" when they name hand drums, which keeps a drum kit out). For meters with
    3-beat groups (3, 6/8, 3+2, 2+2+3, ...) "6/8" is added too: the model can't play odd meters, but with
    it most loops have 8-16 beat phrases with several strong strokes instead of a plain 4-beat pattern
    (7 of 8 seeds vs 2 of 8), which gives the bars more to draw from. raw: as written."""
    p = prompt.strip().rstrip(".")
    if raw:
        return p
    kind = "solo hand drums" if any(w in p.lower() for w in HAND_DRUMS) else "solo percussion"
    if "loop" not in p.lower():
        p += " percussion loop"
    meter = ", 6/8" if grouping and 3 in grouping else ""
    return f"{p}{meter}, {bpm:.0f} BPM, {kind}, dry, no melody"


def prompt_bpm(beat_s: float) -> float:
    """The song's beat as a BPM the model plays well (it keeps the tempo it is given; half/double is fine)."""
    bpm = 60 / beat_s
    while bpm < 70:
        bpm *= 2
    while bpm > 190:
        bpm /= 2
    return bpm


def generate(jobs: list[tuple[str, int, pathlib.Path]], log=print) -> list[pathlib.Path]:
    """Loops for (full prompt, seed, output path) jobs, in one Stable Audio 3 process (the models load
    once). Cached: a file made with the same prompt and seed is reused."""
    def key(prompt, seed):
        return {"prompt": prompt, "seed": seed, "seconds": LOOP_SECONDS, "model": "sa3 sm-music"}

    def done(prompt, seed, out):
        meta = out.with_suffix(".json")
        return out.exists() and meta.exists() and json.loads(meta.read_text()).get("key") == key(prompt, seed)

    todo = [(pr, sd, out) for pr, sd, out in jobs if not done(pr, sd, out)]
    if todo:
        todo[0][2].parent.mkdir(parents=True, exist_ok=True)
        log(f"generating {len(todo)} drum loop(s) with Stable Audio 3: {todo[0][0]!r} ...")
        t = time.perf_counter()
        run_sa3([{"prompt": pr, "seed": sd, "seconds": LOOP_SECONDS, "out": str(out)} for pr, sd, out in todo], log)
        for pr, sd, out in todo:
            out.with_suffix(".json").write_text(json.dumps({"key": key(pr, sd)}, indent=1))
        log(f"  {len(todo)} loop(s) in {time.perf_counter() - t:.1f}s")
    return [out for _, _, out in jobs]


def run_sa3(spec: list[dict], log=print) -> None:
    """Run Stable Audio 3 jobs (see sa3_batch.py) in one process; raises if a file is missing."""
    sa3 = find_sa3()
    if sa3 is None:
        raise RuntimeError(SA3_HINT)
    proc = subprocess.Popen([str(sa3 / ".venv" / "bin" / "python"), str(pathlib.Path(__file__).with_name("sa3_batch.py")),
                             str(sa3), json.dumps(spec)], cwd=sa3, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for line in proc.stdout:
        if line.startswith("SA3_DONE"):
            _, secs, out = line.split(" ", 2)
            log(f"  {pathlib.Path(out.strip()).name}: {secs}s")
    err = proc.stderr.read()
    tail = " | ".join(err.strip().splitlines()[-4:])
    if proc.wait() != 0:
        raise RuntimeError("Stable Audio 3 failed: " + tail)
    for job in spec:
        if not pathlib.Path(job["out"]).exists():
            raise RuntimeError(f"Stable Audio 3 wrote no {pathlib.Path(job['out']).name}: {tail}")


# ── analysis of a loop ────────────────────────────────────────────────────────

def _onset_env(y: np.ndarray, sr: int, fmax: float | None = None, hop: int = 128) -> tuple[np.ndarray, float]:
    import librosa

    kw = {"fmax": fmax, "n_mels": 12, "n_fft": 4096} if fmax else {"n_mels": 64, "n_fft": 1024}
    S = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hop, **kw)
    return librosa.onset.onset_strength(S=librosa.power_to_db(S), sr=sr, hop_length=hop), hop / sr


def loop_grid(beats: np.ndarray, target_period: float) -> np.ndarray:
    """A continuous grid at the song's beat level from tracked beats (the tracker often counts half time)."""
    per = dominant_period(beats)
    grid = fill_grid(beats, per)
    lvl = int(round(np.log2(per / target_period)))
    if lvl > 0:
        k = 2 ** lvl
        grid = np.interp(np.arange((len(grid) - 1) * k + 1) / k, np.arange(len(grid)), grid)
    elif lvl < 0:
        grid = grid[:: 2 ** -lvl]
    return grid


def snap_to_strokes(grid: np.ndarray, y: np.ndarray, sr: int, win: float = 0.035) -> np.ndarray:
    """Move each beat to the clearest stroke within +-win (beats without a clear stroke stay)."""
    env, dt = _onset_env(y, sr)
    thr = np.percentile(env, 75)
    out = grid.copy()
    for i, t in enumerate(grid):
        a, b = max(int((t - win) / dt), 0), min(int((t + win) / dt) + 1, len(env))
        if b > a:
            j = a + int(np.argmax(env[a:b]))
            if env[j] > thr:
                out[i] = j * dt
    return out


def beat_features(grid: np.ndarray, y: np.ndarray, sr: int, sub: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Per beat: stroke pattern (low band and full band at `sub` points of the beat, for the cycle), and
    accent: the bass stroke (low-band energy rising just after the beat: a tombak/darbuka "dum", a kick)
    plus a little of any stroke on the beat."""
    import librosa

    full, dt = _onset_env(y, sr)
    low, _ = _onset_env(y, sr, fmax=300)
    feats, hit = [], []
    for i in range(len(grid) - 1):
        t0, t1 = grid[i], grid[i + 1]
        v = []
        for env in (low, full):
            for s in range(sub):
                c = t0 + (t1 - t0) * s / sub
                a, b = int((c - 0.03) / dt), int((c + 0.03) / dt) + 1
                v.append(float(env[max(a, 0):max(b, 1)].max()))
        feats.append(v)
        hit.append(v[sub])
    S = np.abs(librosa.stft(y, n_fft=4096, hop_length=512))
    fr = librosa.fft_frequencies(sr=sr, n_fft=4096)
    lowE, dl = S[(fr > 40) & (fr < 200)].sum(0), 512 / sr
    body = np.array([lowE[int(t / dl):int((t + 0.15) / dl) + 1].mean()
                     - lowE[max(0, int((t - 0.1) / dl)):int(t / dl) + 1].mean() for t in grid[:-1]])
    hit = np.array(hit)
    acc = np.clip(body / max(body.max(), 1e-9), 0, None) + 0.3 * hit / max(hit.max(), 1e-9)
    return np.array(feats), acc


def find_cycle(feats: np.ndarray, lags=range(2, 17)) -> tuple[int, float, dict]:
    """Length (beats) of the repeating pattern, and how clearly it repeats (0..1). The smallest length
    close to the best is chosen (a pattern that repeats every 8 beats also repeats every 16)."""
    f = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
    scores = {L: float(np.mean(np.sum(f[:-L] * f[L:], axis=1))) for L in lags if len(f) - L >= 2 * L}
    if not scores:
        raise ValueError("loop too short to find its pattern")
    best = max(scores.values())
    L = min(l for l, s in scores.items() if s >= best - 0.02)
    return L, scores[L], scores


@dataclass
class Loop:
    path: pathlib.Path
    y: np.ndarray            # (n, channels) at SR, stretched to the song's beat
    grid: np.ndarray         # beat times (s) in y
    cycle: int               # pattern length in beats
    phase: int               # beat index of the pattern's "1"
    accent: np.ndarray       # per beat
    score: float             # how clearly the pattern repeats
    stretch: float           # time ratio applied to reach the song's beat

    @property
    def profile(self) -> np.ndarray:
        """Mean accent of each position in the cycle, 1 = the "1"."""
        p = np.array([self.accent[self.phase + q::self.cycle].mean() for q in range(self.cycle)])
        return p / max(p.max(), 1e-9)

    @property
    def strong(self) -> int:
        """Strong strokes in the pattern (at least half the "1")."""
        return int(np.sum(self.profile >= 0.5))

    @property
    def contrast(self) -> int:
        """Strong strokes that stand out: as many as there are, while at most half the beats are strong
        (a pattern where every beat is equally strong has no clear "1" to build bars from)."""
        return self.strong if self.strong <= self.cycle // 2 else self.cycle - self.strong


def analyze_loop(path: pathlib.Path, song_beat: float, beats: np.ndarray | None = None,
                 tmp: pathlib.Path | None = None) -> Loop:
    """beats: the loop's beat times if already known (else beat_this tracks them)."""
    path = pathlib.Path(path)
    if beats is None:
        beats, _ = track_beats(path, "cpu")
    grid = loop_grid(np.asarray(beats, float), song_beat)
    per = float(np.median(np.diff(grid)))
    ratio = song_beat / per
    src = path
    if abs(ratio - 1) > 0.02:  # bring the loop to the song's tempo first (the model usually keeps it)
        tmp = tmp or pathlib.Path(tempfile.mkdtemp())
        src = tmp / f"{path.stem}_x{ratio:.3f}.wav"
        _rubberband(["-t", f"{ratio:.6f}"], path, src)
        grid = grid * ratio
    else:
        ratio = 1.0
    y = decode(src, SR, 2)
    mono = y.mean(1)
    grid = snap_to_strokes(grid, mono, SR)
    feats, acc = beat_features(grid, mono, SR)
    L, score, _ = find_cycle(feats)
    phase = int(np.argmax([acc[p::L].mean() for p in range(L)]))
    return Loop(path, y, grid, L, phase, acc, score, ratio)


# ── placement on the song ────────────────────────────────────────────────────

def plan(groups_per_bar: list[list[int]], profile: np.ndarray, phase: int, n_loop_beats: int,
         skip_cycles: int = 1) -> list[list[int]]:
    """Loop beat (index) for every song beat, bar by bar.

    The loop plays on from where it left off as long as each beat group of the song starts on a
    strong stroke (bar starts on a stroke of at least 0.8 of the "1", other groups 0.5); otherwise it
    jumps ahead to the next "1" (bar start) or the next strong stroke (other groups). The first cycle
    of the loop (often a lead-in) and its last, possibly cut, cycle are not used."""
    L = len(profile)
    first = phase + skip_cycles * L
    n_cycles = (n_loop_beats - 1 - first) // L
    if n_cycles < 1:
        first, n_cycles = phase, max(1, (n_loop_beats - 1 - phase) // L)
    U = n_cycles * L
    strong = [q for q in range(L) if profile[q] >= 0.5]
    k, out = 0, []
    for groups in groups_per_bar:
        bar = []
        for gi, g in enumerate(groups):
            if profile[k % L] < (0.8 if gi == 0 else 0.5):
                if gi == 0:
                    k += (-k) % L
                else:
                    k += min((d for d in range(1, L + 1) if (k + d) % L in strong), default=(-k) % L or L)
            for _ in range(g):
                bar.append(first + k % U)
                k += 1
        out.append(bar)
    return out


def _rubberband(args: list[str], src: pathlib.Path, dst: pathlib.Path) -> None:
    exe = shutil.which("rubberband") or next((p for p in ("/opt/homebrew/bin/rubberband", "/usr/local/bin/rubberband")
                                              if pathlib.Path(p).exists()), None)
    if exe is None:
        raise RuntimeError("Placing a drum loop needs Rubber Band: brew install rubberband (or apt install rubberband-cli)")
    r = subprocess.run([exe, "-q", *args, str(src), str(dst)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("rubberband failed: " + (r.stderr or r.stdout).strip()[-300:])


def render_warped(song_grid: np.ndarray, song_bars: list[tuple[int, int]], src_beats: list[list[int]],
                  loop_grid_s: np.ndarray, y: np.ndarray, n_out: int, tmp: pathlib.Path) -> np.ndarray:
    """Join the chosen loop beats in song order at the loop's own tempo (a run of consecutive loop beats
    stays one piece; a short crossfade only where the plan jumps), then warp the result with a Rubber
    Band time map so that every beat lands on the song's beat. Keeps pitch, and sustained strokes stay
    whole (cutting and placing every beat separately makes ringing low notes cancel at the joins)."""
    xf, pre = int(XFADE * SR), int(PRE * SR)
    seq = [(b0 + j, s) for (b0, _), srcs in zip(song_bars, src_beats) for j, s in enumerate(srcs)
           if b0 + j + 1 < len(song_grid) and s + 1 < len(loop_grid_s)]
    if not seq:
        return np.zeros((n_out, y.shape[1]), np.float32)
    runs, cur = [], [seq[0]]
    for prev, it in zip(seq, seq[1:]):
        if it[1] == prev[1] + 1 and it[0] == prev[0] + 1:
            cur.append(it)
        else:
            runs.append(cur)
            cur = [it]
    runs.append(cur)
    pieces, keys, pos = [], [], 0
    for r in runs:
        a = max(int(loop_grid_s[r[0][1]] * SR) - pre, 0)
        b = int(loop_grid_s[r[-1][1] + 1] * SR) - pre
        seg = y[a:b + xf].astype(np.float32).copy()
        k = min(xf, len(seg) // 2)
        seg[:k] *= np.linspace(0, 1, k)[:, None]
        seg[-k:] *= np.linspace(1, 0, k)[:, None]
        for i, sb in r:
            keys.append((pos + int(loop_grid_s[sb] * SR) - a, int(song_grid[i] * SR)))
        pieces.append((pos, seg))
        pos += b - a
    joined = np.zeros((pos + xf, y.shape[1]), np.float32)
    for start, seg in pieces:
        joined[start:start + len(seg)] += seg
    last_i, last_s = seq[-1]
    off = keys[0][1] - keys[0][0]                      # song frame of joined frame 0
    total_out = keys[-1][1] - off + int((song_grid[last_i + 1] - song_grid[last_i]) * SR)
    joined = joined[:min(keys[-1][0] + int((loop_grid_s[last_s + 1] - loop_grid_s[last_s]) * SR), len(joined))]
    peak = float(np.abs(joined).max()) or 1.0
    src_f, dst_f, map_f = tmp / "joined.wav", tmp / "warped.wav", tmp / "map.txt"
    sf.write(src_f, joined * (0.5 / peak), SR, subtype="FLOAT")  # headroom: Rubber Band clips above 1
    map_f.write_text("".join(f"{ki} {ko - off}\n" for ki, ko in keys))
    _rubberband(["-M", str(map_f), "-D", f"{total_out / SR:.6f}", "--fine"], src_f, dst_f)
    w, _ = sf.read(dst_f, always_2d=True)
    w = w * (peak / 0.5)
    out = np.zeros((n_out, y.shape[1]), np.float32)
    if off < 0:
        w, off = w[-off:], 0
    m = min(len(w), n_out - off)
    if m > 0:
        out[off:off + m] = w[:m]
    return out


def choose(analysed: list["Loop | None"], min_score: float = 0.85) -> int:
    """Index of the loop to use. A loop qualifies when its pattern repeats clearly (score >= min_score,
    at least 3 beats long); among those the richer pattern wins: longer (up to 8 beats), then more
    strong strokes that stand out from weak ones, then the clearer repeat. (Picking just the clearest
    repeat chooses the most mechanical loop.)"""
    have = [(i, a) for i, a in enumerate(analysed) if a is not None]
    if not have:
        raise RuntimeError("none of the generated loops has a steady beat; try another prompt or seed")
    pool = ([(i, a) for i, a in have if a.cycle >= 3 and a.score >= min_score]
            or [(i, a) for i, a in have if a.cycle >= 3] or have)
    return max(pool, key=lambda ia: (min(ia[1].cycle, 8), min(ia[1].contrast, 3), ia[1].score))[0]


# ── the whole step for a project ───────────────────────────────────────────────

def _rms(x: np.ndarray) -> float:
    loud = x[np.abs(x).max(1) > 1e-4]
    return float(np.sqrt(np.mean(loud ** 2))) if len(loud) else 1e-9


def loop_drums(project, n_out: int, log=print) -> tuple[np.ndarray, dict]:
    """Drums for the project's backing from its drum-loop settings: (audio at SR, report).
    Loops are kept in <project>/loops/ and the placed drums in <name>_loop_drums.wav (cached)."""
    s = project.settings
    lay = project.layout()
    beat_s = float(np.median(np.diff(lay.grid)))
    bpm = prompt_bpm(beat_s)
    loops_dir = project.dir / "loops"
    n = max(1, s.drum_loop_variations)
    full = loop_prompt(s.drum_loop, bpm, s.drum_loop_raw, lay.grouping)
    slug = hashlib.sha1(full.encode()).hexdigest()[:8]

    def batch(first: int) -> tuple[list[int], list[pathlib.Path]]:
        sds = list(range(first, first + n))
        return sds, generate([(full, sd, loops_dir / f"loop_{slug}_s{sd}.wav") for sd in sds], log)

    seeds, paths = batch(s.drum_loop_seed)

    cache = project.dir / "loop_drums.json"
    out_wav = project.dir / f"{project.name}_loop_drums.wav"
    grid_sig = hashlib.sha1(np.round(lay.grid, 4).tobytes()).hexdigest()[:12]
    key = {"loops": [p.name for p in paths], "pick": s.drum_loop_pick, "layout": project.layout_key(),
           "grid": grid_sig, "gain_db": s.drum_loop_gain_db, "n": n_out, "v": 5}
    if out_wav.exists() and cache.exists():
        old = json.loads(cache.read_text())
        rest = lambda k: {f: v for f, v in k.items() if f != "loops"}  # noqa: E731
        # the cache may hold a second batch on top of these loops (see below)
        if rest(old.get("key", {})) == rest(key) and old["key"].get("loops", [])[:len(paths)] == key["loops"]:
            y, _ = sf.read(out_wav, always_2d=True, dtype="float32")
            log(f"using placed drum loop {out_wav.name} (cached)")
            return y, old["report"]

    t = time.perf_counter()
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="bl_loop_"))

    def analyse(ps: list[pathlib.Path]) -> list[Loop | None]:
        out = []
        for p in ps:
            try:
                out.append(analyze_loop(p, beat_s, tmp=tmp))
            except (ValueError, SystemExit) as e:
                log(f"  {p.name}: unusable ({e})")
                out.append(None)
        return out

    analysed = analyse(paths)
    phrase = any(a and a.cycle >= 8 and a.score >= 0.85 and a.contrast >= 2 for a in analysed)
    if (s.drum_loop_pick or 0) > n or (not s.drum_loop_pick and not phrase):
        # only plain short patterns: one more batch, for a loop with a phrase (8+ beats, 2+ strong strokes)
        log("no loop with a longer phrase yet; generating another batch" if not s.drum_loop_pick else
            "the picked loop is in the second batch")
        more_seeds, more = batch(s.drum_loop_seed + n)
        seeds, paths, analysed = seeds + more_seeds, paths + more, analysed + analyse(more)
        key["loops"] = [p.name for p in paths]
    if s.drum_loop_pick:
        idx = int(s.drum_loop_pick) - 1
        if not 0 <= idx < len(analysed) or analysed[idx] is None:
            raise ValueError(f"drum_loop_pick {s.drum_loop_pick}: no usable loop with that number")
    else:
        idx = choose(analysed)
    lp = analysed[idx]
    groups = [bar_groups(lay.grouping, length) for _, length in lay.bars]
    src = plan(groups, lp.profile, lp.phase, len(lp.grid))
    drums = render_warped(lay.grid, lay.bars, src, lp.grid, lp.y, n_out, tmp)
    rec = decode(project.source, SR, 2)
    drums *= _rms(rec) / _rms(drums) * 10 ** ((s.drum_loop_gain_db - 1.0) / 20)
    shutil.rmtree(tmp, ignore_errors=True)
    sf.write(out_wav, drums, SR, subtype="FLOAT")
    report = {
        "prompt": full,
        "loops": [{"n": i + 1, "file": str(p), "seed": sd,
                   **({"pattern_beats": a.cycle, "strong_strokes": a.strong, "repeat_score": round(a.score, 2),
                       "stretch": round(a.stretch, 3)} if a else {"unusable": True})}
                  for i, (p, sd, a) in enumerate(zip(paths, seeds, analysed))],
        "chosen": idx + 1,
        "pattern": f"{lp.cycle}-beat pattern, strong strokes on beats {[q + 1 for q in range(lp.cycle) if lp.profile[q] >= 0.5]}",
        "drums": str(out_wav),
        "seconds": round(time.perf_counter() - t, 1),
    }
    cache.write_text(json.dumps({"key": key, "report": report}, indent=1))
    log(f"placed loop {idx + 1} ({lp.cycle}-beat pattern, repeat score {lp.score:.2f}) "
        f"on {len(lay.bars)} bars in {report['seconds']}s")
    return drums, report
