"""backlinegen: solo guitar/piano recording -> MIDI backing track (bass, keys, drums) + mix."""

import argparse
import json
import pathlib
import time

import numpy as np

from . import __version__
from .arrange import STYLES, arrange
from .audio import decode, download, fingerprint, is_url, to_wav
from .beats import fill_grid, track_beats
from .chords import bar_cell, change_times, parse_cell, per_span, read_csv, recognize, write_csv
from .meter import (DEFAULT_GROUPING, beat_accents, detect_beats_per_bar, find_downbeat, meter_name,
                    parse_meter)
from .midi import build_midi, grid_time, note_on_times, single_track

ANALYSIS_SR = 22050


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        prog="backlinegen",
        description="Turn a solo guitar or piano recording into a MIDI backing track that follows "
                    "its tempo, bars and chords, and mix it with the recording.")
    p.add_argument("input", help="audio file (mp3, wav, m4a, flac, ...) or a YouTube / yt-dlp URL")
    p.add_argument("-o", "--out-dir", help="output folder (default: <input name>_backline)")
    p.add_argument("--isolate", metavar="STEM",
                   help="first separate STEM (guitar, piano, vocals, bass, ...) from a full mix with Demucs "
                        "and build the backing for it; stems go to <out>/stems (needs the [stems] extra)")
    p.add_argument("--sep-model", help="Demucs model for --isolate (default: htdemucs_6s for guitar/piano, "
                                       "htdemucs_ft otherwise)")
    p.add_argument("--meter", default="auto",
                   help="beats per bar and grouping: auto, 3, 4, 6, 3+2, 2+3, 2+2+3, ... (default: auto)")
    p.add_argument("--style", default="basic", choices=sorted(STYLES), help="arrangement style (default: basic)")
    p.add_argument("--phase", type=int, help="override: beat index (0-based) of the first downbeat")
    p.add_argument("--beat-ms", type=float, help="override the beat length used to fill skipped beats")
    p.add_argument("--reanalyze", action="store_true",
                   help="redo beat and chord detection and overwrite chords.csv (your edits are lost)")
    p.add_argument("--chord-rate", default="auto", choices=["auto", "bar", "group"],
                   help="one chord per bar, or per beat group (e.g. 2+2 halves); auto picks per song")
    p.add_argument("--flip-share", type=float, default=0.1,
                   help="power-chord detection: a root labelled both major and minor at least this share "
                        "of the time, with a weak third in the audio, is played as a 5 chord (default 0.1)")
    p.add_argument("--no-count-in", dest="count_in", action="store_false",
                   help="silence instead of hi-hat ticks in bars without a chord")
    p.add_argument("--bass-program", type=int, default=33, help="GM program for bass (default 33, fingered bass)")
    p.add_argument("--keys-program", type=int, default=0, help="GM program for keys (default 0 piano; 4 = e-piano)")
    p.add_argument("--humanize", type=int, default=6, help="+- velocity randomisation (default 6)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-render", dest="render", action="store_false", help="write MIDI only")
    p.add_argument("--stems", action="store_true", help="also render bass/keys/drums to separate wav files")
    p.add_argument("--soundfont", help="path to a .sf2 (default: GeneralUser GS, downloaded once)")
    p.add_argument("--backing-gain-db", type=float, default=-3.0, help="backing level in the mix (default -3)")
    p.add_argument("--device", default="cpu", help="torch device for the models: cpu, mps, cuda (default cpu)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = p.parse_args(argv)

    src = download(args.input, pathlib.Path(".")).resolve() if is_url(args.input) \
        else pathlib.Path(args.input).expanduser().resolve()
    if not src.exists():
        raise SystemExit(f"not found: {src}")
    stem = src.stem.replace(" ", "_")
    out = pathlib.Path(args.out_dir or f"{stem}_backline").resolve()
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # 0. Optional: isolate the instrument from a full mix; it then replaces the input everywhere.
    if args.isolate:
        from .separate import model_for, separate

        stems = separate(src, out / "stems", args.sep_model or model_for(args.isolate), args.device,
                         two_stems=args.isolate, prefix=f"{stem}_", log=log)
        src = stems[args.isolate]
        log(f"using isolated {args.isolate}: {src.name} (the rest of the song: {stems[f'no_{args.isolate}'].name})")

    # 1. Analysis (cached): beats + chord segments.
    analysis_path = out / "analysis.json"
    source_id = fingerprint(src)
    analysis = json.loads(analysis_path.read_text()) if analysis_path.exists() else None
    if args.reanalyze or not analysis or analysis.get("source") != source_id:
        wav = to_wav(src, out / "analysis_input.wav")
        log("tracking beats (beat_this) ...")
        t = time.perf_counter()
        beats, downbeats = track_beats(wav, args.device)
        log(f"  {len(beats)} beats, {len(downbeats)} downbeats in {time.perf_counter() - t:.1f}s")
        log("recognising chords (lv-chordia) ...")
        t = time.perf_counter()
        segments = recognize(wav, None if args.device == "cpu" else args.device)
        log(f"  {len(segments)} chord segments in {time.perf_counter() - t:.1f}s")
        analysis = {"source": source_id, "beats": beats.tolist(), "downbeats": downbeats.tolist(),
                    "segments": segments}
        analysis_path.write_text(json.dumps(analysis))
        wav.unlink(missing_ok=True)
        fresh = True
    else:
        log(f"using cached analysis ({analysis_path.name}); --reanalyze to redo it")
        fresh = False

    # 2. Beat grid, meter, bar phase.
    grid = fill_grid(np.array(analysis["beats"]), args.beat_ms / 1000 if args.beat_ms else None)
    ibi = np.diff(grid)
    log(f"beat grid: {len(grid)} beats, median {np.median(ibi) * 1000:.0f} ms "
        f"({60 / np.median(ibi):.0f} BPM), 5-95%: {np.percentile(ibi, 5) * 1000:.0f}-{np.percentile(ibi, 95) * 1000:.0f} ms")
    y = decode(src, ANALYSIS_SR, 1)[:, 0]
    acc = beat_accents(y, ANALYSIS_SR, grid)
    grouping = parse_meter(args.meter)
    if grouping is None:
        n, scores = detect_beats_per_bar(acc)
        grouping = list(DEFAULT_GROUPING[n])
        log(f"meter (auto): {meter_name(grouping)}  scores {', '.join(f'{k}:{v:+.2f}' for k, v in scores.items())}"
            f"  -> pass --meter if this is wrong")
    n = sum(grouping)
    ch_times, ch_weights = change_times(analysis["segments"])
    change_beats = np.interp(ch_times, grid, np.arange(len(grid)))
    if args.phase is not None:
        phase = args.phase % n
        log(f"meter {meter_name(grouping)}, first downbeat: beat {phase} (given)")
    else:
        tracker_db = (np.interp(analysis["downbeats"], grid, np.arange(len(grid)))
                      if analysis.get("downbeats") else None)
        phase, sections, method = find_downbeat(acc, grouping, change_beats, tracker_db,
                                                change_weights=ch_weights)
        stable = len(set(sections)) == 1
        log(f"meter {meter_name(grouping)}, first downbeat at {grid[phase]:.2f}s (beat {phase}) from {method}; "
            f"{'accents agree in every section' if stable else 'accents vary by section: check by ear, use --phase'}")
    bar_beat0 = list(range(phase, len(grid), n))
    bar_starts = np.array([grid[b] for b in bar_beat0])
    bar_ends = np.array([grid_time(grid, b + n) for b in bar_beat0])

    # 3. Chord chart (editable CSV).
    csv_path = out / "chords.csv"
    meter_s = meter_name(grouping)
    groups = list(zip(np.cumsum([0] + grouping[:-1]), grouping))
    existing = read_csv(csv_path) if csv_path.exists() else (None, {})
    csv_key = f"{meter_s}@beat{phase}/{args.chord_rate}"  # bars moved or rate changed -> redetect
    if csv_path.exists() and not fresh and existing[0] == csv_key and len(existing[1]) == len(bar_beat0):
        cells = [existing[1].get(i + 1, "N") for i in range(len(bar_beat0))]
        log(f"using {csv_path.name} (edit it and re-run to change chords)")
    else:
        # one chord per beat group, then merged per bar ("Am" or "Dm F")
        span_s = [grid_time(grid, b + s) for b in bar_beat0 for s, _ in groups]
        span_e = [grid_time(grid, b + s + g) for b in bar_beat0 for s, g in groups]
        rows = per_span(analysis["segments"], np.array(span_s), np.array(span_e), y, ANALYSIS_SR, args.flip_share)
        k = len(groups)
        split = [len({x["chord"] for x in rows[i * k:(i + 1) * k]}) > 1 for i in range(len(bar_beat0))]
        rate = args.chord_rate
        if rate == "auto":
            share = sum(split) / max(1, len(split))
            rate = "group" if k > 1 and share >= 0.4 else "bar"
            log(f"chord rate (auto): {rate} - {share:.0%} of bars change chord inside the bar")
        if rate == "bar":  # one chord per bar: detect over the whole bar
            rows = per_span(analysis["segments"], bar_starts, bar_ends, y, ANALYSIS_SR, args.flip_share)
            k = 1
        cells, detected, notes = [], [], []
        for i in range(len(bar_beat0)):
            r = rows[i * k:(i + 1) * k]
            cells.append(bar_cell([x["chord"] for x in r]))
            detected.append(bar_cell([x["detected"] for x in r]))
            notes.append("; ".join(dict.fromkeys(x["note"] for x in r if x["note"])))
        write_csv(csv_path, bar_starts, cells, detected, notes, csv_key)
        if csv_path.exists() and existing[1] and not fresh:
            log(f"meter/bars changed: rewrote {csv_path.name} from detection")
        log(f"wrote {csv_path.name}: {len(cells)} bars")
    try:
        chords = [parse_cell(c, len(groups)) for c in cells]
    except ValueError as e:
        raise SystemExit(f"{csv_path.name}: {e}")
    names = cells
    (out / "chart.txt").write_text(chart_text(names, bar_starts, meter_s))
    with open(out / "bars.txt", "w") as f:  # Audacity label track
        for i, (t, c) in enumerate(zip(bar_starts, names), 1):
            f.write(f"{t:.4f}\t{t:.4f}\t{i}: {c}\n")
    print(chart_text(names, bar_starts, meter_s, max_lines=12))

    # 4. Arrange + MIDI.
    style = STYLES[args.style]
    notes = arrange(chords, bar_beat0, grouping, style, args.count_in, args.seed, args.humanize)
    markers, prev = [], None
    for i, (b0, c) in enumerate(zip(bar_beat0, names), 1):
        if c != prev:
            markers.append((b0, f"bar {i}: {c}"))
            prev = c
    mid = build_midi(notes, grid, phase, n, markers, {"bass": args.bass_program, "keys": args.keys_program})
    mid_path = out / f"{stem}_backing.mid"
    mid.save(mid_path)
    got = sorted(note_on_times(mid_path))
    want = sorted(grid_time(grid, nt.start) for nt in notes)
    err = float(np.max(np.abs(np.array(got) - np.array(want)))) * 1000 if got else 0.0
    log(f"wrote {mid_path.name}: {len(notes)} notes, style '{args.style}', timing error vs beat grid {err:.2f} ms")

    # 5. Render + mix.
    if args.render:
        from .render import default_soundfont, render, write_mixes

        sf2 = pathlib.Path(args.soundfont).expanduser() if args.soundfont else default_soundfont()
        log(f"rendering with {sf2.name} ...")
        backing = render(mid_path, out / f"{stem}_backing.wav", sf2)
        paths = write_mixes(src, backing, out / stem, args.backing_gain_db)
        log(f"wrote {stem}_backing.wav, {paths['mix'].name}, {paths['split'].name} (L source / R backing)")
        if args.stems:
            for name in ("bass", "keys", "drums"):
                sm = out / f"{stem}_{name}.mid"
                single_track(mid, name).save(sm)
                render(sm, out / f"{stem}_{name}.wav", sf2)
            log("wrote stems: bass, keys, drums (.mid + .wav)")
    log(f"done in {time.perf_counter() - t_start:.1f}s -> {out}")


def chart_text(names: list[str], starts, meter: str, per_line: int = 4, max_lines: int | None = None) -> str:
    lines = [f"meter {meter}, {len(names)} bars"]
    for k in range(0, len(names), per_line):
        if max_lines and len(lines) > max_lines:
            lines.append(f"  ... ({len(names) - k} more bars, see chart.txt)")
            break
        cells = " | ".join(f"{c:5s}" for c in names[k:k + per_line])
        lines.append(f"{k + 1:4d} {starts[k]:7.2f}s | {cells} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
