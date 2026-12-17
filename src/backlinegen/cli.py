"""backlinegen: solo guitar/piano recording -> MIDI backing track (bass, keys, drums) + mix."""

import argparse
import time

from . import __version__
from .arrange import STYLES
from .project import Project, chart_text


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_resync(items: list[str]) -> dict[str, int]:
    out = {}
    for it in items or []:
        bar, _, shift = it.partition(":")
        out[str(int(bar))] = int(shift)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(
        prog="backlinegen",
        description="Turn a solo guitar or piano recording into a MIDI backing track that follows "
                    "its tempo, bars and chords, and mix it with the recording.")
    p.add_argument("input", help="audio file (mp3, wav, m4a, flac, ...) or a YouTube / yt-dlp URL")
    p.add_argument("-o", "--out-dir", help="project folder (default: ./<input name>_backline)")
    p.add_argument("--isolate", metavar="STEM",
                   help="first separate STEM (guitar, piano, vocals, bass, ...) from a full mix with Demucs "
                        "and build the backing for it; stems go to <out>/stems (needs the [stems] extra)")
    p.add_argument("--sep-model", help="Demucs model for --isolate (default: htdemucs_6s for guitar/piano, "
                                       "htdemucs_ft otherwise)")
    p.add_argument("--meter", default="auto",
                   help="beats per bar and grouping: auto, 3, 4, 6, 3+2, 2+3, 2+2+3, ... (default: auto)")
    p.add_argument("--style", default="basic", choices=sorted(STYLES), help="arrangement style (default: basic)")
    p.add_argument("--phase", type=int, help="override: beat index (0-based) of the first downbeat")
    p.add_argument("--resync", action="append", metavar="BAR:SHIFT",
                   help="bar BAR starts SHIFT beats later (negative = earlier) than the regular grid, e.g. "
                        "33:-2; the bar before becomes longer/shorter. Repeatable")
    p.add_argument("--anchors", metavar="T1,T2,...",
                   help="downbeat times in seconds (a bar starts at each); beats between them are re-counted. "
                        "Fixes drift; overrides --resync. 'none' clears")
    p.add_argument("--beat-ms", type=float, help="override the beat length used to build the grid")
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
    p.add_argument("--tuning-cents", type=float,
                   help="detune bass/keys by this many cents (default: match the recording's measured tuning; "
                        "0 = A440)")
    p.add_argument("--backing-gain-db", type=float, default=-3.0, help="backing level in the mix (default -3)")
    p.add_argument("--drum-loop", metavar="PROMPT",
                   help="drums from AI-made loops instead of the MIDI drums, e.g. \"Persian tombak and daf\" "
                        "(Stable Audio 3, local; needs its own install, see README)")
    p.add_argument("--drum-loop-variations", type=int, default=4, help="loops to generate (default 4); the "
                   "one whose pattern repeats most clearly is used")
    p.add_argument("--drum-loop-seed", type=int, default=0, help="first loop seed (another seed = other loops)")
    p.add_argument("--drum-loop-pick", type=int, help="use loop N (1-based) instead of the automatic choice")
    p.add_argument("--drum-loop-raw", action="store_true", help="send the --drum-loop prompt exactly as written "
                   "(no tempo or 'no melody' added)")
    p.add_argument("--drum-loop-gain-db", type=float, default=0.0, help="drum loop level (default 0)")
    p.add_argument("--diagnose", action="store_true", help="print the review report (problems + suggested fixes)")
    p.add_argument("--device", default="cpu", help="torch device for the models: cpu, mps, cuda (default cpu)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    from .audio import is_url
    import pathlib
    if args.out_dir is None:
        name = "download" if is_url(args.input) else pathlib.Path(args.input).stem.replace(" ", "_")
        args.out_dir = f"{name}_backline"
    try:
        proj = Project.create(args.input, args.out_dir, args.isolate, args.sep_model, args.device, log)
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    anchors = None if args.anchors is None else (
        [] if args.anchors.strip().lower() == "none" else [float(x) for x in args.anchors.split(",") if x.strip()])
    if anchors is not None:
        proj.update(anchors=anchors)
    proj.update(meter=args.meter, phase=args.phase, chord_rate=args.chord_rate, resync=parse_resync(args.resync),
                flip_share=args.flip_share, beat_ms=args.beat_ms, style=args.style, bass_program=args.bass_program,
                keys_program=args.keys_program, count_in=args.count_in, humanize=args.humanize, seed=args.seed,
                backing_gain_db=args.backing_gain_db, soundfont=args.soundfont, tuning_cents=args.tuning_cents,
                drum_loop=args.drum_loop, drum_loop_variations=args.drum_loop_variations,
                drum_loop_seed=args.drum_loop_seed, drum_loop_pick=args.drum_loop_pick, drum_loop_raw=args.drum_loop_raw,
                drum_loop_gain_db=args.drum_loop_gain_db)
    proj.analyze(reanalyze=args.reanalyze, device=args.device)
    lay = proj.layout()
    import numpy as np
    ibi = np.diff(lay.grid)
    log(f"beat grid: {len(lay.grid)} beats, ~{60 / np.median(ibi):.0f} BPM; meter {lay.meter}"
        f"{' (auto ' + str({k: round(v, 2) for k, v in lay.meter_scores.items()}) + ')' if lay.meter_scores else ''}; "
        f"first downbeat {lay.bar_start_s(0):.2f}s ({lay.phase_method})")
    rows = proj.chart(redetect=args.reanalyze)
    print(chart_text(rows, lay.meter, max_lines=12))
    if args.diagnose:
        from .diagnose import diagnose, format_report
        print(format_report(diagnose(proj)))
    try:
        if args.render:
            paths = proj.render(stems=args.stems)
            log("wrote " + ", ".join(p.name for p in paths.values()))
        else:
            path, n, err = proj.build()
            log(f"wrote {path.name}: {n} notes, timing error vs beat grid {err:.2f} ms")
    except ValueError as e:
        raise SystemExit(str(e))
    log(f"done in {time.perf_counter() - t0:.1f}s -> {proj.dir}")


if __name__ == "__main__":
    main()
