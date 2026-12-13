"""Review report for a project: where the analysis is shaky and what to change.

Designed to be read by a person or an LLM agent. Every finding says what was
measured, why it may be wrong, and (when possible) a concrete fix expressed as
project settings (`resync`, `phase`, `meter`, `chord_rate`) or chord edits.
"""

from collections import Counter

import numpy as np

from .chords import NOTE_NAMES, parse_harte, tonic_root
from .arrange import group_starts
from .meter import template
from .midi import grid_time
from .project import Project, snap_to_beat

SECTION_BARS = 8
LOW_GRID_CONFIDENCE = 0.5
LOW_COVERAGE = 0.55


def _grid_confidence(grid: np.ndarray, tracked: np.ndarray, i0: int, i1: int) -> float:
    g = grid[i0:i1]
    if not len(g):
        return float("nan")
    idx = np.searchsorted(tracked, g)
    near = [min(abs(tracked[j] - t) for j in (i - 1, i) if 0 <= j < len(tracked)) for i, t in zip(idx, g)]
    return float(np.mean(np.array(near) < 0.04))


def _offset_scores(positions, weights, grouping) -> np.ndarray:
    """Score per offset d: how well events at bar positions fit bars that start d beats later."""
    n = sum(grouping)
    tmpl = np.clip(template(grouping), -0.25, None)
    sc = np.zeros(n)
    for pos, w in zip(positions, weights):
        k = int(round(pos))
        if abs(pos - k) > 0.25:
            continue
        for d in range(n):
            sc[d] += w * tmpl[(k - d) % n]
    return sc


def diagnose(p: Project) -> dict:
    a, lay, rows = p.analyze(), p.layout(), p.chart()
    grid, tracked, n = lay.grid, np.sort(np.array(a["beats"])), sum(lay.grouping)
    ibi = np.diff(grid)
    rep: dict = {"project": str(p.dir), "meter": lay.meter, "bars": len(lay.bars), "findings": [], "suggestions": []}
    find, suggest = rep["findings"].append, rep["suggestions"].append

    # Tempo and grid
    conf_all = _grid_confidence(grid, tracked, 0, len(grid))
    rep["tempo"] = {"bpm": round(60 / float(np.median(ibi)), 1),
                    "beat_ms_5_95": [round(float(np.percentile(ibi, 5)) * 1000), round(float(np.percentile(ibi, 95)) * 1000)],
                    "grid_confidence": round(conf_all, 2)}

    # Meter and downbeat
    rep["meter_detection"] = {"chosen": lay.meter, "given": p.settings.meter != "auto",
                              "scores": {str(k): round(v, 2) for k, v in (lay.meter_scores or {}).items()}}
    if lay.meter_scores:
        ranked = sorted(lay.meter_scores.items(), key=lambda kv: -kv[1])
        if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < 0.05:
            find(f"Meter is uncertain: auto scores {dict(ranked[:3])} are close. Ask the user how the bar is counted "
                 f"(e.g. 4, 3, 6/8, 3+2) and set meter.")
    rep["downbeat"] = {"phase": lay.phase, "method": lay.phase_method,
                       "accent_phase_by_section": lay.accent_sections}
    if lay.tracker_downbeats is not None and len(lay.tracker_downbeats):
        votes = Counter(int(round(b)) % n for b in lay.tracker_downbeats)
        rep["downbeat"]["tracker_downbeat_share"] = round(max(votes.values()) / sum(votes.values()), 2)

    # Per-section review
    sections, section_shifts = [], []
    for k0 in range(0, len(lay.bars), SECTION_BARS):
        k1 = min(len(lay.bars), k0 + SECTION_BARS)
        b_start, b_end = lay.bars[k0][0], lay.bars[k1 - 1][0] + lay.bars[k1 - 1][1]
        conf = _grid_confidence(grid, tracked, int(b_start), int(min(b_end, len(grid))))
        sel = (lay.change_beats >= b_start) & (lay.change_beats < b_end)
        pos = [b - lay.bars[lay.bar_of_beat(b)][0] for b in lay.change_beats[sel]]
        w = list(np.array(lay.change_weights)[sel]) if len(lay.change_weights) else []
        sc = _offset_scores(pos, w, lay.grouping)
        best = int(np.argmax(sc)) if len(pos) >= 4 else 0
        apos = np.arange(int(b_start), int(min(b_end, len(grid))))
        aprof = np.zeros(n)
        for b in apos:
            aprof[(b - lay.bars[lay.bar_of_beat(b)][0]) % n] += lay.accents[b]
        tm = template(lay.grouping)
        acc_best = int(np.argmax([np.roll(aprof, -d) @ tm for d in range(n)]))
        sec = {"bars": f"{k0 + 1}-{k1}", "time": f"{grid_time(grid, b_start):.1f}-{grid_time(grid, b_end):.1f}s",
               "grid_confidence": round(conf, 2), "chord_changes": int(sel.sum()),
               "chord_change_offset": best, "accent_offset": acc_best}
        sections.append(sec)
        if conf < LOW_GRID_CONFIDENCE:
            find(f"Bars {sec['bars']} ({sec['time']}): only {conf:.0%} of grid beats match a tracked beat; "
                 f"the beat grid there is extrapolated and may gain or lose beats.")
        if best != 0 and best == acc_best and len(pos) >= 4 and sc[best] - sc[0] > 0.25 * max(1, len(pos)):
            shift = best if best <= n // 2 else best - n
            find(f"Bars {sec['bars']} ({sec['time']}): chord changes and accents both fit bars that start "
                 f"{shift:+d} beat(s) from the current ones. The bar position looks off in this section.")
            section_shifts.append((k0 + 1, shift, sec["bars"]))
    rep["sections"] = sections

    # Home-chord arrivals: where in the bar does the music return to the home chord?
    tonic = tonic_root(a["segments"])
    group_pos = set(group_starts(lay.grouping)) | {g - n for g in group_starts(lay.grouping)}
    arrivals = []
    for b, w in zip(lay.change_beats, lay.change_weights):
        if w <= 1:
            continue
        k = lay.bar_of_beat(b)
        x = b - lay.bars[k][0]
        if x > lay.bars[k][1] / 2 and k + 1 < len(lay.bars):  # just before the next bar line
            k, x = k + 1, b - lay.bars[k + 1][0]
        arrivals.append((float(grid_time(grid, b)), k, float(x)))
    if tonic is not None and len(arrivals) >= 4:
        xs = np.array([x for *_, x in arrivals])
        med = np.array([np.median(xs[max(0, i - 1):i + 2]) for i in range(len(xs))])  # running median of 3
        ref = Counter(np.round(med).astype(int)).most_common(1)[0][0]
        wrap = lambda v: (np.asarray(v) - ref + n / 2) % n - n / 2  # offset from usual, on the bar circle
        xs, med = wrap(xs) + ref, wrap(med) + ref
        rep["home_chord"] = {"root": NOTE_NAMES[tonic], "arrivals": len(arrivals), "usual_position": int(ref),
                             "positions": [(round(t, 1), k + 1, round(x, 1)) for t, k, x in arrivals]}
        off = np.abs(med - ref) >= 0.75
        i = 0
        while i < len(off):
            if not off[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(off) and off[j + 1]:
                j += 1
            if j - i + 1 >= 3:
                run = xs[i:j + 1]
                t0, k0, _ = arrivals[i]
                t1, k1, _ = arrivals[j]
                mid = float(np.median(run))
                spread = float(np.percentile(np.abs(run - mid), 75))  # robust: one edge value can't make a drift
                shift = int(round(mid - ref))
                secs = [sx for sx in sections if int(sx["bars"].split("-")[0]) - 1 <= k1
                        and int(sx["bars"].split("-")[1]) - 1 >= k0]
                acc_agree = any(((sx["accent_offset"] - shift) % n) == 0 and sx["accent_offset"] for sx in secs)
                where = f"{t0:.1f}-{t1:.1f}s (bars {k0 + 1}-{k1 + 1})"
                if spread >= 0.5:
                    find(f"DRIFT {where}: the home chord {NOTE_NAMES[tonic]} lands at "
                         f"{', '.join(f'{v:+.1f}' for v in run)} beats from the bar line (usually {ref:+d}). "
                         f"The grid tempo is off there (grid confidence is low?). Fix with anchors at the arrivals.")
                    per = float(np.median(ibi))
                    picks = range(max(0, i - 1), min(len(arrivals), j + 2))  # the drift + one stable arrival each side
                    times = sorted({round(snap_to_beat(arrivals[q][0] - ref * per, tracked, per), 2) for q in picks})
                    suggest({"action": "anchors", "anchors": times,
                             "why": f"downbeats at the {NOTE_NAMES[tonic]} arrivals across the drift {where} "
                                    f"(assumes the home chord starts a bar here; check the chord timeline)"})
                elif (shift % n) in {g % n for g in group_pos} and not acc_agree:
                    find(f"Note {where}: the home chord arrives {shift:+d} beats from the usual position. That is a "
                         f"beat-group start and the accents do not confirm a shift, so it is probably the song's "
                         f"harmonic rhythm (or anticipation), not an error.")
                else:
                    find(f"SHIFT {where}: the home chord {NOTE_NAMES[tonic]} lands {shift:+d} beats from the usual "
                         f"position for {j - i + 1} arrivals"
                         f"{' and the accents agree' if acc_agree else ''}: bars are offset there.")
                    suggest({"action": "resync", "bar": k0 + 1, "shift": shift,
                             "why": f"{NOTE_NAMES[tonic]} arrivals shifted {shift:+d} beats in {where}"})
            i = j + 1

    # Section-level shifts not already covered by an arrival-based suggestion (first section of each run)
    covered = [(sg["bar"], sg["shift"]) for sg in rep["suggestions"] if sg["action"] == "resync"]
    prev_shift = 0
    for bar, shift, bars in section_shifts:
        near = any(abs(bar - b) <= 2 * SECTION_BARS and (sh - shift) % n == 0 for b, sh in covered)
        if shift != prev_shift and not near:
            suggest({"action": "resync", "bar": bar, "shift": shift,
                     "why": f"chord changes and accents in bars {bars} both sit {shift:+d} beats from the bar lines; "
                            f"find the exact bar with get_chord_timeline"})
        prev_shift = shift

    # Chords
    song: dict[int, Counter] = {}
    for s0, s1, lab in a["segments"]:
        ch = parse_harte(lab)
        if ch:
            song.setdefault(ch.root, Counter())[ch.quality or "maj"] += s1 - s0
    rep["chord_vocabulary"] = {NOTE_NAMES[r]: {q: round(t, 1) for q, t in c.most_common()} for r, c in song.items()}
    counts = Counter(r["chord"] for r in rows)
    rep["chart_chords"] = dict(counts.most_common())
    low = [r for r in rows if r["chord"] != "N" and float(r.get("coverage") or 1) < LOW_COVERAGE]
    if low:
        find(f"{len(low)} bar(s) where the chosen chord covers under {LOW_COVERAGE:.0%} of the bar (mixed or passing "
             f"chords): bars {', '.join(r['bar'] if isinstance(r['bar'], str) else str(r['bar']) for r in low[:15])}"
             f"{' ...' if len(low) > 15 else ''}. Check them with get_chord_timeline.")
    for r in rows:
        if "power chord" in (r.get("note") or ""):
            find(f"Power chords: {r['note']}. If the player does play a third, edit those bars.")
            break
    rare = [r for r in rows if (r.get("note") or "").startswith("rare")]
    if rare:
        find(f"{len(rare)} bar(s) had an unusual label replaced by the usual chord (e.g. bar {rare[0]['bar']}: "
             f"{rare[0]['note']}).")
    n_none = counts.get("N", 0)
    if n_none:
        find(f"{n_none} bar(s) without a chord (N): count-in, silence or unclear harmony.")
    if not rep["findings"]:
        find("No problems found. Still ask the user to listen to the split file to confirm.")
    return rep


def format_report(rep: dict) -> str:
    t = rep["tempo"]
    lines = [f"Project {rep['project']}",
             f"Tempo ~{t['bpm']} BPM (beat {t['beat_ms_5_95'][0]}-{t['beat_ms_5_95'][1]} ms), "
             f"grid confidence {t['grid_confidence']:.0%}; meter {rep['meter']} "
             f"({'given' if rep['meter_detection']['given'] else 'auto ' + str(rep['meter_detection']['scores'])}); "
             f"{rep['bars']} bars",
             f"Downbeat: grid beat {rep['downbeat']['phase']} from {rep['downbeat']['method']}"
             + (f"; tracker downbeats agree {rep['downbeat']['tracker_downbeat_share']:.0%}"
                if "tracker_downbeat_share" in rep["downbeat"] else "")]
    if "home_chord" in rep:
        h = rep["home_chord"]
        lines.append(f"Home chord {h['root']}: {h['arrivals']} arrivals, usually {h['usual_position']:+d} beats from the "
                     f"bar line. Arrivals (time s, bar, beats from bar line): "
                     + " ".join(f"{t}/{b}/{x:+.1f}" for t, b, x in h["positions"]))
    lines.append("Chords in chart: " + ", ".join(f"{c} x{k}" for c, k in rep["chart_chords"].items()))
    lines.append("Recogniser vocabulary (seconds): " + "; ".join(
        f"{r}: " + ", ".join(f"{q} {s}" for q, s in qs.items()) for r, qs in rep["chord_vocabulary"].items()))
    lines.append("\nSections (offsets: 0 = chord changes / accents agree with the current bar lines):")
    lines.append("  bars      time            grid conf  changes  change-offset  accent-offset")
    for s in rep["sections"]:
        flag = "  <--" if s["grid_confidence"] < LOW_GRID_CONFIDENCE or (
            s["chord_change_offset"] and s["chord_change_offset"] == s["accent_offset"]) else ""
        lines.append(f"  {s['bars']:9s} {s['time']:15s} {s['grid_confidence']:6.0%}   {s['chord_changes']:5d}"
                     f"   {s['chord_change_offset']:6d}         {s['accent_offset']:6d}{flag}")
    lines.append("\nFindings:")
    lines += [f"- {f}" for f in rep["findings"]]
    if rep["suggestions"]:
        lines.append("\nSuggested fixes (verify each against the chart / chord timeline before applying):")
        for s in rep["suggestions"]:
            what = (f"bar {s['bar']} shift {s['shift']:+d}" if s["action"] == "resync"
                    else "downbeats at " + ", ".join(f"{t}s" for t in s["anchors"]))
            lines.append(f"- {s['action']} {what}: {s['why']}")
    return "\n".join(lines)
