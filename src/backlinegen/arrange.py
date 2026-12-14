"""Rule-based arranger: bass, keys and drums from the bar grouping and the chord chart.

Every pattern is written in beats relative to the bar start and derived from the
grouping (e.g. 3+2), so any meter works: group starts are the strong beats,
the last beat of each group carries the backbeat. In 4/4 (2+2) this gives the
usual kick on 1 and 3, snare on 2 and 4.
"""

from dataclasses import dataclass

import numpy as np

from .chords import QUALITIES, Chord

BASS_LOW = 28          # E1: bass roots are placed in E1..D#2
KEYS_CENTER = 62       # D4: keys voicings stay around here
KEYS_RANGE = (50, 79)  # D3..G5


@dataclass(frozen=True)
class Note:
    track: str        # "bass" | "keys" | "drums"
    pitch: int
    start: float      # global beat index (fractional), grid beat 0 = first tracked beat
    end: float
    velocity: int


@dataclass(frozen=True)
class Style:
    bass: str    # "root-fifth" | "whole" | "eighths" | "son"
    keys: str    # "stabs" | "pad" | "son" | "none"
    drums: str   # "groove" | "light" | "son" | "none"
    snare: int   # GM drum note for the backbeat: 37 side stick, 38 snare
    kit: int | None = None  # GM drum kit (program on channel 10), e.g. 40 brushes; None = standard
    soft: float = 1.0       # velocity scale for the whole style (lower = softer, mellower attack)


STYLES = {
    "basic": Style(bass="root-fifth", keys="stabs", drums="groove", snare=37),
    "sparse": Style(bass="whole", keys="pad", drums="light", snare=37),
    "driving": Style(bass="eighths", keys="stabs", drums="groove", snare=38),
    # Son / Latin: every group after the first arrives half a beat early (on the "and" before it,
    # e.g. the "and" of 2 in 4/4), tied over the strong beat; bass adds the fifth on the group's last beat.
    "son": Style(bass="son", keys="son", drums="son", snare=37),
    # Bossa nova: bass root-fifth in dotted quarter + eighth, keys and side stick on the bossa clave
    # (a two-bar figure: 1, &2, 4 | 2, &3), soft kick under the bass, straight soft eighths on the hat.
    "bossa": Style(bass="bossa", keys="bossa", drums="bossa", snare=37, kit=40, soft=0.6),
}

# Bossa clave over two 4-beat bars (beats from the bar start): bar A, then bar B.
BOSSA_CLAVE = ([0.0, 1.5, 3.0], [1.0, 2.5])


def anticipated_starts(grouping: list[int]) -> list[float]:
    """Where each group sounds in the son style: the first on the downbeat, the others half a beat early."""
    return [float(s) if i == 0 else s - 0.5 for i, s in enumerate(group_starts(grouping))]

KICK, HAT, CRASH = 36, 42, 49


def group_starts(grouping: list[int]) -> list[int]:
    return [int(x) for x in np.cumsum([0] + list(grouping[:-1]))]


def bar_groups(grouping: list[int], length: int) -> list[int]:
    """Beat groups for a bar of `length` beats in a meter with `grouping`.

    Regular bars use the grouping as is. Shorter bars (re-sync points) keep its
    first groups and cut the last one; longer bars add groups of 2 or 3.
    """
    n = sum(grouping)
    if length == n:
        return list(grouping)
    if length < n:
        out, acc = [], 0
        for g in grouping:
            if acc >= length:
                break
            out.append(min(g, length - acc))
            acc += out[-1]
        return out
    out, extra = list(grouping), length - n
    while extra > 0:
        g = extra if extra <= 3 else 2
        out.append(g)
        extra -= g
    return out


def bass_pitch(pc: int) -> int:
    return BASS_LOW + (pc - BASS_LOW) % 12


def keys_voicing(ch: Chord, prev: list[int] | None) -> list[int]:
    """Close-position voicing (with inversions) nearest the previous one (voice leading)."""
    pcs = sorted({(ch.root + i) % 12 for i in QUALITIES[ch.quality]})
    if ch.quality == "5":
        pcs = [ch.root, (ch.root + 7) % 12]
    cands = []
    for inv in range(len(pcs)):
        order = pcs[inv:] + pcs[:inv]
        for base in range(KEYS_RANGE[0], KEYS_RANGE[0] + 12):
            if base % 12 != order[0]:
                continue
            v, last = [], base - 1
            for pc in order:
                p = last + 1 + (pc - (last + 1)) % 12
                v.append(p)
                last = p
            if ch.quality == "5":
                v.append(v[0] + 12)  # root-fifth-octave
            if v[-1] <= KEYS_RANGE[1]:
                cands.append(v)
    if prev:
        return min(cands, key=lambda v: abs(np.mean(v) - np.mean(prev)) + 0.1 * abs(len(v) - len(prev)))
    return min(cands, key=lambda v: abs(np.mean(v) - KEYS_CENTER))


def bass_line_pitches(pcs: list[int | None], prev: int | None) -> list[int | None]:
    """Pitch classes of a written bass line -> MIDI pitches. The first note sits in the usual bass range
    (E1..D#2, like the style's roots); each later note takes the octave nearest the one before (so
    'G A B C' walks up by step), kept in E1..D#3. None (= hold) stays None. `prev` is unused: starting
    from the note before let the octave drift from bar to bar."""
    out, last = [], None
    for pc in pcs:
        if pc is None:
            out.append(None)
            continue
        p = bass_pitch(pc) if last is None else last + ((pc - last + 6) % 12) - 6
        while p < BASS_LOW:
            p += 12
        while p > BASS_LOW + 23:
            p -= 12
        out.append(p)
        last = p
    return out


def arrange(chords: list[list[Chord | None]], bars: list[tuple[int, list[int]]], style: Style,
            count_in: bool = True, seed: int = 0, humanize: int = 6,
            bass_lines: list[list[int | None] | None] | None = None) -> list[Note]:
    """chords[k][i] is the chord of beat group i in bar k (None = no chord).

    bars[k] = (grid beat where bar k starts, its beat groups). A bar with the same
    chord in every group is a one-chord bar; otherwise bass and keys change with the groups.
    bass_lines[k], when given, is a written bass line for bar k (one pitch class per beat, None =
    hold the note before); it replaces the style's bass in that bar.
    """
    rng = np.random.default_rng(seed)
    notes: list[Note] = []
    prev_voicing = None
    was_silent = True
    last_bass = None

    def vel(v):
        return int(np.clip(v * style.soft + rng.integers(-humanize, humanize + 1), 1, 127))

    def add(track, pitch, b0, pos, length, v):
        notes.append(Note(track, pitch, b0 + pos, b0 + pos + length, vel(v)))

    for k_bar, (gcs, (b0, grouping)) in enumerate(zip(chords, bars)):
        n = sum(grouping)
        starts = group_starts(grouping)
        ant = anticipated_starts(grouping)
        ant_end = ant[1:] + [float(n)]  # where each anticipated group's sound ends
        line = bass_lines[k_bar] if bass_lines and k_bar < len(bass_lines) else None
        if line is not None:
            pitches = bass_line_pitches(line, last_bass)
            for beat, p in enumerate(pitches):
                if p is None:
                    continue
                hold = 1
                while beat + hold < n and pitches[beat + hold] is None:
                    hold += 1
                add("bass", p, b0, beat, hold - 0.15, 100 if beat == 0 else (92 if beat in starts else 84))
                last_bass = p
        if all(c is None for c in gcs):
            if count_in and style.drums != "none":
                for k in range(n):
                    add("drums", HAT, b0, k, 0.25, 60 if k == 0 else 45)
            was_silent = True
            continue

        group_voicings: dict[int, list[int]] = {}
        for i, (s, g, ch) in enumerate(zip(starts, grouping, gcs)):
            if ch is None:
                continue
            changed = i == 0 or gcs[i] != gcs[i - 1]
            # beats until the chord changes (for held notes)
            j = i
            run = 0
            while j < len(grouping) and gcs[j] == ch:
                run += grouping[j]
                j += 1

            # Bass (unless the bar has a written bass line)
            root = bass_pitch(ch.bass_pc)
            fifth = root + (6 if ch.quality in ("dim", "dim7", "m7b5") else 7)
            if line is not None:
                pass
            elif style.bass == "root-fifth":
                pitch = root if (changed or i % 2 == 0) else fifth
                add("bass", pitch, b0, s, g - 0.3, 100 if i == 0 else 90)
                last_bass = pitch
            elif style.bass == "whole" and changed:
                add("bass", root, b0, s, run - 0.2, 95)
                last_bass = root
            elif style.bass == "son":
                pitch = root if changed else fifth
                last_beat = s + g - 1
                if i > 0 and g >= 2:
                    add("bass", pitch, b0, ant[i], last_beat - ant[i] - 0.1, 100)
                    add("bass", fifth, b0, last_beat, ant_end[i] - last_beat - 0.15, 88)
                    last_bass = fifth
                else:
                    add("bass", pitch, b0, ant[i], ant_end[i] - ant[i] - 0.1, 100 if i == 0 else 94)
                    last_bass = pitch
            elif style.bass == "eighths":
                for k in range(2 * g):
                    add("bass", root, b0, s + k / 2, 0.45, 100 if k == 0 else 76)
                last_bass = root
            elif style.bass == "bossa":
                # dotted quarter on the group start, an eighth on its "and" before the next group:
                # root then fifth on a new chord; fifth then root when the chord continues
                first, second = (root, fifth) if changed else (fifth, root)
                if g >= 2:
                    add("bass", first, b0, s, 1.4, 76 if i == 0 else 70)
                    add("bass", second, b0, s + g - 0.5, 0.4, 60)
                else:
                    add("bass", first, b0, s, g - 0.15, 72)
                last_bass = second if g >= 2 else first

            # Keys
            if changed:
                prev_voicing = keys_voicing(ch, prev_voicing)
            voicing = prev_voicing
            if style.keys == "stabs":
                hits = [(s, min(1.5, g - 0.3), 78 if i == 0 else 72)]
                if g >= 3:
                    hits.append((s + 2, 0.7, 58))
                if i == len(grouping) - 1:
                    hits.append((n - 0.5, 0.4, 50))
                for pos, length, v in hits:
                    for jj, p in enumerate(voicing):
                        add("keys", p, b0, pos, length, v - 4 * jj)
            elif style.keys == "son":
                for jj, p in enumerate(voicing):
                    add("keys", p, b0, ant[i], ant_end[i] - ant[i] - 0.15, (74 if i == 0 else 80) - 4 * jj)
            elif style.keys == "pad" and changed:
                for jj, p in enumerate(voicing):
                    add("keys", p, b0, s, run - 0.1, 64 - 3 * jj)
            elif style.keys == "bossa":
                group_voicings[i] = voicing

        if style.keys == "bossa":
            # short chords on the clave; a hit half a beat before a group start already plays
            # that group's chord (the bossa anticipation)
            for pos in BOSSA_CLAVE[k_bar % 2]:
                if pos >= n:
                    continue
                i_at = max(i for i, s in enumerate(starts) if s <= pos + 0.5)
                v_at = group_voicings.get(i_at) or group_voicings.get(max(group_voicings, default=None))
                if not v_at:
                    continue
                for jj, p in enumerate(v_at):
                    add("keys", p, b0, pos, 0.45 if pos % 1 else 0.85, (72 if pos == 0 else 66) - 3 * jj)

        # Drums (bar level)
        if style.drums == "groove":
            for i, (s, g) in enumerate(zip(starts, grouping)):
                add("drums", KICK, b0, s, 0.25, 112 if i == 0 else 96)
                if g >= 2:
                    add("drums", style.snare, b0, s + g - 1, 0.25, 84 if i == len(grouping) - 1 else 72)
            for k in range(n):
                add("drums", HAT, b0, k, 0.25, 70 if k in starts else 58)
                add("drums", HAT, b0, k + 0.5, 0.25, 38)
        elif style.drums == "son":
            for i, (a, s, g) in enumerate(zip(ant, starts, grouping)):
                add("drums", KICK, b0, a, 0.25, 92 if i == 0 else 108)  # accent on the anticipation
            add("drums", style.snare, b0, n - 1, 0.25, 80)
            for k in range(n):
                add("drums", HAT, b0, k, 0.25, 66 if k in starts else 54)
                add("drums", HAT, b0, k + 0.5, 0.25, 44)
        elif style.drums == "bossa":
            for s, g in zip(starts, grouping):
                add("drums", KICK, b0, s, 0.25, 74)
                if g >= 2:
                    add("drums", KICK, b0, s + g - 0.5, 0.25, 56)
            for pos in BOSSA_CLAVE[k_bar % 2]:
                if pos < n:
                    add("drums", style.snare, b0, pos, 0.25, 72)
            for k in range(n):
                add("drums", HAT, b0, k, 0.25, 50)
                add("drums", HAT, b0, k + 0.5, 0.25, 36)
        elif style.drums == "light":
            add("drums", KICK, b0, 0, 0.25, 100)
            add("drums", style.snare, b0, n - 1, 0.25, 70)
            for k in range(n):
                add("drums", HAT, b0, k, 0.25, 48)
        if was_silent and style.drums not in ("none", "bossa"):
            add("drums", CRASH, b0, 0, 1.0, 90)  # mark the entry after silence / count-in
        was_silent = False
    return notes
