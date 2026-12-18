"""BacklineGen MCP server: lets an agent (e.g. Claude Code) analyse a song, review the
analysis, fix timing and chords, and render the backing track.

Run: backlinegen-mcp   (stdio transport)
Register with Claude Code: claude mcp add backlinegen -- /path/to/.venv/bin/backlinegen-mcp
"""

import functools
import json
import pathlib
import sys
import time

import numpy as np

from mcp.server.apps import Apps, client_supports_apps
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resources import Resource
from mcp_types import CallToolResult, TextContent, ToolAnnotations

from .arrange import STYLES
from .chords import parse_harte
from .player import PLAYER_URI
from .project import Project, chart_text

INSTRUCTIONS = """BacklineGen builds a MIDI backing track (bass, keys, drums) that follows a free-tempo solo
recording (guitar or piano): its beats, bars and chords. Workflow: analyze -> diagnose -> review chart /
chord_timeline / beats -> fix timing (set_timing) first, then chords (set_chords) -> diagnose again ->
render -> ask the user to listen to the *_split.wav (you cannot hear it). For drums of a particular kind
(e.g. Persian, samba, any instrument the MIDI kit lacks), drum_loop makes them with a local AI model and
fits them to the song's bars; instrument_sample lets the user hear a few bars of the chords on a real
instrument (Hammond, Rhodes, strings). Build the MIDI backing first; use these when the user asks for a
more realistic sound. Explain results in short, simple sentences. See the backlinegen skill for the full
review guide."""

_projects: dict[str, Project] = {}
_player_files: dict[str, list["pathlib.Path"]] = {}  # audio_token -> compressed audio per lane, for player_audio
_player_src: dict[str, dict] = {}  # audio_token -> original file + where exports go (for player_export_mix)
# Both are also kept on disk by webserve (players from before a server restart): see _player().
apps = Apps()


# ── dev auto-reload: code edits take effect on the next tool call, no server restart ─────────
# Modules in dependency order (a module after the ones it imports). server.py itself is not reloaded:
# changing a tool's signature or adding a tool still needs a restart (and a new client session).
_RELOAD_ORDER = ["audio", "chords", "arrange", "midi", "meter", "beats", "render", "preprocess", "freq",
                 "separate", "denoise", "mixexport", "player", "loops", "project", "instruments", "diagnose"]
# not webserve: it holds the running local web server and its registered players (open tabs).
_PKG_DIR = pathlib.Path(__file__).parent
_mtimes: dict[str, float] = {}


def _snapshot() -> dict[str, float]:
    out = {}
    for name in _RELOAD_ORDER:
        f = _PKG_DIR / f"{name}.py"
        if f.exists():
            out[name] = f.stat().st_mtime
    return out


_mtimes = _snapshot()  # at start-up, so an edit before the first tool call is seen too

def _maybe_reload() -> None:
    """Reload the package's modules when any of their files changed since the last check."""
    global _mtimes, STYLES, parse_harte, Project, chart_text
    now = _snapshot()
    if not _mtimes:
        _mtimes = now
        return
    if now == _mtimes:
        return
    import importlib

    changed = [n for n in now if now[n] != _mtimes.get(n)]
    try:
        for name in _RELOAD_ORDER:
            mod = sys.modules.get(f"{__package__}.{name}")
            if mod is not None:
                importlib.reload(mod)
    except Exception as e:  # a syntax error in an edit: keep serving, say why
        # _mtimes keeps the last good snapshot, so the next call tries again (and loads the fix)
        print(f"[backlinegen] reload failed ({', '.join(changed)}): {e}", file=sys.stderr, flush=True)
        raise ToolError(f"code reload failed after editing {', '.join(changed)}: {type(e).__name__}: {e}") from e
    _mtimes = now
    from . import arrange, chords, project

    STYLES, parse_harte = arrange.STYLES, chords.parse_harte
    Project, chart_text = project.Project, project.chart_text
    _projects.clear()  # open projects hold the old Project class
    print(f"[backlinegen] reloaded code ({', '.join(changed)} changed)", file=sys.stderr, flush=True)


def _wrap(fn):
    """Input mistakes come back as readable tool errors (not a generic failure)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        _maybe_reload()
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except (ValueError, FileNotFoundError, KeyError, IndexError, RuntimeError, SystemExit) as e:
            raise ToolError(f"{type(e).__name__}: {e}") from e
        except Exception as e:  # a bug: still say what it was, and log the traceback
            import traceback

            traceback.print_exc(file=sys.stderr)
            raise ToolError(f"internal error ({type(e).__name__}: {e})") from e
    return wrapper


def tool(fn):
    """Register a plain MCP tool."""
    return mcp.tool()(_wrap(fn))


# ── audio player card (MCP App) ───────────────────────────────────────────────

def _fmt(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:05.2f}"


@apps.tool(resource_uri=PLAYER_URI, name="audio_player", title="Audio player", description=(
    "Show an interactive audio player card: waveform, play/pause, +-5 s, drag to select a section and loop it, "
    "speed 25-200 % without pitch change, bar lines with chords. Plays a file (audio=...) or a project's "
    "rendered audio (project_dir=..., which = mix | split | backing | source | bass | keys | drums; renders "
    "first if needed). split shows two lanes, the recording and the backing, with a mixer behind a Mixer button "
    "(volume, mute, solo, pan per lane, Export mix). To mix several files, give audio a list of any number of "
    "files: they play together from 0 s, one lane each with the same mixer (e.g. stems, a recording and its "
    "backing, takes); labels names the lanes (default: the file names); with project_dir as well, the "
    "project's bar lines and chords are drawn over them. start_s/end_s preselect a "
    "section, speed sets the initial speed (0.25-2.0). lanes presets the mixer (any player with 2+ lanes: "
    "split, or a list of files), same format as export_mix: by lane name (the labels, or recording / backing "
    "for split), e.g. {\"Rhodes\": {\"volume\": 1.5}, \"Guitar\": {\"volume\": 0.6}, \"Rhodes 0.4\": "
    "{\"mute\": true}}, or a list in lane order; volume 0-1.5 (1 = 100 %), pan -1 left .. 1 right, mute, solo. "
    "The card then opens with the mixer showing those settings, and the user can still change them. "
    "Hosts without MCP App cards get a standalone HTML player file instead (open_in_browser=true opens it)."))
@_wrap
def audio_player(ctx: Context, audio: str | list[str] | None = None, project_dir: str | None = None,
                 which: str = "mix", start_s: float | None = None, end_s: float | None = None, speed: float = 1.0,
                 show_bars: bool = True, open_in_browser: bool = False,
                 labels: list[str] | None = None,
                 lanes: dict[str, dict] | list[dict] | None = None) -> CallToolResult:
    import pathlib

    from . import player
    from .render import cache_dir

    if isinstance(audio, (list, tuple)):
        audio = [a for a in audio if a]
        if len(audio) > 1:
            return _multi_player(ctx, audio, project_dir, start_s, end_s, speed, show_bars, open_in_browser, labels,
                                 lanes)
        audio = audio[0] if audio else None
    if bool(audio) == bool(project_dir):
        raise ValueError("give either audio or project_dir (or audio as a list of files to mix, with project_dir "
                         "for its bar lines)")
    markers, lane_labels, subtitle = [], None, ""
    if project_dir:
        p = _open(project_dir)
        files = {"mix": f"{p.name}_mix.wav", "split": f"{p.name}_split.wav", "backing": f"{p.name}_backing.wav",
                 "bass": f"{p.name}_bass.wav", "keys": f"{p.name}_keys.wav", "drums": f"{p.name}_drums.wav"}
        if which == "source":
            path = p.source
        elif which in files:
            path = p.dir / files[which]
            if not path.exists():
                _log(f"rendering for the player ({which}) ...")
                p.render(stems=which in ("bass", "keys", "drums"))
        else:
            raise ValueError(f"which must be one of source, {', '.join(files)}")
        lay = p.layout()
        if show_bars:
            markers = player.bar_markers(p.chart(), sum(lay.grouping))
        lane_labels = ["recording", "backing"] if which == "split" else None
        subtitle = f"{which} · meter {lay.meter} · {len(lay.bars)} bars · ~{60 / float(np.median(np.diff(lay.grid))):.0f} BPM"
        title, cache, html_dir = f"{p.name} — {which}", p.dir / "player", p.dir
    else:
        path = _audio_path(audio)
        title, cache = path.name, cache_dir() / "player"
        html_dir = cache
    sel = (float(start_s or 0.0), float(end_s)) if end_s is not None else None
    data, uri, mp3 = player.build(path, cache, title, subtitle, markers, sel, speed, lane_labels,
                                  split_lanes=(which == "split"))
    src = {"path": path, "dir": html_dir, "stem": path.stem.replace(" ", "_"), "names": data.get("lane_labels") or []}
    html_name = f"{pathlib.Path(title.replace(' — ', '_')).stem.replace(' ', '_')}_player.html"
    # how to open this player again (the card's "Copy mix" puts it in the text for the chat)
    data["open_args"] = {"project_dir": str(p.dir), "which": which} if project_dir else {"audio": str(path)}
    extra = _preset_mix(data, lanes)
    return _show_player(ctx, data, [uri], [mp3], src, html_dir, html_name, title, sel, open_in_browser, extra)


def _preset_mix(data: dict, lanes) -> str:
    """Put mixer presets (export_mix's `lanes` format) into the card data as lane_mix; returns a sentence."""
    if not lanes:
        return ""
    from . import mixexport

    names = list(data.get("lane_labels") or [])
    n = len(data.get("peaks") or [])
    if n < 2:
        raise ValueError("lanes needs a player with 2 or more lanes: which='split', or audio=[file, file, ...]")
    if isinstance(lanes, dict):
        unknown = [k for k in lanes if k not in names]
        if unknown:
            raise ValueError(f"no lane named {', '.join(map(repr, unknown))}; the lanes are {', '.join(map(repr, names))}")
        items = [lanes.get(nm) for nm in names]
    else:
        if len(lanes) > n:
            raise ValueError(f"{len(lanes)} lane settings for {n} lanes")
        items = list(lanes) + [None] * (n - len(lanes))
    out = []
    for d in items:
        if not d:
            out.append(None)
            continue
        lane = mixexport.Lane.parse(d)
        e = {}
        if "volume" in d or "vol" in d:
            e["vol"] = lane.volume
        if "pan" in d:
            e["pan"] = lane.pan
        if "mute" in d:
            e["mute"] = lane.mute
        if "solo" in d:
            e["solo"] = lane.solo
        out.append(e)
    data["lane_mix"] = out
    pans = data.get("lane_pan") or [0.0] * n
    shown = [mixexport.Lane.parse({"volume": (e or {}).get("vol", 1.0), "pan": (e or {}).get("pan", pans[i]),
                                   "mute": (e or {}).get("mute", False), "solo": (e or {}).get("solo", False)})
             for i, e in enumerate(out)]
    return f"Mixer opened with: {mixexport.describe(shown, names or [f'Track {i + 1}' for i in range(n)])}. "


# Hosts drop what is too big, silently: the Claude app (a Claude Code session in it) gave the card no _meta for a
# 5.5 MB result, and it refuses the card's own tool calls, so the audio must come with the card. Keep the whole
# result below 4 MB (player.card_uris makes lighter Opus copies to fit).
INLINE_AUDIO_MAX = 3_600_000  # base64 bytes of audio sent inline with the card; beyond, the card fetches it in parts
AUDIO_PART_BYTES = 3 << 19  # raw bytes per player_audio part (2 MiB as base64); divisible by 3, so parts concatenate


def _show_player(ctx: Context, data: dict, uris: list[str], files: list["pathlib.Path"], src: dict,
                 html_dir: "pathlib.Path", html_name: str, title: str, sel, open_in_browser: bool,
                 extra_text: str = "") -> CallToolResult:
    import subprocess as sp
    import uuid

    from . import player

    token = uuid.uuid4().hex
    _player_files[token] = list(files)
    _player_src[token] = src
    data["audio_token"] = token
    try:  # local page for "Open in tab" (the card asks the server for its current URL, then the host opens it)
        from . import webserve

        data["tab_url"] = webserve.register(token, data, files, _player_src[token])
    except OSError as e:
        _log(f"player tab page not available: {e}")
    html_dir.mkdir(parents=True, exist_ok=True)
    full = [player.data_uri(f) for f in files]  # the page keeps the usual quality; the card may get lighter copies
    html = player.write_standalone(data, full if len(full) > 1 else full[0], html_dir / html_name)
    shown = client_supports_apps(ctx)
    opened = False
    if open_in_browser:
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        try:
            sp.Popen([opener, str(html)], stdout=sp.DEVNULL, stderr=sp.DEVNULL)
            opened = True
        except OSError:
            pass
    text = (f"{'Player card shown' if shown else 'This client cannot show the player card'} for {title} "
            f"({_fmt(data['duration'])}"
            + (f", selection {_fmt(sel[0])}-{_fmt(sel[1])}" if sel else "")
            + (f", speed {data['speed']:.0%}" if data["speed"] != 1 else "") + "). " + extra_text +
            f"Standalone player (open in a browser): {html}" + (" - opened in the browser." if opened else ".")
            + (f" Browser tab (while this server runs): {data['tab_url']}" if data.get("tab_url") else ""))
    if sum(len(u) for u in uris) > INLINE_AUDIO_MAX:
        meta = {}  # too big for one message: the card asks player_audio for each lane, in parts
    elif len(uris) == 1:
        meta = {"backlinegen/audio": uris[0]}
    else:
        meta = {"backlinegen/audios": uris}
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=data, meta=meta)


def _multi_player(ctx: Context, audio: list[str], project_dir: str | None, start_s, end_s, speed, show_bars: bool,
                  open_in_browser: bool, labels: list[str] | None, lanes=None) -> CallToolResult:
    from . import player
    from .render import cache_dir

    paths = [_audio_path(a) for a in audio]
    if labels and len(labels) > len(paths):
        raise ValueError(f"{len(labels)} labels for {len(paths)} files")
    markers, subtitle = [], f"{len(paths)} tracks"
    if project_dir:
        p = _open(project_dir)
        lay = p.layout()
        if show_bars:
            markers = player.bar_markers(p.chart(), sum(lay.grouping))
        subtitle += f" · bars of {p.name} · meter {lay.meter} · {len(lay.bars)} bars"
    names = list(labels or [])[:len(paths)]
    names += player.lane_names(paths)[len(names):]
    title = " + ".join(names) if len(" + ".join(names)) <= 60 else f"{names[0]} + {len(names) - 1} more"
    sel = (float(start_s or 0.0), float(end_s)) if end_s is not None else None
    cache = cache_dir() / "player"
    data, uris, files = player.build_multi(paths, cache, title, subtitle, sel, speed, names, markers)
    out_dir = paths[0].parent
    stem = f"{paths[0].stem.replace(' ', '_')[:40]}+{len(paths) - 1}"
    src = {"paths": paths, "dir": out_dir, "stem": stem, "names": data["lane_labels"]}
    lens = ", ".join(f"{n} {_fmt(d)}" for n, d in zip(data["lane_labels"], data["lane_durations"]))
    extra = (f"Lanes (one per file, from 0 s; shorter ones end in silence): {lens}. The Mixer button has volume, "
             f"mute, solo, pan per lane and Export mix (also export_mix(audio=[same files], lanes=...)). ")
    data["open_args"] = {"audio": [str(x) for x in paths], "labels": data["lane_labels"],
                         **({"project_dir": str(_open(project_dir).dir)} if project_dir else {})}
    extra += _preset_mix(data, lanes)
    return _show_player(ctx, data, uris, files, src, cache, f"{stem}_mix_player.html", title, sel, open_in_browser, extra)


@apps.tool(resource_uri=PLAYER_URI, visibility=["app"], name="player_audio",
           annotations=ToolAnnotations(read_only_hint=True),
           description="Audio data for a player card (called by the card itself; not for the model).")
@_wrap
def player_audio(token: str, lane: int = 0, part: int | None = None) -> CallToolResult:
    """part: 0-based piece of the lane's file as plain base64 (structured_content.parts = how many there are);
    without it the whole file comes as one data: URI (cards from before parts existed)."""
    import base64

    files = _player(token)[0] or []
    path = files[lane] if 0 <= lane < len(files) else None
    if path is None or not path.exists():
        raise ValueError("unknown or expired audio token")
    if part is not None:
        size = path.stat().st_size
        parts = max(1, -(-size // AUDIO_PART_BYTES))
        if not 0 <= part < parts:
            raise ValueError(f"part must be 0-{parts - 1}")
        with path.open("rb") as f:
            f.seek(part * AUDIO_PART_BYTES)
            chunk = base64.b64encode(f.read(AUDIO_PART_BYTES)).decode("ascii")
        return CallToolResult(content=[TextContent(type="text", text="audio data delivered")],
                              structured_content={"ok": True, "parts": parts},
                              meta={"backlinegen/audio_part": chunk})
    uri = "data:audio/mpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    return CallToolResult(content=[TextContent(type="text", text="audio data delivered")],
                          structured_content={"ok": True}, meta={"backlinegen/audio": uri})


def _player(token: str) -> tuple["list[pathlib.Path] | None", "dict | None"]:
    """(compressed audio per lane, export source) of a card, also one drawn before this server process started."""
    if token in _player_files:
        return _player_files[token], _player_src.get(token)
    from . import webserve

    hit = webserve.lookup(token)
    if hit is None:
        return None, None
    _player_files[token], _player_src[token] = hit[1], hit[2] or None
    return hit[1], _player_src[token]


@apps.tool(resource_uri=PLAYER_URI, visibility=["app"], name="player_tab_url",
           annotations=ToolAnnotations(read_only_hint=True),
           description="Current browser-tab URL of a player card (called by the card itself; not for the model).")
@_wrap
def player_tab_url(token: str, fragment: str = "") -> CallToolResult:
    import re

    from . import webserve

    if fragment and not re.fullmatch(r"#[A-Za-z0-9=&.,_-]*", fragment):
        raise ValueError("bad fragment")
    url = webserve.url_for(token)
    if url is None:
        raise ValueError("unknown or expired player (show the player again)")
    return CallToolResult(content=[TextContent(type="text", text=url + fragment)],
                          structured_content={"url": url + fragment})


@apps.tool(resource_uri=PLAYER_URI, visibility=["app"], name="player_open_tab",
           description="Open a player card in a browser tab on this computer (called by the card itself).")
@_wrap
def player_open_tab(token: str, fragment: str = "") -> CallToolResult:
    import re
    import subprocess as sp

    from . import webserve

    if fragment and not re.fullmatch(r"#[A-Za-z0-9=&.,_-]*", fragment):
        raise ValueError("bad fragment")
    url = webserve.url_for(token)
    target = (url + fragment) if url else None
    if target is None:
        raise ValueError("unknown or expired player")
    opener = ["open"] if sys.platform == "darwin" else (["cmd", "/c", "start", ""] if sys.platform == "win32" else ["xdg-open"])
    sp.Popen([*opener, target], stdout=sp.DEVNULL, stderr=sp.DEVNULL)
    return CallToolResult(content=[TextContent(type="text", text=f"opened {target}")],
                          structured_content={"url": target})


def _export(src: "pathlib.Path | list[pathlib.Path]", out_dir: "pathlib.Path", stem: str, names: list[str], lanes: list, start_s, end_s,
            fmt: str) -> CallToolResult:
    from . import mixexport

    parsed = [mixexport.Lane.parse(l) for l in lanes]
    if isinstance(src, list):  # several files played together, one lane each
        res = mixexport.export_files(src, parsed, out_dir, stem, names or None, start_s, end_s, fmt)
    else:
        res = mixexport.export(src, parsed, out_dir, stem, names or None, start_s, end_s, fmt)
    try:
        from . import webserve

        res["url"] = webserve.register_file(pathlib.Path(res["path"]))
    except OSError:
        pass
    span = "" if start_s is None and end_s is None else f", {_fmt(start_s or 0)}-{_fmt(end_s) if end_s is not None else 'end'}"
    text = (f"Exported mix ({res['mix']}{span}) to {res['path']} ({_fmt(res['duration_s'])}, {res['sample_rate']} Hz, "
            f"{res['format']}" + (f", lowered {abs(res['normalized_db'])} dB to avoid clipping" if res["normalized_db"] else "")
            + ")." + (f" Open: {res['url']}" if res.get("url") else ""))
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=res)


def _tab_export(token, lanes, start_s, end_s, fmt) -> dict:
    """Export requested from a tab page (POST /x/<token> on the local web server)."""
    res = player_export_mix(token, lanes, start_s, end_s, fmt)
    return {**res.structured_content, "text": res.content[0].text}


def _set_tab_export() -> None:
    from . import webserve

    webserve.set_export_handler(_tab_export)


_set_tab_export()


@apps.tool(resource_uri=PLAYER_URI, visibility=["app"], name="player_export_mix",
           description="Export the card's current mixer settings as an audio file (called by the card itself).")
@_wrap
def player_export_mix(token: str, lanes: list[dict], start_s: float | None = None, end_s: float | None = None,
                      format: str = "wav") -> CallToolResult:
    src = _player(token)[1]
    if not src:
        raise ValueError("unknown or expired player (show the player again)")
    return _export(src.get("paths") or src["path"], src["dir"], src["stem"], src["names"], lanes, start_s, end_s, format)


def _player_resource_html() -> str:
    from .player import player_html

    return player_html()


class _PlayerResource(Resource):
    """The card HTML, read from ui/player.html on every request (not once at start-up), so an edited
    card shows up in a host without restarting the server."""

    async def read(self) -> str:
        return _player_resource_html()


apps.add_resource(_PlayerResource(
    uri=PLAYER_URI, name="BacklineGen audio player",
    description="Waveform player with section looping and speed control",
    # clipboardWrite: the card's Copy buttons (position, links) use navigator.clipboard
    meta={"ui": {"prefersBorder": False, "permissions": {"clipboardWrite": {}}}},
))
mcp = MCPServer(name="backlinegen", instructions=INSTRUCTIONS, extensions=[apps])


def _log(msg: str) -> None:
    print(f"[backlinegen {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def _open(project_dir: str) -> Project:
    p = _projects.get(project_dir)
    if p is None:
        p = Project(project_dir, log=_log)
        _projects[str(p.dir)] = _projects[project_dir] = p
    return p


def _summary(p: Project, bars_shown: int = 16) -> str:
    lay, s = p.layout(), p.settings
    ibi = np.diff(lay.grid)
    rows = p.chart()
    irregular = [f"{r['bar']}({r['beats']})" for r in rows if int(r["beats"]) != sum(lay.grouping)]
    scores = f" auto scores {dict((k, round(v, 2)) for k, v in lay.meter_scores.items())}" if lay.meter_scores else ""
    return (f"project_dir: {p.dir}\n"
            f"audio: {p.meta['source']}{' (isolated ' + p.meta['isolate'] + ')' if p.meta.get('isolate') else ''}\n"
            f"tempo ~{60 / np.median(ibi):.0f} BPM, {len(lay.grid)} beats; meter {lay.meter}{scores}; "
            f"bar 1 at {lay.bar_start_s(0):.2f}s ({lay.phase_method}); {len(rows)} bars"
            + (f"; irregular bars: {', '.join(irregular)}" if irregular else "") + "\n"
            f"settings: meter={s.meter} phase={s.phase} chord_rate={s.chord_rate} resync={s.resync} "
            f"anchors={len(s.anchors)} style={s.style}\n\n"
            + chart_text(rows, lay.meter, last_bar=bars_shown))


@tool
def analyze(audio: str, project_dir: str | None = None, meter: str = "auto", isolate: str | None = None,
            reanalyze: bool = False) -> str:
    """Analyse a recording (beats, meter, downbeat, chords) and create/open its project.

    audio: path to an audio file (mp3/wav/m4a/flac) or a yt-dlp URL.
    project_dir: where to keep the project (default: <audio name>_backline next to the audio).
    meter: 'auto' or how the bar is counted: '4', '3', '6/8', '3+2', '2+2+3', ... Ask the user if unsure.
    isolate: for a full-band recording, separate this stem first (guitar, piano, vocals, bass) with Demucs.
    reanalyze: re-run the models (otherwise the cached analysis is used; first run takes ~1 min per 4-min song).
    Returns the project summary and the first bars of the chord chart. Next: call diagnose.
    """
    p = Project.create(audio, project_dir, isolate, log=_log)
    _projects[str(p.dir)] = p
    p.update(meter=meter)
    p.analyze(reanalyze=reanalyze)
    p.chart(redetect=reanalyze)
    return _summary(p)


@tool
def diagnose(project_dir: str) -> str:
    """Review report: tempo/grid confidence per section, downbeat evidence, where the home chord lands
    in the bar (detects drift and shifted bars), chord decisions (power chords, rare labels, mixed bars),
    and suggested fixes (resync / downbeat anchors). Verify suggestions before applying them."""
    from .diagnose import diagnose as run, format_report

    return format_report(run(_open(project_dir)))


@tool
def chart(project_dir: str, first_bar: int = 1, last_bar: int = 0) -> str:
    """The chord chart as a table: bar, start time, length in beats, chord (what will be played),
    detected (recogniser label), coverage (share of the bar the chord sounds; low = mixed/passing),
    note (why a chord was changed). last_bar=0 means to the end."""
    p = _open(project_dir)
    rows = [r for r in p.chart() if first_bar <= int(r["bar"]) <= (last_bar or 10 ** 9)]
    lines = [f"meter {p.layout().meter}; a cell like 'Dm F' = one chord per beat group",
             "bar | start_s | beats | chord | detected | coverage | note"]
    lines += [f"{r['bar']} | {float(r['start_s']):.2f} | {r['beats']} | {r['chord']} | {r['detected']} | "
              f"{r['coverage']} | {r['note']}" + (f" | bass: {r['bass']}" if r.get("bass") else "") for r in rows]
    return "\n".join(lines)


@tool
def chord_timeline(project_dir: str, start_s: float = 0.0, end_s: float = 60.0) -> str:
    """Raw chord-recogniser segments between two times, each with its position in the current bars
    (bar:beat, 1-based; e.g. 12:3.0 = bar 12, beat 3). Use it to check a bar, find exactly where a
    chord changes, or spot anticipations (changes just before a bar line)."""
    p = _open(project_dir)
    a, lay = p.analyze(), p.layout()
    beat_idx = lambda t: float(np.interp(t, lay.grid, np.arange(len(lay.grid))))
    out = ["start_s - end_s | label | chord | starts at bar:beat | length (beats)"]
    for s0, s1, lab in a["segments"]:
        if s1 < start_s or s0 > end_s:
            continue
        b = beat_idx(s0)
        k = lay.bar_of_beat(b)
        ch = parse_harte(lab)
        out.append(f"{s0:7.2f} - {s1:7.2f} | {lab:10s} | {ch.name if ch else 'N':6s} | "
                   f"{k + 1}:{b - lay.bars[k][0] + 1:.1f} | {beat_idx(s1) - b:.1f}")
    return "\n".join(out)


@tool
def beats(project_dir: str, start_s: float = 0.0, end_s: float = 30.0) -> str:
    """The beat grid between two times: each grid beat with its bar:beat label and whether the beat
    tracker confirmed it (within 40 ms), plus the tracker's raw beats and downbeats there. Use it to
    choose downbeat anchors or to see where the grid gains/loses beats."""
    p = _open(project_dir)
    a, lay = p.analyze(), p.layout()
    tracked = np.sort(np.array(a["beats"]))
    starts = {b0: k for k, (b0, _) in enumerate(lay.bars)}
    lines = ["grid beats (time s / bar:beat, + = confirmed by tracker, | = bar line):"]
    cells = []
    for i, t in enumerate(lay.grid):
        if not start_s <= t <= end_s:
            continue
        k = lay.bar_of_beat(i)
        ok = np.min(np.abs(tracked - t)) < 0.04
        cells.append(f"{t:.2f}/{k + 1}:{i - lay.bars[k][0] + 1}{'+' if ok else ''}"
                     + (" |" if i + 1 in starts else ""))
    lines.append(" ".join(cells))
    lines.append("tracked beats: " + " ".join(f"{t:.2f}" for t in tracked if start_s <= t <= end_s))
    db = [t for t in a.get("downbeats", []) if start_s <= t <= end_s]
    lines.append("tracker downbeats (unreliable in odd meters): " + " ".join(f"{t:.2f}" for t in db))
    return "\n".join(lines)


@tool
def set_timing(project_dir: str, meter: str | None = None, phase: int | None = None,
               chord_rate: str | None = None, resync: dict[str, int] | None = None,
               anchors: list[float] | None = None, beat_ms: float | None = None) -> str:
    """Change how beats and bars are laid out. Only the given arguments change.

    meter: '4', '3', '6/8', '3+2', 'auto', ...
    phase: grid beat index (0-based) of the first downbeat (moves every bar line).
    chord_rate: 'auto' | 'bar' | 'group' (one chord per bar, or per beat group e.g. half bar in 4/4).
    resync: {"bar": shift} - that bar starts `shift` beats later (negative = earlier); the bar before
            gets longer/shorter. Fixes a single gained/lost beat or a real odd bar. {} clears.
    anchors: downbeat times in seconds ("a bar starts here"), snapped to tracked beats. Between anchors
             beats are re-counted, so this fixes drift where the grid gained/lost beats. [] clears.
             While anchors are set, resync is ignored.
    beat_ms: force the beat length used to build the grid (e.g. when the tracker locked to half/double time).
    Timing changes re-detect the chord chart (manual chord edits are lost), so fix timing before chords.
    """
    p = _open(project_dir)
    changes = {k: v for k, v in dict(meter=meter, phase=phase, chord_rate=chord_rate, resync=resync,
                                     anchors=anchors, beat_ms=beat_ms).items() if v is not None}
    if phase is not None and phase < 0:
        changes["phase"] = None  # -1 = detect again
    changed = p.update(**changes)
    return f"changed: {changed or 'nothing'}\n" + _summary(p)


@tool
def set_chords(project_dir: str, edits: dict[str, str]) -> str:
    """Set the chord of bars: {"12": "Dm", "13": "Dm F", "40": "N"}. A single chord fills the bar;
    several (space-separated) give one chord per beat group (e.g. 2 in 4/4, 2 in 3+2). Names: Am, D5,
    G7, Fmaj7, Bbm7b5, Esus4, C/E, N (no chord). Edits are kept until the timing changes."""
    p = _open(project_dir)
    rows = p.set_chords(edits)
    return "updated: " + ", ".join(f"bar {r['bar']} = {r['chord']}" for r in rows)


@tool
def set_bass(project_dir: str, edits: dict[str, str]) -> str:
    """Write the bass line of bars, one note per beat: {"19": "G A B C C"} (a walk-up from G to C in
    3+2). '-' holds the note before ("G - - C -"); "" goes back to the style's bass. Each note is played
    in the octave nearest the one before, so steps walk up or down. Chords and keys are not changed.
    Kept until the timing changes (like chord edits). Then render."""
    p = _open(project_dir)
    rows = p.set_bass(edits)
    return "updated: " + ", ".join(f"bar {r['bar']} bass = {r.get('bass') or '(style)'}" for r in rows)


@tool
def render(project_dir: str, style: str | None = None, keys_program: int | None = None,
           bass_program: int | None = None, backing_gain_db: float | None = None,
           count_in: bool | None = None, tuning_cents: float | None = None, stems: bool = False) -> str:
    """Write the MIDI backing and render audio: <name>_backing.mid (Bass/Keys/Drums + tempo map that follows
    the recording), _backing.wav, _mix.wav (recording + backing), _split.wav (left recording / right backing).
    style: basic | sparse | driving | son (syncopated: the mid-bar chord lands on the "and" of 2) | bossa (bossa nova: clave comping, side stick, root-fifth bass). keys_program / bass_program: General MIDI program numbers
    (keys 0 piano, 4 e-piano, 48 strings; bass 32 acoustic, 33 finger, 34 pick). tuning_cents: detune
    bass/keys; by default the backing matches the recording's measured tuning (pass 0 for A440).
    stems: also one wav per instrument. After rendering, ask the user to listen to the split file."""
    p = _open(project_dir)
    changes = {k: v for k, v in dict(style=style, keys_program=keys_program, bass_program=bass_program,
                                     backing_gain_db=backing_gain_db, count_in=count_in,
                                     tuning_cents=tuning_cents).items() if v is not None}
    if style is not None and style not in STYLES:
        raise ValueError(f"style must be one of {sorted(STYLES)}")
    p.update(**changes)
    paths = p.render(stems=stems)
    return "\n".join(f"{k}: {v}" for k, v in paths.items()) + f"\nbacking tuned {p.backing_tuning():+.1f} cents"


@tool
def drum_loop(project_dir: str, prompt: str | None = None, variations: int | None = None, seed: int | None = None,
              pick: int | None = None, gain_db: float | None = None, raw_prompt: bool | None = None,
              off: bool = False) -> str:
    """Drums from an AI-made percussion loop instead of the MIDI drums, e.g. prompt "Persian tombak and daf",
    "Brazilian samba batucada", "dry funk drum kit". Stable Audio 3 (local, Apple Silicon) makes `variations`
    30 s loops at the song's tempo (default 4, ~4 s each); among those whose pattern repeats clearly, the
    richest (longest pattern, most strong strokes) is cut into bars that fit the song's meter (also odd meters: a 3+2 bar is built from a 3-beat and a 2-beat
    piece of the loop, each starting on a strong stroke) and warped so every beat lands on the recording's
    beat. Then the project is rendered (like render): bass and keys from MIDI, drums from the loop. The
    setting stays, so later renders keep the loop (the .mid keeps its MIDI drum track).
    variations / seed: how many loops, and the first seed (another seed = other loops).
    pick: use loop n (1-based, from the list in the answer) instead of the automatic choice.
    gain_db: drum level (0 = default, about 4 dB under the recording in the mix).
    The prompt describes the sound (instruments, style); the song's tempo and "no melody" are added. Don't
    put a meter in it. raw_prompt=true sends it exactly as written (then include the BPM yourself).
    off=true: back to the MIDI drums. Takes ~20-40 s on first use for a song. After it, ask the user to
    listen to the split or mix file (you cannot hear it)."""
    p = _open(project_dir)
    if off:
        p.update(drum_loop=None, drum_loop_pick=None)
        paths = p.render()
        return "drum loop off: MIDI drums again.\n" + "\n".join(f"{k}: {v}" for k, v in paths.items())
    changes = {k: v for k, v in dict(drum_loop=prompt, drum_loop_variations=variations, drum_loop_seed=seed,
                                     drum_loop_gain_db=gain_db, drum_loop_raw=raw_prompt).items() if v is not None}
    if prompt is not None and raw_prompt is None:
        changes["drum_loop_raw"] = False
    if prompt is not None or seed is not None or variations is not None or pick is not None or raw_prompt is not None:
        changes["drum_loop_pick"] = pick  # a new set of loops: automatic choice unless a loop is named
    if not (changes.get("drum_loop") or p.settings.drum_loop):
        raise ValueError("give a prompt describing the drums, e.g. 'Persian tombak and daf'")
    p.update(**changes)
    paths = p.render()
    r = p.loop_report
    lines = [f"prompt sent: {r['prompt']}", "loops (pattern length, strong strokes, how clearly it repeats 0-1):"]
    for lp in r["loops"]:
        mark = "  <- used" if lp["n"] == r["chosen"] else ""
        lines.append(f"  {lp['n']}. {lp['file']}  " + ("unusable (no steady beat)" if lp.get("unusable") else
                     f"{lp['pattern_beats']}-beat pattern, {lp['strong_strokes']} strong, repeat {lp['repeat_score']}")
                     + mark)
    lines.append(f"used loop {r['chosen']}: {r['pattern']}")
    lines += [f"{k}: {v}" for k, v in paths.items()]
    lines.append("Ask the user to listen. Other loops: pick=n; new loops: another seed; louder/softer: gain_db; "
                 "MIDI drums again: off=true.")
    return "\n".join(lines)


@tool
def instrument_sample(project_dir: str, instrument: str, first_bar: int = 1, last_bar: int = 8,
                      part: str | None = None, strengths: list[float] | None = None, seed: int = 7,
                      program: int | None = None, hold_chords: bool | None = None) -> str:
    """A short sample of a part in a real instrument's sound. ANY instrument and any part - never refuse.
    Use it when the user wants to hear how something would sound on a real instrument (the normal backing is
    a cheap General MIDI sound). For a few bars (at most 120 s; longer is shortened): pick a section that shows
    the song, e.g. the first chord loop after the intro (bars with a chord, from `chart`), usually 8.

    part (default from the instrument's name):
      keys      the chords: "Hammond B3 organ with a rotary Leslie speaker", "warm Rhodes", "string section",
                "accordion", "oud" (anything that isn't bass, drums or a melody instrument)
      bass      the bass line: "fretless bass", "upright bass", "synth bass"
      drums     the drum part: "real jazz drum kit", "brushes"
      melody    a melody over the song: "flute", "alto sax", "violin", "trumpet", "ney" - a simple line
                written from the chords (chord tones on the strong beats, scale steps between), played by
                the AI in that sound; another `seed` writes another line
      recording the user's own recording re-played in another sound ("my guitar as a flute"); 0.3 keeps
                their notes best
    How it works: the part of those bars is played with the closest General MIDI sound (organ, strings, pads
    hold the chords; fretless/upright/synth bass), then a local AI model (Stable Audio 3) re-plays that audio
    in the described sound. `strengths` = how much the model may change it: 0.3 and 0.4 keep the notes and
    the timing (default: both, so the user can compare); 0.5 keeps the notes but plays its own rhythm; 0.6 and
    more plays other notes - use it only if the user wants a freer part. Another `seed` gives another tone.
    program / hold_chords: override the General MIDI source sound / held chords (keys).
    Nothing in the project changes; files go to <project>/samples/. About 10-20 s.

    Then play the "all in a row" file for the user (audio_player(audio=...)), or the parts as lanes so they
    can mix, and ask in simple words which version sounds best (you cannot hear it). Pass on the answer's
    notes (e.g. a bass needs headphones: laptop speakers play almost none of it)."""
    from .instruments import instrument_sample as make

    p = _open(project_dir)
    r = make(p, instrument, first_bar, last_bar, tuple(strengths) if strengths else (0.3, 0.4), seed, program,
             hold_chords, part, log=_log)
    src = (f"General MIDI program {r['source_program']}" if r["source_program"] is not None
           else "the General MIDI drum kit")
    lines = [f"part: {r['part']}; bars {r['bars'][0]}-{r['bars'][1]} ({r['time_s'][0]:.2f}-{r['time_s'][1]:.2f} s): "
             f"{' | '.join(r['chords'])}",
             f"prompt sent: {r['prompt']}",
             f"source: {src}" + (", held chords" if r["held_chords"] else ""),
             *(f"note: {n}" for n in r["notes"]),
             f"all versions in a row (1 s gap, with the recording and the other parts): {r['all_in_a_row']}",
             "versions (in this order):"]
    for i, f in enumerate(r["files"], 1):
        lines.append(f"  {i}. {f['version']}: mix {f['mix']} | {r['part']} only {f['instrument_only']}")
    lines.append("Tell the user in simple words: 1 = the normal MIDI sound, then the real-instrument versions; "
                 "lower strength = closer to the original notes and timing. Ask which they like.")
    return "\n".join(lines)


@tool
def project_info(project_dir: str) -> str:
    """Current settings and files of a project."""
    p = _open(project_dir)
    files = sorted(f.name for f in p.dir.iterdir() if f.is_file())
    return json.dumps({"meta": p.meta, "settings": p.settings.__dict__, "files": files}, indent=1, default=str)


# ── stems, preprocessing, frequency analysis ──────────────────────────────────

def _audio_path(audio: str) -> "pathlib.Path":
    import pathlib

    from .audio import download, is_url

    path = download(audio, pathlib.Path(".")).resolve() if is_url(audio) else pathlib.Path(audio).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"not found: {path}")
    return path


@tool
def separate_stems(audio: str, out_dir: str | None = None, stem: str | None = None, model: str | None = None,
                   format: str = "wav", device: str = "cpu", project_dir: str | None = None,
                   use_stem: str | None = None) -> str:
    """Split a recording into stems with Demucs (cached; first run downloads the model).

    stem: only this stem + 'no_<stem>' (the rest of the song), e.g. 'guitar', 'piano', 'vocals', 'bass',
          'drums'. Without it: all stems of the model (htdemucs_6s: drums, bass, other, vocals, guitar, piano).
    model: htdemucs_6s (default; has guitar/piano), htdemucs_ft (best 4-stem, slower), htdemucs, mdx_extra.
    format: wav | flac | mp3. device: cpu | mps | cuda. Takes ~1-3 min per 4-min song on a laptop CPU.
    project_dir + use_stem: make that stem the project's audio (detection re-runs on it).
    """
    import pathlib

    import soundfile as sf

    from .separate import DEFAULT_MODEL, model_for, separate

    src = _audio_path(audio)
    out = pathlib.Path(out_dir).expanduser().resolve() if out_dir else (
        _open(project_dir).dir / "stems" if project_dir else src.parent / f"{src.stem.replace(' ', '_')}_stems")
    paths = separate(src, out, model or (model_for(stem) if stem else DEFAULT_MODEL), device,
                     two_stems=stem, fmt=format, prefix=f"{src.stem.replace(' ', '_')}_", log=_log)
    lines = [f"stems in {out}:"]
    for name, path in paths.items():
        try:
            x, sr = sf.read(path, always_2d=True)
            lvl = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
            lines.append(f"- {name}: {path}  ({len(x) / sr:.1f}s, RMS {lvl:.1f} dBFS)")
        except Exception:
            lines.append(f"- {name}: {path}")
    if project_dir and use_stem:
        if use_stem not in paths:
            raise ValueError(f"no stem {use_stem!r}; have {sorted(paths)}")
        _open(project_dir).set_source(paths[use_stem], f"stem '{use_stem}' of {src.name}")
        lines.append(f"project {project_dir} now uses the {use_stem} stem (detection re-runs on next call)")
    lines.append("Very quiet stems (RMS below about -45 dBFS) are mostly bleed: the instrument is not really there.")
    return "\n".join(lines)


@tool
def audio_info(audio: str) -> str:
    """Inspect an audio file with ffprobe/FFmpeg: format, duration, sample rate, channels, loudness
    (EBU R128 integrated LUFS, true peak, loudness range), sample peak, mean level, clipping risk."""
    from .preprocess import info

    return json.dumps(info(_audio_path(audio)), indent=1)


@tool
def preprocess_audio(audio: str, output: str | None = None, start_s: float | None = None,
                     duration_s: float | None = None, mono: bool = False, sample_rate: int | None = None,
                     highpass_hz: float | None = None, lowpass_hz: float | None = None, denoise: bool = False,
                     denoise_db: float | None = None, noise_floor_db: float | None = None,
                     noise_start_s: float | None = None, noise_duration_s: float | None = None,
                     gain_db: float | None = None, pitch_cents: float | None = None, tempo: float | None = None,
                     normalize: str | None = None, target_lufs: float = -16.0, fade_in_s: float | None = None,
                     fade_out_s: float | None = None, project_dir: str | None = None) -> str:
    """Preprocess audio with FFmpeg in one pass and report the result (audio_info of the output).

    start_s/duration_s: trim. mono / sample_rate: convert. highpass_hz/lowpass_hz: filter (e.g. highpass 70 to
    remove rumble). denoise: FFT denoiser (hiss/hum), timing unchanged. denoise_db: how much to reduce the
    noise (default 12; 6 gentle, 20-30 strong, more sounds watery). noise_floor_db: noise level to remove
    when there is no sample (-80..-20 dBFS, default -25).
    noise_start_s + noise_duration_s: a noise sample - a stretch of the input file (its own time, not
    affected by start_s) where only the hiss/hum/room noise sounds, no playing, 1-3 s. The denoiser learns
    that noise spectrum and removes it from the whole file; much better than the fixed setting. Implies
    denoise. Find one with find_noise_sample. gain_db: level. normalize: 'loudness' (EBU R128 to
    target_lufs) or 'peak' (-1 dBFS). pitch_cents: shift pitch, keep tempo (e.g. +25 when frequency_analysis
    says the instrument is tuned 25 cents flat; helps chord recognition). tempo: speed factor, keeps pitch.
    fade_in_s/fade_out_s: fades. output: path (.wav/.flac/.mp3; default <name>_pre.wav next to the input).
    project_dir: use the result as the project's audio (detection re-runs). Note: trimming or tempo changes
    move the timing, so the backing then follows the processed file, not the original.
    """
    import pathlib

    from .preprocess import preprocess

    src = _audio_path(audio)
    dst = pathlib.Path(output).expanduser().resolve() if output else src.with_name(f"{src.stem.replace(' ', '_')}_pre.wav")
    res = preprocess(src, dst, start_s=start_s, duration_s=duration_s, mono=mono, sample_rate=sample_rate,
                     highpass_hz=highpass_hz, lowpass_hz=lowpass_hz, denoise=denoise, gain_db=gain_db,
                     denoise_db=denoise_db, noise_floor_db=noise_floor_db, noise_start_s=noise_start_s,
                     noise_duration_s=noise_duration_s,
                     pitch_cents=pitch_cents, tempo=tempo, normalize=normalize, target_lufs=target_lufs,
                     fade_in_s=fade_in_s, fade_out_s=fade_out_s)
    if project_dir:
        _open(project_dir).set_source(dst, "preprocessed: " + (", ".join(res["filters"]) or "converted"))
        res["project"] = f"{project_dir} now uses {dst.name} (detection re-runs on next call)"
    return json.dumps(res, indent=1)


@tool
def find_noise_sample(audio: str | None = None, project_dir: str | None = None, min_duration_s: float = 1.0,
                      count: int = 5) -> str:
    """Find candidate noise samples for preprocess_audio's noise_start_s/noise_duration_s: the quietest
    steady stretches of a file or a project's audio (often before the first note, between songs or after
    the last note has died away), quietest first.

    Per candidate: the quiet region, its quietest min_duration_s window (sample_start_s/sample_duration_s =
    the suggested sample), RMS/peak dBFS, below_music_db (how far under the loud parts; >= ~20 is a pause),
    steadiness_db (level wobble; hiss is < ~2), flatness (hiss/room ~0.3-1, ringing notes or hum < ~0.12),
    centroid_hz and a verdict. Pick the quietest candidate whose verdict is 'good noise sample'. If none
    is, say so: a sample with playing in it would remove part of the music. Offer the user the stretch in
    audio_player(start_s, end_s) to confirm it is only hiss before denoising when it matters."""
    from .preprocess import quiet_parts

    if bool(audio) == bool(project_dir):
        raise ValueError("give either audio or project_dir")
    path = _audio_path(audio) if audio else _open(project_dir).source
    r = quiet_parts(path, min_duration_s, count)
    lines = [f"{path} (use this file in preprocess_audio): {_fmt(r['duration_s'])}, music level {r['music_level_db']} dBFS (95th pct of 50 ms levels)"
             + (f", {r['digital_silence_s']} s of digital silence skipped" if r["digital_silence_s"] else "")]
    for k, c in enumerate(r["candidates"], 1):
        lines.append(f"{k}. {c['start_s']:.2f}-{c['end_s']:.2f}s ({_fmt(c['start_s'])}-{_fmt(c['end_s'])}): "
                     f"sample noise_start_s={c['sample_start_s']} noise_duration_s={c['sample_duration_s']}; "
                     f"RMS {c['rms_db']} dBFS, peak {c['peak_db']}, {c['below_music_db']} dB below music, "
                     f"steadiness {c['steadiness_db']} dB, flatness {c['flatness']}, centroid {c['centroid_hz']} Hz"
                     f" -> {c['verdict']}")
    if not r["candidates"]:
        lines.append("no candidates (the file is too short or only digital silence is quiet)")
    return "\n".join(lines)


def _denoise_report(res: dict, src: "pathlib.Path", project_dir: str | None, label: str) -> str:
    import pathlib

    import soundfile as sf

    def rms(p):
        x, _ = sf.read(p, always_2d=True)
        return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)

    lines = [f"{label}{' (cached)' if res.get('cached') else ''}"
             + (f" in {res['seconds']:.0f}s" if res.get("seconds") else "") + f" ({res['model']})",
             f"clean: {res['output']}  (RMS {rms(res['output']):.1f} dBFS; input {rms(src):.1f})"]
    if res.get("noise"):
        lines.append(f"removed noise: {res['noise']}  (RMS {rms(res['noise']):.1f} dBFS) - listen to it: notes or "
                     "words in it mean the model took some of the wanted sound")
    lines.append("Timing and length are unchanged" + (", so a backing made from the original still lines up."
                                                      if label.startswith("music") else "."))
    if project_dir:
        _open(project_dir).set_source(res["output"], f"{label} of {src.name}")
        lines.append(f"project {project_dir} now uses {pathlib.Path(res['output']).name} (detection re-runs on next call)")
    return "\n".join(lines)


@tool
def denoise_music(audio: str | None = None, project_dir: str | None = None, strength: str = "normal",
                  output: str | None = None, format: str = "wav") -> str:
    """Remove background noise from music with a local AI model (Mel-Band Roformer denoise by aufr33,
    trained on music): hiss, hum, room noise, crackle, fan/traffic - including noise that changes over time,
    which preprocess_audio's FFT denoiser cannot follow, and with no noise-only stretch needed.

    audio: the file. project_dir: use the clean file as that project's audio (detection re-runs); without
    audio, the project's current audio is denoised. strength: 'normal' or 'aggressive' (removes more hiss;
    check the result for dulled cymbals/strings). Writes <name>_denoised.<format> (wav | flac | mp3) and
    <name>_denoised_noise.<format> (what was removed) next to the input, in the project folder, or at output.
    Takes about 1.5x the audio length on an Apple M2 GPU (a 4-min song ~6 min), cached afterwards; the
    first run downloads the model (~0.9 GB). Needs audio-separator (the error says how to install it).
    Not for spoken voice: use denoise_speech."""
    import pathlib

    from .denoise import default_output, denoise_music as run

    if not audio and not project_dir:
        raise ValueError("give audio and/or project_dir")
    src = _audio_path(audio) if audio else _open(project_dir).source
    dst = pathlib.Path(output).expanduser().resolve() if output else default_output(
        src, _open(project_dir).dir if project_dir else None, format)
    res = run(src, dst, strength, log=_log)
    return _denoise_report(res, src, project_dir, f"music denoised ({strength})")


@tool
def denoise_speech(audio: str, output: str | None = None, reduction_db: float | None = None,
                   post_filter: bool = False, format: str = "wav") -> str:
    """Remove background noise from spoken voice (voice memos, interviews, talking over a recording) with a
    local AI model, DeepFilterNet 3: fans, traffic, hum, room noise, keyboard, chatter. Optional tool - it is
    trained on speech and also removes instruments and music, so do not use it on a song or a solo
    instrument (use denoise_music).

    reduction_db: limit how much noise is removed (e.g. 15-25 keeps a natural room sound; default: all).
    post_filter: extra suppression between words (cleaner pauses, slightly thinner voice).
    Writes <name>_denoised.<format> (wav | flac | mp3) and <name>_denoised_noise.<format> (what was removed)
    next to the input, or at output. Faster than real time on a CPU; downloads the deep-filter program
    (~28 MB) on first use."""
    import pathlib

    from .denoise import default_output, denoise_speech as run

    src = _audio_path(audio)
    dst = pathlib.Path(output).expanduser().resolve() if output else default_output(src, None, format)
    res = run(src, dst, reduction_db, post_filter, log=_log)
    return _denoise_report(res, src, None, "speech denoised")


@tool
def set_source(project_dir: str, audio: str) -> str:
    """Make a project use another audio file (e.g. a stem or a preprocessed version of the recording).
    Detection re-runs on the next call; the mix will use this file."""
    p = _open(project_dir)
    p.set_source(_audio_path(audio), "set_source")
    p.analyze()
    p.chart(redetect=True)
    return _summary(p)


@tool
def frequency_analysis(audio: str | None = None, project_dir: str | None = None, start_s: float = 0.0,
                       end_s: float = 0.0, fft_size: int = 8192, max_peaks: int = 10) -> str:
    """Spectrum analysis in native C (compiled with clang -O3 on first use) of a file or a project's audio,
    between start_s and end_s (0 = to the end): tuning offset in cents vs A440, strongest spectral peaks with
    note names, energy per band (sub ... brilliance, dB), spectral centroid / rolloff / flatness, and the
    pitch-class profile (full range and bass range). Use it to check tuning, which notes really sound in a
    passage (e.g. is there an F or an F#?), how bright or muddy a recording is, or whether a stem is empty."""
    from . import freq
    from .audio import decode

    if bool(audio) == bool(project_dir):
        raise ValueError("give either audio or project_dir")
    sr = 22050
    if project_dir:
        y = _open(project_dir).audio()
    else:
        y = decode(_audio_path(audio), sr, 1)[:, 0]
    a, b = int(start_s * sr), int(end_s * sr) if end_s else len(y)
    seg = y[max(0, a):max(a + 1, b)]
    if len(seg) < 1024:
        raise ValueError("segment too short (need at least ~0.05 s)")
    r = freq.analyze(seg, sr, fft_size, max_peaks)
    lines = [f"segment {start_s:.2f}-{(b / sr):.2f}s, fft {fft_size} at {sr} Hz (native C, {freq.library_path().name})",
             f"tuning: {r['tuning_cents']:+.1f} cents vs A440 equal temperament",
             f"centroid {r['centroid_hz']} Hz, rolloff(85%) {r['rolloff85_hz']} Hz, flatness {r['flatness']}",
             "bands dB: " + ", ".join(f"{k} {v}" for k, v in r["bands_db"].items()),
             "pitch classes (60-2000 Hz): " + freq.top_notes(r["pitch_classes"], 6),
             "bass pitch classes (30-260 Hz): " + freq.top_notes(r["bass_pitch_classes"], 3),
             "peaks: " + ", ".join(f"{q['note']} ({q['hz']} Hz, {q['db']} dB)" for q in r["peaks"])]
    return "\n".join(lines)


@tool
def pitch_classes(project_dir: str, first_bar: int = 1, last_bar: int = 8) -> str:
    """Which notes sound in each bar (native C spectrum, tuning-corrected), next to the chart chord:
    chord tones that are missing and strong notes outside the chord. Evidence for chord review, e.g. F vs Dm
    (look for C vs D), a power chord (no third), a sus chord, or a wrong bass note."""
    from . import freq
    from .arrange import bar_groups
    from .chords import NOTE_NAMES, QUALITIES, parse_cell

    p = _open(project_dir)
    lay, rows, y, sr = p.layout(), p.chart(), p.audio(), 22050
    tune = freq.analyze(y, sr)["tuning_cents"]
    out = [f"tuning {tune:+.1f} cents (corrected); values: amplitude per pitch class, strongest = 1.00",
           "bar | chord | notes heard | bass | missing chord tones | strong non-chord notes"]
    for k in range(max(0, first_bar - 1), min(len(rows), last_bar)):
        r = rows[k]
        a, b = int(lay.bar_start_s(k) * sr), int(lay.bar_end_s(k) * sr)
        mag = freq.avg_spectrum(y[a:max(a + 2048, b)], 8192, 2048)
        full, bass = freq.chroma(mag, sr, 8192, 60, 2000, tune), freq.chroma(mag, sr, 8192, 30, 260, tune)
        tones = set()
        for ch in parse_cell(r["chord"], len(bar_groups(lay.grouping, lay.bars[k][1]))):
            if ch:
                tones |= {(ch.root + i) % 12 for i in QUALITIES[ch.quality]}
                tones.add(ch.bass_pc)
        missing = [NOTE_NAMES[t] for t in sorted(tones) if full[t] < 0.3]
        extra = [NOTE_NAMES[i] for i in range(12) if i not in tones and full[i] >= 0.6]
        notes = freq.top_notes({NOTE_NAMES[i]: float(v) for i, v in enumerate(full)}, 5)
        bnote = freq.top_notes({NOTE_NAMES[i]: float(v) for i, v in enumerate(bass)}, 1)
        out.append(f"{r['bar']} | {r['chord']} | {notes} | {bnote} | {' '.join(missing) or '-'} | {' '.join(extra) or '-'}")
    return "\n".join(out)


@tool
def export_mix(project_dir: str | None = None, audio: str | list[str] | None = None, which: str = "split",
               lanes: dict[str, dict] | list[dict] | None = None, start_s: float | None = None,
               end_s: float | None = None, format: str = "wav", labels: list[str] | None = None) -> CallToolResult:
    """Export a mixdown of a multi-track file, or of several files played together, as a stereo audio file,
    rendered from the original quality (same mixer as the player card: volume, mute, solo, pan per track).

    project_dir + which='split' (default): tracks 'recording' and 'backing'. Or audio=<file>: one track per
    channel ('track1', 'track2', ...). Or audio=[file, file, ...]: any number of files mixed from 0 s, one
    track each, named by labels or else by file name without extension (as in audio_player with the same
    list). lanes: settings per track, by name, e.g.
    {"recording": {"volume": 1.0, "pan": 0}, "backing": {"volume": 0.7, "pan": 0, "mute": false, "solo": false}}
    (volume 0-1.5, pan -1 left .. 1 right). Missing tracks: volume 1, centred. start_s/end_s: export only a
    section. format: wav (24-bit) | flac | mp3 (320k). The file is written next to the project / audio.
    """
    from .preprocess import probe

    if isinstance(audio, (list, tuple)):
        audio = [a for a in audio if a]
        audio = audio[0] if len(audio) == 1 else (audio or None)
    if bool(project_dir) == bool(audio):
        raise ValueError("give either project_dir or audio")
    if isinstance(audio, list):
        from .player import lane_names

        src = [_audio_path(a) for a in audio]
        names = list(labels or [])[:len(src)]
        names += lane_names(src)[len(names):]
        out_dir, stem = src[0].parent, f"{src[0].stem.replace(' ', '_')[:40]}+{len(src) - 1}"
    elif project_dir:
        p = _open(project_dir)
        files = {"split": f"{p.name}_split.wav"}
        if which not in files:
            raise ValueError("which must be 'split' (the multi-track file of a project); use audio=<file> otherwise")
        src = p.dir / files[which]
        if not src.exists():
            p.render()
        names, out_dir, stem = ["recording", "backing"], p.dir, src.stem
    else:
        src = _audio_path(audio)
        ch = probe(src)["channels"] or 1
        names, out_dir, stem = [f"track{i + 1}" for i in range(ch)], src.parent, src.stem.replace(" ", "_")
    if isinstance(lanes, dict):
        unknown = set(lanes) - set(names)
        if unknown:
            raise ValueError(f"unknown track(s) {sorted(unknown)}; tracks are {names}")
        settings = [lanes.get(n, {}) for n in names]
    else:
        settings = list(lanes or [])
        settings += [{}] * (len(names) - len(settings))
    return _export(src, out_dir, stem, names, settings[:len(names)], start_s, end_s, format)


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
