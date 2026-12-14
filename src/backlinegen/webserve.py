"""Tiny local web server for "open the player in a browser tab".

Started lazily inside the MCP server process, bound to 127.0.0.1 on a fixed port
($BACKLINEGEN_PLAYER_PORT, default 47613; a free port when that one is taken). It serves only
registered players, under unguessable tokens:

  GET /p/<token>        the player page (ui/player.html with its data; audio streamed, not embedded)
  GET /a/<token>.mp3    the compressed audio, with HTTP Range support (needed for seeking)
  GET /a/<token>/<i>.mp3  lane i's audio of a player mixing several files (one audio element per lane)
  GET /f/<id>/<name>    an exported file (mixdown), inline, with Range support
  POST /x/<token>       export the mix from a tab page (JSON body: lanes, start_s, end_s, format);
                        same-origin only

It never writes to stdout (stdout is the MCP stdio channel). Each player is also saved under
~/.cache/backlinegen/player/tabs/<token>.json, so a restarted (or another) MCP server process
still knows the players earlier cards were drawn for: their "Open in tab" button, audio and mix
export keep working after the host restarts the server. Entries older than 30 days are dropped.
"""

import json
import os
import pathlib
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .player import DATA_PLACEHOLDER, player_html

DEFAULT_PORT = 47613
KEEP_DAYS = 30
_players: dict[str, tuple[dict, list[pathlib.Path], dict]] = {}  # token -> (page data, mp3 per lane, export source)
_files: dict[str, pathlib.Path] = {}
_export_handler = None  # set by the MCP server: fn(token, lanes, start_s, end_s, fmt) -> dict
_TYPES = {".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".mid": "audio/midi"}
_server: ThreadingHTTPServer | None = None
_lock = threading.Lock()
_TOKEN = re.compile(r"^[0-9a-f]{32}$")


class _Handler(BaseHTTPRequestHandler):
    server_version = "backlinegen-player"

    def log_message(self, *args) -> None:  # keep stdout/stderr clean
        pass

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0].split("#", 1)[0]
        m = re.match(r"^/p/([0-9a-f]{32})$", path)
        if m and lookup(m.group(1)):
            return self._page(m.group(1))
        m = re.match(r"^/a/([0-9a-f]{32})(?:/(\d{1,3}))?\.mp3$", path)
        if m and lookup(m.group(1)):
            files, i = lookup(m.group(1))[1], int(m.group(2) or 0)
            return self._audio(files[i]) if i < len(files) else self.send_error(404)
        m = re.match(r"^/f/([0-9a-f]{32})/[^/]+$", path)
        if m and m.group(1) in _files:
            f = _files[m.group(1)]
            return self._audio(f, _TYPES.get(f.suffix.lower(), "application/octet-stream"))
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        m = re.match(r"^/x/([0-9a-f]{32})$", self.path)
        if not (m and lookup(m.group(1)) and _export_handler):
            return self.send_error(404)
        host = f"http://{self.headers.get('Host', '')}"
        if self.headers.get("Origin") not in (None, host):  # only the player page itself
            return self.send_error(403)
        try:
            n = min(int(self.headers.get("Content-Length", "0")), 1 << 16)
            body = json.loads(self.rfile.read(n) or b"{}")
            res = _export_handler(m.group(1), body.get("lanes") or [], body.get("start_s"), body.get("end_s"),
                                  body.get("format", "wav"))
            code, out = 200, res
        except Exception as e:  # report to the page
            code, out = 400, {"error": f"{type(e).__name__}: {e}"}
        data = json.dumps(out).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _page(self, token: str) -> None:
        data, files, _ = lookup(token)
        srcs = {"srcs": [f"/a/{token}/{i}.mp3" for i in range(len(files))]} if len(files) > 1 else {}
        payload = json.dumps({**data, "src": f"/a/{token}.mp3", **srcs, "tab": True}).replace("</", "<\\/")
        body = player_html().replace(DATA_PLACEHOLDER, payload, 1).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _audio(self, file: pathlib.Path, ctype: str = "audio/mpeg") -> None:
        if not file.exists():
            return self.send_error(404)
        size = file.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d*)-(\d*)$", rng or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:  # suffix range: last N bytes
                start = max(0, size - int(m.group(2)))
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with open(file, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):  # the browser stopped reading (seek)
                    return
                left -= len(chunk)


def _bind() -> ThreadingHTTPServer:
    env = os.environ.get("BACKLINEGEN_PLAYER_PORT")
    port = int(env) if env else DEFAULT_PORT
    try:
        return ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    except OSError:
        if env or port == 0:  # a port the user chose: say so
            raise
        return ThreadingHTTPServer(("127.0.0.1", 0), _Handler)  # e.g. another host's server has it


def _ensure_server() -> ThreadingHTTPServer:
    global _server
    with _lock:
        if _server is None:
            _server = _bind()
            _server.daemon_threads = True
            threading.Thread(target=_server.serve_forever, name="backlinegen-player-http", daemon=True).start()
        return _server


def _store() -> pathlib.Path:
    from .render import cache_dir

    return cache_dir() / "player" / "tabs"


def _plain(v):
    if isinstance(v, pathlib.Path):
        return str(v)
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _save(token: str, data: dict, audio: list[pathlib.Path], src: dict) -> None:
    try:
        d = _store()
        d.mkdir(parents=True, exist_ok=True)
        old = time.time() - KEEP_DAYS * 86400
        for f in d.glob("*.json"):
            try:
                if f.stat().st_mtime < old:
                    f.unlink()
            except OSError:
                pass
        tmp = d / f".{token}.tmp"
        tmp.write_text(json.dumps({"data": data, "audio": _plain(audio), "src": {k: _plain(v) for k, v in src.items()}}))
        tmp.replace(d / f"{token}.json")
    except OSError:  # the player still works in this process
        pass


def lookup(token: str) -> tuple[dict, list[pathlib.Path], dict] | None:
    """(page data, compressed audio per lane, export source) of a player shown by this or an earlier server process."""
    if not _TOKEN.match(token or ""):
        return None
    hit = _players.get(token)
    if hit is None:
        try:
            raw = json.loads((_store() / f"{token}.json").read_text())
            src = dict(raw.get("src") or {})
            for k in ("path", "dir"):
                if src.get(k):
                    src[k] = pathlib.Path(src[k])
            if src.get("paths"):
                src["paths"] = [pathlib.Path(x) for x in src["paths"]]
            audio = raw["audio"]  # one file (older entries) or one per lane
            hit = _players[token] = (raw["data"], [pathlib.Path(a) for a in ([audio] if isinstance(audio, str) else audio)], src)
        except (OSError, ValueError, KeyError, TypeError):
            return None
    return hit


def register(token: str, data: dict, audio: pathlib.Path | list[pathlib.Path], src: dict | None = None) -> str:
    """Makes a player available at a local URL (also to later server processes) and returns it.
    audio = its compressed audio, or one file per lane (several files mixed).
    src = where a mix export reads from and writes to (path or paths, dir, stem, names)."""
    if not _TOKEN.match(token):
        raise ValueError("bad token")
    srv = _ensure_server()
    page = {k: v for k, v in data.items() if k not in ("audio_token", "tab_url")}
    files = [pathlib.Path(a) for a in (audio if isinstance(audio, (list, tuple)) else [audio])]
    _players[token] = (page, files, dict(src or {}))
    _save(token, page, files, dict(src or {}))
    return f"http://127.0.0.1:{srv.server_address[1]}/p/{token}"


def set_export_handler(fn) -> None:
    global _export_handler
    _export_handler = fn


def register_file(path: pathlib.Path) -> str:
    """Serves a file (e.g. an exported mixdown) at an unguessable local URL."""
    import uuid
    from urllib.parse import quote

    srv = _ensure_server()
    fid = uuid.uuid4().hex
    _files[fid] = pathlib.Path(path)
    return f"http://127.0.0.1:{srv.server_address[1]}/f/{fid}/{quote(pathlib.Path(path).name)}"


def url_for(token: str) -> str | None:
    """The tab URL of a player on this process's web server (started if needed), or None if unknown.
    Works for players shown before a server restart: the URL a card got then may point at a dead port."""
    if lookup(token) is None:
        return None
    srv = _ensure_server()
    return f"http://127.0.0.1:{srv.server_address[1]}/p/{token}"


def shutdown() -> None:
    global _server
    with _lock:
        if _server is not None:
            _server.shutdown()
            _server.server_close()
            _server = None
        _players.clear()
        _files.clear()
