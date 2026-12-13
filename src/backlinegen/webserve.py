"""Tiny local web server for "open the player in a browser tab".

Started lazily inside the MCP server process, bound to 127.0.0.1 on a free port (or
$BACKLINEGEN_PLAYER_PORT). It serves only registered players, under unguessable tokens:

  GET /p/<token>        the player page (ui/player.html with its data; audio streamed, not embedded)
  GET /a/<token>.mp3    the compressed audio, with HTTP Range support (needed for seeking)

It never writes to stdout (stdout is the MCP stdio channel). The pages live as long as the
MCP server process; the standalone HTML files on disk stay usable afterwards.
"""

import json
import os
import pathlib
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .player import DATA_PLACEHOLDER, player_html

_players: dict[str, tuple[dict, pathlib.Path]] = {}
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
        if m and m.group(1) in _players:
            return self._page(m.group(1))
        m = re.match(r"^/a/([0-9a-f]{32})\.mp3$", path)
        if m and m.group(1) in _players:
            return self._audio(_players[m.group(1)][1])
        self.send_error(404)

    def _page(self, token: str) -> None:
        data, _ = _players[token]
        payload = json.dumps({**data, "src": f"/a/{token}.mp3", "tab": True}).replace("</", "<\\/")
        body = player_html().replace(DATA_PLACEHOLDER, payload, 1).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _audio(self, file: pathlib.Path) -> None:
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
        self.send_header("Content-Type", "audio/mpeg")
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


def _ensure_server() -> ThreadingHTTPServer:
    global _server
    with _lock:
        if _server is None:
            port = int(os.environ.get("BACKLINEGEN_PLAYER_PORT", "0"))
            _server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
            _server.daemon_threads = True
            threading.Thread(target=_server.serve_forever, name="backlinegen-player-http", daemon=True).start()
        return _server


def register(token: str, data: dict, audio: pathlib.Path) -> str:
    """Makes a player available at a local URL and returns it."""
    if not _TOKEN.match(token):
        raise ValueError("bad token")
    srv = _ensure_server()
    _players[token] = ({k: v for k, v in data.items() if k not in ("audio_token", "tab_url")}, pathlib.Path(audio))
    return f"http://127.0.0.1:{srv.server_address[1]}/p/{token}"


def url_for(token: str) -> str | None:
    if token not in _players or _server is None:
        return None
    return f"http://127.0.0.1:{_server.server_address[1]}/p/{token}"


def shutdown() -> None:
    global _server
    with _lock:
        if _server is not None:
            _server.shutdown()
            _server.server_close()
            _server = None
        _players.clear()
