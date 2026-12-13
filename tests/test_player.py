"""Audio player card: payload, standalone HTML, MCP App wiring."""

import json
import shutil

import numpy as np
import pytest
import soundfile as sf

from backlinegen import player

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def test_build_payload_and_standalone(tmp_path):
    sr = 44100
    t = np.arange(sr * 3) / sr
    left = 0.5 * np.sin(2 * np.pi * 220 * t) * (t < 1.5)  # recording only in the first half
    right = 0.3 * np.sin(2 * np.pi * 110 * t)
    src = tmp_path / "split.wav"
    sf.write(src, np.stack([left, right], 1).astype(np.float32), sr)
    rows = [{"bar": 1, "start_s": "0.0", "beats": 4, "chord": "Am"}, {"bar": 2, "start_s": "1.5", "beats": 4, "chord": "Am"},
            {"bar": 3, "start_s": "2.2", "beats": 2, "chord": "D5"}]
    markers = player.bar_markers(rows, 4)
    assert [m["label"] for m in markers] == ["Am", "Am", "D5"]  # every bar shows its chord
    assert [m["change"] for m in markers] == [True, False, True]
    assert [(m["bar"], m["beats"]) for m in markers] == [(1, 4), (2, 4), (3, 2)]  # for "bar 3, beat 1.5" in the card
    data, uri, mp3 = player.build(src, tmp_path / "cache", "song", "sub", markers, (0.5, 2.0), 0.75,
                                  ["recording", "backing"], split_lanes=True)
    assert uri.startswith("data:audio/mpeg;base64,") and mp3.exists()
    assert len(data["peaks"]) == 2 and len(data["peaks"][0]) == player.PEAK_BINS
    first, second = np.array(data["peaks"][0][:700]), np.array(data["peaks"][0][900:])
    assert first.mean() > 10 * max(second.mean(), 1e-3)  # lane 1 = left channel, silent after 1.5 s
    assert abs(data["duration"] - 3.0) < 0.05 and data["selection"] == [0.5, 2.0] and data["speed"] == 0.75
    html = player.write_standalone({**data, "title": "a </script> b"}, uri, tmp_path / "p.html").read_text()
    assert player.DATA_PLACEHOLDER not in html and "<\\/script>" in html
    embedded = html.split('<script id="bg-data" type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(embedded)["src"] == uri


def test_mcp_app_wiring(monkeypatch):
    import asyncio

    from backlinegen import server

    tools = {b.kwargs.get("name"): b for b in server.apps.tools()}
    assert tools["audio_player"].meta["ui"]["resourceUri"] == player.PLAYER_URI
    assert tools["player_audio"].meta["ui"]["visibility"] == ["app"]
    res = server.apps.resources()[0].resource
    assert res.uri == player.PLAYER_URI and res.mime_type == "text/html;profile=mcp-app"
    assert res.meta["ui"]["permissions"] == {"clipboardWrite": {}}  # the card's Copy buttons
    html = asyncio.run(res.read())
    assert "ui/initialize" in html and "ui/notifications/tool-result" in html
    # read on every request, so an edited card reaches a running server's host
    monkeypatch.setattr(player, "player_html", lambda: "<html>edited</html>")
    assert asyncio.run(res.read()) == "<html>edited</html>"


def test_tab_web_server(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    import urllib.error
    import urllib.request
    import uuid

    from backlinegen import webserve

    mp3 = tmp_path / "a.mp3"
    mp3.write_bytes(bytes(range(256)) * 40)  # 10240 bytes
    token = uuid.uuid4().hex
    url = webserve.register(token, {"title": "t </script>", "duration": 1.0, "peaks": [[0.1]], "audio_token": token},
                            mp3)
    assert url.startswith("http://127.0.0.1:") and url.endswith(f"/p/{token}")
    try:
        page = urllib.request.urlopen(url).read().decode()
        data = json.loads(page.split('<script id="bg-data" type="application/json">', 1)[1].split("</script>", 1)[0])
        assert data["src"] == f"/a/{token}.mp3" and data["tab"] is True and "audio_token" not in data
        base = url.rsplit("/p/", 1)[0]
        full = urllib.request.urlopen(f"{base}/a/{token}.mp3")
        assert full.status == 200 and full.headers["Accept-Ranges"] == "bytes" and len(full.read()) == 10240
        part = urllib.request.urlopen(urllib.request.Request(f"{base}/a/{token}.mp3", headers={"Range": "bytes=100-199"}))
        assert part.status == 206 and part.headers["Content-Range"] == "bytes 100-199/10240"
        assert part.read() == (bytes(range(256)) * 40)[100:200]
        tail = urllib.request.urlopen(urllib.request.Request(f"{base}/a/{token}.mp3", headers={"Range": "bytes=-10"}))
        assert tail.read() == (bytes(range(256)) * 40)[-10:]
        for bad in (f"{base}/p/{uuid.uuid4().hex}", f"{base}/a/{uuid.uuid4().hex}.mp3", f"{base}/etc/passwd"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(bad)
            assert e.value.code == 404
    finally:
        webserve.shutdown()


def test_players_survive_server_restart(tmp_path, monkeypatch):
    """A card drawn before the host restarted the MCP server: its tab_url points at a dead port, so the card asks
    the new process (player_tab_url), which knows the player from disk and serves it; audio and export work too."""
    import urllib.request
    import uuid

    from backlinegen import server, webserve

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    mp3 = tmp_path / "a.mp3"
    mp3.write_bytes(b"\xff" * 512)
    token = uuid.uuid4().hex
    src = {"path": tmp_path / "song.wav", "dir": tmp_path, "stem": "song", "names": ["recording", "backing"]}
    webserve.register(token, {"title": "t", "duration": 1.0, "peaks": [[0.1]], "audio_token": token}, mp3, src)
    webserve.shutdown()  # "restart": the old process and its port are gone, memory is empty
    server._player_files.clear()
    server._player_src.clear()
    try:
        res = server.player_tab_url(token, "#t=1.5&loop=1")
        url = res.structured_content["url"]
        assert url.endswith(f"/p/{token}#t=1.5&loop=1")
        page = urllib.request.urlopen(url.split("#")[0]).read().decode()
        assert f"/a/{token}.mp3" in page
        assert urllib.request.urlopen(url.split("/p/")[0] + f"/a/{token}.mp3").read() == b"\xff" * 512
        assert server._player(token) == (mp3, src)  # player_audio / player_export_mix find it again
        with pytest.raises(Exception):
            server.player_tab_url(uuid.uuid4().hex)  # never shown
        with pytest.raises(Exception):
            server.player_tab_url(token, "#x=<script>")
    finally:
        webserve.shutdown()


def test_open_tab_rejects_bad_input():
    from backlinegen import server

    with pytest.raises(Exception):
        server.player_open_tab("0" * 32, "#t=1&x=<script>")
    with pytest.raises(Exception):
        server.player_open_tab("0" * 32, "#t=1")  # unknown player


def test_mix_export_matches_web_audio_law(tmp_path):
    import math

    from backlinegen import mixexport

    sr = 44100
    t = np.arange(sr) / sr
    rec, bk = 0.5 * np.sin(2 * np.pi * 220 * t), 0.4 * np.sin(2 * np.pi * 330 * t)
    src = tmp_path / "split.wav"
    sf.write(src, np.stack([rec, bk], 1).astype(np.float32), sr, subtype="FLOAT")
    L = mixexport.Lane
    # backing muted, recording hard left -> left = recording, right = silence
    r = mixexport.export(src, [L(1.0, -1.0), L(1.0, 0.0, mute=True)], tmp_path, "s", ["recording", "backing"])
    y, _ = sf.read(r["path"])
    assert np.allclose(y[:, 0], rec, atol=1e-4) and np.abs(y[:, 1]).max() < 1e-4
    assert r["mix"] == "recording 100% L100, backing off"
    # both centred at 70 % / 100 %: equal-power centre = cos(pi/4) per side
    r = mixexport.export(src, [L(0.7, 0.0), L(1.0, 0.0)], tmp_path, "s", fmt="flac")
    y, _ = sf.read(r["path"])
    want = (0.7 * rec + bk) * math.cos(math.pi / 4)
    assert np.allclose(y[:, 0], want, atol=1e-4) and np.allclose(y[:, 1], want, atol=1e-4)
    # solo + section + loud mix gets lowered instead of clipping
    r = mixexport.export(src, [L(1.5, 0.0, solo=True), L(1.5, 0.0)], tmp_path, "s", start_s=0.25, end_s=0.75, fmt="mp3")
    assert abs(r["duration_s"] - 0.5) < 0.06 and r["path"].endswith(".mp3")
    loud = mixexport.export(src, [L(1.5, -1.0), L(1.5, -1.0)], tmp_path, "s")
    assert loud["normalized_db"] < 0 and np.abs(sf.read(loud["path"])[0]).max() <= 1.0
    # percent-style values from a person / model are accepted
    assert L.parse({"volume": 70, "pan": -100}) == L(0.7, -1.0)
    with pytest.raises(ValueError):
        mixexport.export(src, [L()], tmp_path, "s")  # 2 channels, 1 lane
