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
    assert [m["label"] for m in markers] == ["1 Am", "", "3 D5"]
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


def test_mcp_app_wiring():
    from backlinegen import server

    tools = {b.kwargs.get("name"): b for b in server.apps.tools()}
    assert tools["audio_player"].meta["ui"]["resourceUri"] == player.PLAYER_URI
    assert tools["player_audio"].meta["ui"]["visibility"] == ["app"]
    res = server.apps.resources()[0].resource
    assert res.uri == player.PLAYER_URI and res.mime_type == "text/html;profile=mcp-app"
    assert "ui/initialize" in res.text and "ui/notifications/tool-result" in res.text


def test_tab_web_server(tmp_path):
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


def test_open_tab_rejects_bad_input():
    from backlinegen import server

    with pytest.raises(Exception):
        server.player_open_tab("0" * 32, "#t=1&x=<script>")
    with pytest.raises(Exception):
        server.player_open_tab("0" * 32, "#t=1")  # unknown player
