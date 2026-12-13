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
