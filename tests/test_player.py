"""Audio player card: payload, standalone HTML, MCP App wiring."""

import json
import pathlib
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
        assert server._player(token) == ([mp3], src)  # player_audio / player_export_mix find it again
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


def _tone(path, sr, secs, freq, amp, channels=1):
    t = np.arange(int(sr * secs)) / sr
    x = amp * np.sin(2 * np.pi * freq * t)
    sf.write(path, np.stack([x] * channels, 1).astype(np.float32), sr, subtype="FLOAT")
    return x


def test_mix_files_export(tmp_path):
    """Several files mixed: one lane each, padded to the longest, mono / stereo Web Audio pan laws."""
    import math

    from backlinegen import mixexport

    _tone(tmp_path / "a.wav", 44100, 1.0, 220, 0.5)               # mono, 1 s
    _tone(tmp_path / "b.wav", 48000, 0.5, 330, 0.3, channels=2)   # stereo, 0.5 s, other rate
    _tone(tmp_path / "c.wav", 44100, 1.0, 440, 0.2)
    srcs = [tmp_path / "a.wav", tmp_path / "b.wav", tmp_path / "c.wav"]
    L = mixexport.Lane
    r = mixexport.export_files(srcs, [L(1.0, 0.0), L(1.0, 0.0), L(1.0, 0.0, mute=True)], tmp_path, "m",
                               ["a", "b", "c"])
    y, sr = sf.read(r["path"])
    assert sr == 48000 and abs(r["duration_s"] - 1.0) < 0.01 and r["mix"] == "a 100% C, b 100% C, c off"
    # the 0.5 s stereo file ends in silence; afterwards only the mono lane, at the equal-power centre gain
    tail = y[int(0.6 * sr):int(0.9 * sr), 0]
    assert abs(np.abs(tail).max() - 0.5 * math.cos(math.pi / 4)) < 0.01
    # stereo lane at centre passes unchanged (no -3 dB); panned hard left: both channels in the left
    r = mixexport.export_files(srcs, [L(1.0, 0.0, mute=True), L(1.0, 0.0, solo=True), L()], tmp_path, "m")
    y, _ = sf.read(r["path"])
    assert abs(np.abs(y[: int(0.4 * sr), 0]).max() - 0.3) < 0.01 and abs(np.abs(y[: int(0.4 * sr), 1]).max() - 0.3) < 0.01
    r = mixexport.export_files(srcs, [L(mute=True), L(1.0, -1.0), L(mute=True)], tmp_path, "m", fmt="flac")
    y, _ = sf.read(r["path"])
    assert abs(np.abs(y[: int(0.4 * sr), 0]).max() - 0.6) < 0.01 and np.abs(y[:, 1]).max() < 1e-4
    with pytest.raises(ValueError):
        mixexport.export_files(srcs, [L(), L()], tmp_path, "m")


def test_build_multi_and_tool(tmp_path, monkeypatch):
    import base64
    import urllib.request

    from backlinegen import server, webserve

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    _tone(tmp_path / "long.wav", 44100, 3.0, 220, 0.5, channels=2)
    _tone(tmp_path / "short.wav", 22050, 1.0, 330, 0.25)
    paths = [tmp_path / "long.wav", tmp_path / "short.wav", tmp_path / "long.wav"]
    assert player.lane_names(paths) == ["long", "short", "long (2)"]
    data, uris, files = player.build_multi(paths, tmp_path / "cache", "t", lane_labels=["guitar"])
    assert data["multi"] and data["lane_labels"] == ["guitar", "short", "long (2)"]
    assert len(data["peaks"]) == 3 and all(len(p) == player.PEAK_BINS for p in data["peaks"])
    assert abs(data["duration"] - 3.0) < 0.05 and data["lane_durations"][1] == pytest.approx(1.0, abs=0.02)
    short = np.array(data["peaks"][1])
    assert short[:500].mean() > 0.3 and short[600:].max() == 0  # silent after its end; same scale as the others
    from backlinegen.preprocess import probe
    assert all(abs(probe(f)["duration_s"] - 3.0) < 0.1 for f in files)  # every lane padded to the longest
    assert len(uris) == 3 and len(set(files)) == 2  # the same file twice shares its encoding
    # the tool: a list of files -> multi player; per-lane audio; export of the card's mixer
    monkeypatch.setattr(server, "client_supports_apps", lambda ctx: True)
    try:
        res = server.audio_player(None, audio=[str(p) for p in paths[:2]], labels=["gtr", "bass"])
        d = res.structured_content
        assert d["multi"] and d["lane_labels"] == ["gtr", "bass"] and len(res.meta["backlinegen/audios"]) == 2
        assert "gtr 0:03.00" in res.content[0].text and "bass 0:01.00" in res.content[0].text
        tok = d["audio_token"]
        a1 = server.player_audio(tok, 1).meta["backlinegen/audio"]
        assert base64.b64decode(a1.split(",", 1)[1]) == server._player_files[tok][1].read_bytes()
        with pytest.raises(Exception):
            server.player_audio(tok, 2)
        # what hosts drop without a word: the first lane must not be sent twice, and big audio goes in parts
        assert "backlinegen/audio" not in res.meta
        monkeypatch.setattr(server, "INLINE_AUDIO_MAX", 1000)
        for a in ([str(p) for p in paths[:2]], str(paths[0])):
            assert not server.audio_player(None, audio=a).meta
        monkeypatch.setattr(server, "AUDIO_PART_BYTES", 3000)
        got = [server.player_audio(tok, 0, 0)]
        n = got[0].structured_content["parts"]
        got += [server.player_audio(tok, 0, i) for i in range(1, n)]
        joined = "".join(r.meta["backlinegen/audio_part"] for r in got)
        assert n > 1 and base64.b64decode(joined, validate=True) == server._player_files[tok][0].read_bytes()
        with pytest.raises(Exception):
            server.player_audio(tok, 0, n)
        out = server.player_export_mix(tok, [{"volume": 1}, {"mute": True}]).structured_content
        assert out["mix"] == "gtr 100% C, bass off" and abs(out["duration_s"] - 3.0) < 0.01
        assert pathlib.Path(out["path"]).parent == tmp_path
        # the tab page lists one audio URL per lane, and serves them
        page = urllib.request.urlopen(d["tab_url"]).read().decode()
        pd = json.loads(page.split('<script id="bg-data" type="application/json">', 1)[1].split("</script>", 1)[0])
        assert pd["srcs"] == [f"/a/{tok}/0.mp3", f"/a/{tok}/1.mp3"]
        base = d["tab_url"].rsplit("/p/", 1)[0]
        assert urllib.request.urlopen(base + pd["srcs"][1]).read() == server._player_files[tok][1].read_bytes()
        # after a server restart the player (with all its lanes and sources) is found on disk
        webserve.shutdown()
        server._player_files.clear()
        server._player_src.clear()
        files2, src2 = server._player(tok)
        assert len(files2) == 2 and src2["paths"] == paths[:2]
        # export_mix tool with the same list (names from the file names)
        r = server.export_mix(audio=[str(p) for p in paths[:2]], lanes={"short": {"mute": True}})
        assert r.structured_content["mix"] == "long 100% C, short off"
    finally:
        webserve.shutdown()


def test_card_audio_fits_the_message(tmp_path, monkeypatch):
    """Lanes too big to come with the card are sent as lighter copies; the tab keeps the usual files."""
    rng = np.random.default_rng(0)
    paths = []
    for i in range(4):
        p = tmp_path / f"lane{i}.wav"
        sf.write(p, rng.normal(0, 0.1, (44100 * 6, 2)), 44100)
        paths.append(p)
    _, full, files = player.build_multi(paths, tmp_path / "c", "t")
    total = sum(map(len, full))
    for share in (0.9, 0.7, 0.4):
        monkeypatch.setattr(player, "CARD_AUDIO_MAX", int(total * share))
        _, uris, same = player.build_multi(paths, tmp_path / "c", "t")
        assert len(uris) == 4 and sum(map(len, uris)) <= total * share and same == files
        assert all(u.startswith("data:audio/ogg;base64,") for u in uris)  # lighter copies are Opus
    monkeypatch.setattr(player, "CARD_AUDIO_MAX", 1000)  # nothing fits: the usual files, fetched by the card
    assert player.build_multi(paths, tmp_path / "c", "t")[1] == full


def test_card_limit_is_below_the_server_limit():
    from backlinegen import server
    assert player.CARD_AUDIO_MAX < server.INLINE_AUDIO_MAX


def test_player_opens_with_preset_mixer(tmp_path, monkeypatch):
    from backlinegen import server

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    _tone(tmp_path / "a.wav", 44100, 1.0, 220, 0.5)
    _tone(tmp_path / "b.wav", 44100, 1.0, 330, 0.5)
    files = [str(tmp_path / "a.wav"), str(tmp_path / "b.wav")]
    monkeypatch.setattr(server, "client_supports_apps", lambda ctx: True)
    res = server.audio_player(None, audio=files, labels=["Guitar", "Rhodes"],
                              lanes={"Rhodes": {"volume": 150}, "Guitar": {"volume": 0.6, "pan": -0.5}})
    d = res.structured_content
    assert d["lane_mix"] == [{"vol": 0.6, "pan": -0.5}, {"vol": 1.5}]   # percent accepted; only given keys sent
    assert "Mixer opened with: Guitar 60% L50, Rhodes 150% C" in res.content[0].text
    res = server.audio_player(None, audio=files, lanes=[None, {"mute": True}])
    assert res.structured_content["lane_mix"] == [None, {"mute": True}]
    with pytest.raises(Exception, match="no lane named 'Keys'"):
        server.audio_player(None, audio=files, labels=["Guitar", "Rhodes"], lanes={"Keys": {"volume": 1}})
    with pytest.raises(Exception, match="2 or more lanes"):
        server.audio_player(None, audio=files[0], lanes={"a": {"volume": 1}})
    assert res.structured_content["open_args"] == {"audio": files, "labels": ["a", "b"]}  # for "Copy mix"
    html = (pathlib.Path(server.__file__).parent / "ui" / "player.html").read_text()
    assert "data.lane_mix" in html and 'id="mixCopy"' in html  # the card reads presets and copies its mix
