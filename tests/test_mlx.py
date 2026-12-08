"""Engine "mlx-whisper" (2026-12-08): Whisper on an Apple Silicon Mac's GPU through MLX -- there WhisperX runs on the
CPU in int8 (ctranslate2 has no Metal backend). NOT YET RUN ON A MAC: these tests fake mlx_whisper on Linux.
Rules:
- offered (catalog) and the default only on macOS arm64 with mlx-whisper installed; elsewhere asking for it is a 400;
- it loads in the background like WhisperX: the status answers with `loading` meanwhile, concurrent requests start
  one load; its result feeds the same path as WhisperX's (plain transcript, segments);
- release / unload_all free it."""
import importlib.util
import platform
import threading

import pytest
from fastapi.testclient import TestClient

from stt_serve import app as app_module
from stt_serve import engine, loading

needs_whisperx = pytest.mark.skipif(importlib.util.find_spec("whisperx") is None or importlib.util.find_spec("torch") is None,
                                    reason="needs whisperx + torch (stt-serve's setup.sh)")


@pytest.mark.skipif(platform.system() == "Darwin" and platform.machine() == "arm64",
                    reason="on an Apple Silicon Mac it is offered (GitHub's macOS runner is one)")
def test_not_offered_on_this_linux_machine():
    assert engine.mlx_state() is None and engine.default_engine() == "whisperx"
    with TestClient(app_module.create_app()) as c:
        cat = c.get("/v1/engines").json()
        assert "mlx-whisper" not in [e["id"] for e in cat["engines"]] and cat["default_engine"] == "whisperx"
        assert "mlx_whisper" not in c.get("/v1/status").json()
        r = c.post("/v1/transcribe", json={"audio_base64": "AAAA", "engine": "mlx-whisper"})
        assert r.status_code == 400 and "Apple Silicon" in r.text


@pytest.fixture
def mac(monkeypatch, tmp_path):
    """A pretend Apple Silicon Mac with mlx-whisper: the load waits for the test's go."""
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    ctl = {"loads": 0, "runs": [], "go": threading.Event(), "loading": threading.Event()}

    def load(repo):
        ctl["loads"] += 1
        ctl["loading"].set()
        assert ctl["go"].wait(15)

    def run(audio, language, repo):
        ctl["runs"].append((len(audio), language, repo, threading.current_thread().name))
        return {"text": " hallo mac", "language": language or "de",
                "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": " hallo mac", "tokens": [1, 2]}]}

    monkeypatch.setattr(engine, "mlx_state", lambda: True)
    monkeypatch.setattr(engine, "_mlx_load", load)
    monkeypatch.setattr(engine, "_mlx_run", run)
    monkeypatch.setattr(loading, "repo_total_bytes", lambda repo, patterns=None, timeout=10.0: 1600 * 1024 * 1024)
    monkeypatch.setattr(engine.state, "mlx_model", None)
    monkeypatch.setattr(engine.state, "mlx_status", "idle")
    yield ctl
    ctl["go"].set()
    engine._unload_mlx()


def test_on_a_mac_it_is_offered_and_the_default(mac):
    with TestClient(app_module.create_app()) as c:
        cat = c.get("/v1/engines").json()
        assert cat["default_engine"] == "mlx-whisper"
        assert next(e for e in cat["engines"] if e["id"] == "mlx-whisper")["available"] is True
        assert c.get("/v1/status").json()["mlx_whisper"] == {"loaded": False, "status": "idle"}


def test_loads_in_the_background_once(mac):
    ctl = mac
    with TestClient(app_module.create_app()) as c:
        threads = [threading.Thread(target=engine._ensure_mlx_loaded) for _ in range(2)]
        for t in threads:
            t.start()
        assert ctl["loading"].wait(10)
        s = c.get("/v1/status").json()
        assert s["ready"] is False and s["busy"] is True
        assert s["loading"]["what"] == "Whisper (MLX) whisper-large-v3-turbo" and s["loading"]["total_mb"] == 1600.0
        assert s["loading"]["done_mb"] == 0.0 and "mlx-community/whisper-large-v3-turbo" in s["loading"]["message"]
        ctl["go"].set()
        for t in threads:
            t.join(10)
        s = c.get("/v1/status").json()
        assert ctl["loads"] == 1 and "loading" not in s and s["mlx_whisper"]["loaded"] is True
        assert [w["id"] for w in s["workers"]] == ["stt-serve"]
        assert c.post("/v1/release", json={"worker": "stt-serve"}).json()["released"] == ["stt-serve"]
        assert engine.state.mlx_model is None


@needs_whisperx
def test_a_request_without_engine_uses_mlx_on_a_mac(mac):
    from tests.test_app import wav_b64
    ctl = mac
    ctl["go"].set()
    with TestClient(app_module.create_app()) as c:
        r = c.post("/v1/transcribe", json={"audio_base64": wav_b64(1.0), "language": "de"})
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["transcript"] == "hallo mac" and d["segments"] == [{"start": 0.0, "end": 1.0, "text": "hallo mac"}]
        n, language, repo, thread = ctl["runs"][0]
        assert language == "de" and repo == "mlx-community/whisper-large-v3-turbo" and thread.startswith("whisper-mlx")
        assert c.post("/v1/unload_all").json()["unloaded"] == ["mlx-whisper"]
