"""Models load off the request loop, so stt-serve keeps answering while a model downloads or loads (owner's Mac test
2026-12-08: the first transcription downloaded WhisperX medium, 1.5 GB; meanwhile stt-serve answered no request, not
even its status, so the gateway called it "not reachable" and the Playground showed an error though it was working).
Rules:
- /v1/status, /health and /v1/engines answer during a load; the status carries `loading` {what, done_mb, total_mb,
  since_s, message} and `ready: false`, with done_mb growing as bytes arrive in the HF cache;
- afterwards `loading` is gone and `ready` is true;
- a request that needs the loading model waits for it; concurrent requests for one model start one load.
The download and the load are faked (slow, controlled by the test); no model, no GPU."""
import importlib.util
import pathlib
import threading
import time

import pytest
from fastapi.testclient import TestClient

from stt_serve import app as app_module
from stt_serve import engine, loading

MB = 1024 * 1024
needs_whisperx = pytest.mark.skipif(importlib.util.find_spec("whisperx") is None or importlib.util.find_spec("torch") is None,
                                    reason="needs whisperx + torch (stt-serve's setup.sh)")


class FakeWhisper:
    def transcribe(self, audio, batch_size, language, task):
        return {"segments": [{"start": 0.0, "end": 1.0, "text": " hallo"}], "language": language or "de"}


def wait_for(cond, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def slow(monkeypatch, tmp_path):
    """A WhisperX 'medium' whose download writes 1 MB into the HF cache and then waits for the test's go."""
    hub = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    blobs = hub / "models--Systran--faster-whisper-medium" / "blobs"
    ctl = {"downloads": 0, "loads": 0, "go": threading.Event(), "downloading": threading.Event(), "file": blobs / "m.incomplete"}

    def download(name):
        ctl["downloads"] += 1
        blobs.mkdir(parents=True, exist_ok=True)
        ctl["file"].write_bytes(b"x" * MB)
        ctl["downloading"].set()
        assert ctl["go"].wait(15)

    def load(name, device, device_index, compute_type):
        ctl["loads"] += 1
        return FakeWhisper()

    monkeypatch.setattr(engine, "WHISPER_MODEL", "medium")
    monkeypatch.setattr(engine, "_whisper_download", download)
    monkeypatch.setattr(engine, "_load_model", load)
    monkeypatch.setattr(engine, "_gpu_possible", lambda: False)
    monkeypatch.setattr(engine, "release_sync", lambda rid: None)
    monkeypatch.setattr(engine, "_release_cuda_memory", lambda: None)
    monkeypatch.setattr(loading, "repo_total_bytes", lambda repo, patterns=None, timeout=10.0: 4 * MB)
    monkeypatch.setattr(engine.state, "whisperx_model", None)
    monkeypatch.setattr(engine.state, "whisperx_device", None)
    monkeypatch.setattr(engine.state, "whisperx_status", "idle")
    monkeypatch.setattr(engine.state, "whisperx_reservation", None)
    yield ctl
    ctl["go"].set()
    engine.state.live_stt_sessions.clear()
    engine._unload_whisperx()


def _status_during(client, ctl, posts):
    """Start the posts in threads, wait until the download runs, return the threads and their results."""
    results = []

    def post(path, body):
        results.append(client.post(path, json=body))
    threads = [threading.Thread(target=post, args=p) for p in posts]
    for t in threads:
        t.start()
    assert ctl["downloading"].wait(10), "the load never started"
    return threads, results


def test_status_answers_during_a_load_with_progress_and_forgets_it_afterwards(slow):
    ctl = slow
    with TestClient(app_module.create_app()) as c:
        threads, results = _status_during(c, ctl, [("/v1/live/start", {})])
        t0 = time.time()
        s = c.get("/v1/status").json()
        assert time.time() - t0 < 2, "status waited for the load"
        assert s["ready"] is False and s["busy"] is True
        ld = s["loading"]
        assert "medium" in ld["what"] and ld["total_mb"] == 4.0 and ld["done_mb"] == 1.0
        assert ld["since_s"] >= 0 and ld["message"]
        assert c.get("/health").status_code == 200 and c.get("/v1/engines").status_code == 200
        with open(ctl["file"], "ab") as f:          # the download goes on
            f.write(b"x" * MB)
        assert c.get("/v1/status").json()["loading"]["done_mb"] == 2.0
        assert any("Loading" == f["label"] for f in c.get("/v1/status").json()["facts"])
        ctl["go"].set()
        for t in threads:
            t.join(10)
        assert results[0].status_code == 200, results[0].text     # the request waited for the model
        s = c.get("/v1/status").json()
        assert "loading" not in s and s["ready"] is True and s["whisperx"]["loaded"] is True


def test_concurrent_requests_start_one_load(slow):
    ctl = slow
    with TestClient(app_module.create_app()) as c:
        threads, results = _status_during(c, ctl, [("/v1/live/start", {}), ("/v1/live/start", {})])
        time.sleep(0.3)                     # give the second request time to (wrongly) start its own load
        ctl["go"].set()
        for t in threads:
            t.join(10)
        assert [r.status_code for r in results] == [200, 200]
        assert ctl["downloads"] == 1 and ctl["loads"] == 1


@needs_whisperx
def test_a_transcription_waits_for_the_loading_model(slow):
    from tests.test_app import wav_b64
    ctl = slow
    with TestClient(app_module.create_app()) as c:
        threads, results = _status_during(c, ctl, [("/v1/transcribe", {"audio_base64": wav_b64(1.0), "language": "de"}),
                                                   ("/v1/transcribe", {"audio_base64": wav_b64(1.0), "language": "de"})])
        assert c.get("/v1/status").json()["loading"]["done_mb"] == 1.0
        ctl["go"].set()
        for t in threads:
            t.join(15)
        assert [r.status_code for r in results] == [200, 200] and results[0].json()["transcript"] == "hallo"
        assert ctl["loads"] == 1


def test_a_failed_load_leaves_no_loading_behind(slow, monkeypatch):
    ctl = slow

    def broken(name, device, device_index, compute_type):
        raise RuntimeError("disk full")
    monkeypatch.setattr(engine, "_load_model", broken)
    ctl["go"].set()
    with TestClient(app_module.create_app()) as c:
        r = c.post("/v1/live/start", json={})
        assert r.status_code == 500 and "disk full" in r.text
        s = c.get("/v1/status").json()
        assert "loading" not in s and s["ready"] is True


def _core():
    here = pathlib.Path(__file__).resolve().parent.parent
    import os
    for cand in (os.environ.get("AI_SERVE_CORE"), here.parent / "ai-serve-ui", here.parent / "ai-serve"):
        if cand and (pathlib.Path(cand) / "backend" / "plugins" / "contracts.py").is_file():
            return pathlib.Path(cand)
    return None


@pytest.mark.skipif(_core() is None, reason="no ai-serve checkout (AI_SERVE_CORE) to take the rules from")
def test_the_gateway_reads_the_loading_answer(slow):
    import sys
    spec = importlib.util.spec_from_file_location("ai_serve_plugin_contracts_bg", _core() / "backend" / "plugins" / "contracts.py")
    C = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = C
    spec.loader.exec_module(C)
    if "loading" not in C.normalize_status({}):
        pytest.skip("this ai-serve checkout predates the status field `loading`")
    ctl = slow
    with TestClient(app_module.create_app()) as c:
        threads, _ = _status_during(c, ctl, [("/v1/live/start", {})])
        raw = c.get("/v1/status").json()
        st = C.normalize_status(raw)
        assert st["ready"] is False and st["busy"] is True
        assert st["loading"] == {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in raw["loading"].items()}
        ctl["go"].set()
        for t in threads:
            t.join(10)
        assert C.normalize_status(c.get("/v1/status").json())["loading"] is None
