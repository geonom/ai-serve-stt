"""stt-serve describes its engines (owner, 2026-10-20: the Playground should offer whatever the gateway
can do, open for future models): which engines exist, whether they're set up, and the options each
takes as plain form fields -- every field name is a real STTTranscribeRequest field."""
import pytest

from stt_serve.catalog import engine_catalog
from stt_serve.models import STTTranscribeRequest

FIELD_TYPES = {"bool", "choice", "int", "language", "list"}


def _cat(**ready):
    return engine_catalog(nemotron_ready=ready.get("nemotron", True), moss_ready=ready.get("moss", True),
                          loaded=ready.get("loaded", set()))


def test_both_engines_with_their_options():
    cat = _cat()
    assert [e["id"] for e in cat["engines"]] == ["whisperx", "moss"] and cat["default_engine"] == "whisperx"
    for e in cat["engines"]:
        assert e["label"] and e["description"] and e["available"] is True
        for f in e["fields"]:
            assert f["name"] in STTTranscribeRequest.model_fields, f["name"]
            assert f["type"] in FIELD_TYPES and f["label"]
            for k in (f.get("show_if") or {}):
                assert k in {x["name"] for x in e["fields"]}


def test_whisperx_diarize_backends_say_whether_they_are_set_up():
    wx = next(e for e in _cat(nemotron=False)["engines"] if e["id"] == "whisperx")
    backend = next(f for f in wx["fields"] if f["name"] == "diarize_backend")
    assert {c["value"]: c["available"] for c in backend["choices"]} == {"whisperx": True, "nemotron": False}
    assert backend["show_if"] == {"diarize": True}


def test_moss_not_set_up_is_listed_but_unavailable():
    moss = next(e for e in _cat(moss=False)["engines"] if e["id"] == "moss")
    assert moss["available"] is False and "not set up yet" in moss["description"].lower()
    assert {f["name"] for f in moss["fields"]} >= {"hotwords", "diarize"}


def test_loaded_state():
    cat = _cat(loaded={"moss"})
    assert {e["id"]: e["loaded"] for e in cat["engines"]} == {"whisperx": False, "moss": True}


# mlx-whisper (2026-12-08): Whisper on Apple's GPU through MLX -- much faster on a Mac than WhisperX, which runs there
# on the CPU in int8. Offered and the default only on macOS on Apple Silicon; listed (unavailable) there when setup.sh
# hasn't installed it; never listed elsewhere.
from stt_serve.catalog import default_engine, mlx_platform  # noqa: E402


@pytest.mark.parametrize("system, machine, ok", [
    ("darwin", "arm64", True), ("Darwin", "arm64", True),
    ("darwin", "x86_64", False),          # an Intel Mac, or Python under Rosetta
    ("linux", "aarch64", False), ("linux", "x86_64", False), ("win32", "ARM64", False),
])
def test_mlx_only_on_apple_silicon(system, machine, ok):
    assert mlx_platform(system, machine) is ok


def test_no_mlx_entry_off_apple_silicon():
    cat = engine_catalog(nemotron_ready=True, moss_ready=True, loaded=set(), mlx=None)
    assert "mlx-whisper" not in [e["id"] for e in cat["engines"]] and cat["default_engine"] == "whisperx"
    assert _cat() == cat     # the default: no mlx


def test_mlx_installed_on_a_mac_is_the_default():
    cat = engine_catalog(nemotron_ready=False, moss_ready=False, loaded={"mlx-whisper"}, mlx=True)
    assert [e["id"] for e in cat["engines"]][0] == "mlx-whisper" and cat["default_engine"] == "mlx-whisper"
    mlx = cat["engines"][0]
    assert mlx["available"] is True and mlx["loaded"] is True and "speakers" in mlx["outputs"]
    for f in mlx["fields"]:
        assert f["name"] in STTTranscribeRequest.model_fields, f["name"]
    assert "mlx-whisper" in STTTranscribeRequest.model_fields["engine"].annotation.__args__[0].__args__


def test_mlx_on_a_mac_without_it_is_listed_unavailable():
    cat = engine_catalog(nemotron_ready=False, moss_ready=False, loaded=set(), mlx=False)
    mlx = next(e for e in cat["engines"] if e["id"] == "mlx-whisper")
    assert mlx["available"] is False and "setup.sh" in mlx["description"] and cat["default_engine"] == "whisperx"


def test_default_engine():
    assert default_engine(True) == "mlx-whisper"
    assert default_engine(False) == default_engine(None) == "whisperx"
