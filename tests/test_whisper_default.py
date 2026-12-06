"""The Whisper size stt-serve takes without STT_WHISPER_MODEL: large-v3-turbo with an NVIDIA GPU, medium without."""
from stt_serve import engine
from stt_serve.coordination import whisper_need_mb


def test_turbo_with_nvidia_medium_without():
    assert engine.default_whisper_model(True) == "large-v3-turbo"
    assert engine.default_whisper_model(False) == "medium"


def test_turbo_is_reserved_as_turbo_not_as_large():
    assert whisper_need_mb("large-v3-turbo") == 3000
