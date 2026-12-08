"""A few plain facts for ai-serve-ui's overview: its manifest's status_path points at
/v1/status, which carries them as "facts". The dashboard measures VRAM itself."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping

_NAMES = (("whisperx", "WhisperX"), ("mlx_whisper", "Whisper (MLX)"), ("diarize", "speaker diarization"), ("nemotron", "Nemotron diarization"),
          ("moss", "MOSS-Transcribe"))


def status_facts(status: Mapping[str, Any]) -> List[Dict[str, str]]:
    loaded = [name for key, name in _NAMES if (status.get(key) or {}).get("loaded")]
    facts = [{"label": "Loaded", "value": ", ".join(loaded) if loaded else "no models"}]
    working = [f"{name}: {(status.get(key) or {}).get('status')}" for key, name in _NAMES
               if (status.get(key) or {}).get("loaded") and (status.get(key) or {}).get("status") not in (None, "idle", "ready")]
    if working:
        facts.append({"label": "Working", "value": ", ".join(working)})
    ld = status.get("loading")
    if isinstance(ld, dict):
        got = (f" ({ld['done_mb']:.0f} of {ld['total_mb']:.0f} MB)" if ld.get("done_mb") is not None and ld.get("total_mb")
               else f" ({ld['done_mb']:.0f} MB)" if ld.get("done_mb") else "")
        facts.append({"label": "Loading", "value": f"{ld.get('what')}: {ld.get('message')}{got}"})
    if status.get("live_sessions"):
        facts.append({"label": "Live sessions", "value": str(status["live_sessions"])})
    return facts
