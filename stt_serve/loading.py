"""What stt-serve is loading right now, for the status answer's `loading` (ai-serve docs/contracts/plugins.md, added
2026-12-08 after the owner's Mac test: the first transcription downloaded WhisperX medium, 1.5 GB, and stt-serve
answered nothing meanwhile -- the gateway reported it "not reachable"). Models now load off the request loop; this
board says what is loading, since when, and how far a download got.

Download progress is measured, not reported: faster_whisper (and mlx_whisper) download through huggingface_hub with
the progress bar switched off, so the bytes appearing in the HF cache folder of the repo are counted, against the
repo's total size from the Hugging Face API when that answers (else null). Tests: tests/test_loading.py."""
from __future__ import annotations

import fnmatch
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

MB = 1024 * 1024

# faster_whisper's size -> repo table (faster_whisper.utils._MODELS), used when faster_whisper isn't importable
_FW_FALLBACK = {
    "tiny": "Systran/faster-whisper-tiny", "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small", "medium": "Systran/faster-whisper-medium",
    "large-v1": "Systran/faster-whisper-large-v1", "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3", "large": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}
# what faster_whisper.utils.download_model fetches of a repo
FW_PATTERNS = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]


def prefer_measurable_downloads(env=os.environ) -> None:
    """huggingface_hub's Xet transfer (hf_xet) writes a file only when it is complete, so the cache can't show
    progress; plain HTTP writes it as it arrives. Measured 2026-12-08 (faster-whisper-base, 145 MB): Xet ~15 s with
    the .incomplete file at 0 bytes throughout, HTTP 8.6 s growing in ~10 MB steps. So Xet is off unless the
    environment says otherwise (HF_HUB_DISABLE_XET=0). Must run before huggingface_hub is imported."""
    env.setdefault("HF_HUB_DISABLE_XET", "1")


def hub_cache_dir(env: Mapping[str, str] = os.environ) -> str:
    """Where huggingface_hub keeps its downloads: HF_HUB_CACHE, else HF_HOME/hub, else <XDG cache or ~/.cache>/huggingface/hub."""
    if env.get("HF_HUB_CACHE"):
        return env["HF_HUB_CACHE"]
    if env.get("HF_HOME"):
        return os.path.join(env["HF_HOME"], "hub")
    base = env.get("XDG_CACHE_HOME") or os.path.join(env.get("HOME") or os.path.expanduser("~"), ".cache")
    return os.path.join(base, "huggingface", "hub")


def repo_cache_dir(cache: str, repo: str) -> str:
    return os.path.join(cache, "models--" + repo.replace("/", "--"))


def faster_whisper_repo(name: str) -> Optional[str]:
    """The Hugging Face repo faster_whisper downloads for a model name; None for a local folder or an unknown size."""
    if os.path.isdir(name):
        return None
    if "/" in name:
        return name
    try:
        from faster_whisper.utils import _MODELS as table
    except Exception:
        table = _FW_FALLBACK
    return table.get(name)


def dir_bytes(path: str) -> int:
    """Bytes of the real files below path (symlinks -- the cache's snapshot links -- not counted; partial downloads
    `*.incomplete` counted). 0 when it doesn't exist yet."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            p = os.path.join(root, f)
            try:
                if not os.path.islink(p):
                    total += os.path.getsize(p)
            except OSError:
                pass   # a download renamed it meanwhile
    return total


def total_bytes(files: Iterable[Tuple[str, Optional[int]]], patterns: Optional[List[str]] = None) -> Optional[int]:
    """Sum of the files' sizes (only those matching patterns, when given); None when a size is unknown or nothing matched."""
    sizes = [size for name, size in files if patterns is None or any(fnmatch.fnmatch(name, p) for p in patterns)]
    if not sizes or any(s is None for s in sizes):
        return None
    return int(sum(sizes))


def repo_total_bytes(repo: str, patterns: Optional[List[str]] = None, timeout: float = 10.0) -> Optional[int]:
    """The repo's download size from the Hugging Face API; None offline or on any error (the progress then has no total)."""
    if os.environ.get("HF_HUB_OFFLINE") not in (None, "", "0"):
        return None
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, files_metadata=True, timeout=timeout)
        return total_bytes([(s.rfilename, getattr(s, "size", None)) for s in (info.siblings or [])], patterns)
    except Exception:
        return None


class LoadBoard:
    """The loads running right now (thread-safe; loads run in worker threads, the status reads from the event loop)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, measure: Callable[[str], int] = dir_bytes):
        self._clock, self._measure = clock, measure
        self._items: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def start(self, key: str, what: str, *, cache_dir: Optional[str] = None, total_bytes: Optional[int] = None,
              message: str = "") -> None:
        with self._lock:
            self._items[key] = {"what": what, "cache_dir": cache_dir, "total_bytes": total_bytes,
                                "message": message, "since": self._clock()}

    def update(self, key: str, **fields: Any) -> None:
        with self._lock:
            if key in self._items:
                self._items[key].update(fields)

    def finish(self, key: str) -> None:
        with self._lock:
            self._items.pop(key, None)

    def active(self) -> bool:
        with self._lock:
            return bool(self._items)

    @contextmanager
    def tracking(self, key: str, what: str, **kw: Any):
        self.start(key, what, **kw)
        try:
            yield self
        finally:
            self.finish(key)

    def view(self) -> Optional[Dict[str, Any]]:
        """The oldest running load as the contract's `loading` object, or None."""
        with self._lock:
            if not self._items:
                return None
            item = dict(min(self._items.values(), key=lambda i: i["since"]))
        total = item["total_bytes"]
        done = None
        if item["cache_dir"]:
            done_b = self._measure(item["cache_dir"])
            done = round((min(done_b, total) if total else done_b) / MB, 1)
        return {"what": item["what"], "done_mb": done, "total_mb": round(total / MB, 1) if total else None,
                "since_s": round(max(0.0, self._clock() - item["since"]), 1), "message": item["message"]}


BOARD = LoadBoard()
