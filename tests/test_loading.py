"""What is loading right now, for the status answer (owner's Mac test 2026-12-08: the first transcription downloaded
WhisperX medium, 1.5 GB, and meanwhile stt-serve answered nothing, not even its status -- the gateway said "not
reachable", the Playground an error). Rules:
- a load is shown as `loading` {what, done_mb, total_mb, since_s, message} while it runs, and gone afterwards;
- a Hugging Face download's progress is the bytes appearing in the HF cache (faster_whisper hides its progress bar),
  against the repo's total when known, else null;
- the cache is where HF_HUB_CACHE says, else HF_HOME/hub, else ~/.cache/huggingface/hub."""
import os

import pytest

from stt_serve import loading


def test_hub_cache_dir_follows_the_environment(tmp_path):
    assert loading.hub_cache_dir({"HF_HUB_CACHE": "/x/hub"}) == "/x/hub"
    assert loading.hub_cache_dir({"HF_HOME": "/y"}) == os.path.join("/y", "hub")
    assert loading.hub_cache_dir({"HF_HUB_CACHE": "/x/hub", "HF_HOME": "/y"}) == "/x/hub"
    assert loading.hub_cache_dir({"HOME": "/home/z"}) == os.path.join("/home/z", ".cache", "huggingface", "hub")
    assert loading.hub_cache_dir({"XDG_CACHE_HOME": "/c", "HOME": "/home/z"}) == os.path.join("/c", "huggingface", "hub")


def test_repo_cache_dir():
    assert loading.repo_cache_dir("/hub", "Systran/faster-whisper-medium") == "/hub/models--Systran--faster-whisper-medium"


def test_faster_whisper_repo():
    assert loading.faster_whisper_repo("medium") == "Systran/faster-whisper-medium"
    assert loading.faster_whisper_repo("large-v3-turbo") == "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
    assert loading.faster_whisper_repo("someone/my-ct2-whisper") == "someone/my-ct2-whisper"
    assert loading.faster_whisper_repo("no-such-size") is None


def test_faster_whisper_repo_of_a_folder_is_none(tmp_path):
    assert loading.faster_whisper_repo(str(tmp_path)) is None


def test_dir_bytes_counts_blobs_and_partial_downloads_once(tmp_path):
    repo = tmp_path / "models--a--b"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "abc").write_bytes(b"x" * 1000)
    (repo / "blobs" / "def.incomplete").write_bytes(b"x" * 500)
    (repo / "snapshots" / "rev").mkdir(parents=True)
    os.symlink(repo / "blobs" / "abc", repo / "snapshots" / "rev" / "model.bin")   # the same file again: not counted
    assert loading.dir_bytes(str(repo)) == 1500
    assert loading.dir_bytes(str(tmp_path / "missing")) == 0


def test_total_bytes_from_file_list_respects_patterns():
    files = [("model.bin", 1_000_000), ("config.json", 2_000), ("README.md", 5_000), ("vocabulary.txt", 300)]
    assert loading.total_bytes(files) == 1_007_300
    assert loading.total_bytes(files, ["model.bin", "config.json", "vocabulary.*"]) == 1_002_300
    assert loading.total_bytes([("x", None)]) is None
    assert loading.total_bytes([]) is None


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_board_shows_a_load_while_it_runs_and_forgets_it_afterwards(tmp_path):
    clock = Clock()
    board = loading.LoadBoard(clock=clock)
    assert board.view() is None and not board.active()
    repo = tmp_path / "models--a--b"
    board.start("whisperx", "WhisperX medium", cache_dir=str(repo), total_bytes=3 * 1024 * 1024,
                message="Downloading Systran/faster-whisper-medium")
    assert board.active()
    v = board.view()
    assert v == {"what": "WhisperX medium", "done_mb": 0.0, "total_mb": 3.0, "since_s": 0.0,
                 "message": "Downloading Systran/faster-whisper-medium"}
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "x.incomplete").write_bytes(b"x" * (1024 * 1024))
    clock.t = 107.5
    v = board.view()
    assert v["done_mb"] == 1.0 and v["since_s"] == 7.5
    board.update("whisperx", message="Loading into memory (cpu, int8)")
    assert board.view()["message"] == "Loading into memory (cpu, int8)"
    board.finish("whisperx")
    assert board.view() is None and not board.active()


def test_board_without_a_cache_or_total_says_null(tmp_path):
    board = loading.LoadBoard(clock=Clock())
    board.start("x", "Something", message="Loading")
    v = board.view()
    assert v["done_mb"] is None and v["total_mb"] is None


def test_done_never_exceeds_the_total(tmp_path):
    board = loading.LoadBoard(clock=Clock())
    repo = tmp_path / "r"
    repo.mkdir()
    (repo / "big").write_bytes(b"x" * (2 * 1024 * 1024))
    board.start("x", "X", cache_dir=str(repo), total_bytes=1024 * 1024)
    assert board.view()["done_mb"] == 1.0


def test_tracking_context_finishes_even_on_failure():
    board = loading.LoadBoard(clock=Clock())
    with pytest.raises(RuntimeError):
        with board.tracking("x", "X"):
            assert board.active()
            raise RuntimeError("boom")
    assert not board.active()


def test_the_oldest_running_load_is_shown_first():
    clock = Clock()
    board = loading.LoadBoard(clock=clock)
    board.start("a", "First")
    clock.t = 101
    board.start("b", "Second")
    assert board.view()["what"] == "First"
    board.finish("a")
    assert board.view()["what"] == "Second"


def test_downloads_avoid_xet_unless_asked():
    env = {}
    loading.prefer_measurable_downloads(env)
    assert env == {"HF_HUB_DISABLE_XET": "1"}
    env = {"HF_HUB_DISABLE_XET": "0"}
    loading.prefer_measurable_downloads(env)
    assert env == {"HF_HUB_DISABLE_XET": "0"}
