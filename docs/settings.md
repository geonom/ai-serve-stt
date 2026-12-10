# Settings and notes

Back to the [README](../README.md).

**Which Whisper:** `STT_WHISPER_MODEL` (a size such as `small`, `medium`, `large-v3`, `large-v3-turbo`, a Hugging
Face repo of a CTranslate2 conversion, or a folder). Without it: `large-v3-turbo` with an NVIDIA GPU (~3 GB, 1.6 GB
download), `medium` without one -- on a CPU or a Mac the large models are too slow, and `small` is too weak for
German. Ten German sentences spoken by one person, nine of them with background noise, counted by content (numbers
by value, names that sound alike and spelling conventions not counted): `large-v3-turbo` misheard nothing,
`large-v3` one (a batch number), `medium` five (e.g. "Mondkuchen" for "Mohnkuchen", a wrong batch number), `small`
eleven.
`large-v3-turbo` was also the fastest of the large ones.

**On an Apple Silicon Mac** the default engine is `mlx-whisper` (Whisper large-v3-turbo on the Mac's GPU through MLX,
`STT_MLX_WHISPER_MODEL`); `setup.sh` installs it only there. **It has not been run on a Mac yet** -- only tested with
stand-ins on Linux. WhisperX stays available (`"engine": "whisperx"`).

**While a model downloads or loads** (the first request can take minutes), `/v1/status` keeps answering with
`ready: false` and `loading: {what, done_mb, total_mb, since_s, message}`; the request itself waits for the model.

A warning "torchcodec is not installed correctly ... libavutil" (macOS with Homebrew's FFmpeg 8) is harmless: stt-serve
never lets pyannote decode files itself, so it is no longer shown.
