# ai-serve-stt -- speech to text (stt-serve)

Local speech-to-text server: WhisperX transcription with word alignment, speaker diarization (pyannote or Nemotron-3-Diarization), speaker matching across recordings, and live (chunked) sessions.

```bash
./setup.sh && ./run.sh                     # 127.0.0.1:8060
curl -s localhost:8060/v1/transcribe -H 'Content-Type: application/json' \
     -d "{\"audio_base64\": \"$(base64 -w0 clip.wav)\", \"language\": \"de\", \"diarize\": true}"
```

API docs at `/docs`.

## Install in ai-serve

From the dashboard (*Compute & models → Plugins → Transcription (STT) → Install*: you see what its setup will do first), from
the Playground page that needs it, with the setup offer (`./ai-serve setup --offers stt-whisper`), or at the terminal:

```bash
./ai-serve plugin add https://github.com/geonom/ai-serve-stt   # clones into plugins/, runs setup.sh after you confirm
```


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

## Status

- **Linux (NVIDIA):** WhisperX, pyannote, Nemotron, MOSS-Transcribe and live sessions run on the developer's machine;
  WhisperX from a fresh clone through the setup offer, without a Hugging Face token.
- **Mac (Apple Silicon, M5 Pro 24 GB):** WhisperX, first call ~100 s, then ~1 s. mlx-whisper: not run yet.
- **Not tried:** CPU-only Linux.

Nemotron and MOSS-Transcribe need an NVIDIA GPU; pyannote's diarization model is gated: accept its terms on Hugging Face
(pyannote/speaker-diarization-community-1) and set `HF_TOKEN` (with ai-serve: in `ai-serve.local.env`); speaker
matching across recordings (`return_embeddings`/`known_speakers`) uses it too, also with MOSS. MOSS-Transcribe and
Nemotron diarize without a token (NVIDIA only).
