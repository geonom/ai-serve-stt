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
German. In a test with eight German
clips (synthetic speech) `medium` dropped most of one sentence and heard "Zitrone-Mohn" as "Zitronen"; `large-v3`
and `large-v3-turbo` got the word, `large-v3` made the fewest mistakes overall, `large-v3-turbo` was the fastest.

## Status

- **Linux (NVIDIA):** WhisperX, pyannote, Nemotron, MOSS-Transcribe and live sessions run on the developer's machine;
  WhisperX from a fresh clone through the setup offer, without a Hugging Face token.
- **Mac (Apple Silicon, M5 Pro 24 GB):** WhisperX, first call ~100 s, then ~1 s.
- **Not tried:** CPU-only Linux.

Nemotron and MOSS-Transcribe need an NVIDIA GPU; pyannote's diarization model is gated: accept its terms on Hugging Face
(pyannote/speaker-diarization-community-1) and set `HF_TOKEN` (with ai-serve: in `ai-serve.local.env`); speaker
matching across recordings (`return_embeddings`/`known_speakers`) uses it too, also with MOSS. MOSS-Transcribe and
Nemotron diarize without a token (NVIDIA only).
