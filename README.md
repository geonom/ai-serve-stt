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


**Status:** runs on the developer's Linux machine with NVIDIA (WhisperX, pyannote, Nemotron, MOSS-Transcribe, live
sessions). WhisperX also ran on an Apple Silicon Mac (first call ~100 s, then ~1 s). Not tried: CPU-only Linux. Nemotron and MOSS-Transcribe need
an NVIDIA GPU; pyannote's diarization model is gated: accept its terms on Hugging Face
(pyannote/speaker-diarization-community-1) and set `HF_TOKEN` (with ai-serve: in `ai-serve.local.env`); speaker
matching across recordings (`return_embeddings`/`known_speakers`) uses it too, also with MOSS. MOSS-Transcribe and
Nemotron diarize without a token (NVIDIA only).
