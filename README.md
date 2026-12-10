# ai-serve-stt -- speech to text (stt-serve)

Speech-to-text for [ai-serve](https://github.com/geonom/ai-serve): a recording becomes a transcript with each word's
time; speakers can be told apart and recognised again in later recordings (pyannote needs a free Hugging Face token,
Nemotron and MOSS-Transcribe an NVIDIA card), and live sessions transcribe in chunks while someone is talking.
ai-serve reaches it through `/v1/audio/transcriptions` (also as subtitles, `srt` / `vtt`); the engines are WhisperX,
pyannote or Nemotron for the speakers, and MOSS-Transcribe.

**Which Whisper size?** Ten German sentences spoken by one person, nine of them with background noise, counted by
content (numbers by value; names that sound alike and spelling conventions not counted): `large-v3-turbo` (the default with an NVIDIA card) misheard nothing, `large-v3` one, `medium` five (e.g.
"Mondkuchen" for "Mohnkuchen"), `small` eleven. Choosing a size and other settings: [docs/settings.md](docs/settings.md).

## Install in ai-serve

From the dashboard (*Apps & Services → Plugins → Transcription (STT) → Install*: you see what its setup will do first), from
the Playground page that needs it, with the setup offer (`./ai-serve setup --offers stt-whisper`), or at the terminal:

```bash
./ai-serve plugin add https://github.com/geonom/ai-serve-stt   # clones into plugins/, runs setup.sh after you confirm
```

## Status

- **Linux (NVIDIA):** WhisperX, pyannote, Nemotron, MOSS-Transcribe and live sessions run on the developer's machine;
  WhisperX from a fresh clone through the setup offer, without a Hugging Face token.
- **Mac (Apple Silicon, M5 Pro 24 GB):** WhisperX, first call ~100 s, then ~1 s. mlx-whisper: not run yet.
- **Not tried:** CPU-only Linux.

Nemotron and MOSS-Transcribe need an NVIDIA GPU; pyannote's diarization model is gated: accept its terms on Hugging Face
(pyannote/speaker-diarization-community-1) and set `HF_TOKEN` (with ai-serve: in `ai-serve.local.env`); speaker
matching across recordings (`return_embeddings`/`known_speakers`) uses it too, also with MOSS. MOSS-Transcribe and
Nemotron diarize without a token (NVIDIA only).

## Without ai-serve

stt-serve is also a server of its own (API docs at `/docs`):

```bash
./setup.sh && ./run.sh                     # 127.0.0.1:8060
curl -s localhost:8060/v1/transcribe -H 'Content-Type: application/json' \
     -d "{\"audio_base64\": \"$(base64 -w0 clip.wav)\", \"language\": \"de\", \"diarize\": true}"
```
