#!/usr/bin/env bash
# Build stt-serve's venv (WhisperX + pyannote.audio + the API server). WhisperX 3.8 pins torch~=2.8.
#   ./setup.sh [--download]     --download: fetch the default model now, not on the first request (Apple Silicon:
#                               mlx-whisper large-v3-turbo; else WhisperX large-v3-turbo with NVIDIA, medium without)
# PyTorch build by platform: an NVIDIA GPU (nvidia-smi) -> CUDA 12.8; a Mac -> PyPI's (CPU; WhisperX's
# ctranslate2 has no Metal backend); other Linux -> the CPU build (much smaller than the CUDA one).
# On an Apple Silicon Mac also mlx-whisper (Whisper on the Mac's GPU, the default engine there; not yet run on a Mac).
# STT_SERVE_VENV puts the venv elsewhere (e.g. next to uv's cache, so wheels are hardlinked); .venv then links to it.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${STT_SERVE_VENV:-$DIR/.venv}"
UV="${UV:-uv}"
EXTRA=()
APPLE_SILICON=0
if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then APPLE_SILICON=1; EXTRA=("mlx-whisper>=0.4.3,<0.5"); fi
if [ "$(uname -s)" = "Darwin" ]; then
    INDEX=(--index-url https://pypi.org/simple)
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    INDEX=(--index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple)
else
    INDEX=(--index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple)
fi
mkdir -p "$(dirname "$VENV")"
"$UV" venv --allow-existing --python 3.12 "$VENV"
export UV_HTTP_TIMEOUT=600
"$UV" pip install --python "$VENV/bin/python" "${INDEX[@]}" --index-strategy unsafe-best-match \
    "torch==2.8.0" "torchaudio==2.8.0" "torchvision==0.23.0" \
    "whisperx==3.8.6" "pyannote.audio==4.0.4" soundfile pandas numpy \
    fastapi uvicorn httpx pydantic pytest ${EXTRA[@]+"${EXTRA[@]}"}
if [ "$VENV" != "$DIR/.venv" ] && [ ! -e "$DIR/.venv" ]; then ln -s "$VENV" "$DIR/.venv"; fi
# a shell-wide HF_HUB_ENABLE_HF_TRANSFER=1 breaks downloads in this venv (no hf_transfer in it)
unset HF_HUB_ENABLE_HF_TRANSFER
if [ "${1:-}" = "--download" ] && [ "$APPLE_SILICON" = 1 ]; then
    # Apple Silicon: the default engine is mlx-whisper -- its model (STT_MLX_WHISPER_MODEL, default large-v3-turbo, 1.6 GB)
    M="${STT_MLX_WHISPER_MODEL:-mlx-community/whisper-large-v3-turbo}"
    case "$M" in /*|./*) ;; *) HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" "$VENV/bin/python" -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1])" "$M" ;; esac
elif [ "${1:-}" = "--download" ]; then
    # the model STT_WHISPER_MODEL names (default: large-v3-turbo with NVIDIA, else medium, as engine.py picks);
    # a repo id or folder is left to WhisperX's first load; sizes go through faster-whisper's own name -> repo table
    if [ -n "${STT_WHISPER_MODEL:-}" ]; then W="$STT_WHISPER_MODEL"
    elif nvidia-smi -L >/dev/null 2>&1; then W=large-v3-turbo; else W=medium; fi
    case "$W" in */*) ;; *) "$VENV/bin/python" -c "import sys; from faster_whisper.utils import download_model as d; d(sys.argv[1])" "$W" ;; esac
fi
echo "Done. stt-serve venv at $VENV"
