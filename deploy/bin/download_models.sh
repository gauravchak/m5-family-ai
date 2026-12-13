#!/usr/bin/env bash
set -euo pipefail

# Download verified core models for M5 Family AI and prepare Splash tokenizer cache.
MODELS_DIR="${OMLX_MODELS_DIR:-${HOME}/.omlx/models}"
mkdir -p "$MODELS_DIR"

if ! command -v hf >/dev/null 2>&1; then
  echo "ERROR: 'hf' CLI not found. Install via: uv tool install huggingface-hub" >&2
  exit 1
fi

echo "==> Downloading Qwen4-35B-A3B-oQ4e-mtp (primary coder/reasoning, SSD N-gram offload)"
hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --local-dir "${MODELS_DIR}/qwen4-35b-a3b-oq4e"

echo "==> Downloading RadixArk/Qwen4-35B-A3B-Dflash2 (Splash DFlash2 draft model)"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "${MODELS_DIR}/qwen4-35b-a3b-dflash2"

echo "==> Downloading Gemma-4-26B-A4B-it-4bit (multimodal vision/homework tutor)"
hf download mlx-community/gemma-4-26b-a4b-it-4bit --local-dir "${MODELS_DIR}/gemma-4-26b-a4b-it-4bit"

echo "==> Downloading Qwen3-Embedding-4B-4bit (local RAG & Personal-Brain embeddings)"
hf download mlx-community/Qwen3-Embedding-4B-4bit-DWQ --local-dir "${MODELS_DIR}/qwen3-embedding-4b-4bit"

cat <<'EOF'

Downloads complete.
Important Splash compatibility notes:
  - Qwen4-oQ4e requires "trust_remote_code": true in oMLX model settings.
  - If Splash reports missing `tokenizer.json` / `tokenizer-compat/` on first load,
    follow the exact Splash error message (or copy prebuilt `tokenizer-compat/` into
    ~/.omlx/models/qwen4-35b-a3b-oq4e/) before loading.
  - Validate with `splash doctor` or load `qwen4-35b-a3b-oq4e` once via oMLX before starting family clients.
EOF
