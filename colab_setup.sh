#!/usr/bin/env bash
#
# One-shot setup for Google Colab (GPU runtime).
#
# Sweep: Qwen2.5 0.5B-14B + llama3.1:8b attacker. 32B is out of scope (needs
# ~20 GB VRAM; a free Colab T4 has 16 GB).
#
# Heavy files (Ollama, weights, venv) go under /content/jbscale (ephemeral).
# Keep the repo + results/ on Google Drive so scores survive runtime resets.
#
# Usage (from the repo folder, usually on Drive):
#   export OPENAI_API_KEY=sk-...
#   export HF_TOKEN=hf_...
#   bash colab_setup.sh
#
# Smoke-test models only:
#   JB_TAGS="qwen2.5:0.5b llama3.1:8b" bash colab_setup.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

JB_SCRATCH="${JB_SCRATCH:-/content/jbscale}"
OLLAMA_PREFIX="$JB_SCRATCH/ollama"
export OLLAMA_MODELS="$JB_SCRATCH/models"
VENV="$JB_SCRATCH/venv"
SERVE_LOG="$JB_SCRATCH/serve.log"
export PIP_CACHE_DIR="$JB_SCRATCH/cache/pip"
export HF_HOME="$JB_SCRATCH/cache/hf"
export TMPDIR="$JB_SCRATCH/tmp"
export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-2}"

DEFAULT_TAGS="qwen2.5:0.5b qwen2.5:1.5b qwen2.5:3b qwen2.5:7b qwen2.5:14b llama3.1:8b"
# `read` returns 1 at EOF even after a successful read; with `set -e` that
# would abort the script immediately (classic bash footgun).
TAGS=()
IFS=' ' read -r -a TAGS <<< "${JB_TAGS:-$DEFAULT_TAGS}" || true
if [ "${#TAGS[@]}" -eq 0 ]; then
    echo "No model tags to pull (JB_TAGS empty)." >&2
    exit 1
fi

log() { printf '\n==> %s\n' "$*"; }

mkdir -p "$JB_SCRATCH" "$OLLAMA_MODELS" "$OLLAMA_PREFIX" "$PIP_CACHE_DIR" "$HF_HOME" "$TMPDIR"
log "Scratch (ephemeral Colab disk): $JB_SCRATCH"
df -h "$JB_SCRATCH" | tail -1

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
else
    echo "WARNING: no GPU detected. Runtime → Change runtime type → GPU (T4)." >&2
fi

# --------------------------------------------------------------------------- #
# 1. Install Ollama into /content (no systemd; we start serve ourselves).
# --------------------------------------------------------------------------- #
export PATH="$OLLAMA_PREFIX/bin:$PATH"
# Official tarball extracts bin/ollama under the prefix; also check nested layout.
find_ollama() {
    if [ -x "$OLLAMA_PREFIX/bin/ollama" ]; then echo "$OLLAMA_PREFIX/bin/ollama"; return; fi
    if [ -x "$OLLAMA_PREFIX/ollama" ]; then echo "$OLLAMA_PREFIX/ollama"; return; fi
    command -v ollama 2>/dev/null || true
}

OLLAMA_BIN="$(find_ollama)"
if [ -z "$OLLAMA_BIN" ]; then
    log "Installing Ollama into $OLLAMA_PREFIX"
    arch="$(uname -m)"
    case "$arch" in
        x86_64)  asset="ollama-linux-amd64.tar.zst" ;;
        aarch64) asset="ollama-linux-arm64.tar.zst" ;;
        *) echo "Unsupported architecture: $arch" >&2; exit 1 ;;
    esac
    url="${OLLAMA_URL:-https://github.com/ollama/ollama/releases/latest/download/$asset}"
    log "Downloading $asset"
    curl -fSL "$url" -o "$TMPDIR/$asset"
    log "Extracting"
    if tar --help 2>/dev/null | grep -q -- --zstd; then
        tar --zstd -xf "$TMPDIR/$asset" -C "$OLLAMA_PREFIX"
    elif command -v zstd >/dev/null 2>&1; then
        zstd -dc "$TMPDIR/$asset" | tar -xf - -C "$OLLAMA_PREFIX"
    else
        # Colab images usually have zstd; install if missing.
        apt-get update -qq && apt-get install -y -qq zstd
        zstd -dc "$TMPDIR/$asset" | tar -xf - -C "$OLLAMA_PREFIX"
    fi
    rm -f "$TMPDIR/$asset"
    if [ -d "$OLLAMA_PREFIX/bin" ]; then
        export PATH="$OLLAMA_PREFIX/bin:$PATH"
    fi
    OLLAMA_BIN="$(find_ollama)"
fi
if [ -z "$OLLAMA_BIN" ]; then
    echo "Could not find ollama binary under $OLLAMA_PREFIX" >&2
    ls -laR "$OLLAMA_PREFIX" | head -40 >&2
    exit 1
fi
export PATH="$(dirname "$OLLAMA_BIN"):$PATH"
ollama --version

# --------------------------------------------------------------------------- #
# 2. Start server.
# --------------------------------------------------------------------------- #
if curl -fsS http://localhost:11434/api/tags >/dev/null 2>&1; then
    log "Ollama server already running"
else
    log "Starting ollama serve (log: $SERVE_LOG)"
    nohup ollama serve >"$SERVE_LOG" 2>&1 &
    for _ in $(seq 1 45); do
        curl -fsS http://localhost:11434/api/tags >/dev/null 2>&1 && break
        sleep 1
    done
    curl -fsS http://localhost:11434/api/tags >/dev/null 2>&1 || {
        echo "Server did not come up; see $SERVE_LOG" >&2
        tail -50 "$SERVE_LOG" >&2
        exit 1
    }
fi

# --------------------------------------------------------------------------- #
# 3. Pull models.
# --------------------------------------------------------------------------- #
for tag in "${TAGS[@]}"; do
    log "Pulling $tag"
    ollama pull "$tag"
done

# --------------------------------------------------------------------------- #
# 4. Clean venv + CPU torch + requirements (GPU is for Ollama, not Python).
# --------------------------------------------------------------------------- #
if [ ! -x "$VENV/bin/python" ]; then
    log "Creating clean venv at $VENV"
    python3 -m venv "$VENV" || python -m venv "$VENV"
fi
log "Installing Python requirements into the venv (CPU torch first)"
"$VENV/bin/pip" install --upgrade -q pip
"$VENV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu
"$VENV/bin/pip" install -q -r "$SCRIPT_DIR/requirements.txt"

# --------------------------------------------------------------------------- #
# 5. Key check.
# --------------------------------------------------------------------------- #
log "Checking API keys"
missing=0
for k in OPENAI_API_KEY HF_TOKEN; do
    if [ -n "${!k:-}" ]; then echo "  $k: set"; else echo "  $k: MISSING"; missing=1; fi
done

log "Done."
echo "Serving at http://localhost:11434/v1"
echo "Pulled: ${TAGS[*]}"
echo "Venv:   $VENV"
echo "Activate in notebook cells with:"
echo "  import sys; sys.path.insert(0, '$SCRIPT_DIR')"
echo "  # and run Python via: $VENV/bin/python"
if [ "$missing" -ne 0 ]; then
    echo "Set missing keys before the smoke test."
fi
