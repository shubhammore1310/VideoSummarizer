#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

find_python() {
    local candidate
    for candidate in python3.11 python3.12 python3.13 python3; do
        if command -v "$candidate" >/dev/null 2>&1; then
            if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
                echo "$candidate"
                return 0
            fi
        fi
    done
    return 1
}

PYTHON_BIN="${PYTHON_BIN:-$(find_python || true)}"

if [[ -z "$PYTHON_BIN" ]]; then
    echo "Error: Python 3.11 or newer is required." >&2
    exit 1
fi

echo "Using $("$PYTHON_BIN" --version) at $(command -v "$PYTHON_BIN")"

venv_ok() {
    [[ -x venv/bin/python ]] \
        && venv/bin/python -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1 \
        && venv/bin/python -m pip --version >/dev/null 2>&1
}

if ! venv_ok; then
    echo "Creating fresh virtual environment..."
    rm -rf venv
    "$PYTHON_BIN" -m venv venv
fi

source venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
python -m pip install --upgrade --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install --upgrade -r requirements.txt

if ! command -v deno >/dev/null 2>&1 && [[ ! -x "$HOME/.deno/bin/deno" ]]; then
    echo "Installing Deno for yt-dlp YouTube extraction..."
    curl -fsSL https://deno.land/install.sh | DENO_INSTALL="$HOME/.deno" sh -s -- -y || true
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
    if command -v apt-get >/dev/null 2>&1 && command -v sudo >/dev/null 2>&1; then
        echo "Installing ffmpeg..."
        sudo apt-get update
        sudo apt-get install -y ffmpeg
    else
        echo "Warning: ffmpeg is not installed. Install it before running the app." >&2
    fi
fi

python - <<'PY'
import faster_whisper
import ollama
import yt_dlp
import certifi
import ffmpeg
import dotenv
import rich
import tqdm
import browser_cookie3
import torch
import transformers

print("All Python dependencies are available.")
PY

echo
echo "Setup complete."
echo "Activate with: source venv/bin/activate"
echo "Run with:     python app/main.py <url>"
