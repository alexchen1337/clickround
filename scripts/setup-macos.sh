#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

if [[ "${OS_NAME}" != "Darwin" ]]; then
  echo "Error: setup-macos.sh is intended for macOS (Darwin); detected ${OS_NAME}." >&2
  exit 1
fi

if [[ "${ARCH_NAME}" != "arm64" ]]; then
  echo "Warning: Apple Silicon (arm64) is recommended for MLX acceleration; detected ${ARCH_NAME}." >&2
fi

if ! xcode-select -p >/dev/null 2>&1 || ! command -v swift >/dev/null 2>&1 || ! command -v clang >/dev/null 2>&1; then
  echo "Error: Xcode Command Line Tools (swift and clang) are required." >&2
  echo "Run: xcode-select --install" >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv is required but could not be found on PATH after installation." >&2
  exit 1
fi

if [[ ! -d "${REPO_ROOT}/.venv" ]]; then
  echo "Creating Python 3.12 virtual environment at .venv..."
  uv venv --python 3.12 "${REPO_ROOT}/.venv"
fi

echo "Installing Clickround with MLX, voice, macOS, and dev extras..."
VIRTUAL_ENV="${REPO_ROOT}/.venv" uv pip install --python "${REPO_ROOT}/.venv/bin/python" -e ".[mlx,voice,macos,dev]"

echo "Building native C11 sparse CCL kernel..."
mkdir -p "${REPO_ROOT}/native/clickround-ccl/build"
clang -O3 -shared -fPIC -std=c11 -Wall -Wextra -Werror \
  "${REPO_ROOT}/native/clickround-ccl/fast_ccl.c" \
  -o "${REPO_ROOT}/native/clickround-ccl/build/libclickround_ccl.dylib" \
  -lm

echo "Building native macOS daemon (clickround-mac)..."
(
  cd "${REPO_ROOT}/native/clickround-mac"
  swift build -c release
)

echo
echo "=== Clickround macOS setup complete ==="
echo
echo "Optional: Convert a Seg2Click checkpoint to 4-bit MLX format (vision tower stays fp16, mask decoder stays fp32):"
echo "  .venv/bin/clickround convert jcwang0602/Seg2Click-Qwen3.5-0.8B --out ~/.cache/clickround/seg2click-0.8b-mlx-4bit --bits 4 --decoder-dtype float32"
echo
echo "Grant macOS TCC permissions in System Settings -> Privacy & Security:"
echo "  1. Screen & System Audio Recording: enable your terminal app (and clickround-mac if prompted)"
echo "  2. Accessibility: enable your terminal app (and clickround-mac) for CGEvent input and AX tree queries"
echo "  3. Microphone: enable your terminal app (and clickround-mac) for live voice streaming"
echo
echo "Running diagnostics:"
"${REPO_ROOT}/.venv/bin/clickround" doctor
