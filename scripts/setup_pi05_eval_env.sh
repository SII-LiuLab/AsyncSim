#!/usr/bin/env bash
# Install the benchmark controller separately from RoboDojo/Isaac and OpenPi.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_PYTHON="${ROBODOJO_PYTHON:-/home/jw/miniconda3/envs/RoboDojo/bin/python}"
RUNNER_VENV="${RUNNER_VENV:-$ROOT/.venv}"

[[ -x "$BASE_PYTHON" ]] || { printf 'Missing Python: %s\n' "$BASE_PYTHON" >&2; exit 1; }
if [[ -e "$RUNNER_VENV" && ! -x "$RUNNER_VENV/bin/python" ]]; then
    printf 'Existing path is not a Python venv: %s\n' "$RUNNER_VENV" >&2
    exit 1
fi

if [[ ! -x "$RUNNER_VENV/bin/python" ]]; then
    "$BASE_PYTHON" -m venv "$RUNNER_VENV"
fi

"$RUNNER_VENV/bin/python" -m pip install --disable-pip-version-check \
    -e "$ROOT/manimux[xpolicylab]" \
    'websockets>=14,<18' 'pytest>=8.3,<10'

PYTHONPATH="$ROOT/manimux:$ROOT" "$RUNNER_VENV/bin/python" -c '
import zarr, zmq
from manimux.cli import load_config
import async_benchmark
print("Pi05 AsyncSim runner ready")
'
