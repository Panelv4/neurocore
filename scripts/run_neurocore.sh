#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install numpy scipy
fi
export PYTHONPATH="$ROOT"
exec .venv/bin/python -m neurocore.api.server --host "${HOST:-127.0.0.1}" --port "${PORT:-8787}" --data-root "${NEUROCORE_DATA_ROOT:-$ROOT/neurocore_data}"
