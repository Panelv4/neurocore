#!/usr/bin/env bash
set -euo pipefail

# Run NSC desktop app (local web UI)
# Usage: ./scripts/run_desktop.sh [--host 127.0.0.1] [--port 8765] [--data-root ./nsc_data]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ -d ".venv" ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
exec python -m nsc "$@"
