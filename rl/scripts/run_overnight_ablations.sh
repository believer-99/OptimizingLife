#!/usr/bin/env bash
# Detached overnight adaptive controlled ablation pipeline (survives laptop sleep / SSH disconnect).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RL_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$RL_DIR"
exec "$RL_DIR/.venv/bin/python" -u "$SCRIPT_DIR/adaptive_runner.py"
