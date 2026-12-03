#!/usr/bin/env bash
# Detached overnight adaptive controlled ablation pipeline (survives laptop sleep / SSH disconnect).
set -euo pipefail
cd /home/ashutosh/code/OptimizingLife/rl
exec /home/ashutosh/code/OptimizingLife/rl/.venv/bin/python -u -m mtp_rl.adaptive_runner
