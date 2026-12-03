#!/usr/bin/env bash
# Boot entry point. The plan path is always explicit; logs stay beside the data.
set -euo pipefail
if [[ $# -ne 2 || "$1" != --plan ]]; then
  echo "Usage: bash scripts/run/auto_queue.sh --plan /absolute/path/queue_plan.json" >&2
  exit 2
fi
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec >>"${2%.json}.log" 2>&1
exec python3 -u "$script_dir/auto_queue.py" --plan "$2"
