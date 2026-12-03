#!/usr/bin/env bash
# Laptop-side copy loop; retries across the node's scheduled reboots.
# Usage: bash scripts/run/pull_traces.sh USER@HOST BATCH [--mode fulltrace|isolated] [--once]
set -u
if [[ $# -lt 2 || ! "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_.@-]*$ || ! "$2" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
  echo "Usage: bash scripts/run/pull_traces.sh USER@HOST BATCH [--mode fulltrace|isolated] [--once]" >&2
  exit 2
fi
remote="$1"
batch="$2"
shift 2
mode=fulltrace
once=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) [[ $# -ge 2 ]] || exit 2; mode="$2"; shift 2 ;;
    --once) once=true; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
if [[ "$mode" != fulltrace && "$mode" != isolated ]]; then echo "Invalid mode" >&2; exit 2; fi
interval="${MCC_COPY_INTERVAL_S:-120}"
if [[ ! "$interval" =~ ^[1-9][0-9]*$ ]]; then echo "Invalid copy interval" >&2; exit 2; fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
destination="$repo/data/raw/$mode/$batch"
mkdir -p "$destination"
while true; do
  rsync -az --partial -e 'ssh -o BatchMode=yes -o ConnectTimeout=15' \
    "$remote:~/mccviahat/data/raw/$mode/$batch/" "$destination/"
  code=$?
  if [[ "$once" == true ]]; then exit "$code"; fi
  if [[ "$code" -ne 0 ]]; then echo "Copy unavailable (node may be rebooting); retrying in ${interval}s." >&2; fi
  sleep "$interval"
done
