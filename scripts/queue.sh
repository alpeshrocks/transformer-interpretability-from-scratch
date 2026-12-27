#!/usr/bin/env bash
# Runs a heavy command through the shared job queue when it exists (one training job
# at a time on a shared machine), otherwise runs it directly.
set -euo pipefail
QUEUE="$(cd "$(dirname "$0")/.." && pwd)/../build-queue/heavy.py"
MINUTES="${QUEUE_MINUTES:-9}"
if [[ -f "$QUEUE" ]]; then
  exec python3 "$QUEUE" --name transformer-interpretability-from-scratch --max-minutes "$MINUTES" -- "$@"
fi
exec "$@"
