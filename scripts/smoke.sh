#!/usr/bin/env bash
# Usage: scripts/smoke.sh <backend_url> [frontend_url]
set -euo pipefail
B="${1:?backend url}"; F="${2:-}"
curl --fail --silent --show-error --retry 10 --retry-delay 15 --retry-all-errors "$B/health" | grep -q '"status"'
curl --fail --silent --show-error "$B/api/sensors/health" >/dev/null
if [ -n "$F" ]; then curl --fail --silent --show-error --retry 5 --retry-delay 10 --retry-all-errors "$F" >/dev/null; fi
echo "SMOKE OK"
