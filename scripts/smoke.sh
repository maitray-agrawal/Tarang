#!/usr/bin/env bash
# End-to-end live deployment smoke check for Render backend + Vercel frontend.
# Usage: scripts/smoke.sh <backend_url> [frontend_url]
set -euo pipefail

B="${1:?backend url (e.g. https://tarang-api.onrender.com)}"
B="${B%/}"
F="${2:-}"
F="${F%/}"

echo "==> Checking Render backend health & read endpoints: $B"
curl --fail --silent --show-error --retry 10 --retry-delay 15 --retry-all-errors "$B/health" | grep -q '"status"'
curl --fail --silent --show-error "$B/api/machines" >/dev/null
curl --fail --silent --show-error "$B/api/runs" | grep -q 'dataset16'
curl --fail --silent --show-error "$B/api/sensors/health" >/dev/null
curl --fail --silent --show-error "$B/api/fusion/weights" >/dev/null
curl --fail --silent --show-error "$B/api/trust/latest" >/dev/null
curl --fail --silent --show-error "$B/api/experiments" | grep -q '"E1"'
curl --fail --silent --show-error "$B/api/recovery/status" >/dev/null
curl --fail --silent --show-error "$B/api/events?limit=5" >/dev/null

SID="smoke_$(date +%s)"
echo "==> Checking headline noise_acoustic fault preset + recovery handshake (session $SID)"
FLT_JSON=$(curl --fail --silent --show-error -X POST "$B/api/failures" \
  -H "Content-Type: application/json" \
  -H "X-Session-ID: $SID" \
  -d '{"modality":"acoustic","type":"noise","severity":1.0}')
FLT_ID=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["fault_id"])' "$FLT_JSON" 2>/dev/null \
  || python -c 'import json,sys; print(json.loads(sys.argv[1])["fault_id"])' "$FLT_JSON")
curl --fail --silent --show-error -H "X-Session-ID: $SID" "$B/api/sensors/health" >/dev/null
curl --fail --silent --show-error -X POST "$B/api/recovery/reconnect" \
  -H "Content-Type: application/json" \
  -H "X-Session-ID: $SID" \
  -d '{"modality":"acoustic"}' | grep -q '"probation"'
curl --fail --silent --show-error -X DELETE "$B/api/failures/$FLT_ID" \
  -H "X-Session-ID: $SID" >/dev/null || true

if [ -n "$F" ]; then
  echo "==> Checking CORS header for origin $F"
  CORS_HDR=$(curl --silent --show-error -I -H "Origin: $F" "$B/health" | tr -d '\r')
  echo "$CORS_HDR" | grep -qi "access-control-allow-origin: $F"

  echo "==> Checking Vercel SPA routes on $F"
  for route in "/" "/signals" "/failures" "/bench"; do
    curl --fail --silent --show-error --retry 5 --retry-delay 10 --retry-all-errors "$F$route" >/dev/null
  done
fi

echo "SMOKE OK"
