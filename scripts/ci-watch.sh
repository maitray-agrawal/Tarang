#!/usr/bin/env bash
# Waits for a GitHub Actions workflow on the current HEAD of main.
# On failure, saves logs for the Doctor agent. Usage: scripts/ci-watch.sh [ci.yml|cd.yml]
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
WF="${1:-ci.yml}"
SHA=$(git rev-parse HEAD)
echo "Waiting for $WF on $SHA ..."
RUN=""
for _ in $(seq 1 40); do
  RUN=$(gh run list --branch main --commit "$SHA" --workflow "$WF" --json databaseId -q '.[0].databaseId' 2>/dev/null || true)
  [ -n "$RUN" ] && break
  sleep 5
done
[ -n "$RUN" ] || { echo "No $WF run found for $SHA"; exit 2; }

if gh run watch "$RUN" --exit-status; then
  echo "GREEN: $WF for $SHA"; exit 0
fi
mkdir -p .brain/ci
gh run view "$RUN" --log-failed > ".brain/ci/last_failed_${WF%.yml}.log" 2>&1 || true
{
  echo
  echo "## FAILURE $(date -u +%FT%TZ) workflow=$WF sha=$SHA run=$RUN"
  echo "Log: .brain/ci/last_failed_${WF%.yml}.log  -> run /heal"
} >> .brain/LAST_OUTPUT.md
echo "RED: $WF for $SHA. See .brain/ci/last_failed_${WF%.yml}.log"
exit 1
