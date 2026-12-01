#!/usr/bin/env bash
# Mirrors CI locally. Run before every commit. Usage: scripts/verify.sh [--fast]
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
if [ -d backend/.venv/Scripts ]; then PATH="$PWD/backend/.venv/Scripts:$PATH"; fi
if [ -d backend/.venv/bin ]; then PATH="$PWD/backend/.venv/bin:$PATH"; fi
export PATH
FAST=0; [ "${1:-}" = "--fast" ] && FAST=1
fail=0
step() { local name="$1"; shift; echo; echo "==> $name"; "$@" || { echo "FAILED: $name"; fail=1; }; }

bad=$(git ls-files | grep -E '^(\.brain/|PROMPTS/|\.agents/|\.agent/|AGENTS\.md$|GEMINI\.md$|(.*/)?\.env($|\.))' | grep -v -E '(^|/)\.env\.example$' || true)
if [ -n "$bad" ]; then echo "Forbidden tracked files:"; echo "$bad"; fail=1; fi

if [ -f backend/requirements.txt ]; then
  pushd backend >/dev/null
  step "backend: ruff" ruff check .
  if [ "$FAST" -eq 1 ]; then step "backend: pytest (fast)" pytest -q -m "not slow"; else step "backend: pytest (all)" pytest -q; fi
  popd >/dev/null
fi

if [ -f frontend/package.json ]; then
  pushd frontend >/dev/null
  step "frontend: lint" npm run lint --if-present
  step "frontend: typecheck" npm run typecheck --if-present
  step "frontend: unit tests" npm test --if-present -- --run
  if [ "$FAST" -eq 0 ]; then step "frontend: build" npm run build; fi
  popd >/dev/null
fi

echo
if [ "$fail" -eq 0 ]; then echo "VERIFY: PASS"; else echo "VERIFY: FAIL"; fi
exit "$fail"
