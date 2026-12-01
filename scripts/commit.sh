#!/usr/bin/env bash
# Serialized, main-only commit+push for parallel agents.
# Usage: scripts/commit.sh "type(scope): message" path1 [path2 ...]
# Agents may only pass paths they own (see AGENTS.md ownership table).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
MSG="${1:?commit message required}"; shift
[ "$#" -ge 1 ] || { echo "ERROR: pass the paths you own"; exit 2; }

BR=$(git symbolic-ref --short HEAD)
[ "$BR" = "main" ] || { echo "ERROR: on '$BR'. This project uses main only."; exit 1; }

TODAY=$(TZ=Asia/Kolkata date +%Y%m%d)
[ "$TODAY" -ge 20261201 ] || { echo "ERROR: SNH build window opens 2026-12-01 (IST). No commits before that."; exit 1; }

LOCK=.git/tarang-commit.lock
for _ in $(seq 1 180); do mkdir "$LOCK" 2>/dev/null && break; sleep 1; done
[ -d "$LOCK" ] || { echo "ERROR: could not acquire commit lock"; exit 1; }
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

git add -- "$@"
if git diff --cached --name-only | grep -E '^(\.brain/|PROMPTS/|\.agents/|\.agent/|AGENTS\.md$|GEMINI\.md$|(.*/)?\.env($|\.))' | grep -v -E '(^|/)\.env\.example$'; then
  echo "ERROR: forbidden path staged. Unstaging."; git reset -q; exit 1
fi
if git diff --cached --quiet; then echo "Nothing to commit."; exit 0; fi

git commit -q -m "$MSG"
echo "Committed: $MSG"

# Single-writer clone: a plain push normally succeeds. Rebase only on rejection.
for attempt in 1 2 3; do
  if git push origin HEAD:main; then echo "Pushed to main."; exit 0; fi
  echo "Push rejected (attempt $attempt). Rebasing onto origin/main..."
  git pull --rebase --autostash origin main || { echo "ERROR: rebase conflict. Stop and run /heal."; exit 1; }
done
echo "ERROR: push failed after retries"; exit 1
