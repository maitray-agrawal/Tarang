#!/usr/bin/env bash
# One-time local setup. Safe to run before Dec 1 (it makes no commits).
set -euo pipefail
git init -q 2>/dev/null || true
cd "$(git rev-parse --show-toplevel)"
git checkout -B main
git config core.hooksPath .githooks
git config push.default current
git config pull.rebase true
git config rebase.autoStash true
chmod +x scripts/*.sh .githooks/*
echo "OK: branch=main, hooks installed. Next: git remote add origin <your-github-url>"
