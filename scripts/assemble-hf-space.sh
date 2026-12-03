#!/usr/bin/env bash
# Assemble Hugging Face Space Docker build context from deploy/hf and backend runtime assets.
set -euo pipefail

DEST="${1:?destination directory required}"
rm -rf "$DEST"
mkdir -p "$DEST"

cp deploy/hf/README.md "$DEST/README.md"
cp deploy/hf/Dockerfile "$DEST/Dockerfile"
cp backend/requirements-runtime.txt "$DEST/requirements-runtime.txt"
cp -R backend/app "$DEST/app"
cp -R backend/demo_data "$DEST/demo_data"
cp -R backend/model_store "$DEST/model_store"

find "$DEST" -type d -name "__pycache__" -prune -exec rm -rf {} +
find "$DEST" -type f -name "*.py[co]" -delete
