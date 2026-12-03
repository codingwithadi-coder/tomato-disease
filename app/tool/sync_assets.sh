#!/usr/bin/env bash
# Copy the trained model + metadata into the Flutter bundle.
# Run from the repository root:  ./app/tool/sync_assets.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
for file in model.tflite metadata.json; do
  if [[ ! -f "$ROOT/artifacts/$file" ]]; then
    echo "Missing artifacts/$file - run training and export first (see README)." >&2
    exit 1
  fi
  cp "$ROOT/artifacts/$file" "$ROOT/app/assets/$file"
  echo "copied $file"
done
echo "Flutter assets are up to date."
