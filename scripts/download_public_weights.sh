#!/usr/bin/env bash
set -euo pipefail
python3 "$(dirname "$0")/download_public_weights.py" "$@"
