#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${MICIUS_PYTHON:-python3}"
if ! command -v "$python_bin" >/dev/null 2>&1; then python_bin=python; fi
exec "$python_bin" -B "$root/scripts/build_release.py" --backend INT8 "$@"
