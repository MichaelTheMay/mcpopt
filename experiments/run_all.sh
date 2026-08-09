#!/usr/bin/env bash
# Regenerate every table and figure from cached logs.
#
# This should be runnable months later, on a different machine, with no API key,
# and produce byte-identical output. Everything it needs is in runs/ and evals/.
# If it needs the network, something upstream failed to persist and that is the
# bug to fix.

set -euo pipefail
cd "$(dirname "$0")/.."

RUNS="${RUNS:-runs}"
OUT="${OUT:-paper/generated}"

if [ ! -d "$RUNS" ]; then
  echo "no $RUNS/ directory: run the experiments first (see experiments/README.md)" >&2
  exit 1
fi

mkdir -p "$OUT"

echo "regenerating from $RUNS/ into $OUT/"
uv run python -m experiments.regenerate --runs "$RUNS" --out "$OUT"

echo
echo "generated:"
find "$OUT" -type f | sort
