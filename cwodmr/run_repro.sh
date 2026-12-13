#!/usr/bin/env bash
# Full reproduction: digitize reference PNGs, then reproduce everything from the raw TIFFs.
#   PY=/path/to/python ./run_repro.sh RAW_DIR OUT_DIR
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python}"
RAW="$1"; OUT="$2"
mkdir -p "$OUT"
"$PY" "$HERE/digitize_png.py" "$RAW"/CW_ODMR_live_loop_*.png "$OUT/digitized_png.json"
"$PY" "$HERE/reproduce.py" --data "$RAW" --out "$OUT" \
    --reference "$HERE/reference/reference_from_png.json" \
    --digitized "$OUT/digitized_png.json" \
    --pixel-fit-loops "${PIXEL_FIT:-all}" ${WORKERS:+--workers "$WORKERS"}
