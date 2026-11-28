#!/usr/bin/env bash
# Regenerates the six REAL275 tables and the two figures. Usage: scripts/run_all.sh [--config configs/paths.json] [--out-dir tables]
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
for s in table1_per_category_ap table2_error_budget table3_camera_failures table4_mug_oracles table4_matched_baseline table4_handle_shift; do
  "$PY" -m "scripts.$s" "$@"
done
"$PY" -m scripts.fig2_error_budget "$@"
"$PY" -m scripts.fig3_qualitative_examples "$@"
