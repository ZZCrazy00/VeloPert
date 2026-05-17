#!/bin/bash
# Benchmark time- and dose-generalization splits.
# Usage: ./run_time_dose_splits.sh [device]
set -euo pipefail

DEVICE=${1:-"cuda:0"}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"

SPLITS=("dose_extrap" "multi_dose_5" "time_prognostic" "time_diagnostic")

echo "Running time/dose splits on device: $DEVICE"
for split in "${SPLITS[@]}"; do
    echo "Starting training for $split..."
    python "$PROJECT_DIR/main.py" --mode train --split "$split" --device "$DEVICE" \
        > "$LOG_DIR/benchmark_time_${split}.log" 2>&1
    echo "Finished $split. Log saved to $LOG_DIR/benchmark_time_${split}.log"
done

echo "All time-based splits completed."
