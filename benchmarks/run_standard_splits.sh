#!/bin/bash
# Benchmark standard cold-cell splits (split_1 ... split_5).
# Usage: ./run_standard_splits.sh [device]
set -euo pipefail

DEVICE=${1:-"cuda:7"}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"

SPLITS=("split_1" "split_2" "split_3" "split_4" "split_5")

echo "Running cold cell splits on device: $DEVICE"
for split in "${SPLITS[@]}"; do
    echo "Starting training for $split..."
    python "$PROJECT_DIR/main.py" --mode train --split "$split" --device "$DEVICE" \
        > "$LOG_DIR/benchmark_standard_${split}.log" 2>&1
    echo "Finished $split. Log saved to $LOG_DIR/benchmark_standard_${split}.log"
done

echo "All standard splits completed."
