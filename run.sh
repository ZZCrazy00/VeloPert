#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

PYTHON_BIN="${PYTHON:-python}"

usage() {
  cat <<'EOF'
Usage:
  ./run.sh train [main.py args]
  ./run.sh eval [main.py args]
  ./run.sh predict [main.py args]
  ./run.sh eval-time [eval_time_extrapolation.py args]
  ./run.sh eval-dose [eval_dose_generalization.py args]
  ./run.sh build-ood-splits [build_l1000_ood_splits.py args]
  ./run.sh materialize-ood-splits [materialize_l1000_ood_splits.py args]
  ./run.sh download-pretrain [download_l1000_pretrain_zenodo.py args]
  ./run.sh check-splits [data_path]
EOF
}

cmd="${1:-help}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$cmd" in
  train)
    exec "$PYTHON_BIN" main.py --mode train "$@"
    ;;
  eval)
    exec "$PYTHON_BIN" main.py --mode eval "$@"
    ;;
  predict)
    exec "$PYTHON_BIN" main.py --mode predict "$@"
    ;;
  eval-time)
    exec "$PYTHON_BIN" scripts/eval_time_extrapolation.py "$@"
    ;;
  eval-dose)
    exec "$PYTHON_BIN" scripts/eval_dose_generalization.py "$@"
    ;;
  build-ood-splits)
    exec "$PYTHON_BIN" scripts/build_l1000_ood_splits.py "$@"
    ;;
  materialize-ood-splits)
    exec "$PYTHON_BIN" scripts/materialize_l1000_ood_splits.py "$@"
    ;;
  download-pretrain)
    exec "$PYTHON_BIN" scripts/download_l1000_pretrain_zenodo.py "$@"
    ;;
  check-splits)
    exec "$PYTHON_BIN" -m velopert_utils.check_splits "$@"
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "Unknown command: $cmd" >&2
    usage >&2
    exit 2
    ;;
esac
