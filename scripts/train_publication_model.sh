#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PADSPECTRA_PYTHON:-python}"

export PADSPECTRA_DATA_DIR="${PADSPECTRA_DATA_DIR:-$ROOT/Data}"
export PADSPECTRA_RUNS_DIR="${PADSPECTRA_RUNS_DIR:-$ROOT/runs}"
case "${1:-${PADSPECTRA_TRAINING_VARIANT:-A}}" in
    A|flexible_pure_dense_ffn) export PADSPECTRA_TRAINING_VARIANT=flexible_pure_dense_ffn ;;
    A-PC|flexible_predictor_dense_ffn) export PADSPECTRA_TRAINING_VARIANT=flexible_predictor_dense_ffn ;;
    *) echo "Usage: $0 [A|A-PC] [seed]" >&2; exit 2 ;;
esac
export PADSPECTRA_TRAINING_SEED="${2:-${PADSPECTRA_TRAINING_SEED:-20260804}}"
export PADSPECTRA_CONTEXT_ENCODING=word_split_v2
export PADSPECTRA_RUN_NAME="${PADSPECTRA_RUN_NAME:-${PADSPECTRA_TRAINING_VARIANT}_seed${PADSPECTRA_TRAINING_SEED}}"

if [[ $# -gt 2 || ! "$PADSPECTRA_TRAINING_SEED" =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 [A|A-PC] [seed]" >&2
    exit 2
fi
if [[ -z "${PADSPECTRA_RESUME_CHECKPOINT:-}" && -d "$PADSPECTRA_RUNS_DIR/$PADSPECTRA_RUN_NAME" ]]; then
    echo "Run already exists. Set PADSPECTRA_RUN_NAME or PADSPECTRA_RESUME_CHECKPOINT." >&2
    exit 1
fi
for input in spectra.h5 metadata.json target_schema.json split_indices.json processing_manifest.json; do
    if [[ ! -r "$PADSPECTRA_DATA_DIR/$input" ]]; then
        echo "Missing $PADSPECTRA_DATA_DIR/$input. See Data/README.md for the compiled dataset layout." >&2
        exit 1
    fi
done
mkdir -p "$PADSPECTRA_RUNS_DIR"
exec "$PYTHON" -u "$ROOT/trainpadspecmodel_new.py"
