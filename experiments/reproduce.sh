#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python src/run_experiments.py
python src/validate_results.py
