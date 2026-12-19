#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python -m pytest -q
python -m src.run --config config/smoke.yaml --device cpu
python -m src.evaluate --config config/cpu.yaml --device cpu
python -m utilities.verification.validate --strict experiments/receipt.json
