#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case_path=$(rca data --demo --root "${RCA_DATA:-$HOME/data/rcaeval}")
echo "Public case $(basename "$case_path"): the fault was injected into checkoutservice."
rca rank "$case_path" --top-k 3
for method in nsigma baro; do
  echo
  echo "Same case, --method $method:"
  rca rank "$case_path" --top-k 3 --method "$method"
done
