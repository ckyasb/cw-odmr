#!/bin/bash
# Single image, CPU: qdmpy-core's own scipy backend (per-pixel least_squares, one process), sampled by py-spy.
set -u
WORK_DIR="${WORK_DIR:-$(pwd)}"
cd "$WORK_DIR"
O=results_single
mkdir -p $O
echo "=== $(date +%T) start scipy single image"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ~/venvs/tools/bin/py-spy record --nonblocking -r 20 --format raw -o $O/pyspy_scipy.txt -- \
  ~/venvs/qdmpy-core/bin/python qdmlab_baseline/run_qdmpycore_baseline.py data/dipole_inversion/Spherule_IRM1T $O \
  --bin 1 --backend scipy --config default --bz --pixel-spacing 1.175e-6 --tag single_scipy_cpu > $O/single_scipy_cpu.log 2>&1
echo "=== $(date +%T) end scipy exit=$?"
