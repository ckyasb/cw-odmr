#!/bin/bash
# CPU baseline: qdmpy-core scipy backend (per-pixel least_squares, single process), blank bin 4.
WORK_DIR="${WORK_DIR:-$(pwd)}"
cd "$WORK_DIR"
mkdir -p results_qdmpycore/blank
echo "=== $(date +%T) start scipy"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" ~/venvs/qdmpy-core/bin/python qdmlab_baseline/run_qdmpycore_baseline.py "data/blank subtraction/Mar6_2020" results_qdmpycore/blank --bin 4 --backend scipy --config qdmlab > results_qdmpycore/blank/bin4_scipy_qdmlab.log 2>&1
echo "=== $(date +%T) end scipy exit=$?"
~/venvs/qdmpy-core/bin/python qdmlab_baseline/compare_with_qdmlab.py results_qdmpycore/blank/bin4_scipy_qdmlab.npz "data/blank subtraction/Mar6_2020/4x4Binned" results_qdmpycore/blank/compare_bin4_scipy_qdmlab.json 2>&1 | tail -12
