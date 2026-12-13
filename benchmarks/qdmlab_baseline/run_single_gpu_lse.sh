#!/bin/bash
# gpufit with LSE (estimator-matched to the scipy CPU backend); waits for run_single_gpu.sh.
set -u
WORK_DIR="${WORK_DIR:-$(pwd)}"
cd "$WORK_DIR"
until grep -q "SINGLE GPU DONE" single_gpu.log; do sleep 15; done
CUDA_VISIBLE_DEVICES=0 ~/venvs/qdmpy-core/bin/python qdmlab_baseline/run_qdmpycore_baseline.py data/dipole_inversion/Spherule_IRM1T results_single \
  --bin 1 --backend gpufit --config lse --bz --pixel-spacing 1.175e-6 --profile all --tag single_gpufit_lse > results_single/single_gpufit_lse.log 2>&1
echo "=== $(date +%T) GPU LSE DONE exit=$?"
