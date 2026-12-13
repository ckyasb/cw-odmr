#!/bin/bash
# Single image (Spherule_IRM1T, 1x1), multi-core CPU scaling + GPU re-runs, all WITHOUT a profiler attached
# (the earlier GPU / torch-cpu runs had cProfile on, the serial scipy run had py-spy).
set -u
WORK_DIR="${WORK_DIR:-$(pwd)}"
cd "$WORK_DIR"
O=results_multicore
mkdir -p $O
PY=~/venvs/qdmpy-core/bin/python
R="qdmlab_baseline/run_qdmpycore_baseline.py data/dipole_inversion/Spherule_IRM1T $O --bin 1 --config default --bz --pixel-spacing 1.175e-6"
go() { local tag=$1; shift; echo "=== $(date +%T) start $tag"; "$@" --tag $tag > $O/$tag.log 2>&1; echo "=== $(date +%T) end $tag exit=$?"; }
go gpu_gpufit      $PY $R --backend gpufit
go gpu_gpufit_lse  $PY $R --backend gpufit --config lse
go gpu_torch       $PY $R --backend torch
for t in 52 104 26 8; do
  go cpu_torch_t$t env CUDA_VISIBLE_DEVICES= $PY $R --backend torch --threads $t
done
for w in 104 52 26 8; do
  go cpu_scipy_w$w env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY $R --backend scipy --workers $w
done
echo "=== $(date +%T) MULTICORE DONE"
