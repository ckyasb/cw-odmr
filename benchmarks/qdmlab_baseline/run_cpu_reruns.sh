#!/bin/bash
# Re-run the CPU configurations that overlapped with GPU development work, on an idle machine,
# then re-run the stage-by-stage GPU check with the final code.
set -u
WORK_DIR="${WORK_DIR:-$(pwd)}"
cd "$WORK_DIR"
until grep -q "GPU BENCH DONE" gpu_bench.log; do sleep 60; done
O=results_multicore
PY=~/venvs/qdmpy-core/bin/python
R="qdmlab_baseline/run_qdmpycore_baseline.py data/dipole_inversion/Spherule_IRM1T $O --bin 1 --config default --bz --pixel-spacing 1.175e-6"
go() { local tag=$1; shift; echo "=== $(date +%T) start $tag"; "$@" --tag $tag > $O/$tag.log 2>&1; echo "=== $(date +%T) end $tag exit=$?"; }
go cpu_torch_t104_rerun env CUDA_VISIBLE_DEVICES= $PY $R --backend torch --threads 104
for w in 104 52; do
  go cpu_scipy_w${w}_rerun env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY $R --backend scipy --workers $w
done
echo "=== $(date +%T) start gpu stage check"
cd external/qdmpy-core-gpu && CUDA_VISIBLE_DEVICES=0 ~/venvs/qdmpy-gpu/bin/python scripts/check_gpu_pipeline.py \
  "$WORK_DIR"/data/dipole_inversion/Spherule_IRM1T "$WORK_DIR"/results_multicore/gpu_gpufit.npz \
  "$WORK_DIR"/results_gpu/check_stages_final.json > "$WORK_DIR"/results_gpu/check_stages_final.log 2>&1
echo "=== $(date +%T) RERUNS DONE exit=$?"
