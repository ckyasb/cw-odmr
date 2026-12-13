#!/bin/bash
# After the CPU reruns (machine idle), benchmark the GPU pipeline with the modified Gpufit
# (venv qdmpy-gpu-v2: qdmpy-core QEP-075 branch + pygpufit built from Gpufit-active).
set -u
WORK_DIR="${WORK_DIR:-$(pwd)}"
cd "$WORK_DIR"
until grep -q "RERUNS DONE" cpu_reruns.log; do sleep 60; done
O=results_gpu
PY=~/venvs/qdmpy-gpu-v2/bin/python
R="qdmlab_baseline/run_gpu_pipeline_bench.py data/dipole_inversion/Spherule_IRM1T $O --pixel-spacing 1.175e-6"
go() { local tag=$1; shift; echo "=== $(date +%T) start $tag"; "$@" --tag $tag > $O/$tag.log 2>&1; echo "=== $(date +%T) end $tag exit=$?"; }
for i in 1 2 3; do
  go gpu_pipeline_v2_mle_run$i env CUDA_VISIBLE_DEVICES=0 $PY $R --config default --repeat 2
done
go gpu_pipeline_v2_lse_run1 env CUDA_VISIBLE_DEVICES=0 $PY $R --config lse --repeat 2
echo "=== $(date +%T) start v2 stage check"
(cd external/qdmpy-core-gpu && CUDA_VISIBLE_DEVICES=0 $PY scripts/check_gpu_pipeline.py \
  "$WORK_DIR"/data/dipole_inversion/Spherule_IRM1T "$WORK_DIR"/results_multicore/gpu_gpufit.npz \
  "$WORK_DIR"/results_gpu/check_stages_v2.json > "$WORK_DIR"/results_gpu/check_stages_v2.log 2>&1)
echo "=== $(date +%T) GPU BENCH V2 DONE exit=$?"
