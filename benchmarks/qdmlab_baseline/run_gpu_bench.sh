#!/bin/bash
# After the multi-core CPU matrix finishes (machine idle again), benchmark the GPU-resident pipeline.
set -u
WORK_DIR="${WORK_DIR:-$(pwd)}"
cd "$WORK_DIR"
until grep -q "MULTICORE DONE" multicore.log; do sleep 60; done
O=results_gpu
PY=~/venvs/qdmpy-gpu/bin/python
R="qdmlab_baseline/run_gpu_pipeline_bench.py data/dipole_inversion/Spherule_IRM1T $O --pixel-spacing 1.175e-6"
go() { local tag=$1; shift; echo "=== $(date +%T) start $tag"; "$@" --tag $tag > $O/$tag.log 2>&1; echo "=== $(date +%T) end $tag exit=$?"; }
for i in 1 2 3; do
  go gpu_pipeline_mle_run$i env CUDA_VISIBLE_DEVICES=0 $PY $R --config default --repeat 2
done
go gpu_pipeline_lse_run1 env CUDA_VISIBLE_DEVICES=0 $PY $R --config lse --repeat 2
echo "=== $(date +%T) GPU BENCH DONE"
