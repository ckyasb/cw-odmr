#!/bin/bash
# Benchmark the GPU pipeline v3 (pipelined pinned reader, selection medians, faster guesses,
# modified Gpufit with the templated evaluation kernel; venv qdmpy-gpu-v3) on GPU 1, which is
# idle while another user's job occupies GPU 0. GPU 1 runs the v2 Gpufit at the same speed as
# GPU 0 did (0.817 s vs 0.82 s for both MLE ranges).
set -u
WORK_DIR="${WORK_DIR:-$(pwd)}"
cd "$WORK_DIR"
O=results_gpu
PY=~/venvs/qdmpy-gpu-v3/bin/python
GPU=${GPU:-1}
R="qdmlab_baseline/run_gpu_pipeline_bench.py data/dipole_inversion/Spherule_IRM1T $O --pixel-spacing 1.175e-6"
go() { local tag=$1; shift; echo "=== $(date +%T) start $tag"; "$@" --tag $tag > $O/$tag.log 2>&1; echo "=== $(date +%T) end $tag exit=$?"; }
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
for i in 1 2 3; do
  go gpu_pipeline_v3_mle_run$i env CUDA_VISIBLE_DEVICES=$GPU $PY $R --config default --repeat 2
done
go gpu_pipeline_v3_lse_run1 env CUDA_VISIBLE_DEVICES=$GPU $PY $R --config lse --repeat 2
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
echo "=== $(date +%T) start v3 stage check"
(cd external/qdmpy-core-gpu && CUDA_VISIBLE_DEVICES=$GPU $PY scripts/check_gpu_pipeline.py \
  "$WORK_DIR"/data/dipole_inversion/Spherule_IRM1T "$WORK_DIR"/results_multicore/gpu_gpufit.npz \
  "$WORK_DIR"/results_gpu/check_stages_v3.json > "$WORK_DIR"/results_gpu/check_stages_v3.log 2>&1)
echo "=== $(date +%T) GPU BENCH V3 DONE exit=$?"
