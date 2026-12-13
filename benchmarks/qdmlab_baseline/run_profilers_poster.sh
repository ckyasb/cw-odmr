#!/bin/bash
# Profiler runs for the poster (2026-12-04), all on GPU 0, pinned by UUID because another user's
# job holds GPU 1:
#   1) nsys of the v3 pipeline (MLE, one cold run): replaces the v2 trace, whose iterations 63-87
#      show ~0.3 ms launch-to-start delays with nothing else in our process on the GPU (another
#      process time-sliced GPU 0 at the time);
#   2) ncu of the evaluation kernels, stock Gpufit (5 kernels) and v3 (1 fused kernel), with the
#      same sections, on the first LM launches (every fit still active). Inputs come from the GPU
#      pipeline's own read/preprocess/guess (bench_gpufit_ab.py), so both libraries fit identical data.
set -u
WORK_DIR="${WORK_DIR:-$(pwd)}"
cd "$WORK_DIR"
GPU=${GPU:-GPU-846ad3af-1130-d346-13bb-e3d8d9b8378b}
DATA=data/dipole_inversion/Spherule_IRM1T
NCU=/opt/nvidia/nsight-compute/2026.2.0/ncu
V3=~/venvs/qdmpy-gpu-v3      # modified Gpufit, v3 wheel
STOCK=~/venvs/qdmpy-gpu      # stock pyGpufit (QDM-merged 1d5a61d, sm_80)
V3LIB=$V3/lib/python3.13/site-packages/pygpufit/libGpufit.so
SEC=(--section SpeedOfLight --section MemoryWorkloadAnalysis
     --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum)
smi() { nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used --format=csv,noheader
        nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader; }
step() { echo "=== $(date +%T) $*"; }
export CUDA_VISIBLE_DEVICES=$GPU
smi

step nsys v3
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true --export=sqlite \
  -o prof/gpufit_v3_mle $V3/bin/python qdmlab_baseline/run_gpu_pipeline_bench.py $DATA results_gpu \
  --pixel-spacing 1.175e-6 --config default --repeat 1 --tag nsys_v3_mle > prof/gpufit_v3_mle.log 2>&1
echo "exit=$?"; smi

step ncu stock
$NCU "${SEC[@]}" -f -o prof/ncu_eval_stock --launch-count 12 \
  --kernel-name regex:'^cuda_(calc_curve_values|calculate_chi_squares|check_fit_improvement|calculate_gradients|calculate_hessians)' \
  $STOCK/bin/python qdmlab_baseline/bench_gpufit_ab.py $DATA $V3LIB --libs original --estimators MLE --repeat 1 \
  > prof/ncu_eval_stock.log 2>&1
echo "exit=$?"; smi

step ncu v3
$NCU "${SEC[@]}" -f -o prof/ncu_eval_v3_cmp --launch-count 3 --kernel-name regex:'^cuda_evaluate_fits' \
  $V3/bin/python qdmlab_baseline/bench_gpufit_ab.py $DATA $V3LIB --libs modified --estimators MLE --repeat 1 \
  > prof/ncu_eval_v3_cmp.log 2>&1
echo "exit=$?"; smi
step done
