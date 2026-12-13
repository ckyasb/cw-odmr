#!/bin/bash
# Single image (Spherule_IRM1T, 1200x1920, library-default config) - GPU paths + torch-on-CPU, sequential.
set -u
WORK_DIR="${WORK_DIR:-$(pwd)}"
cd "$WORK_DIR"
PY=~/venvs/qdmpy-core/bin/python
R=qdmlab_baseline/run_qdmpycore_baseline.py
D=data/dipole_inversion/Spherule_IRM1T
O=results_single
PS=1.175e-6
mkdir -p $O
go() { echo "=== $(date +%T) start $1"; shift; "$@"; echo "=== $(date +%T) end exit=$?"; }
go gpufit-profile-all env CUDA_VISIBLE_DEVICES=0 $PY $R $D $O --bin 1 --backend gpufit --config default --bz --pixel-spacing $PS --profile all --tag single_gpufit > $O/single_gpufit.log 2>&1
go torch-cuda-profile-all env CUDA_VISIBLE_DEVICES=0 $PY $R $D $O --bin 1 --backend torch --config default --bz --pixel-spacing $PS --profile all --tag single_torch_cuda > $O/single_torch_cuda.log 2>&1
go gpufit-nsys env CUDA_VISIBLE_DEVICES=0 nsys profile -t cuda,osrt -s none --cpuctxsw=none -f true -o $O/nsys_gpufit $PY $R $D $O/nsys_run --bin 1 --backend gpufit --config default --pixel-spacing $PS --tag single_gpufit_nsys > $O/nsys_gpufit.log 2>&1
go nsys-stats nsys stats -r cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum -f csv -o $O/nsys_gpufit $O/nsys_gpufit.nsys-rep > $O/nsys_stats.log 2>&1
go torch-cpu env CUDA_VISIBLE_DEVICES= $PY $R $D $O --bin 1 --backend torch --config default --bz --pixel-spacing $PS --profile all --tag single_torch_cpu > $O/single_torch_cpu.log 2>&1
echo "=== $(date +%T) SINGLE GPU DONE"
