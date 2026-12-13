#!/bin/bash
# Baseline matrix for UNMODIFIED qdmpy-core on the QDMlab Dataverse data (A100 node, GPU 0).
set -u
WORK_DIR="${WORK_DIR:-$(pwd)}"
cd "$WORK_DIR"
PY=~/venvs/qdmpy-core/bin/python
R=qdmlab_baseline/run_qdmpycore_baseline.py
C=qdmlab_baseline/compare_with_qdmlab.py
B="data/blank subtraction/Mar6_2020"
D="data/dipole_inversion/Spherule_IRM1T"
run() {  # name data outdir bin backend config [extra]
  local name=$1 data=$2 out=$3 bin=$4 be=$5 cfg=$6; shift 6
  mkdir -p "$out"
  echo "=== $(date +%T) start $name"
  CUDA_VISIBLE_DEVICES=0 $PY $R "$data" "$out" --bin $bin --backend $be --config $cfg "$@" > "$out/bin${bin}_${be}_${cfg}.log" 2>&1
  echo "=== $(date +%T) end $name exit=$?"
  tail -22 "$out/bin${bin}_${be}_${cfg}.log" | grep -A30 '^{' | tr -d '\n' | sed 's/  */ /g'; echo
}
cmp() {  # npz refdir json
  $PY $C "$1" "$2" "$3" 2>&1 | tail -12
}
run blank-b4-gpufit-default "$B" results_qdmpycore/blank 4 gpufit default
cmp results_qdmpycore/blank/bin4_gpufit_default.npz "$B/4x4Binned" results_qdmpycore/blank/compare_bin4_gpufit_default.json
run blank-b4-torch-qdmlab "$B" results_qdmpycore/blank 4 torch qdmlab
cmp results_qdmpycore/blank/bin4_torch_qdmlab.npz "$B/4x4Binned" results_qdmpycore/blank/compare_bin4_torch_qdmlab.json
run dipole-b4-gpufit-qdmlab "$D" results_qdmpycore/dipole 4 gpufit qdmlab
cmp results_qdmpycore/dipole/bin4_gpufit_qdmlab.npz "$D/4x4Binned" results_qdmpycore/dipole/compare_bin4_gpufit_qdmlab.json
run dipole-b4-torch-qdmlab "$D" results_qdmpycore/dipole 4 torch qdmlab
cmp results_qdmpycore/dipole/bin4_torch_qdmlab.npz "$D/4x4Binned" results_qdmpycore/dipole/compare_bin4_torch_qdmlab.json
run dipole-b1-gpufit-qdmlab "$D" results_qdmpycore/dipole 1 gpufit qdmlab --profile
cmp results_qdmpycore/dipole/bin1_gpufit_qdmlab.npz "$D/1x1Binned" results_qdmpycore/dipole/compare_bin1_gpufit_qdmlab.json
run dipole-b1-torch-qdmlab "$D" results_qdmpycore/dipole 1 torch qdmlab
cmp results_qdmpycore/dipole/bin1_torch_qdmlab.npz "$D/1x1Binned" results_qdmpycore/dipole/compare_bin1_torch_qdmlab.json
echo "=== $(date +%T) MATRIX DONE"
