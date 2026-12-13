#!/bin/bash
# Second batch (library-default config) - waits for run_matrix.sh to finish so GPU runs stay sequential.
set -u
WORK_DIR="${WORK_DIR:-$(pwd)}"
cd "$WORK_DIR"
until grep -q "MATRIX DONE" matrix.log; do sleep 20; done
PY=~/venvs/qdmpy-core/bin/python
R=qdmlab_baseline/run_qdmpycore_baseline.py
C=qdmlab_baseline/compare_with_qdmlab.py
B="data/blank subtraction/Mar6_2020"
D="data/dipole_inversion/Spherule_IRM1T"
run() {
  local name=$1 data=$2 out=$3 bin=$4 be=$5 cfg=$6; shift 6
  mkdir -p "$out"
  echo "=== $(date +%T) start $name"
  CUDA_VISIBLE_DEVICES=0 $PY $R "$data" "$out" --bin $bin --backend $be --config $cfg "$@" > "$out/bin${bin}_${be}_${cfg}.log" 2>&1
  echo "=== $(date +%T) end $name exit=$?"
  tail -22 "$out/bin${bin}_${be}_${cfg}.log" | grep -A30 '^{' | tr -d '\n' | sed 's/  */ /g'; echo
}
cmp() { $PY $C "$1" "$2" "$3" 2>&1 | tail -12; }
run blank-b4-torch-default "$B" results_qdmpycore/blank 4 torch default
cmp results_qdmpycore/blank/bin4_torch_default.npz "$B/4x4Binned" results_qdmpycore/blank/compare_bin4_torch_default.json
run dipole-b4-gpufit-default "$D" results_qdmpycore/dipole 4 gpufit default
cmp results_qdmpycore/dipole/bin4_gpufit_default.npz "$D/4x4Binned" results_qdmpycore/dipole/compare_bin4_gpufit_default.json
run dipole-b1-gpufit-default "$D" results_qdmpycore/dipole 1 gpufit default --profile
cmp results_qdmpycore/dipole/bin1_gpufit_default.npz "$D/1x1Binned" results_qdmpycore/dipole/compare_bin1_gpufit_default.json
run dipole-b1-torch-default "$D" results_qdmpycore/dipole 1 torch default
cmp results_qdmpycore/dipole/bin1_torch_default.npz "$D/1x1Binned" results_qdmpycore/dipole/compare_bin1_torch_default.json
echo "=== $(date +%T) MATRIX2 DONE"
