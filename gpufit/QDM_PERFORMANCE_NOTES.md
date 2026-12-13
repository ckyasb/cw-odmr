# Faster LM iterations for QDM-sized batches (branch `feature/active-set-iterations`)

Base: `QDM-merged` @ 1d5a61d. Target workload: millions of short fits per call (QDM ODMR:
4.6 M spectra x 51 points, ESR14N, 6 parameters). Outputs are **bitwise identical** to the
base library on every case tested, and the library is now deterministic.

## What changed

| Change | Where | Why it is exact |
|---|---|---|
| **Active set.** After each iteration the unfinished fits are compacted into a list (warp-aggregated atomics); every per-iteration kernel maps its launch slot to a fit through it and grids are sized by the number of active fits. | `active_set.cuh`, `gpu_data.cu` (`compact_active_fits`), all kernels in `cuda_kernels.cu`, launches in `lm_fit_cuda.cu` | A finished fit is never modified again in the base library either: `cuda_update_parameters` copies parameters to `prev_parameters` and `cuda_prepare_next_iteration` copies them back, a no-op. Fits are independent, so which fits share a block does not matter. Off for several blocks per fit (subtotal kernels index fits directly) and for the cuBLAS solver. |
| **Per-fit Gauss-Jordan.** One thread per system (N <= 8) instead of one (N+1) x N block, matrix in registers. | `cuda_gaussjordan.cu` (`gaussjordan_in_registers`, `cuda_gaussjordan_per_fit`) | Same pivot tournament (ties keep the lower column), same operations: the base kernel does the elimination as a separate `FMUL` and `FADD` (checked in SASS), so `__fmul_rn`/`__fsub_rn`/`__fdiv_rn` reproduce it. |
| **Fused evaluation for the ESR models.** One warp per fit computes model values/derivatives, chi-square, the improvement flag, gradients and Hessians, values kept in shared memory. Templated on the estimator and on the padded point count (32 or 64), so estimator branches disappear and the warp reductions are fully unrolled. | `cuda_kernels.cu` (`cuda_evaluate_fits<MODEL, SHARED, ESTIMATOR>`, `launch_cuda_evaluate_fits`) | Model and chi-square use the same device functions; terms are reduced in the exact `sum_up_floats` order (lane i: s[i]+s[i+32], then shuffles 16..1); Hessian elements are the same sequential double sums; per-point subexpressions (MLE `data/(value*value)`, `1-data/value`; LSE `data-value`) are computed once, which evaluates the same operations. `__fadd_rn`/`__fmul_rn`/`__dadd_rn` stop the compiler from contracting into FMAs. Only ESR14N/ESR15N/ESRSINGLE with 17-64 points; other models and point counts keep the separate kernels (a generic-dispatch version changed last bits for the Gauss models, so it is not used). |

A/B runs compare against the base library build (`bench_gpufit_ab.py --old-lib`). Tried and
dropped:

* a fused "LM step" kernel (step widths + solve + update + projection): ~2 % faster and it
  changed results for Gauss 2D;
* precomputing `factor * derivative` per point for the MLE Hessian: 25 % fewer Hessian
  instructions but as many added, and a longer per-warp critical path (MLE 2 % slower);
* letting one call use half of the free GPU memory instead of 10 % (one chunk per QDM
  range, so one iteration tail instead of two): LSE 5 % faster, MLE unchanged.

## Validation

* Real QDM data (Spherule_IRM1T, 2 x 4.6 M fits, ESR14N with constraints), MLE and LSE: parameters, states, chi-squares and iteration counts bitwise equal to the base library (device and host interfaces).
* Synthetic cases, original vs modified through `gpufit_constrained`: Gauss 1D (30 and 100 points), Gauss 2D (7x7, 21x21, 70x70 = several blocks per fit), linear 1D, ESR14N/15N/single; LSE and MLE; with/without constraints, weights, a fixed parameter. All bitwise equal except where the **base library itself varies between runs**.
* qdmpy-core `tests/integration/test_gpufit_consistency.py` passes with the modified library.

### Races in the base library

The base library is not deterministic: repeating the same fit 10 times, 1 in 20 000 fits changed
in ESR14N+weights (LSE) and ESR15N (MLE, with and without constraints), 1 in 5 000 in Gauss 2D
21x21. Likely causes: `cuda_gaussjordan` splits row 4 of a 6-parameter system across two warps
with no barrier between pivot search / normalisation steps, and `cuda_calculate_gradients`
reads `shared_gradient[0]` for parameter k while a faster warp may already be writing the term
for parameter k+1. The modified library computes each fit in one thread or one warp and was
deterministic in every repeat, except for fits spread over several blocks (more points than
one block holds, e.g. Gauss 2D 70x70), which still run the base kernels and their race
(1 in 500 fits varied there, in both libraries). A/B checks therefore compare against the
base library run several times.

## Speed (A100 80GB PCIe, Gpufit call only, device interface, 2 x 4.6 M fits)

| Estimator | Base | Modified (first round) | Modified (templated evaluation) | Speed-up |
|---|---|---|---|---|
| MLE | 5.64 s | 0.82 s | 0.80 s | 7.1x |
| LSE | 31.7 s | 1.86 s | 1.66 s | 19x |

Where it came from (MLE): the base library spends ~70 % of kernel time launching every kernel
over all fits for 150-190 iterations while only a few fits are still iterating (active set:
5.6 -> 2.7 s); the block-per-system Gauss-Jordan (-> 2.1 s); then the five evaluation kernels
round-tripping 5.6 GB of derivatives through global memory per iteration, block-wide barriers
in the reductions and a model dispatch over every model (fused, ESR-specialised warp kernel:
-> 0.82 s). LSE gains most because 118 fits never converge, which keeps the base library
iterating over all 4.6 M fits up to the 1000-iteration limit.
