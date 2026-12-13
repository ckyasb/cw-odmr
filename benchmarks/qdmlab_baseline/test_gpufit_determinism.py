#!/usr/bin/env python
"""Is a libGpufit.so deterministic? Fit the same inputs REPEAT times and compare bitwise.

usage: test_gpufit_determinism.py LIB [NAME_FILTER] [REPEAT]
Reuses the cases of test_gpufit_models_ab.py (same seeds, so same inputs per case).
"""
import ctypes
import sys

import numpy as np

import test_gpufit_models_ab as ab


def main():
    lib = ab.bind(ctypes.CDLL(sys.argv[1]))
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    repeat = int(sys.argv[3]) if len(sys.argv) > 3 else 5

    fit_case = ab.run_case

    def runner(libs, name, maker, n, m, model_id, estimator, rng, **kw):
        state = rng.bit_generator.state
        outs = []
        for _ in range(repeat):
            rng.bit_generator.state = state
            outs.append(fit_case(lib, name, maker, n, m, model_id, estimator, rng, **kw))
        same = all(all(np.array_equal(a, b) for a, b in zip(outs[0], o)) for o in outs[1:])
        diff = max(int(np.sum(np.any(outs[0][0] != o[0], axis=1))) for o in outs[1:])
        print(f"{'DETERMINISTIC' if same else 'VARIES       '} {name:46s} est={'MLE' if estimator else 'LSE'} "
              f"fits differing in some repeat: {diff}/{n}")
        return same

    ab.run_case = runner
    sys.argv = [sys.argv[0], sys.argv[1], only]
    try:
        ab.main()
    except SystemExit:
        pass


if __name__ == "__main__":
    main()
