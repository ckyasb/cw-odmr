#!/usr/bin/env python
"""Bitwise comparison of two pipeline output npz files (every array key).

usage: compare_npz.py A.npz B.npz
"""
import sys

import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
ok = set(a.files) == set(b.files)
for k in sorted(set(a.files) & set(b.files)):
    x, y = a[k], b[k]
    eq = x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y, equal_nan=x.dtype.kind == "f")
    ok &= eq
    if not eq:
        d = np.abs(x.astype(np.float64) - y.astype(np.float64))
        print(f"DIFF {k}: {int(np.sum(d > 0))} values, max {np.nanmax(d):.3g}")
print("missing keys:", set(a.files) ^ set(b.files)) if set(a.files) != set(b.files) else None
print("BITWISE IDENTICAL" if ok else "DIFFERENT", f"({len(a.files)} arrays)")
sys.exit(0 if ok else 1)
