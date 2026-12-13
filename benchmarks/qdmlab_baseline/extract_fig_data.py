#!/usr/bin/env python
"""Pack the arrays the overview figure needs into one small npz (runs on the server).

usage: extract_fig_data.py RUN_NPZ QDMLAB_BIN_DIR LED_CSV OUT_NPZ
Writes float32 maps in QDMlab orientation (qdmpy-core output flipped back, see compare_with_qdmlab.py):
  ref_rem/ours_rem, ref_ind/ours_ind [uT], center_diff (4, H, W) [MHz] ours - QDMlab for
  (pol0,f0), (pol0,f1), (pol1,f0), (pol1,f1), ref_flag (QDMlab fitFailed/pixelAlerts), led.
"""
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio


def main():
    run_npz, qdir, led_csv, outp = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    r = np.load(run_npz)
    q = [sio.loadmat(qdir / f"run_0000{p}.matdeltaBFit.mat") for p in (0, 1)]
    b = sio.loadmat(qdir / "B111dataToPlot.mat")
    center = r["p_center"][..., ::-1, :] * 1e3
    diff = np.stack([center[p, f] - q[p][f"Resonance{f + 1}"] * 1e3 for p in (0, 1) for f in (0, 1)])
    flag_key = "fitFailed" if "fitFailed" in b else "pixelAlerts"
    flag = np.zeros(b["B111ferro"].shape, bool)
    for m in (b, q[0], q[1]):
        if flag_key in m:
            flag |= m[flag_key].astype(bool)
    led = np.loadtxt(led_csv, delimiter=",")
    np.savez_compressed(
        outp,
        ref_rem=(b["B111ferro"] * 100).astype(np.float32), ours_rem=r["b111_remanent"][::-1].astype(np.float32),
        ref_ind=(-b["B111para"] * 100).astype(np.float32), ours_ind=r["b111_induced"][::-1].astype(np.float32),
        center_diff=diff.astype(np.float32), ref_flag=flag, led=led.astype(np.float32),
    )
    print(outp, diff.shape, led.shape)


if __name__ == "__main__":
    main()
