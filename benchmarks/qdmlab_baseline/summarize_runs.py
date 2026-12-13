#!/usr/bin/env python
"""Collect every baseline run (JSON + loguru log + comparison JSON) into one summary.json.

usage: summarize_runs.py RESULTS_DIR OUT_JSON
Stage split per run (seconds):
  read_mat      'MATLAB data loaded in X s' (h5py/mat73 read of the two run_*.mat files)
  preprocess    load_and_preprocess - read_mat (binning, normalisation, fluorescence corr., images)
  backend_fit   sum of 'Fit finished in X seconds' (the gpufit / torch / scipy call itself)
  fit_other     fit_odmr - backend_fit (model detection, initial guesses, result assembly)
  b111          B111 maps
"""
import json
import re
import sys
from pathlib import Path


def main():
    root, outp = Path(sys.argv[1]), sys.argv[2]
    runs = []
    for js in sorted(root.glob("*/bin*_*.json")):
        if js.name.startswith("compare"):
            continue
        info = json.loads(js.read_text())
        log = js.with_suffix(".log")
        text = log.read_text() if log.exists() else ""
        m = re.search(r"MATLAB data loaded in ([0-9.]+)s", text)
        read_mat = float(m.group(1)) if m else None
        backend = sum(float(x) for x in re.findall(r"Fit finished in ([0-9.]+) seconds", text))
        t = info["timings"]
        stages = dict(read_mat=read_mat,
                      preprocess=(t["load_and_preprocess_s"] - read_mat) if read_mat is not None else None,
                      fit_other=t["fit_odmr_s"] - backend, backend_fit=backend, b111=t["b111_s"])
        cmp_path = js.parent / f"compare_{js.stem}.json"
        cmp = json.loads(cmp_path.read_text()) if cmp_path.exists() else None
        comp = None
        if cmp:
            comp = dict(
                center_outlier_fraction={k: v["outlier_fraction"] for k, v in cmp["center_MHz"].items()},
                center_abs_p50_MHz={k: v["abs_p50"] for k, v in cmp["center_MHz"].items()},
                center_corr_inliers={k: v["corr_inliers"] for k, v in cmp["center_MHz"].items()},
                width_median_diff_MHz={k: v["median_diff"] for k, v in cmp["width_MHz"].items()},
                b111_remanent=cmp["b111_remanent_uT_vs_B111ferro"],
                b111_induced=cmp["b111_induced_uT_vs_minus_B111para"],
            )
        runs.append(dict(dataset=js.parent.name, tag=info["tag"], bin=info["bin"], backend=info["backend"],
                         config=info["config"], scan=info["scan_dimensions"], n_spectra=info["n_spectra"],
                         fit_state_counts=info["fit_state_counts"], total_s=t["total_s"], stages=stages,
                         spectra_per_s_pipeline=info["n_spectra"] / t["total_s"],
                         spectra_per_s_backend=(info["n_spectra"] / backend) if backend else None,
                         comparison=comp))
    Path(outp).write_text(json.dumps(runs, indent=1))
    for r in runs:
        s = r["stages"]
        rm = f"{s['read_mat']:.1f}" if s["read_mat"] is not None else "?"
        pp = f"{s['preprocess']:.1f}" if s["preprocess"] is not None else "?"
        print(f"{r['dataset']:7s} {r['tag']:22s} {r['n_spectra']:>9d} spectra  total {r['total_s']:8.1f}s  "
              f"read {rm:>6s}  prep {pp:>6s}  fit_other {s['fit_other']:7.1f}  backend {s['backend_fit']:8.2f}  "
              f"b111 {s['b111']:.2f}")


if __name__ == "__main__":
    main()
