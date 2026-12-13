#!/usr/bin/env python
"""Pack the single-image runs into one npz for the final magnetic-image figure (runs on the server).

usage: extract_final_data.py WORK_DIR SAMPLE_DIR OUT_NPZ
WORK_DIR is <WORK_DIR> (holds results_single/, results_multicore/, results_gpu/).

All maps are put in QDMlab / LED.csv orientation: qdmpy-core flips y on load (odmr/io.py:185), which
mis-registers its maps against LED.csv (the Spherule particle sits on the dipole centre only without that
flip), so every qdmpy-core map is flipped back with [::-1] here. The GPU pipeline keeps the library's
orientation, so the same flip applies.

Timings: one entry per run. Unmodified qdmpy-core runs split their stages from the JSON plus the loguru log
("MATLAB data loaded in", "Fit finished in"); GPU-pipeline runs carry per-stage timings in the JSON. For the
GPU pipeline the reported run is the median-total of the fresh-process ("cold") runs.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

# name -> run file stem(s) relative to WORK_DIR; several stems = repeated fresh-process runs
RUNS = {
    "gpu_pipeline_v3_mle": [f"results_gpu/gpu_pipeline_v3_mle_run{i}" for i in (1, 2, 3)],
    "gpu_pipeline_v3_lse": ["results_gpu/gpu_pipeline_v3_lse_run1"],
    "gpu_pipeline_v2_mle": [f"results_gpu/gpu_pipeline_v2_mle_run{i}" for i in (1, 2, 3)],
    "gpu_pipeline_v2_lse": ["results_gpu/gpu_pipeline_v2_lse_run1"],
    "gpu_pipeline_mle": [f"results_gpu/gpu_pipeline_mle_run{i}" for i in (1, 2, 3)],
    "gpu_pipeline_lse": ["results_gpu/gpu_pipeline_lse_run1"],
    "orig_gpufit": ["results_multicore/gpu_gpufit"],
    "orig_gpufit_lse": ["results_multicore/gpu_gpufit_lse"],
    "orig_torch_cuda": ["results_multicore/gpu_torch"],
    "cpu_scipy_w104": ["results_multicore/cpu_scipy_w104_rerun", "results_multicore/cpu_scipy_w104"],
    "cpu_scipy_1": ["results_single/single_scipy_cpu"],
}
CPU_TORCH = ["results_multicore/cpu_torch_t8", "results_multicore/cpu_torch_t26",
             "results_multicore/cpu_torch_t52", "results_multicore/cpu_torch_t104_rerun",
             "results_multicore/cpu_torch_t104"]
SCALING = CPU_TORCH + ["results_multicore/cpu_scipy_w8", "results_multicore/cpu_scipy_w26",
                       "results_multicore/cpu_scipy_w52_rerun", "results_multicore/cpu_scipy_w52",
                       "results_multicore/cpu_scipy_w104_rerun", "results_multicore/cpu_scipy_w104",
                       "results_single/single_scipy_cpu"]
MAPS = {"gpu_pipeline_v3_mle": ("rem", "ind", "bz", "center"), "gpu_pipeline_v3_lse": ("rem",),
        "gpu_pipeline_v2_mle": ("rem",), "cpu_scipy_1": ("rem",), "orig_gpufit": ("rem",)}
AHYP_MHZ = 2.158
OUTLIER_MHZ = 0.5


def library_stage_times(info: dict, log: Path) -> dict:
    text = log.read_text() if log.exists() else ""
    m = re.search(r"MATLAB data loaded in ([0-9.]+)s", text)
    read_mat = float(m.group(1)) if m else float("nan")
    backend = sum(float(x) for x in re.findall(r"Fit finished in ([0-9.]+) seconds", text))
    t = info["timings"]
    return dict(read_mat=read_mat, preprocess=t["load_and_preprocess_s"] - read_mat,
                fit_other=t["fit_odmr_s"] - backend, backend_fit=backend,
                b111_bz=t["b111_s"] + t.get("magnetic_map_s", 0.0), total=t["total_s"])


def pipeline_stage_times(s: dict) -> dict:
    """GPU-pipeline stages in the library runs' categories; untimed glue counts as 'other'."""
    b111_bz = s["b111"] + s.get("bxyz", 0.0)
    load = s["read"] + s["preprocess"] + s.get("wait_images", 0.0)
    return dict(read_mat=s["read"], preprocess=load - s["read"],
                fit_other=s["total"] - load - s["backend_fit"] - b111_bz,
                backend_fit=s["backend_fit"], b111_bz=b111_bz, total=s["total"],
                stages=s)


def run_entry(stem: Path) -> dict:
    info = json.loads(stem.with_suffix(".json").read_text())
    if info.get("pipeline") == "gpu_resident":
        st = pipeline_stage_times(info["stage_timings_cold"])
        st["warm_total"] = [w["total"] for w in info["stage_timings_warm"]]
    else:
        st = library_stage_times(info, stem.with_suffix(".log"))
    estimator = info["fit_settings"]["estimator"] if info["backend"] == "gpufit" else "LSE"
    return dict(st, stem=str(stem), backend=info["backend"], estimator=estimator,
                torch_threads=info.get("torch_threads"), scipy_workers=info.get("scipy_workers", 1),
                fit_state_counts=info["fit_state_counts"], pipeline=info.get("pipeline", "qdmpy-core"))


def pick(work: Path, stems: list[str]) -> list[Path]:
    return [work / s for s in stems if (work / s).with_suffix(".json").exists()]


def qdmlab_reference(sample: Path, centers_mhz: np.ndarray) -> dict:
    """QDMlab 1x1 B111 maps [uT] and a per-pixel class of disagreement with them.

    class 0 = agrees (all four resonance centres within 0.5 MHz), 1 = disagrees otherwise,
    2 = at least one centre off by ~one 14N hyperfine spacing (2.158 +- 0.3 MHz).
    """
    import scipy.io as sio

    qdir = sample / "1x1Binned"
    b = sio.loadmat(qdir / "B111dataToPlot.mat")
    q = [sio.loadmat(qdir / f"run_0000{p}.matdeltaBFit.mat") for p in (0, 1)]
    diff = np.stack([centers_mhz[p, f] - q[p][f"Resonance{f + 1}"] * 1e3 for p in (0, 1) for f in (0, 1)])
    absd = np.where(np.isfinite(diff), np.abs(diff), 0.0)
    dis = absd.max(axis=0) > OUTLIER_MHZ
    hf = np.any(np.abs(absd - AHYP_MHZ) < 0.3, axis=0) & dis
    cls = np.zeros(dis.shape, np.uint8)
    cls[dis] = 1
    cls[hf] = 2
    return dict(qdmlab_rem=(b["B111ferro"] * 100).astype(np.float32),
                qdmlab_ind=(-b["B111para"] * 100).astype(np.float32), gpu_vs_qdmlab_class=cls)


def main() -> None:
    work, sample, outp = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    out = {"led": np.loadtxt(sample / "LED.csv").astype(np.float32)}
    timings, chosen = {}, {}
    for name, stems in RUNS.items():
        found = pick(work, stems)
        if not found:
            continue
        entries = [run_entry(s) for s in found[:3] if name.startswith("gpu_pipeline")] or [run_entry(found[0])]
        entries.sort(key=lambda e: e["total"])
        timings[name] = entries[len(entries) // 2]
        timings[name]["cold_totals"] = [e["total"] for e in entries]
        chosen[name] = Path(timings[name]["stem"])
    torch_runs = [run_entry(s) for s in pick(work, CPU_TORCH)]
    if torch_runs:
        best = min(torch_runs, key=lambda e: e["total"])
        timings["cpu_torch_best"] = best
    timings["_scaling"] = [run_entry(s) for s in pick(work, SCALING)]

    for name, kinds in MAPS.items():
        if name not in chosen:
            continue
        r = np.load(chosen[name].with_suffix(".npz"))
        if "rem" in kinds:
            out[f"{name}__rem"] = r["b111_remanent"][::-1].astype(np.float32)
        if "ind" in kinds:
            out[f"{name}__ind"] = r["b111_induced"][::-1].astype(np.float32)
        if "bz" in kinds:
            out[f"{name}__bz"] = r["bz"][::-1].astype(np.float32)
        if "center" in kinds:
            out[f"{name}__center"] = (r["p_center"][..., ::-1, :] * 1e3).astype(np.float32)  # MHz
        out["pixel_spacing"] = np.float64(r["pixel_spacing"])
    if (sample / "1x1Binned").is_dir() and "gpu_pipeline_v3_mle__center" in out:
        out.update(qdmlab_reference(sample, out["gpu_pipeline_v3_mle__center"]))
    out["timings_json"] = np.array(json.dumps(timings))
    np.savez_compressed(outp, **out)
    print(outp, sorted(k for k in out if k != "timings_json"))
    print(json.dumps({k: v for k, v in timings.items() if k != "_scaling"}, indent=1))


if __name__ == "__main__":
    main()
