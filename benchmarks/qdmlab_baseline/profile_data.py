#!/usr/bin/env python
"""Profiler extracts for the poster (runs on the server; reads existing reports, no GPU needed).

usage: profile_data.py STOCK_NSYS_SQLITE MODIFIED_NSYS_SQLITE NCU_STOCK NCU_MODIFIED NCU_SASS_CSV OUT_NPZ

STOCK_NSYS_SQLITE / MODIFIED_NSYS_SQLITE: `nsys export --type sqlite` of a whole pipeline run with
  the stock and the modified Gpufit. Only Gpufit kernels are kept. LM iterations are delimited by
  `cuda_evaluate_iteration` (launched once per iteration in both libraries); a Gpufit chunk starts
  where the iteration time jumps by more than CHUNK_JUMP over the previous iteration and exceeds
  CHUNK_MIN_MS (tail iterations of the active-set library jitter at ~0.1 ms).
NCU_STOCK / NCU_MODIFIED: ncu reports of the evaluation kernels of the first LM launches on the same
  inputs (run_profilers_poster.sh): stock Gpufit's five kernels and the modified library's fused
  kernel. The second launch set (iteration 1, every fit still active) is compared.
NCU_SASS_CSV: `ncu --page source --csv --print-source sass` of the fused kernel.

Writes, per library L in (stock, modified):
  L_iter_ms: per-iteration GPU time (ms) of every chunk, concatenated; L_chunk_len: iterations per
  chunk; L_chunk_fits: fits per chunk (from the solver kernel's grid); L_kernel: (n, 4) array of
  chunk index, start_ms, end_ms (from that chunk's start) and group id of every Gpufit kernel;
  L_group_s: total seconds per kernel group over the whole run;
  groups: names of the kernel groups;
  ncu_eval_kernels: stock evaluation kernel names; ncu_eval_stock: (5, 2) ms and DRAM GB (read +
  write) per kernel; ncu_eval_modified: (2,) the same for the fused kernel; ncu_eval_fits: fits;
  ncu_stall: (n_instructions, 4) warp-state samples per SASS instruction (address order), summed into
  the stall groups ncu_stall_groups (see STALL_GROUPS).
"""
import csv
import sqlite3
import subprocess
import sys

import numpy as np

NCU = "/opt/nvidia/nsight-compute/2026.2.0/ncu"
CHUNK_JUMP = 3.0
CHUNK_MIN_MS = 1.0
GROUPS = ["evaluate", "solve", "other"]
EVALUATE = {"cuda_calc_curve_values", "cuda_calculate_chi_squares", "cuda_check_fit_improvement",
            "cuda_calculate_gradients", "cuda_calculate_hessians", "cuda_evaluate_fits"}
SOLVE = {"cuda_gaussjordan", "cuda_gaussjordan_per_fit"}
# warp stall reasons of ncu's source page, grouped; every other reason goes to "other"
STALL_GROUPS = {"global": ("stall_long_sb",),                     # waiting for a global/local load
                "shared": ("stall_short_sb", "stall_mio"),         # shared memory, shuffles, MUFU
                "issue": ("stall_selected", "stall_not_selected")}  # issuing, or eligible but not picked
STALL_GROUP_NAMES = ["global", "shared", "issue", "other"]


def group(name: str) -> int:
    return 0 if name in EVALUATE else 1 if name in SOLVE else 2


def nsys(path: str) -> dict:
    c = sqlite3.connect(path)
    rows = c.execute("""select k.start, k.end, s.value, k.gridX * k.gridY * k.gridZ, k.blockX
                        from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName
                        order by k.start""").fetchall()
    rows = [r for r in rows if r[2].startswith("cuda_") or r[2] == "compact_active_fits_kernel"]
    start = np.array([r[0] for r in rows], dtype=np.int64)
    end = np.array([r[1] for r in rows], dtype=np.int64)
    name = [r[2] for r in rows]
    ev = np.array([i for i, n in enumerate(name) if n == "cuda_evaluate_iteration"])
    # time of each iteration: from the end of the previous iteration (or the chunk's first kernel)
    prev_end = np.concatenate([[start[0]], end[ev[:-1]]])
    it_ms = (end[ev] - prev_end) / 1e6
    # the first iteration after a chunk boundary also contains the host-side gap; measure it from
    # its own first kernel instead
    chunk_first = [0]
    for k in range(1, len(ev)):
        if it_ms[k] > CHUNK_JUMP * it_ms[k - 1] and it_ms[k] > CHUNK_MIN_MS:
            chunk_first.append(k)
    first_kernel = []
    for k in chunk_first:
        lo = end[ev[k - 1]] if k else -1  # the chunk begins with its first evaluation kernel
        first_kernel.append(next(i for i in range(len(name)) if start[i] > lo and name[i] in EVALUATE))
        it_ms[k] = (end[ev[k]] - start[first_kernel[-1]]) / 1e6
    bounds = [*chunk_first, len(ev)]
    chunk_len = np.diff(bounds)
    # fits per chunk: the first solver launch of the chunk covers every fit (stock: one block per
    # fit; per-fit solver: one thread per fit)
    chunk_fits = []
    for fk in first_kernel:
        j = next(i for i in range(fk, len(name)) if name[i] in SOLVE)
        grid, block = rows[j][3], rows[j][4]
        chunk_fits.append(grid if name[j] == "cuda_gaussjordan" else grid * block)
    kern = []
    for c, a in enumerate(first_kernel):
        b = ev[bounds[c + 1] - 1] + 1
        t0 = start[a]
        kern += [[c, (start[i] - t0) / 1e6, (end[i] - t0) / 1e6, group(name[i])] for i in range(a, b)]
    kern = np.array(kern)
    group_s = np.zeros(len(GROUPS))
    for s, e, n in zip(start, end, name):
        group_s[group(n)] += (e - s) / 1e9
    # iterations whose wall time is far above their kernel time (another context on the GPU, host stalls)
    busy = np.zeros(len(ev))
    for i in range(len(name)):
        k = np.searchsorted(end[ev], end[i])  # iteration this kernel belongs to
        if k < len(ev):
            busy[k] += (end[i] - start[i]) / 1e6
    stalled = int(np.sum(it_ms > 3 * busy + 0.2))
    print(path, "chunks", chunk_len.tolist(), "fits", chunk_fits, "group s", group_s.round(3),
          "iter total s", round(it_ms.sum() / 1e3, 3), "iterations with wall > 3x kernel time + 0.2 ms:", stalled)
    return {"iter_ms": it_ms, "chunk_len": chunk_len, "chunk_fits": np.array(chunk_fits),
            "kernel": kern, "group_s": group_s}


UNIT = {"ms": 1.0, "msecond": 1.0, "us": 1e-3, "usecond": 1e-3, "ns": 1e-6, "nsecond": 1e-6,
        "byte": 1e-9, "Kbyte": 1e-6, "Mbyte": 1e-3, "Gbyte": 1.0}  # -> ms, GB
N_POINTS = 51  # stock evaluation kernels run one thread per data point


def ncu_launches(rep: str) -> list[dict]:
    """Per launch: kernel base name, ms, DRAM GB (read + write), grid and block size."""
    metrics = ["gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
               "launch__grid_size", "launch__block_size"]
    out = subprocess.run([NCU, "--import", rep, "--page", "raw", "--csv", "--metrics", ",".join(metrics)],
                         capture_output=True, text=True, check=True).stdout
    rows = list(csv.reader(out.splitlines()))
    h, units = rows[0], rows[1]
    col = {m: (h.index(m), UNIT.get(units[h.index(m)], 1.0)) for m in metrics}
    res = []
    for r in rows[2:]:
        g = {m: float(r[i].replace(",", "")) * u for m, (i, u) in col.items()}
        name = r[h.index("Kernel Name")].removeprefix("void ").split("(")[0].split("<")[0]
        res.append({"name": name, "ms": g["gpu__time_duration.sum"],
                    "gb": g["dram__bytes_read.sum"] + g["dram__bytes_write.sum"],
                    "threads": int(g["launch__grid_size"] * g["launch__block_size"])})
    return res


def ncu_compare(stock_rep: str, modified_rep: str) -> dict:
    stock = ncu_launches(stock_rep)
    names = [s["name"] for s in stock]
    second = names.index("cuda_calc_curve_values", names.index("cuda_calc_curve_values") + 1)
    it1 = stock[second:second + 5]  # iteration 1
    assert [s["name"] for s in it1] == ["cuda_calc_curve_values", "cuda_calculate_chi_squares",
                                        "cuda_check_fit_improvement", "cuda_calculate_gradients",
                                        "cuda_calculate_hessians"], [s["name"] for s in it1]
    fused = ncu_launches(modified_rep)[1]  # iteration 1 as well
    fits = fused["threads"] // 32  # one warp per fit
    assert fits == it1[0]["threads"] // N_POINTS, (fits, it1[0])
    print("ncu stock iteration 1:", [(s["name"], round(s["ms"], 2), round(s["gb"], 2)) for s in it1],
          "sum", round(sum(s["ms"] for s in it1), 2), "ms", round(sum(s["gb"] for s in it1), 2), "GB")
    print("ncu fused iteration 1:", round(fused["ms"], 2), "ms", round(fused["gb"], 2), "GB, fits", fits)
    return {"ncu_eval_kernels": np.array([s["name"] for s in it1]),
            "ncu_eval_stock": np.array([[s["ms"], s["gb"]] for s in it1]),
            "ncu_eval_modified": np.array([fused["ms"], fused["gb"]]), "ncu_eval_fits": np.array(fits)}


def ncu_sass(path: str) -> np.ndarray:
    with open(path) as f:
        rows = list(csv.reader(f))
    h, data = rows[1], rows[2:]  # row 0 is the kernel name
    reasons = [i for i, c in enumerate(h) if c.startswith("stall_") and "(Not Issued)" not in c]
    out = np.zeros((len(data), len(STALL_GROUP_NAMES)))
    for i in reasons:
        g = next((k for k, name in enumerate(STALL_GROUP_NAMES[:3]) if h[i] in STALL_GROUPS[name]), 3)
        out[:, g] += [float(r[i].replace(",", "") or 0) for r in data]
    total = h.index("Warp Stall Sampling (All Samples)")
    assert np.isclose(out.sum(), sum(float(r[total].replace(",", "") or 0) for r in data))
    print("ncu stall groups", dict(zip(STALL_GROUP_NAMES, (out.sum(axis=0) / out.sum()).round(3))))
    return out


def main() -> None:
    stock, modified, ncu_stock, ncu_modified, sass, out = sys.argv[1:7]
    res = {"groups": np.array(GROUPS), "ncu_stall_groups": np.array(STALL_GROUP_NAMES)}
    for key, path in (("stock", stock), ("modified", modified)):
        for k, v in nsys(path).items():
            res[f"{key}_{k}"] = v
    res.update(ncu_compare(ncu_stock, ncu_modified))
    res["ncu_stall"] = ncu_sass(sass)
    np.savez_compressed(out, allow_pickle=False, **res)
    print("wrote", out)


if __name__ == "__main__":
    main()
