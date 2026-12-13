#!/usr/bin/env python
"""Real-data extracts for the poster figures (runs on the server, venv qdmpy-gpu-v3).

usage: poster_data.py SAMPLE_DIR V3_RESULT_NPZ FINAL_DATA_NPZ OUT_NPZ

Writes:
  freq_ghz (2, 51); median_spectra (2 pol, 2 range, 51) of the preprocessed data;
  examples: for a well-fitted pixel and for a pixel whose fit locked onto a 14N hyperfine
    side dip (class 2 in FINAL_DATA_NPZ): its preprocessed spectrum, the qdmpy fit curve on a
    dense axis, the qdmpy centre and QDMlab's centre for that (pol, range);
  iterations histograms of the GPU fit (MLE default settings and LSE), both ranges.
Pixel coordinates in OUT are display rows (y flipped like LED.csv / QDMlab).
"""
import sys

import numpy as np
import scipy.io as sio
import torch

import qdmpy
from qdmpy.fitting.constraints import constraint_type_indices, constraints_to_array
from qdmpy.fitting.manager import FitManager
from qdmpy.fitting.models import ModelRegistry
from qdmpy.gpu.fit import fit_on_device
from qdmpy.gpu.guess import guess_model, guess_parameters
from qdmpy.gpu.matio import load_run_files
from qdmpy.gpu.preprocess import preprocess
from qdmpy.gpu.stats import pixel_medians

AHYP_MHZ = 2.158


def main() -> None:
    sample, v3_path, final_path, out_path = sys.argv[1:5]
    stack = load_run_files(f"{sample}")
    freq = stack.freq_ghz
    data = preprocess(stack.data, bin_factor=1, normalize=True, fluorescence_correction_factor=0.2)
    del stack
    n_pol, n_range, h, w, n_freq = data.shape
    flat = data.reshape(n_pol, n_range, h * w, n_freq)
    _, med = pixel_medians(flat)
    out = {"freq_ghz": freq, "median_spectra": med.cpu().numpy()}

    v3 = np.load(v3_path)
    names = ("center", "width", "contrast_0", "contrast_1", "contrast_2", "offset")
    params = np.stack([v3[f"p_{n}"] for n in names], axis=-1)  # (pol, range, y, x, 6), qdmpy rows
    fin = np.load(final_path)
    cls = fin["gpu_vs_qdmlab_class"]
    q = [sio.loadmat(f"{sample}/1x1Binned/run_0000{p}.matdeltaBFit.mat") for p in (0, 1)]
    q_center = np.stack([np.stack([q[p][f"Resonance{f + 1}"] for f in (0, 1)]) for p in (0, 1)]) * 1e3
    ours = params[..., 0][:, :, ::-1, :] * 1e3  # MHz, display rows
    diff = ours - q_center

    model = ModelRegistry.get("ESR14N")
    dense = np.stack([np.linspace(f[0], f[-1], 600) for f in freq])

    def example(tag: str, p: int, f: int, yd: int, x: int) -> None:
        yq = h - 1 - yd
        spec = data[p, f, yq, x].cpu().numpy()
        prm = params[p, f, yq, x].astype(np.float64)
        out[f"{tag}_spectrum"] = spec
        out[f"{tag}_curve"] = model.func(dense[f], prm[np.newaxis])[0]
        out[f"{tag}_meta"] = np.array([p, f, yd, x, ours[p, f, yd, x], q_center[p, f, yd, x]])

    good = np.argwhere((cls == 0) & (np.abs(diff).max(axis=(0, 1)) < 0.05))
    good = good[np.argmin(np.abs(good[:, 0] - 900) + np.abs(good[:, 1] - 1500))]
    example("good", 0, 0, int(good[0]), int(good[1]))
    off = np.abs(np.abs(diff) - AHYP_MHZ).reshape(n_pol * n_range, h, w)
    best = off.min(axis=0)
    hf = np.argwhere((cls == 2) & (best < 0.1))
    hf = hf[np.argmin(np.abs(hf[:, 0] - 600) + np.abs(hf[:, 1] - 300))]
    pf = int(np.argmin(off[:, hf[0], hf[1]]))
    example("sidedip", pf // n_range, pf % n_range, int(hf[0]), int(hf[1]))
    out["class_counts"] = np.bincount(cls.ravel(), minlength=3)

    model_obj = guess_model(flat)
    freq64 = torch.as_tensor(freq, dtype=torch.float64, device="cuda")
    for estimator in ("MLE", "LSE"):
        settings = qdmpy.get_settings().model_copy(deep=True)
        settings.fit.estimator = estimator
        manager = FitManager(model_name=model_obj.name, settings=settings, backend="gpufit")
        hist = []
        for r in range(n_range):
            x = flat[:, r]
            init = guess_parameters(model_obj, x, freq64[r]).reshape(-1, model_obj.n_parameters)
            c = manager._effective_constraints_for_range(manager.constraints, freq[r])
            fit = fit_on_device(
                x.reshape(-1, n_freq), freq64[r], init,
                constraint_row=constraints_to_array(c, 1, model_obj.parameter_names)[0],
                constraint_types=constraint_type_indices(c, model_obj.parameter_names),
                model_id=model_obj.model_id, options=manager._backend_options)
            it = fit.iterations.cpu().numpy()
            hist.append(np.bincount(it))
        width = max(len(a) for a in hist)
        out[f"iterations_{estimator}"] = np.stack([np.pad(a, (0, width - len(a))) for a in hist])
    np.savez_compressed(out_path, **out)
    print({k: v.shape for k, v in out.items()})
    print("good", out["good_meta"], "sidedip", out["sidedip_meta"], "classes", out["class_counts"])


if __name__ == "__main__":
    main()
