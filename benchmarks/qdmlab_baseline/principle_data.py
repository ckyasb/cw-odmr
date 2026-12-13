#!/usr/bin/env python
"""One pixel's CW-ODMR spectra through the qdmpy-core computation, for the poster's principle figure
(runs on the server, venv qdmpy-gpu-v3, one GPU).

usage: principle_data.py SAMPLE_DIR V3_RESULT_NPZ ROW COL OUT_NPZ

ROW, COL: display row (y flipped like LED.csv / QDMlab) and column of the pixel; the poster uses
the well-fitted example of poster_data.py (900, 1500).
Writes:
  freq_ghz (2, 51);
  spectrum (2 pol, 2 range, 51): the pixel's preprocessed spectra;
  raw (2, 2, 51): the same spectra before preprocessing (camera counts);
  guess, fit (2, 2, 6): initial and fitted ESR14N parameters (center GHz, width GHz,
    contrast_0..2, offset), the fit refitted here for this pixel alone and checked bitwise
    against V3_RESULT_NPZ;
  iterations (2, 2): LM iterations of each of the four fits;
  b111 (2,): remanent and induced B111 of the pixel (uT) from V3_RESULT_NPZ.
"""
import sys

import numpy as np
import torch

import qdmpy
from qdmpy.fitting.constraints import constraint_type_indices, constraints_to_array
from qdmpy.fitting.manager import FitManager
from qdmpy.gpu.fit import fit_on_device
from qdmpy.gpu.guess import guess_model, guess_parameters
from qdmpy.gpu.matio import load_run_files
from qdmpy.gpu.preprocess import preprocess

NAMES = ("center", "width", "contrast_0", "contrast_1", "contrast_2", "offset")


def main() -> None:
    sample, v3_path, row, col, out_path = sys.argv[1:6]
    stack = load_run_files(sample)
    freq = stack.freq_ghz
    n_pol, n_range, h, w, n_freq = stack.data.shape
    y, x = h - 1 - int(row), int(col)  # qdmpy rows are flipped
    raw = stack.data[:, :, y, x].cpu().numpy()
    data = preprocess(stack.data, bin_factor=1, normalize=True, fluorescence_correction_factor=0.2)
    del stack
    flat = data.reshape(n_pol, n_range, h * w, n_freq)
    model = guess_model(flat)
    assert model.name == "ESR14N", model.name
    pix = y * w + x
    spectrum = flat[:, :, pix].cpu().numpy()

    v3 = np.load(v3_path)
    stored = np.stack([v3[f"p_{n}"][:, :, y, x] for n in NAMES], axis=-1)  # (pol, range, 6)
    settings = qdmpy.get_settings().model_copy(deep=True)  # library defaults: MLE
    manager = FitManager(model_name=model.name, settings=settings, backend="gpufit")
    freq64 = torch.as_tensor(freq, dtype=torch.float64, device="cuda")
    guess = np.zeros((n_pol, n_range, len(NAMES)), dtype=np.float32)
    fit = np.zeros_like(guess)
    iterations = np.zeros((n_pol, n_range), dtype=np.int64)
    for r in range(n_range):
        # guesses are per spectrum, so the whole image gives the same values as the pipeline
        init = guess_parameters(model, flat[:, r], freq64[r])[:, pix].contiguous()  # (pol, 6)
        c = manager._effective_constraints_for_range(manager.constraints, freq[r])
        res = fit_on_device(
            flat[:, r, pix].contiguous(), freq64[r], init,
            constraint_row=constraints_to_array(c, 1, model.parameter_names)[0],
            constraint_types=constraint_type_indices(c, model.parameter_names),
            model_id=model.model_id, options=manager._backend_options)
        guess[:, r] = init.cpu().numpy()
        fit[:, r] = res.parameters.cpu().numpy()
        iterations[:, r] = res.iterations.cpu().numpy()
    assert np.array_equal(fit, stored), (fit, stored)  # same bits as the whole-image run
    out = {"freq_ghz": freq, "spectrum": spectrum, "raw": raw, "guess": guess, "fit": fit,
           "iterations": iterations,
           "b111": np.array([v3["b111_remanent"][y, x], v3["b111_induced"][y, x]])}
    np.savez_compressed(out_path, **out)
    print("pixel (display row, col)", row, col, "guess\n", guess, "\nfit\n", fit, "\niterations", iterations,
          "\nb111 remanent, induced (uT)", out["b111"])


if __name__ == "__main__":
    main()
