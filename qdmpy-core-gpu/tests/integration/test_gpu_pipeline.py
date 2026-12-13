"""Integration tests: each qdmpy.gpu stage reproduces its CPU counterpart (QEP-075).

Every test feeds the GPU function and the CPU code it replaces the same synthetic input.
Order-independent operations (reading, medians, top-3, half-power search, the Gpufit
device interface) must agree bit for bit; float64 reductions within rounding.
"""

from __future__ import annotations

import importlib.util

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from qdmpy.exceptions import DataLoadError

_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_CUDA = _HAS_TORCH and __import__("torch").cuda.is_available()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.fitting,
    pytest.mark.skipif(not _HAS_CUDA, reason="Requires torch with a CUDA device"),
]

N_FREQ = 51
FREQ = np.stack([np.linspace(2.837, 2.850, N_FREQ), np.linspace(2.887, 2.900, N_FREQ)])


def _cuda(a: np.ndarray):
    import torch

    return torch.from_numpy(np.ascontiguousarray(a)).cuda()


def _synthetic_spectra(n_pixel: int, seed: int = 0) -> np.ndarray:
    """(2 pol, 2 frange, n_pixel, N_FREQ) ESR14N spectra with noise, a few NaN samples."""
    from qdmpy.fitting.models import ESR14N

    rng = np.random.default_rng(seed)
    model = ESR14N()
    out = np.empty((2, 2, n_pixel, N_FREQ))
    for p in range(2):
        for r in range(2):
            f = FREQ[r]
            params = np.column_stack(
                [
                    rng.uniform(f[10], f[-10], n_pixel),
                    rng.uniform(3e-4, 1e-3, n_pixel),
                    rng.uniform(0.005, 0.02, (n_pixel, 3)),
                    rng.uniform(-0.01, 0.01, n_pixel),
                ]
            )
            out[p, r] = model.func(f, params) + rng.normal(0, 1e-3, (n_pixel, N_FREQ))
    out[0, 0, 3, 7] = np.nan
    return out


def test_medians_match_numpy() -> None:
    from qdmpy.gpu.stats import median, nanmedian

    rng = np.random.default_rng(1)
    for n in (10, 11):
        x = rng.normal(size=(3, n, 4))
        x[0, 2, 1] = np.nan
        x[1, :, 2] = np.nan
        assert_array_equal(median(_cuda(x), dim=1).cpu().numpy(), np.median(x, axis=1))
        with np.errstate(invalid="ignore"), pytest.warns(RuntimeWarning):
            ref = np.nanmedian(x, axis=1)
        assert_array_equal(nanmedian(_cuda(x), dim=1).cpu().numpy(), ref)


def test_selected_medians_match_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The sample-bracket selection path (forced on these inputs) is exact: NaN, ties."""
    from qdmpy.gpu import stats

    monkeypatch.setattr(stats, "_SELECT_MIN_SIZE", 1000)
    selections = []
    select = stats._selected_middle_mean

    def spy(*args: object) -> object:
        out = select(*args)
        selections.append(out is not None)
        return out

    monkeypatch.setattr(stats, "_selected_middle_mean", spy)
    rng = np.random.default_rng(5)
    x = rng.normal(size=(3, 400_000, 4))
    x[0, ::7, 1] = np.nan
    x[1, :, 2] = np.nan  # all-NaN slice
    x[2, :, 3] = np.round(x[2, :, 3], 3)  # ties around the median
    with np.errstate(invalid="ignore"), pytest.warns(RuntimeWarning):
        ref_nan = np.nanmedian(x, axis=1)
    assert_array_equal(stats.nanmedian(_cuda(x), dim=1).cpu().numpy(), ref_nan)
    assert_array_equal(stats.median(_cuda(x), dim=1).cpu().numpy(), np.median(x, axis=1))
    nan_spectra, spectra = stats.pixel_medians(_cuda(x[np.newaxis]))
    assert_array_equal(nan_spectra.cpu().numpy()[0], ref_nan)
    assert_array_equal(spectra.cpu().numpy()[0], np.median(x, axis=1))
    assert selections
    assert all(selections)

    x[:, :200_001, 0] = 0.5  # median inside a long run of equal values: falls back to sorting
    assert_array_equal(stats.median(_cuda(x), dim=1).cpu().numpy(), np.median(x, axis=1))


def test_top3_contrast_matches_topk() -> None:
    import torch

    from qdmpy.gpu.guess import top3_contrast

    rng = np.random.default_rng(6)
    x = rng.normal(1.0, 0.01, (2, 300, N_FREQ))
    x[0, 5, ::3] = np.nan
    x[1, 7, :] = np.round(x[1, 7, :], 2)  # ties among the extremes
    xt = _cuda(x)
    nan = torch.isnan(xt)
    top = torch.topk(torch.where(nan, float("-inf"), xt), 3, dim=-1).values
    low = torch.topk(torch.where(nan, float("inf"), xt), 3, dim=-1, largest=False).values
    third = torch.tensor(3.0, dtype=torch.float64, device="cuda")
    mx = (top[..., 0] + top[..., 1] + top[..., 2]) / third
    mn = (low[..., 0] + low[..., 1] + low[..., 2]) / third
    ref = torch.where(mx == 0.0, 0.0, torch.abs((mx - mn) / mx))
    assert torch.equal(top3_contrast(xt), ref)


def test_preprocess_matches_processors() -> None:
    from qdmpy.gpu.preprocess import preprocess
    from qdmpy.odmr.data import ODMRData
    from qdmpy.odmr.processors import FluorescenceCorrectionProcessor, NormalizationProcessor

    spectra = 1000.0 * (1.0 + _synthetic_spectra(36)[:, :, :, :])
    spectra[0, 0, 3, 7] = 1000.0
    data = ODMRData.from_numpy(spectra, (6, 6), FREQ * 1e9)
    for proc in (NormalizationProcessor(), FluorescenceCorrectionProcessor(correction_factor=0.2)):
        data = proc.process(data)
    gpu = preprocess(
        _cuda(spectra.reshape(2, 2, 6, 6, N_FREQ)),
        bin_factor=1,
        normalize=True,
        fluorescence_correction_factor=0.2,
    )
    assert_allclose(gpu.cpu().numpy(), data.data.values, rtol=0, atol=1e-14)


def test_binning_matches_coarsen() -> None:
    from qdmpy.gpu.preprocess import bin_spatial
    from qdmpy.odmr.data import ODMRData
    from qdmpy.odmr.processors import BinningProcessor

    spectra = _synthetic_spectra(49)
    data = BinningProcessor(bin_factor=3).process(ODMRData.from_numpy(spectra, (7, 7), FREQ * 1e9))
    gpu = bin_spatial(_cuda(spectra.reshape(2, 2, 7, 7, N_FREQ)), 3)
    assert_allclose(gpu.cpu().numpy(), data.data.values, rtol=1e-15)


def test_model_detection_and_guesses_match_cpu() -> None:
    import torch

    from qdmpy.fitting.guess import guess_model as cpu_guess_model
    from qdmpy.fitting.guesser import ParameterGuesser
    from qdmpy.gpu.guess import guess_model, guess_parameters

    flat = _synthetic_spectra(500)
    flat[0, 0, 3, 7] = 1.0  # absorption_centroid is numba fastmath: NaN behaviour is undefined
    model = cpu_guess_model(flat)
    assert guess_model(_cuda(flat)).name == model.name
    freq = torch.as_tensor(FREQ, device="cuda")
    for r in range(2):
        ref = ParameterGuesser(model, FREQ[r : r + 1]).guess(flat[:, r : r + 1])[:, 0]
        got = guess_parameters(model, _cuda(flat[:, r]), freq[r]).cpu().numpy()
        assert got.dtype == np.float32
        assert_allclose(got, ref, rtol=2e-7, atol=0)  # one float32 ulp at most
        assert np.mean(got == ref) > 0.999


def test_b111_and_bxyz_match_cpu() -> None:
    from qdmpy.fitting.result import FitResult
    from qdmpy.gpu.field import b111_maps, reconstruct_bxyz
    from qdmpy.magnetic_map import _reconstruct_bxyz

    rng = np.random.default_rng(2)
    center = np.stack(
        [
            np.stack([rng.uniform(2.84, 2.85, (20, 30)), rng.uniform(2.89, 2.90, (20, 30))])
            for _ in range(2)
        ]
    ).astype(np.float32)
    ref = FitResult(
        parameters={"center": center},
        scan_dimensions=(20, 30),
        pixel_spacing=1e-6,
        model_name="ESR14N",
    )
    rem, ind = b111_maps(_cuda(center))
    assert_array_equal(rem.cpu().numpy(), ref.b111_remanent)
    assert_array_equal(ind.cpu().numpy(), ref.b111_induced)
    axis = (0.0, 0.8164966, 0.5773503)
    for got, want in zip(
        reconstruct_bxyz(rem, 1e-6, axis, 1e-30),
        _reconstruct_bxyz(ref.b111_remanent, 1e-6, axis, 1e-30),
        strict=True,
    ):
        assert_allclose(got.cpu().numpy(), want, rtol=0, atol=1e-9 * np.abs(want).max())


def test_device_gpufit_matches_host_interface() -> None:
    pytest.importorskip("pygpufit")
    import pygpufit.gpufit as gf
    import torch

    from qdmpy.fitting.backends import ESTIMATOR_ID, FitBackendOptions
    from qdmpy.fitting.guesser import ParameterGuesser
    from qdmpy.fitting.models import ESR14N
    from qdmpy.gpu.fit import fit_on_device

    model = ESR14N()
    flat = _synthetic_spectra(2000)
    flat[0, 0, 3, 7] = 1.0
    data = np.ascontiguousarray(flat[:, 0].reshape(-1, N_FREQ), dtype=np.float32)
    init = ParameterGuesser(model, FREQ[:1]).guess(flat[:, :1])[:, 0].reshape(-1, 6)
    row = np.array([2.8, 2.9, 1e-4, 5e-3, 3e-3, 0, 3e-3, 0, 3e-3, 0, 0, 0], dtype=np.float64)
    types = np.array([3, 3, 1, 1, 1, 0], dtype=np.int32)
    opts = FitBackendOptions()
    host = gf.fit_constrained(
        data=data,
        user_info=FREQ[0].astype(np.float32),
        constraints=np.tile(row, (len(data), 1)).astype(np.float32),
        constraint_types=types,
        initial_parameters=init,
        weights=None,
        model_id=model.model_id,
        max_number_iterations=opts.max_number_iterations,
        tolerance=opts.tolerance,
        estimator_id=ESTIMATOR_ID[opts.estimator],
    )
    dev = fit_on_device(
        _cuda(data),
        torch.as_tensor(FREQ[0], device="cuda"),
        _cuda(init),
        constraint_row=row,
        constraint_types=types,
        model_id=model.model_id,
        options=opts,
    )
    assert_array_equal(dev.parameters.cpu().numpy(), host[0])
    assert_array_equal(dev.states.cpu().numpy(), host[1])
    assert_array_equal(dev.chi2.cpu().numpy(), host[2])
    assert_array_equal(dev.iterations.cpu().numpy(), host[3])


def _write_run_file(path, stacks: list[np.ndarray], rows: int, cols: int, chunk_rows: int) -> None:
    """Minimal MATLAB v7.3 run file: what MatlabLoader reads, with MATLAB_class attributes."""
    with h5py.File(path, "w", userblock_size=512) as f:
        for i, stack in enumerate(stacks, start=1):
            d = f.create_dataset(
                f"imgStack{i}",
                data=stack,
                chunks=(chunk_rows, stack.shape[1]),
                compression="gzip",
                compression_opts=3,
            )
            d.attrs["MATLAB_class"] = np.bytes_("double")
        scalars = {"imgNumRows": rows, "imgNumCols": cols, "numFreqs": N_FREQ}
        for key, value in scalars.items():
            f.create_dataset(key, data=np.array([[float(value)]])).attrs["MATLAB_class"] = (
                np.bytes_("double")
            )
        freq = f.create_dataset("freqList", data=(FREQ.reshape(-1, 1) * 1e9))
        freq.attrs["MATLAB_class"] = np.bytes_("double")


@pytest.mark.data_loading
def test_gpu_reader_matches_matlab_loader(tmp_path) -> None:
    from qdmpy.gpu.matio import load_run_files, nvcomp_available
    from qdmpy.odmr.io import MatlabLoader

    if not nvcomp_available():
        pytest.skip("nvCOMP not installed")
    rows, cols = 6, 16
    rng = np.random.default_rng(3)
    for pol in range(2):
        stacks = [rng.normal(1000, 5, (rows * cols, N_FREQ)) for _ in range(2)]
        _write_run_file(tmp_path / f"run_0000{pol}.mat", stacks, rows, cols, chunk_rows=8)
    ref = MatlabLoader(str(tmp_path)).load()
    got = load_run_files(tmp_path)
    assert_array_equal(got.data.cpu().numpy(), ref.values)
    assert_array_equal(got.freq_ghz, ref.coords["freq_ghz"].values)


@pytest.mark.data_loading
def test_gpu_reader_pipelines_small_batches(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Many batches through a two-buffer ring give the same array as MatlabLoader."""
    from qdmpy.gpu import matio
    from qdmpy.odmr.io import MatlabLoader

    if not matio.nvcomp_available():
        pytest.skip("nvCOMP not installed")
    monkeypatch.setattr(matio, "_BATCH_CHUNKS", 3)
    monkeypatch.setattr(matio, "_FIRST_BATCH_CHUNKS", 2)
    monkeypatch.setattr(matio, "_HOST_BUFFERS", 2)
    rows, cols = 6, 16
    rng = np.random.default_rng(4)
    for pol in range(2):
        stacks = [rng.normal(1000, 5, (rows * cols, N_FREQ)) for _ in range(2)]
        _write_run_file(tmp_path / f"run_0000{pol}.mat", stacks, rows, cols, chunk_rows=8)
    ref = MatlabLoader(str(tmp_path)).load()
    assert_array_equal(matio.load_run_files(tmp_path).data.cpu().numpy(), ref.values)


@pytest.mark.data_loading
def test_gpu_reader_rejects_chunks_straddling_rows(tmp_path) -> None:
    from qdmpy.gpu.matio import load_run_files, nvcomp_available

    if not nvcomp_available():
        pytest.skip("nvCOMP not installed")
    stacks = [np.ones((6 * 16, N_FREQ)) for _ in range(2)]
    _write_run_file(tmp_path / "run_00000.mat", stacks, 6, 16, chunk_rows=12)
    with pytest.raises(DataLoadError, match="straddle"):
        load_run_files(tmp_path)
