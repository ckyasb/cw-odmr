"""End-to-end GPU-resident pipeline: ``qdmpy.load(...).fit_odmr(backend='gpufit')`` on one GPU.

The raw stack is inflated on the GPU and stays there through preprocessing, model
detection, initial guesses, the Gpufit fit, B111 and the Bx/By/Bz reconstruction. Only
small things touch the host: four median spectra for peak counting, the reference images
(parsed on a worker thread while the GPU works), and the final maps.
"""

from __future__ import annotations

import dataclasses
import datetime
import os
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import xarray as xr
from loguru import logger

from qdmpy.exceptions import DataLoadError, ModelNotFoundError
from qdmpy.fitting.constraints import constraint_type_indices, constraints_to_array
from qdmpy.fitting.manager import FitManager
from qdmpy.fitting.models import Model, ModelRegistry
from qdmpy.fitting.result import FitResult
from qdmpy.gpu.field import b111_maps, reconstruct_bxyz
from qdmpy.gpu.fit import DeviceFitOutput, fit_on_device
from qdmpy.gpu.guess import guess_model, guess_parameters
from qdmpy.gpu.matio import load_run_files, nvcomp_available
from qdmpy.gpu.preprocess import preprocess
from qdmpy.gpu.stats import median, pixel_medians
from qdmpy.magnetic_map import MagneticMap
from qdmpy.result import QDMResult
from qdmpy.settings import QDMpySettings, get_settings


@dataclass
class StageTimes:
    """Wall-clock seconds per stage; each stage ends with a CUDA synchronize."""

    seconds: dict[str, float] = field(default_factory=dict)

    def run[T](self, name: str, fn: Callable[[], T]) -> T:
        """Run ``fn`` and add its synchronized wall time to stage ``name``."""
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        self.add(name, time.perf_counter() - start)
        return out

    def add(self, name: str, seconds: float) -> None:
        """Add ``seconds`` to stage ``name``."""
        self.seconds[name] = self.seconds.get(name, 0.0) + seconds


@dataclass
class _Deferred[T]:
    """A job submitted to a worker when ``start`` is called (or when its result is needed)."""

    pool: ThreadPoolExecutor
    job: Callable[[], T]
    future: Future[T] | None = None

    def start(self: _Deferred[T]) -> Future[T]:
        """Submit the job if it has not been submitted yet."""
        if self.future is None:
            self.future = self.pool.submit(self.job)
        return self.future

    def result(self: _Deferred[T]) -> T:
        """Start the job if needed and wait for its result."""
        return self.start().result()


@dataclass(frozen=True)
class GpuPipelineOutput:
    """The QDMResult plus per-stage timings."""

    result: QDMResult
    timings: dict[str, float]


@dataclass(frozen=True)
class LoadRequest:
    """``qdmpy.load`` options as the caller gave them; None means "not given".

    ``fluorescence_correction`` follows ``qdmpy.load``: None disables the correction and
    ``'default'`` means "metadata file, else 0.2".
    """

    bin_factor: int | None = None
    model: str | None = None
    pixel_spacing: float | None = None
    normalize: bool | None = None
    fluorescence_correction: float | str | None = "default"


@dataclass(frozen=True)
class PipelineOptions:
    """Loading/preprocessing options, resolved like ``qdmpy.load`` resolves them."""

    bin_factor: int
    model: str
    pixel_spacing: float
    normalize: bool
    fluorescence_correction: float | None

    @classmethod
    def resolve(cls, folder: Path, request: LoadRequest) -> PipelineOptions:
        """Given value, else ``[acquisition]`` in the folder's metadata file, else default."""
        from qdmpy.io import load_metadata_toml

        acq = load_metadata_toml(folder).get("acquisition", {})

        def pick[T](name: str, cast: Callable[[Any], T], default: T) -> T:
            given = getattr(request, name)
            return given if given is not None else cast(acq.get(name, default))

        fc = request.fluorescence_correction
        if fc == "default":
            fc = acq.get("fluorescence_correction", 0.2)
        return cls(
            bin_factor=pick("bin_factor", int, 1),
            model=pick("model", str, "auto"),
            pixel_spacing=pick("pixel_spacing", float, 4e-6),
            normalize=pick("normalize", bool, True),
            fluorescence_correction=float(fc) if fc is not None else None,
        )


def _load_raw(folder: Path, device: torch.device) -> tuple[torch.Tensor, np.ndarray]:
    if nvcomp_available():
        try:
            stack = load_run_files(folder, device)
        except DataLoadError as e:
            logger.warning("GPU .mat decoding unavailable ({}); using MatlabLoader", e)
        else:
            return stack.data, stack.freq_ghz
    from qdmpy.odmr.io import MatlabLoader

    loaded = MatlabLoader(str(folder)).load()
    data = torch.from_numpy(np.ascontiguousarray(loaded.values)).to(device)
    return data, loaded.coords["freq_ghz"].values


def _load_images(folder: Path, scan_dimensions: tuple[int, int]) -> tuple[Any, Any]:
    from qdmpy.io import get_image
    from qdmpy.measurement_workflows import _load_image_or_zeros

    files = os.listdir(folder)
    common = {"scan_dimensions": scan_dimensions, "image_loader": get_image}
    light = _load_image_or_zeros(
        folder, files, kinds=("light", "led"), image_label="light/led", **common
    )
    laser = _load_image_or_zeros(folder, files, kinds=("laser",), image_label="laser", **common)
    return light, laser


def _resolve_model(name: str, flat: torch.Tensor, median_spectra: torch.Tensor) -> Model:
    if name == "auto":
        return guess_model(flat, median_spectra)
    try:
        return ModelRegistry.get(name.upper())
    except KeyError as e:
        msg = f"Unknown model: {name}. Choose from: {list(ModelRegistry.all())}"
        raise ModelNotFoundError(msg) from e


def _read_and_preprocess(
    folder: Path, device: torch.device, opts: PipelineOptions, times: StageTimes
) -> tuple[torch.Tensor, np.ndarray]:
    raw, freq_ghz = times.run("read", partial(_load_raw, folder, device))
    data = times.run(
        "preprocess",
        partial(
            preprocess,
            raw,
            bin_factor=opts.bin_factor,
            normalize=opts.normalize,
            fluorescence_correction_factor=opts.fluorescence_correction,
        ),
    )
    return data, freq_ghz


def _guess_ranges(
    flat: torch.Tensor,
    freq: torch.Tensor,
    model: Model,
    times: StageTimes,
    *,
    median_spectra: torch.Tensor,
) -> list[torch.Tensor]:
    """Initial parameters for every frequency range, as ``ParameterGuesser`` makes them."""
    return [
        times.run(
            "guess",
            partial(guess_parameters, model, flat[:, r], freq[r], median_spectra[:, r]),
        )
        for r in range(flat.shape[1])
    ]


def _fit_ranges(
    flat: torch.Tensor,
    freq: torch.Tensor,
    model: Model,
    manager: FitManager,
    times: StageTimes,
    *,
    initials: list[torch.Tensor],
    on_first_fit: Callable[[], object],
) -> list[DeviceFitOutput]:
    """Fit each frequency range, as ``FitManager._fit_all_franges`` does."""
    n_freq = flat.shape[-1]
    outputs = []
    for irange, initial in enumerate(initials):
        f = freq[irange]
        logger.info(
            "Fitting frequency range {} from {:.3f}-{:.3f} GHz",
            irange,
            float(f.min()),
            float(f.max()),
        )
        constraints = manager._effective_constraints_for_range(manager.constraints, f.cpu().numpy())
        out = fit_on_device(
            flat[:, irange].reshape(-1, n_freq),
            f,
            initial.reshape(-1, model.n_parameters),
            constraint_row=constraints_to_array(constraints, 1, model.parameter_names)[0],
            constraint_types=constraint_type_indices(constraints, model.parameter_names),
            model_id=model.model_id,
            options=manager._backend_options,
            on_start=on_first_fit if irange == 0 else None,
        )
        times.add("backend_fit", out.execution_time)
        logger.info("Fit finished in {:.2f} seconds", out.execution_time)
        outputs.append(out)
    return outputs


def _quality_metrics(chi2: torch.Tensor, states: torch.Tensor, fit_time: float) -> dict:
    chi2_d = chi2.double()
    return {
        "mean_chi2": float(chi2_d.mean()),
        "median_chi2": float(median(chi2.reshape(-1), dim=0)),
        "std_chi2": float(chi2_d.std(correction=0)),
        "convergence_rate": float((states == 0).double().mean()),
        "n_pixels": int(chi2.numel()),
        "n_converged": int((states == 0).sum()),
        "total_fit_time": fit_time,
    }


def _read_only(a: np.ndarray) -> np.ndarray:
    """Freeze an array this module owns, so FitResult keeps it instead of copying it."""
    a.flags.writeable = False
    return a


def _assemble(
    outputs: list[DeviceFitOutput],
    model: Model,
    manager: FitManager,
    *,
    scan_dimensions: tuple[int, int],
    pixel_spacing: float,
    freq_ghz: np.ndarray,
) -> tuple[FitResult, torch.Tensor]:
    """Build the FitResult ``FitManager._assemble_result`` would; also return centers on GPU."""
    h, w = scan_dimensions
    n_frange = len(outputs)
    n_pol = outputs[0].states.numel() // (h * w)

    def to_pol_major(t: torch.Tensor) -> torch.Tensor:
        """(n_frange, n_pol * n_pixel, ...) -> (n_pol, n_frange, h, w, ...)."""
        return t.reshape(n_frange, n_pol, h, w, *t.shape[2:]).transpose(0, 1)

    params = to_pol_major(torch.stack([o.parameters for o in outputs]))
    chi2 = to_pol_major(torch.stack([o.chi2 for o in outputs]))
    states = to_pol_major(torch.stack([o.states for o in outputs]))
    by_parameter = params.movedim(-1, 0).contiguous().cpu().numpy()
    parameters = {name: _read_only(by_parameter[i]) for i, name in enumerate(model.parameter_names)}
    parameters["chi2"] = _read_only(chi2.contiguous().cpu().numpy())
    parameters["states"] = _read_only(states.contiguous().cpu().numpy())
    metadata = {
        "fit_timestamp": datetime.datetime.now().isoformat(),
        "quality_metrics": _quality_metrics(chi2, states, sum(o.execution_time for o in outputs)),
        "frequencies_ghz": freq_ghz.tolist(),
        "fit_backend": "gpufit",
        "fit_estimator": manager.estimator,
        "fit_constraints": {n: dataclasses.asdict(c) for n, c in manager.constraints.items()},
        "fit_freq_cutoff": None,
        "gpu_pipeline": True,
    }
    fit_result = FitResult(
        parameters=parameters,
        scan_dimensions=scan_dimensions,
        pixel_spacing=pixel_spacing,
        model_name=model.name,
        metadata=metadata,
    )
    return fit_result, params[..., model.parameter_names.index("center")]


def _fit(
    data: torch.Tensor,
    freq_ghz: np.ndarray,
    opts: PipelineOptions,
    settings: QDMpySettings,
    times: StageTimes,
    *,
    on_first_fit: Callable[[], object],
) -> tuple[FitResult, torch.Tensor]:
    """Medians, model, guesses, then the Gpufit calls (``on_first_fit`` as the first starts)."""
    n_pol, n_frange, h, w, n_freq = data.shape
    flat = data.reshape(n_pol, n_frange, h * w, n_freq)
    nan_spectra, spectra = times.run("medians", partial(pixel_medians, flat))
    model = times.run("model_detection", partial(_resolve_model, opts.model, flat, nan_spectra))
    manager = FitManager(model_name=model.name, settings=settings, backend="gpufit")
    freq = torch.as_tensor(freq_ghz, dtype=torch.float64, device=data.device)
    fit_start = time.perf_counter()
    initials = _guess_ranges(flat, freq, model, times, median_spectra=spectra)
    outputs = _fit_ranges(
        flat, freq, model, manager, times, initials=initials, on_first_fit=on_first_fit
    )
    times.add(
        "fit_other",
        time.perf_counter() - fit_start - times.seconds["guess"] - times.seconds["backend_fit"],
    )
    return times.run(
        "assemble",
        partial(
            _assemble,
            outputs,
            model,
            manager,
            scan_dimensions=(h, w),
            pixel_spacing=opts.pixel_spacing,
            freq_ghz=freq_ghz,
        ),
    )


def _magnetic_map(
    remanent: torch.Tensor, pixel_spacing: float, settings: QDMpySettings
) -> MagneticMap:
    nv_axis = tuple(settings.nv.axis)
    bx, by, bz = reconstruct_bxyz(remanent, pixel_spacing, nv_axis, settings.nv.epsilon)
    btotal = torch.sqrt(bx**2 + by**2 + bz**2)
    attrs = {"pixel_spacing": pixel_spacing}

    def da(t: torch.Tensor, name: str | None = None) -> xr.DataArray:
        extra = {"component": name} if name else {}
        return xr.DataArray(t.cpu().numpy(), dims=("y", "x"), attrs={**attrs, **extra})

    return MagneticMap(
        b111=da(remanent),
        bx=da(bx, "Bx"),
        by=da(by, "By"),
        bz=da(bz, "Bz"),
        btotal=da(btotal, "Btotal"),
        nv_axis=nv_axis,
    )


def run_gpu_pipeline(
    path: str | os.PathLike[str],
    *,
    load: LoadRequest | None = None,
    settings: QDMpySettings | None = None,
    reconstruct_bxyz_maps: bool = True,
    device: str | torch.device = "cuda",
) -> GpuPipelineOutput:
    """Load, preprocess, fit and map one QDM measurement folder entirely on the GPU.

    Args:
        path: Measurement folder with ``run_*.mat`` files (as for ``qdmpy.load``).
        load: ``qdmpy.load``'s bin_factor/model/pixel_spacing/normalize/
            fluorescence_correction, same meaning and defaults.
        settings: ``fit_odmr``'s settings. The fit always uses Gpufit, with the
            estimator, tolerance and iteration limit from ``settings.fit``.
        reconstruct_bxyz_maps: Also build the MagneticMap (Bx/By/Bz) on the GPU.
        device: CUDA device to run on.

    Returns:
        GpuPipelineOutput with a QDMResult whose B111 maps and (optionally) MagneticMap
        are already filled in, and the per-stage timings in seconds.
    """
    folder = Path(path)
    device = torch.device(device)
    settings = settings or get_settings()
    times = StageTimes()
    t_start = time.perf_counter()
    opts = PipelineOptions.resolve(folder, load or LoadRequest())

    data, freq_ghz = _read_and_preprocess(folder, device, opts, times)
    with ThreadPoolExecutor(1) as pool:
        # CSV parsing holds the GIL; run it while Gpufit runs without it.
        images = _Deferred(pool, partial(_load_images, folder, (data.shape[2], data.shape[3])))
        fit_result, centers = _fit(data, freq_ghz, opts, settings, times, on_first_fit=images.start)
        del data
        remanent, induced = times.run("b111", partial(b111_maps, centers))
        fit_result.inject_b111_cache(remanent.cpu().numpy(), induced.cpu().numpy())
        magnetic_map = None
        if reconstruct_bxyz_maps:
            magnetic_map = times.run(
                "bxyz", partial(_magnetic_map, remanent, opts.pixel_spacing, settings)
            )
        light, laser = times.run("wait_images", images.result)

    result = QDMResult(fit_result=fit_result, light_image=light, laser_image=laser)
    if magnetic_map is not None:
        result._magnetic_map_cache = magnetic_map
    times.seconds["total"] = time.perf_counter() - t_start
    logger.info("GPU pipeline finished in {:.2f}s: {}", times.seconds["total"], times.seconds)
    return GpuPipelineOutput(result=result, timings=dict(times.seconds))
