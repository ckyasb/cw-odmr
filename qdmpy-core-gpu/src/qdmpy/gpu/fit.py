"""Gpufit on data that already lives on the GPU.

pyGpufit only wraps ``gpufit_constrained`` (host arrays in, host arrays out). The same
library also exports ``gpufit_constrained_cuda_interface``, which takes device pointers
and writes results in place; it runs the identical LM kernels, so per-fit results match
the host interface. This module calls it through pyGpufit's already-loaded ``ctypes`` handle.
"""

from __future__ import annotations

import ctypes
import functools
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from loguru import logger

from qdmpy.exceptions import DependencyError, FittingError
from qdmpy.fitting.backends import ESTIMATOR_ID, FitBackendOptions


@functools.cache
def _gpufit_lib() -> ctypes.CDLL:
    try:
        import pygpufit.gpufit as gf
    except ImportError as e:
        msg = "pyGpufit is required for the GPU pipeline"
        raise DependencyError(msg) from e
    fn = gf.lib.gpufit_constrained_cuda_interface
    sz, vp, ci, cf = ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    fn.argtypes = [sz, sz, vp, vp, ci, cf, ci, vp, vp, vp, ci, sz, vp, vp, vp, vp, vp]
    fn.restype = ci
    return gf.lib


@dataclass(frozen=True)
class DeviceFitOutput:
    """Per-fit results, still on the GPU."""

    parameters: torch.Tensor  # (n_fits, n_params) float32
    states: torch.Tensor  # (n_fits,) int32
    chi2: torch.Tensor  # (n_fits,) float32
    iterations: torch.Tensor  # (n_fits,) int32
    execution_time: float


def fit_on_device(
    data: torch.Tensor,
    freq_ghz: torch.Tensor,
    initial_parameters: torch.Tensor,
    *,
    constraint_row: np.ndarray,
    constraint_types: np.ndarray,
    model_id: int,
    options: FitBackendOptions,
    on_start: Callable[[], object] | None = None,
) -> DeviceFitOutput:
    """Constrained Gpufit fit of ``data`` (n_fits, n_points) without leaving the GPU.

    Args:
        data: Spectra, (n_fits, n_points); converted to contiguous float32.
        freq_ghz: Frequency axis in GHz, (n_points,), passed as Gpufit user_info.
        initial_parameters: (n_fits, n_params); copied, the copy receives the result.
        constraint_row: (2 * n_params,) lower/upper bounds shared by every fit.
        constraint_types: (n_params,) int32 constraint type ids.
        model_id: Gpufit model id.
        options: Estimator, tolerance and iteration limit (``QDMpySettings.fit``).
        on_start: Called just before the Gpufit call, which runs without the GIL; lets a
            caller start GIL-heavy work that should overlap the fit.

    Raises:
        FitError: If Gpufit reports an error.
    """
    lib = _gpufit_lib()
    device = data.device
    n_fits, n_points = data.shape
    n_params = initial_parameters.shape[-1]
    d_data = data.to(torch.float32).contiguous()
    d_user = freq_ghz.to(device=device, dtype=torch.float32).contiguous()
    d_params = initial_parameters.to(torch.float32).contiguous().clone()
    d_constraints = (
        torch.as_tensor(constraint_row, dtype=torch.float32, device=device)
        .expand(n_fits, 2 * n_params)
        .contiguous()
    )
    d_states = torch.empty(n_fits, dtype=torch.int32, device=device)
    d_chi2 = torch.empty(n_fits, dtype=torch.float32, device=device)
    d_iters = torch.empty(n_fits, dtype=torch.int32, device=device)
    to_fit = np.ones(n_params, dtype=np.int32)
    types = np.ascontiguousarray(constraint_types, dtype=np.int32)

    torch.cuda.synchronize(device)
    if on_start is not None:
        on_start()
    start = time.perf_counter()
    status = lib.gpufit_constrained_cuda_interface(
        n_fits,
        n_points,
        d_data.data_ptr(),
        None,
        model_id,
        options.tolerance,
        options.max_number_iterations,
        to_fit.ctypes.data,
        d_constraints.data_ptr(),
        types.ctypes.data,
        ESTIMATOR_ID[options.estimator],
        d_user.numel() * 4,
        d_user.data_ptr(),
        d_params.data_ptr(),
        d_states.data_ptr(),
        d_chi2.data_ptr(),
        d_iters.data_ptr(),
    )
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    if status != 0:
        msg = f"Gpufit failed: {lib.gpufit_get_last_error().decode()}"
        raise FittingError(msg)
    logger.debug("Gpufit (device interface) fitted {} spectra in {:.2f}s", n_fits, elapsed)
    return DeviceFitOutput(d_params, d_states, d_chi2, d_iters, elapsed)
