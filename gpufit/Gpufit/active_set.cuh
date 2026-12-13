#ifndef GPUFIT_ACTIVE_SET_CUH_INCLUDED
#define GPUFIT_ACTIVE_SET_CUH_INCLUDED

#include <cuda_runtime.h>

/* The fits one iteration's kernels work on.
 *
 * Kernels map their launch slot (what used to be the fit index) to a fit index through
 * this set. `fits == nullptr` is the identity over fits 0..count-1, which is what every
 * launch used before; after the first iteration `fits` lists the fits that have not
 * finished, so grids shrink with the number of fits still iterating.
 *
 * A finished fit is never touched again: its parameters, chi-square, state and
 * iteration count are final once `finished` is set (cuda_update_parameters copies
 * parameters to prev_parameters and cuda_prepare_next_iteration copies them back, a
 * no-op), so leaving it out of later launches does not change any output.
 */
struct ActiveSet
{
    int const * fits;
    int count;
};

__device__ __forceinline__ int active_fit(ActiveSet const & active, int const slot)
{
    return active.fits ? active.fits[slot] : slot;
}

#endif
