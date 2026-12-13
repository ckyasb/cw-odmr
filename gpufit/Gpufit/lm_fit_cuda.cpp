#include "lm_fit.h"

LMFitCUDA::LMFitCUDA(
    REAL const tolerance,
    Info const & info,
    GPUData & gpu_data,
    int const n_fits
    ) :
    info_(info),
    gpu_data_(gpu_data),
    n_fits_(n_fits),
    all_finished_(false),
    use_active_set_(false),
    n_active_(n_fits),
    tolerance_(tolerance)
{
}

LMFitCUDA::~LMFitCUDA()
{
}

void LMFitCUDA::run()
{
    if (info_.use_constraints_)
        project_parameters_to_box();

    // initialize the chi-square values
    if (info_.n_parameters_to_fit_ == 0)
    {
        calc_curve_values();
        calc_chi_squares();
        return;
    }

    // curve values, chi-squares, gradients and hessians
    evaluate_fits();

    gpu_data_.copy(
        gpu_data_.prev_chi_squares_,
        gpu_data_.chi_squares_,
        n_fits_);

    // Only fits that have not finished take part in later iterations. With several
    // blocks per fit the subtotal kernels index fits directly, so keep every fit there.
#ifndef USE_CUBLAS
    if (info_.n_blocks_per_fit_ == 1)
    {
        gpu_data_.reset_active_fits(n_fits_);
        use_active_set_ = true;
    }
#endif // USE_CUBLAS: the batched cuBLAS solve always covers the whole chunk

    // loop over the fit iterations
    for (int iteration = 0; !all_finished_; iteration++)
    {
        // modify step width
        // LUP decomposition
        // update fitting parameters
        scale_hessians();
        SOLVE_EQUATION_SYSTEMS();
        update_states();
        update_parameters();

        if (info_.use_constraints_)
            project_parameters_to_box();

        // calculate fitting curve values and its derivatives
        // calculate chi-squares, gradients and hessians
        evaluate_fits();

        // check which fits have converged
        // flag finished fits
        // check whether all fits finished
        // save the number of needed iterations by each fitting process
        // check whether chi-squares are increasing or decreasing
        // update chi-squares, curve parameters and lambdas
        evaluate_iteration(iteration);

        if (use_active_set_ && !all_finished_)
            compact_active_fits();
    }
}

void LMFitCUDA::compact_active_fits()
{
    n_active_ = gpu_data_.compact_active_fits(n_active_);
}