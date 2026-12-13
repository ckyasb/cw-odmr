#ifndef GPUFIT_CUDA_KERNELS_CUH_INCLUDED
#define GPUFIT_CUDA_KERNELS_CUH_INCLUDED

#include <device_launch_parameters.h>
#include "definitions.h"
#include "active_set.cuh"

void configure_model(ModelID const model_id, int & n_parameters, int & n_dimensions);

extern __global__ void cuda_sum_chi_square_subtotals(
    REAL * chi_squares,
    REAL const * subtotals,
    int const n_blocks_per_fit,
    int const n_fits,
    int const * finished);

extern __global__ void cuda_check_fit_improvement(
    int * iteration_failed,
    REAL const * chi_squares,
    REAL const * prev_chi_squares,
    ActiveSet const active,
    int const * finished);

extern __global__ void cuda_calculate_chi_squares(
    REAL * chi_squares,
    int * states,
    REAL const * data,
    REAL const * values,
    REAL const * weights,
    int const n_points,
    int const n_fits,
    int const estimator_id,
    int const * finished,
    int const n_fits_per_block,
    char * user_info,
    std::size_t const user_info_size,
    ActiveSet const active);

extern __global__ void cuda_sum_gradient_subtotals(
    REAL * gradients,
    REAL const * subtotals,
    int const n_blocks_per_fit,
    int const n_fits,
    int const n_parameters,
    int const * skip,
    int const * finished);

extern __global__ void cuda_calculate_gradients(
    REAL * gradients,
    REAL const * data,
    REAL const * values,
    REAL const * derivatives,
    REAL const * weights,
    int const n_points,
    int const n_fits,
    int const n_parameters,
    int const n_parameters_to_fit,
    int const * parameters_to_fit_indices,
	int const estimator_id,
    int const * finished,
    int const * skip,
    int const n_fits_per_block,
    char * user_info,
    std::size_t const user_info_size,
    ActiveSet const active);

extern __global__ void cuda_calculate_hessians(
    REAL * hessians,
    REAL const * data,
    REAL const * values,
    REAL const * derivatives,
    REAL const * weights,
    ActiveSet const active,
    int const n_points,
    int const n_parameters,
    int const n_parameters_to_fit,
    int const * parameters_to_fit_indices,
    int const estimator_id,
    int const * skip,
    int const * finished,
    char * user_info,
    std::size_t const user_info_size);

extern __global__ void cuda_modify_step_widths(
    REAL * hessians,
    REAL const * lambdas,
    REAL * scaling_vectors,
    unsigned int const n_parameters,
    int const * iteration_failed,
    int const * finished,
    int const n_fits_per_block,
    ActiveSet const active);

extern __global__ void cuda_calc_curve_values(
    REAL const * parameters,
    int const n_fits,
    int const n_points,
    int const n_parameters,
    int const * finished,
    REAL * values,
    REAL * derivatives,
    int const n_fits_per_block,
    int const n_blocks_per_fit,
    ModelID const model_id,
    int const chunk_index,
    char * user_info,
    std::size_t const user_info_size,
    ActiveSet const active);

extern __global__ void cuda_project_parameters_to_box(
    REAL * parameters,
    int const n_parameters,
    int const n_parameters_to_fit,
    int const * parameters_to_fit_indices,
    REAL const * constraints,
    int const * constraint_types,
    int const * finished,
    int const n_fits_per_block,
    ActiveSet const active);

extern __global__ void cuda_update_parameters(
    REAL * parameters,
    REAL * prev_parameters,
    REAL const * deltas,
    int const n_parameters_to_fit,
    int const * parameters_to_fit_indices,
    int const * finished,
    int const n_fits_per_block,
    ActiveSet const active);

extern __global__ void cuda_check_for_convergence(
    int * finished,
    REAL const tolerance,
    int * states,
    REAL const * chi_squares,
    REAL const * prev_chi_squares,
    int const iteration,
    int const max_n_iterations,
    ActiveSet const active);

extern __global__ void cuda_evaluate_iteration(
    int * all_finished,
    int * n_iterations,
    int * finished,
    int const iteration,
    int const * states,
    ActiveSet const active);

extern __global__ void cuda_prepare_next_iteration(
    REAL * lambdas,
    REAL * chi_squares,
    REAL * prev_chi_squares,
    REAL * function_parameters,
    REAL const * prev_parameters,
    ActiveSet const active,
    int const n_parameters);

extern __global__ void cuda_update_state_after_solving(
    ActiveSet const active,
    int const * singular_checks,
    int const * finished,
    int * states);

struct EvaluateFitsArgs
{
    REAL const * parameters;
    REAL const * data;
    REAL const * weights;
    REAL * chi_squares;
    REAL const * prev_chi_squares;
    int * states;
    int * iteration_failed;
    int const * finished;
    REAL * gradients;
    REAL * hessians;
    int n_fits;
    int n_points;
    int n_parameters;
    int n_parameters_to_fit;
    int const * parameters_to_fit_indices;
    int estimator_id;
    int shared_size;
    ModelID model_id;
    int chunk_index;
    char * user_info;
    std::size_t user_info_size;
    ActiveSet active;
};

// Shared memory (in REALs) one fit uses in cuda_evaluate_fits: reduction terms, model
// values, derivatives, the per-point deviation and, for MLE, the per-point factor.
__host__ __device__ inline int evaluate_fits_shared_reals(int const estimator_id, int const shared_size, int const n_points, int const n_parameters)
{
    int const per_point = estimator_id == 1 ? 3 : 2;  // 1 == MLE
    return shared_size + n_points * (per_point + n_parameters);
}

// Fused curve values / chi-squares / improvement check / gradients / hessians, one warp per
// fit (see cuda_evaluate_fits in cuda_kernels.cu). Returns false for cases it does not cover
// (models other than the ESR ones, or a power-of-two point count other than 32 or 64).
bool launch_cuda_evaluate_fits(dim3 const blocks, dim3 const threads, std::size_t const shared_bytes, EvaluateFitsArgs const & args);

#endif
