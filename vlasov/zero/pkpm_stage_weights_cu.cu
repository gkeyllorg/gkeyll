/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_pkpm_stage_weights.h>
#include <gkyl_pkpm_stage_weights_priv.h>
#include <gkyl_util.h>
}

// One thread per phase-space cell.
__global__ static void
gkyl_pkpm_stage_weights_advance_cu_kernel(
  const struct gkyl_pkpm_stage_weights *up, struct gkyl_range conf_range,
  struct gkyl_range phase_range, double coef_fe, const struct gkyl_array *f_old,
  const struct gkyl_array *f_fe, const struct gkyl_array *lam, struct gkyl_array *f
)
{
  int num_blocks = f->ncomp / up->num_phase_basis;
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < phase_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, linc, idx);
    long ploc = gkyl_range_idx(&phase_range, idx);
    long cloc = gkyl_range_idx(&conf_range, idx);
    pkpm_stage_weights_advance_cell(
      up, num_blocks, coef_fe, (const double *)gkyl_array_cfetch(lam, cloc),
      (const double *)gkyl_array_cfetch(f_old, ploc), (const double *)gkyl_array_cfetch(f_fe, ploc),
      (double *)gkyl_array_fetch(f, ploc)
    );
  }
}

// Temperature factor of the combined state, c_M + c_Y lam: one thread per configuration cell.
__global__ static void
gkyl_pkpm_stage_weights_combine_lam_cu_kernel(
  int num_nodes, struct gkyl_range conf_range, double coef_fe, struct gkyl_array *lam
)
{
  double coef_old = 1.0 - coef_fe;
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    double *lam_d = (double *)gkyl_array_fetch(lam, gkyl_range_idx(&conf_range, idx));
    for (int q = 0; q < num_nodes; ++q) {
      lam_d[q] = coef_old + coef_fe * lam_d[q];
    }
  }
}

void
gkyl_pkpm_stage_weights_advance_cu(
  const struct gkyl_pkpm_stage_weights *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, double coef_fe, const struct gkyl_array *f_old,
  const struct gkyl_array *f_fe, struct gkyl_array *lam, struct gkyl_array *f
)
{
  gkyl_pkpm_stage_weights_advance_cu_kernel<<<phase_range->nblocks, phase_range->nthreads>>>(
    up->on_dev, *conf_range, *phase_range, coef_fe, f_old->on_dev, f_fe->on_dev, lam->on_dev,
    f->on_dev
  );
  gkyl_pkpm_stage_weights_combine_lam_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->num_nodes, *conf_range, coef_fe, lam->on_dev
  );
}

// One thread per configuration cell.
__global__ static void
gkyl_pkpm_stage_weights_scale_cu_kernel(
  int num_nodes, struct gkyl_range conf_range, const struct gkyl_array *temp_ratio,
  struct gkyl_array *lam
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *ratio_d = (const double *)gkyl_array_cfetch(temp_ratio, loc);
    double *lam_d = (double *)gkyl_array_fetch(lam, loc);
    for (int q = 0; q < num_nodes; ++q) {
      lam_d[q] /= ratio_d[q];
    }
  }
}

void
gkyl_pkpm_stage_weights_scale_cu(
  const struct gkyl_pkpm_stage_weights *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *temp_ratio, struct gkyl_array *lam
)
{
  gkyl_pkpm_stage_weights_scale_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->num_nodes, *conf_range, temp_ratio->on_dev, lam->on_dev
  );
}

__global__ static void
pkpm_stage_weights_set_cu_dev_ptrs(struct gkyl_pkpm_stage_weights *up)
{
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[up->cdim - 1];
  up->conf_phase_mul_accumulate =
    choose_mul_conf_phase_accumulate_kern(GKYL_BASIS_MODAL_SER_HYBRID, up->cdim, up->vdim, 1);
}

struct gkyl_pkpm_stage_weights *
gkyl_pkpm_stage_weights_cu_dev_inew(const struct gkyl_pkpm_stage_weights_inp *inp)
{
  struct gkyl_pkpm_stage_weights *up = (struct gkyl_pkpm_stage_weights *)gkyl_malloc(sizeof(*up));
  pkpm_stage_weights_setup(up, inp);
  up->conf_to_modal = 0;
  up->conf_phase_mul_accumulate = 0;
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  struct gkyl_pkpm_stage_weights *up_cu =
    (struct gkyl_pkpm_stage_weights *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up), GKYL_CU_MEMCPY_H2D);
  pkpm_stage_weights_set_cu_dev_ptrs<<<1, 1>>>(up_cu);

  up->on_dev = up_cu;
  return up;
}
