/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_fluid_limiter.h>
#include <gkyl_dg_fluid_limiter_priv.h>
#include <gkyl_util.h>
}

// Every kernel has one thread per configuration cell.

// Physical state in the cells of the limiter and their neighbors.
__global__ static void
gkyl_dg_fluid_limiter_phys_cu_kernel(
  const struct gkyl_dg_fluid_limiter *up, struct gkyl_range conf_range, struct gkyl_range ext_range,
  const struct gkyl_array *fluid
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < ext_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&ext_range, linc, idx);
    if (!up->excision_is_held && !gkyl_dg_array_mask_eval_idx_ker(up->mask, idx)) {
      continue;
    }
    long loc = gkyl_range_idx(&conf_range, idx);
    dg_fluid_limiter_phys_cell(
      up, loc, (const double *)gkyl_array_cfetch(fluid, loc),
      (double *)gkyl_array_fetch(up->phys, loc)
    );
  }
}

__global__ static void
gkyl_dg_fluid_limiter_slope_cu_kernel(
  const struct gkyl_dg_fluid_limiter *up, struct gkyl_range conf_range, struct gkyl_array *fluid
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    dg_fluid_limiter_slope_cell(up, &conf_range, idx, fluid);
  }
}

__global__ static void
gkyl_dg_fluid_limiter_positivity_cu_kernel(
  const struct gkyl_dg_fluid_limiter *up, struct gkyl_range conf_range, struct gkyl_array *fluid,
  struct gkyl_array *count
)
{
  int idx[GKYL_MAX_DIM];
  double no_count[3] = {0.0};
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < conf_range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    if (!gkyl_dg_array_mask_eval_idx_ker(up->mask, idx)) {
      continue;
    }
    double *count_c = count ? (double *)gkyl_array_fetch(count, gkyl_range_idx(&conf_range, idx)) :
                              no_count;
    up->positivity(up, &conf_range, idx, fluid, count_c);
  }
}

void
gkyl_dg_fluid_limiter_slope_cu(
  struct gkyl_dg_fluid_limiter *up, const struct gkyl_range *conf_range, int num_ghost,
  struct gkyl_dg_limiter_ghost *const *ghost, struct gkyl_array *fluid
)
{
  struct gkyl_range ext_range;
  dg_fluid_limiter_ext_range(conf_range, &ext_range);
  gkyl_dg_fluid_limiter_phys_cu_kernel<<<ext_range.nblocks, ext_range.nthreads>>>(
    up->on_dev, *conf_range, ext_range, fluid->on_dev
  );
  for (int i = 0; i < num_ghost; ++i) {
    gkyl_dg_limiter_ghost_advance(ghost[i], up->phys);
  }
  gkyl_dg_fluid_limiter_slope_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev
  );
}

void
gkyl_dg_fluid_limiter_positivity_cu(
  struct gkyl_dg_fluid_limiter *up, const struct gkyl_range *conf_range, struct gkyl_array *fluid,
  struct gkyl_array *count
)
{
  gkyl_dg_fluid_limiter_positivity_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, count ? count->on_dev : 0
  );
}

__global__ static void
dg_fluid_limiter_set_cu_dev_ptrs(struct gkyl_dg_fluid_limiter *up)
{
  dg_fluid_limiter_set_kernels(up);
}

// Replace a host array by its device copy.
static void
dg_fluid_limiter_to_dev(struct gkyl_array **arr)
{
  struct gkyl_array *arr_ho = *arr;
  *arr = gkyl_array_cu_dev_new(GKYL_USER, arr_ho->esznc, arr_ho->size);
  gkyl_array_copy(*arr, arr_ho);
  gkyl_array_release(arr_ho);
}

struct gkyl_dg_fluid_limiter *
gkyl_dg_fluid_limiter_cu_dev_inew(const struct gkyl_dg_fluid_limiter_inp *inp)
{
  struct gkyl_dg_fluid_limiter *up = (struct gkyl_dg_fluid_limiter *)gkyl_malloc(sizeof(*up));
  dg_fluid_limiter_set(up, inp);
  struct gkyl_dg_array_mask_inp mask_inp = {GKYL_DG_ARRAY_MASK_NONE, true};
  mask_inp.use_gpu = true;
  up->mask = inp->mask ? gkyl_dg_array_mask_acquire(inp->mask) : gkyl_dg_array_mask_new(mask_inp);
  dg_fluid_limiter_to_dev(&up->geom);
  up->phys = 0;
  if (up->frame) {
    dg_fluid_limiter_to_dev(&up->frame);
    up->phys =
      gkyl_array_cu_dev_new(GKYL_DOUBLE, up->num_equations * up->num_nodes, inp->range->volume);
  }
  up->phys_scalar = 0;
  up->phys_vector = 0;
  up->change_scalar = 0;
  up->change_vector = 0;
  up->point_vals = 0;
  up->positivity = 0;
  for (int d = 0; d < 3; ++d) {
    up->limit[d] = 0;
  }
  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // The device copy holds the device pointers of the arrays and of the equation object, and the
  // equation of state whose tables are in device memory (the general relativistic object starts
  // with the flat object, with its equation of state).
  struct gkyl_dg_fluid_limiter up_dev = *up;
  if (up->system == DG_FLUID_LIMITER_SR_EULER) {
    up_dev.eos = container_of(inp->wv_eqn, struct wv_sr_euler, eqn)->eos_dev;
  } else if (up->system == DG_FLUID_LIMITER_SR_MHD) {
    up_dev.sr_mhd.eos = container_of(inp->wv_eqn, struct wv_sr_mhd, eqn)->eos_dev;
  }
  up_dev.wv_eqn = inp->wv_eqn->on_dev;
  up_dev.face = up->face->on_dev;
  up_dev.mask = up->mask->on_dev;
  up_dev.geom = up->geom->on_dev;
  if (up->frame) {
    up_dev.frame = up->frame->on_dev;
    up_dev.phys = up->phys->on_dev;
  }
  struct gkyl_dg_fluid_limiter *up_cu =
    (struct gkyl_dg_fluid_limiter *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, &up_dev, sizeof(up_dev), GKYL_CU_MEMCPY_H2D);
  dg_fluid_limiter_set_cu_dev_ptrs<<<1, 1>>>(up_cu);

  up->on_dev = up_cu;
  return up;
}
