/* -*- c++ -*- */

#include <math.h>
#include <time.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_calc_fluid_vars.h>
#include <gkyl_dg_calc_fluid_vars_priv.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_iso_euler.h>
#include <gkyl_util.h>
}

__global__ static void
gkyl_dg_calc_fluid_vars_advance_cu_kernel(
  struct gkyl_dg_calc_fluid_vars *up, struct gkyl_range conf_range, const struct gkyl_array *fluid,
  struct gkyl_array *u, struct gkyl_array *p
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);

    fluid_vars_prim_cell(
      up, (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(u, loc),
      (double *)gkyl_array_fetch(p, loc)
    );
  }
}

// Host-side wrapper for the flow velocity and pressure
void
gkyl_dg_calc_fluid_vars_advance_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *u, struct gkyl_array *p
)
{
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  gkyl_dg_calc_fluid_vars_advance_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, u->on_dev, p->on_dev
  );
}

__global__ void
gkyl_calc_fluid_vars_ke_cu_kernel(
  struct gkyl_dg_calc_fluid_vars *up, struct gkyl_range conf_range, const struct gkyl_array *fluid,
  const struct gkyl_array *u, struct gkyl_array *ke
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);

    const double *fluid_d = (const double *)gkyl_array_cfetch(fluid, loc);
    const double *u_d = (const double *)gkyl_array_cfetch(u, loc);

    double *ke_d = (double *)gkyl_array_fetch(ke, loc);
    up->fluid_ke(fluid_d, u_d, ke_d);
  }
}

// Host-side wrapper for kinetic energy calculation
void
gkyl_dg_calc_fluid_vars_ke_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *u, struct gkyl_array *ke
)
{
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  gkyl_calc_fluid_vars_ke_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, u->on_dev, ke->on_dev
  );
}

__global__ void
gkyl_dg_calc_fluid_vars_limiter_cu_kernel(
  struct gkyl_dg_calc_fluid_vars *up, struct gkyl_range conf_range, struct gkyl_array *fluid
)
{
  int idxc[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idxc);
    fluid_vars_limiter_cell(up, &conf_range, idxc, fluid);
  }
}

// Host-side wrapper for slope limiter of fluid variables
void
gkyl_dg_calc_fluid_vars_limiter_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *fluid
)
{
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  gkyl_dg_calc_fluid_vars_limiter_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev
  );
}

__global__ void
gkyl_dg_calc_fluid_integrated_vars_cu_kernel(
  struct gkyl_dg_calc_fluid_vars *up, struct gkyl_range conf_range, const struct gkyl_array *fluid,
  const struct gkyl_array *u_i, const struct gkyl_array *p_ij, struct gkyl_array *int_fluid_vars
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);

    const double *fluid_d = (const double *)gkyl_array_cfetch(fluid, loc);
    const double *u_i_d = (const double *)gkyl_array_cfetch(u_i, loc);
    const double *p_ij_d = (const double *)gkyl_array_cfetch(p_ij, loc);

    double *int_fluid_vars_d = (double *)gkyl_array_fetch(int_fluid_vars, loc);
    up->fluid_int(fluid_d, u_i_d, p_ij_d, int_fluid_vars_d);
  }
}

// Host-side wrapper for fluid integrated variables calculation
void
gkyl_dg_calc_fluid_integrated_vars_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *u_i, const struct gkyl_array *p_ij,
  struct gkyl_array *int_fluid_vars
)
{
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  gkyl_dg_calc_fluid_integrated_vars_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, u_i->on_dev, p_ij->on_dev, int_fluid_vars->on_dev
  );
}

__global__ void
gkyl_dg_calc_fluid_vars_source_cu_kernel(
  struct gkyl_dg_calc_fluid_vars *up, struct gkyl_range conf_range,
  const struct gkyl_array *app_accel, const struct gkyl_array *fluid, struct gkyl_array *rhs
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);

    const double *app_accel_d = (const double *)gkyl_array_cfetch(app_accel, loc);
    const double *fluid_d = (const double *)gkyl_array_cfetch(fluid, loc);

    double *rhs_d = (double *)gkyl_array_fetch(rhs, loc);
    up->fluid_source(app_accel_d, fluid_d, rhs_d);
  }
}

// Host-side wrapper for fluid source term calculations
void
gkyl_dg_calc_fluid_vars_source_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *app_accel, const struct gkyl_array *fluid, struct gkyl_array *rhs
)
{
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  gkyl_dg_calc_fluid_vars_source_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, *conf_range, app_accel->on_dev, fluid->on_dev, rhs->on_dev
  );
}

__global__ void
gkyl_dg_calc_fluid_vars_em_source_cu_kernel(
  struct gkyl_dg_calc_fluid_vars *up, struct gkyl_range conf_range, const struct gkyl_array *qmem,
  const struct gkyl_array *omega_p_sq, const struct gkyl_array *fluid, struct gkyl_array *cflrate,
  struct gkyl_array *rhs
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);

    const double *qmem_d = (const double *)gkyl_array_cfetch(qmem, loc);
    const double *omega_p_sq_d = (const double *)gkyl_array_cfetch(omega_p_sq, loc);
    const double *fluid_d = (const double *)gkyl_array_cfetch(fluid, loc);

    double *cflrate_d = (double *)gkyl_array_fetch(cflrate, loc);
    double *rhs_d = (double *)gkyl_array_fetch(rhs, loc);
    // The step resolves the faster of the hyperbolic terms and the source.
    double rate = up->fluid_em_source(qmem_d, omega_p_sq_d, fluid_d, rhs_d);
    cflrate_d[0] = fmax(cflrate_d[0], rate);
  }
}

// Host-side wrapper for fluid source term calculations with the Lorentz force
void
gkyl_dg_calc_fluid_vars_em_source_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *omega_p_sq,
  const struct gkyl_array *fluid, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  gkyl_dg_calc_fluid_vars_em_source_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, *conf_range, qmem->on_dev, omega_p_sq->on_dev, fluid->on_dev, cflrate->on_dev,
    rhs->on_dev
  );
}

__global__ void
gkyl_dg_calc_fluid_vars_positivity_cu_kernel(
  struct gkyl_dg_calc_fluid_vars *up, struct gkyl_range conf_range, double eps,
  struct gkyl_array *fluid
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);

    up->fluid_positivity(eps, (double *)gkyl_array_fetch(fluid, loc));
  }
}

// Host-side wrapper for the vertex positivity limiter
void
gkyl_dg_calc_fluid_vars_positivity_cu(
  struct gkyl_dg_calc_fluid_vars *up, const struct gkyl_range *conf_range, double eps,
  struct gkyl_array *fluid
)
{
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  gkyl_dg_calc_fluid_vars_positivity_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, *conf_range, eps, fluid->on_dev
  );
}

// CUDA kernel to set device pointers to fluid vars kernel functions
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_calc_fluid_vars_set_cu_dev_ptrs(struct gkyl_dg_calc_fluid_vars *up, int cdim)
{
  fluid_vars_set_kernels(up, cdim);
}

gkyl_dg_calc_fluid_vars *
gkyl_dg_calc_fluid_vars_cu_dev_inew(const struct gkyl_dg_calc_fluid_vars_inp *inp)
{
  struct gkyl_dg_calc_fluid_vars *up =
    (struct gkyl_dg_calc_fluid_vars *)gkyl_malloc(sizeof(gkyl_dg_calc_fluid_vars));

  up->eqn_type = inp->wv_eqn->type;
  if (up->eqn_type == GKYL_EQN_EULER) {
    up->param = gkyl_wv_euler_gas_gamma(inp->wv_eqn);
  } else if (up->eqn_type == GKYL_EQN_ISO_EULER) {
    up->param = gkyl_wv_iso_euler_vt(inp->wv_eqn);
  }

  // acquire pointer to wave equation object
  struct gkyl_wv_eqn *eqn = gkyl_wv_eqn_acquire(inp->wv_eqn);
  up->wv_eqn = eqn->on_dev; // this is so the memcpy below has eqn on_dev

  // acquire pointer to wave equation object
  struct gkyl_wave_geom *geom = gkyl_wave_geom_acquire(inp->geom);
  up->geom = geom->on_dev; // this is so the memcpy below has geom on_dev

  const struct gkyl_basis *cbasis = inp->cbasis;
  int nc = cbasis->num_basis;
  int cdim = cbasis->ndim;
  assert(cbasis->poly_order == 1);
  assert(
    cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY || cbasis->b_type == GKYL_BASIS_MODAL_TENSOR
  );
  up->cdim = cdim;
  up->num_nodes = 1 << cdim;
  up->num_equations = inp->wv_eqn->num_equations;
  assert(up->num_nodes == nc);
  assert(5 * nc <= DG_CALC_FLUID_VARS_LIMITER_MAX_NCOMP);

  // Limiter factor for relationship between slopes and cell average differences
  // By default, this factor is 1/sqrt(3) because cell_avg(f) = f0/sqrt(2^cdim)
  // and a cell slope estimate from two adjacent cells is (for the x variation):
  // integral(psi_1 [cell_avg(f_{i+1}) - cell_avg(f_{i})]*x) = sqrt(2^cdim)/sqrt(3)*[cell_avg(f_{i+1}) - cell_avg(f_{i})]
  // where psi_1 is the x cell slope basis in our orthonormal expansion psi_1 = sqrt(3)/sqrt(2^cdim)*x
  // This factor can be made smaller (larger) to increase (decrease) the diffusion from the slope limiter
  if (inp->limiter_fac == 0.0) {
    up->limiter_fac = 0.5773502691896258;
  } else {
    up->limiter_fac = inp->limiter_fac;
  }

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  struct gkyl_dg_calc_fluid_vars *up_cu =
    (struct gkyl_dg_calc_fluid_vars *)gkyl_cu_malloc(sizeof(gkyl_dg_calc_fluid_vars));
  gkyl_cu_memcpy(up_cu, up, sizeof(gkyl_dg_calc_fluid_vars), GKYL_CU_MEMCPY_H2D);

  dg_calc_fluid_vars_set_cu_dev_ptrs<<<1, 1>>>(up_cu, cdim);

  // set parent on_dev pointer
  up->on_dev = up_cu;

  up->wv_eqn = eqn; // updater should store host pointer
  up->geom = geom;

  return up;
}
