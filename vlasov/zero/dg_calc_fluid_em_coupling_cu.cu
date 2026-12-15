/* -*- c++ -*- */

#include <assert.h>
#include <math.h>
#include <time.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_calc_fluid_em_coupling.h>
#include <gkyl_dg_calc_fluid_em_coupling_priv.h>
#include <gkyl_util.h>
}

// The fluid states of the species of a source solve, as one kernel argument.
struct dg_calc_fluid_em_coupling_fluid_list {
  struct gkyl_array *fluid[GKYL_MAX_SPECIES];
};

// One thread per configuration cell: the solve of its nodes.
__global__ static void
gkyl_dg_calc_fluid_em_coupling_advance_cu_kernel(
  const struct gkyl_dg_calc_fluid_em_coupling *up, struct gkyl_range conf_range, double dt,
  struct dg_calc_fluid_em_coupling_fluid_list list, struct gkyl_array *em
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    dg_calc_fluid_em_coupling_cell(up, dt, list.fluid, em, loc);
  }
}

void
gkyl_dg_calc_fluid_em_coupling_advance_cu(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt, struct gkyl_array *const fluid[],
  struct gkyl_array *em
)
{
  struct dg_calc_fluid_em_coupling_fluid_list list = {};
  for (int n = 0; n < up->num_species; ++n) {
    list.fluid[n] = fluid[n]->on_dev;
  }
  gkyl_dg_calc_fluid_em_coupling_advance_cu_kernel<<<
    up->conf_range.nblocks, up->conf_range.nthreads>>>(
    up->on_dev, up->conf_range, dt, list, em->on_dev
  );
}

__global__ static void
dg_calc_fluid_em_coupling_set_cu_dev_ptrs(
  struct gkyl_dg_calc_fluid_em_coupling *up, enum gkyl_basis_type b_type, int cdim, int poly_order
)
{
  up->fluid_em_coupling = choose_fluid_em_coupling_kern(b_type, cdim, poly_order);
  up->fluid_em_coupling_sr = choose_fluid_em_coupling_sr_kern(b_type, cdim, poly_order);
  up->fluid_em_coupling_fric = choose_fluid_em_coupling_fric_kern(b_type, cdim, poly_order);
}

gkyl_dg_calc_fluid_em_coupling *
gkyl_dg_calc_fluid_em_coupling_cu_dev_inew(const struct gkyl_dg_calc_fluid_em_coupling_inp *inp)
{
  struct gkyl_dg_calc_fluid_em_coupling *up =
    (struct gkyl_dg_calc_fluid_em_coupling *)gkyl_malloc(sizeof(gkyl_dg_calc_fluid_em_coupling));
  dg_calc_fluid_em_coupling_setup(up, inp);
  up->fluid_em_coupling = 0;
  up->fluid_em_coupling_sr = 0;
  up->fluid_em_coupling_fric = 0;

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // The device copy holds the device pointers of the arrays of the solve; the host object keeps
  // the handles it acquired.
  struct gkyl_dg_calc_fluid_em_coupling up_dev = *up;
  for (int n = 0; n < up->num_species; ++n) {
    up_dev.app_accel[n] = up->app_accel[n]->on_dev;
  }
  up_dev.ext_em = up->ext_em->on_dev;
  up_dev.app_current = up->app_current->on_dev;
  up_dev.curl_current = up->curl_current->on_dev;
  up_dev.sigma = up->sigma ? up->sigma->on_dev : 0;
  up_dev.jacob = up->jacob ? up->jacob->on_dev : 0;
  up_dev.jacob_em = up->jacob_em ? up->jacob_em->on_dev : 0;
  for (int n = 0; n < (up->has_fric ? up->num_species : 0); ++n) {
    up_dev.fric[n] = up->fric[n]->on_dev;
    up_dev.fric_avg[n] = up->fric_avg[n]->on_dev;
  }
  // The equations of state of the relativistic species are those of the device objects of their
  // equations, whose tables are in device memory.
  for (int n = 0; n < up->num_species; ++n) {
    if (up->is_sr[n]) {
      assert(gkyl_wv_eqn_is_cu_dev(inp->sr_eqn[n]));
      up_dev.sr_eos[n] = container_of(inp->sr_eqn[n], struct wv_sr_euler, eqn)->eos_dev;
    }
  }
  struct gkyl_dg_calc_fluid_em_coupling *up_cu =
    (struct gkyl_dg_calc_fluid_em_coupling *)gkyl_cu_malloc(sizeof(gkyl_dg_calc_fluid_em_coupling));
  gkyl_cu_memcpy(up_cu, &up_dev, sizeof(gkyl_dg_calc_fluid_em_coupling), GKYL_CU_MEMCPY_H2D);

  dg_calc_fluid_em_coupling_set_cu_dev_ptrs<<<1, 1>>>(
    up_cu, inp->conf_basis->b_type, inp->conf_basis->ndim, inp->conf_basis->poly_order
  );

  // set parent on_dev pointer
  up->on_dev = up_cu;

  return up;
}
