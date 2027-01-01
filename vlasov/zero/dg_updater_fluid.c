#include <assert.h>
#include <math.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_advection.h>
#include <gkyl_dg_canonical_pb_fluid.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_gr_euler.h>
#include <gkyl_dg_gr_mhd.h>
#include <gkyl_dg_mhd.h>
#include <gkyl_dg_ten_moment.h>
#include <gkyl_dg_sr_euler.h>
#include <gkyl_dg_sr_mhd.h>
#include <gkyl_dg_sr_ultra_rel_euler.h>
#include <gkyl_dg_updater_fluid.h>
#include <gkyl_dg_updater_fluid_priv.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_util.h>

struct gkyl_dg_eqn *
gkyl_dg_updater_fluid_acquire_eqn(const gkyl_dg_updater_fluid *fluid)
{
  return gkyl_dg_eqn_acquire(fluid->eqn_fluid);
}

gkyl_dg_updater_fluid *
gkyl_dg_updater_fluid_inew(const struct gkyl_dg_updater_fluid_inp *inp)
{
  gkyl_dg_updater_fluid *up = gkyl_malloc(sizeof(gkyl_dg_updater_fluid));
  up->eqn_id = inp->wv_eqn->type;
  up->use_gpu = inp->use_gpu;
  assert(inp->conf_flux_surf);
  up->conf_flux_surf = gkyl_array_acquire(inp->conf_flux_surf);
  int cdim = inp->cbasis->ndim;
  up->rate_surf = up->use_gpu ?
                    gkyl_array_cu_dev_new(GKYL_DOUBLE, cdim, inp->conf_flux_surf->size) :
                    gkyl_array_new(GKYL_DOUBLE, cdim, inp->conf_flux_surf->size);
  gkyl_array_clear(up->rate_surf, 0.0);

  // The equation object: its face-flux terms give the fluxes stored on the faces, which its
  // surface term reads. Only the Euler, isothermal Euler, special and general relativistic Euler,
  // Newtonian, special and general relativistic MHD and ten-moment equations have flux boundary
  // conditions.
  bool is_euler = up->eqn_id == GKYL_EQN_EULER || up->eqn_id == GKYL_EQN_ISO_EULER;
  bool is_sr_euler = up->eqn_id == GKYL_EQN_SR_EULER || up->eqn_id == GKYL_EQN_SR_ULTRA_REL_EULER;
  bool is_gr_euler = up->eqn_id == GKYL_EQN_GR_EULER || up->eqn_id == GKYL_EQN_GR_ULTRA_REL_EULER;
  bool is_gr_mhd = up->eqn_id == GKYL_EQN_GR_MHD;
  bool is_mhd = up->eqn_id == GKYL_EQN_MHD || up->eqn_id == GKYL_EQN_SR_MHD;
  bool is_ten_moment = up->eqn_id == GKYL_EQN_TEN_MOMENT;
  for (int e = 0; e < 2 * cdim; ++e) {
    assert(
      is_euler || is_sr_euler || is_gr_euler || is_gr_mhd || is_mhd || is_ten_moment ||
      inp->bc[e] == GKYL_DG_FLUID_FLUX_BC_NONE
    );
  }
  if (up->eqn_id == GKYL_EQN_ADVECTION) {
    up->eqn_fluid = gkyl_dg_advection_new(inp->cbasis, inp->conf_range, up->use_gpu);
    struct gkyl_dg_advection_auxfields adv_in = *(struct gkyl_dg_advection_auxfields *)inp->aux_inp;
    adv_in.conf_flux_surf = up->conf_flux_surf;
    gkyl_advection_set_auxfields(up->eqn_fluid, adv_in);
  } else if (is_euler) {
    struct gkyl_dg_euler_auxfields *euler_in = inp->aux_inp;
    struct gkyl_dg_euler_inp euler_inp = {
      .cbasis = inp->cbasis,
      .conf_range = inp->conf_range,
      .wv_eqn = inp->wv_eqn,
      .node_geom = euler_in->node_geom,
      .conf_flux_surf = up->conf_flux_surf,
      .use_gpu = up->use_gpu,
    };
    for (int e = 0; e < 2 * cdim; ++e) {
      euler_inp.bc[e] = inp->bc[e];
    }
    up->eqn_fluid = gkyl_dg_euler_inew(&euler_inp);
  } else if (up->eqn_id == GKYL_EQN_SR_EULER) {
    struct gkyl_dg_sr_euler_auxfields *sr_euler_in = inp->aux_inp;
    struct gkyl_dg_sr_euler_inp sr_euler_inp = {
      .cbasis = inp->cbasis,
      .conf_range = inp->conf_range,
      .wv_eqn = inp->wv_eqn,
      .node_geom = sr_euler_in->node_geom,
      .prim = sr_euler_in->prim,
      .conf_flux_surf = up->conf_flux_surf,
      .use_gpu = up->use_gpu,
    };
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      sr_euler_inp.bc[e] = e < 2 * cdim ? inp->bc[e] : GKYL_DG_FLUID_FLUX_BC_NONE;
    }
    up->eqn_fluid = gkyl_dg_sr_euler_inew(&sr_euler_inp);
  } else if (up->eqn_id == GKYL_EQN_SR_ULTRA_REL_EULER) {
    struct gkyl_dg_sr_ultra_rel_euler_auxfields *sr_ultra_rel_euler_in = inp->aux_inp;
    struct gkyl_dg_sr_ultra_rel_euler_inp sr_ultra_rel_euler_inp = {
      .cbasis = inp->cbasis,
      .conf_range = inp->conf_range,
      .wv_eqn = inp->wv_eqn,
      .node_geom = sr_ultra_rel_euler_in->node_geom,
      .prim = sr_ultra_rel_euler_in->prim,
      .conf_flux_surf = up->conf_flux_surf,
      .use_gpu = up->use_gpu,
    };
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      sr_ultra_rel_euler_inp.bc[e] = e < 2 * cdim ? inp->bc[e] : GKYL_DG_FLUID_FLUX_BC_NONE;
    }
    up->eqn_fluid = gkyl_dg_sr_ultra_rel_euler_inew(&sr_ultra_rel_euler_inp);
  } else if (up->eqn_id == GKYL_EQN_MHD) {
    struct gkyl_dg_mhd_auxfields *mhd_in = inp->aux_inp;
    struct gkyl_dg_mhd_inp mhd_inp = {
      .cbasis = inp->cbasis,
      .conf_range = inp->conf_range,
      .wv_eqn = inp->wv_eqn,
      .node_geom = mhd_in->node_geom,
      .conf_flux_surf = up->conf_flux_surf,
      .use_gpu = up->use_gpu,
    };
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      mhd_inp.bc[e] = e < 2 * cdim ? inp->bc[e] : GKYL_DG_FLUID_FLUX_BC_NONE;
    }
    up->eqn_fluid = gkyl_dg_mhd_inew(&mhd_inp);
  } else if (up->eqn_id == GKYL_EQN_SR_MHD) {
    struct gkyl_dg_sr_mhd_auxfields *sr_mhd_in = inp->aux_inp;
    struct gkyl_dg_sr_mhd_inp sr_mhd_inp = {
      .cbasis = inp->cbasis,
      .conf_range = inp->conf_range,
      .wv_eqn = inp->wv_eqn,
      .node_geom = sr_mhd_in->node_geom,
      .prim = sr_mhd_in->prim,
      .conf_flux_surf = up->conf_flux_surf,
      .use_gpu = up->use_gpu,
    };
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      sr_mhd_inp.bc[e] = e < 2 * cdim ? inp->bc[e] : GKYL_DG_FLUID_FLUX_BC_NONE;
    }
    up->eqn_fluid = gkyl_dg_sr_mhd_inew(&sr_mhd_inp);
  } else if (is_ten_moment) {
    struct gkyl_dg_ten_moment_auxfields *ten_moment_in = inp->aux_inp;
    struct gkyl_dg_ten_moment_inp ten_moment_inp = {
      .cbasis = inp->cbasis,
      .conf_range = inp->conf_range,
      .wv_eqn = inp->wv_eqn,
      .node_geom = ten_moment_in->node_geom,
      .conf_flux_surf = up->conf_flux_surf,
      .use_gpu = up->use_gpu,
    };
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      ten_moment_inp.bc[e] = e < 2 * cdim ? inp->bc[e] : GKYL_DG_FLUID_FLUX_BC_NONE;
    }
    up->eqn_fluid = gkyl_dg_ten_moment_inew(&ten_moment_inp);
  } else if (is_gr_euler) {
    struct gkyl_dg_gr_euler_auxfields *gr_euler_in = inp->aux_inp;
    struct gkyl_dg_gr_euler_inp gr_euler_inp = {
      .cbasis = inp->cbasis,
      .conf_range = inp->conf_range,
      .wv_eqn = inp->wv_eqn,
      .node_geom = gr_euler_in->node_geom,
      .prim = gr_euler_in->prim,
      .conf_flux_surf = up->conf_flux_surf,
      .excision_bc = inp->excision_bc,
      .use_gpu = up->use_gpu,
    };
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      gr_euler_inp.bc[e] = e < 2 * cdim ? inp->bc[e] : GKYL_DG_FLUID_FLUX_BC_NONE;
    }
    up->eqn_fluid = gkyl_dg_gr_euler_inew(&gr_euler_inp);
  } else if (is_gr_mhd) {
    struct gkyl_dg_gr_mhd_auxfields *gr_mhd_in = inp->aux_inp;
    struct gkyl_dg_gr_mhd_inp gr_mhd_inp = {
      .cbasis = inp->cbasis,
      .conf_range = inp->conf_range,
      .wv_eqn = inp->wv_eqn,
      .node_geom = gr_mhd_in->node_geom,
      .prim = gr_mhd_in->prim,
      .conf_flux_surf = up->conf_flux_surf,
      .excision_bc = inp->excision_bc,
      .use_gpu = up->use_gpu,
    };
    for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
      gr_mhd_inp.bc[e] = e < 2 * cdim ? inp->bc[e] : GKYL_DG_FLUID_FLUX_BC_NONE;
    }
    up->eqn_fluid = gkyl_dg_gr_mhd_inew(&gr_mhd_inp);
  } else {
    up->eqn_fluid =
      gkyl_dg_canonical_pb_fluid_new(inp->cbasis, inp->conf_range, inp->wv_eqn, up->use_gpu);
    struct gkyl_dg_canonical_pb_fluid_auxfields can_pb_in =
      *(struct gkyl_dg_canonical_pb_fluid_auxfields *)inp->aux_inp;
    can_pb_in.conf_flux_surf = up->conf_flux_surf;
    gkyl_canonical_pb_fluid_set_auxfields(up->eqn_fluid, can_pb_in);
  }
  up->flux_slvr = gkyl_dg_conf_flux_surf_inew(&(struct gkyl_dg_conf_flux_surf_inp){
    .conf_grid = inp->grid,
    .equation = up->eqn_fluid,
    .mask = inp->mask,
    .use_gpu = up->use_gpu,
  });

  // Every face of the range has its flux stored (a flux boundary condition stores its own), so
  // the surface term of the equation is the same in every cell: no zero-flux edges.
  int up_dirs[GKYL_MAX_DIM], zero_flux_flags[2 * GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    up_dirs[d] = d;
    zero_flux_flags[d] = 0;
    zero_flux_flags[d + cdim] = 0;
  }
  int num_up_dirs = cdim;

  up->up_fluid = gkyl_hyper_dg_new(
    inp->grid, inp->cbasis, up->eqn_fluid, num_up_dirs, up_dirs, zero_flux_flags, 1, up->use_gpu
  );

  if (inp->mask) {
    gkyl_hyper_dg_set_mask(up->up_fluid, inp->mask);
  }

  up->fluid_tm = 0.0;

  return up;
}

void
gkyl_dg_updater_fluid_advance(
  gkyl_dg_updater_fluid *fluid, const struct gkyl_range *update_rng,
  const struct gkyl_array *GKYL_RESTRICT fIn, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
)
{
  struct timespec wst = gkyl_wall_clock();
  // The numerical flux and the CFL rate of every face, once; then the volume terms and the
  // surface terms, which read the stored fluxes.
  gkyl_dg_conf_flux_surf_advance(
    fluid->flux_slvr, update_rng, fIn, fluid->rate_surf, cflrate, fluid->conf_flux_surf
  );
  gkyl_hyper_dg_advance(fluid->up_fluid, update_rng, fIn, cflrate, rhs);
  fluid->fluid_tm += gkyl_time_diff_now_sec(wst);
}

struct gkyl_dg_updater_fluid_tm
gkyl_dg_updater_fluid_get_tm(const gkyl_dg_updater_fluid *fluid)
{
  return (struct gkyl_dg_updater_fluid_tm){.fluid_tm = fluid->fluid_tm};
}

void
gkyl_dg_updater_fluid_release(gkyl_dg_updater_fluid *fluid)
{
  gkyl_dg_eqn_release(fluid->eqn_fluid);
  gkyl_dg_conf_flux_surf_release(fluid->flux_slvr);
  gkyl_array_release(fluid->conf_flux_surf);
  gkyl_array_release(fluid->rate_surf);
  gkyl_hyper_dg_release(fluid->up_fluid);
  gkyl_free(fluid);
}
