#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>
#include <gkyl_wv_sr_ultra_rel_euler_priv.h>

void
gkyl_wv_sr_ultra_rel_euler_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_wv_eqn *base = container_of(ref, struct gkyl_wv_eqn, ref_count);
  struct wv_sr_ultra_rel_euler *sr_ultra_rel_euler =
    container_of(base, struct wv_sr_ultra_rel_euler, eqn);
  if (gkyl_wv_eqn_is_cu_dev(base)) {
    // free the inner on_dev object
    gkyl_cu_free(container_of(base->on_dev, struct wv_sr_ultra_rel_euler, eqn));
  }
  gkyl_free(sr_ultra_rel_euler);
}

struct gkyl_wv_eqn *
gkyl_wv_sr_ultra_rel_euler_inew(const struct gkyl_wv_sr_ultra_rel_euler_inp *inp)
{
  if (!(inp->gas_gamma > 1.0 && inp->gas_gamma <= 2.0)) {
    // The sound speed sqrt(gas_gamma - 1) is real, non-zero and at most c in this range only.
    gkyl_exit("gkyl_wv_sr_ultra_rel_euler_inew: the equation of state needs 1 < gas_gamma <= 2.");
  }

#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_wv_sr_ultra_rel_euler_cu_dev_inew(inp);
  }
#endif

  struct wv_sr_ultra_rel_euler *sr_ultra_rel_euler =
    gkyl_malloc(sizeof(struct wv_sr_ultra_rel_euler));

  sr_ultra_rel_euler->eqn.type = GKYL_EQN_SR_ULTRA_REL_EULER;
  sr_ultra_rel_euler->eqn.num_equations = 4;
  sr_ultra_rel_euler->eqn.num_diag = 4;

  sr_ultra_rel_euler->gas_gamma = inp->gas_gamma;
  sr_ultra_rel_euler->rp_type = inp->rp_type;

  switch (inp->rp_type) {
    case WV_SR_ULTRA_REL_EULER_RP_HLLC:
      sr_ultra_rel_euler->eqn.num_waves = 3;
      sr_ultra_rel_euler->eqn.waves_func = sr_ultra_rel_euler_wave_hllc_l;
      sr_ultra_rel_euler->eqn.qfluct_func = sr_ultra_rel_euler_qfluct_hllc_l;
      break;

    case WV_SR_ULTRA_REL_EULER_RP_ROE:
      sr_ultra_rel_euler->eqn.num_waves = 3;
      sr_ultra_rel_euler->eqn.waves_func = sr_ultra_rel_euler_wave_roe_l;
      sr_ultra_rel_euler->eqn.qfluct_func = sr_ultra_rel_euler_qfluct_roe_l;
      break;

    case WV_SR_ULTRA_REL_EULER_RP_HLL:
      sr_ultra_rel_euler->eqn.num_waves = 2;
      sr_ultra_rel_euler->eqn.waves_func = sr_ultra_rel_euler_wave_hll_l;
      sr_ultra_rel_euler->eqn.qfluct_func = sr_ultra_rel_euler_qfluct_hll_l;
      break;

    case WV_SR_ULTRA_REL_EULER_RP_LAX:
      sr_ultra_rel_euler->eqn.num_waves = 2;
      sr_ultra_rel_euler->eqn.waves_func = sr_ultra_rel_euler_wave_lax_l;
      sr_ultra_rel_euler->eqn.qfluct_func = sr_ultra_rel_euler_qfluct_lax_l;
      break;
  }
  sr_ultra_rel_euler->eqn.ffluct_func = 0;

  sr_ultra_rel_euler->eqn.flux_jump = sr_ultra_rel_euler_flux_jump;
  sr_ultra_rel_euler->eqn.check_inv_func = sr_ultra_rel_euler_check_inv;
  sr_ultra_rel_euler->eqn.max_speed_func = sr_ultra_rel_euler_max_speed;
  sr_ultra_rel_euler->eqn.rotate_to_local_func = sr_ultra_rel_euler_rot_to_local;
  sr_ultra_rel_euler->eqn.rotate_to_global_func = sr_ultra_rel_euler_rot_to_global;

  sr_ultra_rel_euler->eqn.wall_bc_func = sr_ultra_rel_euler_wall;
  sr_ultra_rel_euler->eqn.no_slip_bc_func = sr_ultra_rel_euler_no_slip;

  sr_ultra_rel_euler->eqn.cons_to_riem = sr_ultra_rel_euler_cons_to_riem;
  sr_ultra_rel_euler->eqn.riem_to_cons = sr_ultra_rel_euler_riem_to_cons;

  sr_ultra_rel_euler->eqn.cons_to_diag = gkyl_default_cons_to_diag;
  sr_ultra_rel_euler->eqn.source_func = gkyl_default_source_func;
  sr_ultra_rel_euler->eqn.source_step_func = 0;

  sr_ultra_rel_euler->eqn.embed_geo = 0;

  sr_ultra_rel_euler->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(sr_ultra_rel_euler->eqn.flags);
  sr_ultra_rel_euler->eqn.set_face_geom_func = 0;
  sr_ultra_rel_euler->eqn.flux_func = 0;
  sr_ultra_rel_euler->eqn.lax_limiter_func = 0;
  sr_ultra_rel_euler->eqn.limiter_weights_func = 0;
  sr_ultra_rel_euler->eqn.ref_count = gkyl_ref_count_init(gkyl_wv_sr_ultra_rel_euler_free);
  sr_ultra_rel_euler->eqn.on_dev = &sr_ultra_rel_euler->eqn; // CPU object points to itself.

  return &sr_ultra_rel_euler->eqn;
}

double
gkyl_wv_sr_ultra_rel_euler_gas_gamma(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_sr_ultra_rel_euler *sr_ultra_rel_euler =
    container_of(eqn, struct wv_sr_ultra_rel_euler, eqn);
  return sr_ultra_rel_euler->gas_gamma;
}

enum gkyl_wv_sr_ultra_rel_euler_rp
gkyl_wv_sr_ultra_rel_euler_rp_type(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_sr_ultra_rel_euler *sr_ultra_rel_euler =
    container_of(eqn, struct wv_sr_ultra_rel_euler, eqn);
  return sr_ultra_rel_euler->rp_type;
}

void
gkyl_wv_sr_ultra_rel_euler_cons_vars(
  const struct gkyl_wv_eqn *eqn, double e, const double vel[3], double q[4]
)
{
  const struct wv_sr_ultra_rel_euler *sr_ultra_rel_euler =
    container_of(eqn, struct wv_sr_ultra_rel_euler, eqn);
  sr_ultra_rel_euler_cons_vars(sr_ultra_rel_euler->gas_gamma, e, vel, q);
}

void
gkyl_wv_sr_ultra_rel_euler_prim_vars(const struct gkyl_wv_eqn *eqn, const double q[4], double v[4])
{
  const struct wv_sr_ultra_rel_euler *sr_ultra_rel_euler =
    container_of(eqn, struct wv_sr_ultra_rel_euler, eqn);
  struct sr_ultra_rel_euler_prim prim;
  sr_ultra_rel_euler_prim_vars(sr_ultra_rel_euler->gas_gamma, q, &prim);
  v[0] = prim.e;
  v[1] = prim.v[0];
  v[2] = prim.v[1];
  v[3] = prim.v[2];
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_wv_eqn *
gkyl_wv_sr_ultra_rel_euler_cu_dev_inew(const struct gkyl_wv_sr_ultra_rel_euler_inp *inp)
{
  assert(false);
  return 0;
}

#endif
