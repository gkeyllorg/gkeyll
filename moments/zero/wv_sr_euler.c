#include <stdio.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_sr_euler.h>
#include <gkyl_wv_sr_euler_priv.h>

static void
sr_euler_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_wv_eqn *base = container_of(ref, struct gkyl_wv_eqn, ref_count);
  struct wv_sr_euler *sr_euler = container_of(base, struct wv_sr_euler, eqn);
  gkyl_free(sr_euler);
}

struct gkyl_wv_eqn *
gkyl_wv_sr_euler_inew(const struct gkyl_wv_sr_euler_inp *inp)
{
  if (inp->use_gpu) {
    // Deferred, not fundamental: needs a device constructor (a twin of wv_euler_cu.cu) and the
    // Synge tables in device memory.
    gkyl_exit("gkyl_wv_sr_euler_inew: the SR Euler equations are not supported on the GPU yet.");
  }
  if (inp->eos == WV_SR_EULER_EOS_IDEAL && !(inp->gas_gamma > 1.0 && inp->gas_gamma <= 2.0)) {
    // The sound speed of the ideal gas reaches c at Theta -> infinity only for gas_gamma <= 2.
    gkyl_exit("gkyl_wv_sr_euler_inew: the ideal equation of state needs 1 < gas_gamma <= 2.");
  }
  if (inp->eos == WV_SR_EULER_EOS_SYNGE && !(inp->vdim >= 1 && inp->vdim <= 3)) {
    gkyl_exit("gkyl_wv_sr_euler_inew: the Synge equation of state needs vdim = 1, 2 or 3.");
  }

  struct wv_sr_euler *sr_euler = gkyl_malloc(sizeof(struct wv_sr_euler));

  sr_euler->eqn.type = GKYL_EQN_SR_EULER;
  sr_euler->eqn.num_equations = 5;
  sr_euler->eqn.num_diag = 5;

  sr_euler->eos = sr_euler_eos_init(inp->eos, inp->gas_gamma, inp->vdim);
  sr_euler->rp_type = inp->rp_type;

  switch (inp->rp_type) {
    case WV_SR_EULER_RP_HLLC:
      sr_euler->eqn.num_waves = 3;
      sr_euler->eqn.waves_func = sr_euler_wave_hllc_l;
      sr_euler->eqn.qfluct_func = sr_euler_qfluct_hllc_l;
      break;

    case WV_SR_EULER_RP_HLL:
      sr_euler->eqn.num_waves = 2;
      sr_euler->eqn.waves_func = sr_euler_wave_hll_l;
      sr_euler->eqn.qfluct_func = sr_euler_qfluct_hll_l;
      break;

    case WV_SR_EULER_RP_LAX:
      sr_euler->eqn.num_waves = 2;
      sr_euler->eqn.waves_func = sr_euler_wave_lax_l;
      sr_euler->eqn.qfluct_func = sr_euler_qfluct_lax_l;
      break;
  }
  sr_euler->eqn.ffluct_func = 0;

  sr_euler->eqn.flux_jump = sr_euler_flux_jump;
  sr_euler->eqn.check_inv_func = sr_euler_check_inv;
  sr_euler->eqn.max_speed_func = sr_euler_max_speed;
  sr_euler->eqn.rotate_to_local_func = sr_euler_rot_to_local;
  sr_euler->eqn.rotate_to_global_func = sr_euler_rot_to_global;

  sr_euler->eqn.wall_bc_func = sr_euler_wall;
  sr_euler->eqn.no_slip_bc_func = sr_euler_no_slip;

  sr_euler->eqn.cons_to_riem = sr_euler_cons_to_riem;
  sr_euler->eqn.riem_to_cons = sr_euler_riem_to_cons;

  sr_euler->eqn.cons_to_diag = gkyl_default_cons_to_diag;
  sr_euler->eqn.source_func = gkyl_default_source_func;

  sr_euler->eqn.embed_geo = 0;

  sr_euler->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(sr_euler->eqn.flags);
  sr_euler->eqn.ref_count = gkyl_ref_count_init(sr_euler_free);
  sr_euler->eqn.on_dev = &sr_euler->eqn; // CPU object points to itself.

  return &sr_euler->eqn;
}

enum gkyl_wv_sr_euler_eos
gkyl_wv_sr_euler_eos_type(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_sr_euler *sr_euler = container_of(eqn, struct wv_sr_euler, eqn);
  return sr_euler->eos.type;
}

double
gkyl_wv_sr_euler_gas_gamma(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_sr_euler *sr_euler = container_of(eqn, struct wv_sr_euler, eqn);
  return sr_euler->eos.gas_gamma;
}

int
gkyl_wv_sr_euler_vdim(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_sr_euler *sr_euler = container_of(eqn, struct wv_sr_euler, eqn);
  return sr_euler->eos.vdim;
}

enum gkyl_wv_sr_euler_rp
gkyl_wv_sr_euler_rp_type(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_sr_euler *sr_euler = container_of(eqn, struct wv_sr_euler, eqn);
  return sr_euler->rp_type;
}

void
gkyl_wv_sr_euler_cons_vars(
  const struct gkyl_wv_eqn *eqn, double rho, double theta, const double u[3], double q[5]
)
{
  const struct wv_sr_euler *sr_euler = container_of(eqn, struct wv_sr_euler, eqn);
  sr_euler_cons_vars(&sr_euler->eos, rho, theta, u, q);
}

void
gkyl_wv_sr_euler_prim_vars(const struct gkyl_wv_eqn *eqn, const double q[5], double v[5])
{
  const struct wv_sr_euler *sr_euler = container_of(eqn, struct wv_sr_euler, eqn);
  struct sr_euler_prim prim;
  sr_euler_prim_vars(&sr_euler->eos, q, &prim);
  v[0] = prim.rho;
  v[1] = prim.theta;
  v[2] = prim.u[0];
  v[3] = prim.u[1];
  v[4] = prim.u[2];
}
