// ** Partially formally-verified solvers for the isothermal Euler equations **
// ** Lax-Friedrichs Solver: **
// ** Proof of hyperbolicity preservation (rho and mom_x components): ../proofs/finite_volume/proof_isothermal_euler_mom_x_lax_hyperbolicity.rkt **
// ** Proof of hyperbolicity preservation (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_lax_hyperbolicity.rkt **
// ** Proof of strict hyperbolicity preservation (rho and mom_x components): ../proofs/finite_volume/proof_isothermal_euler_mom_x_lax_strict_hyperbolicity.rkt **
// ** Proof of strict hyperbolicity preservation (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_lax_strict_hyperbolicity.rkt **
// ** Proof of CFL stability (rho and mom_x components): ../proofs/finite_volume/proof_isothermal_euler_mom_x_lax_cfl_stability.rkt **
// ** Proof of CFL stability (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_lax_cfl_stability.rkt **
// ** Proof of local Lipschitz continuity of discrete flux function (rho and mom_x components): NOT PROVEN **
// ** Proof of local Lipschitz continuity of discrete flux function (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_lax_local_lipschitz.rkt **
// ** Roe Solver: **
// ** Proof of hyperbolicity preservation (rho and mom_x components): NOT PROVEN **
// ** Proof of hyperbolicity preservation (mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_roe_hyperbolicity.rkt **
// ** Proof of strict hyperbolicity preservation (rho and mom_x components): NOT PROVEN **
// ** Proof of strict hyperbolicity preservation (mom_y and mom_z components): NOT PROVEN **
// ** Proof of flux conservation (jump continuity, rho and mom_x components): NOT PROVEN **
// ** Proof of flux conservation (jump continuity, mom_y and mom_z components): ../proofs/finite_volume/proof_isothermal_euler_mom_yz_roe_flux_conservation.rkt **

#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_wv_iso_euler.h>
#include <gkyl_wv_iso_euler_priv.h>

void
gkyl_iso_euler_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_wv_eqn *base = container_of(ref, struct gkyl_wv_eqn, ref_count);

  if (gkyl_wv_eqn_is_cu_dev(base)) {
    // Free inner on_dev object.
    struct wv_iso_euler *iso_euler = container_of(base->on_dev, struct wv_iso_euler, eqn);
    gkyl_cu_free(iso_euler);
  }

  struct wv_iso_euler *iso_euler = container_of(base, struct wv_iso_euler, eqn);
  gkyl_free(iso_euler);
}

struct gkyl_wv_eqn *
gkyl_wv_iso_euler_new(double vt, bool use_gpu)
{
  return gkyl_wv_iso_euler_inew(&(struct gkyl_wv_iso_euler_inp){
    .vt = vt,
    .rp_type = WV_ISO_EULER_RP_ROE,
    .use_gpu = use_gpu,
  });
}

struct gkyl_wv_eqn *
gkyl_wv_iso_euler_inew(const struct gkyl_wv_iso_euler_inp *inp)
{
  struct wv_iso_euler *iso_euler = gkyl_malloc(sizeof(struct wv_iso_euler));

  iso_euler->eqn.type = GKYL_EQN_ISO_EULER;
  iso_euler->eqn.num_equations = 4;
  iso_euler->eqn.num_diag = 6; // density, momentum, kinetic energy, free energy

  iso_euler->vt = inp->vt;
  iso_euler->rp_type = inp->rp_type;

  if (inp->rp_type == WV_ISO_EULER_RP_LAX) {
    iso_euler->eqn.num_waves = 2;
  } else if (inp->rp_type == WV_ISO_EULER_RP_ROE) {
    iso_euler->eqn.num_waves = 3;
  } else {
    assert(false); // unknown Riemann solver
  }
  iso_euler_set_funcs(&iso_euler->eqn, inp->rp_type);

  iso_euler->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(iso_euler->eqn.flags);
  iso_euler->eqn.ref_count = gkyl_ref_count_init(gkyl_iso_euler_free);
  iso_euler->eqn.embed_geo = NULL;
  iso_euler->eqn.on_dev = &iso_euler->eqn; // On the CPU, the equation object points to itself.
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    iso_euler->eqn.on_dev = gkyl_wv_iso_euler_cu_dev_new(iso_euler);
  }
#endif

  return &iso_euler->eqn;
}

double
gkyl_wv_iso_euler_vt(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  double vt = iso_euler->vt;

  return vt;
}

enum gkyl_wv_iso_euler_rp
gkyl_wv_iso_euler_rp_type(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  return iso_euler->rp_type;
}
