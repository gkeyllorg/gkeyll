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

static inline void
iso_euler_cons_to_riem(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *qin, double *wout
)
{
  // TODO: This should use a proper L matrix.
  for (int i = 0; i < 4; i++) {
    wout[i] = qin[i];
  }
}

static inline void
iso_euler_riem_to_cons(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *win, double *qout
)
{
  // TODO: This should use a proper L matrix.
  for (int i = 0; i < 4; i++) {
    qout[i] = win[i];
  }
}

static void
iso_euler_wall(
  const struct gkyl_wv_eqn *eqn, double t, int nc, const double *skin, double *GKYL_RESTRICT ghost,
  void *ctx
)
{
  // Copy density.
  ghost[0] = skin[0];

  // Zero normal for the momentum.
  ghost[1] = -skin[1];
  ghost[2] = skin[2];
  ghost[3] = skin[3];
}

static void
iso_euler_no_slip(
  const struct gkyl_wv_eqn *eqn, double t, int nc, const double *skin, double *GKYL_RESTRICT ghost,
  void *ctx
)
{
  // Copy density.
  ghost[0] = skin[0];

  // Zero normal and tangent for the momentum.
  ghost[1] = -skin[1];
  ghost[2] = -skin[2];
  ghost[3] = -skin[3];
}

static inline void
iso_euler_rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  gkyl_iso_euler_frame_rot_to_local(tau1, tau2, norm, qglobal, qlocal);
}

static inline void
iso_euler_rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  gkyl_iso_euler_frame_rot_to_global(tau1, tau2, norm, qlocal, qglobal);
}

static double
iso_euler_wave_lax_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, const double phil, const double phir, double *waves, double *s
)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  return gkyl_iso_euler_frame_lax_waves(iso_euler->vt, ql, qr, waves, s);
}

static void
iso_euler_qfluct_lax_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  const double phil, const double phir, const double *waves, const double *s, double *amdq,
  double *apdq
)
{
  gkyl_iso_euler_frame_qfluct(2, waves, s, amdq, apdq);
}

static double
iso_euler_wave_roe_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, const double phil, const double phir, double *waves, double *s
)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  if (type == GKYL_WV_HIGH_ORDER_FLUX) {
    return gkyl_iso_euler_frame_roe_waves(iso_euler->vt, delta, ql, qr, waves, s);
  } else {
    return gkyl_iso_euler_frame_lax_waves(iso_euler->vt, ql, qr, waves, s);
  }

  return 0.0; // Unreachable code.
}

static void
iso_euler_qfluct_roe_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  const double phil, const double phir, const double *waves, const double *s, double *amdq,
  double *apdq
)
{
  if (type == GKYL_WV_HIGH_ORDER_FLUX) {
    gkyl_iso_euler_frame_qfluct(3, waves, s, amdq, apdq);
  } else {
    gkyl_iso_euler_frame_qfluct(2, waves, s, amdq, apdq);
  }
}

static double
iso_euler_flux_jump(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *flux_jump
)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  double vt = iso_euler->vt; // Thermal velocity.

  double fr[4], fl[4];
  gkyl_iso_euler_frame_flux(vt, ql, fl);
  gkyl_iso_euler_frame_flux(vt, qr, fr);

  for (int i = 0; i < 4; i++) {
    flux_jump[i] = fr[i] - fl[i];
  }

  double amaxl = gkyl_iso_euler_frame_max_abs_speed(vt, ql);
  double amaxr = gkyl_iso_euler_frame_max_abs_speed(vt, qr);

  return fmax(amaxl, amaxr);
}

static bool
iso_euler_check_inv(const struct gkyl_wv_eqn *eqn, const double *q)
{
  return q[0] > 0.0; // Density must be positive.
}

static double
iso_euler_max_speed(const struct gkyl_wv_eqn *eqn, const double *q)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  double vt = iso_euler->vt; // Thermal velocity.

  return gkyl_iso_euler_frame_max_abs_speed(vt, q);
}

static inline void
iso_euler_cons_to_diag(const struct gkyl_wv_eqn *eqn, const double *qin, double *diag)
{
  const struct wv_iso_euler *iso_euler = container_of(eqn, struct wv_iso_euler, eqn);
  double vt = iso_euler->vt;

  // Density and momentum as they are, the flow kinetic energy and the isothermal free energy
  // v_t^2 rho ln rho (conserved with the kinetic energy in smooth flows).
  for (int i = 0; i < 4; i++) {
    diag[i] = qin[i];
  }
  diag[4] = 0.5 * (qin[1] * qin[1] + qin[2] * qin[2] + qin[3] * qin[3]) / qin[0];
  diag[5] = vt * vt * qin[0] * log(qin[0]);
}

static inline void
iso_euler_source(const struct gkyl_wv_eqn *eqn, const double *qin, double *sout)
{
  for (int i = 0; i < 4; i++) {
    sout[i] = 0.0;
  }
}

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
    iso_euler->eqn.waves_func = iso_euler_wave_lax_l;
    iso_euler->eqn.qfluct_func = iso_euler_qfluct_lax_l;
  } else if (inp->rp_type == WV_ISO_EULER_RP_ROE) {
    iso_euler->eqn.num_waves = 3;
    iso_euler->eqn.waves_func = iso_euler_wave_roe_l;
    iso_euler->eqn.qfluct_func = iso_euler_qfluct_roe_l;
  } else {
    assert(false); // unknown Riemann solver
  }

  iso_euler->eqn.flux_jump = iso_euler_flux_jump;
  iso_euler->eqn.check_inv_func = iso_euler_check_inv;
  iso_euler->eqn.max_speed_func = iso_euler_max_speed;
  iso_euler->eqn.rotate_to_local_func = iso_euler_rot_to_local;
  iso_euler->eqn.rotate_to_global_func = iso_euler_rot_to_global;

  iso_euler->eqn.wall_bc_func = iso_euler_wall;
  iso_euler->eqn.no_slip_bc_func = iso_euler_no_slip;

  iso_euler->eqn.cons_to_riem = iso_euler_cons_to_riem;
  iso_euler->eqn.riem_to_cons = iso_euler_riem_to_cons;

  iso_euler->eqn.cons_to_diag = iso_euler_cons_to_diag;

  iso_euler->eqn.source_func = iso_euler_source;

  iso_euler->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(iso_euler->eqn.flags);
  iso_euler->eqn.set_face_geom_func = 0;
  iso_euler->eqn.flux_func = 0;
  iso_euler->eqn.lax_limiter_func = 0;
  iso_euler->eqn.ref_count = gkyl_ref_count_init(gkyl_iso_euler_free);
  iso_euler->eqn.on_dev = &iso_euler->eqn; // On the CPU, the equation object points to itself.

  iso_euler->eqn.embed_geo = NULL;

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
