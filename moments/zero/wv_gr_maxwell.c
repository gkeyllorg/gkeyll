#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_gr_maxwell_frame.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_gr_maxwell.h>

struct wv_gr_maxwell {
  struct gkyl_wv_eqn eqn; // Base object.
  double e_fact, b_fact; // Speeds of the correction potentials.
  enum gkyl_wv_gr_maxwell_rp rp_type; // Riemann solver.

  // Geometry of the face of the next calls, set by gr_maxwell_set_face_geom.
  double lenr; // lenr of the face.
  double shift[3]; // Shift of the face in its frame.
  double c_phi, c_psi; // Speeds of the correction potentials through the face.
};

static void
gr_maxwell_free(const struct gkyl_ref_count *ref)
{
  struct gkyl_wv_eqn *base = container_of(ref, struct gkyl_wv_eqn, ref_count);
  struct wv_gr_maxwell *gr_maxwell = container_of(base, struct wv_gr_maxwell, eqn);
  gkyl_free(gr_maxwell);
}

static void
gr_maxwell_set_face_geom(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir
)
{
  // The object is handed the face by the solver that owns it; the face is its only state.
  struct wv_gr_maxwell *gr_maxwell =
    container_of((struct gkyl_wv_eqn *)eqn, struct wv_gr_maxwell, eqn);
  gr_maxwell->lenr = geom->lenr[dir];
  for (int i = 0; i < 3; ++i) {
    gr_maxwell->shift[i] = geom->shift[dir][i];
  }
  // The correction potentials move at their speed times sqrt(gamma^ij n_i n_j), without the lapse
  // that lenr holds. The reciprocal of the normal is the unit covector of the face over
  // sqrt(gamma^ij n_i n_j), so its Euclidean length gives the factor. The area of the face is
  // taken as 1 (grid without a map).
  double conorm[3], cotau1[3], cotau2[3];
  gkyl_gr_metric_point_recip_triple(
    geom->norm[dir], geom->tau1[dir], geom->tau2[dir], conorm, cotau1, cotau2
  );
  double inv_len = sqrt(conorm[0] * conorm[0] + conorm[1] * conorm[1] + conorm[2] * conorm[2]);
  gr_maxwell->c_phi = gr_maxwell->e_fact / inv_len;
  gr_maxwell->c_psi = gr_maxwell->b_fact / inv_len;
}

static inline void
gr_maxwell_rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  gkyl_gr_maxwell_frame_rot_to_local(tau1, tau2, norm, qglobal, qlocal);
}

static inline void
gr_maxwell_rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  gkyl_gr_maxwell_frame_rot_to_global(tau1, tau2, norm, qlocal, qglobal);
}

static void
gr_maxwell_flux(const struct gkyl_wv_eqn *eqn, const double *qlocal, double *flux)
{
  const struct wv_gr_maxwell *gr_maxwell = container_of(eqn, struct wv_gr_maxwell, eqn);
  gkyl_gr_maxwell_frame_flux(
    gr_maxwell->lenr, gr_maxwell->shift, gr_maxwell->c_phi, gr_maxwell->c_psi, qlocal, flux
  );
}

// Lax waves: two waves of coordinate speeds -+smax. The speeds returned are those the solver maps
// with s -> lenr s - shift.
static double
gr_maxwell_wave_lax(
  const struct wv_gr_maxwell *gr_maxwell, const double *ql, const double *qr, double *waves,
  double *s
)
{
  double lenr = gr_maxwell->lenr, shift_n = gr_maxwell->shift[0];
  double fl[8], fr[8];
  gkyl_gr_maxwell_frame_flux(lenr, gr_maxwell->shift, gr_maxwell->c_phi, gr_maxwell->c_psi, ql, fl);
  gkyl_gr_maxwell_frame_flux(lenr, gr_maxwell->shift, gr_maxwell->c_phi, gr_maxwell->c_psi, qr, fr);
  double smax =
    gkyl_gr_maxwell_frame_max_speed(lenr, gr_maxwell->shift, gr_maxwell->c_phi, gr_maxwell->c_psi);
  for (int i = 0; i < 8; ++i) {
    waves[i] = 0.5 * ((qr[i] - ql[i]) - (fr[i] - fl[i]) / smax);
    waves[8 + i] = 0.5 * ((qr[i] - ql[i]) + (fr[i] - fl[i]) / smax);
  }
  for (int i = 16; i < 48; ++i) {
    waves[i] = 0.0;
  }
  s[0] = (-smax + shift_n) / lenr;
  s[1] = (smax + shift_n) / lenr;
  for (int k = 2; k < 6; ++k) {
    s[k] = shift_n / lenr;
  }
  return smax;
}

// Waves of the two normal pairs and of the tangential characteristics, each carrying its own
// jump: they sum to the jump of the state. The response of the tangential components to the
// normal jumps (the transverse shift) is in the fluctuations, not in these waves.
static double
gr_maxwell_wave_upwind(
  const struct wv_gr_maxwell *gr_maxwell, const double *delta, double *waves, double *s
)
{
  double lenr = gr_maxwell->lenr, shift_n = gr_maxwell->shift[0];
  for (int i = 0; i < 48; ++i) {
    waves[i] = 0.0;
  }
  double dn_p = 0.5 * (delta[0] + delta[6]), dn_m = 0.5 * (delta[0] - delta[6]);
  double bn_p = 0.5 * (delta[3] + delta[7]), bn_m = 0.5 * (delta[3] - delta[7]);
  double wp = delta[1] + delta[5], wm = delta[1] - delta[5];
  double vp = delta[2] - delta[4], vm = delta[2] + delta[4];

  double *w = &waves[0]; // D^(n) - phi, coordinate speed -c_phi.
  w[0] = dn_m;
  w[6] = -dn_m;
  s[0] = (-gr_maxwell->c_phi + shift_n) / lenr;
  w = &waves[8]; // D^(n) + phi, coordinate speed c_phi.
  w[0] = dn_p;
  w[6] = dn_p;
  s[1] = (gr_maxwell->c_phi + shift_n) / lenr;
  w = &waves[16]; // B^(n) - psi, coordinate speed -c_psi.
  w[3] = bn_m;
  w[7] = -bn_m;
  s[2] = (-gr_maxwell->c_psi + shift_n) / lenr;
  w = &waves[24]; // B^(n) + psi, coordinate speed c_psi.
  w[3] = bn_p;
  w[7] = bn_p;
  s[3] = (gr_maxwell->c_psi + shift_n) / lenr;
  w = &waves[32]; // Tangential, speed -1 in the frame.
  w[1] = 0.5 * wm;
  w[5] = -0.5 * wm;
  w[2] = 0.5 * vm;
  w[4] = 0.5 * vm;
  s[4] = -1.0;
  w = &waves[40]; // Tangential, speed +1 in the frame.
  w[1] = 0.5 * wp;
  w[5] = 0.5 * wp;
  w[2] = 0.5 * vp;
  w[4] = -0.5 * vp;
  s[5] = 1.0;

  return gkyl_gr_maxwell_frame_max_speed(
    lenr, gr_maxwell->shift, gr_maxwell->c_phi, gr_maxwell->c_psi
  );
}

// States of the Riemann problem of a face next to masked (excised) cells: a masked side is
// empty, so the flux through the face carries out what leaves the unmasked cell and brings
// nothing in.
static void
gr_maxwell_unmasked_states(
  const double *ql, const double *qr, double phil, double phir, const double **ql_eff,
  const double **qr_eff
)
{
  static const double empty[8] = {0.0};
  *ql_eff = phil < 0.0 ? empty : ql;
  *qr_eff = phir < 0.0 ? empty : qr;
}

static bool
gr_maxwell_use_lax(const struct wv_gr_maxwell *gr_maxwell, enum gkyl_wv_flux_type type)
{
  return type == GKYL_WV_LOW_ORDER_FLUX || gr_maxwell->rp_type == WV_GR_MAXWELL_RP_LAX;
}

static double
gr_maxwell_wave(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, const double phil, const double phir, double *waves, double *s
)
{
  const struct wv_gr_maxwell *gr_maxwell = container_of(eqn, struct wv_gr_maxwell, eqn);
  const double *ql_eff, *qr_eff;
  gr_maxwell_unmasked_states(ql, qr, phil, phir, &ql_eff, &qr_eff);
  if (gr_maxwell_use_lax(gr_maxwell, type)) {
    return gr_maxwell_wave_lax(gr_maxwell, ql_eff, qr_eff, waves, s);
  }
  double delta_eff[8];
  for (int i = 0; i < 8; ++i) {
    delta_eff[i] = qr_eff[i] - ql_eff[i];
  }
  return gr_maxwell_wave_upwind(gr_maxwell, delta_eff, waves, s);
}

// Fluctuations from the flux through the face, amdq = Fhat - F(ql) and apdq = F(qr) - Fhat.
static void
gr_maxwell_qfluct(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  const double phil, const double phir, const double *waves, const double *s, double *amdq,
  double *apdq
)
{
  const struct wv_gr_maxwell *gr_maxwell = container_of(eqn, struct wv_gr_maxwell, eqn);
  double lenr = gr_maxwell->lenr, c_phi = gr_maxwell->c_phi, c_psi = gr_maxwell->c_psi;
  const double *ql_eff, *qr_eff;
  gr_maxwell_unmasked_states(ql, qr, phil, phir, &ql_eff, &qr_eff);
  double fl[8], fr[8], fhat[8];
  gkyl_gr_maxwell_frame_flux(lenr, gr_maxwell->shift, c_phi, c_psi, ql_eff, fl);
  gkyl_gr_maxwell_frame_flux(lenr, gr_maxwell->shift, c_phi, c_psi, qr_eff, fr);
  if (gr_maxwell_use_lax(gr_maxwell, type)) {
    gkyl_gr_maxwell_frame_lax_flux(lenr, gr_maxwell->shift, c_phi, c_psi, ql_eff, qr_eff, fhat);
  } else {
    gkyl_gr_maxwell_frame_upwind_flux(lenr, gr_maxwell->shift, c_phi, c_psi, ql_eff, qr_eff, fhat);
  }
  // A masked cell takes no fluctuation.
  double keep_l = phil < 0.0 ? 0.0 : 1.0, keep_r = phir < 0.0 ? 0.0 : 1.0;
  for (int i = 0; i < 8; ++i) {
    amdq[i] = keep_l * (fhat[i] - fl[i]);
    apdq[i] = keep_r * (fr[i] - fhat[i]);
  }
}

static double
gr_maxwell_flux_jump(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *flux_jump
)
{
  const struct wv_gr_maxwell *gr_maxwell = container_of(eqn, struct wv_gr_maxwell, eqn);
  double fl[8], fr[8];
  gr_maxwell_flux(eqn, ql, fl);
  gr_maxwell_flux(eqn, qr, fr);
  for (int i = 0; i < 8; ++i) {
    flux_jump[i] = fr[i] - fl[i];
  }
  return gkyl_gr_maxwell_frame_max_speed(
    gr_maxwell->lenr, gr_maxwell->shift, gr_maxwell->c_phi, gr_maxwell->c_psi
  );
}

static bool
gr_maxwell_check_inv(const struct gkyl_wv_eqn *eqn, const double *q)
{
  return true;
}

static double
gr_maxwell_max_speed(const struct gkyl_wv_eqn *eqn, const double *q)
{
  const struct wv_gr_maxwell *gr_maxwell = container_of(eqn, struct wv_gr_maxwell, eqn);
  return gkyl_gr_maxwell_frame_max_speed(
    gr_maxwell->lenr, gr_maxwell->shift, gr_maxwell->c_phi, gr_maxwell->c_psi
  );
}

static inline void
gr_maxwell_cons_to_riem(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *qin, double *wout
)
{
  for (int i = 0; i < 8; ++i) {
    wout[i] = qin[i];
  }
}

static inline void
gr_maxwell_riem_to_cons(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *win, double *qout
)
{
  for (int i = 0; i < 8; ++i) {
    qout[i] = win[i];
  }
}

// Conducting walls need the tangential part of E = alpha D + beta x B, which takes the geometry
// of the boundary face: not written.
static void
gr_maxwell_wall(
  const struct gkyl_wv_eqn *eqn, double t, int nc, const double *skin, double *GKYL_RESTRICT ghost,
  void *ctx
)
{
  assert(false);
}

static void
gr_maxwell_source(const struct gkyl_wv_eqn *eqn, const double *qin, double *sout)
{
  for (int i = 0; i < 8; ++i) {
    sout[i] = 0.0;
  }
}

struct gkyl_wv_eqn *
gkyl_wv_gr_maxwell_inew(const struct gkyl_wv_gr_maxwell_inp *inp)
{
  // The face of the next calls is state of the object: host only.
  assert(!inp->use_gpu);
  struct wv_gr_maxwell *gr_maxwell = gkyl_malloc(sizeof(struct wv_gr_maxwell));

  gr_maxwell->e_fact = inp->e_fact;
  gr_maxwell->b_fact = inp->b_fact;
  gr_maxwell->rp_type = inp->rp_type;
  gr_maxwell->lenr = 1.0;
  for (int i = 0; i < 3; ++i) {
    gr_maxwell->shift[i] = 0.0;
  }
  gr_maxwell->c_phi = inp->e_fact;
  gr_maxwell->c_psi = inp->b_fact;

  gr_maxwell->eqn.type = GKYL_EQN_GR_MAXWELL;
  gr_maxwell->eqn.num_equations = 8;
  gr_maxwell->eqn.num_waves = 6;
  gr_maxwell->eqn.num_diag = 8;

  gr_maxwell->eqn.waves_func = gr_maxwell_wave;
  gr_maxwell->eqn.qfluct_func = gr_maxwell_qfluct;
  gr_maxwell->eqn.ffluct_func = gr_maxwell_qfluct;
  gr_maxwell->eqn.flux_jump = gr_maxwell_flux_jump;

  gr_maxwell->eqn.check_inv_func = gr_maxwell_check_inv;
  gr_maxwell->eqn.max_speed_func = gr_maxwell_max_speed;
  gr_maxwell->eqn.rotate_to_local_func = gr_maxwell_rot_to_local;
  gr_maxwell->eqn.rotate_to_global_func = gr_maxwell_rot_to_global;

  gr_maxwell->eqn.cons_to_riem = gr_maxwell_cons_to_riem;
  gr_maxwell->eqn.riem_to_cons = gr_maxwell_riem_to_cons;

  gr_maxwell->eqn.wall_bc_func = gr_maxwell_wall;
  gr_maxwell->eqn.no_slip_bc_func = gr_maxwell_wall;

  gr_maxwell->eqn.cons_to_diag = gkyl_default_cons_to_diag;
  gr_maxwell->eqn.source_func = gr_maxwell_source;

  gr_maxwell->eqn.set_face_geom_func = gr_maxwell_set_face_geom;
  gr_maxwell->eqn.flux_func = gr_maxwell_flux;
  gr_maxwell->eqn.lax_limiter_func = 0;

  gr_maxwell->eqn.embed_geo = 0;

  gr_maxwell->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(gr_maxwell->eqn.flags);
  gr_maxwell->eqn.ref_count = gkyl_ref_count_init(gr_maxwell_free);
  gr_maxwell->eqn.on_dev = &gr_maxwell->eqn;

  return &gr_maxwell->eqn;
}
