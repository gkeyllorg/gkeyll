#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_maxwell_frame.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_gr_maxwell.h>

struct wv_gr_maxwell {
  struct gkyl_wv_eqn eqn; // Base object.
  double e_fact, b_fact; // Speeds of the correction potentials.
  enum gkyl_maxwell_frame_rp rp_type; // Riemann solver (ROE or LAX).
  enum gkyl_wv_excision_bc excision_bc; // Boundary condition of the surface of the masked cells.

  // Face of the next calls, set by gr_maxwell_set_face_geom.
  struct gkyl_maxwell_frame_face face;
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
  // The area of the face is taken as 1 (grid without a map).
  gkyl_maxwell_frame_face_init(
    gr_maxwell->e_fact, gr_maxwell->b_fact, 1.0, geom->norm[dir], geom->tau1[dir], geom->tau2[dir],
    geom->lenr[dir], geom->shift[dir], &gr_maxwell->face
  );
}

static inline void
gr_maxwell_rot_to_local(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qglobal, double *GKYL_RESTRICT qlocal
)
{
  gkyl_maxwell_frame_rot_to_local(tau1, tau2, norm, qglobal, qlocal);
}

static inline void
gr_maxwell_rot_to_global(
  const struct gkyl_wv_eqn *eqn, const double *tau1, const double *tau2, const double *norm,
  const double *GKYL_RESTRICT qlocal, double *GKYL_RESTRICT qglobal
)
{
  gkyl_maxwell_frame_rot_to_global(tau1, tau2, norm, qlocal, qglobal);
}

static void
gr_maxwell_flux(const struct gkyl_wv_eqn *eqn, const double *qlocal, double *flux)
{
  const struct gkyl_maxwell_frame_face *f = &container_of(eqn, struct wv_gr_maxwell, eqn)->face;
  gkyl_maxwell_frame_flux(f->lenr, f->shift, f->c_phi, f->c_psi, qlocal, flux);
}

// Lax waves: two waves of coordinate speeds -+smax. The speeds returned are those the solver maps
// with s -> lenr s - shift.
static double
gr_maxwell_wave_lax(
  const struct wv_gr_maxwell *gr_maxwell, const double *ql, const double *qr, double *waves,
  double *s
)
{
  const struct gkyl_maxwell_frame_face *f = &gr_maxwell->face;
  double lenr = f->lenr, shift_n = f->shift[0];
  double fl[8], fr[8];
  gkyl_maxwell_frame_flux(lenr, f->shift, f->c_phi, f->c_psi, ql, fl);
  gkyl_maxwell_frame_flux(lenr, f->shift, f->c_phi, f->c_psi, qr, fr);
  double smax = gkyl_maxwell_frame_max_speed(lenr, f->shift, f->c_phi, f->c_psi);
  gkyl_maxwell_frame_lax_waves(ql, qr, fl, fr, smax, waves);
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

// Waves of the characteristics of the jump (gkyl_maxwell_frame_waves): the two normal pairs and
// the tangential characteristics grouped by speed. They sum to the jump of the state. The response
// of the tangential components to the normal jumps (the transverse shift) is in the fluctuations,
// not in these waves. The speeds returned are those the solver maps with s -> lenr s - shift: the
// normal pairs move at -+c_psi and -+c_phi, the tangential waves at -+lenr - b_n.
static double
gr_maxwell_wave_upwind(
  const struct wv_gr_maxwell *gr_maxwell, const double *delta, double *waves, double *s
)
{
  const struct gkyl_maxwell_frame_face *f = &gr_maxwell->face;
  double lenr = f->lenr, shift_n = f->shift[0];
  gkyl_maxwell_frame_waves(1.0, delta, waves);
  s[0] = (-f->c_psi + shift_n) / lenr;
  s[1] = (f->c_psi + shift_n) / lenr;
  s[2] = (-f->c_phi + shift_n) / lenr;
  s[3] = (f->c_phi + shift_n) / lenr;
  s[4] = -1.0;
  s[5] = 1.0;

  return gkyl_maxwell_frame_max_speed(lenr, f->shift, f->c_phi, f->c_psi);
}

// States of the Riemann problem of a face next to masked (excised) cells: a masked side is, by the
// boundary condition of the surface of the masked cells, the state of the unmasked cell, empty,
// or the state the masked cell holds. Both sides of a face between two masked cells are empty.
static void
gr_maxwell_unmasked_states(
  const struct wv_gr_maxwell *gr_maxwell, const double *ql, const double *qr, double phil,
  double phir, const double **ql_eff, const double **qr_eff
)
{
  static const double empty[8] = {0.0};
  bool is_masked_l = phil < 0.0, is_masked_r = phir < 0.0;
  bool is_copy = gr_maxwell->excision_bc == GKYL_WV_EXCISION_COPY;
  bool is_held = gr_maxwell->excision_bc == GKYL_WV_EXCISION_FIXED_FUNC;
  const double *masked_l = is_masked_r ? empty : is_held ? ql : is_copy ? qr : empty;
  const double *masked_r = is_masked_l ? empty : is_held ? qr : is_copy ? ql : empty;
  *ql_eff = is_masked_l ? masked_l : ql;
  *qr_eff = is_masked_r ? masked_r : qr;
}

// Waves of the Lax flux (both flux types).
static double
gr_maxwell_wave_lax_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, const double phil, const double phir, double *waves, double *s
)
{
  const struct wv_gr_maxwell *gr_maxwell = container_of(eqn, struct wv_gr_maxwell, eqn);
  const double *ql_eff, *qr_eff;
  gr_maxwell_unmasked_states(gr_maxwell, ql, qr, phil, phir, &ql_eff, &qr_eff);
  return gr_maxwell_wave_lax(gr_maxwell, ql_eff, qr_eff, waves, s);
}

// Waves of the upwind flux; the first-order flux takes the Lax waves.
static double
gr_maxwell_wave_roe_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *delta, const double *ql,
  const double *qr, const double phil, const double phir, double *waves, double *s
)
{
  const struct wv_gr_maxwell *gr_maxwell = container_of(eqn, struct wv_gr_maxwell, eqn);
  const double *ql_eff, *qr_eff;
  gr_maxwell_unmasked_states(gr_maxwell, ql, qr, phil, phir, &ql_eff, &qr_eff);
  if (type == GKYL_WV_LOW_ORDER_FLUX) {
    return gr_maxwell_wave_lax(gr_maxwell, ql_eff, qr_eff, waves, s);
  }
  double delta_eff[8];
  for (int i = 0; i < 8; ++i) {
    delta_eff[i] = qr_eff[i] - ql_eff[i];
  }
  return gr_maxwell_wave_upwind(gr_maxwell, delta_eff, waves, s);
}

// Fluctuations from the flux through the face, amdq = Fhat - F(ql) and apdq = F(qr) - Fhat, with
// the Lax flux (use_lax) or the upwind flux.
static inline void
gr_maxwell_qfluct_flux(
  const struct gkyl_wv_eqn *eqn, bool use_lax, const double *ql, const double *qr,
  const double phil, const double phir, double *amdq, double *apdq
)
{
  const struct wv_gr_maxwell *gr_maxwell = container_of(eqn, struct wv_gr_maxwell, eqn);
  const struct gkyl_maxwell_frame_face *f = &gr_maxwell->face;
  double lenr = f->lenr, c_phi = f->c_phi, c_psi = f->c_psi;
  const double *ql_eff, *qr_eff;
  gr_maxwell_unmasked_states(gr_maxwell, ql, qr, phil, phir, &ql_eff, &qr_eff);
  double fl[8], fr[8], fhat[8];
  gkyl_maxwell_frame_flux(lenr, f->shift, c_phi, c_psi, ql_eff, fl);
  gkyl_maxwell_frame_flux(lenr, f->shift, c_phi, c_psi, qr_eff, fr);
  if (use_lax) {
    gkyl_maxwell_frame_lax_flux(lenr, f->shift, c_phi, c_psi, ql_eff, qr_eff, fhat);
  } else {
    gkyl_maxwell_frame_roe_flux(lenr, f->shift, c_phi, c_psi, 1.0, ql_eff, qr_eff, fhat);
  }
  // A masked cell takes no fluctuation.
  double keep_l = phil < 0.0 ? 0.0 : 1.0, keep_r = phir < 0.0 ? 0.0 : 1.0;
  for (int i = 0; i < 8; ++i) {
    amdq[i] = keep_l * (fhat[i] - fl[i]);
    apdq[i] = keep_r * (fr[i] - fhat[i]);
  }
}

// Fluctuations of the Lax flux (both flux types).
static void
gr_maxwell_qfluct_lax_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  const double phil, const double phir, const double *waves, const double *s, double *amdq,
  double *apdq
)
{
  gr_maxwell_qfluct_flux(eqn, true, ql, qr, phil, phir, amdq, apdq);
}

// Fluctuations of the upwind flux; the first-order flux is the Lax flux.
static void
gr_maxwell_qfluct_roe_l(
  const struct gkyl_wv_eqn *eqn, enum gkyl_wv_flux_type type, const double *ql, const double *qr,
  const double phil, const double phir, const double *waves, const double *s, double *amdq,
  double *apdq
)
{
  gr_maxwell_qfluct_flux(eqn, type == GKYL_WV_LOW_ORDER_FLUX, ql, qr, phil, phir, amdq, apdq);
}

static double
gr_maxwell_flux_jump(
  const struct gkyl_wv_eqn *eqn, const double *ql, const double *qr, double *flux_jump
)
{
  const struct gkyl_maxwell_frame_face *f = &container_of(eqn, struct wv_gr_maxwell, eqn)->face;
  double fl[8], fr[8];
  gr_maxwell_flux(eqn, ql, fl);
  gr_maxwell_flux(eqn, qr, fr);
  for (int i = 0; i < 8; ++i) {
    flux_jump[i] = fr[i] - fl[i];
  }
  return gkyl_maxwell_frame_max_speed(f->lenr, f->shift, f->c_phi, f->c_psi);
}

static bool
gr_maxwell_check_inv(const struct gkyl_wv_eqn *eqn, const double *q)
{
  return true;
}

static double
gr_maxwell_max_speed(const struct gkyl_wv_eqn *eqn, const double *q)
{
  const struct gkyl_maxwell_frame_face *f = &container_of(eqn, struct wv_gr_maxwell, eqn)->face;
  return gkyl_maxwell_frame_max_speed(f->lenr, f->shift, f->c_phi, f->c_psi);
}

static inline void
gr_maxwell_cons_to_riem(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *qin, double *wout
)
{
  gkyl_maxwell_frame_char_amp(1.0, qin, wout);
}

static inline void
gr_maxwell_riem_to_cons(
  const struct gkyl_wv_eqn *eqn, const double *qstate, const double *win, double *qout
)
{
  gkyl_maxwell_frame_char_recomp(1.0, win, qout);
}

// Speeds of the characteristic fields in the frame of the current face, in the order of the
// amplitudes of gr_maxwell_cons_to_riem and as the speeds of the waves (the solver maps them with
// s -> lenr s - shift): the normal pairs move at -+c_psi and -+c_phi through the face, the
// tangential characteristics at -+lenr - b_n. These are the characteristics of the flux without
// the transverse shift (gkyl_maxwell_frame.h); gr_maxwell_flux_jac_vec is the product with the
// whole Jacobian.
static inline void
gr_maxwell_riem_speeds(const struct gkyl_wv_eqn *eqn, const double *qlocal, double *speeds)
{
  const struct gkyl_maxwell_frame_face *f = &container_of(eqn, struct wv_gr_maxwell, eqn)->face;
  double lenr = f->lenr, shift_n = f->shift[0];
  speeds[0] = (-f->c_psi + shift_n) / lenr;
  speeds[1] = (f->c_psi + shift_n) / lenr;
  speeds[2] = (-f->c_phi + shift_n) / lenr;
  speeds[3] = (f->c_phi + shift_n) / lenr;
  speeds[4] = -1.0;
  speeds[5] = 1.0;
  speeds[6] = 1.0;
  speeds[7] = -1.0;
}

// Product of the Jacobian of the flux in the frame of the current face with a vector, in the
// units of the speeds (the solver maps it with lenr and the shift): the flux is linear, so the
// Jacobian of the flux through the face times the vector is the flux of the vector, with the
// response of the tangential components to the normal ones through the shift along the face.
static inline void
gr_maxwell_flux_jac_vec(
  const struct gkyl_wv_eqn *eqn, const double *qlocal, const double *vlocal, double *out
)
{
  const struct gkyl_maxwell_frame_face *f = &container_of(eqn, struct wv_gr_maxwell, eqn)->face;
  double flux[8], rlenr = 1.0 / f->lenr;
  gkyl_maxwell_frame_flux(f->lenr, f->shift, f->c_phi, f->c_psi, vlocal, flux);
  for (int i = 0; i < 8; ++i) {
    out[i] = (flux[i] + f->shift[0] * vlocal[i]) * rlenr;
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
  // Deferred, not fundamental: a conducting surface needs the tangential part of
  // E = alpha D + beta x B, as the conducting walls of the edges do (gr_maxwell_wall).
  assert(inp->excision_bc != GKYL_WV_EXCISION_REFLECT);
  gr_maxwell->excision_bc = inp->excision_bc;
  gr_maxwell->rp_type = inp->rp_type == GKYL_MAXWELL_FRAME_RP_DEFAULT ? GKYL_MAXWELL_FRAME_RP_LAX :
                                                                        inp->rp_type;
  // The face of the Cartesian chart of flat space until the solver sets one.
  const double norm[3] = {1.0, 0.0, 0.0}, tau1[3] = {0.0, 1.0, 0.0}, tau2[3] = {0.0, 0.0, 1.0};
  const double shift[3] = {0.0, 0.0, 0.0};
  gkyl_maxwell_frame_face_init(
    inp->e_fact, inp->b_fact, 1.0, norm, tau1, tau2, 1.0, shift, &gr_maxwell->face
  );

  gr_maxwell->eqn.type = GKYL_EQN_GR_MAXWELL;
  gr_maxwell->eqn.num_equations = 8;
  gr_maxwell->eqn.num_waves = 6;
  gr_maxwell->eqn.num_diag = 8;

  switch (gr_maxwell->rp_type) {
    case GKYL_MAXWELL_FRAME_RP_LAX:
      gr_maxwell->eqn.waves_func = gr_maxwell_wave_lax_l;
      gr_maxwell->eqn.qfluct_func = gr_maxwell_qfluct_lax_l;
      break;

    default:
      gr_maxwell->eqn.waves_func = gr_maxwell_wave_roe_l;
      gr_maxwell->eqn.qfluct_func = gr_maxwell_qfluct_roe_l;
      break;
  }
  gr_maxwell->eqn.ffluct_func = gr_maxwell->eqn.qfluct_func;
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
  gr_maxwell->eqn.source_step_func = 0;

  gr_maxwell->eqn.set_face_geom_func = gr_maxwell_set_face_geom;
  gr_maxwell->eqn.flux_func = gr_maxwell_flux;
  gr_maxwell->eqn.joint_limiter_func = 0;
  gr_maxwell->eqn.limiter_weights_func = 0;
  gr_maxwell->eqn.char_speeds_func = gr_maxwell_riem_speeds;
  gr_maxwell->eqn.flux_jac_vec_func = gr_maxwell_flux_jac_vec;
  gr_maxwell->eqn.has_char_waves = gr_maxwell->rp_type == GKYL_MAXWELL_FRAME_RP_ROE;

  gr_maxwell->eqn.embed_geo = 0;

  gr_maxwell->eqn.flags = 0;
  GKYL_CLEAR_CU_ALLOC(gr_maxwell->eqn.flags);
  gr_maxwell->eqn.ref_count = gkyl_ref_count_init(gr_maxwell_free);
  gr_maxwell->eqn.on_dev = &gr_maxwell->eqn;

  return &gr_maxwell->eqn;
}

enum gkyl_wv_excision_bc
gkyl_wv_gr_maxwell_excision_bc(const struct gkyl_wv_eqn *eqn)
{
  const struct wv_gr_maxwell *gr_maxwell = container_of(eqn, struct wv_gr_maxwell, eqn);
  return gr_maxwell->excision_bc;
}

double
gkyl_wv_gr_maxwell_e_fact(const struct gkyl_wv_eqn *eqn)
{
  return container_of(eqn, struct wv_gr_maxwell, eqn)->e_fact;
}
