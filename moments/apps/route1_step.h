// Route 1: method-of-lines SSP-RK3 step for the conformal spacetime in the mixed scheme.
// Included by mom_update_mixed.c; GKYL_ROUTE1 unset leaves the production step untouched.
//
// One SSP-RK3 step of dq/dt = L(q) - L(e) replaces production's driver/source/transport/source/driver
// composition. e is the spacetime well-balancing reference production already uses (equilibrium state,
// equilibrium source S_eq), so e stays an exact fixed point exactly as in production.
//   rows gt, alpha, K, D, A, V: face flux divergence (single-valued face fluxes, conservative)
//                               + vacuum source + matter source (frozen midpoint fluid) - S_eq
//   face flux: central 1/2 (F(q_i) + F(q_{i+1})) with KO (default), or the HLL flux of MP5 face states
//              (GKYL_ROUTE1_RIEMANN=5, see route1_riem_divergence)
//   alpha: evolved as ln alpha (keeps C_A = A - D0 ln alpha exact under RK)
//   chi: pure source S_pure = S_64 + beta.P + 2 chi B_kk
//   P_k: D0_k S_pure (P flux = -S_pure);  H = sym D0 L(P);  B = 1/2 D0 L(beta)
//   beta: Gamma-driver rate mu (Gamma - Gamma_ref) - eta (beta - beta_ref) (production driver, gated)
//   KO (central flux only): matched conservative face flux sigma/(16h) delta^4 on q - e (ln alpha for alpha),
//       all evolved rows; G = 0 on faces whose 4-cell stencil leaves the interior.
// Env: GKYL_ROUTE1=1, GKYL_ROUTE1_RIEMANN (0 = central flux + KO, default; 5 = HLL of MP5 face states),
// GKYL_ROUTE1_KO (sigma, default 0.3; central flux only), GKYL_ROUTE1_NEWRAD (radiative ghost cells evolved with
// the stages, default 0; see route1_newrad.h), GKYL_ROUTE1_B_CENTRED (see route1_b_centred), GKYL_ROUTE1_BAND
// (upwind band width in cells, default 0 = off; GKYL_ROUTE1_BAND_DERIVED=1 bands only the parent rows and gives
// D, A, V the increments their identities imply; GKYL_ROUTE1_BAND_SPONGE adds a relaxation sponge),
// GKYL_ROUTE1_NOWB_AT_TRIGGER (see route1_nowb), GKYL_ROUTE1_MONITOR (boundary monitor interval in time units,
// default 0 = off; with GKYL_ROUTE1_IDB=1 it also reports C_D, C_A, C_V by cell depth). The reduction-identity
// drift is reported every 20 steps. Every coupled step also keeps the rest-mass ledger (route1_ledger_*); the
// fluid switches GKYL_FLUID_EXCISION and GKYL_ROUTE1_FOFC are described at their code.

#include <gkyl_wv_vacuum_einstein_conformal_priv.h>

// Fluid-only excision inside the apparent horizon (GKYL_FLUID_EXCISION=f with 0 < f < 1; unset = off).
// Hydro excision as in Hawke, Loffler & Nerozzi, PRD 71, 104006 (2005): the spacetime keeps evolving
// everywhere, only the fluid is cut out.
// - Mask: once the driver's spherical AH certificate has reported a valid root R_AH in 3 consecutive scans
//   (route1_fx_ah), the cells with r < f R_AH. The mask only grows, and only when the legality check below holds on
//   its new boundary.
// - Excised cells keep their stored state frozen (no direct write; their RHS is dropped), so their matter still
//   sources gravity exactly as before they were excised.
// - Each forward-Euler stage evaluates the RHS on a scratch copy whose excised cells hold the full row of the live
//   cell just outside the mask on the same ray (radial outflow fill). A face between a live and an excised cell
//   then carries the live-side flux, and the live cells' update is the flux-conservative one.
// - The excised cells' D-row RHS sums (faces inside the mask telescope) to the D flux through the mask surface. It
//   goes into the black-hole reservoir D_BH, combined with the SSP-RK3 weights and committed with the accepted step,
//   so sum D (grid) + D_BH changes only by the outer-boundary flux ([FX] lines).
// - Legality: on every live cell next to the mask, the outgoing radial light speed
//   -beta^i xi_i + alpha sqrt(gamma^ij xi_i xi_j) (xi = x/r) must be negative. It bounds every fluid
//   characteristic, so nothing leaves the mask. A violation is logged as [FX-ILLEGAL].
static double route1_fx_f = -2.0, route1_fx_r = 0.0, route1_fx_req = 0.0;
static int route1_fx_nvalid = 0;
static long route1_fx_n = 0, route1_fx_illegal = 0, route1_fx_nstep = 0;
static struct gkyl_array *route1_fx_mask = NULL, *route1_fx_src = NULL, *route1_fx_scr = NULL;
static double route1_fx_res = 0.0, route1_fx_stage[3], route1_fx_pend = 0.0, route1_fx_bh = 0.0;
static double route1_fx_lam = -INFINITY, route1_fx_lam_r = 0.0;

static double
route1_fx_frac(void)
{
  if (route1_fx_f < -1.0) {
    const char *v = getenv("GKYL_FLUID_EXCISION");
    route1_fx_f = v ? atof(v) : 0.0;
    if (!(route1_fx_f > 0.0 && route1_fx_f < 1.0)) route1_fx_f = 0.0;
  }
  return route1_fx_f;
}

// Called by the driver after each [AHCERT-ROOT] line.
void
route1_fx_ah(double t, int valid, double R)
{
  if (!(route1_fx_frac() > 0.0)) return;
  route1_fx_nvalid = (valid && R > 0.0) ? route1_fx_nvalid + 1 : 0;
  if (route1_fx_nvalid >= 3 && route1_fx_f*R > route1_fx_req) route1_fx_req = route1_fx_f*R;
}

static bool
route1_fx_masked(long l)
{
  return route1_fx_mask && ((const double *) gkyl_array_cfetch(route1_fx_mask, l))[0] > 0.0;
}

static double
route1_fx_rad(const gkyl_moment_app *app, const int *idx, double *xc)
{
  xc[0] = xc[1] = xc[2] = 0.0;
  gkyl_rect_grid_cell_center(&app->grid, idx, xc);
  double r = 0.0;
  for (int d = 0; d < app->ndim; ++d) r += xc[d]*xc[d];
  return sqrt(r);
}

// Outgoing radial light speed of fluid row q (lapse 5, shift 6-8, metric 9-17) at xc, r > 0.
static double
route1_fx_lambda(const double *q, const double *xc, double r)
{
  double g[3][3] = { { q[9], q[10], q[11] }, { q[12], q[13], q[14] }, { q[15], q[16], q[17] } }, gi[3][3];
  sym3_inverse(g, gi);
  double xi[3] = { xc[0]/r, xc[1]/r, xc[2]/r }, nn = 0.0, bn = 0.0;
  for (int i = 0; i < 3; ++i) {
    bn += q[6 + i]*xi[i];
    for (int j = 0; j < 3; ++j) nn += gi[i][j]*xi[i]*xi[j];
  }
  return -bn + q[5]*sqrt(fmax(nn, 0.0));
}

// Max outgoing light speed over the live cells (r >= rr) with a face neighbour inside rr.
static double
route1_fx_legal(const gkyl_moment_app *app, const struct gkyl_array *f, double rr, double *rat)
{
  double lmax = -INFINITY;
  *rat = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    double xc[3], xn[3];
    double r = route1_fx_rad(app, it.idx, xc);
    if (r < rr) continue;
    bool adj = false;
    for (int d = 0; d < app->ndim && !adj; ++d)
      for (int s = -1; s <= 1 && !adj; s += 2) {
        int j[3] = { it.idx[0], it.idx[1], it.idx[2] };
        j[d] += s;
        if (j[d] < app->local.lower[d] || j[d] > app->local.upper[d]) continue;
        adj = route1_fx_rad(app, j, xn) < rr;
      }
    if (!adj) continue;
    double lam = route1_fx_lambda(gkyl_array_cfetch(f, gkyl_range_idx(&app->local_ext, it.idx)), xc, r);
    if (lam > lmax) { lmax = lam; *rat = r; }
  }
  return lmax;
}

// Grow the mask to the requested radius when legal; check the current boundary every call.
static void
route1_fx_update(gkyl_moment_app *app, struct moment_species *fsp, double t)
{
  if (!(route1_fx_frac() > 0.0)) return;
  double rat;
  if (route1_fx_req > route1_fx_r) {
    double lam = route1_fx_legal(app, fsp->fcurr, route1_fx_req, &rat);
    if (!(lam < 0.0)) {
      gkyl_moment_app_cout(app, stderr, "[FX] t=%.6g growth to r=%.4f refused: outgoing light speed %+.4e at r=%.4f\n",
        t, route1_fx_req, lam, rat);
      route1_fx_req = route1_fx_r;
    }
    else {
      long vol = app->local_ext.volume;
      if (!route1_fx_mask) {
        route1_fx_mask = gkyl_array_new(GKYL_DOUBLE, 1, vol);
        route1_fx_src = gkyl_array_new(GKYL_DOUBLE, 1, vol);
        route1_fx_scr = gkyl_array_new(GKYL_DOUBLE, fsp->num_equations, vol);
        gkyl_array_clear(route1_fx_mask, 0.0);
        gkyl_array_clear(route1_fx_src, -1.0);
      }
      route1_fx_r = route1_fx_req;
      double dxm = app->grid.dx[0];
      long n = 0;
      struct gkyl_range_iter it;
      gkyl_range_iter_init(&it, &app->local);
      while (gkyl_range_iter_next(&it)) {
        double xc[3];
        double r = route1_fx_rad(app, it.idx, xc);
        if (r < route1_fx_r) {
          long lm = gkyl_range_idx(&app->local_ext, it.idx);
          double *mk = gkyl_array_fetch(route1_fx_mask, lm);
          mk[0] = 1.0;
          n += 1;
        }
      }
      gkyl_range_iter_init(&it, &app->local);
      while (gkyl_range_iter_next(&it)) {
        long l = gkyl_range_idx(&app->local_ext, it.idx);
        if (!route1_fx_masked(l)) continue;
        double xc[3], r = route1_fx_rad(app, it.idx, xc), u[3] = { 1.0, 0.0, 0.0 };
        if (r > 0.0) for (int d = 0; d < 3; ++d) u[d] = xc[d]/r;
        long src = -1;
        for (int k = 0; k < 40 && src < 0; ++k) {
          double rs = route1_fx_r + (0.75 + 0.5*k)*dxm;
          int j[3] = { 0, 0, 0 };
          for (int d = 0; d < app->ndim; ++d) {
            int v = app->local.lower[d] + (int) floor((rs*u[d] - app->grid.lower[d])/app->grid.dx[d]);
            j[d] = v < app->local.lower[d] ? app->local.lower[d] : v > app->local.upper[d] ? app->local.upper[d] : v;
          }
          long lj = gkyl_range_idx(&app->local_ext, j);
          if (!route1_fx_masked(lj)) src = lj;
        }
        ((double *) gkyl_array_fetch(route1_fx_src, l))[0] = (double) src;
      }
      route1_fx_n = n;
      double lam = route1_fx_legal(app, fsp->fcurr, route1_fx_r, &rat);
      gkyl_moment_app_cout(app, stderr, "[FX] t=%.6g mask r < %.4f (f = %g x R_AH): %ld cells; outgoing light speed"
        " at its boundary <= %+.4e (r=%.4f); D_BH=%.10e\n", t, route1_fx_r, route1_fx_f, n, lam, rat, route1_fx_bh);
    }
  }
  if (route1_fx_r > 0.0) {
    route1_fx_lam = route1_fx_legal(app, fsp->fcurr, route1_fx_r, &route1_fx_lam_r);
    if (!(route1_fx_lam < 0.0)) {
      route1_fx_illegal += 1;
      if (route1_fx_illegal <= 20 || route1_fx_illegal % 100 == 0)
        gkyl_moment_app_cout(app, stderr, "[FX-ILLEGAL] t=%.6g outgoing light speed %+.4e at r=%.4f on the mask"
          " boundary r=%.4f (count %ld)\n", t, route1_fx_lam, route1_fx_lam_r, route1_fx_r, route1_fx_illegal);
    }
  }
}

// RHS input with the outflow fill (the scratch copy), or fin itself when no mask is active.
static const struct gkyl_array *
route1_fx_fill(const gkyl_moment_app *app, const struct gkyl_array *fin)
{
  if (!(route1_fx_r > 0.0)) return fin;
  gkyl_array_copy(route1_fx_scr, fin);
  size_t esz = fin->esznc;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    long l = gkyl_range_idx(&app->local_ext, it.idx);
    if (!route1_fx_masked(l)) continue;
    long s = (long) ((const double *) gkyl_array_cfetch(route1_fx_src, l))[0];
    if (s >= 0) memcpy(gkyl_array_fetch(route1_fx_scr, l), gkyl_array_cfetch(fin, s), esz);
  }
  return route1_fx_scr;
}

// Drop the excised cells' RHS; route1_fx_res = h x (their D-row RHS) x cell volume (the D flux into the mask).
static void
route1_fx_drop(const gkyl_moment_app *app, struct gkyl_array *rhs, double h)
{
  route1_fx_res = 0.0;
  if (!(route1_fx_r > 0.0)) return;
  double dv = 1.0, sum = 0.0;
  for (int d = 0; d < app->ndim; ++d) dv *= app->grid.dx[d];
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    long l = gkyl_range_idx(&app->local_ext, it.idx);
    if (!route1_fx_masked(l)) continue;
    double *q = gkyl_array_fetch(rhs, l);
    sum += q[0];
    for (size_t c = 0; c < rhs->ncomp; ++c) q[c] = 0.0;
  }
  route1_fx_res = h*sum*dv;
}

// Excised cells of f set from fsrc (identical by construction; removes the round-off of the RK3 combination).
static void
route1_fx_keep(const gkyl_moment_app *app, struct gkyl_array *f, const struct gkyl_array *fsrc)
{
  if (!(route1_fx_r > 0.0)) return;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    long l = gkyl_range_idx(&app->local_ext, it.idx);
    if (route1_fx_masked(l)) memcpy(gkyl_array_fetch(f, l), gkyl_array_cfetch(fsrc, l), f->esznc);
  }
}

static void
route1_fx_report(const gkyl_moment_app *app, const struct gkyl_array *f, double t)
{
  if (!(route1_fx_frac() > 0.0)) return;
  route1_fx_nstep += 1;
  if (route1_fx_nstep % 10 != 0) return;
  double dv = 1.0, live = 0.0, mask = 0.0;
  for (int d = 0; d < app->ndim; ++d) dv *= app->grid.dx[d];
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    long l = gkyl_range_idx(&app->local_ext, it.idx);
    double D = ((const double *) gkyl_array_cfetch(f, l))[0]*dv;
    if (route1_fx_masked(l)) mask += D; else live += D;
  }
  gkyl_moment_app_cout(app, stderr, "[FX] t=%.6g r_mask=%.4f n=%ld D_live=%.14e D_mask=%.14e D_BH=%.14e"
    " sum=%.14e lambda_max=%+.3e illegal=%ld\n", t, route1_fx_r, route1_fx_n, live, mask, route1_fx_bh,
    live + mask + route1_fx_bh, route1_fx_lam, route1_fx_illegal);
}

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static bool
route1_enabled(void)
{
  const char *v = getenv("GKYL_ROUTE1");
  return v && atoi(v) != 0;
}

// KO sigma of the central flux (GKYL_ROUTE1_KO, default 0.3); not used with GKYL_ROUTE1_RIEMANN=5.
static double
route1_sigma(void)
{
  const char *v = getenv("GKYL_ROUTE1_KO");
  return v ? atof(v) : 0.3;
}

static int route1_riem(void); // the face flux selector (GKYL_ROUTE1_RIEMANN), defined with the HLL flux

static const double route1_frames[3][3][3] = { // tau1, tau2, norm (as identity_test.c / split.c)
  { {0,1,0}, {0,0,1}, {1,0,0} },
  { {0,0,1}, {1,0,0}, {0,1,0} },
  { {1,0,0}, {0,1,0}, {0,0,1} } };

static void
route1_flux(const struct moment_species *esp, int d, const double *q, double *f)
{
  double ql[77], fl[77];
  gkyl_wv_eqn_rotate_to_local(esp->equation, route1_frames[d][0], route1_frames[d][1], route1_frames[d][2], q, ql);
  gkyl_vacuum_einstein_conformal_flux(esp->vacuum_einstein_conformal_excision_threshold,
    esp->vacuum_einstein_conformal_spacetime_slicing, esp->vacuum_einstein_conformal_spacetime_evolution, ql, fl);
  gkyl_wv_eqn_rotate_to_global(esp->equation, route1_frames[d][0], route1_frames[d][1], route1_frames[d][2], fl, f);
}

// Gammatilde^i reconstructed from D_kij, exactly as gamma_driver_shift_solve.
static void
route1_gamma(const double *q, double Gam[3])
{
  double gt[3][3], gti[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      gt[i][j] = q[3*i + j];
  sym3_inverse(gt, gti);
  for (int i = 0; i < 3; ++i) {
    double acc = 0.0;
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) {
        double gjk = gti[j][k];
        if (gjk == 0.0) continue;
        for (int l = 0; l < 3; ++l)
          acc += gjk * gti[i][l] * (q[19 + 9*j + 3*l + k] + q[19 + 9*k + 3*l + j] - q[19 + 9*l + 3*j + k]);
      }
    Gam[i] = isfinite(acc) ? acc : 0.0;
  }
}

static double
route1_spure(const struct moment_species *esp, const double *q)
{
  double s[77];
  gkyl_wv_eqn_source(esp->equation, q, s);
  return s[64] + q[52]*q[65] + q[53]*q[66] + q[54]*q[67] + 2*q[64]*(q[55] + q[59] + q[63]);
}

static long
route1_nb(const gkyl_moment_app *app, const int *idx, int d, int off)
{
  int j[GKYL_MAX_DIM];
  for (int k = 0; k < app->ndim; ++k) j[k] = idx[k];
  j[d] += off;
  return gkyl_range_idx(&app->local_ext, j);
}

static bool
route1_in_local(const gkyl_moment_app *app, const int *idx, int d, int off)
{
  int v = idx[d] + off;
  return v >= app->local.lower[d] && v <= app->local.upper[d];
}

static bool
route1_in_ext(const gkyl_moment_app *app, const int *idx, int d, int off)
{
  int v = idx[d] + off;
  return v >= app->local_ext.lower[d] && v <= app->local_ext.upper[d];
}

static bool
route1_global_periodic(const gkyl_moment_app *app, int d)
{
  for (int k = 0; k < app->num_periodic_dir; ++k)
    if (app->periodic_dirs[k] == d) return true;
  return false;
}

// GKYL_ROUTE1_B_CENTRED=1 (NewRad only): B = 1/2 D0 (beta rate) with the centred stencil on the boundary
// cells too, reading the radiated beta rate of the ghosts, so one stencil ties B to beta across the faces (as
// P and H already are). Default 0: one-sided inward at a non-periodic global face (as production).
static bool
route1_b_centred(void)
{
  const char *v = getenv("GKYL_ROUTE1_B_CENTRED");
  return v && atoi(v) != 0;
}

// Periodic directions: copy the ghosts of a rate-like array (rate, lp) from across the seam, so stencils that
// read them see the same values as anywhere else. Fills edge and corner ghosts too. No-op without periodic
// directions.
static void
route1_periodic_sync(const gkyl_moment_app *app, struct gkyl_array *a)
{
  if (app->num_periodic_dir == 0) return;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local_ext);
  while (gkyl_range_iter_next(&it)) {
    int j[GKYL_MAX_DIM];
    bool wrap = false;
    for (int d = 0; d < app->ndim; ++d) {
      j[d] = it.idx[d];
      if (!route1_global_periodic(app, d)) continue;
      int n = app->local.upper[d] - app->local.lower[d] + 1;
      if (j[d] < app->local.lower[d]) { j[d] += n; wrap = true; }
      else if (j[d] > app->local.upper[d]) { j[d] -= n; wrap = true; }
    }
    if (wrap)
      memcpy(gkyl_array_fetch(a, gkyl_range_idx(&app->local_ext, it.idx)),
        gkyl_array_cfetch(a, gkyl_range_idx(&app->local_ext, j)), a->esznc);
  }
}

// Depth in cells below the nearest non-periodic global face: 0 on the outermost interior cell, negative on
// ghosts, large when every direction is periodic.
static int
route1_depth(const gkyl_moment_app *app, const int *idx)
{
  int dep = 1 << 30;
  for (int d = 0; d < app->ndim; ++d) {
    if (route1_global_periodic(app, d)) continue;
    int a = idx[d] - app->global.lower[d], b = app->global.upper[d] - idx[d];
    if (a < dep) dep = a;
    if (b < dep) dep = b;
  }
  return dep;
}

// GKYL_ROUTE1_BAND=W (> 0): upwind band of W cells before the non-periodic outer faces (see route1_rhs).
static int
route1_band_width(void)
{
  const char *v = getenv("GKYL_ROUTE1_BAND");
  return v ? atoi(v) : 0;
}

// GKYL_ROUTE1_BAND_SPONGE=kappa (> 0): relaxation sponge d_t q -= kappa w (q - e) on every evolved row the band acts
// on (0..54 and 64..67; ln alpha for alpha), w = route1_band_weight (the band's cos^2 ramp), e the held equilibrium
// (flat values without one). Zeroth order, so the principal symbol is unchanged; B and chi2 follow beta and P through
// their derivations. Zero on the hold. A standard sponge layer (our own addition); kappa = 0.75/dx, the band's own
// value, not tuned. Unset = off.
static double
route1_band_sponge(void)
{
  static double k = -1.0;
  if (k < 0.0) {
    const char *v = getenv("GKYL_ROUTE1_BAND_SPONGE");
    k = v ? atof(v) : 0.0;
    if (!(k > 0.0)) k = 0.0;
    if (k > 0.0) fprintf(stderr, "[SP] band sponge: d_t q -= %g w (q - e) on rows 0..54, 64..67 (ln alpha) inside the band\n", k);
  }
  return k;
}

// Flat-space value of row m (gt = delta, ln alpha = 0, chi = 1, everything else 0), the sponge's e without a held equilibrium.
static double
route1_flat_row(int m)
{
  return (m == 0 || m == 4 || m == 8 || m == 64) ? 1.0 : 0.0;
}

// Ramp of the band: 1 on the boundary face (outer cell depth -1), cos^2 down to 0 at depth W.
static double
route1_band_weight(int d, int W)
{
  if (d < 0) return 1.0;
  if (d >= W) return 0.0;
  double c = cos(0.5*M_PI*(d + 1.0)/(W + 1.0));
  return c*c;
}

// GKYL_ROUTE1_BAND_DERIVED=1: the band's face terms act on the parent rows only (gt, ln alpha, K, beta, chi);
// D, A and V take the increments implied by their parents (route1_band_derive), as B follows beta and P
// follows chi. Default 0: every evolved row gets its own face term.
static bool
route1_band_derived(void)
{
  const char *v = getenv("GKYL_ROUTE1_BAND_DERIVED");
  return v && atoi(v) != 0;
}

// The band's one global speed: the largest characteristic speed over the box and the three directions in the state
// of the first call. Fixed for the run, so the band stays linear.
static double
route1_band_speed(gkyl_moment_app *app, const struct moment_species *esp, const struct gkyl_array *u)
{
  static double s = -1.0;
  if (s >= 0) return s;
  s = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    const double *q = gkyl_array_cfetch(u, gkyl_range_idx(&app->local_ext, it.idx));
    for (int d = 0; d < app->ndim; ++d) {
      double ql[77];
      gkyl_wv_eqn_rotate_to_local(esp->equation, route1_frames[d][0], route1_frames[d][1], route1_frames[d][2], q, ql);
      double c = gkyl_wv_eqn_max_speed(esp->equation, ql);
      if (isfinite(c) && c > s) s = c;
    }
  }
  gkyl_moment_app_cout(app, stderr, "[ROUTE1] upwind band: W=%d cells, s=%g (largest characteristic speed at the"
    " first step)\n", route1_band_width(), s);
  if (route1_band_derived())
    gkyl_moment_app_cout(app, stderr, "[ROUTE1] band derived: face terms on gt, ln alpha, K, beta, chi; D, A, V"
      " follow (GKYL_ROUTE1_BAND_DERIVED)\n");
  return s;
}

struct route1_work {
  struct gkyl_array *L, *G, *sp, *lp, *u1, *u2, *rate;
  struct gkyl_array *band;  // GKYL_ROUTE1_BAND: the band's contribution to the rate
  struct gkyl_array *bandv; // GKYL_ROUTE1_BAND_DERIVED: gt^kl R_kl, gt^kl R_ki (route1_band_derive)
  struct gkyl_array *idb0;  // GKYL_ROUTE1_IDB: C_D 27, C_A 3, C_V 3 on every local cell at route-1 start
  struct gkyl_array *Fe[3], *spe; // F_d(e), S_pure(e): constant, computed once
  struct gkyl_array *id0;   // reduction residuals at route-1 start (C_D 27, C_A 3, C_P 3, C_B 9, C_H 9)
  struct gkyl_array *gh;    // GKYL_ROUTE1_NEWRAD: evolved ghost states, kept between steps
  struct gkyl_array *RF, *ri; // face fluxes of one direction; flux-divergence rate summed over directions
  long steps;
  bool lalpha_checked;
};
static struct route1_work route1_w;

#include "route1_newrad.h"

// Band increments of D, A and V implied by the parent band rates R in band (gt rows 0..8, ln alpha row 9):
//   D_kij: 1/2 D0_k R_ij        A_k: D0_k R_9
//   V_i:   1/2 D0_i (gt^kl R_kl) - 1/2 D0_l (gt^kl R_ki)     (Vtilde_i = gt^kl (D_ikl - D_lki))
// On a boundary cell D0 reads the ghost's share of the band. The NewRad ghost rate carries (r_p/r)^N times
// the actual rate of its inward cell p (in alpha, not ln alpha), so the band moves the ghost's gt by
// (r_p/r)^N R_ij(p) and its ln alpha by (r_p/r)^N (alpha_p/alpha) R_9(p); without NewRad the share is 0.
// Each increment is a centred difference of one value per cell, i.e. a difference of single-valued face
// values, so interior sums change only through the boundary faces. C_D and C_A are kept exactly, boundary
// cells included. C_V is kept up to the terms R d(gt^kl) and (d_t gt^kl)(D_ikl - D_lki), second order in the
// deviation, which the flux form leaves out. aux (10 components per cell) holds gt^kl R_kl and gt^kl R_ki
// (index 1 + 3l + i), on the band cells and the face ghosts.
static void
route1_band_derive(gkyl_moment_app *app, const struct gkyl_array *u, struct gkyl_array *band,
  struct gkyl_array *aux, int band_w)
{
  int ndim = app->ndim;
  bool nr = route1_newrad_enabled();
  double npow = route1_newrad_power();
  struct gkyl_range_iter it;
  gkyl_array_clear(aux, 0.0);
  gkyl_range_iter_init(&it, &app->local_ext);
  while (gkyl_range_iter_next(&it)) {
    int s[3];
    int layer = route1_ghost_dir(app, it.idx, s);
    long l = gkyl_range_idx(&app->local_ext, it.idx);
    const double *q = gkyl_array_cfetch(u, l);
    double *R = gkyl_array_fetch(band, l);
    if (layer == 0) {
      if (route1_depth(app, it.idx) > band_w) continue;
    }
    else {
      // face ghosts (one boundary direction) are the only ghosts a centred D0 on local reads
      if (!nr || layer != 1 || abs(s[0]) + abs(s[1]) + abs(s[2]) != 1) continue;
      int ip[GKYL_MAX_DIM];
      for (int d = 0; d < ndim; ++d) ip[d] = it.idx[d] - s[d];
      long lp = gkyl_range_idx(&app->local_ext, ip);
      const double *Rp = gkyl_array_cfetch(band, lp), *qp = gkyl_array_cfetch(u, lp);
      double scale = npow >= 0 ? pow(route1_radius(app, ip)/route1_radius(app, it.idx), npow) : 0.0;
      for (int m = 0; m < 9; ++m) R[m] = scale*Rp[m];
      R[9] = scale*qp[9]*Rp[9]/q[9];
    }
    double *a = gkyl_array_fetch(aux, l), gt[3][3], gti[3][3];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        gt[i][j] = q[3*i + j];
    sym3_inverse(gt, gti);
    for (int k = 0; k < 3; ++k)
      for (int m = 0; m < 3; ++m) {
        a[0] += gti[k][m]*R[3*k + m];
        for (int i = 0; i < 3; ++i) a[1 + 3*m + i] += gti[k][m]*R[3*k + i];
      }
  }
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    if (route1_depth(app, it.idx) > band_w + 1) continue;
    double *bd = gkyl_array_fetch(band, gkyl_range_idx(&app->local_ext, it.idx));
    for (int m = 19; m < 52; ++m) bd[m] = 0.0;
    for (int k = 0; k < ndim; ++k) {
      double h = app->grid.dx[k];
      const double *rp = gkyl_array_cfetch(band, route1_nb(app, it.idx, k, 1));
      const double *rm = gkyl_array_cfetch(band, route1_nb(app, it.idx, k, -1));
      const double *ap = gkyl_array_cfetch(aux, route1_nb(app, it.idx, k, 1));
      const double *am = gkyl_array_cfetch(aux, route1_nb(app, it.idx, k, -1));
      for (int ij = 0; ij < 9; ++ij) bd[19 + 9*k + ij] = 0.5*(rp[ij] - rm[ij])/(2*h);
      bd[46 + k] = (rp[9] - rm[9])/(2*h);
      bd[49 + k] += 0.5*(ap[0] - am[0])/(2*h);
      for (int i = 0; i < 3; ++i) bd[49 + i] -= 0.5*(ap[1 + 3*k + i] - am[1 + 3*k + i])/(2*h);
    }
  }
}

// Reduction residuals of state u at interior cell idx (central D0, ln alpha).
static void
route1_residuals(const gkyl_moment_app *app, const struct gkyl_array *u, const int *idx, double *c)
{
  const double *q = gkyl_array_cfetch(u, gkyl_range_idx(&app->local_ext, idx));
  int n = 0;
  for (int k = 0; k < 3; ++k) {
    const double *p = gkyl_array_cfetch(u, route1_nb(app, idx, k, 1)), *m = gkyl_array_cfetch(u, route1_nb(app, idx, k, -1));
    double h = app->grid.dx[k];
    for (int ij = 0; ij < 9; ++ij) c[n++] = q[19+9*k+ij] - 0.5*(p[ij]-m[ij])/(2*h);
  }
  for (int k = 0; k < 3; ++k) {
    const double *p = gkyl_array_cfetch(u, route1_nb(app, idx, k, 1)), *m = gkyl_array_cfetch(u, route1_nb(app, idx, k, -1));
    double h = app->grid.dx[k];
    c[n++] = q[46+k] - (log(p[9])-log(m[9]))/(2*h);
    c[n++] = q[65+k] - (p[64]-m[64])/(2*h);
    for (int j = 0; j < 3; ++j) c[n++] = q[55+3*k+j] - 0.5*(p[52+j]-m[52+j])/(2*h);
    for (int j = 0; j < 3; ++j) c[n++] = q[68+3*k+j] - 0.5*((p[65+j]-m[65+j])/(2*h));
  }
  // H: complete the symmetric part with D0_j P_k
  n = 27;
  for (int k = 0; k < 3; ++k) {
    n += 2 + 3;
    for (int j = 0; j < 3; ++j) {
      const double *p = gkyl_array_cfetch(u, route1_nb(app, idx, j, 1)), *m = gkyl_array_cfetch(u, route1_nb(app, idx, j, -1));
      c[n++] -= 0.5*(p[65+k]-m[65+k])/(2*app->grid.dx[j]);
    }
  }
}
#define ROUTE1_NRES 51

static bool
route1_check_interior(const gkyl_moment_app *app, const int *idx)
{
  for (int d = 0; d < app->ndim; ++d)
    if (idx[d] - app->local.lower[d] < 3 || app->local.upper[d] - idx[d] < 3) return false;
  return true;
}

static void
route1_report(gkyl_moment_app *app, const struct gkyl_array *u, double t)
{
  const char *names[5] = { "C_D", "C_A", "C_P", "C_B", "C_H" };
  double worst[5] = { 0 }, c[ROUTE1_NRES];
  bool init = route1_w.id0 == NULL;
  if (init) route1_w.id0 = gkyl_array_new(GKYL_DOUBLE, ROUTE1_NRES, app->local_ext.volume);
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    if (!route1_check_interior(app, it.idx)) continue;
    double *c0 = gkyl_array_fetch(route1_w.id0, gkyl_range_idx(&app->local_ext, it.idx));
    route1_residuals(app, u, it.idx, c);
    if (init) { memcpy(c0, c, sizeof c); continue; }
    for (int m = 0; m < ROUTE1_NRES; ++m) {
      int g = m < 27 ? 0 : ((m-27) % 8 == 0 ? 1 : (m-27) % 8 == 1 ? 2 : (m-27) % 8 < 5 ? 3 : 4);
      worst[g] = fmax(worst[g], fabs(c[m] - c0[m]));
    }
  }
  if (init) {
    if (route1_riem())
      gkyl_moment_app_cout(app, stderr, "[ROUTE1] t=%.6g face flux HLL of MP5 face states (mode 5): reduction residuals"
        " captured\n", t);
    else
      gkyl_moment_app_cout(app, stderr, "[ROUTE1] t=%.6g face flux central + KO sigma=%g: reduction residuals captured\n",
        t, route1_sigma());
    for (int s = 0; s < app->num_species && route1_newrad_enabled(); ++s)
      if (app->species[s].has_vacuum_einstein_conformal)
        gkyl_moment_app_cout(app, stderr, "[ROUTE1] newrad ghosts: N=%g v_g=%g\n", route1_newrad_power(),
          route1_newrad_vgauge(app->species[s].vacuum_einstein_conformal_spacetime_slicing));
    if (route1_newrad_enabled() && route1_b_centred())
      gkyl_moment_app_cout(app, stderr, "[ROUTE1] shift boundary: B centred on boundary cells\n");
    return;
  }
  gkyl_moment_app_cout(app, stderr, "[ROUTE1-ID] t=%.6g step=%ld max|C-C0| (interior, 3 cells in):", t, route1_w.steps);
  for (int g = 0; g < 5; ++g) gkyl_moment_app_cout(app, stderr, " %s=%.2e", names[g], worst[g]);
  gkyl_moment_app_cout(app, stderr, "\n");
}

static bool
route1_idb_enabled(void)
{
  const char *v = getenv("GKYL_ROUTE1_IDB");
  return v && atoi(v) != 0;
}

// GKYL_ROUTE1_IDB=1 (with the monitor): one line [ROUTE1-IDB] per monitor line with max|C - C0| of C_D (27,
// D_kij - 1/2 D0_k gt_ij), C_A (3, A_k - D0_k ln alpha) and C_V (3, V_i - gt^kl (D_ikl - D_lki)) by depth of
// the cell below the nearest non-periodic face: 0, 1, 2, 3, 4-5, >= 6. D0 on the boundary cells reads the
// ghosts. The first call (valid ghosts at route-1 start) captures C0. Diagnostic; default off.
static void
route1_idb(gkyl_moment_app *app, const struct gkyl_array *u, double t)
{
  bool init = route1_w.idb0 == NULL;
  if (init) route1_w.idb0 = gkyl_array_new(GKYL_DOUBLE, 33, app->local_ext.volume);
  double worst[3][6] = { { 0 } };
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    long l = gkyl_range_idx(&app->local_ext, it.idx);
    const double *q = gkyl_array_cfetch(u, l);
    double c[33] = { 0 }, gt[3][3], gti[3][3];
    for (int k = 0; k < app->ndim; ++k) {
      const double *p = gkyl_array_cfetch(u, route1_nb(app, it.idx, k, 1)), *m = gkyl_array_cfetch(u, route1_nb(app, it.idx, k, -1));
      double h = app->grid.dx[k];
      for (int ij = 0; ij < 9; ++ij) c[9*k + ij] = q[19 + 9*k + ij] - 0.5*(p[ij] - m[ij])/(2*h);
      c[27 + k] = q[46 + k] - (log(p[9]) - log(m[9]))/(2*h);
    }
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        gt[i][j] = q[3*i + j];
    sym3_inverse(gt, gti);
    for (int i = 0; i < 3; ++i) {
      c[30 + i] = q[49 + i];
      for (int k = 0; k < 3; ++k)
        for (int m = 0; m < 3; ++m)
          c[30 + i] -= gti[k][m]*(q[19 + 9*i + 3*k + m] - q[19 + 9*m + 3*k + i]);
    }
    double *c0 = gkyl_array_fetch(route1_w.idb0, l);
    if (init) { memcpy(c0, c, sizeof c); continue; }
    int d = route1_depth(app, it.idx), b = d <= 3 ? d : (d <= 5 ? 4 : 5);
    for (int m = 0; m < 33; ++m) {
      int g = m < 27 ? 0 : (m < 30 ? 1 : 2);
      worst[g][b] = fmax(worst[g][b], fabs(c[m] - c0[m]));
    }
  }
  if (init) {
    gkyl_moment_app_cout(app, stderr, "[ROUTE1] t=%.6g identities by depth (GKYL_ROUTE1_IDB): C0 captured\n", t);
    return;
  }
  const char *names[3] = { "C_D", "C_A", "C_V" };
  gkyl_moment_app_cout(app, stderr, "[ROUTE1-IDB] t=%.6g max|C-C0| at depth 0,1,2,3,4-5,>=6:", t);
  for (int g = 0; g < 3; ++g)
    gkyl_moment_app_cout(app, stderr, " %s=%.2e,%.2e,%.2e,%.2e,%.2e,%.2e", names[g], worst[g][0], worst[g][1],
      worst[g][2], worst[g][3], worst[g][4], worst[g][5]);
  gkyl_moment_app_cout(app, stderr, "\n");
}

// GKYL_ROUTE1_MONITOR=T (> 0): every T time units one line [ROUTE1-MON] with max|alpha - 1|, max|trK|,
// max|beta|, the maximum over the 27 D and over the 3 A components (q - e; flat values without e), over the
// outer 3 layers (depth < 3) and over the box. Values of this rank only. Diagnostic; default off.
static void
route1_monitor(gkyl_moment_app *app, const struct gkyl_array *u, const struct gkyl_array *e, double t)
{
  static long last = -1;
  const char *ev = getenv("GKYL_ROUTE1_MONITOR");
  double every = ev ? atof(ev) : 0.0;
  if (every <= 0) return;
  long slot = (long) floor(t/every + 1e-6);
  if (slot == last) return;
  last = slot;
  double v[2][5] = { { 0 } };
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    long l = gkyl_range_idx(&app->local_ext, it.idx);
    const double *q = gkyl_array_cfetch(u, l), *qe = e ? gkyl_array_cfetch(e, l) : NULL;
    double c[5] = { 0 }, b2 = 0.0;
    c[0] = fabs(q[9] - (qe ? qe[9] : 1.0));
    c[1] = fabs(route1_trk(q) - (qe ? route1_trk(qe) : 0.0));
    for (int j = 0; j < 3; ++j) {
      double d = q[52 + j] - (qe ? qe[52 + j] : 0.0);
      b2 += d*d;
    }
    c[2] = sqrt(b2);
    for (int m = 19; m < 46; ++m) c[3] = fmax(c[3], fabs(q[m] - (qe ? qe[m] : 0.0)));
    for (int m = 46; m < 49; ++m) c[4] = fmax(c[4], fabs(q[m] - (qe ? qe[m] : 0.0)));
    bool outer = route1_depth(app, it.idx) < 3;
    for (int k = 0; k < 5; ++k) {
      v[1][k] = fmax(v[1][k], c[k]);
      if (outer) v[0][k] = fmax(v[0][k], c[k]);
    }
  }
  gkyl_moment_app_cout(app, stderr, "[ROUTE1-MON] t=%.6g outer3 a=%.4e k=%.4e b=%.4e D=%.4e A=%.4e"
    " box a=%.4e k=%.4e b=%.4e D=%.4e A=%.4e\n", t, v[0][0], v[0][1], v[0][2], v[0][3], v[0][4],
    v[1][0], v[1][1], v[1][2], v[1][3], v[1][4]);
  if (route1_idb_enabled() && route1_w.idb0) route1_idb(app, u, t);
}

// MC limiter: limiter_function of moments/zero/wave_prop.c (static there) for GKYL_MONOTONIZED_CENTERED.
static inline double
route1_mc_limiter(double r)
{
  return fmax(0.0, fmin(fmin((2.0 * r), ((1.0 + r) / 2.0)), 2.0));
}

// Slowest and fastest characteristic speed of state q along d: -beta^d -/+ alpha sqrt(F gt^dd), F = max(chi^2, slicing
// term) (1+log: 2 chi^2/alpha), the physical speeds of the library HLL (wave_hll); no Gamma-driver term.
static void
route1_hll_speeds(const struct moment_species *esp, int d, const double *q, double *lo, double *hi)
{
  double gt[3][3], gti[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) gt[i][j] = q[3*i + j];
  sym3_inverse(gt, gti);
  double chi = q[64], al = q[9], F = chi*chi, b = q[52 + d];
  if (esp->vacuum_einstein_conformal_spacetime_slicing == GKYL_1PLUSLOG_SLICING) F = fmax(F, 2.0*chi*chi/al);
  double c = al*sqrt(fmax(0.0, F*gti[d][d]));
  *lo = -b - c; *hi = -b + c;
  if (!isfinite(*lo) || !isfinite(*hi)) { *lo = 0.0; *hi = 0.0; }
}

// GKYL_ROUTE1_RIEMANN: the face flux of route 1. 0 (default): the central flux with KO (step 5 of route1_rhs).
// 5: the HLL flux of MP5 face states (route1_riem_divergence), no KO. Any other value is refused.
static int
route1_riem(void)
{
  static int m = -1;
  if (m < 0) {
    const char *v = getenv("GKYL_ROUTE1_RIEMANN");
    m = v ? atoi(v) : 0;
    if (m != 0 && m != 5) {
      fprintf(stderr, "[ROUTE1] GKYL_ROUTE1_RIEMANN=%d: only 0 (central flux + KO) and 5 (HLL) exist\n", m);
      exit(2);
    }
    if (m == 5) fprintf(stderr, "[HLL5] mode 5: HLL flux of MP5 face states (u5 + mp_limiter of mp_scheme.c) on the"
      " deviation from the equilibrium, physical speeds only; band faces and a non-finite MP5 flux use the library's"
      " wave_prop HLL with the MC limiter; every evolved row; KO off\n");
  }
  return m;
}

// MP5 face states for GKYL_ROUTE1_RIEMANN=5: Gkeyll's u5 recovery and mp_limiter, copied verbatim from
// moments/zero/mp_scheme.c (Suresh & Huynh 1997; Peterson & Hammett 2013 Eqs 3.44-3.57, alpha 4, eps 0).
static inline double
route1_mp_minmod_2(double x, double y)
{
  if (x>0 && y>0)
    return fmin(x,y);
  if (x<0 && y<0)
    return fmax(x,y);
  return 0.0;
}

static inline double
route1_mp_minmod_4(double x, double y, double z, double w)
{
  if (x>0 && y>0 && z>0 && w>0)
    return fmin(fmin(x,y),fmin(z,w));
  if (x<0 && y<0 && z<0 && w<0)
    return fmax(fmax(x,y),fmax(z,w));
  return 0.0;
}

static inline double
route1_mp_median(double x, double y, double z)
{
  return x + route1_mp_minmod_2(y-x,z-x);
}

static inline double
route1_mp_min_3(double x, double y, double z)
{
  return fmin(x,fmin(y,z));
}

static inline double
route1_mp_max_3(double x, double y, double z)
{
  return fmax(x,fmax(y,z));
}

// mp_limiter of mp_scheme.c, verbatim apart from the helper names.
static inline double
route1_mp_limiter(double qe, double q2m, double q1m, double q0, double q1p, double q2p)
{
  double alpha = 4.0;
  double eps = 0.0;
  double qmp = q0 + route1_mp_minmod_2(q1p-q0, alpha*(q0-q1m));
  if ((qe-q0)*(qe-qmp)<eps) return qe;
  double d1m = q2m + q0 - 2*q1m;
  double d0 = q1m + q1p - 2*q0;
  double d1p = q0 + q2p - 2*q1p;
  double dp_m4 = route1_mp_minmod_4(4*d0-d1p, 4*d1p-d0, d0, d1p);
  double dm_m4 = route1_mp_minmod_4(4*d1m-d0, 4*d0-d1m, d1m, d0);
  double qul = q0 + alpha*(q0-q1m);
  double qavg = 0.5*(q0+q1p);
  double qmd = qavg - 0.5*dp_m4;
  double qlc = q0 + 0.5*(q0-q1m) + 4.0/3.0*dm_m4;
  double qmin = fmax(route1_mp_min_3(q0,q1p,qmd), route1_mp_min_3(q0,qul,qlc));
  double qmax = fmin(route1_mp_max_3(q0,q1p,qmd), route1_mp_max_3(q0,qul,qlc));
  return route1_mp_median(qe, qmin, qmax);
}

// u5 recovery + MP limiter at the face between cells c[2] (left) and c[3] (right); c[0..5] = cells i-2..i+3.
static inline void
route1_mp5_face(const double c[6], double *wl, double *wr)
{
  double ol = 1.0/30.0*c[0] - 13.0/60.0*c[1] + 47.0/60.0*c[2] + 9.0/20.0*c[3] - 1.0/20.0*c[4];
  double orr = -1.0/20.0*c[1] + 9.0/20.0*c[2] + 47.0/60.0*c[3] - 13.0/60.0*c[4] + 1.0/30.0*c[5];
  *wr = route1_mp_limiter(orr, c[5], c[4], c[3], c[2], c[1]);
  *wl = route1_mp_limiter(ol, c[0], c[1], c[2], c[3], c[4]);
}

// Fastest |speed| of state q along d: library max speed in the rotated frame; with the driver (mu > 0) also
// |beta^d| + sqrt(4 mu/3 gt^dd).
static double
route1_riem_speed(const struct moment_species *esp, int d, const double *q, double mu)
{
  double ql[77];
  gkyl_wv_eqn_rotate_to_local(esp->equation, route1_frames[d][0], route1_frames[d][1], route1_frames[d][2], q, ql);
  double s = gkyl_wv_eqn_max_speed(esp->equation, ql);
  if (!isfinite(s)) s = 0.0;
  if (mu > 0.0) {
    double gt[3][3], gti[3][3];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) gt[i][j] = q[3*i + j];
    sym3_inverse(gt, gti);
    double v = fabs(q[52 + d]) + sqrt(fmax(0.0, 4.0*mu/3.0*gti[d][d]));
    if (isfinite(v) && v > s) s = v;
  }
  return s;
}

// Rows route 1 takes from the face fluxes and the face dissipation: 0..54 and 64..67.
static bool route1_riem_row(int m) { return m < 55 || (m >= 64 && m < 68); }

// Step limit of the HLL flux and the band (GKYL_ROUTE1_RIEMANN=5): their dissipation is explicit, so the step must
// respect its own RK3 limit (real-axis extent 2.5127 of SSP-RK3's stability region). The bound is the one of the
// SLIP form (Jameson 1995), whose sawtooth rate -2 (s_i+1/2 + s_i-1/2)/dx per direction is at least the HLL form's
// (with theta in [0, 2] its dissipation coefficient is at most |sL|, sR); the band's face terms 1/2 s_b w_f/dx (q_n - q)
// give -s_b (w_+ + w_-)/dx on the same rows; they add. Frozen-coefficient bound per cell, summed over the directions
// (the 3D checkerboard), maximised over the box:
//   dt <= 0.95 x 2.5127 / max_cells sum_d [2 (s_d,+ + s_d,-) + s_b (w_+ + w_-)]/dx_d,
// s_d,+- = max of route1_riem_speed (library max speed, with the Gamma-driver term) of the cell and its neighbour, so
// the limit is conservative (dt a little smaller than needed). The 0.95 margin covers the change of s within a step.
// Returns DBL_MAX with the central flux (no code path changes). Single block.
static double
route1_riem_max_dt(gkyl_moment_app *app, const struct moment_species *esp, const struct gkyl_array *u)
{
  if (!route1_riem()) return DBL_MAX;
  int ndim = app->ndim, band_w = route1_band_width();
  double mu = 0.0;
  // route1_rhs's driver condition without the reference test: the reference is captured inside the step that activates
  // the driver, whose stages already use the driver speed, so the limit includes it from that step on.
  if (ndim >= 2 && mixed_experimental_flag_enabled("GKYL_GAMMA_DRIVER") && !mixed_dyn_collapse_hold_phase(app)) {
    mu = atof(getenv("GKYL_GAMMA_DRIVER"));
    if (mu == 0.0) mu = 0.75;
  }
  double sb = band_w > 0 ? route1_band_speed(app, esp, u) : 0.0;
  double lmax = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    const double *q = gkyl_array_cfetch(u, gkyl_range_idx(&app->local_ext, it.idx));
    int dc = route1_depth(app, it.idx);
    double lam = 0.0;
    for (int d = 0; d < ndim; ++d) {
      double sc = route1_riem_speed(esp, d, q, mu), a = 0.0;
      for (int side = -1; side <= 1; side += 2) {
        const double *qn = gkyl_array_cfetch(u, route1_nb(app, it.idx, d, side));
        double sn = route1_riem_speed(esp, d, qn, mu);
        a += 2.0*fmax(sc, isfinite(sn) ? sn : 0.0);
        if (band_w > 0 && dc <= band_w) {
          int jn[GKYL_MAX_DIM];
          for (int k = 0; k < ndim; ++k) jn[k] = it.idx[k];
          jn[d] += side;
          int dn = route1_depth(app, jn);
          a += sb*route1_band_weight(dc < dn ? dc : dn, band_w);
        }
      }
      lam += a/app->grid.dx[d];
    }
    if (isfinite(lam) && lam > lmax) lmax = lam;
  }
  double dt = lmax > 0.0 ? 0.95*2.5127/lmax : DBL_MAX;
  static int said = 0; // once, and once more when the driver term turns on
  if (said == 0 || (said == 1 && mu > 0.0)) {
    gkyl_moment_app_cout(app, stderr, "[RIEM] step limit (HLL + band, RK3): dt <= 0.95 x 2.5127 / max sum_d [2 (s+ + s-) +"
      " s_b (w+ + w-)]/dx_d = %g (driver term %s)\n", dt, mu > 0.0 ? "on" : "off");
    said = mu > 0.0 ? 2 : 1;
  }
  return dt;
}

// GKYL_ROUTE1_RIEMANN=5: face fluxes along d, then ri -= (F_i+1/2 - F_i-1/2)/h on local (ri accumulates over
// directions). RF: face i+1/2 at cell i. Fe: cached F_d(e) per cell (NULL without e). Gc: cell fluxes G = F(u) - F(e).
// Interior faces: MP5 face states (route1_mp5_face) of w = q - e (ln alpha for alpha), q_L = e_i + w_L,
// q_R = e_i+1 + w_R, and their HLL flux
//   F = (sR G(q_L) - sL G(q_R) + sL sR (w_R - w_L))/(sR - sL),
// sL = min(0, slowest), sR = max(0, fastest) of the physical speeds (route1_hll_speeds) of the two cells and the two
// face states. Band faces (band weight > 0, the outer boundary face included) and a face whose MP5 flux is not finite
// take the library's wave_prop HLL instead, advanced by SSP-RK3:
//  - two waves exactly as wave_hll (wv_vacuum_einstein_conformal.c:1159-1171): the middle state
//      w_m = (sR w_R - sL w_L + G_L - G_R)/(sR - sL),  W0 = w_m - w_L,  W1 = w_R - w_m;
//  - the MC limiter, r from the same wave at the upwind neighbour face (by sign(s_p)): on band faces one theta per wave
//    from the dot product over rows 0..67, as limit_waves (wave_prop.c:237-270; the library's mnorm = 68, chi's
//    Hessian slots excluded); elsewhere one theta per row per wave, r = W_nb[m]/W[m] (the two HLL waves are jump
//    splits of a 77-row system, not characteristic fields, so the dot-product ratio leaves 1 in smooth data);
//  - the first-order HLL flux plus the limited correction, which collects to
//      F = 1/2 (G_i + G_i+1) - 1/2 [ |sL| (1 - theta_0) W0 + sR (1 - theta_1) W1 ],
//    without wave_prop's (1 - |s| dt/dx) factor (its single-step time accuracy; SSP-RK3 replaces it).
// Every evolved row in every direction. One value per face: flux conservative. The jumps are of the deviation from
// the equilibrium, which is the well-balancing; the cell flux is route 1's own (the library's chi and P rows are
// written for frozen chi). gkyl_vacuum_einstein_conformal_flux writes only rows 0-51, 64 and 65, while rot_to_global
// copies 0-67, so rows 9, 52-63 and 66-67 of a cell flux are rotations of uninitialised memory: only rows m < 52,
// m != 9 are taken, the rest is zeroed explicitly.
static void
route1_riem_divergence(gkyl_moment_app *app, const struct moment_species *esp, const struct gkyl_array *u,
  const struct gkyl_array *e, const struct gkyl_array *Fe, int d, struct gkyl_array *RF, struct gkyl_array *ri,
  const struct gkyl_array *Gc)
{
  int bw = route1_band_width();
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local_ext);
  while (gkyl_range_iter_next(&it)) {
    bool ok = it.idx[d] >= app->local.lower[d] - 1 && it.idx[d] <= app->local.upper[d];
    for (int k = 0; k < app->ndim && ok; ++k)
      if (k != d && (it.idx[k] < app->local.lower[k] || it.idx[k] > app->local.upper[k])) ok = false;
    if (!ok) continue;
    const double *q[4], *qe[4] = { 0 };
    for (int o = -1; o <= 2; ++o) {
      long lo = route1_nb(app, it.idx, d, o);
      q[o+1] = gkyl_array_cfetch(u, lo);
      if (e) qe[o+1] = gkyl_array_cfetch(e, lo);
    }
    double w4[4][77], gl[4][77];
    for (int o = 0; o < 4; ++o) {
      const double *go = gkyl_array_cfetch(Gc, route1_nb(app, it.idx, d, o - 1));
      for (int m = 0; m < 77; ++m) {
        w4[o][m] = (m == 9 ? log(q[o][9]) : q[o][m]) - (e ? (m == 9 ? log(qe[o][9]) : qe[o][m]) : 0.0);
        gl[o][m] = (m < 52 && m != 9) ? go[m] : 0.0;
      }
    }
    double W[3][2][77], s3l[3], s3r[3];
    for (int k = 0; k < 3; ++k) { // faces i-1/2, i+1/2, i+3/2: each its own speeds, as the library does per face
      double loA, hiA, loB, hiB;
      route1_hll_speeds(esp, d, q[k], &loA, &hiA);
      route1_hll_speeds(esp, d, q[k+1], &loB, &hiB);
      s3l[k] = fmin(0.0, fmin(loA, loB)); s3r[k] = fmax(0.0, fmax(hiA, hiB));
      double dsk = s3r[k] - s3l[k];
      for (int m = 0; m < 77; ++m) {
        double wm = dsk > 0.0 ? (s3r[k]*w4[k+1][m] - s3l[k]*w4[k][m] + gl[k][m] - gl[k+1][m])/dsk
                              : 0.5*(w4[k][m] + w4[k+1][m]);
        W[k][0][m] = wm - w4[k][m];
        W[k][1][m] = w4[k+1][m] - wm;
      }
    }
    bool band = false; // band face: the library rule
    if (bw > 0) {
      int jn[GKYL_MAX_DIM];
      for (int k = 0; k < app->ndim; ++k) jn[k] = it.idx[k];
      jn[d] += 1;
      int dc = route1_depth(app, it.idx), dn = route1_depth(app, jn);
      band = route1_band_weight(dc < dn ? dc : dn, bw) > 0.0;
    }
    // MP5 off the band, with the stencil i-2..i+3 inside ghost layer 2 unless periodic (the outer boundary faces lie in the band).
    if (!band && (route1_global_periodic(app, d)
          || (it.idx[d] >= app->local.lower[d] && it.idx[d] <= app->local.upper[d] - 1))) {
      static int said_mp5 = 0;
      if (!said_mp5) {
        gkyl_moment_app_cout(app, stderr, "[MP5] mode 5 face states: u5 + mp_limiter (mp_scheme.c) on w = q - e, HLL flux of"
          " the face states; band faces keep the library rule\n");
        said_mp5 = 1;
      }
      const double *q6[6], *e6[6] = { 0 };
      for (int o = -2; o <= 3; ++o) {
        long lo = route1_nb(app, it.idx, d, o);
        q6[o+2] = gkyl_array_cfetch(u, lo);
        if (e) e6[o+2] = gkyl_array_cfetch(e, lo);
      }
      double wl[77], wr[77], qL[77], qR[77];
      for (int m = 0; m < 77; ++m) {
        double c[6];
        for (int o = 0; o < 6; ++o)
          c[o] = (m == 9 ? log(q6[o][9]) : q6[o][m]) - (e ? (m == 9 ? log(e6[o][9]) : e6[o][m]) : 0.0);
        route1_mp5_face(c, &wl[m], &wr[m]);
        double bL = e ? (m == 9 ? log(e6[2][9]) : e6[2][m]) : 0.0, bR = e ? (m == 9 ? log(e6[3][9]) : e6[3][m]) : 0.0;
        qL[m] = m == 9 ? exp(bL + wl[m]) : bL + wl[m];
        qR[m] = m == 9 ? exp(bR + wr[m]) : bR + wr[m];
      }
      double fL[77], fR[77];
      route1_flux(esp, d, qL, fL);
      route1_flux(esp, d, qR, fR);
      const double *feL = Fe ? gkyl_array_cfetch(Fe, route1_nb(app, it.idx, d, 0)) : NULL;
      const double *feR = Fe ? gkyl_array_cfetch(Fe, route1_nb(app, it.idx, d, 1)) : NULL;
      for (int m = 0; m < 77; ++m) {
        bool fx = m < 52 && m != 9;
        fL[m] = fx ? fL[m] - (feL ? feL[m] : 0.0) : 0.0;
        fR[m] = fx ? fR[m] - (feR ? feR[m] : 0.0) : 0.0;
      }
      double loF, hiF, loG, hiG;
      route1_hll_speeds(esp, d, qL, &loF, &hiF);
      route1_hll_speeds(esp, d, qR, &loG, &hiG);
      double sL = fmin(s3l[1], fmin(loF, loG)), sR = fmax(s3r[1], fmax(hiF, hiG)), ds = sR - sL;
      double Fm[77];
      bool okf = isfinite(sL) && isfinite(sR);
      for (int m = 0; m < 77 && okf; ++m) {
        if (ds > 0.0)
          Fm[m] = (sR*fL[m] - sL*fR[m] + sL*sR*(wr[m] - wl[m]))/ds;
        else
          Fm[m] = 0.5*(fL[m] + fR[m]);
        if (!isfinite(Fm[m])) okf = false;
      }
      if (okf) {
        double *F5 = gkyl_array_fetch(RF, gkyl_range_idx(&app->local_ext, it.idx));
        for (int m = 0; m < 77; ++m) F5[m] = Fm[m];
        continue;
      }
      static long n_fb = 0; // fall back to the library flux below
      if (n_fb++ < 5) gkyl_moment_app_cout(app, stderr, "[MP5] non-finite face flux, library HLL flux used (d=%d)\n", d);
    }
    double th[2], thr[2][77];
    if (!band) {
      for (int p = 0; p < 2; ++p) {
        double sp = p == 0 ? s3l[1] : s3r[1];
        for (int m = 0; m < 77; ++m) {
          double wc = W[1][p][m], wn = sp > 0.0 ? W[0][p][m] : W[2][p][m];
          thr[p][m] = wc != 0.0 ? route1_mc_limiter(wn/wc) : 1.0;
        }
      }
    }
    else for (int p = 0; p < 2; ++p) {
      double n2 = 0.0, dl = 0.0, dr = 0.0;
      for (int m = 0; m < 68; ++m) { // mnorm = 68
        n2 += W[1][p][m]*W[1][p][m];
        dl += W[0][p][m]*W[1][p][m];
        dr += W[1][p][m]*W[2][p][m];
      }
      double sp = p == 0 ? s3l[1] : s3r[1];
      th[p] = n2 > 0.0 ? route1_mc_limiter((sp > 0.0 ? dl : dr)/n2) : 1.0;
    }
    double *F = gkyl_array_fetch(RF, gkyl_range_idx(&app->local_ext, it.idx));
    double aL = fabs(s3l[1]), aR = s3r[1];
    for (int m = 0; m < 77; ++m) {
      F[m] = 0.5*(gl[1][m] + gl[2][m]);
      double cL = aL*(1.0 - (band ? th[0] : thr[0][m])), cR = aR*(1.0 - (band ? th[1] : thr[1][m]));
      F[m] -= 0.5*(cL*W[1][0][m] + cR*W[1][1][m]);
    }
  }
  double h = app->grid.dx[d];
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    double *r = gkyl_array_fetch(ri, gkyl_range_idx(&app->local_ext, it.idx));
    const double *Fp = gkyl_array_cfetch(RF, gkyl_range_idx(&app->local_ext, it.idx));
    const double *Fm = gkyl_array_cfetch(RF, route1_nb(app, it.idx, d, -1));
    for (int m = 0; m < 77; ++m) r[m] -= (Fp[m] - Fm[m])/h;
  }
}

// rate = L(u) - L(e). u must have valid ghosts. Slot 9 of rate is d(ln alpha)/dt.
// GKYL_ROUTE1_NOWB_AT_TRIGGER=1 ends the spacetime well-balancing at the collapse trigger. From the first step after
// the driver's committed WB release (mixed_dyn_collapse_hold_phase false, the same switch that ends the fluid's WB) the
// interior update uses the ordinary jumps q_R - q_L (ln alpha for alpha) and the cell fluxes F(q): no F(e) in the flux,
// no S_eq in the source, no S_pure(e) in the chi rate. Before the trigger nothing changes, so the hold stays
// bit-static. Kept on e: the boundary (NewRad reference, band face terms, band sponge) and the KO term. Unset = off.
// route1_ref_flux: F(e) and the q - e jumps of the face fluxes; route1_ref_src: S_eq and S_pure(e).
static bool route1_ref_flux = true, route1_ref_src = true;

static bool
route1_nowb(void)
{
  static int m = -1;
  if (m < 0) {
    const char *v = getenv("GKYL_ROUTE1_NOWB_AT_TRIGGER");
    m = v && atoi(v) != 0;
  }
  return m;
}

static void
route1_rhs(gkyl_moment_app *app, struct moment_species *esp, const struct gkyl_array *u,
  const struct gkyl_array *e, const struct gkyl_array *seq, const struct gkyl_array *fluid_f,
  double gas_gamma, double t, struct gkyl_array *rate)
{
  struct route1_work *w = &route1_w;
  int ndim = app->ndim, nc = esp->num_equations;
  enum gkyl_spacetime_evolution evolution = esp->vacuum_einstein_conformal_spacetime_evolution;
  const struct gkyl_array *ef = route1_ref_flux ? e : NULL;
  gkyl_array_clear(rate, 0.0);
  struct gkyl_range_iter it;

  // 1. Flux divergence of F(u) - F(e) on rows 0..51 (alpha carries no flux; checked once): central, or with
  //    GKYL_ROUTE1_RIEMANN=5 the HLL face fluxes (route1_riem_divergence, into w->ri, added in step 5).
  int riem = route1_riem();
  if (riem) {
    if (!w->RF) { w->RF = gkyl_array_new(GKYL_DOUBLE, nc, app->local_ext.volume); w->ri = gkyl_array_new(GKYL_DOUBLE, nc, app->local_ext.volume); }
    gkyl_array_clear(w->ri, 0.0);
  }
  for (int d = 0; d < ndim; ++d) {
    bool fe_fresh = ef && !w->Fe[d]; // F_d(e) not cached yet
    gkyl_range_iter_init(&it, &app->local_ext);
    while (gkyl_range_iter_next(&it)) {
      long l = gkyl_range_idx(&app->local_ext, it.idx);
      double *g = gkyl_array_fetch(w->G, l);
      route1_flux(esp, d, gkyl_array_cfetch(u, l), g);
      if (ef) {
        if (!w->Fe[d]) w->Fe[d] = gkyl_array_new(GKYL_DOUBLE, nc, app->local_ext.volume);
        double *fe = gkyl_array_fetch(w->Fe[d], l);
        if (!w->spe || fe_fresh) route1_flux(esp, d, gkyl_array_cfetch(e, l), fe);
        for (int m = 0; m < nc; ++m) g[m] -= fe[m];
      }
      if (!w->lalpha_checked && fabs(g[9]) > 0) {
        gkyl_moment_app_cout(app, stderr, "[ROUTE1] WARNING alpha row carries flux %.3e; ln-alpha pairing assumes none\n", g[9]);
        w->lalpha_checked = true;
      }
    }
    if (riem) {
      route1_riem_divergence(app, esp, u, ef, ef ? w->Fe[d] : NULL, d, w->RF, w->ri, w->G);
      continue;
    }
    double h = app->grid.dx[d];
    gkyl_range_iter_init(&it, &app->local);
    while (gkyl_range_iter_next(&it)) {
      double *r = gkyl_array_fetch(rate, gkyl_range_idx(&app->local_ext, it.idx));
      const double *gp = gkyl_array_cfetch(w->G, route1_nb(app, it.idx, d, 1));
      const double *gm = gkyl_array_cfetch(w->G, route1_nb(app, it.idx, d, -1));
      for (int m = 0; m < 52; ++m) if (m != 9) r[m] -= (gp[m] - gm[m])/(2*h);
    }
  }

  // 2. Pointwise source on rows 0..51: vacuum + matter (frozen fluid, live metric) - S_eq.
  //    Alpha as ln alpha: S_9(u)/alpha_u - S_9(e)/alpha_e keeps C_A exact.
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    long l = gkyl_range_idx(&app->local_ext, it.idx);
    const double *q = gkyl_array_cfetch(u, l);
    double *r = gkyl_array_fetch(rate, l), s[77], mrhs[77] = { 0 };
    gkyl_wv_eqn_source(esp->equation, q, s);
    if (fluid_f) {
      double qf[71];
      memcpy(qf, gkyl_array_cfetch(fluid_f, l), sizeof qf);
      sync_fluid_metric_from_einstein(q, qf, 0.0, true);
      add_einstein_matter_source(q, qf, gas_gamma, 0.0, true, evolution, mrhs);
    }
    for (int m = 0; m < 52; ++m) if (m != 9) r[m] += s[m] + mrhs[m];
    r[9] = (s[9] + mrhs[9])/q[9];
    if (e && route1_ref_src) {
      const double *qe = gkyl_array_cfetch(e, l), *se = gkyl_array_cfetch(seq, l);
      for (int m = 0; m < 52; ++m) if (m != 9) r[m] -= se[m];
      r[9] -= se[9]/qe[9];
    }
  }

  // 3. chi: S_pure(u) - S_pure(e) on all of local_ext (ghost states are BC-filled).
  //    The first call also fills the S_pure(e) cache, which marks F_d(e) as cached too.
  bool fill = e && !w->spe;
  if (fill) w->spe = gkyl_array_new(GKYL_DOUBLE, 1, app->local_ext.volume);
  gkyl_range_iter_init(&it, &app->local_ext);
  while (gkyl_range_iter_next(&it)) {
    long l = gkyl_range_idx(&app->local_ext, it.idx);
    double *sp = gkyl_array_fetch(w->sp, l);
    double se = 0.0;
    if (e) {
      double *c = gkyl_array_fetch(w->spe, l);
      if (fill) c[0] = route1_spure(esp, gkyl_array_cfetch(e, l));
      se = c[0];
    }
    sp[0] = route1_spure(esp, gkyl_array_cfetch(u, l)) - (route1_ref_src ? se : 0.0);
  }

  // 3b. GKYL_ROUTE1_BAND=W: upwind band before the non-periodic outer faces. Each face flux gets the Rusanov
  //     term -1/2 s w (v_R - v_L) on the evolved rows (gt, ln alpha, K, D, A, V, beta, chi; v = q - e), with one
  //     global speed s and the ramp w of the depth of the face's outer cell. One value per face, used by both
  //     cells: conservative. The chi part goes into S_pure, so P = D0 (chi rate) and H carry it; B follows the
  //     beta rate (step 5). GKYL_ROUTE1_BAND_DERIVED: no face terms on D, A, V, which then take the parents'
  //     derived increments (route1_band_derive).
  int band_w = route1_band_width();
  if (band_w > 0) {
    double s = route1_band_speed(app, esp, u);
    bool derived = route1_band_derived();
    if (!w->band) w->band = gkyl_array_new(GKYL_DOUBLE, nc, app->local_ext.volume);
    if (derived && !w->bandv) w->bandv = gkyl_array_new(GKYL_DOUBLE, 10, app->local_ext.volume);
    gkyl_array_clear(w->band, 0.0);
    gkyl_range_iter_init(&it, &app->local);
    while (gkyl_range_iter_next(&it)) {
      int dc = route1_depth(app, it.idx);
      if (dc > band_w) continue;
      long l = gkyl_range_idx(&app->local_ext, it.idx);
      double *bd = gkyl_array_fetch(w->band, l);
      const double *q = gkyl_array_cfetch(u, l), *qe = e ? gkyl_array_cfetch(e, l) : NULL;
      for (int d = 0; d < ndim; ++d) {
        for (int side = -1; side <= 1; side += 2) {
          int jn[GKYL_MAX_DIM];
          for (int k = 0; k < ndim; ++k) jn[k] = it.idx[k];
          jn[d] += side;
          int dn = route1_depth(app, jn);
          double wf = route1_band_weight(dc < dn ? dc : dn, band_w);
          if (wf == 0.0) continue;
          long ln = gkyl_range_idx(&app->local_ext, jn);
          const double *qn = gkyl_array_cfetch(u, ln), *qne = e ? gkyl_array_cfetch(e, ln) : NULL;
          double c = 0.5*s*wf/app->grid.dx[d];
          for (int m = 0; m < 65; ++m) {
            if ((m >= 55 && m < 64) || (derived && m >= 19 && m < 52)) continue;
            double a = m == 9 ? log(q[9]) : q[m], b = m == 9 ? log(qn[9]) : qn[m];
            if (e) {
              a -= m == 9 ? log(qe[9]) : qe[m];
              b -= m == 9 ? log(qne[9]) : qne[m];
            }
            bd[m] += c*(b - a);
          }
        }
      }
      ((double *) gkyl_array_fetch(w->sp, l))[0] += bd[64];
    }
    if (derived) route1_band_derive(app, u, w->band, w->bandv, band_w);
  }

  // 4. Gamma-driver rate for beta (production gating and reference).
  bool driver = ndim >= 2 && mixed_experimental_flag_enabled("GKYL_GAMMA_DRIVER")
    && !mixed_dyn_collapse_hold_phase(app) && esp->gamma_driver_reference;
  double mu = 0.75, eta = 1.0;
  if (driver) {
    mu = atof(getenv("GKYL_GAMMA_DRIVER")); if (mu == 0.0) mu = 0.75;
    if (getenv("GKYL_GAMMA_DRIVER_ETA")) eta = atof(getenv("GKYL_GAMMA_DRIVER_ETA"));
  }
  double alpha_floor = gamma_driver_alpha_floor(esp);
  double sigma = riem ? 0.0 : route1_sigma(); // KO with the central flux only

  // 5. KO on w = u - e (ln alpha for alpha), rows 0..54 and 64..67; G = 0 if the stencil leaves local.
  //    Along a periodic direction it reads the ghosts (no cut). With GKYL_ROUTE1_RIEMANN=5 the HLL face fluxes
  //    instead. Then the grid-defined rows: P (local + one ghost layer), beta, B, H.
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    long l = gkyl_range_idx(&app->local_ext, it.idx);
    double *r = gkyl_array_fetch(rate, l);
    const double *q = gkyl_array_cfetch(u, l);
    r[64] = ((const double *)gkyl_array_cfetch(w->sp, l))[0];
    if (driver && gamma_driver_cell_active(q, alpha_floor, true)) {
      const double *ref = gkyl_array_cfetch(esp->gamma_driver_reference, l);
      double Gam[3];
      route1_gamma(q, Gam);
      for (int i = 0; i < ndim; ++i) r[52+i] = mu*(Gam[i] - ref[i]) - eta*(q[52+i] - ref[3+i]);
    }
    if (band_w > 0) { // chi's part is already in S_pure
      const double *bd = gkyl_array_cfetch(w->band, l);
      for (int m = 0; m < 55; ++m) r[m] += bd[m];
    }
    if (riem) { // flux divergence (rows 0..51) and face dissipation (rows 0..54, 64..67), after the overwrites of
                // r[9], r[52..54], r[64] above, exactly where KO would act
      const double *ri = gkyl_array_cfetch(w->ri, l);
      for (int m = 0; m < 68; ++m) if (route1_riem_row(m)) r[m] += ri[m];
    }
    if (band_w > 0 && route1_band_sponge() > 0.0) { // after every other rate term of this cell
      double wb = route1_band_weight(route1_depth(app, it.idx), band_w);
      if (wb > 0.0) {
        double ks = route1_band_sponge()*wb;
        const double *qe = e ? gkyl_array_cfetch(e, l) : NULL;
        for (int m = 0; m < 68; ++m) {
          if (!route1_riem_row(m)) continue; // rows 0..54, 64..67
          double ref = qe ? (m == 9 ? log(qe[9]) : qe[m]) : route1_flat_row(m);
          double val = m == 9 ? log(q[9]) : q[m];
          r[m] -= ks*(val - ref);
        }
      }
    }
    if (sigma > 0) {
      for (int d = 0; d < ndim; ++d) {
        double c = sigma/(16*app->grid.dx[d]);
        // faces i-1/2 (stencil i-2..i+1) and i+1/2 (stencil i-1..i+2)
        #define ROUTE1_KO_IN(o) (route1_global_periodic(app, d) ? route1_in_ext(app, it.idx, d, o) \
          : route1_in_local(app, it.idx, d, o))
        bool fm = ROUTE1_KO_IN(-2) && ROUTE1_KO_IN(1);
        bool fp = ROUTE1_KO_IN(-1) && ROUTE1_KO_IN(2);
        if (!fm && !fp) continue;
        const double *s[5];
        const double *se[5] = { 0 };
        for (int o = -2; o <= 2; ++o) {
          bool ok = ROUTE1_KO_IN(o) || o == 0;
          long lo = ok ? route1_nb(app, it.idx, d, o) : l;
          s[o+2] = gkyl_array_cfetch(u, lo);
          if (e) se[o+2] = gkyl_array_cfetch(e, lo);
        }
        for (int m = 0; m < 68; ++m) {
          if (m >= 55 && m < 64) continue; // B: no KO of its own (it follows beta)
          double v[5];
          for (int o = 0; o < 5; ++o) {
            double a = m == 9 ? log(s[o][9]) : s[o][m];
            double b = e ? (m == 9 ? log(se[o][9]) : se[o][m]) : 0.0;
            v[o] = a - b;
          }
          double gp = fp ? v[4] - 3*v[3] + 3*v[2] - v[1] : 0.0;
          double gm = fm ? v[3] - 3*v[2] + 3*v[1] - v[0] : 0.0;
          r[m] -= c*(gp - gm);
        }
        #undef ROUTE1_KO_IN
      }
    }
  }
  // NewRad: radiative ghost rates, then P on every cell: D_k (chi rate) (+ KO already added on local).
  bool nr = route1_newrad_enabled();
  if (nr) {
    route1_newrad_rates(app, esp, u, e, rate, w->sp);
    route1_periodic_sync(app, w->sp); // slab: periodic ghosts, and edge ghosts from their seam copies
    gkyl_range_iter_init(&it, &app->local_ext);
    while (gkyl_range_iter_next(&it)) {
      int s[3];
      long l = gkyl_range_idx(&app->local_ext, it.idx);
      double *lp = gkyl_array_fetch(w->lp, l);
      double *r = route1_ghost_dir(app, it.idx, s) == 0 ? gkyl_array_fetch(rate, l) : NULL;
      for (int k = 0; k < 3; ++k) {
        lp[k] = (k < ndim ? route1_dr(app, w->sp, 0, it.idx, k) : 0.0) + (r ? r[65+k] : 0.0);
        if (r) r[65+k] = lp[k];
      }
    }
  }
  // P on local plus the face-neighbour ghosts: D0_k S_pure (+ KO already added on local).
  gkyl_range_iter_init(&it, &app->local_ext);
  while (!nr && gkyl_range_iter_next(&it)) {
    int out = 0;
    for (int d = 0; d < ndim; ++d)
      out += it.idx[d] < app->local.lower[d] || it.idx[d] > app->local.upper[d]
        ? (it.idx[d] < app->local.lower[d]-1 || it.idx[d] > app->local.upper[d]+1 ? 2 : 1) : 0;
    if (out > 1) continue;
    long l = gkyl_range_idx(&app->local_ext, it.idx);
    double *lp = gkyl_array_fetch(w->lp, l);
    double *r = out == 0 ? gkyl_array_fetch(rate, l) : NULL;
    for (int k = 0; k < 3; ++k) {
      double v = 0.0;
      if (k < ndim) {
        const double *p = gkyl_array_cfetch(w->sp, route1_nb(app, it.idx, k, 1));
        const double *m = gkyl_array_cfetch(w->sp, route1_nb(app, it.idx, k, -1));
        v = (p[0] - m[0])/(2*app->grid.dx[k]);
      }
      lp[k] = v + (r ? r[65+k] : 0.0);
      if (r) r[65+k] = lp[k];
    }
  }
  // Periodic directions: the stencils below read lp and the beta rate across the seam.
  route1_periodic_sync(app, w->lp);
  route1_periodic_sync(app, rate);
  // H = sym D0 L(P); B = 1/2 D0 L(beta), one-sided inward at a non-periodic global face (as production)
  // unless GKYL_ROUTE1_B_CENTRED with NewRad.
  bool b_centred = nr && route1_b_centred();
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    long l = gkyl_range_idx(&app->local_ext, it.idx);
    double *r = gkyl_array_fetch(rate, l);
    double dlp[3][3] = { { 0 } };
    for (int j = 0; j < ndim; ++j) {
      const double *p = gkyl_array_cfetch(w->lp, route1_nb(app, it.idx, j, 1));
      const double *m = gkyl_array_cfetch(w->lp, route1_nb(app, it.idx, j, -1));
      for (int k = 0; k < 3; ++k) dlp[j][k] = (p[k] - m[k])/(2*app->grid.dx[j]);
    }
    for (int k = 0; k < 3; ++k)
      for (int j = 0; j < 3; ++j) r[68+3*k+j] = 0.5*(dlp[k][j] + dlp[j][k]);
    for (int i = 0; i < ndim; ++i) {
      double h = app->grid.dx[i];
      bool per = route1_global_periodic(app, i);
      int inward = 0;
      if (!per && !b_centred && it.idx[i] == app->global.lower[i]) inward = 1;
      if (!per && !b_centred && it.idx[i] == app->global.upper[i]) inward = -1;
      for (int j = 0; j < 3; ++j) {
        double der;
        if (inward) {
          const double *r1 = gkyl_array_cfetch(rate, route1_nb(app, it.idx, i, inward));
          const double *r2 = gkyl_array_cfetch(rate, route1_nb(app, it.idx, i, 2*inward));
          der = inward*(-3*r[52+j] + 4*r1[52+j] - r2[52+j])/(2*h);
        }
        else {
          const double *rp = gkyl_array_cfetch(rate, route1_nb(app, it.idx, i, 1));
          const double *rm = gkyl_array_cfetch(rate, route1_nb(app, it.idx, i, -1));
          der = (rp[52+j] - rm[52+j])/(2*h);
        }
        r[55+3*i+j] = 0.5*der;
      }
    }
  }
  if (nr) route1_newrad_derived(app, w->lp, rate);
}

// out = a*x + b*(y + dt*rate) on rng, slot 9 geometric (ln alpha). a = 0 means out = y + dt*rate.
static void
route1_combine(gkyl_moment_app *app, const struct gkyl_range *rng, int nc, double a, const struct gkyl_array *x,
  double b, const struct gkyl_array *y, double dt, const struct gkyl_array *rate, struct gkyl_array *out)
{
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, rng);
  while (gkyl_range_iter_next(&it)) {
    long l = gkyl_range_idx(&app->local_ext, it.idx);
    const double *xs = a != 0 ? gkyl_array_cfetch(x, l) : NULL, *ys = gkyl_array_cfetch(y, l);
    const double *r = gkyl_array_cfetch(rate, l);
    double *o = gkyl_array_fetch(out, l);
    for (int m = 0; m < nc; ++m) {
      if (m == 9) {
        double ly = log(ys[9]) + dt*r[9];
        o[9] = a != 0 ? exp(a*log(xs[9]) + b*ly) : exp(ly);
      }
      else {
        double yv = ys[m] + dt*r[m];
        o[m] = a != 0 ? a*xs[m] + b*yv : yv;
      }
    }
  }
}

// One SSP-RK3 step of f[0] in place. Returns false on an invalid stage (alpha or chi <= 0, NaN).
static bool
route1_step(gkyl_moment_app *app, struct moment_species *esp, const struct gkyl_array *fluid_f,
  double gas_gamma, double tcurr, double dt, const struct gkyl_array *e, const struct gkyl_array *seq)
{
  struct route1_work *w = &route1_w;
  int nc = esp->num_equations;
  if (esp->vacuum_einstein_conformal_excision_threshold != 0) {
    gkyl_moment_app_cout(app, stderr, "[ROUTE1] excision is not supported; refusing the step\n");
    return false;
  }
  if (!w->L) {
    long vol = app->local_ext.volume;
    w->L = gkyl_array_new(GKYL_DOUBLE, nc, vol);
    w->G = gkyl_array_new(GKYL_DOUBLE, nc, vol);
    w->sp = gkyl_array_new(GKYL_DOUBLE, 1, vol);
    w->lp = gkyl_array_new(GKYL_DOUBLE, 3, vol);
    w->u1 = gkyl_array_new(GKYL_DOUBLE, nc, vol);
    w->u2 = gkyl_array_new(GKYL_DOUBLE, nc, vol);
    gkyl_array_clear(w->sp, 0.0); gkyl_array_clear(w->lp, 0.0);
    route1_report(app, esp->f[0], tcurr);
  }
  // Driver reference: captured at activation exactly as production (dt = 0 call).
  if (mixed_experimental_flag_enabled("GKYL_GAMMA_DRIVER") && !mixed_dyn_collapse_hold_phase(app)
      && !esp->gamma_driver_reference)
    gamma_driver_shift_rk2(app, esp, tcurr, 0.0);

  struct gkyl_array *u0 = esp->f[0], *u1 = w->u1, *u2 = w->u2, *L = w->L;
  if (seq == NULL) e = NULL;
  // NewRad: the ghosts are evolved with the stages (no BC fill inside the step).
  bool nr = route1_newrad_enabled();
  if (nr && app->num_periodic_dir >= app->ndim) {
    gkyl_moment_app_cout(app, stderr, "[ROUTE1] newrad needs at least one non-periodic direction; refusing the step\n");
    return false;
  }
  const struct gkyl_range *rng = nr ? &app->local_ext : &app->local;
  if (!nr || !w->gh) moment_species_apply_bc(app, tcurr, esp, u0);
  if (nr) { route1_newrad_ghosts(app, u0, false); route1_periodic_sync(app, u0); }
  if (route1_idb_enabled() && !w->idb0) route1_idb(app, u0, tcurr);
  { // this step's reference flags (one value for all three stages)
    bool off = route1_nowb() && !mixed_dyn_collapse_hold_phase(app);
    route1_ref_flux = route1_ref_src = !off;
    static bool said = false;
    if (off && !said) {
      gkyl_moment_app_cout(app, stderr, "[NOWB] t=%.17g spacetime well-balancing off from this step: ordinary jumps"
        " q_R - q_L (ln alpha), cell fluxes F(q), no F(e), S_eq or S_pure(e); NewRad and the band keep e\n", tcurr);
      said = true;
    }
  }
  route1_rhs(app, esp, u0, e, seq, fluid_f, gas_gamma, tcurr, L);
  gkyl_array_copy_range(u1, u0, &app->local_ext);
  route1_combine(app, rng, nc, 0.0, NULL, 1.0, u0, dt, L, u1);
  if (nr) route1_periodic_sync(app, u1);
  else moment_species_apply_bc(app, tcurr+dt, esp, u1);
  route1_rhs(app, esp, u1, e, seq, fluid_f, gas_gamma, tcurr+dt, L);
  gkyl_array_copy_range(u2, u0, &app->local_ext);
  route1_combine(app, rng, nc, 0.75, u0, 0.25, u1, dt, L, u2);
  if (nr) route1_periodic_sync(app, u2);
  else moment_species_apply_bc(app, tcurr+0.5*dt, esp, u2);
  route1_rhs(app, esp, u2, e, seq, fluid_f, gas_gamma, tcurr+0.5*dt, L);
  route1_combine(app, rng, nc, 1.0/3.0, u0, 2.0/3.0, u2, dt, L, u1);
  if (nr) route1_periodic_sync(app, u1);
  bool ok = true;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, rng);
  while (gkyl_range_iter_next(&it)) {
    const double *q = gkyl_array_cfetch(u1, gkyl_range_idx(&app->local_ext, it.idx));
    if (!(q[9] > 0 && q[64] > 0 && isfinite(q[10]) && isfinite(q[19]))) { ok = false; break; }
  }
  if (!ok) return false;
  gkyl_array_copy_range(u0, u1, rng);
  if (nr) route1_newrad_ghosts(app, u0, true);
  else moment_species_apply_bc(app, tcurr+dt, esp, u0);
  w->steps++;
  if (w->steps % 20 == 0) route1_report(app, u0, tcurr+dt);
  route1_monitor(app, u0, e, tcurr+dt);
  return true;
}

// Ledger of the fluid's stored conserved rows over every accepted coupled step (reads only, this rank). Rows D,
// S_x, S_y, S_z, tau (fluid rows 0-4), each summed times the cell volume over the local cells, are taken at the step's
// start, after each fluid MP SSP-RK3 update and after each excision freeze. Buckets:
// flux (the updates: flux difference, plus the geometric source for S_i and tau), excis
// (mixed_restore_excised_fluid_cells: excised cells set back to their pre-update value), reset
// (mixed_gr_euler_conserved_atmosphere_reset) and between (from one accepted step's end to the next one's start: the
// collapse trigger, driver-level edits). Only flux and source may change the stored state; excis, reset and between
// are direct writes. The atmosphere repair is gone (the floor acts only inside the primitive recovery), so reset and
// the repair columns of [LEDGER-NF] (proj, lift, cap, sites, check: the per-mechanism counts the repair kept) are zero;
// they stay in the lines as a check. With no D source a flux update changes Sum D only through the
// outer faces: face integrates dt times sum over the outer faces of max |D| (alpha + |beta|) dA of the boundary cell
// and its first ghost, a bound on that flux for |v| < 1, and excess is the largest flux-update change of one step
// beyond its bound (> 0: the update changes Sum D inside the box). Every 0.5 time units, cumulative since the first
// step: [LEDGER] for D (resid = dSumD - flux - reset - between - excis, round-off) and [LEDGER-NF] for every direct
// write, per row.
enum { R1LG_FLUX, R1LG_RESET, R1LG_EXCISION };   // buckets of route1_ledger_mark
enum { R1LG_PROJ, R1LG_LIFT, R1LG_CAP };         // repair mechanisms (columns of [LEDGER-NF], zero)

static struct {
  bool init;
  long last_slot;
  double sum0[5], end[5], cur[5], between[5], face, excess, check;
  double tb[3][5], b[3][5];   // change per bucket and row: this step, accepted steps
  double tm[3][7], m[3][7];   // repair per mechanism: signed rows 0-4, |dS|, |dtau|
  long tn[3], n[3];           // repaired cells per mechanism
  long ts[3], s[3];           // repaired cells per call site
  int nflux, nreset;          // marks so far in this step
} route1_lg;

static void
route1_ledger_sums(const gkyl_moment_app *app, const struct gkyl_array *f, double s[5])
{
  for (int c = 0; c < 5; ++c) s[c] = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    const double *q = gkyl_array_cfetch(f, gkyl_range_idx(&app->local_ext, it.idx));
    for (int c = 0; c < 5; ++c) s[c] += q[c];
  }
  for (int c = 0; c < 5; ++c) s[c] *= app->grid.cellVolume;
}

static double
route1_ledger_face(const gkyl_moment_app *app, const struct gkyl_array *f)
{
  double out = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    for (int d = 0; d < app->ndim; ++d) {
      if (route1_global_periodic(app, d)) continue;
      int side = it.idx[d] == app->global.lower[d] ? -1 : (it.idx[d] == app->global.upper[d] ? 1 : 0);
      if (!side) continue;
      double m = 0.0;
      for (int o = 0; o <= 1; ++o) {
        const double *q = gkyl_array_cfetch(f, route1_nb(app, it.idx, d, o*side));
        m = fmax(m, fabs(q[0])*(fabs(q[5]) + sqrt(q[6]*q[6] + q[7]*q[7] + q[8]*q[8])));
      }
      out += m*app->grid.cellVolume/app->grid.dx[d];
    }
  }
  return out;
}

static void
route1_ledger_begin(gkyl_moment_app *app, int fidx)
{
  route1_fx_pend = 0.0; // reservoir pending for this step attempt
  if (fidx < 0) return;
  double s[5];
  route1_ledger_sums(app, app->species[fidx].fcurr, s);
  if (!route1_lg.init) {
    route1_lg.init = true;
    memcpy(route1_lg.sum0, s, sizeof s);
    memcpy(route1_lg.end, s, sizeof s);
    route1_lg.last_slot = -1;
  }
  for (int c = 0; c < 5; ++c) {
    route1_lg.between[c] += s[c] - route1_lg.end[c];
    route1_lg.end[c] = route1_lg.cur[c] = s[c];
  }
  memset(route1_lg.tb, 0, sizeof route1_lg.tb);
  memset(route1_lg.tm, 0, sizeof route1_lg.tm);
  memset(route1_lg.tn, 0, sizeof route1_lg.tn);
  memset(route1_lg.ts, 0, sizeof route1_lg.ts);
  route1_lg.nflux = route1_lg.nreset = 0;
}

static void
route1_ledger_mark(gkyl_moment_app *app, int fidx, int bucket)
{
  if (fidx < 0 || !route1_lg.init) return;
  double s[5];
  route1_ledger_sums(app, app->species[fidx].fcurr, s);
  for (int c = 0; c < 5; ++c) {
    route1_lg.tb[bucket][c] += s[c] - route1_lg.cur[c];
    route1_lg.cur[c] = s[c];
  }
  route1_lg.nflux += bucket == R1LG_FLUX;
  route1_lg.nreset += bucket == R1LG_RESET;
}

// Barotropic fallback in the primitive recovery (wv_gr_euler.c, env GKYL_C2P_BARO_K).
extern bool gkyl_gr_euler_c2p_baro_used(double gas_gamma, const double q[71]);

// One [BARO] line per accepted step while any cell's recovery takes the fallback: count, cells that entered / left
// it since the previous accepted step (flip-flop check), radius range, D / sqrt(gamma) range. Reads only.
static void
route1_baro_log(gkyl_moment_app *app, int fidx, double t)
{
  static char *was = NULL;
  if (fidx < 0 || !getenv("GKYL_C2P_BARO_K")) return;
  const struct moment_species *fsp = &app->species[fidx];
  const struct gkyl_array *f = fsp->fcurr;
  if (!was) was = calloc(app->local.volume, 1);
  int n = 0, in = 0, out = 0;
  double rmin = INFINITY, rmax = 0.0, dmin = INFINITY, dmax = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local);
  for (long k = 0; gkyl_range_iter_next(&it); ++k) {
    const double *q = gkyl_array_cfetch(f, gkyl_range_idx(&app->local_ext, it.idx));
    bool used = q[27] >= pow(10.0, -8.0) && gkyl_gr_euler_c2p_baro_used(fsp->gr_euler_gas_gamma, q);
    if (used != (bool) was[k]) { if (used) ++in; else ++out; was[k] = used; }
    if (!used) continue;
    ++n;
    double xc[3] = { 0, 0, 0 }, r = 0.0;
    gkyl_rect_grid_cell_center(&app->grid, it.idx, xc);
    for (int d = 0; d < app->ndim; ++d) r += xc[d]*xc[d];
    r = sqrt(r);
    double g[3][3] = { { q[9], q[10], q[11] }, { q[12], q[13], q[14] }, { q[15], q[16], q[17] } }, gi[3][3];
    double dn = q[0]/sqrt(sym3_inverse(g, gi));
    rmin = fmin(rmin, r); rmax = fmax(rmax, r); dmin = fmin(dmin, dn); dmax = fmax(dmax, dn);
  }
  if (n || out)
    gkyl_moment_app_cout(app, stderr, "[BARO] t=%.8g cells=%d entered=%d left=%d r=[%.3f,%.3f] D/sqrtg=[%.3e,%.3e]\n",
      t, n, in, out, n ? rmin : 0.0, rmax, n ? dmin : 0.0, dmax);
}

static void
route1_ledger_end(gkyl_moment_app *app, int fidx, double tcurr, double dt)
{
  route1_baro_log(app, fidx, tcurr + dt);
  route1_fx_bh += route1_fx_pend; // accepted step: commit the D that crossed into the mask
  route1_fx_pend = 0.0;
  if (fidx >= 0) route1_fx_report(app, app->species[fidx].fcurr, tcurr + dt);
  if (fidx < 0 || !route1_lg.init) return;
  const struct gkyl_array *f = app->species[fidx].fcurr;
  double s[5], fb = dt*route1_ledger_face(app, f);
  route1_ledger_sums(app, f, s);
  for (int k = 0; k < 3; ++k) {
    for (int c = 0; c < 5; ++c) route1_lg.b[k][c] += route1_lg.tb[k][c];
    for (int c = 0; c < 7; ++c) route1_lg.m[k][c] += route1_lg.tm[k][c];
    route1_lg.n[k] += route1_lg.tn[k];
    route1_lg.s[k] += route1_lg.ts[k];
  }
  for (int c = 0; c < 5; ++c)
    route1_lg.check = fmax(route1_lg.check, fabs(route1_lg.tm[R1LG_PROJ][c] + route1_lg.tm[R1LG_LIFT][c]
      + route1_lg.tm[R1LG_CAP][c] - route1_lg.tb[R1LG_RESET][c]));
  route1_lg.face += fb;
  route1_lg.excess = fmax(route1_lg.excess, fabs(route1_lg.tb[R1LG_FLUX][0]) - fb);
  memcpy(route1_lg.end, s, sizeof s);
  long slot = (long) floor((tcurr + dt)/0.5 + 1e-6);
  if (slot == route1_lg.last_slot) return;
  route1_lg.last_slot = slot;
  double (*b)[5] = route1_lg.b, (*m)[7] = route1_lg.m, *w = route1_lg.between, *x = b[R1LG_EXCISION];
  double d = s[0] - route1_lg.sum0[0];
  gkyl_moment_app_cout(app, stderr, "[LEDGER] t=%.6g SumD=%.14e dSumD=%.6e flux=%.6e reset=%.6e between=%.6e"
    " face<=%.3e excess=%.3e resid=%.3e excis=%.6e\n", tcurr + dt, s[0], d, b[R1LG_FLUX][0], b[R1LG_RESET][0], w[0],
    route1_lg.face, route1_lg.excess, d - b[R1LG_FLUX][0] - b[R1LG_RESET][0] - w[0] - x[0], x[0]);
  gkyl_moment_app_cout(app, stderr, "[LEDGER-NF] t=%.6g proj n=%ld D=%.3e S=%.3e,%.3e,%.3e tau=%.3e |dS|=%.3e"
    " |dtau|=%.3e lift n=%ld tau=%.3e cap n=%ld |dS|=%.3e sites n=%ld,%ld,%ld excis D=%.3e S=%.3e,%.3e,%.3e"
    " tau=%.3e between D=%.3e S=%.3e,%.3e,%.3e tau=%.3e check=%.1e\n", tcurr + dt,
    route1_lg.n[R1LG_PROJ],
    m[R1LG_PROJ][0], m[R1LG_PROJ][1], m[R1LG_PROJ][2], m[R1LG_PROJ][3], m[R1LG_PROJ][4], m[R1LG_PROJ][5], m[R1LG_PROJ][6],
    route1_lg.n[R1LG_LIFT], m[R1LG_LIFT][4], route1_lg.n[R1LG_CAP], m[R1LG_CAP][5], route1_lg.s[0],
    route1_lg.s[1], route1_lg.s[2], x[0], x[1], x[2], x[3], x[4],
    w[0], w[1], w[2], w[3], w[4], route1_lg.check);
}

// One forward-Euler stage of the fluid alone, as production's forward_euler (mom_update_ssp_rk.c) takes it for the
// GR fluid of the mixed step, where its coupling and excision hooks do nothing: RHS, CFL, accumulate, BCs.
static void
route1_fluid_fe(gkyl_moment_app *app, struct moment_species *fsp, double t, double dt,
  const struct gkyl_array *fin, struct gkyl_array *fout, struct gkyl_update_status *st)
{
  app->stat.nfeuler += 1;
  double dtmin = moment_species_rhs(app, fsp, route1_fx_fill(app, fin), fout); // excision outflow fill (off: fin)
  double rel = (dt - dtmin)/dt;
  if (rel > 0 && rel < 0.01) dtmin = dt;
  double dta = st->dt_actual = dt < dtmin ? dt : dtmin;
  st->dt_suggested = dtmin;
  route1_fx_drop(app, fout, dta); // excised cells: RHS dropped, D flux into the mask recorded
  gkyl_array_accumulate_range(gkyl_array_scale_range(fout, dta, &app->local), 1.0, fin, &app->local);
  moment_species_apply_bc(app, t + dta, fsp, fout);
}

// GKYL_ROUTE1_FOFC=1: first-order flux correction (Lemaster & Stone 2009; Athena++'s FOFC) inside production's fluid
// SSP-RK3. After each forward-Euler stage the local cells are checked with the validator's per-cell test
// (mixed_gr_euler_state_valid; atmosphere from the live density, no barotropic waiver: route1_fofc_bad). The failing cells are marked and the stage is redone from its input, with every face
// that touches a marked cell reconstructed piecewise constant. That face is shared by both cells, so the flux still
// telescopes. The mask goes through gkyl_mp_scheme_set_lo_mask (mp_scheme.c). Marks accumulate over at most 3 redos
// of a stage and are cleared before the next stage. Each stage stays a forward-Euler step of production's RHS,
// combined with production's weights and CFL restarts. When no cell fails, the update is production's. Also while
// well-balanced: the face then reconstructs the deviation from equilibrium piecewise constant (mp_scheme.c, meqn 76),
// so a static equilibrium stays exact. Used when the fluid is the only species the RK3 updates and there is no
// field (route1_fluid_rk3).
extern void gkyl_mp_scheme_set_lo_mask(gkyl_mp_scheme *mp, const struct gkyl_array *mask);

static bool
route1_fofc(void)
{
  const char *v = getenv("GKYL_ROUTE1_FOFC");
  return v && atoi(v) != 0;
}

// True when cell q fails the FOFC test: the validator's test (mixed_gr_euler_state_valid, same order of operations) with
// the atmosphere taken from the live density and without the validator's barotropic waiver; marker = the cell's
// density marker for the [FOFC] log (NAN when not reached).
static bool
route1_fofc_bad(const struct moment_species *fsp, const double *q, double rho_atm, double *marker)
{
  *marker = NAN;
  for (int m = 0; m < fsp->num_equations; ++m) if (!isfinite(q[m])) return true;
  if (!(q[27] >= pow(10.0, -8.0))) return false;
  if (!(q[0] > 0.0)) return true;
  double g[3][3] = { { q[9], q[10], q[11] }, { q[12], q[13], q[14] }, { q[15], q[16], q[17] } }, gi[3][3];
  double det = sym3_inverse(g, gi);
  if (!(isfinite(det) && det > 0.0)) return true;
  double S[3] = { q[1], q[2], q[3] }, de = q[0] + q[4], s2 = 0.0;
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) s2 += gi[i][j]*S[i]*S[j];
  double cone = mixed_gr_euler_momentum_capacity(q) - s2;
  *marker = mixed_gr_euler_density_marker(fsp, q, sqrt(det));
  // Atmosphere from the live density D / sqrt(gamma), with the validator's band constant. The marker (slot 71 when
  // well-balanced) is the t = 0 equilibrium density, which would exempt matter that moved into cells that started as
  // atmosphere. No barotropic waiver: every other cell outside the cone is redone first order.
  bool in_band = q[0]/sqrt(det) <= mixed_atm_band*rho_atm;
  return !(isfinite(de) && isfinite(s2) && isfinite(cone) && de > 0.0 && (cone > 0.0 || in_band));
}

// Marks (mask = 1) the local cells of f that fail the test; returns how many were newly marked. Logs one [FOFC] line
// when any cell fails: failing count, newly marked, radius range, density marker / rho_atm range.
static int
route1_fofc_mark(gkyl_moment_app *app, const struct moment_species *fsp, const struct gkyl_array *f,
  struct gkyl_array *mask, double t, int stage, int pass)
{
  double rho_atm = container_of(fsp->equation, struct wv_gr_euler, eqn)->rho_atm;
  int nbad = 0, nnew = 0;
  double rmin = INFINITY, rmax = 0.0, mmin = INFINITY, mmax = 0.0;
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &app->local);
  while (gkyl_range_iter_next(&it)) {
    long l = gkyl_range_idx(&app->local_ext, it.idx);
    double mk;
    if (route1_fx_masked(l)) continue; // excised: not an evolved fluid cell
    if (!route1_fofc_bad(fsp, gkyl_array_cfetch(f, l), rho_atm, &mk)) continue;
    double *w = gkyl_array_fetch(mask, l), xc[3] = { 0, 0, 0 }, r = 0.0;
    nbad += 1;
    if (!(w[0] > 0.0)) { w[0] = 1.0; nnew += 1; }
    gkyl_rect_grid_cell_center(&app->grid, it.idx, xc);
    for (int d = 0; d < app->ndim; ++d) r += xc[d]*xc[d];
    r = sqrt(r);
    rmin = fmin(rmin, r); rmax = fmax(rmax, r);
    if (isfinite(mk)) { mmin = fmin(mmin, mk/rho_atm); mmax = fmax(mmax, mk/rho_atm); }
  }
  if (nbad)
    gkyl_moment_app_cout(app, stderr, "[FOFC] t=%.8g stage=%d pass=%d bad=%d new=%d r=[%.3f,%.3f]"
      " marker/rho_atm=[%.3e,%.3e]\n", t, stage, pass, nbad, nnew, rmin, rmax, mmin, mmax);
  return nnew;
}

// One forward-Euler stage with the correction. Stage 1 keeps a CFL-shortened length (as production); for stages 2
// and 3 a shortened length returns at once, as production then restarts the RK3. Cells that still fail after the
// redos show as a [FOFC] line with new=0 (the validator then rejects the step, as in production).
static void
route1_fofc_fe(gkyl_moment_app *app, struct moment_species *fsp, double t, double dt,
  const struct gkyl_array *fin, struct gkyl_array *fout, struct gkyl_update_status *st, struct gkyl_array *mask,
  int stage)
{
  route1_fluid_fe(app, fsp, t, dt, fin, fout, st);
  bool marked = false;
  for (int pass = 0; ; ++pass) {
    if (stage > 1 && st->dt_actual < dt) break;
    if (route1_fofc_mark(app, fsp, fout, mask, t, stage, pass) == 0 || pass == 3) break;
    marked = true;
    double h = st->dt_actual;
    gkyl_mp_scheme_set_lo_mask(fsp->mp_slvr, mask);
    route1_fluid_fe(app, fsp, t, h, fin, fout, st);
    gkyl_mp_scheme_set_lo_mask(fsp->mp_slvr, NULL);
    if (stage == 1) dt = h;
  }
  if (marked) gkyl_array_clear(mask, 0.0);
}

static struct gkyl_update_status
route1_fluid_fofc(gkyl_moment_app *app, int fidx, double t, double h)
{
  struct moment_species *fsp = &app->species[fidx];
  static struct gkyl_array *mask;
  if (!mask) {
    mask = gkyl_array_new(GKYL_DOUBLE, 1, app->local_ext.volume);
    gkyl_array_clear(mask, 0.0);
    gkyl_moment_app_cout(app, stderr, "[FOFC] on: fluid meqn = %d (first-order faces through the surface-U1 path when"
      " 76)\n", fsp->num_equations);
  }
  struct gkyl_array *f0 = fsp->f0, *f1 = fsp->f1, *fn = fsp->fnew;
  const struct gkyl_range *r = &app->local_ext;
  struct gkyl_update_status st = { .success = true };
  route1_fx_update(app, fsp, t); // excision mask growth (legal only) and boundary legality check
  for (;;) {
    route1_fofc_fe(app, fsp, t, h, f0, f1, &st, mask, 1);
    route1_fx_stage[0] = route1_fx_res;
    h = st.dt_actual;
    route1_fofc_fe(app, fsp, t + h, h, f1, fn, &st, mask, 2);
    route1_fx_stage[1] = route1_fx_res;
    if (st.dt_actual < h) { h = st.dt_actual; continue; }
    gkyl_array_accumulate_range(gkyl_array_set_range(f1, 0.75, f0, r), 0.25, fn, r);
    route1_fx_keep(app, f1, f0);
    route1_fofc_fe(app, fsp, t + 0.5*h, h, f1, fn, &st, mask, 3);
    route1_fx_stage[2] = route1_fx_res;
    if (st.dt_actual < h) { h = st.dt_actual; continue; }
    gkyl_array_accumulate_range(gkyl_array_set_range(f1, 1.0/3.0, f0, r), 2.0/3.0, fn, r);
    route1_fx_keep(app, f1, f0);
    gkyl_array_copy_range(f0, f1, r);
    // D into the excision mask over the RK3: u0 + h (L0/6 + L1/6 + 2 L2/3)
    route1_fx_pend += route1_fx_stage[0]/6.0 + route1_fx_stage[1]/6.0 + 2.0*route1_fx_stage[2]/3.0;
    break;
  }
  st.dt_actual = h;
  return st;
}

// One fluid MP SSP-RK3 update of length h at t (a half-step of the mixed step): with GKYL_ROUTE1_FOFC the first-order
// flux correction (route1_fluid_fofc) when the fluid is the only species the RK3 updates and there is no field;
// otherwise production's update.
static struct gkyl_update_status
route1_fluid_rk3(gkyl_moment_app *app, int fidx, double t, double h)
{
  struct moment_species *fsp = &app->species[fidx];
  if (route1_fofc() && fsp->has_gr_euler && fsp->scheme_type == GKYL_MOMENT_MP) { // WB too: U1 of the deviation
    int n = 0;
    for (int i = 0; i < app->num_species; ++i) n += app->species[i].scheme_type != GKYL_MOMENT_WAVE_PROP;
    if (n == 1 && !app->has_field) return route1_fluid_fofc(app, fidx, t, h);
  }
  return moment_update_ssp_rk3_at(app, t, h);
}
