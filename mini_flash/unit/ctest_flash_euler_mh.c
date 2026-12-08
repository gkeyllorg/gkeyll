#include <acutest.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_flash_euler_mh.h>
#include <gkyl_flash_euler_mh_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_euler.h>

#include <float.h>
#include <math.h>

#define NGHOST 2

// 1D test setup: grid, ranges, solution arrays and the updater.
struct mh_test {
  double gas_gamma;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
  struct gkyl_array *q, *qnew;
  struct gkyl_wv_eqn *eqn;
  struct gkyl_flash_euler_mh *up;
  bool periodic; // Periodic BCs if true, copy (outflow) BCs otherwise.
};

static struct mh_test
mh_test_new(
  int cells, double lower, double upper, double gas_gamma, double cfl, bool periodic,
  enum gkyl_wv_euler_rp rp_type, bool entropy_fix
)
{
  struct mh_test t = {.gas_gamma = gas_gamma, .periodic = periodic};
  gkyl_rect_grid_init(&t.grid, 1, (double[]){lower}, (double[]){upper}, (int[]){cells});
  gkyl_create_grid_ranges(&t.grid, (int[]){NGHOST}, &t.local_ext, &t.local);
  t.q = gkyl_array_new(GKYL_DOUBLE, FLASH_EULER_MH_NEQ, t.local_ext.volume);
  t.qnew = gkyl_array_new(GKYL_DOUBLE, FLASH_EULER_MH_NEQ, t.local_ext.volume);
  t.eqn =
    gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){.gas_gamma = gas_gamma, .rp_type = rp_type});
  t.up = gkyl_flash_euler_mh_inew(&(struct gkyl_flash_euler_mh_inp){
    .grid = &t.grid,
    .local_ext = &t.local_ext,
    .equation = t.eqn,
    .rp_type = rp_type,
    .entropy_fix = entropy_fix,
    .cfl = cfl,
  });
  return t;
}

static void
mh_test_release(struct mh_test *t)
{
  gkyl_flash_euler_mh_release(t->up);
  gkyl_wv_eqn_release(t->eqn);
  gkyl_array_release(t->q);
  gkyl_array_release(t->qnew);
}

static double *
cell(struct gkyl_array *arr, const struct gkyl_range *rng, int i)
{
  return gkyl_array_fetch(arr, gkyl_range_idx(rng, (int[]){i}));
}

// Set q in each interior cell from a primitive-state function of the cell center.
static void
mh_test_set_prim(
  struct mh_test *t, void (*prim)(double x, double v[FLASH_EULER_MH_NEQ], void *ctx), void *ctx
)
{
  for (int i = t->local.lower[0]; i <= t->local.upper[0]; ++i) {
    double x = t->grid.lower[0] + (i - 0.5) * t->grid.dx[0], v[FLASH_EULER_MH_NEQ];
    prim(x, v, ctx);
    flash_euler_mh_prim_to_cons(t->gas_gamma, v, cell(t->q, &t->local_ext, i));
  }
}

// Fill the ghost cells of q.
static void
mh_test_apply_bc(struct mh_test *t)
{
  int lo = t->local.lower[0], hi = t->local.upper[0];
  for (int g = 1; g <= NGHOST; ++g) {
    int src_lo = t->periodic ? hi - g + 1 : lo;
    int src_hi = t->periodic ? lo + g - 1 : hi;
    memcpy(
      cell(t->q, &t->local_ext, lo - g), cell(t->q, &t->local_ext, src_lo),
      FLASH_EULER_MH_NEQ * sizeof(double)
    );
    memcpy(
      cell(t->q, &t->local_ext, hi + g), cell(t->q, &t->local_ext, src_hi),
      FLASH_EULER_MH_NEQ * sizeof(double)
    );
  }
}

// Advance q to t_end at the maximum stable time step. Returns number of steps.
static int
mh_test_run(struct mh_test *t, double t_end)
{
  double tcurr = 0.0;
  int nsteps = 0;
  while (tcurr < t_end * (1.0 - 1e-14)) {
    mh_test_apply_bc(t);
    // Check before fmin, which would drop a NaN.
    double dt_max = gkyl_flash_euler_mh_max_dt(t->up, &t->local, t->q);
    if (!(dt_max > 0.0)) {
      TEST_CHECK(dt_max > 0.0);
      TEST_MSG("invalid max dt %g at t = %g", dt_max, tcurr);
      break;
    }
    double dt = fmin(dt_max, t_end - tcurr);
    gkyl_flash_euler_mh_advance(t->up, dt, &t->local, t->q, t->qnew);
    gkyl_array_copy_range(t->q, t->qnew, &t->local);
    tcurr += dt;
    nsteps += 1;
  }
  return nsteps;
}

// Exact solution of the Euler Riemann problem (Toro, Ch. 4).
struct riemann_state {
  double rho, u, p;
};

static double
exact_fk(double p, struct riemann_state s, double g, double *dfk)
{
  double c = sqrt(g * s.p / s.rho);
  if (p > s.p) { // Shock.
    double A = 2.0 / ((g + 1.0) * s.rho), B = (g - 1.0) / (g + 1.0) * s.p;
    double sq = sqrt(A / (p + B));
    *dfk = sq * (1.0 - 0.5 * (p - s.p) / (p + B));
    return (p - s.p) * sq;
  }
  // Rarefaction.
  *dfk = pow(p / s.p, -0.5 * (g + 1.0) / g) / (s.rho * c);
  return 2.0 * c / (g - 1.0) * (pow(p / s.p, 0.5 * (g - 1.0) / g) - 1.0);
}

// Sample the exact solution at x/t = xi.
static struct riemann_state
exact_riemann(struct riemann_state L, struct riemann_state R, double g, double xi)
{
  double p = fmax(1e-8, 0.5 * (L.p + R.p)), dfl, dfr;
  for (int it = 0; it < 100; ++it) {
    double f = exact_fk(p, L, g, &dfl) + exact_fk(p, R, g, &dfr) + R.u - L.u;
    double pnew = fmax(1e-12, p - f / (dfl + dfr));
    double rel = fabs(pnew - p) / (0.5 * (pnew + p));
    p = pnew;
    if (rel < 1e-14) {
      break;
    }
  }
  double fl = exact_fk(p, L, g, &dfl), fr = exact_fk(p, R, g, &dfr);
  double ustar = 0.5 * (L.u + R.u) + 0.5 * (fr - fl);
  double gm = (g - 1.0) / (g + 1.0);

  bool left = xi <= ustar;
  struct riemann_state K = left ? L : R;
  double sgn = left ? 1.0 : -1.0; // Mirror the right side onto the left formulas.
  double cK = sqrt(g * K.p / K.rho);
  double xs = sgn * xi, uK = sgn * K.u, us = sgn * ustar;

  if (p > K.p) { // Shock.
    double S = uK - cK * sqrt((g + 1.0) / (2.0 * g) * p / K.p + (g - 1.0) / (2.0 * g));
    if (xs <= S) {
      return K;
    }
    double rho = K.rho * (p / K.p + gm) / (gm * p / K.p + 1.0);
    return (struct riemann_state){rho, ustar, p};
  }
  // Rarefaction.
  double cstar = cK * pow(p / K.p, 0.5 * (g - 1.0) / g);
  double head = uK - cK, tail = us - cstar;
  if (xs <= head) {
    return K;
  }
  if (xs >= tail) {
    return (struct riemann_state){K.rho * pow(p / K.p, 1.0 / g), ustar, p};
  }
  double c = 2.0 / (g + 1.0) * (cK + 0.5 * (g - 1.0) * (uK - xs));
  double u = 2.0 / (g + 1.0) * (cK + 0.5 * (g - 1.0) * uK + xs);
  double rho = K.rho * pow(c / cK, 2.0 / (g - 1.0));
  return (struct riemann_state){rho, sgn * u, K.p * pow(c / cK, 2.0 * g / (g - 1.0))};
}

struct riemann_ctx {
  struct riemann_state L, R;
  double x0;
};

static void
prim_riemann(double x, double v[FLASH_EULER_MH_NEQ], void *ctx)
{
  struct riemann_ctx *rc = ctx;
  struct riemann_state s = x < rc->x0 ? rc->L : rc->R;
  v[0] = s.rho;
  v[1] = s.u;
  v[2] = 0.0;
  v[3] = 0.0;
  v[4] = s.p;
}

static void
prim_uniform(double x, double v[FLASH_EULER_MH_NEQ], void *ctx)
{
  v[0] = 1.3;
  v[1] = 0.5;
  v[2] = 0.2;
  v[3] = -0.1;
  v[4] = 0.7;
}

// Smooth density wave advected at uniform velocity and pressure.
static void
prim_density_wave(double x, double v[FLASH_EULER_MH_NEQ], void *ctx)
{
  v[0] = 1.0 + 0.2 * sin(2.0 * M_PI * x);
  v[1] = 1.0;
  v[2] = 0.0;
  v[3] = 0.0;
  v[4] = 1.0;
}

// Eigenvectors are biorthonormal and satisfy A r_m = lam_m r_m.
void
test_eigensystem(void)
{
  double g = 1.4, v[FLASH_EULER_MH_NEQ] = {1.3, 0.4, -0.2, 0.7, 2.1};
  double lam[FLASH_EULER_MH_NEQ], lev[FLASH_EULER_MH_NEQ][FLASH_EULER_MH_NEQ],
    rev[FLASH_EULER_MH_NEQ][FLASH_EULER_MH_NEQ];
  flash_euler_mh_eigensystem(g, v, lam, lev, rev);

  // Quasi-linear primitive matrix (Lee 2013 Eq. 7 with B = 0).
  double rho = v[0], u = v[1],
         A[FLASH_EULER_MH_NEQ][FLASH_EULER_MH_NEQ] = {
           {u, rho, 0, 0, 0},
           {0, u, 0, 0, 1.0 / rho},
           {0, 0, u, 0, 0},
           {0, 0, 0, u, 0},
           {0, g * v[4], 0, 0, u}
         };

  for (int m = 0; m < FLASH_EULER_MH_NEQ; ++m) {
    for (int n = 0; n < FLASH_EULER_MH_NEQ; ++n) {
      double dot = 0.0;
      for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
        dot += lev[m][k] * rev[n][k];
      }
      TEST_CHECK(fabs(dot - (m == n ? 1.0 : 0.0)) < 1e-14);
    }
    for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
      double ar = 0.0;
      for (int j = 0; j < FLASH_EULER_MH_NEQ; ++j) {
        ar += A[k][j] * rev[m][j];
      }
      TEST_CHECK(fabs(ar - lam[m] * rev[m][k]) < 1e-14 * (1.0 + fabs(ar)));
    }
  }
}

// A uniform state is preserved to round-off.
void
test_uniform(void)
{
  struct mh_test t = mh_test_new(16, 0.0, 1.0, 1.4, 0.9, true, WV_EULER_RP_ROE, false);
  mh_test_set_prim(&t, prim_uniform, 0);
  double q0[FLASH_EULER_MH_NEQ];
  memcpy(q0, cell(t.q, &t.local_ext, 1), sizeof q0);

  mh_test_run(&t, 0.5);

  for (int i = 1; i <= 16; ++i) {
    const double *q = cell(t.q, &t.local_ext, i);
    for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
      TEST_CHECK(fabs(q[k] - q0[k]) < 1e-14);
    }
  }
  mh_test_release(&t);
}

// Mass, momentum and energy are conserved to round-off on a periodic grid.
static void
conservation_check(struct riemann_ctx *rc, bool entropy_fix)
{
  struct mh_test t = mh_test_new(64, 0.0, 1.0, 1.4, 0.9, true, WV_EULER_RP_ROE, entropy_fix);
  mh_test_set_prim(&t, prim_riemann, rc);

  double tot0[FLASH_EULER_MH_NEQ] = {0}, tot1[FLASH_EULER_MH_NEQ] = {0};
  for (int i = 1; i <= 64; ++i) {
    for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
      tot0[k] += cell(t.q, &t.local_ext, i)[k];
    }
  }

  mh_test_run(&t, 0.3);

  for (int i = 1; i <= 64; ++i) {
    for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
      tot1[k] += cell(t.q, &t.local_ext, i)[k];
    }
  }
  for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
    TEST_CHECK(fabs(tot1[k] - tot0[k]) < 1e-13 * 64);
    TEST_MSG("comp %d: before %.16e, after %.16e", k, tot0[k], tot1[k]);
  }
  mh_test_release(&t);
}

void
test_conservation(void)
{
  // Sod, plain Roe.
  struct riemann_ctx sod = {.L = {1.0, 0.0, 1.0}, .R = {0.125, 0.0, 0.1}, .x0 = 0.5};
  conservation_check(&sod, false);
  // Toro's test 1 (transonic rarefaction), Roe with the entropy fix active.
  struct riemann_ctx toro1 = {.L = {1.0, 0.75, 1.0}, .R = {0.125, 0.0, 0.1}, .x0 = 0.3};
  conservation_check(&toro1, true);
}

// L1 density error of the density wave after one period.
static double
density_wave_error(int cells)
{
  struct mh_test t = mh_test_new(cells, 0.0, 1.0, 1.4, 0.8, true, WV_EULER_RP_ROE, false);
  mh_test_set_prim(&t, prim_density_wave, 0);
  mh_test_run(&t, 1.0);

  double err = 0.0;
  for (int i = 1; i <= cells; ++i) {
    // Exact cell average of 1 + 0.2 sin(2 pi x).
    double xl = (i - 1) * t.grid.dx[0], xr = i * t.grid.dx[0];
    double avg =
      1.0 + 0.2 * (cos(2.0 * M_PI * xl) - cos(2.0 * M_PI * xr)) / (2.0 * M_PI * t.grid.dx[0]);
    err += fabs(cell(t.q, &t.local_ext, i)[0] - avg) * t.grid.dx[0];
  }
  mh_test_release(&t);
  return err;
}

// Smooth advection converges at second order.
void
test_convergence(void)
{
  int cells[] = {32, 64, 128, 256};
  double err[4];
  for (int n = 0; n < 4; ++n) {
    err[n] = density_wave_error(cells[n]);
  }
  for (int n = 1; n < 4; ++n) {
    double order = log2(err[n - 1] / err[n]);
    TEST_CHECK(order > 1.8);
    TEST_MSG("N=%d: L1 error %.4e, order %.3f", cells[n], err[n], order);
  }
}

// L1 error in density, velocity and pressure against the exact Riemann solution.
static void
riemann_errors(struct mh_test *t, struct riemann_ctx *rc, double tend, double err[3])
{
  err[0] = err[1] = err[2] = 0.0;
  for (int i = t->local.lower[0]; i <= t->local.upper[0]; ++i) {
    double x = t->grid.lower[0] + (i - 0.5) * t->grid.dx[0], v[FLASH_EULER_MH_NEQ];
    flash_euler_mh_cons_to_prim(t->gas_gamma, cell(t->q, &t->local_ext, i), v);
    struct riemann_state ex = exact_riemann(rc->L, rc->R, t->gas_gamma, (x - rc->x0) / tend);
    err[0] += fabs(v[0] - ex.rho) * t->grid.dx[0];
    err[1] += fabs(v[1] - ex.u) * t->grid.dx[0];
    err[2] += fabs(v[4] - ex.p) * t->grid.dx[0];
  }
}

// Sod shock tube with the given Riemann solver matches the exact solution:
// L1 errors at N=200 are below err_max and decrease with resolution.
static void
sod_check(enum gkyl_wv_euler_rp rp_type, const double err_max[3])
{
  struct riemann_ctx rc = {.L = {1.0, 0.0, 1.0}, .R = {0.125, 0.0, 0.1}, .x0 = 0.5};
  int cells[] = {100, 200, 400};
  double err[3][3];
  for (int n = 0; n < 3; ++n) {
    struct mh_test t = mh_test_new(cells[n], 0.0, 1.0, 1.4, 0.8, false, rp_type, false);
    mh_test_set_prim(&t, prim_riemann, &rc);
    mh_test_run(&t, 0.2);
    riemann_errors(&t, &rc, 0.2, err[n]);
    mh_test_release(&t);
    TEST_MSG("N=%d: L1 err rho %.3e, u %.3e, p %.3e", cells[n], err[n][0], err[n][1], err[n][2]);
  }
  for (int k = 0; k < 3; ++k) {
    TEST_CHECK(err[1][k] < err_max[k]);
    TEST_CHECK(err[2][k] < err[1][k] && err[1][k] < err[0][k]); // Converging.
  }
}

void
test_sod_roe(void)
{
  double err_max[3] = {3e-3, 5e-3, 2e-3}; // N=200 bounds, about 25% above measured.
  sod_check(WV_EULER_RP_ROE, err_max);
}

void
test_sod_hll(void)
{
  double err_max[3] = {5e-3, 6.5e-3, 3e-3}; // N=200 bounds, about 25% above measured.
  sod_check(WV_EULER_RP_HLL, err_max);
}

// Strong double rarefaction (Toro's "123" problem) keeps density and pressure
// positive. Not run with Roe: the linearized Roe solver is not positivity
// preserving (Einfeldt et al. 1991) and produces negative pressures here.
static void
check_123(enum gkyl_wv_euler_rp rp_type)
{
  struct riemann_ctx rc = {.L = {1.0, -2.0, 0.4}, .R = {1.0, 2.0, 0.4}, .x0 = 0.5};
  struct mh_test t = mh_test_new(200, 0.0, 1.0, 1.4, 0.8, false, rp_type, false);
  mh_test_set_prim(&t, prim_riemann, &rc);
  mh_test_run(&t, 0.15);

  int num_bad = 0; // Cells with non-positive or NaN density or pressure.
  double rho_min = DBL_MAX, p_min = DBL_MAX;
  for (int i = 1; i <= 200; ++i) {
    double v[FLASH_EULER_MH_NEQ];
    flash_euler_mh_cons_to_prim(t.gas_gamma, cell(t.q, &t.local_ext, i), v);
    if (!(v[0] > 0.0 && v[4] > 0.0)) {
      num_bad += 1;
    }
    rho_min = fmin(rho_min, v[0]);
    p_min = fmin(p_min, v[4]);
  }
  TEST_CHECK(num_bad == 0);
  TEST_MSG("%d bad cells, min rho %.3e, min p %.3e", num_bad, rho_min, p_min);
  mh_test_release(&t);
}

void
test_123_hllc(void)
{
  check_123(WV_EULER_RP_HLLC);
}
void
test_123_hll(void)
{
  check_123(WV_EULER_RP_HLL);
}

// Mass flux error of the Roe face flux (with or without the entropy fix)
// against the exact Godunov flux at x/t = 0, for face states vl and vr.
static double
roe_mass_flux_err(
  const struct gkyl_wv_eqn *eqn, double g, bool entropy_fix, struct riemann_state L,
  struct riemann_state R, struct riemann_state vl, struct riemann_state vr
)
{
  double ql[FLASH_EULER_MH_NEQ] = {vl.rho, vl.u, 0.0, 0.0, vl.p};
  double qr[FLASH_EULER_MH_NEQ] = {vr.rho, vr.u, 0.0, 0.0, vr.p};
  double flux[FLASH_EULER_MH_NEQ];
  flash_euler_mh_riemann_flux(eqn, g, entropy_fix, ql, qr, flux);
  struct riemann_state s0 = exact_riemann(L, R, g, 0.0);
  return flux[0] - s0.rho * s0.u;
}

// Entropy fix kernel:
//   - inactive (bitwise equal to Roe) when no acoustic wave is transonic (Sod);
//   - on the transonic Toro test 1 jump, closer to the exact Godunov flux;
//   - consistent: on small jumps straddling the sonic point (states from the
//     exact fan at x/t = -d and +d) the flux error decreases at second order.
void
test_entropy_fix_flux(void)
{
  double g = 1.4;
  struct gkyl_wv_eqn *eqn = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){.gas_gamma = g});

  double vl[FLASH_EULER_MH_NEQ] = {1.0, 0.0, 0.0, 0.0, 1.0},
         vr[FLASH_EULER_MH_NEQ] = {0.125, 0.0, 0.0, 0.0, 0.1};
  double f_roe[FLASH_EULER_MH_NEQ], f_fix[FLASH_EULER_MH_NEQ];
  flash_euler_mh_riemann_flux(eqn, g, false, vl, vr, f_roe);
  flash_euler_mh_riemann_flux(eqn, g, true, vl, vr, f_fix);
  for (int k = 0; k < FLASH_EULER_MH_NEQ; ++k) {
    TEST_CHECK(f_fix[k] == f_roe[k]);
  }

  struct riemann_state L = {1.0, 0.75, 1.0}, R = {0.125, 0.0, 0.1};
  double err_roe = roe_mass_flux_err(eqn, g, false, L, R, L, R);
  double err_fix = roe_mass_flux_err(eqn, g, true, L, R, L, R);
  TEST_CHECK(fabs(err_fix) < fabs(err_roe));
  TEST_MSG("Toro 1 jump: mass flux error Roe %.3e, fix %.3e", err_roe, err_fix);

  double err_prev = 0.0;
  for (int n = 0; n < 4; ++n) {
    double d = 0.1 / pow(2.0, n);
    double err =
      roe_mass_flux_err(eqn, g, true, L, R, exact_riemann(L, R, g, -d), exact_riemann(L, R, g, d));
    if (n > 0) {
      TEST_CHECK(fabs(err_prev / err) > 3.5);
      TEST_MSG("d=%.4f: mass flux error %.3e, ratio %.3f", d, err, err_prev / err);
    }
    err_prev = err;
  }
  gkyl_wv_eqn_release(eqn);
}

// L1 density error against the exact Riemann solution, Roe with or without the
// entropy fix.
static double
roe_riemann_l1_rho(struct riemann_ctx *rc, double tend, int cells, bool entropy_fix)
{
  struct mh_test t = mh_test_new(cells, 0.0, 1.0, 1.4, 0.8, false, WV_EULER_RP_ROE, entropy_fix);
  mh_test_set_prim(&t, prim_riemann, rc);
  mh_test_run(&t, tend);
  double err[3];
  riemann_errors(&t, rc, tend, err);
  mh_test_release(&t);
  return err[0];
}

// Scheme with the entropy fix:
//   - Sod has no transonic wave, so the result is unchanged by the fix;
//   - Toro's test 1 (transonic left rarefaction) converges.
// Note: MUSCL-Hancock face jumps are small in the rarefaction, where the fix
// does not improve on plain Roe; Toro 1 L1 errors are slightly larger with it.
void
test_entropy_fix(void)
{
  struct riemann_ctx sod = {.L = {1.0, 0.0, 1.0}, .R = {0.125, 0.0, 0.1}, .x0 = 0.5};
  double err_sod_fix = roe_riemann_l1_rho(&sod, 0.2, 100, true);
  TEST_CHECK(err_sod_fix == roe_riemann_l1_rho(&sod, 0.2, 100, false));

  struct riemann_ctx toro1 = {.L = {1.0, 0.75, 1.0}, .R = {0.125, 0.0, 0.1}, .x0 = 0.3};
  int cells[] = {100, 200, 400};
  double err[3];
  for (int n = 0; n < 3; ++n) {
    err[n] = roe_riemann_l1_rho(&toro1, 0.2, cells[n], true);
    TEST_MSG("N=%d: L1 density error %.3e", cells[n], err[n]);
  }
  TEST_CHECK(err[2] < err[1] && err[1] < err[0]);
  TEST_CHECK(err[1] < 3.8e-3); // N=200 bound, about 25% above measured.
}

TEST_LIST = {
  {"eigensystem", test_eigensystem},
  {"uniform", test_uniform},
  {"conservation", test_conservation},
  {"convergence", test_convergence},
  {"sod_roe", test_sod_roe},
  {"sod_hll", test_sod_hll},
  {"123_hllc", test_123_hllc},
  {"123_hll", test_123_hll},
  {"entropy_fix_flux", test_entropy_fix_flux},
  {"entropy_fix", test_entropy_fix},
  {NULL, NULL}
};
