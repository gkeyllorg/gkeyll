// Tests of the sources of the multi-fluid equations: the implicit solve of the fluids with the
// electric field for Newtonian and relativistic species (gkyl_moment_em_coupling), the split
// collisions and friction, and the coupling of general relativistic fluids with their field in the
// frame of the Eulerian observer (gkyl_gr_fluid_em_source).

#include <math.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_fluid_em_source.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_moment_em_coupling.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_sr_euler.h>

// One cell with two species.
struct cell {
  struct gkyl_rect_grid grid;
  struct gkyl_range range;
  struct gkyl_array *fluid[2], *accel[2], *p_rhs[2], *nT[2], *em, *current, *ext_em;
};

static struct gkyl_array *
cell_array(int ncomp)
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, ncomp, 1);
  memset(arr->data, 0, arr->size * arr->esznc);
  return arr;
}

static void
cell_init(struct cell *c, double xc)
{
  double lower[1] = {xc - 0.5}, upper[1] = {xc + 0.5};
  int cells[1] = {1}, lo[1] = {1};
  gkyl_rect_grid_init(&c->grid, 1, lower, upper, cells);
  gkyl_range_init(&c->range, 1, lo, lo);
  for (int s = 0; s < 2; ++s) {
    c->fluid[s] = cell_array(10);
    c->accel[s] = cell_array(3);
    c->p_rhs[s] = cell_array(10);
    c->nT[s] = cell_array(2);
  }
  c->em = cell_array(8);
  c->current = cell_array(3);
  c->ext_em = cell_array(6);
}

static void
cell_release(struct cell *c)
{
  for (int s = 0; s < 2; ++s) {
    gkyl_array_release(c->fluid[s]);
    gkyl_array_release(c->accel[s]);
    gkyl_array_release(c->p_rhs[s]);
    gkyl_array_release(c->nT[s]);
  }
  gkyl_array_release(c->em);
  gkyl_array_release(c->current);
  gkyl_array_release(c->ext_em);
}

static void
cell_set(struct gkyl_array *arr, int n, const double *vals)
{
  memcpy(gkyl_array_fetch(arr, 0), vals, sizeof(double[n]));
}

static void
advance(
  const gkyl_moment_em_coupling *slvr, struct cell *c, double t, double dt,
  const struct gkyl_array *background, enum gkyl_moment_step_part part
)
{
  const struct gkyl_array *accel[2] = {c->accel[0], c->accel[1]};
  const struct gkyl_array *p_rhs[2] = {c->p_rhs[0], c->p_rhs[1]};
  const struct gkyl_array *nT[2] = {c->nT[0], c->nT[1]};
  gkyl_moment_em_coupling_implicit_advance(
    slvr, t, dt, &c->range, c->fluid, accel, p_rhs, c->em, c->current, c->ext_em, nT, background,
    part
  );
}

// Energy of the fluids and of the electric field.
static double
total_energy(const struct cell *c, double epsilon0)
{
  const double *E = gkyl_array_cfetch(c->em, 0);
  double en = 0.5 * epsilon0 * (E[0] * E[0] + E[1] * E[1] + E[2] * E[2]);
  for (int s = 0; s < 2; ++s) {
    en += ((const double *)gkyl_array_cfetch(c->fluid[s], 0))[4];
  }
  return en;
}

// Electron-ion plasma with a neutral component of the drift, any plasma and cyclotron frequency
// times dt: the energy is kept to round-off and the internal energies do not change.
static void
test_energy(void)
{
  double epsilon0 = 0.5, mass[2] = {1.0 / 1836.2, 1.0}, charge[2] = {-1.0, 1.0};
  for (int k = 0; k < 5; ++k) {
    double dt = 1.0e-3 * pow(10.0, k); // omega_pe dt from 0.06 to 600
    struct cell c;
    cell_init(&c, 0.0);
    struct gkyl_moment_em_coupling_inp inp = {
      .grid = &c.grid,
      .nfluids = 2,
      .epsilon0 = epsilon0,
      .mu0 = 1.0,
    };
    double internal[2] = {0.7, 0.4};
    for (int s = 0; s < 2; ++s) {
      inp.param[s] = (struct gkyl_moment_em_coupling_data){
        .type = GKYL_EQN_EULER,
        .charge = charge[s],
        .mass = mass[s],
      };
      double rho = mass[s], u[3] = {0.1 - 0.3 * s, 0.05, -0.2 + 0.1 * s};
      cell_set(
        c.fluid[s], 5,
        (double[]){
          rho,
          rho * u[0],
          rho * u[1],
          rho * u[2],
          internal[s] + 0.5 * rho * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]),
        }
      );
    }
    cell_set(c.em, 6, (double[]){0.3, -0.1, 0.2, 0.6, 1.0, -0.4});
    gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
    double en0 = total_energy(&c, epsilon0);
    for (int n = 0; n < 200; ++n) {
      advance(slvr, &c, n * dt, dt, 0, n % 2);
    }
    TEST_CHECK(gkyl_compare(total_energy(&c, epsilon0), en0, 1e-11));
    TEST_MSG("dt %g: energy %.16g, at the start %.16g", dt, total_energy(&c, epsilon0), en0);
    for (int s = 0; s < 2; ++s) {
      const double *f = gkyl_array_cfetch(c.fluid[s], 0);
      double in = f[4] - 0.5 * (f[1] * f[1] + f[2] * f[2] + f[3] * f[3]) / f[0];
      TEST_CHECK(gkyl_compare(in, internal[s], 1e-10));
      TEST_MSG("dt %g: internal energy of species %d %g, not %g", dt, s, in, internal[s]);
    }
    gkyl_moment_em_coupling_release(slvr);
    cell_release(&c);
  }
}

// The transport terms give their whole rate to the momentum and to the energy, of a charged and of
// a neutral fluid.
static void
test_transport_rhs(void)
{
  for (int is_charged = 0; is_charged < 2; ++is_charged) {
    struct cell c;
    cell_init(&c, 0.0);
    struct gkyl_moment_em_coupling_inp inp = {
      .grid = &c.grid,
      .nfluids = 2,
      .epsilon0 = 1.0,
      .mu0 = 1.0,
      .static_field = true,
    };
    for (int s = 0; s < 2; ++s) {
      inp.param[s] = (struct gkyl_moment_em_coupling_data){
        .type = GKYL_EQN_EULER,
        .charge = is_charged ? 1.0 : 0.0,
        .mass = 1.0,
      };
      cell_set(c.fluid[s], 5, (double[]){2.0, 0.4, 0.0, -0.2, 3.0});
      cell_set(c.p_rhs[s], 5, (double[]){0.0, 0.3, -0.7, 0.1, 0.9});
    }
    gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
    double dt = 0.25;
    advance(slvr, &c, 0.0, dt, 0, 0);
    const double *f = gkyl_array_cfetch(c.fluid[0], 0);
    double exact[5] = {2.0, 0.4 + 0.3 * dt, -0.7 * dt, -0.2 + 0.1 * dt, 3.0 + 0.9 * dt};
    for (int m = 0; m < 5; ++m) {
      TEST_CHECK(gkyl_compare(f[m], exact[m], 1e-14));
      TEST_MSG("charged %d, component %d: %g, not %g", is_charged, m, f[m], exact[m]);
    }
    gkyl_moment_em_coupling_release(slvr);
    cell_release(&c);
  }
}

// A neutral and a charged fluid together: the neutral one feels the applied acceleration only, and
// the charged one is what it is without the neutral one.
static void
test_neutral_with_charged(void)
{
  double res[2][5];
  for (int k = 0; k < 2; ++k) {
    struct cell c;
    cell_init(&c, 0.0);
    struct gkyl_moment_em_coupling_inp inp = {
      .grid = &c.grid,
      .nfluids = 1 + k,
      .epsilon0 = 1.0,
      .mu0 = 1.0,
    };
    inp.param[0] =
      (struct gkyl_moment_em_coupling_data){.type = GKYL_EQN_EULER, .charge = -1.0, .mass = 0.1};
    inp.param[1] = (struct gkyl_moment_em_coupling_data){.type = GKYL_EQN_EULER};
    cell_set(c.fluid[0], 5, (double[]){0.1, 0.02, 0.0, 0.01, 1.0});
    cell_set(c.fluid[1], 5, (double[]){3.0, 0.3, 0.0, -0.6, 5.0});
    cell_set(c.accel[1], 3, (double[]){0.0, 0.2, 0.1});
    cell_set(c.em, 6, (double[]){0.3, -0.1, 0.2, 0.0, 1.0, -0.4});
    gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
    double dt = 0.4;
    advance(slvr, &c, 0.0, dt, 0, 0);
    memcpy(res[k], gkyl_array_cfetch(c.fluid[0], 0), sizeof(double[5]));
    if (k == 1) {
      const double *f = gkyl_array_cfetch(c.fluid[1], 0);
      double my = 3.0 * 0.2 * dt, mz = -0.6 + 3.0 * 0.1 * dt;
      double en = 5.0 + 0.5 * (my * my + mz * mz - 0.36) / 3.0;
      TEST_CHECK(gkyl_compare(f[1], 0.3, 1e-15) && gkyl_compare(f[2], my, 1e-14));
      TEST_CHECK(gkyl_compare(f[3], mz, 1e-14) && gkyl_compare(f[4], en, 1e-14));
    }
    gkyl_moment_em_coupling_release(slvr);
    cell_release(&c);
  }
  for (int m = 0; m < 5; ++m) {
    TEST_CHECK(res[0][m] == res[1][m]);
  }
}

// Ten-moment fluid in a strong magnetic field (Omega dt = 50) with a relaxation: the pressure
// tensor stays positive, keeps its trace, and relaxes at the rate k0 v_th.
static void
test_ten_moment(void)
{
  struct cell c;
  cell_init(&c, 0.0);
  double k0 = 0.3, dt = 0.5;
  struct gkyl_moment_em_coupling_inp inp = {
    .grid = &c.grid,
    .nfluids = 1,
    .epsilon0 = 1.0,
    .mu0 = 1.0,
    .static_field = true,
  };
  inp.param[0] = (struct gkyl_moment_em_coupling_data){
    .type = GKYL_EQN_TEN_MOMENT,
    .charge = 1.0,
    .mass = 1.0,
    .k0 = k0,
  };
  // p = diag(4, 1, 1) at rest, B along x
  cell_set(c.fluid[0], 10, (double[]){1.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 1.0, 0.0, 1.0});
  cell_set(c.em, 6, (double[]){0.0, 0.0, 0.0, 100.0, 0.0, 0.0});
  gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
  double aniso = 3.0;
  for (int n = 0; n < 10; ++n) {
    advance(slvr, &c, 0.0, dt, 0, 0);
    aniso *= exp(-k0 * sqrt(2.0) * dt);
  }
  const double *f = gkyl_array_cfetch(c.fluid[0], 0);
  TEST_CHECK(gkyl_compare(f[4] + f[7] + f[9], 6.0, 1e-13));
  TEST_CHECK(gkyl_compare(f[4] - f[7], aniso, 1e-12));
  TEST_MSG("anisotropy %g, not %g", f[4] - f[7], aniso);
  TEST_CHECK(gkyl_compare(f[7], f[9], 1e-13));
  gkyl_moment_em_coupling_release(slvr);
  cell_release(&c);
}

// Collisions and friction keep the momentum and the energy; the velocity difference of the
// friction decays exponentially, whatever the time step.
static void
test_collision_friction(void)
{
  double mass[2] = {0.01, 1.0}, u[2] = {0.5, -0.1}, internal[2] = {1.5, 1.5};
  for (int is_friction = 0; is_friction < 2; ++is_friction) {
    struct cell c;
    cell_init(&c, 0.0);
    struct gkyl_moment_em_coupling_inp inp = {
      .grid = &c.grid,
      .nfluids = 2,
      .epsilon0 = 1.0,
      .mu0 = 1.0,
      .static_field = true,
    };
    for (int s = 0; s < 2; ++s) {
      inp.param[s] = (struct gkyl_moment_em_coupling_data){
        .type = GKYL_EQN_EULER,
        .charge = s == 0 ? -1.0 : 1.0,
        .mass = mass[s],
      };
      double en = internal[s] + 0.5 * mass[s] * u[s] * u[s];
      cell_set(c.fluid[s], 5, (double[]){mass[s], mass[s] * u[s], 0.0, 0.0, en});
    }
    if (is_friction) {
      inp.has_frictional_sources = true;
      inp.friction_Z = 1.0;
      inp.friction_T_elc = 0.1;
      inp.friction_Lambda_ee = exp(10.0);
    } else {
      inp.has_collision = true;
      inp.nu_base[0][1] = inp.nu_base[1][0] = 0.7;
    }
    gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
    double mom0 = 0.0, en0 = total_energy(&c, 1.0);
    for (int s = 0; s < 2; ++s) {
      mom0 += ((const double *)gkyl_array_cfetch(c.fluid[s], 0))[1];
    }
    // one step, and the same time in many
    double du[2];
    for (int k = 0; k < 2; ++k) {
      struct gkyl_array *start[2] = {gkyl_array_clone(c.fluid[0]), gkyl_array_clone(c.fluid[1])};
      int nstep = k == 0 ? 1 : 64;
      for (int n = 0; n < nstep; ++n) {
        advance(slvr, &c, 0.0, 0.8 / nstep, 0, 0);
      }
      const double *fe = gkyl_array_cfetch(c.fluid[0], 0), *fi = gkyl_array_cfetch(c.fluid[1], 0);
      du[k] = fe[1] / fe[0] - fi[1] / fi[0];
      // the field accelerates nothing (E = B = 0, static)
      TEST_CHECK(gkyl_compare(fe[1] + fi[1], mom0, 1e-13));
      TEST_CHECK(gkyl_compare(total_energy(&c, 1.0), en0, 1e-13));
      TEST_MSG("friction %d: energy %.16g, not %.16g", is_friction, total_energy(&c, 1.0), en0);
      TEST_CHECK(fabs(du[k]) < 0.6);
      for (int s = 0; s < 2; ++s) {
        gkyl_array_copy(c.fluid[s], start[s]);
        gkyl_array_release(start[s]);
      }
    }
    TEST_CHECK(gkyl_compare(du[0], du[1], is_friction ? 1e-12 : 1e-2));
    TEST_MSG(
      "friction %d: velocity difference %g in one step, %g in many", is_friction, du[0], du[1]
    );
    gkyl_moment_em_coupling_release(slvr);
    cell_release(&c);
  }
}

// Relativistic species: the energy of the fluids and the field is kept to round-off for any time
// step, and the pressure and density of the rest frame stay on the isentrope.
static void
test_sr_energy(void)
{
  struct gkyl_wv_eqn *sr = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = 4.0 / 3.0,
  });
  for (int k = 0; k < 4; ++k) {
    double dt = 1.0e-2 * pow(10.0, k);
    struct cell c;
    cell_init(&c, 0.0);
    struct gkyl_moment_em_coupling_inp inp = {
      .grid = &c.grid,
      .nfluids = 2,
      .epsilon0 = 1.0,
      .mu0 = 1.0,
    };
    double entropy[2];
    for (int s = 0; s < 2; ++s) {
      inp.param[s] = (struct gkyl_moment_em_coupling_data){
        .type = GKYL_EQN_SR_EULER,
        .charge = s == 0 ? -1.0 : 1.0,
        .mass = 1.0,
        .equation = sr,
      };
      double q[5], u[3] = {s == 0 ? 2.0 : -2.0, 0.3, 0.1};
      gkyl_wv_sr_euler_cons_vars(sr, 1.0, 0.5, u, q);
      cell_set(c.fluid[s], 5, q);
      entropy[s] = 0.5; // p / rho^gas_gamma
    }
    cell_set(c.em, 6, (double[]){0.5, -0.2, 0.1, 0.0, 3.0, 1.0});
    gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
    double en0 = total_energy(&c, 1.0);
    for (int n = 0; n < 100; ++n) {
      advance(slvr, &c, 0.0, dt, 0, 0);
    }
    TEST_CHECK(gkyl_compare(total_energy(&c, 1.0), en0, 1e-10));
    TEST_MSG("dt %g: energy %.16g, not %.16g", dt, total_energy(&c, 1.0), en0);
    for (int s = 0; s < 2; ++s) {
      double v[5];
      gkyl_wv_sr_euler_prim_vars(sr, gkyl_array_cfetch(c.fluid[s], 0), v);
      double en = v[0] * v[1] / pow(v[0], 4.0 / 3.0);
      TEST_CHECK(gkyl_compare(en, entropy[s], 1e-9));
      TEST_MSG("dt %g: entropy %g, not %g", dt, en, entropy[s]);
    }
    gkyl_moment_em_coupling_release(slvr);
    cell_release(&c);
  }
  gkyl_wv_eqn_release(sr);
}

// Rate of change of the state [S_i (2 species), D^i] of GR fluids and their field in the coordinates
// of the spacetime: dS_i/dt = alpha (q/m) D (E_i + eps_ijk v^j B^k) and
// dD^i/dt = -(alpha j^i - beta^i rho_q), every density with its factor sqrt(gamma).
static void
gr_rate(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_gr_metric_point *mp, const double *qbym,
  double q[2][5], const double *em, double dq[2][5], double *dem
)
{
  double inv[3][3];
  double sqrt_det = sqrt(gkyl_gr_metric_point_inv(mp, inv));
  memset(dem, 0, sizeof(double[3]));
  double E_cov[3] = {0.0};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      E_cov[i] += mp->metric[i][j] * em[j] / sqrt_det;
    }
  }
  for (int s = 0; s < 2; ++s) {
    double v[5];
    gkyl_wv_gr_euler_prim_vars(eqn, mp, q[s], v);
    const double *vel = &v[1];
    dq[s][0] = 0.0;
    dq[s][4] = 0.0;
    for (int i = 0; i < 3; ++i) {
      int j = (i + 1) % 3, k = (i + 2) % 3;
      // eps_ijk v^j B^k = sqrt(gamma) [ijk] v^j B^k, with B^k = em[3 + k] / sqrt(gamma)
      double lorentz = E_cov[i] + vel[j] * em[3 + k] - vel[k] * em[3 + j];
      dq[s][1 + i] = mp->lapse * qbym[s] * q[s][0] * lorentz;
      dq[s][4] += mp->lapse * qbym[s] * q[s][0] * vel[i] * E_cov[i];
      dem[i] -= qbym[s] * q[s][0] * (mp->lapse * vel[i] - mp->shift[i]);
    }
  }
}

// Half a step of the convection of the field with the bulk flow of the fluids, vel, in a cell where
// the divergence of the field is their charge density and that of a background, rho_bg.
static void
convect_cell(
  const double *qbym, double rho_bg, const struct cell *c, const struct gkyl_array *vel,
  double dt_half
)
{
  double rho_q = rho_bg;
  for (int s = 0; s < 2; ++s) {
    rho_q += qbym[s] * ((const double *)gkyl_array_cfetch(c->fluid[s], 0))[0];
  }
  const double *w = gkyl_array_cfetch(vel, 0);
  double *em = gkyl_array_fetch(c->em, 0);
  for (int i = 0; i < 3; ++i) {
    em[i] -= dt_half * rho_q * w[i];
  }
}

// The coupling of GR fluids in a cell of a spacetime, with the convection of the field: against the
// equations in the coordinates of the spacetime integrated with small steps, second order in dt.
static void
test_gr_coupling(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_blackhole_new(false, 1.0, 0.8, 0.0, 0.0, 0.0);
  struct gkyl_wv_eqn *gr = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = 4.0 / 3.0,
  });
  double qbym[2] = {-1.5, 1.0}, xc = 3.0, t_end = 0.4;
  double rho_bg = 0.7; // background charge, times sqrt(gamma): without current
  struct gkyl_gr_metric_point mp;
  spacetime->metric_point_func(spacetime, 0.0, xc, 0.0, 0.0, &mp);
  // the shift and the off-diagonal metric are there
  TEST_CHECK(fabs(mp.shift[0]) > 0.1 && fabs(mp.shift[1]) > 0.01 && fabs(mp.metric[0][1]) > 0.01);

  double q0[2][5], em0[8] = {0.4, -0.3, 0.2, 0.5, 0.7, -0.6, 0.0, 0.0};
  gkyl_wv_gr_euler_cons_vars(gr, &mp, 0.8, 0.3, (double[]){-0.2, 0.3, 0.1}, q0[0]);
  gkyl_wv_gr_euler_cons_vars(gr, &mp, 1.2, 0.4, (double[]){0.1, -0.2, 0.2}, q0[1]);

  // reference: classical fourth-order Runge-Kutta
  double q[2][5], em[8];
  memcpy(q, q0, sizeof(q));
  memcpy(em, em0, sizeof(em));
  int nref = 2000;
  double h = t_end / nref;
  for (int n = 0; n < nref; ++n) {
    double kq[4][2][5], ke[4][3], qs[2][5], es[8];
    memcpy(es, em, sizeof(es));
    for (int st = 0; st < 4; ++st) {
      double a = st == 0 ? 0.0 : (st == 3 ? h : 0.5 * h);
      for (int s = 0; s < 2; ++s) {
        for (int m = 0; m < 5; ++m) {
          qs[s][m] = q[s][m] + (st > 0 ? a * kq[st - 1][s][m] : 0.0);
        }
      }
      for (int i = 0; i < 3; ++i) {
        es[i] = em[i] + (st > 0 ? a * ke[st - 1][i] : 0.0);
      }
      gr_rate(gr, &mp, qbym, qs, es, kq[st], ke[st]);
    }
    for (int s = 0; s < 2; ++s) {
      for (int m = 0; m < 5; ++m) {
        q[s][m] += h / 6.0 * (kq[0][s][m] + 2.0 * kq[1][s][m] + 2.0 * kq[2][s][m] + kq[3][s][m]);
      }
    }
    for (int i = 0; i < 3; ++i) {
      em[i] += h / 6.0 * (ke[0][i] + 2.0 * ke[1][i] + 2.0 * ke[2][i] + ke[3][i]);
    }
  }

  double err[3];
  for (int k = 0; k < 3; ++k) {
    struct cell c;
    cell_init(&c, xc);
    gkyl_gr_fluid_em_source *src =
      gkyl_gr_fluid_em_source_inew(&(struct gkyl_gr_fluid_em_source_inp){
        .grid = &c.grid,
        .range = &c.range,
        .range_ext = &c.range,
        .num_species = 2,
        .equation = {gr, gr},
        .qbym = {qbym[0], qbym[1]},
        .spacetime = spacetime,
      });
    cell_set(c.fluid[0], 5, q0[0]);
    cell_set(c.fluid[1], 5, q0[1]);
    cell_set(c.em, 8, em0);
    int nstep = 10 << k;
    struct gkyl_array *vel = cell_array(3), *background = cell_array(1);
    gkyl_array_clear(background, rho_bg);
    for (int n = 0; n < nstep; ++n) {
      gkyl_gr_fluid_em_source_bulk_velocity(src, c.fluid, vel);
      convect_cell(qbym, rho_bg, &c, vel, 0.5 * t_end / nstep);
      gkyl_gr_fluid_em_source_advance(src, t_end / nstep, c.fluid, c.em, background);
      convect_cell(qbym, rho_bg, &c, vel, 0.5 * t_end / nstep);
    }
    gkyl_array_release(vel);
    gkyl_array_release(background);
    err[k] = 0.0;
    for (int s = 0; s < 2; ++s) {
      const double *f = gkyl_array_cfetch(c.fluid[s], 0);
      TEST_CHECK(f[0] == q0[s][0]);
      for (int m = 1; m < 5; ++m) {
        err[k] = fmax(err[k], fabs(f[m] - q[s][m]));
      }
    }
    const double *e = gkyl_array_cfetch(c.em, 0);
    for (int i = 0; i < 3; ++i) {
      err[k] = fmax(err[k], fabs(e[i] - em[i]));
      TEST_CHECK(e[3 + i] == em0[3 + i]);
    }
    gkyl_gr_fluid_em_source_release(src);
    cell_release(&c);
  }
  TEST_CHECK(err[0] < 1e-2);
  TEST_CHECK(fabs(log2(err[0] / err[1]) - 2.0) < 0.1 && fabs(log2(err[1] / err[2]) - 2.0) < 0.05);
  TEST_MSG("errors %g %g %g", err[0], err[1], err[2]);

  gkyl_wv_eqn_release(gr);
  gkyl_gr_spacetime_release(spacetime);
}

// In flat space the coupling of GR fluids is that of SR fluids.
static void
test_gr_flat(void)
{
  struct gkyl_gr_spacetime *spacetime = gkyl_gr_minkowski_new(false);
  struct gkyl_wv_eqn *sr = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = 5.0 / 3.0,
  });
  struct gkyl_wv_eqn *gr = gkyl_wv_gr_euler_inew(&(struct gkyl_wv_gr_euler_inp){
    .eos = WV_SR_EULER_EOS_IDEAL,
    .gas_gamma = 5.0 / 3.0,
  });
  struct cell a, b;
  cell_init(&a, 0.0);
  cell_init(&b, 0.0);
  double dt = 2.0, em0[8] = {0.4, -0.3, 0.2, 0.5, 0.7, -0.6, 0.1, 0.2};
  struct gkyl_moment_em_coupling_inp inp = {
    .grid = &a.grid,
    .nfluids = 2,
    .epsilon0 = 1.0,
    .mu0 = 1.0,
  };
  for (int s = 0; s < 2; ++s) {
    inp.param[s] = (struct gkyl_moment_em_coupling_data){
      .type = GKYL_EQN_SR_EULER,
      .charge = s == 0 ? -1.0 : 1.0,
      .mass = 1.0 + s,
      .equation = sr,
    };
    double q[5];
    gkyl_wv_sr_euler_cons_vars(sr, 1.0 + s, 0.5, (double[]){0.4, -1.0 * s, 0.1}, q);
    cell_set(a.fluid[s], 5, q);
    cell_set(b.fluid[s], 5, q);
  }
  cell_set(a.em, 8, em0);
  cell_set(b.em, 8, em0);
  gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
  gkyl_gr_fluid_em_source *src = gkyl_gr_fluid_em_source_inew(&(struct gkyl_gr_fluid_em_source_inp){
    .grid = &b.grid,
    .range = &b.range,
    .range_ext = &b.range,
    .num_species = 2,
    .equation = {gr, gr},
    .qbym = {-1.0, 0.5},
    .spacetime = spacetime,
  });
  struct gkyl_array *vel_a = cell_array(3), *vel_b = cell_array(3), *background = cell_array(1);
  gkyl_array_clear(background, 0.35);
  gkyl_moment_em_coupling_bulk_velocity(slvr, &a.range, a.fluid, vel_a);
  gkyl_gr_fluid_em_source_bulk_velocity(src, b.fluid, vel_b);
  for (int i = 0; i < 3; ++i) {
    const double *wa = gkyl_array_cfetch(vel_a, 0), *wb = gkyl_array_cfetch(vel_b, 0);
    TEST_CHECK(gkyl_compare(wa[i], wb[i], 1e-14));
  }
  gkyl_array_release(vel_a);
  gkyl_array_release(vel_b);
  advance(slvr, &a, 0.0, dt, background, GKYL_MOMENT_STEP_FIRST_HALF);
  gkyl_gr_fluid_em_source_advance(src, dt, b.fluid, b.em, background);
  gkyl_array_release(background);
  for (int s = 0; s < 2; ++s) {
    const double *fa = gkyl_array_cfetch(a.fluid[s], 0), *fb = gkyl_array_cfetch(b.fluid[s], 0);
    for (int m = 0; m < 5; ++m) {
      TEST_CHECK(gkyl_compare(fa[m], fb[m], 1e-14));
    }
  }
  const double *ea = gkyl_array_cfetch(a.em, 0), *eb = gkyl_array_cfetch(b.em, 0);
  for (int m = 0; m < 8; ++m) {
    TEST_CHECK(gkyl_compare(ea[m], eb[m], 1e-14));
  }
  gkyl_moment_em_coupling_release(slvr);
  gkyl_gr_fluid_em_source_release(src);
  gkyl_wv_eqn_release(sr);
  gkyl_wv_eqn_release(gr);
  gkyl_gr_spacetime_release(spacetime);
  cell_release(&a);
  cell_release(&b);
}

TEST_LIST = {
  {"energy", test_energy},
  {"transport_rhs", test_transport_rhs},
  {"neutral_with_charged", test_neutral_with_charged},
  {"ten_moment", test_ten_moment},
  {"collision_friction", test_collision_friction},
  {"sr_energy", test_sr_energy},
  {"gr_coupling", test_gr_coupling},
  {"gr_flat", test_gr_flat},
  {NULL, NULL}
};
