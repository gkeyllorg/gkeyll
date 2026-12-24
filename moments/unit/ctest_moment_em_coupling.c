// Tests of the sources of the multi-fluid equations: the implicit solve of the fluids with the
// electric field for Newtonian and relativistic species (gkyl_moment_em_coupling), the collisions
// in that solve, and the coupling of general relativistic fluids with their field in the
// frame of the Eulerian observer (gkyl_gr_fluid_em_source).

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_fluid_em_coupling_coll_node.h>
#include <gkyl_fluid_em_coupling_node.h>
#include <gkyl_gr_blackhole.h>
#include <gkyl_gr_fluid_em_source.h>
#include <gkyl_gr_minkowski.h>
#include <gkyl_moment_em_coupling.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_euler.h>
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
    slvr, t, dt, &c->range, c->fluid, accel, p_rhs, c->em, c->current, c->ext_em, nT, background, 0,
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

// Collisions keep the momentum and the energy, and the velocity difference decays at a step of
// nu dt > 1 as in many small steps.
static void
test_collision(void)
{
  double mass[2] = {0.01, 1.0}, u[2] = {0.5, -0.1}, internal[2] = {1.5, 1.5};
  struct cell c;
  cell_init(&c, 0.0);
  struct gkyl_moment_em_coupling_inp inp = {
    .grid = &c.grid,
    .nfluids = 2,
    .epsilon0 = 1.0,
    .mu0 = 1.0,
    .static_field = true,
    .has_collision = true,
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
  inp.nu_base[0][1] = inp.nu_base[1][0] = 0.7;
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
    TEST_MSG("energy %.16g, not %.16g", total_energy(&c, 1.0), en0);
    TEST_CHECK(fabs(du[k]) < 0.6);
    for (int s = 0; s < 2; ++s) {
      gkyl_array_copy(c.fluid[s], start[s]);
      gkyl_array_release(start[s]);
    }
  }
  TEST_CHECK(gkyl_compare(du[0], du[1], 1e-2));
  TEST_MSG("velocity difference %g in one step, %g in many", du[0], du[1]);
  gkyl_moment_em_coupling_release(slvr);
  cell_release(&c);
}

// Collisions of neutral Euler fluids at rest with unequal gas_gamma (the heat capacities of their
// equations of state): equal temperatures p/n stay equal to round-off over steps of any length
// (the review's pair, gas_gamma 5/3 and 1.4 at T = 1e-3, went to 1.288e-3 and 0.827e-3 by t = 1
// with the heat capacity 3/2 for both), and unequal ones relax to the temperature that keeps the
// energy, sum_s c_s n_s T_s / sum_s c_s n_s with c_s = 1/(gas_gamma_s - 1), keeping it to round-off.
static void
test_collision_gas_gamma(void)
{
  const double gammas[3][2] = {{5.0 / 3.0, 1.4}, {1.4, 5.0 / 3.0}, {2.0, 3.0}};
  const double masses[2][2] = {{1.0, 1.0}, {0.01, 1.0}}, dens[2] = {1.0, 0.5};
  double err_eq = 0.0, err_relax = 0.0, err_energy = 0.0;
  for (int g = 0; g < 3; ++g) {
    for (int m = 0; m < 2; ++m) {
      for (int equal = 0; equal < 2; ++equal) {
        struct gkyl_wv_eqn *eqn[2];
        struct cell c;
        cell_init(&c, 0.0);
        struct gkyl_moment_em_coupling_inp inp = {
          .grid = &c.grid,
          .nfluids = 2,
          .epsilon0 = 1.0,
          .mu0 = 1.0,
          .static_field = true,
          .has_collision = true,
        };
        double T0[2] = {1.0e-3, equal ? 1.0e-3 : 4.0e-3}, cap = 0.0, capT = 0.0;
        for (int s = 0; s < 2; ++s) {
          eqn[s] = gkyl_wv_euler_new(gammas[g][s], false);
          inp.param[s] = (struct gkyl_moment_em_coupling_data){
            .type = GKYL_EQN_EULER,
            .mass = masses[m][s],
            .equation = eqn[s],
          };
          double cv = 1.0 / (gammas[g][s] - 1.0);
          cell_set(
            c.fluid[s], 5, (double[]){masses[m][s] * dens[s], 0.0, 0.0, 0.0, cv * dens[s] * T0[s]}
          );
          cap += cv * dens[s];
          capT += cv * dens[s] * T0[s];
        }
        inp.nu_base[0][1] = inp.nu_base[1][0] = 1.0;
        gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
        double en0 = total_energy(&c, 1.0);
        // ten steps of 0.1 (t = 1), then five stiff ones of 1e8
        for (int n = 0; n < 15; ++n) {
          advance(slvr, &c, 0.0, n < 10 ? 0.1 : 1.0e8, 0, GKYL_MOMENT_STEP_WHOLE);
          for (int s = 0; s < 2; ++s) {
            const double *f = gkyl_array_cfetch(c.fluid[s], 0);
            double T = (gammas[g][s] - 1.0) * f[4] / dens[s];
            if (equal) {
              err_eq = fmax(err_eq, fabs(T - T0[0]) / T0[0]);
            } else if (n == 14) {
              err_relax = fmax(err_relax, fabs(T - capT / cap) / (capT / cap));
            }
          }
          err_energy = fmax(err_energy, fabs(total_energy(&c, 1.0) - en0) / en0);
        }
        gkyl_moment_em_coupling_release(slvr);
        for (int s = 0; s < 2; ++s) {
          gkyl_wv_eqn_release(eqn[s]);
        }
        cell_release(&c);
      }
    }
  }
  TEST_CHECK(err_eq < 1.0e-14);
  TEST_MSG("equal temperatures off by %.3e", err_eq);
  TEST_CHECK(err_relax < 1.0e-12);
  TEST_MSG("relaxed temperatures off the equilibrium by %.3e", err_relax);
  TEST_CHECK(err_energy < 1.0e-13);
  TEST_MSG("energy off by %.3e", err_energy);
}

// A random number in [lo, hi), and 10 to its power.
static double
random_in(double lo, double hi)
{
  return lo + (hi - lo) * (rand() / (RAND_MAX + 1.0));
}

static double
random_exp(double lo, double hi)
{
  return pow(10.0, random_in(lo, hi));
}

// The solve at a point with collisions, for random fluids, fields, collision frequencies and forces
// of the transport step: without collisions it is the solve without them, and with them it keeps the
// total energy and the momentum the forces leave, and every internal energy stays positive.
static void
test_collision_node_solve(void)
{
  srand(3);
  const double *fric[GKYL_MAX_SPECIES] = {0};
  double err_free = 0.0, err_energy = 0.0, err_mom = 0.0;
  int num_negative = 0;
  for (int it = 0; it < 20000; ++it) {
    int ns = 1 + rand() % 4;
    double dt = random_exp(-2.0, 2.0), u_scale = random_exp(-3.0, 0.0), E_scale = random_exp(-3, 0);
    double B_scale = it % 9 == 0 ? 0.0 : random_exp(-1.0, 3.0);
    double mass[4], qbym[4], rho[4], accel[12] = {0.0}, mom0[12], force[12], eint0[4];
    double K[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {{0.0}}, no_K[4][GKYL_MAX_SPECIES] = {{0.0}};
    double E0[3], B[3], ext_E[3], current[3], energy0 = 0.0;
    for (int d = 0; d < 3; ++d) {
      E0[d] = E_scale * random_in(-1.0, 1.0);
      B[d] = B_scale * random_in(-1.0, 1.0);
      ext_E[d] = E_scale * random_in(-1.0, 1.0);
      current[d] = E_scale * random_in(-1.0, 1.0);
      energy0 += 0.5 * E0[d] * E0[d];
    }
    for (int s = 0; s < ns; ++s) {
      mass[s] = random_exp(0.0, 3.5);
      double dens = random_exp(-2.0, 2.0);
      rho[s] = mass[s] * dens;
      qbym[s] = (rand() % 4 - 1) / mass[s];
      eint0[s] = 1.5 * dens * random_exp(-4.0, 0.0);
      energy0 += eint0[s];
      for (int d = 0; d < 3; ++d) {
        mom0[3 * s + d] = rho[s] * u_scale * random_in(-1.0, 1.0);
        force[3 * s + d] = rho[s] * u_scale * random_in(-1.0, 1.0) / dt;
        energy0 += 0.5 * mom0[3 * s + d] * mom0[3 * s + d] / rho[s];
      }
      for (int r = 0; r < s; ++r) {
        K[s][r] = K[r][s] = rand() % 5 == 0 ? 0.0 : random_exp(-3.0, 4.0) / dt;
      }
    }

    double mom[12], mom_ref[12], eint[4], E[3], E_ref[3], avg[4][5], share[4][4];
    memcpy(mom, mom0, sizeof(mom));
    memcpy(mom_ref, mom0, sizeof(mom));
    memcpy(eint, eint0, sizeof(eint));
    memcpy(E, E0, sizeof(E));
    memcpy(E_ref, E0, sizeof(E));
    fluid_em_coupling_node_solve(
      ns, qbym, 1.0, false, dt, 1.0, 1.0, 0.5, rho, accel, ext_E, B, current, mom_ref, E_ref
    );
    fluid_em_coupling_coll_node_solve(
      ns, mass, NULL, qbym, 1.0, false, dt, dt, 1.0, 1.0, 0.5, rho, accel, fric,
      (const double(*)[GKYL_MAX_SPECIES])no_K, force, ext_E, B, current, mom, eint, E, avg, share
    );
    double norm = 0.0, diff = 0.0;
    for (int d = 0; d < 3; ++d) {
      norm += E_ref[d] * E_ref[d];
      diff += (E[d] - E_ref[d]) * (E[d] - E_ref[d]);
    }
    for (int m = 0; m < 3 * ns; ++m) {
      norm += mom_ref[m] * mom_ref[m] / rho[m / 3];
      diff += (mom[m] - mom_ref[m]) * (mom[m] - mom_ref[m]) / rho[m / 3];
    }
    err_free = fmax(err_free, sqrt(diff / norm));

    memcpy(mom, mom0, sizeof(mom));
    memcpy(eint, eint0, sizeof(eint));
    memcpy(E, E0, sizeof(E));
    fluid_em_coupling_coll_node_solve(
      ns, mass, NULL, qbym, 1.0, false, dt, dt, 1.0, 1.0, 0.5, rho, accel, fric,
      (const double(*)[GKYL_MAX_SPECIES])K, force, ext_E, B, current, mom, eint, E, avg, share
    );
    // the energy, and the work of the shared force and of the external field and current
    double energy = 0.0, work = 0.0, mag = energy0;
    for (int d = 0; d < 3; ++d) {
      double work_J = -dt * current[d] * 0.5 * (E[d] + E0[d]);
      energy += 0.5 * E[d] * E[d];
      work += work_J;
      mag += fabs(work_J);
    }
    for (int s = 0; s < ns; ++s) {
      num_negative += !(eint[s] > 0.0);
      energy += eint[s];
      work += dt * share[s][3];
      mag += fabs(dt * share[s][3]);
      for (int d = 0; d < 3; ++d) {
        double work_E = dt * qbym[s] * rho[s] * ext_E[d] * avg[s][d];
        energy += 0.5 * mom[3 * s + d] * mom[3 * s + d] / rho[s];
        work += work_E;
        mag += fabs(work_E);
      }
    }
    err_energy = fmax(err_energy, fabs(energy - energy0 - work) / mag);
    for (int d = 0; d < 3; ++d) {
      int d1 = (d + 1) % 3, d2 = (d + 2) % 3;
      double res = 0.0, res_mag = 0.0;
      for (int s = 0; s < ns; ++s) {
        double term[] = {
          mom[3 * s + d],
          -mom0[3 * s + d],
          -dt * share[s][d],
          -dt * qbym[s] * rho[s] * (0.5 * (E[d] + E0[d]) + ext_E[d]),
          -dt * qbym[s] * rho[s] * avg[s][d1] * B[d2],
          dt * qbym[s] * rho[s] * avg[s][d2] * B[d1]
        };
        for (int k = 0; k < 6; ++k) {
          res += term[k];
          res_mag += fabs(term[k]);
        }
      }
      err_mom = fmax(err_mom, fabs(res) / res_mag);
    }
  }
  TEST_CHECK(err_free < 1e-11);
  TEST_MSG("difference from the solve without collisions %g", err_free);
  TEST_CHECK(err_energy < 1e-10);
  TEST_MSG("error of the total energy %g", err_energy);
  TEST_CHECK(err_mom < 1e-10);
  TEST_MSG("error of the total momentum %g", err_mom);
  TEST_CHECK(num_negative == 0);
  TEST_MSG("%d negative internal energies", num_negative);
}

// Heat capacities of the species (gas_gamma other than 5/3): the solve takes the temperature of the
// equation of state, e = c n T, for neutral species at rest with collisions among them (the solve
// with masses), with static partners only (the step without masses) and with both, for c of 1/2,
// 3/2 and 5/2 in any combination and steps of 1e-3 to 1e3 times the rates:
//  - equal temperatures (of the species and the static partners) are kept to round-off;
//  - from unequal ones a stiff step leaves one temperature, which keeps the energy of a closed
//    plasma, T = sum_s c_s n_s T_s / sum_s c_s n_s, or is that of the static partners;
//  - the total energy of a closed plasma is kept to round-off, and e_th is (3/2) n T_th.
static void
test_collision_heat_capacity(void)
{
  srand(17);
  const double cvs[3] = {0.5, 1.5, 2.5};
  double err_eq = 0.0, err_relax = 0.0, err_energy = 0.0, err_eth = 0.0;
  int num_negative = 0;
  for (int it = 0; it < 3000; ++it) {
    const int kind = it % 3; // 0: among the species, 1: static partners only, 2: both
    const int ns = kind == 1 ? 1 + rand() % 3 : 2 + rand() % 3;
    const bool stiff = it % 2 == 1, equal = it % 4 < 2;
    double mass[4], cv[4], rho[4], dens[4], qbym[4] = {0.0}, accel[12] = {0.0}, force[12] = {0.0};
    double K[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {{0.0}}, T0[4], eint0[4], mom[12] = {0.0};
    double fric[4][FLUID_EM_COUPLING_COLL_NUM_STATIC] = {{0.0}};
    const double *frics[GKYL_MAX_SPECIES] = {0};
    const double T_st = random_exp(-2.0, 0.0), m_st = random_exp(0.0, 2.0);
    // rate: the largest rate of the friction; rate_T: a lower bound of the rates of the
    // temperatures, those of the pairs 3 K/(m_s + m_r) over the largest heat capacity c n (the
    // smallest nonzero eigenvalue of the exchange of all pairs is at least the smallest of these)
    // and those of the static partners lam (3/2)/c
    double rate = 0.0, rate_T = DBL_MAX, w_min = DBL_MAX, cap_max = 0.0;
    for (int s = 0; s < ns; ++s) {
      mass[s] = random_exp(0.0, 2.0);
      dens[s] = random_exp(-1.0, 1.0);
      rho[s] = mass[s] * dens[s];
      cv[s] = cvs[rand() % 3];
      T0[s] = equal ? T_st : random_exp(-2.0, 0.0);
      eint0[s] = cv[s] * dens[s] * T0[s];
      cap_max = fmax(cap_max, cv[s] * dens[s]);
      for (int r = 0; r < s && kind != 1; ++r) {
        K[s][r] = K[r][s] = random_exp(-1.0, 1.0);
        rate = fmax(rate, K[s][r] / fmin(rho[s], rho[r]));
        w_min = fmin(w_min, 3.0 * K[s][r] / (mass[s] + mass[r]));
      }
      if (kind != 0) {
        // one static partner at rest at T_st:
        // [nu, V (3), lam, C, W_0, u_c (3), sum_n W_n |u_n - u_c|^2]
        const double Kn = random_exp(-1.0, 1.0);
        fric[s][0] = Kn / rho[s];
        fric[s][4] = 2.0 * Kn / ((mass[s] + m_st) * dens[s]);
        fric[s][5] = 3.0 * Kn * T_st / (mass[s] + m_st);
        fric[s][6] = Kn * m_st / (mass[s] + m_st);
        frics[s] = fric[s];
        rate = fmax(rate, fmax(fric[s][0], fric[s][4]));
        rate_T = fmin(rate_T, 1.5 * fric[s][4] / cv[s]);
      }
    }
    if (kind == 0) {
      rate_T = w_min / cap_max;
    }
    // a stiff step leaves 0.5/x of the distance to the equilibrium of a mode of x = rate dt
    // (fluid_em_coupling_coll_theta)
    const double dt = stiff ? 1.0e9 / rate_T : random_exp(-3.0, 0.0) / rate;
    double E[3] = {0.0}, B[3] = {0.0}, zero[3] = {0.0}, eint[4], avg[4][5], rep, wsh;
    double proj[4][GKYL_MAX_SPECIES];
    memcpy(eint, eint0, sizeof(eint));
    fluid_em_coupling_coll_node_split_step(
      ns, kind == 1 ? NULL : mass, cv, qbym, 1.0, true, dt, dt, false, 0.0, NULL, rho, accel, frics,
      (const double(*)[GKYL_MAX_SPECIES])K, force, NULL, zero, B, zero, mom, eint, E, avg, proj,
      &rep, &wsh
    );
    double e0 = 0.0, e1 = 0.0, cap = 0.0, capT = 0.0, T[4];
    for (int s = 0; s < ns; ++s) {
      num_negative += !(eint[s] > 0.0);
      T[s] = eint[s] / (cv[s] * dens[s]);
      e0 += eint0[s];
      e1 += eint[s];
      cap += cv[s] * dens[s];
      capT += cv[s] * dens[s] * T0[s];
      // e_th: (3/2) n T_th, T_th between the old and the new temperature
      double T_th = avg[s][4] / (1.5 * dens[s]);
      double lo = fmin(T0[s], T[s]), hi = fmax(T0[s], T[s]);
      err_eth = fmax(err_eth, fmax(lo - T_th, T_th - hi) / hi);
    }
    if (kind == 0) {
      err_energy = fmax(err_energy, fabs(e1 - e0) / e0);
    }
    for (int s = 0; s < ns; ++s) {
      if (equal) {
        err_eq = fmax(err_eq, fabs(T[s] - T_st) / T_st);
      } else if (stiff) {
        const double T_eq = kind == 0 ? capT / cap : T_st;
        err_relax = fmax(err_relax, fabs(T[s] - T_eq) / T_eq);
      }
    }
  }
  TEST_CHECK(err_eq < 1.0e-13);
  TEST_MSG("equal temperatures off by %.3e", err_eq);
  TEST_CHECK(err_relax < 1.0e-7);
  TEST_MSG("temperatures of a stiff step off the equilibrium by %.3e", err_relax);
  TEST_CHECK(err_energy < 1.0e-13);
  TEST_MSG("energy of a closed plasma off by %.3e", err_energy);
  TEST_CHECK(err_eth < 1.0e-12);
  TEST_MSG("T_th of e_th outside the old and new temperatures by %.3e", err_eth);
  TEST_CHECK(num_negative == 0);
  TEST_MSG("%d negative internal energies", num_negative);
}

// The source step of the staggered split at a point (fluid_em_coupling_coll_node_split_step) from a
// transport step dt_old to the next dt_new, for random fluids, fields, pairs and static partners of
// any stiffness, with or without masses:
//  - the start, dt_old = 0, is the step that kicks the momenta by dt/2 (F - P), dt = dt_new/2, takes
//    the solve of the run (with P in it), kicks them again and gives back dt (F - P);
//  - for dt_old = dt_new and the share P_old = P the transport step took back, it is the solve of
//    the share alone (fluid_em_coupling_coll_node_solve);
//  - the projector of the share it returns gives P = proj F, the share of the solve with the
//    weights of dt_share = max(dt_new, dt) (with static partners only, min(1, nu_s dt_share)^2 F_s
//    for a species with an energy, 0 for one without);
//  - a forced equilibrium X* (the Lorentz force, the friction and F in balance, and the plasma current
//    with the applied one), offset by the transport step before, X* + (dt_old/2)(F - P_old), goes to
//    X* - (dt_new/2)(F - P), E unchanged, and the work of the kicks is the change of the energy of the
//    offsets; the output step (is_sync) takes X* + (h/2)(F - P_old) to X* - (h/2)(F - P_old) and
//    writes no projector;
//  - the change D of the share over the stages of the transport step before is the applied force
//    Delta = D (dt_old + dt_new)/(4 dt_old) in the solve, and the work of the share (wshare) is that
//    of the impulse (dt_old/2) P_old + dt Delta + (dt_new/2) P at the flows of the solve;
//  - every internal energy stays positive.
static void
test_collision_node_split_step(void)
{
  srand(11);
  double err_start = 0.0, err_const = 0.0, err_eq = 0.0, err_rep = 0.0, err_sync = 0.0;
  double err_proj = 0.0, err_delta = 0.0, err_wshare = 0.0;
  int num_negative = 0, num_stiff = 0, num_eq = 0, num_massless = 0, num_delta = 0;
  for (int it = 0; it < 30000; ++it) {
    bool is_stiff = it % 2 == 1, is_eq = it % 3 != 1, has_mass = it % 5 != 0;
    int kind = it % 4; // 0: start, 1: the same steps, 2 and 3: steps of any ratio
    int ns = 1 + rand() % 4;
    double dt_new = random_exp(-2.0, 1.0);
    double dt_old = kind == 0 ? 0.0 : (kind == 1 ? dt_new : dt_new * random_exp(-1.3, 1.3));
    double dt = 0.5 * (dt_old + dt_new), dt_share = fmax(dt_new, dt);
    double u_scale = random_exp(-3.0, 0.0), E_scale = random_exp(-3, 0);
    double B_scale = it % 7 == 0 ? 0.0 : random_exp(-1.0, 2.0);
    double mass[4], qbym[4], rho[4], dens[4], accel[12] = {0.0}, mom0[12], force[12], eint0[4];
    double K[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {{0.0}};
    double fric_s[4][FLUID_EM_COUPLING_COLL_NUM_STATIC] = {{0.0}};
    const double *fric[GKYL_MAX_SPECIES] = {0};
    double E0[3], B[3], ext_E[3], current[3];
    for (int d = 0; d < 3; ++d) {
      E0[d] = E_scale * random_in(-1.0, 1.0);
      B[d] = B_scale * random_in(-1.0, 1.0);
      ext_E[d] = E_scale * random_in(-1.0, 1.0);
      current[d] = E_scale * random_in(-1.0, 1.0);
    }
    for (int s = 0; s < ns; ++s) {
      mass[s] = random_exp(0.0, 2.0);
      dens[s] = random_exp(-1.0, 1.0);
      rho[s] = mass[s] * dens[s];
      qbym[s] = (rand() % 4 - 1) / mass[s];
      eint0[s] = 1.5 * dens[s] * random_exp(-1.0, 0.5);
      for (int d = 0; d < 3; ++d) {
        mom0[3 * s + d] = rho[s] * u_scale * random_in(-1.0, 1.0);
        force[3 * s + d] = rho[s] * u_scale * random_in(-1.0, 1.0) / dt_new;
      }
    }
    // pairs (with masses) and static partners at rates dt_new below 0.9 / (ns + 1) (or any, stiff)
    double lim = is_stiff ? 30.0 : 0.9 / (ns + 1);
    for (int s = 0; s < ns; ++s) {
      for (int r = 0; r < s && has_mass; ++r) {
        if (rand() % 4 == 0) {
          continue;
        }
        double kmax = lim / (dt_new * (1.0 / rho[s] + 1.0 / rho[r]));
        K[s][r] = K[r][s] = kmax * random_in(0.05, 1.0);
      }
      if (rand() % 2 == 0) {
        double *fr = fric_s[s];
        double nu = lim / dt_new * random_in(0.05, 1.0);
        fr[0] = nu;
        for (int d = 0; d < 3; ++d) {
          fr[7 + d] = u_scale * random_in(-1.0, 1.0);
          fr[1 + d] = rho[s] * nu * fr[7 + d];
        }
        fr[4] = lim / dt_new * random_in(0.05, 1.0);
        fr[5] = fr[4] * eint0[s] * random_in(0.5, 1.5);
        fr[6] = rho[s] * nu * random_in(0.1, 1.0);
        fr[10] = 0.0;
        fric[s] = fr;
      }
    }
    bool has_fric = false, has_energy[4];
    for (int s = 0; s < ns; ++s) {
      has_fric = has_fric || fric[s];
      has_energy[s] = has_mass || rand() % 4 != 0;
    }
    if (is_eq) {
      // the force and the applied current of a forced equilibrium at the flows of X0
      for (int d = 0; d < 3; ++d) {
        current[d] = 0.0;
      }
      for (int s = 0; s < ns; ++s) {
        const double *u = &mom0[3 * s];
        for (int c = 0; c < 3; ++c) {
          const int d = (c + 1) % 3, f = (c + 2) % 3;
          double lorentz = qbym[s] * (rho[s] * (E0[c] + ext_E[c]) + u[d] * B[f] - u[f] * B[d]);
          double fr = fric[s] ? fric[s][1 + c] - fric[s][0] * u[c] : 0.0;
          for (int r = 0; r < ns; ++r) {
            fr += K[s][r] * (mom0[3 * r + c] / rho[r] - u[c] / rho[s]);
          }
          force[3 * s + c] = -(lorentz + fr);
          current[c] -= qbym[s] * u[c];
        }
      }
    }
    // the shares of the steps (those of the motions; with static partners only, each species
    // against them)
    const double *mass_arg = has_mass ? mass : 0;
    double shared_old[3 * GKYL_MAX_SPECIES] = {0.0}, shared_new[3 * GKYL_MAX_SPECIES] = {0.0};
    if (has_mass) {
      struct fluid_em_coupling_coll_motions mot;
      fluid_em_coupling_coll_motions_new(ns, rho, fric, (const double(*)[GKYL_MAX_SPECIES])K, &mot);
      fluid_em_coupling_coll_share(ns, dt_old, rho, &mot, force, shared_old);
      fluid_em_coupling_coll_share(ns, dt_share, rho, &mot, force, shared_new);
      for (int k = 0; k < mot.num; ++k) {
        num_stiff += dt * mot.rate[k] > 1.0;
      }
    } else {
      for (int s = 0; s < ns; ++s) {
        bool can_share = fric[s] && has_energy[s];
        double x_old = can_share ? fmin(1.0, fric[s][0] * dt_old) : 0.0;
        double x_new = can_share ? fmin(1.0, fric[s][0] * dt_share) : 0.0;
        for (int c = 0; c < 3; ++c) {
          shared_old[3 * s + c] = x_old * x_old * force[3 * s + c];
          shared_new[3 * s + c] = x_new * x_new * force[3 * s + c];
        }
      }
    }
    double share_old[4][FLUID_EM_COUPLING_COLL_NUM_SPLIT] = {{0.0}};
    for (int s = 0; s < ns; ++s) {
      for (int c = 0; c < 3; ++c) {
        share_old[s][c] = shared_old[3 * s + c];
      }
      share_old[s][3] = random_in(-1.0, 1.0);
    }
    // the state of the step: X0, offset by the transport step before in a forced equilibrium
    double mom_in[12];
    for (int m = 0; m < 3 * ns; ++m) {
      mom_in[m] = mom0[m] + (is_eq ? 0.5 * dt_old * (force[m] - shared_old[m]) : 0.0);
    }

    double mom[12], eint[4], E[3], avg[4][5], proj[4][GKYL_MAX_SPECIES], rep, wsh;
    memcpy(mom, mom_in, sizeof(mom));
    memcpy(eint, eint0, sizeof(eint));
    memcpy(E, E0, sizeof(E));
    fluid_em_coupling_coll_node_split_step(
      ns, mass_arg, NULL, qbym, 1.0, false, dt_old, dt_new, false, 0.0, has_energy, rho, accel,
      fric, (const double(*)[GKYL_MAX_SPECIES])K, force, kind == 0 ? 0 : share_old, ext_E, B,
      current, mom, eint, E, avg, proj, &rep, &wsh
    );
    // the share of the projector, P = proj F
    double fnorm = 0.0;
    for (int m = 0; m < 3 * ns; ++m) {
      fnorm = fmax(fnorm, fabs(force[m]));
    }
    for (int s = 0; s < ns; ++s) {
      for (int c = 0; c < 3; ++c) {
        double P = 0.0;
        for (int r = 0; r < ns; ++r) {
          P += proj[s][r] * force[3 * r + c];
        }
        err_proj = fmax(err_proj, fabs(P - shared_new[3 * s + c]) / fnorm);
      }
    }
    for (int s = 0; s < ns; ++s) {
      num_negative += !(eint[s] > 0.0);
    }
    double mnorm = 0.0, Enorm = 0.0;
    for (int m = 0; m < 3 * ns; ++m) {
      mnorm = fmax(mnorm, (fabs(mom0[m]) + dt * fabs(force[m])) / sqrt(rho[m / 3]));
    }
    for (int d = 0; d < 3; ++d) {
      Enorm = fmax(Enorm, fabs(E0[d]) + fabs(E[d]));
    }

    if (has_mass && (kind == 0 || kind == 1)) {
      // the start: the kicks and the solve of the run between them; the same steps: the solve
      double mom_k[12], eint_k[4], E_k[3], avg_k[4][5],
        share_k[4][FLUID_EM_COUPLING_COLL_NUM_SHARE];
      memcpy(eint_k, eint0, sizeof(eint_k));
      memcpy(E_k, E0, sizeof(E_k));
      double kick = kind == 0 ? 0.5 * dt : 0.0;
      for (int m = 0; m < 3 * ns; ++m) {
        mom_k[m] = mom_in[m] + kick * (force[m] - shared_new[m]);
      }
      fluid_em_coupling_coll_node_solve(
        ns, mass, NULL, qbym, 1.0, false, dt, dt_share, 1.0, 1.0, 0.5, rho, accel, fric,
        (const double(*)[GKYL_MAX_SPECIES])K, force, ext_E, B, current, mom_k, eint_k, E_k, avg_k,
        share_k
      );
      double err = 0.0;
      for (int m = 0; m < 3 * ns; ++m) {
        mom_k[m] -= kick * (force[m] - shared_new[m]);
        err = fmax(err, fabs(mom[m] - mom_k[m]) / sqrt(rho[m / 3]) / mnorm);
      }
      for (int d = 0; d < 3; ++d) {
        err = fmax(err, fabs(E[d] - E_k[d]) / (Enorm + mnorm));
      }
      for (int s = 0; s < ns; ++s) {
        err = fmax(err, fabs(eint[s] - eint_k[s]) / (eint0[s] + fabs(eint[s])));
        for (int c = 0; c < 3; ++c) {
          double P = 0.0;
          for (int r = 0; r < ns; ++r) {
            P += proj[s][r] * force[3 * r + c];
          }
          err = fmax(err, dt * fabs(P - share_k[s][c]) / sqrt(rho[s]) / mnorm);
        }
      }
      if (kind == 0) {
        err_start = fmax(err_start, err);
      } else {
        err_const = fmax(err_const, err);
      }
    }

    if (kind >= 2) {
      // a change D of the share over the stages of the transport step before: the step with the
      // applied acceleration Delta/rho in place of D, and the work of the share at the flows of the
      // solve (its averages, with collisions)
      num_delta += 1;
      const double dfac = (dt_old + dt_new) / (4.0 * dt_old);
      double share_d[4][FLUID_EM_COUPLING_COLL_NUM_SPLIT], accel_d[12], delta[12];
      for (int s = 0; s < ns; ++s) {
        for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) {
          share_d[s][c] = share_old[s][c];
        }
        for (int c = 0; c < 3; ++c) {
          share_d[s][4 + c] = rho[s] * u_scale * random_in(-1.0, 1.0) / dt_new;
          delta[3 * s + c] = dfac * share_d[s][4 + c];
          accel_d[3 * s + c] = accel[3 * s + c] + delta[3 * s + c] / rho[s];
        }
      }
      double mom_d[12], eint_d[4], E_d[3], avg_d[4][5], proj_d[4][GKYL_MAX_SPECIES], rep_d, wsh_d;
      double mom_a[12], eint_a[4], E_a[3], avg_a[4][5], proj_a[4][GKYL_MAX_SPECIES], rep_a, wsh_a;
      memcpy(mom_d, mom_in, sizeof(mom_d));
      memcpy(eint_d, eint0, sizeof(eint_d));
      memcpy(E_d, E0, sizeof(E_d));
      memcpy(mom_a, mom_in, sizeof(mom_a));
      memcpy(eint_a, eint0, sizeof(eint_a));
      memcpy(E_a, E0, sizeof(E_a));
      fluid_em_coupling_coll_node_split_step(
        ns, mass_arg, NULL, qbym, 1.0, false, dt_old, dt_new, false, 0.0, has_energy, rho, accel,
        fric, (const double(*)[GKYL_MAX_SPECIES])K, force,
        (const double(*)[FLUID_EM_COUPLING_COLL_NUM_SPLIT])share_d, ext_E, B, current, mom_d,
        eint_d, E_d, avg_d, proj_d, &rep_d, &wsh_d
      );
      fluid_em_coupling_coll_node_split_step(
        ns, mass_arg, NULL, qbym, 1.0, false, dt_old, dt_new, false, 0.0, has_energy, rho, accel_d,
        fric, (const double(*)[GKYL_MAX_SPECIES])K, force,
        (const double(*)[FLUID_EM_COUPLING_COLL_NUM_SPLIT])share_old, ext_E, B, current, mom_a,
        eint_a, E_a, avg_a, proj_a, &rep_a, &wsh_a
      );
      for (int m = 0; m < 3 * ns; ++m) {
        err_delta = fmax(err_delta, fabs(mom_d[m] - mom_a[m]) / sqrt(rho[m / 3]) / mnorm);
      }
      for (int d = 0; d < 3; ++d) {
        err_delta = fmax(err_delta, fabs(E_d[d] - E_a[d]) / (Enorm + mnorm));
      }
      for (int s = 0; s < ns; ++s) {
        err_delta = fmax(err_delta, fabs(eint_d[s] - eint_a[s]) / (eint0[s] + fabs(eint_d[s])));
      }
      err_delta = fmax(err_delta, fabs(rep_d - rep_a) / (mnorm * mnorm));
      if (has_mass || has_fric) {
        double wsh_want = 0.0;
        for (int m = 0; m < 3 * ns; ++m) {
          const double imp =
            0.5 * dt_old * shared_old[m] + dt * delta[m] + 0.5 * dt_new * shared_new[m];
          wsh_want += imp * avg_d[m / 3][m % 3];
        }
        err_wshare = fmax(err_wshare, fabs(wsh_d - wsh_want) / (mnorm * mnorm));
      }
    }

    if (is_eq) {
      num_eq += 1;
      num_massless += !has_mass && has_fric;
      double rep_want = 0.0;
      for (int m = 0; m < 3 * ns; ++m) {
        double a = 0.5 * dt_new * (force[m] - shared_new[m]);
        double b = 0.5 * dt_old * (force[m] - shared_old[m]) * (kind != 0);
        err_eq = fmax(err_eq, fabs(mom[m] - (mom0[m] - a)) / sqrt(rho[m / 3]) / mnorm);
        rep_want += 0.5 * (a * a - b * b) / rho[m / 3];
      }
      for (int d = 0; d < 3; ++d) {
        err_eq = fmax(err_eq, fabs(E[d] - E0[d]) / (Enorm + mnorm));
      }
      err_rep = fmax(err_rep, fabs(rep - rep_want) / (mnorm * mnorm));
      if (kind != 0) {
        // the output step over dt_old with the share the transport step before took back
        double mom_s[12], eint_s[4], E_s[3], avg_s[4][5], proj_s[4][GKYL_MAX_SPECIES], rep_s, wsh_s;
        for (int s = 0; s < ns; ++s) {
          for (int r = 0; r < ns; ++r) {
            proj_s[s][r] = 7.0;
          }
        }
        memcpy(mom_s, mom_in, sizeof(mom_s));
        memcpy(eint_s, eint0, sizeof(eint_s));
        memcpy(E_s, E0, sizeof(E_s));
        fluid_em_coupling_coll_node_split_step(
          ns, mass_arg, NULL, qbym, 1.0, false, dt_old, dt_old, true, 0.0, has_energy, rho, accel,
          fric, (const double(*)[GKYL_MAX_SPECIES])K, force, share_old, ext_E, B, current, mom_s,
          eint_s, E_s, avg_s, proj_s, &rep_s, &wsh_s
        );
        for (int m = 0; m < 3 * ns; ++m) {
          err_sync =
            fmax(err_sync, fabs(0.5 * (mom_s[m] + mom_in[m]) - mom0[m]) / sqrt(rho[m / 3]) / mnorm);
        }
        for (int s = 0; s < ns; ++s) {
          num_negative += !(eint_s[s] > 0.0);
          for (int r = 0; r < ns; ++r) {
            err_sync = fmax(err_sync, fabs(proj_s[s][r] - 7.0));
          }
        }
      }
    }
  }
  TEST_CHECK(num_stiff > 5000);
  TEST_MSG("%d stiff motions", num_stiff);
  TEST_CHECK(err_start < 1e-11);
  TEST_MSG("start off the kicks and the solve of the run between them by %g", err_start);
  TEST_CHECK(err_const < 1e-11);
  TEST_MSG("the step of the same steps off the solve of the share by %g", err_const);
  TEST_CHECK(err_eq < 1e-11);
  TEST_MSG(
    "forced equilibria off by %g in %d cases (%d with static partners only)", err_eq, num_eq,
    num_massless
  );
  TEST_CHECK(num_massless > 1000);
  TEST_CHECK(err_rep < 1e-11);
  TEST_MSG("work of the kicks off the change of the energy of the offsets by %g", err_rep);
  TEST_CHECK(err_sync < 1e-11);
  TEST_MSG("output step off the forced equilibrium (or wrote a projector) by %g", err_sync);
  TEST_CHECK(err_proj < 1e-13);
  TEST_MSG("share of the projector off that of the motions by %g", err_proj);
  TEST_CHECK(num_delta > 5000 && err_delta < 1e-11);
  TEST_MSG(
    "change of the share off the applied force of the solve by %g (%d)", err_delta, num_delta
  );
  TEST_CHECK(err_wshare < 1e-11);
  TEST_MSG("work of the share off that of its impulse at the flows of the solve by %g", err_wshare);
  TEST_CHECK(num_negative == 0);
  TEST_MSG("%d internal energies not positive", num_negative);
}

// The source step of the staggered split over steps of changing length, at a point: a colliding
// pair (rho = 1, 2) whose relative motion a transport force that grows in time,
// F_1 = -F_2 = rho_1 (A t + d), and an applied acceleration against its growth (-A t on species 1,
// A t rho_1/rho_2 on species 2, at the middle of each solve) drive, so that the relative velocity
// stays at the drift (1 + rho_1/rho_2) d/lam, lam = K (1/rho_1 + 1/rho_2). The transport steps of
// the test add h (F - P), F at their middles and P = proj F with the projector of the source step
// before them, and give the next source step the change of the share over their stages,
// D = proj (F(t + h) - F(t)); the output is the mean of the states around the step of the output.
// Where lam max(h, tau) >= 1 for every source step (h the transport step after it, tau its own
// interval), every motion is shared whole, the kicks are zero and the solves keep the drift, which
// is then exact for any sequence of steps (after the start, which the stiff friction forgets), also
// after a step shorter than the one before: with the weights of h alone the drift was off by 19%
// after a last step of h0/10 at lam h0 = 5, and by 1e-3 to 1e-2 with alternating steps.
static void
test_collision_node_varying_steps(void)
{
  const double mass[2] = {1.0, 2.0}, rho[2] = {1.0, 2.0}, qbym[2] = {0.0, 0.0};
  const double amp = 0.1, drive = 1.0e-3, zero3[3] = {0.0};
  const double *fric[GKYL_MAX_SPECIES] = {0};
  // the schedules after n steps of h0: 0, a last step of h0/10 (an output clipped to its time);
  // 1, the last 1.1 h0 in two halves; 2 and 3, steps alternating 1.5 h0 and 0.5 h0, and in the
  // opposite order; at lam h0 of 5 or more (the clipped step has lam tau = 2.75 and lam h = 0.5),
  // or of 1.5 alternating (lam h = 0.75 for the short steps)
  const struct {
    int kind;
    double lam_h0;
  } cases[] = {{0, 5.0}, {0, 20.0}, {1, 5.0}, {2, 1.5}, {2, 3.0}, {3, 1.5}, {3, 3.0}};
  const int num_cases = sizeof(cases) / sizeof(cases[0]);
  const int n = 40;
  const double h0 = 1.0 / n;
  for (int ic = 0; ic < num_cases; ++ic) {
    double steps[64];
    int num_steps = 0;
    for (int i = 0; i < n; ++i) {
      double fac = 1.0;
      if (cases[ic].kind >= 2) {
        fac = (i % 2 == 0) == (cases[ic].kind == 2) ? 1.5 : 0.5;
      }
      steps[num_steps++] = fac * h0;
    }
    if (cases[ic].kind == 0) {
      steps[num_steps++] = 0.1 * h0;
    } else if (cases[ic].kind == 1) {
      steps[num_steps - 1] = 0.55 * h0;
      steps[num_steps++] = 0.55 * h0;
    }
    const double lam = cases[ic].lam_h0 / h0;
    const double Kc = lam / (1.0 / rho[0] + 1.0 / rho[1]);
    double K[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {{0.0}};
    K[0][1] = K[1][0] = Kc;
    const double drift = (1.0 + rho[0] / rho[1]) * drive / lam;

    // the state on the drift at t = 0, with the center of mass at rest
    double mom[6] = {0.0}, eint[2] = {1.5, 1.5}, E[3] = {0.0}, force[6] = {0.0};
    mom[0] = rho[0] * drift * rho[1] / (rho[0] + rho[1]);
    mom[3] = -rho[1] * drift * rho[0] / (rho[0] + rho[1]);
    double share_old[2][FLUID_EM_COUPLING_COLL_NUM_SPLIT] = {{0.0}};
    double t = 0.0, dt_old = 0.0;
    force[0] = rho[0] * drive;
    force[3] = -force[0];
    double avg[2][FLUID_EM_COUPLING_COLL_NUM_AVG], proj[2][GKYL_MAX_SPECIES], rep, wsh;
    for (int k = 0; k <= num_steps; ++k) {
      const bool is_sync = k == num_steps;
      const double dt_new = is_sync ? dt_old : steps[k];
      // the applied acceleration at the middle of the solve
      const double t_c = t + 0.25 * (dt_new - dt_old);
      double accel[6] = {0.0};
      accel[0] = -amp * t_c;
      accel[3] = amp * t_c * rho[0] / rho[1];
      double mom_before[6];
      memcpy(mom_before, mom, sizeof(mom));
      fluid_em_coupling_coll_node_split_step(
        2, mass, NULL, qbym, 1.0, true, dt_old, dt_new, is_sync, 0.0, NULL, rho, accel, fric,
        (const double(*)[GKYL_MAX_SPECIES])K, force,
        k == 0 ? 0 : (const double(*)[FLUID_EM_COUPLING_COLL_NUM_SPLIT])share_old, zero3, zero3,
        zero3, mom, eint, E, avg, proj, &rep, &wsh
      );
      if (is_sync) {
        double rel = 0.0;
        for (int s = 0; s < 2; ++s) {
          rel += (s == 0 ? 1.0 : -1.0) * 0.5 * (mom_before[3 * s] + mom[3 * s]) / rho[s];
        }
        double err = fabs(rel / drift - 1.0);
        TEST_CHECK(err < 1.0e-10);
        TEST_MSG(
          "schedule %d at lam h0 = %g: drift off by %.3e", cases[ic].kind, cases[ic].lam_h0, err
        );
        break;
      }
      // the transport step: h (F - P) with F at its middle, P = proj F, and the change of the
      // share over its stages
      double f_mid[6] = {0.0}, f_end[6] = {0.0}, f_start[6] = {0.0};
      f_start[0] = rho[0] * (amp * t + drive);
      f_mid[0] = rho[0] * (amp * (t + 0.5 * dt_new) + drive);
      f_end[0] = rho[0] * (amp * (t + dt_new) + drive);
      f_start[3] = -f_start[0];
      f_mid[3] = -f_mid[0];
      f_end[3] = -f_end[0];
      for (int s = 0; s < 2; ++s) {
        double P = 0.0, D = 0.0;
        for (int r = 0; r < 2; ++r) {
          P += proj[s][r] * f_mid[3 * r];
          D += proj[s][r] * (f_end[3 * r] - f_start[3 * r]);
        }
        mom[3 * s] += dt_new * (f_mid[3 * s] - P);
        share_old[s][0] = P;
        share_old[s][4] = D;
        force[3 * s] = f_mid[3 * s];
      }
      t += dt_new;
      dt_old = dt_new;
    }
  }
}

// An applied current drives the electric field to that of Ohm's law, E = nu m_e/(n e^2) J (against
// J), for any collision frequency times the time step.
static void
test_collision_ohm(void)
{
  double mass[2] = {1.0, 100.0};
  for (int k = 0; k < 4; ++k) {
    double nu = pow(10.0, k - 1), dt = 1.0, current = 1.0e-3;
    struct cell c;
    cell_init(&c, 0.0);
    struct gkyl_moment_em_coupling_inp inp = {
      .grid = &c.grid,
      .nfluids = 2,
      .epsilon0 = 1.0,
      .mu0 = 1.0,
      .has_collision = true,
    };
    // nu_ei = nu_base rho_i
    inp.nu_base[0][1] = inp.nu_base[1][0] = nu / mass[1];
    for (int s = 0; s < 2; ++s) {
      inp.param[s] = (struct gkyl_moment_em_coupling_data){
        .type = GKYL_EQN_EULER,
        .charge = s == 0 ? -1.0 : 1.0,
        .mass = mass[s],
      };
      cell_set(c.fluid[s], 5, (double[]){mass[s], 0.0, 0.0, 0.0, 1.5});
    }
    gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
    cell_set(c.current, 3, (double[]){current, 0.0, 0.0});
    // the field grows to its value at the rate omega_p^2/nu, or oscillates and decays at nu/2
    int nstep = 80.0 * fmax(nu, 1.0 / nu) / dt;
    for (int n = 0; n < nstep; ++n) {
      advance(slvr, &c, 0.0, dt, 0, GKYL_MOMENT_STEP_WHOLE);
    }
    double E = ((const double *)gkyl_array_cfetch(c.em, 0))[0];
    TEST_CHECK(fabs(E / (-nu * current) - 1.0) < 1e-8);
    TEST_MSG("nu dt %g: E = %.10g, not %.10g", nu * dt, E, -nu * current);
    gkyl_moment_em_coupling_release(slvr);
    cell_release(&c);
  }
}

// A sweep of time dt_sweep on one cell that adds the force F of each species at time t (and its
// work at the mean velocity, returned), with the share of its force taken after it (a trial sweep
// sets the rate of the share alone).
static double
sweep_share(
  const gkyl_moment_em_coupling *slvr, const struct cell *c, int num, struct gkyl_array **fluid,
  struct gkyl_array **fluid_old, struct gkyl_array **share, const double *F, double dt_share,
  double dt_sweep, bool is_trial
)
{
  double work = 0.0;
  for (int s = 0; s < num; ++s) {
    double *f = gkyl_array_fetch(fluid[s], 0);
    double *f_old = gkyl_array_fetch(fluid_old[s], 0);
    for (int m = 0; m < 4; ++m) {
      f_old[m] = f[m];
    }
    double mom_old = f[1];
    f[1] += dt_sweep * F[s];
    double work_s = 0.5 * (f[1] + mom_old) * dt_sweep * F[s] / f[0];
    f[4] += work_s;
    work += work_s;
  }
  gkyl_moment_em_coupling_take_share(
    slvr, &c->range, dt_share, dt_sweep, is_trial, fluid, (const struct gkyl_array **)fluid_old,
    share
  );
  return work;
}

// The share a sweep takes: none of a sweep that moves the mass of the species at their velocities
// (in any frame), a total of zero for colliding species, the energy of the cell kept with that of
// each species changed by the impulse at the velocity of the center of mass (so that the internal
// energies change by the same in any frame), the impulse taken accumulated in the balance and the
// force of the sweep kept; a trial sweep sets the force alone.
static void
test_collision_take_share(void)
{
  enum { NUM = 3 };
  struct cell c;
  cell_init(&c, 0.0);
  struct gkyl_moment_em_coupling_inp inp = {.grid = &c.grid, .nfluids = NUM, .has_collision = true};
  const double mass[NUM] = {1.0, 4.0, 30.0}, K0[NUM][NUM] = {{0, 2, 0.5}, {2, 0, 1}, {0.5, 1, 0}};
  struct gkyl_array *fluid[NUM], *fluid_old[NUM], *share[NUM];
  for (int s = 0; s < NUM; ++s) {
    inp.param[s] = (struct gkyl_moment_em_coupling_data){.type = GKYL_EQN_EULER, .mass = mass[s]};
    for (int r = 0; r < NUM; ++r) {
      inp.nu_base[s][r] = 3.0 * K0[s][r] / (mass[s] * mass[r]);
    }
    fluid[s] = cell_array(5);
    fluid_old[s] = cell_array(4);
    share[s] = cell_array(6);
  }
  gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
  double dt = 0.3, max_gal = 0.0, max_sum = 0.0, max_energy = 0.0, max_acc = 0.0;
  double deint[2][NUM] = {{0.0}}, max_frame = 0.0, max_heat = 0.0, max_rate = 0.0;
  double max_trial = 0.0;
  for (int frame = 0; frame < 2; ++frame) {
    double V = frame == 0 ? 0.0 : 7.0;
    // densities after the sweep, its force on each species and the velocities before it
    const double rho_new[NUM] = {1.2, 3.1, 29.0}, F[NUM] = {0.4, -0.1, 0.25};
    const double u_old[NUM] = {V + 0.01, V - 0.02, V + 0.005};
    double rates_taken[NUM] = {0.0};
    for (int moves = 0; moves < 3; ++moves) {
      // moves: 0, the mass moved at the velocities before the sweep; 1, with the force; 2, the
      // same as a trial sweep
      bool is_trial = moves == 2;
      double eint[NUM], energy[NUM], imp_sum = 0.0, de_sum = 0.0, rho = 0.0, mom = 0.0;
      for (int s = 0; s < NUM; ++s) {
        double *f = gkyl_array_fetch(fluid[s], 0), *f_old = gkyl_array_fetch(fluid_old[s], 0);
        f_old[0] = mass[s];
        f_old[1] = mass[s] * u_old[s];
        f_old[2] = f_old[3] = 0.0;
        // the mass moves at the velocity before the sweep, and the force adds to it
        f[0] = rho_new[s];
        f[1] = rho_new[s] * u_old[s] + (moves ? dt * F[s] : 0.0);
        f[2] = 0.1 * rho_new[s];
        f[3] = 0.0;
        eint[s] = 1.5 * rho_new[s] * 0.01;
        f[4] = energy[s] = eint[s] + 0.5 * (f[1] * f[1] + f[2] * f[2]) / f[0];
        rho += f[0];
        mom += f[1];
        cell_set(share[s], 6, (double[]){0.5, 0.0, 0.0, 9.0, 9.0, 9.0});
      }
      gkyl_moment_em_coupling_take_share(
        slvr, &c.range, dt, dt, is_trial, fluid, (const struct gkyl_array **)fluid_old, share
      );
      for (int s = 0; s < NUM && is_trial; ++s) {
        const double *f = gkyl_array_cfetch(fluid[s], 0), *sh = gkyl_array_cfetch(share[s], 0);
        // the fluids and the balance untouched, the rate of the same sweep taken (moves = 1)
        max_trial = fmax(max_trial, fabs(f[4] - energy[s]) + fabs(sh[0] - 0.5) + fabs(sh[1]));
        max_trial = fmax(max_trial, fabs(f[1] - rho_new[s] * u_old[s] - dt * F[s]));
        max_trial = fmax(max_trial, fabs(sh[3] - rates_taken[s]));
      }
      for (int s = 0; s < (is_trial ? 0 : NUM); ++s) {
        const double *f = gkyl_array_cfetch(fluid[s], 0), *sh = gkyl_array_cfetch(share[s], 0);
        double imp = sh[0] - 0.5;
        imp_sum += imp;
        de_sum += f[4] - energy[s];
        // the impulse left the momentum, and its energy at the velocity of the center of mass
        double m_before = rho_new[s] * u_old[s] + (moves ? dt * F[s] : 0.0);
        max_acc = fmax(max_acc, fabs(m_before - f[1] - imp) + fabs(sh[1]) + fabs(sh[2]));
        // the force kept is that of the sweep, with the common acceleration across it (which has
        // no share)
        double force[3] = {moves ? F[s] : 0.0, 0.1 * rho_new[s] / dt, 0.0};
        max_rate =
          fmax(max_rate, fabs(sh[3] - force[0]) + fabs(sh[4] - force[1]) + fabs(sh[5] - force[2]));
        rates_taken[s] = sh[3];
        max_energy = fmax(max_energy, fabs(f[4] - energy[s] + imp * mom / rho));
        double eint_new = f[4] - 0.5 * (f[1] * f[1] + f[2] * f[2] + f[3] * f[3]) / f[0];
        if (moves) {
          deint[frame][s] = eint_new - eint[s];
          // the heat of the relative motion: imp (u_mid - u_com), u_mid between the momenta
          double heat = imp * ((m_before - 0.5 * imp) / f[0] - mom / rho);
          max_heat = fmax(max_heat, fabs(deint[frame][s] - heat));
        } else {
          max_gal = fmax(max_gal, fabs(imp));
        }
      }
      if (!is_trial) {
        max_sum = fmax(max_sum, fabs(imp_sum) + fabs(de_sum));
      }
    }
  }
  for (int s = 0; s < NUM; ++s) {
    max_frame = fmax(max_frame, fabs(deint[1][s] - deint[0][s]));
  }
  TEST_CHECK(max_gal < 1e-15);
  TEST_MSG("share of a sweep that moves the mass at the velocities before it %.3e", max_gal);
  // round-off of energies of up to 7e2 in the moving frame
  TEST_CHECK(max_sum < 1e-12);
  TEST_MSG("total impulse of the share and change of the energy of the cell %.3e", max_sum);
  TEST_CHECK(max_energy < 1e-12 && max_heat < 1e-12);
  TEST_MSG(
    "energy of each species against the impulse at the velocity of the center of mass %.3e, its "
    "internal energy against the heat of the relative motion %.3e",
    max_energy, max_heat
  );
  TEST_CHECK(max_frame < 1e-12);
  TEST_MSG("change of the internal energies at rest and moving at 7 %.3e", max_frame);
  TEST_CHECK(max_acc < 1e-14);
  TEST_MSG("impulse accumulated against the change of the momenta %.3e", max_acc);
  // round-off of momenta of up to 2e2 in the moving frame
  TEST_CHECK(max_rate < 1e-13);
  TEST_MSG("force kept against the force of the sweep %.3e", max_rate);
  TEST_CHECK(max_trial < 1e-13);
  TEST_MSG("change of the fluids and the balance by a trial sweep %.3e", max_trial);
  for (int s = 0; s < NUM; ++s) {
    gkyl_array_release(fluid[s]);
    gkyl_array_release(fluid_old[s]);
    gkyl_array_release(share[s]);
  }
  gkyl_moment_em_coupling_release(slvr);
  cell_release(&c);
}

// The steps of the splits of the sources and the sweeps on one cell, with a sweep force F(t) (and
// the trial step that starts the sources outside): the solve of a whole step between two half
// sweeps, or the solve in halves on each side of two half sweeps. Each step is of sp->dt, which
// the caller may change between steps, from the time sp->t, which the step advances.
struct sweep_split {
  const gkyl_moment_em_coupling *slvr;
  const struct cell *c;
  int num;
  struct gkyl_array **fluid, **fluid_old, **share;
  const struct gkyl_array **accel, **p_rhs, **nT;
  bool is_middle;
  double dt, t, work;
};

// (flow_mid: the flows in the middle of the step, after the first half, or 0)
static void
sweep_split_step(struct sweep_split *sp, int n, void (*force)(double t, double *F), double *flow_mid)
{
  double dt = sp->dt, t = sp->t, F[GKYL_MAX_SPECIES];
  if (n == 0 && !sp->is_middle) {
    // the trial step: the rate of the share of a whole sweep for the first solve
    double f_keep[GKYL_MAX_SPECIES][5];
    for (int s = 0; s < sp->num; ++s) {
      memcpy(f_keep[s], gkyl_array_cfetch(sp->fluid[s], 0), sizeof(f_keep[s]));
      gkyl_array_clear(sp->share[s], 0.0);
    }
    force(t + 0.5 * dt, F);
    sweep_share(sp->slvr, sp->c, sp->num, sp->fluid, sp->fluid_old, sp->share, F, dt, dt, true);
    for (int s = 0; s < sp->num; ++s) {
      cell_set(sp->fluid[s], 5, f_keep[s]);
    }
  }
  // in the middle H(dt/2) S(dt) H(dt/2), outside S(dt/2) H(dt/2) H(dt/2) S(dt/2) (the two half
  // sweeps of the sweep of the step); the flows in the middle are those after the first solve and
  // the sweep after it
  int num_parts = sp->is_middle ? 3 : 4, mid_part = sp->is_middle ? 2 : 1;
  for (int part = 0; part < num_parts; ++part) {
    bool is_solve = sp->is_middle ? part == 1 : part == 0 || part == 3;
    if (is_solve) {
      enum gkyl_moment_step_part step_part =
        sp->is_middle ? GKYL_MOMENT_STEP_WHOLE :
                        (part == 0 ? GKYL_MOMENT_STEP_FIRST_HALF : GKYL_MOMENT_STEP_SECOND_HALF);
      gkyl_moment_em_coupling_implicit_advance(
        sp->slvr, part == 3 ? t + 0.5 * dt : t, sp->is_middle ? dt : 0.5 * dt, &sp->c->range,
        sp->fluid, sp->accel, sp->p_rhs, 0, 0, 0, sp->nT, 0, sp->share, step_part
      );
    } else {
      int half = sp->is_middle ? part / 2 : part - 1;
      force(t + 0.25 * dt * (1 + 2 * half), F);
      sp->work += sweep_share(
        sp->slvr, sp->c, sp->num, sp->fluid, sp->fluid_old, sp->share, F, dt, 0.5 * dt, false
      );
    }
    for (int s = 0; s < sp->num && flow_mid && part == mid_part; ++s) {
      const double *f = gkyl_array_cfetch(sp->fluid[s], 0);
      flow_mid[s] = f[1] / f[0];
    }
  }
  sp->t += dt;
}

static const double sweep_force_F[3] = {1.0e-3, -4.0e-3, 3.0e-3};

static void
sweep_force_const(double t, double *F)
{
  for (int s = 0; s < 3; ++s) {
    F[s] = sweep_force_F[s];
  }
}

// Forces in the sweeps between the solves, without a net one, on three species that collide with
// rates that differ by orders of magnitude. In the middle of the sweeps the friction balances the
// forces for any collision frequency: exactly with the solve of a whole step in the middle of the
// sweeps, and within a few percent with a solve of half a step on each side of them. The sum of the
// momenta and the energies with the work of the forces are kept.
static void
test_collision_sweep_force(void)
{
  enum { NUM = 3 };
  const double mass[NUM] = {1.0, 25.0, 60.0};
  const double K0[NUM][NUM] = {{0.0, 1.0, 0.03}, {1.0, 0.0, 2.0}, {0.03, 2.0, 0.0}};
  double dt = 1.0;
  for (int is_middle = 0; is_middle < 2; ++is_middle) {
    for (int k = 0; k < 7; ++k) {
      double nu = 0.1 * pow(10.0, k);
      struct cell c;
      cell_init(&c, 0.0);
      struct gkyl_moment_em_coupling_inp inp = {
        .grid = &c.grid,
        .nfluids = NUM,
        .has_collision = true,
      };
      struct gkyl_array *fluid[NUM], *zero[NUM], *zero5[NUM], *fluid_old[NUM], *share[NUM];
      const struct gkyl_array *accel[NUM], *p_rhs[NUM], *nT[NUM];
      double *f[NUM], energy = 0.0, mom = 0.0;
      for (int s = 0; s < NUM; ++s) {
        inp.param[s] =
          (struct gkyl_moment_em_coupling_data){.type = GKYL_EQN_EULER, .mass = mass[s]};
        for (int r = 0; r < NUM; ++r) {
          inp.nu_base[s][r] = nu * K0[s][r] / (mass[s] * mass[r]);
        }
        fluid[s] = cell_array(5);
        cell_set(fluid[s], 5, (double[]){mass[s], 0.0, 0.0, 0.0, 1.5});
        f[s] = gkyl_array_fetch(fluid[s], 0);
        fluid_old[s] = cell_array(4);
        share[s] = cell_array(6);
        accel[s] = zero[s] = cell_array(3);
        p_rhs[s] = zero5[s] = cell_array(5);
        nT[s] = c.nT[0];
        energy -= f[s][4];
      }
      gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
      struct sweep_split sp = {
        .slvr = slvr,
        .c = &c,
        .num = NUM,
        .fluid = fluid,
        .fluid_old = fluid_old,
        .share = share,
        .accel = accel,
        .p_rhs = p_rhs,
        .nT = nT,
        .is_middle = is_middle,
        .dt = dt,
      };

      double flow[NUM] = {0.0};
      int nstep = 100 + 1000.0 / nu;
      for (int n = 0; n < nstep; ++n) {
        sweep_split_step(&sp, n, sweep_force_const, flow);
      }
      double err = 0.0;
      for (int s = 0; s < NUM; ++s) {
        double fric = 0.0;
        for (int r = 0; r < NUM; ++r) {
          fric += nu * K0[s][r] * (flow[s] - flow[r]);
        }
        err = fmax(err, fabs(fric / sweep_force_F[s] - 1.0));
        // the share not yet given back is part of the momentum of the species
        const double *sh = gkyl_array_cfetch(share[s], 0);
        mom += f[s][1] + sh[0];
        energy += f[s][4];
      }
      // GKYL_MOMENT_SOURCE_OUTER: the splitting error, between steps, of the part of the forces
      // that stays in the sweeps (8e-4 at nu dt = 0.1 and 1)
      TEST_CHECK(err < (is_middle ? 1e-8 : 1e-3));
      TEST_MSG(
        "middle %d, nu dt %g: error of the balance of friction and forces %g", is_middle, nu * dt,
        err
      );
      TEST_CHECK(fabs(mom) < 1e-12);
      // round-off of the internal energies, 1.5 of each species, in up to 1e4 steps
      TEST_CHECK(fabs(energy - sp.work) < 1e-10);
      TEST_MSG(
        "middle %d, nu dt %g: energy gain %.16g, work %.16g", is_middle, nu * dt, energy, sp.work
      );
      for (int s = 0; s < NUM; ++s) {
        gkyl_array_release(fluid[s]);
        gkyl_array_release(fluid_old[s]);
        gkyl_array_release(share[s]);
        gkyl_array_release(zero[s]);
        gkyl_array_release(zero5[s]);
      }
      gkyl_moment_em_coupling_release(slvr);
      cell_release(&c);
    }
  }
}

// The friction against the forces in the middle of the sweeps of a step (max over the species).
static double
sweep_balance_error(int num, double nu, const double K0[][3], const double *flow)
{
  double err = 0.0;
  for (int s = 0; s < num; ++s) {
    double fric = 0.0;
    for (int r = 0; r < num; ++r) {
      fric += nu * K0[s][r] * (flow[s] - flow[r]);
    }
    err = fmax(err, fabs(fric / sweep_force_F[s] - 1.0));
  }
  return err;
}

// The forces of test_collision_sweep_force with steps that change, by up to a factor of 100 from
// one step to the next and back: the solves give the share back at the rate the sweeps of the same
// step take it over any sequence of steps, so that in the middle of the sweeps of every step the
// friction balances the forces as at a constant step: exactly with the solve in the middle, and
// outside within twice the splitting error of the part of the forces that stays in the sweeps at
// the steps of the sequence (up to 2 percent near nu dt = 1). A solve that gave back the impulse of
// the last sweep over its own step would miss by the ratio of the steps, and one that gave back the
// share at the projector of the step before would miss the modes that are stiff at one step and not
// at the other. The sum of the momenta with the balance of the share, and the energies with the
// work of the forces, are kept.
static void
test_collision_sweep_steps(void)
{
  enum { NUM = 3, NUM_DT = 12, NUM_DT_CONST = 6 };
  const double mass[NUM] = {1.0, 25.0, 60.0};
  const double K0[NUM][NUM] = {{0.0, 1.0, 0.03}, {1.0, 0.0, 2.0}, {0.03, 2.0, 0.0}};
  const double dts[NUM_DT] = {1.0, 1.0, 0.5, 1.0, 0.1, 0.1, 1.0, 0.01, 1.0, 0.3, 0.7, 1.0};
  const double dts_const[NUM_DT_CONST] = {1.0, 0.5, 0.1, 0.01, 0.3, 0.7};
  for (int is_middle = 0; is_middle < 2; ++is_middle) {
    // (nu = 0.1 at a constant step in test_collision_sweep_force)
    for (int k = 1; k < 7; ++k) {
      double nu = 0.1 * pow(10.0, k);
      // relaxed for a time of 100 + 1000/nu at each of the steps outside, for the error at a
      // constant step, or at the first one and then the sequence of the steps twice (steps = 0)
      double err_const = 0.0, err_steps = 0.0;
      for (int steps = (is_middle ? 0 : NUM_DT_CONST); steps >= 0; --steps) {
        struct cell c;
        cell_init(&c, 0.0);
        struct gkyl_moment_em_coupling_inp inp = {
          .grid = &c.grid,
          .nfluids = NUM,
          .has_collision = true,
        };
        struct gkyl_array *fluid[NUM], *zero[NUM], *zero5[NUM], *fluid_old[NUM], *share[NUM];
        const struct gkyl_array *accel[NUM], *p_rhs[NUM], *nT[NUM];
        double *f[NUM], energy = 0.0, mom = 0.0;
        for (int s = 0; s < NUM; ++s) {
          inp.param[s] =
            (struct gkyl_moment_em_coupling_data){.type = GKYL_EQN_EULER, .mass = mass[s]};
          // (set once per pair: the compiler need not round the two orders alike)
          for (int r = s + 1; r < NUM; ++r) {
            inp.nu_base[s][r] = inp.nu_base[r][s] = nu * K0[s][r] / (mass[s] * mass[r]);
          }
          fluid[s] = cell_array(5);
          cell_set(fluid[s], 5, (double[]){mass[s], 0.0, 0.0, 0.0, 1.5});
          f[s] = gkyl_array_fetch(fluid[s], 0);
          fluid_old[s] = cell_array(4);
          share[s] = cell_array(6);
          accel[s] = zero[s] = cell_array(3);
          p_rhs[s] = zero5[s] = cell_array(5);
          nT[s] = c.nT[0];
          energy -= f[s][4];
        }
        gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
        struct sweep_split sp = {
          .slvr = slvr,
          .c = &c,
          .num = NUM,
          .fluid = fluid,
          .fluid_old = fluid_old,
          .share = share,
          .accel = accel,
          .p_rhs = p_rhs,
          .nT = nT,
          .is_middle = is_middle,
        };
        double flow[NUM] = {0.0}, dt_const = steps > 0 ? dts_const[steps - 1] : dts[0];
        double t_relax = 100.0 + 1000.0 / nu;
        int n = 0;
        for (; sp.t < t_relax * (1.0 - 1e-12); ++n) {
          sp.dt = dt_const;
          sweep_split_step(&sp, n, sweep_force_const, flow);
        }
        if (steps > 0) {
          err_const = fmax(err_const, sweep_balance_error(NUM, nu, K0, flow));
        } else {
          for (int m = 0; m < 2 * NUM_DT; ++m, ++n) {
            sp.dt = dts[m % NUM_DT];
            sweep_split_step(&sp, n, sweep_force_const, flow);
            err_steps = fmax(err_steps, sweep_balance_error(NUM, nu, K0, flow));
          }
        }
        for (int s = 0; s < NUM; ++s) {
          const double *sh = gkyl_array_cfetch(share[s], 0);
          mom += f[s][1] + sh[0];
          energy += f[s][4];
        }
        if (steps > 0) {
          for (int s = 0; s < NUM; ++s) {
            gkyl_array_release(fluid[s]);
            gkyl_array_release(fluid_old[s]);
            gkyl_array_release(share[s]);
            gkyl_array_release(zero[s]);
            gkyl_array_release(zero5[s]);
          }
          gkyl_moment_em_coupling_release(slvr);
          cell_release(&c);
          continue;
        }
        // outside, against the largest error at a constant step of the sequence (the transients of
        // the changes of step reach twice that); in the middle a bound of round-off (the relative
        // flows are 1e-3/nu)
        TEST_CHECK(is_middle ? err_steps < 1e-8 : err_steps < 2.5 * err_const + 1e-8);
        TEST_MSG(
          "middle %d, nu %g: error of the balance of friction and forces %.3e over the steps, %.3e "
          "at the largest of the constant steps",
          is_middle, nu, err_steps, err_const
        );
        TEST_CHECK(fabs(mom) < 1e-12);
        TEST_MSG(
          "middle %d, nu %g: momentum with the balance of the share %.3e", is_middle, nu, mom
        );
        TEST_CHECK(fabs(energy - sp.work) < 1e-10);
        TEST_MSG("middle %d, nu %g: energy gain %.16g, work %.16g", is_middle, nu, energy, sp.work);
        for (int s = 0; s < NUM; ++s) {
          gkyl_array_release(fluid[s]);
          gkyl_array_release(fluid_old[s]);
          gkyl_array_release(share[s]);
          gkyl_array_release(zero[s]);
          gkyl_array_release(zero5[s]);
        }
        gkyl_moment_em_coupling_release(slvr);
        cell_release(&c);
      }
    }
  }
}

static void
sweep_force_ramp(double t, double *F)
{
  F[0] = 1.0e-3 * (1.0 + t);
  F[1] = -F[0];
}

// A force of the sweeps that grows in time on a stiff pair: at the end of each step the relative
// flow is the balance of the friction and the force F/K, at a time that lags by a few steps (the
// solves take the force of the sweeps before them), so that it misses F/K by O(dt (dF/dt)/K), which
// vanishes as the collisions grow at a fixed step, for both splits. A solve that took the share of
// the next sweeps from the force of the last ones would miss it by (dt^2/8) dF/dt (1/rho_1 +
// 1/rho_2) = 4.7e-5 at any collision frequency.
static void
test_collision_sweep_ramp(void)
{
  enum { NUM = 2 };
  const double mass[NUM] = {1.0, 2.0};
  double dt = 0.5;
  for (int is_middle = 0; is_middle < 2; ++is_middle) {
    for (int k = 0; k < 2; ++k) {
      double nu = k == 0 ? 1.0e6 : 1.0e9, K = nu * mass[0] * mass[1];
      struct cell c;
      cell_init(&c, 0.0);
      struct gkyl_moment_em_coupling_inp inp = {
        .grid = &c.grid,
        .nfluids = NUM,
        .has_collision = true,
      };
      struct gkyl_array *fluid[NUM], *zero[NUM], *zero5[NUM], *fluid_old[NUM], *share[NUM];
      const struct gkyl_array *accel[NUM], *p_rhs[NUM], *nT[NUM];
      for (int s = 0; s < NUM; ++s) {
        inp.param[s] =
          (struct gkyl_moment_em_coupling_data){.type = GKYL_EQN_EULER, .mass = mass[s]};
        inp.nu_base[s][1 - s] = nu;
        fluid[s] = cell_array(5);
        cell_set(fluid[s], 5, (double[]){mass[s], 0.0, 0.0, 0.0, 1.5});
        fluid_old[s] = cell_array(4);
        share[s] = cell_array(6);
        accel[s] = zero[s] = cell_array(3);
        p_rhs[s] = zero5[s] = cell_array(5);
        nT[s] = c.nT[0];
      }
      gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
      struct sweep_split sp = {
        .slvr = slvr,
        .c = &c,
        .num = NUM,
        .fluid = fluid,
        .fluid_old = fluid_old,
        .share = share,
        .accel = accel,
        .p_rhs = p_rhs,
        .nT = nT,
        .is_middle = is_middle,
        .dt = dt,
      };
      double max_err = 0.0;
      for (int n = 0; n < 20; ++n) {
        sweep_split_step(&sp, n, sweep_force_ramp, 0);
        const double *f0 = gkyl_array_cfetch(fluid[0], 0), *f1 = gkyl_array_cfetch(fluid[1], 0);
        double F[NUM];
        sweep_force_ramp((n + 1) * dt, F);
        double rel = f0[1] / f0[0] - f1[1] / f1[0];
        max_err = fmax(max_err, fabs(rel - F[0] / K));
      }
      // in units of the lag of one step, dt (dF/dt)/K
      double lag = max_err * K / (dt * 1.0e-3);
      TEST_CHECK(lag < 4.0);
      TEST_MSG(
        "middle %d, nu %g: relative flow at the step ends against F/K %.3e (%.3g dt (dF/dt)/K)",
        is_middle, nu, max_err, lag
      );
      for (int s = 0; s < NUM; ++s) {
        gkyl_array_release(fluid[s]);
        gkyl_array_release(fluid_old[s]);
        gkyl_array_release(share[s]);
        gkyl_array_release(zero[s]);
        gkyl_array_release(zero5[s]);
      }
      gkyl_moment_em_coupling_release(slvr);
      cell_release(&c);
    }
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

// The largest difference of b from a (n values), relative to the largest magnitude of a.
static double
order_diff(int n, const double *a, const double *b)
{
  double diff = 0.0, mag = 0.0;
  for (int i = 0; i < n; ++i) {
    diff = fmax(diff, fabs(b[i] - a[i]));
    mag = fmax(mag, fabs(a[i]));
  }
  return mag > 0.0 ? diff / mag : diff;
}

// The solve and the step do not depend on the order of the species, nor, where rates are equal, on
// the motions that the eigen-solver returns for them:
//  - random nodes of two to six species (with static partners or not, charged or not, in a magnetic
//    field or not) of separated rates, of rates equal to 1e-9 and of equal rates (identical species
//    and coefficients), whose species are relabelled at random, give the same velocities, internal
//    energies, field, averages and shares, and the step the same representative (of the energy of
//    the node), to round-off of the friction operator: 1e3 eps (1 + dt lam_max) relative, lam_max
//    its largest rate (bounded by its rows);
//  - of N = 3 and 6 identical species with one coefficient K, a pair at u = +-1 (the case of the
//    review in which the grouping of the motions moved a third species) relaxes at the rate N K/rho
//    of its motion, to (1 - (1 - theta) x)/(1 + theta x) with x = N K dt/rho, and the others stay at
//    rest, whichever two species are the pair.
static void
test_collision_relabel(void)
{
  srand(23);
  double err_solve = 0.0, err_step = 0.0, max_solve = 0.0, max_step = 0.0;
  for (int it = 0; it < 6000; ++it) {
    const int kind = it % 3; // 0: separated rates, 1: equal to 1e-9, 2: equal
    const int ns = 2 + rand() % 5;
    const bool has_static = (it / 3) % 2 == 1;
    const double tie = kind == 1 ? 1.0e-9 : 0.0;
    double dt = random_exp(-2.0, 1.0), dt_old = dt * random_exp(-1.0, 1.0);
    double u_scale = random_exp(-2.0, 0.0), E_scale = random_exp(-3.0, 0.0);
    double B_scale = it % 7 == 0 ? 0.0 : random_exp(-1.0, 2.0);
    double mass[6], qbym[6], rho[6], accel[18] = {0.0}, mom0[18], force[18], eint0[6];
    double K[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {{0.0}};
    double fric_s[6][FLUID_EM_COUPLING_COLL_NUM_STATIC] = {{0.0}};
    double share_old[6][FLUID_EM_COUPLING_COLL_NUM_SPLIT];
    const double *fric[GKYL_MAX_SPECIES] = {0};
    double E0[3], B[3], ext_E[3], current[3];
    bool has_energy[6];
    for (int d = 0; d < 3; ++d) {
      E0[d] = E_scale * random_in(-1.0, 1.0);
      B[d] = B_scale * random_in(-1.0, 1.0);
      ext_E[d] = E_scale * random_in(-1.0, 1.0);
      current[d] = E_scale * random_in(-1.0, 1.0);
    }
    const double k0 = random_exp(-2.0, 3.0) / dt, nu0 = random_exp(-2.0, 3.0) / dt;
    const double q0 = rand() % 2 == 0 ? 0.0 : -1.0;
    for (int s = 0; s < ns; ++s) {
      mass[s] = kind == 0 ? random_exp(0.0, 2.0) : 1.0 + tie * random_in(-1.0, 1.0);
      const double dens = kind == 0 ? random_exp(-1.0, 1.0) : 1.0 + tie * random_in(-1.0, 1.0);
      rho[s] = mass[s] * dens;
      qbym[s] = (kind == 0 ? rand() % 4 - 1 : q0) / mass[s];
      eint0[s] = 1.5 * dens * random_exp(-1.0, 0.5);
      has_energy[s] = true;
      for (int d = 0; d < 3; ++d) {
        mom0[3 * s + d] = rho[s] * u_scale * random_in(-1.0, 1.0);
        force[3 * s + d] = rho[s] * u_scale * random_in(-1.0, 1.0) / dt;
        share_old[s][d] = rho[s] * u_scale * random_in(-1.0, 1.0) / dt;
        share_old[s][4 + d] = rho[s] * u_scale * random_in(-1.0, 1.0) / dt;
      }
      share_old[s][3] = random_in(-1.0, 1.0);
      for (int r = 0; r < s; ++r) {
        K[s][r] = K[r][s] = kind == 0 ? (rand() % 4 == 0 ? 0.0 : k0 * random_exp(-2.0, 2.0)) :
                                        k0 * (1.0 + tie * random_in(-1.0, 1.0));
      }
      if (has_static && (kind != 0 || rand() % 2 == 0)) {
        double *fr = fric_s[s];
        const double nu = kind == 0 ? nu0 * random_exp(-2.0, 2.0) :
                                      nu0 * (1.0 + tie * random_in(-1.0, 1.0));
        fr[0] = nu;
        for (int d = 0; d < 3; ++d) {
          fr[7 + d] = u_scale * random_in(-1.0, 1.0);
          fr[1 + d] = rho[s] * nu * fr[7 + d];
        }
        fr[4] = nu0 * random_in(0.05, 1.0);
        fr[5] = fr[4] * eint0[s] * random_in(0.5, 1.5);
        fr[6] = rho[s] * nu * random_in(0.1, 1.0);
        fric[s] = fr;
      }
    }
    // the relabelling: species i of the second node is species p[i] of the first
    int p[6];
    for (int i = 0; i < ns; ++i) {
      p[i] = i;
    }
    for (int i = ns - 1; i > 0; --i) {
      const int j = rand() % (i + 1), t = p[i];
      p[i] = p[j];
      p[j] = t;
    }
    double mass_p[6], qbym_p[6], rho_p[6], mom0_p[18], force_p[18], eint0_p[6];
    double K_p[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {{0.0}};
    double share_old_p[6][FLUID_EM_COUPLING_COLL_NUM_SPLIT];
    const double *fric_p[GKYL_MAX_SPECIES] = {0};
    bool has_energy_p[6];
    for (int i = 0; i < ns; ++i) {
      mass_p[i] = mass[p[i]];
      qbym_p[i] = qbym[p[i]];
      rho_p[i] = rho[p[i]];
      eint0_p[i] = eint0[p[i]];
      fric_p[i] = fric[p[i]];
      has_energy_p[i] = has_energy[p[i]];
      for (int d = 0; d < 3; ++d) {
        mom0_p[3 * i + d] = mom0[3 * p[i] + d];
        force_p[3 * i + d] = force[3 * p[i] + d];
      }
      for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) {
        share_old_p[i][c] = share_old[p[i]][c];
      }
      for (int j = 0; j < ns; ++j) {
        K_p[i][j] = K[p[i]][p[j]];
      }
    }

    // the energy of the node, and the largest rate of the friction times dt (bounded by the rows of
    // rho^{-1/2} (L + N) rho^{-1/2})
    double en_scale = 0.5 * (E0[0] * E0[0] + E0[1] * E0[1] + E0[2] * E0[2]), stiff = 0.0;
    for (int s = 0; s < ns; ++s) {
      double row = fric[s] ? fric[s][0] : 0.0;
      en_scale += eint0[s];
      for (int r = 0; r < ns; ++r) {
        row += K[s][r] / rho[s] + K[s][r] / sqrt(rho[s] * rho[r]);
      }
      for (int d = 0; d < 3; ++d) {
        en_scale += 0.5 * mom0[3 * s + d] * mom0[3 * s + d] / rho[s];
      }
      stiff = fmax(stiff, dt * row);
    }

    for (int is_step = 0; is_step < 2; ++is_step) {
      double mom[18], eint[6], E[3], avg[6][5], share[6][4], rep = 0.0, wsh = 0.0;
      double mom_p[18], eint_p[6], E_p[3], avg_p[6][5], share_p[6][4], rep_p = 0.0, wsh_p = 0.0;
      double proj[6][GKYL_MAX_SPECIES], proj_p[6][GKYL_MAX_SPECIES];
      memcpy(mom, mom0, sizeof(mom));
      memcpy(eint, eint0, sizeof(eint));
      memcpy(E, E0, sizeof(E));
      memcpy(mom_p, mom0_p, sizeof(mom_p));
      memcpy(eint_p, eint0_p, sizeof(eint_p));
      memcpy(E_p, E0, sizeof(E_p));
      if (is_step) {
        fluid_em_coupling_coll_node_split_step(
          ns, mass, NULL, qbym, 1.0, false, dt_old, dt, false, 0.0, has_energy, rho, accel, fric,
          (const double(*)[GKYL_MAX_SPECIES])K, force,
          (const double(*)[FLUID_EM_COUPLING_COLL_NUM_SPLIT])share_old, ext_E, B, current, mom,
          eint, E, avg, proj, &rep, &wsh
        );
        fluid_em_coupling_coll_node_split_step(
          ns, mass_p, NULL, qbym_p, 1.0, false, dt_old, dt, false, 0.0, has_energy_p, rho_p, accel,
          fric_p, (const double(*)[GKYL_MAX_SPECIES])K_p, force_p,
          (const double(*)[FLUID_EM_COUPLING_COLL_NUM_SPLIT])share_old_p, ext_E, B, current, mom_p,
          eint_p, E_p, avg_p, proj_p, &rep_p, &wsh_p
        );
      } else {
        fluid_em_coupling_coll_node_solve(
          ns, mass, NULL, qbym, 1.0, false, dt, dt, 1.0, 1.0, 0.5, rho, accel, fric,
          (const double(*)[GKYL_MAX_SPECIES])K, force, ext_E, B, current, mom, eint, E, avg, share
        );
        fluid_em_coupling_coll_node_solve(
          ns, mass_p, NULL, qbym_p, 1.0, false, dt, dt, 1.0, 1.0, 0.5, rho_p, accel, fric_p,
          (const double(*)[GKYL_MAX_SPECIES])K_p, force_p, ext_E, B, current, mom_p, eint_p, E_p,
          avg_p, share_p
        );
      }
      // the results of the second node in the order of the first
      double u[18], u_p[18], eint_b[6], avg_a[30], avg_b[30], share_a[36], share_b[36];
      for (int i = 0; i < ns; ++i) {
        const int s = p[i];
        eint_b[s] = eint_p[i];
        for (int d = 0; d < 3; ++d) {
          u[3 * s + d] = mom[3 * s + d] / rho[s];
          u_p[3 * s + d] = mom_p[3 * i + d] / rho[s];
        }
        for (int c = 0; c < 5; ++c) {
          avg_a[5 * s + c] = avg[s][c];
          avg_b[5 * s + c] = avg_p[i][c];
        }
        // the share of the solve, the projector of the step
        for (int c = 0; !is_step && c < 4; ++c) {
          share_a[4 * s + c] = share[s][c];
          share_b[4 * s + c] = share_p[i][c];
        }
        for (int j = 0; is_step && j < ns; ++j) {
          share_a[ns * s + p[j]] = proj[s][p[j]];
          share_b[ns * s + p[j]] = proj_p[i][j];
        }
      }
      double err = order_diff(3 * ns, u, u_p);
      err = fmax(err, order_diff(ns, eint, eint_b));
      err = fmax(err, order_diff(3, E, E_p));
      err = fmax(err, order_diff(5 * ns, avg_a, avg_b));
      err = fmax(err, order_diff((is_step ? ns : 4) * ns, share_a, share_b));
      err = fmax(err, fabs(rep_p - rep) / en_scale);
      err = fmax(err, fabs(wsh_p - wsh) / en_scale);
      double *err_kind = is_step ? &err_step : &err_solve,
             *max_kind = is_step ? &max_step : &max_solve;
      *err_kind = fmax(*err_kind, err / (DBL_EPSILON * (1.0 + stiff)));
      *max_kind = fmax(*max_kind, err);
    }
  }
  TEST_CHECK(err_solve < 1.0e3);
  TEST_MSG(
    "solve: largest difference of a relabelled node %.1f eps (1 + dt lam_max), largest %.3e",
    err_solve, max_solve
  );
  TEST_CHECK(err_step < 1.0e3);
  TEST_MSG(
    "step: largest difference of a relabelled node %.1f eps (1 + dt lam_max), largest %.3e",
    err_step, max_step
  );

  // the pair among N identical species
  double err_pair = 0.0, max_rest = 0.0;
  for (int in = 0; in < 2; ++in) {
    const int N = in == 0 ? 3 : 6;
    const double dt = 0.5, x = N * dt;
    const double theta = fluid_em_coupling_coll_theta(x);
    const double u_exact = (1.0 - (1.0 - theta) * x) / (1.0 + theta * x);
    for (int a = 0; a < N; ++a) {
      for (int b = 0; b < N; ++b) {
        if (a == b) {
          continue;
        }
        double mass[6], qbym[6] = {0.0}, rho[6], accel[18] = {0.0}, force[18] = {0.0};
        double mom[18] = {0.0}, eint[6], zero[3] = {0.0}, E[3] = {0.0}, avg[6][5], share[6][4];
        double K[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {{0.0}};
        const double *fric[GKYL_MAX_SPECIES] = {0};
        for (int s = 0; s < N; ++s) {
          mass[s] = rho[s] = 1.0;
          eint[s] = 1.5;
          for (int r = 0; r < N; ++r) {
            K[s][r] = r == s ? 0.0 : 1.0;
          }
        }
        mom[3 * a] = 1.0;
        mom[3 * b] = -1.0;
        fluid_em_coupling_coll_node_solve(
          N, mass, NULL, qbym, 1.0, true, dt, dt, 1.0, 1.0, 0.5, rho, accel, fric,
          (const double(*)[GKYL_MAX_SPECIES])K, force, zero, zero, zero, mom, eint, E, avg, share
        );
        err_pair = fmax(err_pair, fabs(mom[3 * a] - u_exact));
        err_pair = fmax(err_pair, fabs(mom[3 * b] + u_exact));
        for (int s = 0; s < N; ++s) {
          for (int d = 0; d < 3; ++d) {
            max_rest = (s == a || s == b) && d == 0 ? max_rest :
                                                      fmax(max_rest, fabs(mom[3 * s + d]));
          }
        }
      }
    }
  }
  TEST_CHECK(err_pair < 1.0e-14);
  TEST_MSG("pair among N identical species: error of its velocity %.3e", err_pair);
  TEST_CHECK(max_rest < 1.0e-15);
  TEST_MSG("pair among N identical species: largest velocity of the others %.3e", max_rest);
}

TEST_LIST = {
  {"energy", test_energy},
  {"transport_rhs", test_transport_rhs},
  {"neutral_with_charged", test_neutral_with_charged},
  {"ten_moment", test_ten_moment},
  {"collision", test_collision},
  {"collision_node_solve", test_collision_node_solve},
  {"collision_node_split_step", test_collision_node_split_step},
  {"collision_node_varying_steps", test_collision_node_varying_steps},
  {"collision_heat_capacity", test_collision_heat_capacity},
  {"collision_gas_gamma", test_collision_gas_gamma},
  {"collision_ohm", test_collision_ohm},
  {"collision_take_share", test_collision_take_share},
  {"collision_sweep_force", test_collision_sweep_force},
  {"collision_sweep_ramp", test_collision_sweep_ramp},
  {"collision_sweep_steps", test_collision_sweep_steps},
  {"collision_relabel", test_collision_relabel},
  {"sr_energy", test_sr_energy},
  {"gr_coupling", test_gr_coupling},
  {"gr_flat", test_gr_flat},
  {NULL, NULL}
};
