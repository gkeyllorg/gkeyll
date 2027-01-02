// Unit tests of the sources of the multi-fluid equations. They cover the implicit solve of the
// fluids with the electric field (gkyl_moment_em_coupling), the collisions in that solve, the share
// of the sweeps and the resistive layer.

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_fluid_em_coupling_coll_node.h>
#include <gkyl_fluid_em_coupling_node.h>
#include <gkyl_moment_em_coupling.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wv_euler.h>

// One cell with the arrays of two species and of the field.
struct cell {
  struct gkyl_rect_grid grid;
  struct gkyl_range range;
  struct gkyl_array *fluid[GKYL_MAX_SPECIES], *accel[GKYL_MAX_SPECIES], *p_rhs[GKYL_MAX_SPECIES],
    *nT[GKYL_MAX_SPECIES], *em, *current, *ext_em;
};

/**
 * Allocate an array of one cell, set to zero.
 *
 * @param ncomp Number of components.
 * @return New array.
 */
static struct gkyl_array *
cell_array(int ncomp)
{
  struct gkyl_array *arr = gkyl_array_new(GKYL_DOUBLE, ncomp, 1);
  memset(arr->data, 0, arr->size * arr->esznc);
  return arr;
}

/**
 * Initialize a cell of unit size with zeroed arrays.
 *
 * @param c Cell.
 * @param xc Coordinate of the center of the cell.
 */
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

/**
 * Release the arrays of a cell.
 *
 * @param c Cell.
 */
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

/**
 * Set the first components of an array of one cell.
 *
 * @param arr Array.
 * @param n Number of components to set.
 * @param vals Values.
 */
static void
cell_set(struct gkyl_array *arr, int n, const double *vals)
{
  memcpy(gkyl_array_fetch(arr, 0), vals, sizeof(double[n]));
}

/**
 * Advance the two species and the field of a cell by the implicit sources, without the share of the
 * sweeps.
 *
 * @param slvr Coupling updater.
 * @param c Cell.
 * @param t Time at the start of the update.
 * @param dt Time over which to apply the sources.
 * @param sigma Conductivity of the resistive layer (NULL for none).
 * @param part Part of the step that the update covers.
 */
static void
advance(
  const gkyl_moment_em_coupling *slvr, struct cell *c, double t, double dt,
  const struct gkyl_array *sigma, enum gkyl_moment_step_part part
)
{
  const struct gkyl_array *accel[GKYL_MAX_SPECIES] = {c->accel[0], c->accel[1]};
  const struct gkyl_array *p_rhs[GKYL_MAX_SPECIES] = {c->p_rhs[0], c->p_rhs[1]};
  const struct gkyl_array *nT[GKYL_MAX_SPECIES] = {c->nT[0], c->nT[1]};
  gkyl_moment_em_coupling_implicit_advance(
    slvr, t, dt, &c->range, c->fluid, accel, p_rhs, sigma, c->em, c->current, c->ext_em, nT, 0, part
  );
}

/**
 * Compute the energy of the two fluids and of the electric field of a cell.
 *
 * @param c Cell.
 * @param epsilon0 Permittivity of free space.
 * @return Total energy.
 */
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

/**
 * Check the energy of an electron-ion plasma with a neutral component of the drift. The solve
 * conserves the energy to round-off for any plasma and cyclotron frequency times dt, and it leaves
 * the internal energies unchanged.
 */
static void
test_energy(void)
{
  double epsilon0 = 0.5, mass[2] = {1.0 / 1836.2, 1.0}, charge[2] = {-1.0, 1.0};
  for (int k = 0; k < 5; ++k) {
    double dt = 1.0e-3 * pow(10.0, k); // omega_pe dt ranges from 0.06 to 600.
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

/**
 * Check that the transport terms add their whole rate to the momentum and to the energy of a
 * charged fluid and of a neutral fluid.
 */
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

/**
 * Check a neutral fluid next to a charged one. The neutral fluid feels the applied acceleration
 * only, and the charged fluid evolves as it does without the neutral one.
 */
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

/**
 * Check a ten-moment fluid in a strong magnetic field (Omega dt = 50) with relaxation. The
 * pressure tensor stays positive, keeps its trace and relaxes at the rate nu0 v_th.
 */
static void
test_ten_moment(void)
{
  struct cell c;
  cell_init(&c, 0.0);
  double nu0 = 0.3, dt = 0.5;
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
    .nu0 = nu0,
  };
  // The fluid is at rest with p = diag(4, 1, 1), and B is along x.
  cell_set(c.fluid[0], 10, (double[]){1.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 1.0, 0.0, 1.0});
  cell_set(c.em, 6, (double[]){0.0, 0.0, 0.0, 100.0, 0.0, 0.0});
  gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
  double aniso = 3.0;
  for (int n = 0; n < 10; ++n) {
    advance(slvr, &c, 0.0, dt, 0, 0);
    aniso *= exp(-nu0 * sqrt(2.0) * dt);
  }
  const double *f = gkyl_array_cfetch(c.fluid[0], 0);
  TEST_CHECK(gkyl_compare(f[4] + f[7] + f[9], 6.0, 1e-13));
  TEST_CHECK(gkyl_compare(f[4] - f[7], aniso, 1e-12));
  TEST_MSG("anisotropy %g, not %g", f[4] - f[7], aniso);
  TEST_CHECK(gkyl_compare(f[7], f[9], 1e-13));
  gkyl_moment_em_coupling_release(slvr);
  cell_release(&c);
}

/**
 * Check that the collisions conserve the momentum and the energy. A single step with nu dt > 1
 * damps the velocity difference as many small steps do.
 */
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
  // One step, and the same time in many steps.
  double du[2];
  for (int k = 0; k < 2; ++k) {
    struct gkyl_array *start[2] = {gkyl_array_clone(c.fluid[0]), gkyl_array_clone(c.fluid[1])};
    int nstep = k == 0 ? 1 : 64;
    for (int n = 0; n < nstep; ++n) {
      advance(slvr, &c, 0.0, 0.8 / nstep, 0, 0);
    }
    const double *fe = gkyl_array_cfetch(c.fluid[0], 0), *fi = gkyl_array_cfetch(c.fluid[1], 0);
    du[k] = fe[1] / fe[0] - fi[1] / fi[0];
    // The static field is zero and accelerates nothing.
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

/**
 * Check collisions of neutral Euler fluids at rest with unequal gas_gamma, which gives them
 * unequal heat capacities. Equal temperatures p/n stay equal to round-off over steps of any length.
 * Unequal temperatures relax to sum_s c_s n_s T_s / sum_s c_s n_s with c_s = 1/(gas_gamma_s - 1),
 * which conserves the energy to round-off. A heat capacity of 3/2 for both species would drive equal
 * temperatures apart.
 */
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
        // Ten steps of 0.1, then five stiff steps of 1e8.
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

/**
 * Draw a uniform random number.
 *
 * @param lo Lower bound.
 * @param hi Upper bound.
 * @return Random number in [lo, hi).
 */
static double
random_in(double lo, double hi)
{
  return lo + (hi - lo) * (rand() / (RAND_MAX + 1.0));
}

/**
 * Draw a random power of ten.
 *
 * @param lo Lower bound of the exponent.
 * @param hi Upper bound of the exponent.
 * @return 10 to a uniform random exponent in [lo, hi).
 */
static double
random_exp(double lo, double hi)
{
  return pow(10.0, random_in(lo, hi));
}

/**
 * Check the collision solve at a point for random fluids, fields, collision frequencies and forces
 * of the transport step. Without collisions it reproduces the solve without them. With collisions
 * it conserves the total energy and the momentum that the forces leave, and every internal energy
 * stays positive.
 */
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
    // Energy, with the work of the shared force, of the external field and of the current.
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

/**
 * Check Ohm's law. An applied current J drives the electric field to E = nu m_e/(n e^2) J, which
 * opposes J, for any collision frequency times the time step.
 */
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
    // The field grows to its value at the rate omega_p^2/nu, or it oscillates and decays at nu/2.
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

/**
 * Apply a sweep to one cell and take the share of its force. The sweep adds the force F to each
 * species over dt_sweep, with its work at the mean velocity. A trial sweep stores the force of the
 * share and leaves the fluids unchanged.
 *
 * @param slvr Coupling updater.
 * @param c Cell.
 * @param num Number of species.
 * @param fluid Fluid variables of each species.
 * @param fluid_old On output, the density and momentum of each species before the sweep.
 * @param share Share of the sweeps of each species.
 * @param F Force on each species along x, per unit volume.
 * @param dt_share Time step of the weights of the share.
 * @param dt_sweep Time that the sweep covers.
 * @param is_trial True for a trial sweep.
 * @return Work of the forces.
 */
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

/**
 * Check the share that a sweep gives up. A sweep that moves the mass of the species at their
 * velocities has no share in any frame. The shares of colliding species sum to zero. The sweep
 * conserves the energy of the cell, and the energy of each species changes by the impulse at the
 * velocity of the center of mass, so the internal energies change by the same amount in any frame.
 * The balance accumulates the impulse, and the share stores the force of the sweep. A trial sweep
 * stores the force only.
 */
static void
test_collision_take_share(void)
{
  enum { NUM = 3 };
  struct cell c;
  cell_init(&c, 0.0);
  struct gkyl_moment_em_coupling_inp inp = {.grid = &c.grid, .nfluids = NUM, .has_collision = true};
  const double mass[NUM] = {1.0, 4.0, 30.0}, K0[NUM][NUM] = {{0, 2, 0.5}, {2, 0, 1}, {0.5, 1, 0}};
  struct gkyl_array *fluid[GKYL_MAX_SPECIES], *fluid_old[GKYL_MAX_SPECIES],
    *share[GKYL_MAX_SPECIES];
  for (int s = 0; s < NUM; ++s) {
    inp.param[s] = (struct gkyl_moment_em_coupling_data){.type = GKYL_EQN_EULER, .mass = mass[s]};
    for (int r = 0; r < s; ++r) {
      inp.nu_base[s][r] = inp.nu_base[r][s] = 3.0 * K0[s][r] / (mass[s] * mass[r]);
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
    // Densities after the sweep, its force on each species and the velocities before it.
    const double rho_new[NUM] = {1.2, 3.1, 29.0}, F[NUM] = {0.4, -0.1, 0.25};
    const double u_old[NUM] = {V + 0.01, V - 0.02, V + 0.005};
    double rates_taken[NUM] = {0.0};
    for (int moves = 0; moves < 3; ++moves) {
      // Case 0 moves the mass at the velocities before the sweep. Case 1 adds the force. Case 2
      // repeats case 1 as a trial sweep.
      bool is_trial = moves == 2;
      double eint[NUM], energy[NUM], imp_sum = 0.0, de_sum = 0.0, rho = 0.0, mom = 0.0;
      for (int s = 0; s < NUM; ++s) {
        double *f = gkyl_array_fetch(fluid[s], 0), *f_old = gkyl_array_fetch(fluid_old[s], 0);
        f_old[0] = mass[s];
        f_old[1] = mass[s] * u_old[s];
        f_old[2] = f_old[3] = 0.0;
        // The mass moves at the velocity before the sweep, and the force adds to its momentum.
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
        // A trial sweep leaves the fluids and the balance unchanged and stores the force of case 1.
        max_trial = fmax(max_trial, fabs(f[4] - energy[s]) + fabs(sh[0] - 0.5) + fabs(sh[1]));
        max_trial = fmax(max_trial, fabs(f[1] - rho_new[s] * u_old[s] - dt * F[s]));
        max_trial = fmax(max_trial, fabs(sh[3] - rates_taken[s]));
      }
      for (int s = 0; s < (is_trial ? 0 : NUM); ++s) {
        const double *f = gkyl_array_cfetch(fluid[s], 0), *sh = gkyl_array_cfetch(share[s], 0);
        double imp = sh[0] - 0.5;
        imp_sum += imp;
        de_sum += f[4] - energy[s];
        // The impulse left the momentum, with its energy at the velocity of the center of mass.
        double m_before = rho_new[s] * u_old[s] + (moves ? dt * F[s] : 0.0);
        max_acc = fmax(max_acc, fabs(m_before - f[1] - imp) + fabs(sh[1]) + fabs(sh[2]));
        // The stored force is that of the sweep. Its y component is a common acceleration of the
        // species, which has no share.
        double force[3] = {moves ? F[s] : 0.0, 0.1 * rho_new[s] / dt, 0.0};
        max_rate =
          fmax(max_rate, fabs(sh[3] - force[0]) + fabs(sh[4] - force[1]) + fabs(sh[5] - force[2]));
        rates_taken[s] = sh[3];
        max_energy = fmax(max_energy, fabs(f[4] - energy[s] + imp * mom / rho));
        double eint_new = f[4] - 0.5 * (f[1] * f[1] + f[2] * f[2] + f[3] * f[3]) / f[0];
        if (moves) {
          deint[frame][s] = eint_new - eint[s];
          // Heat of the relative motion, imp (u_mid - u_com), with u_mid between the old and the new
          // velocity.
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
  // The tolerance covers the round-off of energies of up to 7e2 in the moving frame.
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
  // The tolerance covers the round-off of momenta of up to 2e2 in the moving frame.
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

// State of the steps of the two splits of the sources and the sweeps on one cell. The solve covers
// a whole step between two half sweeps, or half a step on each side of two half sweeps. A step has
// the size dt, which the caller may change between steps. It starts at the time t and advances it.
struct sweep_split {
  const gkyl_moment_em_coupling *slvr; // Coupling updater.
  const struct cell *c; // Cell.
  int num; // Number of species.
  struct gkyl_array **fluid, **fluid_old, **share; // Fluids, their old values and their shares.
  const struct gkyl_array **accel, **p_rhs, **nT; // Sources of the species, all zero.
  bool is_middle; // True if the solve is in the middle of the sweeps.
  double dt, t, work; // Step size, time and accumulated work of the forces.
};

/**
 * Take one step of the split of the sources and the sweeps on one cell. The first step of the split
 * with the sources outside starts with a trial sweep.
 *
 * @param sp State of the split.
 * @param n Index of the step.
 * @param force Function that returns the force of the sweeps on each species at a time.
 * @param flow_mid On output, the flows in the middle of the step (NULL to skip).
 */
static void
sweep_split_step(struct sweep_split *sp, int n, void (*force)(double t, double *F), double *flow_mid)
{
  double dt = sp->dt, t = sp->t, F[GKYL_MAX_SPECIES];
  if (n == 0 && !sp->is_middle) {
    // The trial sweep stores the force of a whole sweep for the first solve.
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
  // The split with the sources in the middle is H(dt/2) S(dt) H(dt/2). The split with the
  // sources outside is S(dt/2) H(dt/2) H(dt/2) S(dt/2). The flows in the middle are those after
  // the first solve and the sweep that follows it.
  int num_parts = sp->is_middle ? 3 : 4, mid_part = sp->is_middle ? 2 : 1;
  for (int part = 0; part < num_parts; ++part) {
    bool is_solve = sp->is_middle ? part == 1 : part == 0 || part == 3;
    if (is_solve) {
      enum gkyl_moment_step_part step_part =
        sp->is_middle ? GKYL_MOMENT_STEP_WHOLE :
                        (part == 0 ? GKYL_MOMENT_STEP_FIRST_HALF : GKYL_MOMENT_STEP_SECOND_HALF);
      gkyl_moment_em_coupling_implicit_advance(
        sp->slvr, part == 3 ? t + 0.5 * dt : t, sp->is_middle ? dt : 0.5 * dt, &sp->c->range,
        sp->fluid, sp->accel, sp->p_rhs, 0, 0, 0, 0, sp->nT, sp->share, step_part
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

// Constant forces of the sweeps on three species, which sum to zero.
static const double sweep_force_F[3] = {1.0e-3, -4.0e-3, 3.0e-3};

/**
 * Return the constant forces of the sweeps.
 *
 * @param t Time.
 * @param F On output, the force on each species.
 */
static void
sweep_force_const(double t, double *F)
{
  for (int s = 0; s < 3; ++s) {
    F[s] = sweep_force_F[s];
  }
}

/**
 * Check the balance of the friction with forces of the sweeps. The forces act on three species
 * that collide at rates that differ by orders of magnitude, and they have no net force. In the
 * middle of the sweeps the friction balances the forces for any collision frequency. The balance is
 * exact with the solve of a whole step in the middle of the sweeps and holds within a few percent
 * with half a solve on each side. The momenta sum to zero, and the energy changes by the work of the
 * forces.
 */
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
      struct gkyl_array *fluid[GKYL_MAX_SPECIES], *zero[GKYL_MAX_SPECIES], *zero5[GKYL_MAX_SPECIES],
        *fluid_old[GKYL_MAX_SPECIES], *share[GKYL_MAX_SPECIES];
      const struct gkyl_array *accel[GKYL_MAX_SPECIES], *p_rhs[GKYL_MAX_SPECIES],
        *nT[GKYL_MAX_SPECIES];
      double *f[NUM], energy = 0.0, mom = 0.0;
      for (int s = 0; s < NUM; ++s) {
        inp.param[s] =
          (struct gkyl_moment_em_coupling_data){.type = GKYL_EQN_EULER, .mass = mass[s]};
        for (int r = 0; r < s; ++r) {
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
        // The share that the solves have not given back is part of the momentum of the species.
        const double *sh = gkyl_array_cfetch(share[s], 0);
        mom += f[s][1] + sh[0];
        energy += f[s][4];
      }
      // With the sources outside, the part of the forces that stays in the sweeps leaves a splitting
      // error between steps (8e-4 at nu dt = 0.1 and 1).
      TEST_CHECK(err < (is_middle ? 1e-8 : 1e-3));
      TEST_MSG(
        "middle %d, nu dt %g: error of the balance of friction and forces %g", is_middle, nu * dt,
        err
      );
      TEST_CHECK(fabs(mom) < 1e-12);
      // The tolerance covers the round-off of the internal energies (1.5 each) over up to 1e4 steps.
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

/**
 * Compute the error of the balance of the friction with the forces of the sweeps.
 *
 * @param num Number of species.
 * @param nu Scale of the collision frequencies.
 * @param K0 Exchange coefficients of the pairs at nu = 1.
 * @param flow Flow of each species in the middle of the sweeps of a step.
 * @return Largest relative error over the species.
 */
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

/**
 * Check the forces of test_collision_sweep_force with a time step that changes by up to a factor
 * of 100 from one step to the next. The solves give the share back at the rate at which the sweeps
 * of the same step take it, for any sequence of steps. In the middle of the sweeps of every step
 * the friction then balances the forces as at a constant step. The balance is exact with the solve
 * in the middle. With the solve outside it holds within twice the splitting error of the part of
 * the forces that stays in the sweeps, up to 2 percent near nu dt = 1. A solve that gave back the
 * impulse of the last sweep over its own step would miss the balance by the ratio of the steps. A
 * solve that gave back the share with the projector of the step before would miss the modes that
 * are stiff at one step and not at the other. The momenta with the balance of the share sum to
 * zero, and the energy changes by the work of the forces.
 */
static void
test_collision_sweep_steps(void)
{
  enum { NUM = 3, NUM_DT = 12, NUM_DT_CONST = 6 };
  const double mass[NUM] = {1.0, 25.0, 60.0};
  const double K0[NUM][NUM] = {{0.0, 1.0, 0.03}, {1.0, 0.0, 2.0}, {0.03, 2.0, 0.0}};
  const double dts[NUM_DT] = {1.0, 1.0, 0.5, 1.0, 0.1, 0.1, 1.0, 0.01, 1.0, 0.3, 0.7, 1.0};
  const double dts_const[NUM_DT_CONST] = {1.0, 0.5, 0.1, 0.01, 0.3, 0.7};
  for (int is_middle = 0; is_middle < 2; ++is_middle) {
    // test_collision_sweep_force covers nu = 0.1 at a constant step.
    for (int k = 1; k < 7; ++k) {
      double nu = 0.1 * pow(10.0, k);
      // The plasma relaxes for a time of 100 + 1000/nu. With the sources outside, steps > 0 runs
      // one of the constant steps for the reference error. steps = 0 runs the first step and then the
      // sequence of steps twice.
      double err_const = 0.0, err_steps = 0.0;
      for (int steps = (is_middle ? 0 : NUM_DT_CONST); steps >= 0; --steps) {
        struct cell c;
        cell_init(&c, 0.0);
        struct gkyl_moment_em_coupling_inp inp = {
          .grid = &c.grid,
          .nfluids = NUM,
          .has_collision = true,
        };
        struct gkyl_array *fluid[GKYL_MAX_SPECIES], *zero[GKYL_MAX_SPECIES],
          *zero5[GKYL_MAX_SPECIES], *fluid_old[GKYL_MAX_SPECIES], *share[GKYL_MAX_SPECIES];
        const struct gkyl_array *accel[GKYL_MAX_SPECIES], *p_rhs[GKYL_MAX_SPECIES],
          *nT[GKYL_MAX_SPECIES];
        double *f[NUM], energy = 0.0, mom = 0.0;
        for (int s = 0; s < NUM; ++s) {
          inp.param[s] =
            (struct gkyl_moment_em_coupling_data){.type = GKYL_EQN_EULER, .mass = mass[s]};
          // We set each pair once. The compiler may round the two orders of the product differently.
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
        // With the sources outside we compare with the largest error at a constant step of the
        // sequence. The transients of the changes of step reach twice that error. In the middle the
        // bound is round-off, for relative flows of 1e-3/nu.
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

/**
 * Return forces of the sweeps on two species that grow in time and sum to zero.
 *
 * @param t Time.
 * @param F On output, the force on each species.
 */
static void
sweep_force_ramp(double t, double *F)
{
  F[0] = 1.0e-3 * (1.0 + t);
  F[1] = -F[0];
}

/**
 * Check a force of the sweeps that grows in time on a stiff pair. At the end of each step the
 * relative flow is the balance F/K of the friction with the force, at a time that lags by a few
 * steps, because the solves take the force of the sweeps before them. The flow then misses F/K by
 * O(dt (dF/dt)/K), which vanishes as the collisions grow at a fixed step, for both splits. A solve
 * that took the share of the next sweeps from the force of the last ones would miss it by
 * (dt^2/8) dF/dt (1/rho_1 + 1/rho_2) = 4.7e-5 at any collision frequency.
 */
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
      struct gkyl_array *fluid[GKYL_MAX_SPECIES], *zero[GKYL_MAX_SPECIES], *zero5[GKYL_MAX_SPECIES],
        *fluid_old[GKYL_MAX_SPECIES], *share[GKYL_MAX_SPECIES];
      const struct gkyl_array *accel[GKYL_MAX_SPECIES], *p_rhs[GKYL_MAX_SPECIES],
        *nT[GKYL_MAX_SPECIES];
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
      // Error in units of the lag of one step, dt (dF/dt)/K.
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

// Two colliding Euler species of the Spitzer test.
static const double spitzer_mass[2] = {0.01, 1.0}, spitzer_dens[2] = {2.0, 0.5};
static const double spitzer_u[2] = {0.3, -0.05}, spitzer_gas_gamma[2] = {5.0 / 3.0, 1.4};

/**
 * Take one source step of the two species of the Spitzer test, with a static field.
 *
 * @param temp Temperature of each species at the start of the step.
 * @param nu_base Scaling factor of the collision frequencies.
 * @param is_spitzer True if the pair has Spitzer frequencies.
 * @param dt Time step.
 * @param fluid On output, fluid variables of each species after the step.
 * @return Total energy after the step minus total energy before it.
 */
static double
spitzer_step(const double *temp, double nu_base, bool is_spitzer, double dt, double fluid[2][5])
{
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
  struct gkyl_wv_eqn *eqn[2];
  for (int s = 0; s < 2; ++s) {
    eqn[s] = gkyl_wv_euler_new(spitzer_gas_gamma[s], false);
    inp.param[s] = (struct gkyl_moment_em_coupling_data){
      .type = GKYL_EQN_EULER,
      .charge = s == 0 ? -1.0 : 1.0,
      .mass = spitzer_mass[s],
      .equation = eqn[s],
    };
    double rho = spitzer_mass[s] * spitzer_dens[s];
    double en = spitzer_dens[s] * temp[s] / (spitzer_gas_gamma[s] - 1.0) +
                0.5 * rho * spitzer_u[s] * spitzer_u[s];
    cell_set(c.fluid[s], 5, (double[]){rho, rho * spitzer_u[s], 0.0, 0.0, en});
  }
  inp.nu_base[0][1] = inp.nu_base[1][0] = nu_base;
  inp.nu_is_spitzer[0][1] = inp.nu_is_spitzer[1][0] = is_spitzer;
  gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);
  double en0 = total_energy(&c, 1.0);
  advance(slvr, &c, 0.0, dt, 0, GKYL_MOMENT_STEP_FIRST_HALF);
  double en1 = total_energy(&c, 1.0);
  for (int s = 0; s < 2; ++s) {
    memcpy(fluid[s], gkyl_array_cfetch(c.fluid[s], 0), sizeof(double[5]));
    gkyl_wv_eqn_release(eqn[s]);
  }
  gkyl_moment_em_coupling_release(slvr);
  cell_release(&c);
  return en1 - en0;
}

/**
 * Compute the Spitzer factor 1/(vtsq_0 + vtsq_1)^(3/2) of the two species of the Spitzer test,
 * with vtsq = T/m.
 *
 * @param temp Temperature of each species.
 * @return Spitzer factor, or 0 without thermal speed.
 */
static double
spitzer_factor(const double *temp)
{
  double vtsq_sum = temp[0] / spitzer_mass[0] + temp[1] / spitzer_mass[1];
  return vtsq_sum > 0.0 ? 1.0 / (vtsq_sum * sqrt(vtsq_sum)) : 0.0;
}

/**
 * Check the Spitzer scaling of the exchange coefficient of two colliding Euler species. With
 * nu_is_spitzer the coefficient is K = nu_base rho_0 rho_1/(vtsq_0 + vtsq_1)^(3/2), with
 * vtsq = T/m at the middle of the step. A first solve with the temperatures at the start of the
 * step gives the temperatures at the middle. The step with Spitzer frequencies equals a step with
 * the constant coefficient of those temperatures. The collisions conserve the momentum and the
 * energy.
 */
static void
test_collision_spitzer(void)
{
  const double nu_base = 0.9, dt = 0.25;
  for (int k = 0; k < 4; ++k) {
    // Temperatures of the two species. The last case has no thermal speed and no collisions.
    const double temp[4][2] = {{0.02, 0.5}, {0.08, 2.0}, {0.5, 0.02}, {0.0, 0.0}};
    double fluid[2][5], fluid_first[2][5], fluid_ref[2][5];
    double en_change = spitzer_step(temp[k], nu_base, true, dt, fluid);

    // The first solve and the step at the temperatures of the middle, with constant coefficients.
    spitzer_step(temp[k], nu_base * spitzer_factor(temp[k]), false, dt, fluid_first);
    double temp_mid[2], rho[2], mom0 = 0.0, en0 = 0.0;
    for (int s = 0; s < 2; ++s) {
      const double *f = fluid_first[s];
      double pressure = (spitzer_gas_gamma[s] - 1.0) * (f[4] - 0.5 * f[1] * f[1] / f[0]);
      temp_mid[s] = 0.5 * (temp[k][s] + pressure / spitzer_dens[s]);
      rho[s] = spitzer_mass[s] * spitzer_dens[s];
      mom0 += rho[s] * spitzer_u[s];
      en0 += spitzer_dens[s] * temp[k][s] / (spitzer_gas_gamma[s] - 1.0) +
             0.5 * rho[s] * spitzer_u[s] * spitzer_u[s];
    }
    double K = nu_base * spitzer_factor(temp_mid) * rho[0] * rho[1];
    spitzer_step(temp[k], nu_base * spitzer_factor(temp_mid), false, dt, fluid_ref);

    // The step is time centered for x < 1.
    double x = K * (1.0 / rho[0] + 1.0 / rho[1]) * dt;
    double du_exact = (spitzer_u[0] - spitzer_u[1]) * (1.0 - 0.5 * x) / (1.0 + 0.5 * x);
    double du = fluid[0][1] / fluid[0][0] - fluid[1][1] / fluid[1][0];
    TEST_CHECK(x < 1.0);
    TEST_CHECK(gkyl_compare(du, du_exact, 1e-12));
    TEST_MSG("case %d: velocity difference %.16g, not %.16g (x = %g)", k, du, du_exact, x);
    for (int s = 0; s < 2; ++s) {
      TEST_CHECK(gkyl_compare(fluid[s][1], fluid_ref[s][1], 1e-12));
      TEST_CHECK(gkyl_compare(fluid[s][4], fluid_ref[s][4], 1e-12));
      TEST_MSG("case %d, species %d: energy %.16g, not %.16g", k, s, fluid[s][4], fluid_ref[s][4]);
    }
    // The rates of the middle differ from those of the start of the step.
    if (k == 0) {
      double du_first =
        fluid_first[0][1] / fluid_first[0][0] - fluid_first[1][1] / fluid_first[1][0];
      TEST_CHECK(fabs(du - du_first) > 1e-5);
    }
    TEST_CHECK(gkyl_compare(fluid[0][1] + fluid[1][1], mom0, 1e-13));
    TEST_CHECK(fabs(en_change) < 1e-13 * en0);
    TEST_MSG("case %d: energy changes by %g of %g", k, en_change, en0);
  }
}

/**
 * Check the resistive layer of the field solve without charged species. The conductivity sigma
 * damps the electric field by the factor exp(-sigma dt/epsilon0) per step. With an applied
 * current J the field relaxes to the steady state E = -J/sigma, which the step reproduces for any
 * sigma dt.
 */
static void
test_resistive_layer_field(void)
{
  const double epsilon0 = 2.0, E0[3] = {1.0, -2.0, 0.5}, J[3] = {0.3, 0.1, -0.7};
  for (int k = 0; k < 4; ++k) {
    double sigma = 0.05 * pow(20.0, k), dt = 0.4;
    struct cell c;
    cell_init(&c, 0.0);
    struct gkyl_moment_em_coupling_inp inp = {
      .grid = &c.grid,
      .nfluids = 0,
      .epsilon0 = epsilon0,
      .mu0 = 1.0,
      .has_resistive_layer_sources = true,
    };
    struct gkyl_array *sigma_arr = cell_array(1);
    cell_set(sigma_arr, 1, (double[]){sigma});
    gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);

    // Decay of the field without a current.
    cell_set(c.em, 6, (double[]){E0[0], E0[1], E0[2], 0.3, -0.2, 0.9});
    advance(slvr, &c, 0.0, dt, sigma_arr, GKYL_MOMENT_STEP_FIRST_HALF);
    const double *em = gkyl_array_cfetch(c.em, 0);
    for (int d = 0; d < 3; ++d) {
      TEST_CHECK(gkyl_compare(em[d], E0[d] * exp(-sigma * dt / epsilon0), 1e-13));
      TEST_MSG("sigma %g: E[%d] = %.16g", sigma, d, em[d]);
    }
    TEST_CHECK(em[3] == 0.3 && em[4] == -0.2 && em[5] == 0.9);

    // Steady state with an applied current. Each step removes the fraction 1 - exp(-sigma
    // dt/epsilon0) of the distance to it.
    cell_set(c.current, 3, J);
    int num_steps = (int)ceil(40.0 * epsilon0 / (sigma * dt));
    for (int n = 0; n < num_steps; ++n) {
      advance(slvr, &c, n * dt, dt, sigma_arr, n % 2);
    }
    for (int d = 0; d < 3; ++d) {
      TEST_CHECK(gkyl_compare(em[d], -J[d] / sigma, 1e-12));
      TEST_MSG("sigma %g: E[%d] = %.16g, not %.16g", sigma, d, em[d], -J[d] / sigma);
    }

    gkyl_moment_em_coupling_release(slvr);
    gkyl_array_release(sigma_arr);
    cell_release(&c);
  }
}

/**
 * Check the resistive layer of the solve of an electron-ion plasma with the electric field. A
 * zero conductivity gives the result of the solve without a layer, bit for bit. A positive
 * conductivity never increases the energy of the fluids and the field, and leaves the internal
 * energies unchanged. A large conductivity removes the electric field.
 */
static void
test_resistive_layer_plasma(void)
{
  const double epsilon0 = 1.0, mass[2] = {0.04, 1.0}, charge[2] = {-1.0, 1.0};
  const double internal[2] = {0.7, 0.4};
  // Conductivities. The first two cases compare a zero conductivity with no layer.
  const double sigmas[5] = {0.0, 0.0, 0.3, 30.0, 1.0e8};
  double first[2][5], first_em[6];
  for (int k = 0; k < 5; ++k) {
    double dt = 0.7;
    struct cell c;
    cell_init(&c, 0.0);
    struct gkyl_moment_em_coupling_inp inp = {
      .grid = &c.grid,
      .nfluids = 2,
      .epsilon0 = epsilon0,
      .mu0 = 1.0,
      .has_resistive_layer_sources = k > 0,
    };
    for (int s = 0; s < 2; ++s) {
      inp.param[s] = (struct gkyl_moment_em_coupling_data){
        .type = GKYL_EQN_EULER,
        .charge = charge[s],
        .mass = mass[s],
      };
      double rho = mass[s], v[3] = {0.1 - 0.3 * s, 0.05, -0.2 + 0.1 * s};
      double en = internal[s] + 0.5 * rho * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
      cell_set(c.fluid[s], 5, (double[]){rho, rho * v[0], rho * v[1], rho * v[2], en});
    }
    cell_set(c.em, 6, (double[]){0.3, -0.1, 0.2, 0.6, 1.0, -0.4});
    struct gkyl_array *sigma_arr = cell_array(1);
    cell_set(sigma_arr, 1, (double[]){sigmas[k]});
    gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);

    double en_old = total_energy(&c, epsilon0), en_incr = 0.0;
    for (int n = 0; n < 50; ++n) {
      advance(slvr, &c, n * dt, dt, k > 0 ? sigma_arr : 0, n % 2);
      double en = total_energy(&c, epsilon0);
      en_incr = fmax(en_incr, (en - en_old) / en_old);
      en_old = en;
    }
    TEST_CHECK(en_incr < 1e-13);
    TEST_MSG("sigma %g: the energy grew by the fraction %g in a step", sigmas[k], en_incr);
    const double *em = gkyl_array_cfetch(c.em, 0);
    for (int s = 0; s < 2; ++s) {
      const double *f = gkyl_array_cfetch(c.fluid[s], 0);
      double in = f[4] - 0.5 * (f[1] * f[1] + f[2] * f[2] + f[3] * f[3]) / f[0];
      TEST_CHECK(gkyl_compare(in, internal[s], 1e-10));
      TEST_MSG("sigma %g: internal energy of species %d %g", sigmas[k], s, in);
      if (k == 0) {
        memcpy(first[s], f, sizeof(first[s]));
      } else if (k == 1) {
        TEST_CHECK(memcmp(first[s], f, sizeof(first[s])) == 0);
        TEST_MSG("species %d with a zero conductivity differs from that without a layer", s);
      }
    }
    if (k == 0) {
      memcpy(first_em, em, sizeof(first_em));
    } else if (k == 1) {
      TEST_CHECK(memcmp(first_em, em, sizeof(first_em)) == 0);
    } else if (k == 4) {
      for (int d = 0; d < 3; ++d) {
        TEST_CHECK(fabs(em[d]) < 1e-6);
        TEST_MSG("sigma %g: E[%d] = %g", sigmas[k], d, em[d]);
      }
    }

    gkyl_moment_em_coupling_release(slvr);
    gkyl_array_release(sigma_arr);
    cell_release(&c);
  }
}

#ifdef GKYL_HAVE_CUDA

/**
 * Copy the first arrays of a list to new arrays on the device.
 *
 * @param num Number of arrays.
 * @param ho Arrays on the host.
 * @param dev On output, new arrays on the device.
 */
static void
dev_clone(int num, struct gkyl_array *const *ho, struct gkyl_array **dev)
{
  for (int i = 0; i < num; ++i) {
    dev[i] = gkyl_array_cu_dev_new(GKYL_DOUBLE, ho[i]->ncomp, ho[i]->size);
    gkyl_array_copy(dev[i], ho[i]);
  }
}

/**
 * Compare arrays on the device with arrays on the host and release the arrays on the device.
 *
 * @param num Number of arrays.
 * @param ho Arrays on the host.
 * @param dev Arrays on the device.
 * @param name Name of the arrays in the message of a failed check.
 */
static void
dev_check_release(int num, struct gkyl_array *const *ho, struct gkyl_array **dev, const char *name)
{
  for (int i = 0; i < num; ++i) {
    struct gkyl_array *back = gkyl_array_new(GKYL_DOUBLE, ho[i]->ncomp, ho[i]->size);
    gkyl_array_copy(back, dev[i]);
    const double *d0 = ho[i]->data, *d1 = back->data;
    // Entries that cancel to far below the size of the array differ by round-off of that size.
    double scale = 0.0;
    for (size_t k = 0; k < ho[i]->size * ho[i]->ncomp; ++k) {
      scale = fmax(scale, fabs(d0[k]));
    }
    for (size_t k = 0; k < ho[i]->size * ho[i]->ncomp; ++k) {
      TEST_CHECK(fabs(d0[k] - d1[k]) <= 1e-12 * scale);
      TEST_MSG("%s %d, entry %zu: host %.16g, device %.16g", name, i, k, d0[k], d1[k]);
    }
    gkyl_array_release(back);
    gkyl_array_release(dev[i]);
  }
}

/**
 * Check that the device updater advances a block of cells with distinct states as the host
 * updater does, in the two halves of a step and with a resistive layer.
 *
 * @param has_collision True for Euler species with collisions and the share of the sweeps. False
 *   for species without collisions, of which the third is a ten-moment species.
 * @param nfluids Number of fluid species, at most 5.
 */
static void
dev_matches_host(bool has_collision, int nfluids)
{
  TEST_CASE_("%d species", nfluids);
  enum { NCELL = 24 };
  double lower[1] = {0.0}, upper[1] = {1.0};
  int cells[1] = {NCELL}, lo[1] = {1}, up[1] = {NCELL};
  struct gkyl_rect_grid grid;
  struct gkyl_range range;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);
  gkyl_range_init(&range, 1, lo, up);

  // The last of five species is neutral.
  const double mass[5] = {0.04, 1.0, 2.0, 4.0, 0.5}, charge[5] = {-1.0, 1.0, 1.0, 2.0, 0.0};
  bool is_ten_moment[5] = {false, false, !has_collision, false, false};
  struct gkyl_moment_em_coupling_inp inp = {
    .grid = &grid,
    .nfluids = nfluids,
    .epsilon0 = 1.0,
    .mu0 = 1.0,
    .t_ramp_E = 2.0,
    .t_ramp_curr = 3.0,
    .has_collision = has_collision,
    .has_resistive_layer_sources = true,
  };
  for (int s = 0; s < nfluids; ++s) {
    inp.param[s] = (struct gkyl_moment_em_coupling_data){
      .type = is_ten_moment[s] ? GKYL_EQN_TEN_MOMENT : GKYL_EQN_EULER,
      .charge = charge[s],
      .mass = mass[s],
      .nu0 = 0.3,
    };
  }
  // Every pair collides. The first pair has a Spitzer frequency.
  for (int s = 0; s < (has_collision ? nfluids : 0); ++s) {
    for (int r = 0; r < s; ++r) {
      inp.nu_base[s][r] = inp.nu_base[r][s] = 0.7 / (s + r);
      inp.nu_is_spitzer[s][r] = inp.nu_is_spitzer[r][s] = s == 1;
    }
  }
  gkyl_moment_em_coupling *slvr_ho = gkyl_moment_em_coupling_new(inp);
  inp.use_gpu = true;
  gkyl_moment_em_coupling *slvr_dev = gkyl_moment_em_coupling_new(inp);

  struct gkyl_array *fluid[GKYL_MAX_SPECIES], *fluid_old[GKYL_MAX_SPECIES];
  struct gkyl_array *accel[GKYL_MAX_SPECIES], *p_rhs[GKYL_MAX_SPECIES], *share[GKYL_MAX_SPECIES];
  // The updaters have no density and temperature sources. The host updater fetches their cells.
  struct gkyl_array *nT[GKYL_MAX_SPECIES];
  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8, NCELL);
  struct gkyl_array *current = gkyl_array_new(GKYL_DOUBLE, 3, NCELL);
  struct gkyl_array *ext_em = gkyl_array_new(GKYL_DOUBLE, 6, NCELL);
  struct gkyl_array *sigma = gkyl_array_new(GKYL_DOUBLE, 1, NCELL);
  for (int s = 0; s < nfluids; ++s) {
    fluid[s] = gkyl_array_new(GKYL_DOUBLE, is_ten_moment[s] ? 10 : 5, NCELL);
    fluid_old[s] = gkyl_array_new(GKYL_DOUBLE, is_ten_moment[s] ? 10 : 5, NCELL);
    accel[s] = gkyl_array_new(GKYL_DOUBLE, 3, NCELL);
    p_rhs[s] = gkyl_array_new(GKYL_DOUBLE, is_ten_moment[s] ? 10 : 5, NCELL);
    share[s] = gkyl_array_new(GKYL_DOUBLE, 6, NCELL);
    nT[s] = gkyl_array_new(GKYL_DOUBLE, 2, NCELL);
    gkyl_array_clear(p_rhs[s], 0.0);
    gkyl_array_clear(nT[s], 0.0);
  }

  // The states, the fields and the conductivity vary from cell to cell. The conductivity runs
  // from zero to a value with sigma dt/epsilon0 far above one.
  srand(7);
  for (int i = 0; i < NCELL; ++i) {
    for (int s = 0; s < nfluids; ++s) {
      double rho = mass[s] * random_in(0.5, 2.0), v[3], pr = random_in(0.2, 1.5);
      for (int d = 0; d < 3; ++d) {
        v[d] = random_in(-0.4, 0.4);
      }
      double *f = gkyl_array_fetch(fluid[s], i), *f_old = gkyl_array_fetch(fluid_old[s], i);
      f[0] = rho;
      for (int d = 0; d < 3; ++d) {
        f[1 + d] = rho * v[d];
      }
      if (!is_ten_moment[s]) {
        f[4] = 1.5 * pr + 0.5 * rho * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
      } else {
        // An anisotropic pressure tensor with small off-diagonal entries.
        double p[6] = {pr, 0.05 * pr, -0.03 * pr, 0.7 * pr, 0.02 * pr, 1.2 * pr};
        f[4] = p[0] + rho * v[0] * v[0];
        f[5] = p[1] + rho * v[0] * v[1];
        f[6] = p[2] + rho * v[0] * v[2];
        f[7] = p[3] + rho * v[1] * v[1];
        f[8] = p[4] + rho * v[1] * v[2];
        f[9] = p[5] + rho * v[2] * v[2];
      }
      // The state before the sweep has the same density and another momentum.
      memcpy(f_old, f, sizeof(double[fluid[s]->ncomp]));
      for (int d = 0; d < 3; ++d) {
        f_old[1 + d] += rho * random_in(-0.05, 0.05);
        ((double *)gkyl_array_fetch(accel[s], i))[d] = random_in(-0.1, 0.1);
      }
      double *sh = gkyl_array_fetch(share[s], i);
      for (int d = 0; d < 6; ++d) {
        sh[d] = (s == 0 ? 1.0 : -1.0) * 1.0e-3 * (d + 1 + i);
      }
    }
    double *em_d = gkyl_array_fetch(em, i), *ext_d = gkyl_array_fetch(ext_em, i);
    for (int d = 0; d < 6; ++d) {
      em_d[d] = random_in(-1.0, 1.0);
      ext_d[d] = random_in(-0.3, 0.3);
    }
    em_d[6] = em_d[7] = 0.0;
    for (int d = 0; d < 3; ++d) {
      ((double *)gkyl_array_fetch(current, i))[d] = random_in(-0.2, 0.2);
    }
    ((double *)gkyl_array_fetch(sigma, i))[0] = i == 0 ? 0.0 : pow(10.0, -2.0 + 6.0 * i / NCELL);
  }

  struct gkyl_array *fluid_dev[GKYL_MAX_SPECIES], *fluid_old_dev[GKYL_MAX_SPECIES];
  struct gkyl_array *accel_dev[GKYL_MAX_SPECIES], *p_rhs_dev[GKYL_MAX_SPECIES];
  struct gkyl_array *share_dev[GKYL_MAX_SPECIES], *em_dev, *current_dev, *ext_em_dev, *sigma_dev;
  dev_clone(nfluids, fluid, fluid_dev);
  dev_clone(nfluids, fluid_old, fluid_old_dev);
  dev_clone(nfluids, accel, accel_dev);
  dev_clone(nfluids, p_rhs, p_rhs_dev);
  dev_clone(nfluids, share, share_dev);
  dev_clone(1, &em, &em_dev);
  dev_clone(1, &current, &current_dev);
  dev_clone(1, &ext_em, &ext_em_dev);
  dev_clone(1, &sigma, &sigma_dev);

  double mom_init[GKYL_MAX_SPECIES];
  for (int s = 0; s < nfluids; ++s) {
    mom_init[s] = ((const double *)gkyl_array_cfetch(fluid[s], 0))[1];
  }

  // A sweep gives up its share, and the two halves of a step solve the sources.
  double dt = 0.7;
  if (has_collision) {
    gkyl_moment_em_coupling_take_share(
      slvr_ho, &range, dt, dt, false, fluid, (const struct gkyl_array **)fluid_old, share
    );
    gkyl_moment_em_coupling_take_share(
      slvr_dev, &range, dt, dt, false, fluid_dev, (const struct gkyl_array **)fluid_old_dev,
      share_dev
    );
  }
  enum gkyl_moment_step_part parts[2] = {GKYL_MOMENT_STEP_FIRST_HALF, GKYL_MOMENT_STEP_SECOND_HALF};
  for (int k = 0; k < 2; ++k) {
    gkyl_moment_em_coupling_implicit_advance(
      slvr_ho, 0.5, 0.5 * dt, &range, fluid, (const struct gkyl_array **)accel,
      (const struct gkyl_array **)p_rhs, sigma, em, current, ext_em, (const struct gkyl_array **)nT,
      has_collision ? share : 0, parts[k]
    );
    gkyl_moment_em_coupling_implicit_advance(
      slvr_dev, 0.5, 0.5 * dt, &range, fluid_dev, (const struct gkyl_array **)accel_dev,
      (const struct gkyl_array **)p_rhs_dev, sigma_dev, em_dev, current_dev, ext_em_dev,
      (const struct gkyl_array **)nT, has_collision ? share_dev : 0, parts[k]
    );
  }

  dev_check_release(nfluids, fluid, fluid_dev, "fluid");
  dev_check_release(nfluids, share, share_dev, "share");
  dev_check_release(1, &em, &em_dev, "field");
  // The update changes the momentum of every species.
  for (int s = 0; s < nfluids; ++s) {
    const double *f = gkyl_array_cfetch(fluid[s], 0);
    TEST_CHECK(fabs(f[1] - mom_init[s]) > 1e-6);
  }

  for (int s = 0; s < nfluids; ++s) {
    gkyl_array_release(fluid[s]);
    gkyl_array_release(fluid_old[s]);
    gkyl_array_release(accel[s]);
    gkyl_array_release(p_rhs[s]);
    gkyl_array_release(share[s]);
    gkyl_array_release(nT[s]);
    gkyl_array_release(fluid_old_dev[s]);
    gkyl_array_release(accel_dev[s]);
    gkyl_array_release(p_rhs_dev[s]);
  }
  gkyl_array_release(em);
  gkyl_array_release(current);
  gkyl_array_release(ext_em);
  gkyl_array_release(sigma);
  gkyl_array_release(current_dev);
  gkyl_array_release(ext_em_dev);
  gkyl_array_release(sigma_dev);
  gkyl_moment_em_coupling_release(slvr_ho);
  gkyl_moment_em_coupling_release(slvr_dev);
}

/**
 * Check the device updater without collisions against the host updater. The device has kernels
 * compiled for one to four species and a kernel for any number, which five species take.
 */
static void
test_dev_matches_host(void)
{
  for (int nfluids = 1; nfluids <= 5; ++nfluids) {
    dev_matches_host(false, nfluids);
  }
}

/**
 * Check the device updater with collisions and the share of the sweeps against the host updater,
 * for the numbers of species of test_dev_matches_host.
 */
static void
test_dev_matches_host_collision(void)
{
  for (int nfluids = 1; nfluids <= 5; ++nfluids) {
    dev_matches_host(true, nfluids);
  }
}

#endif

TEST_LIST = {
  {"energy", test_energy},
  {"transport_rhs", test_transport_rhs},
  {"neutral_with_charged", test_neutral_with_charged},
  {"ten_moment", test_ten_moment},
  {"collision", test_collision},
  {"collision_node_solve", test_collision_node_solve},
  {"collision_gas_gamma", test_collision_gas_gamma},
  {"collision_ohm", test_collision_ohm},
  {"collision_take_share", test_collision_take_share},
  {"collision_sweep_force", test_collision_sweep_force},
  {"collision_sweep_ramp", test_collision_sweep_ramp},
  {"collision_sweep_steps", test_collision_sweep_steps},
  {"collision_spitzer", test_collision_spitzer},
  {"resistive_layer_field", test_resistive_layer_field},
  {"resistive_layer_plasma", test_resistive_layer_plasma},
#ifdef GKYL_HAVE_CUDA
  {"dev_matches_host", test_dev_matches_host},
  {"dev_matches_host_collision", test_dev_matches_host_collision},
#endif
  {NULL, NULL}
};
