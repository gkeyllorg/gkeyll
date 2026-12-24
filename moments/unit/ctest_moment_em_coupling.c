// Tests of the sources of the multi-fluid equations: the implicit solve of the fluids with the
// electric field for Newtonian and relativistic species (gkyl_moment_em_coupling), the split
// collisions and friction, and the coupling of general relativistic fluids with their field in the
// frame of the Eulerian observer (gkyl_gr_fluid_em_source).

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
      ns, mass, qbym, 1.0, false, dt, dt, 1.0, 1.0, 0.5, rho, accel, fric,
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
      ns, mass, qbym, 1.0, false, dt, dt, 1.0, 1.0, 0.5, rho, accel, fric,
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
      work += share[s][3];
      mag += fabs(share[s][3]);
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

// The start of a staggered split at a point with collisions (fluid_em_coupling_coll_node_start),
// for random fluids, fields, pairs and static partners: where every friction and equilibration is
// time centred (rate dt < 1), the solve over dt from the start state X^- has X as its time-centred
// state, (X^- + S(X^-))/2 = X, in the momenta, the internal energies and E; with any rates the
// start keeps every internal energy positive, and the friction of the pairs and of the static
// partners at the flows of its averages, over -dt/2, is the start's change of the momenta less
// -dt/2 times the other forces (the Lorentz force, the applied acceleration and the shared force),
// and their heat and equilibration at its averages that of the internal energies, species by
// species, with stiff relaxations and equilibrations (but for the species that keep half their
// internal energy); where no motion is stiff those flows are the flows of X. Without pairs the
// start without the masses is the same.
static void
test_collision_node_start(void)
{
  srand(11);
  double err_mom = 0.0, err_eint = 0.0, err_E = 0.0, err_gain = 0.0, err_heat = 0.0;
  int num_negative = 0, num_checked = 0, num_projected = 0, num_moved = 0, num_floored = 0;
  int num_massless = 0;
  double err_massless = 0.0;
  for (int it = 0; it < 20000; ++it) {
    bool is_stiff = it % 2 == 1;
    int ns = 1 + rand() % 4;
    double dt = random_exp(-2.0, 1.0), u_scale = random_exp(-3.0, 0.0), E_scale = random_exp(-3, 0);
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
        force[3 * s + d] = rho[s] * u_scale * random_in(-1.0, 1.0) / dt;
      }
    }
    // pairs and static partners at rates dt below 0.9 / ns (or any, stiff), each pair's
    // equilibration at most that
    double lim = is_stiff ? 30.0 : 0.9 / (ns + 1);
    for (int s = 0; s < ns; ++s) {
      for (int r = 0; r < s; ++r) {
        if (rand() % 4 == 0) {
          continue;
        }
        double kmax =
          lim / (dt * fmax(
                        1.0 / rho[s] + 1.0 / rho[r], fmax(
                                                       3.0 / ((mass[s] + mass[r]) * 1.5 * dens[s]),
                                                       3.0 / ((mass[s] + mass[r]) * 1.5 * dens[r])
                                                     )
                      ));
        K[s][r] = K[r][s] = kmax * random_in(0.05, 1.0);
      }
      if (rand() % 2 == 0) {
        double *fr = fric_s[s];
        double nu = lim / dt * random_in(0.05, 1.0), u_st[3];
        fr[0] = nu;
        for (int d = 0; d < 3; ++d) {
          u_st[d] = u_scale * random_in(-1.0, 1.0);
          fr[1 + d] = rho[s] * nu * u_st[d];
          fr[7 + d] = u_st[d];
        }
        fr[4] = lim / dt * random_in(0.05, 1.0);
        fr[5] = fr[4] * eint0[s] * random_in(0.5, 1.5);
        fr[6] = rho[s] * nu * random_in(0.1, 1.0);
        fr[10] = 0.0;
        fric[s] = fr;
      }
    }

    double mom[12], eint[4], E[3], avg[4][5], share[4][4], avg_start[4][5];
    memcpy(mom, mom0, sizeof(mom));
    memcpy(eint, eint0, sizeof(eint));
    memcpy(E, E0, sizeof(E));
    fluid_em_coupling_coll_node_start(
      ns, mass, qbym, 1.0, false, dt, dt, 0.0, rho, accel, fric,
      (const double(*)[GKYL_MAX_SPECIES])K, force, ext_E, B, current, mom, eint, E, avg_start
    );
    // without pairs the start needs no masses (the internal energies stand for the temperatures)
    bool has_pairs = false;
    for (int s = 0; s < ns; ++s) {
      for (int r = 0; r < ns; ++r) {
        has_pairs = has_pairs || K[s][r] > 0.0;
      }
    }
    if (!has_pairs) {
      double mom_m[12], eint_m[4], E_m[3], avg_m[4][5];
      memcpy(mom_m, mom0, sizeof(mom_m));
      memcpy(eint_m, eint0, sizeof(eint_m));
      memcpy(E_m, E0, sizeof(E_m));
      fluid_em_coupling_coll_node_start(
        ns, 0, qbym, 1.0, false, dt, dt, 0.0, rho, accel, fric,
        (const double(*)[GKYL_MAX_SPECIES])K, force, ext_E, B, current, mom_m, eint_m, E_m, avg_m
      );
      num_massless += 1;
      for (int s = 0; s < ns; ++s) {
        err_massless = fmax(err_massless, fabs(eint_m[s] - eint[s]) / eint0[s]);
        err_massless = fmax(err_massless, fabs(avg_m[s][4] - avg_start[s][4]) / eint0[s]);
        for (int c = 0; c < 3; ++c) {
          err_massless = fmax(err_massless, fabs(mom_m[3 * s + c] - mom[3 * s + c]));
          err_massless = fmax(err_massless, fabs(avg_m[s][c] - avg_start[s][c]));
        }
      }
    }
    // the gains of the averages over -dt/2 against the change of the momenta less the other forces
    struct fluid_em_coupling_coll_motions mot;
    double shared[3 * GKYL_MAX_SPECIES];
    fluid_em_coupling_coll_motions_new(ns, rho, fric, (const double(*)[GKYL_MAX_SPECIES])K, &mot);
    fluid_em_coupling_coll_share(ns, dt, rho, &mot, force, shared);
    bool is_projected = false;
    for (int k = 0; k < mot.num; ++k) {
      is_projected = is_projected || dt * mot.rate[k] > 1.0;
    }
    num_projected += is_projected;
    for (int s = 0; s < ns; ++s) {
      for (int c = 0; c < 3; ++c) {
        const int d = (c + 1) % 3, f = (c + 2) % 3;
        const double *u0 = &mom0[3 * s];
        double other =
          qbym[s] * (rho[s] * (E0[c] + ext_E[c]) + u0[d] * B[f] - u0[f] * B[d]) + shared[3 * s + c];
        double gain = fric[s] ? fric[s][1 + c] - rho[s] * fric[s][0] * avg_start[s][c] : 0.0;
        double gmag = fabs(gain);
        for (int r = 0; r < ns; ++r) {
          gain += K[s][r] * (avg_start[r][c] - avg_start[s][c]);
          gmag += fabs(K[s][r] * avg_start[r][c]) + fabs(K[s][r] * avg_start[s][c]);
        }
        double change = mom[3 * s + c] - mom0[3 * s + c] + 0.5 * dt * other;
        double mag = 0.5 * dt * (gmag + fabs(other)) + fabs(mom0[3 * s + c]);
        err_gain = fmax(err_gain, fabs(change + 0.5 * dt * gain) / mag);
        const double u_c = mom0[3 * s + c] / rho[s];
        num_moved += !is_projected && fabs(avg_start[s][c] - u_c) > 4e-16 * fabs(u_c);
      }
      // the heat and the equilibration at the averages (Tbar = e_th / ((3/2) n))
      const double cap = 1.5 * rho[s] / mass[s];
      double rate = 0.0, rmag = 0.0;
      if (fric[s]) {
        const double *fr = fric[s];
        double rel2 = 0.0;
        for (int c = 0; c < 3; ++c) {
          rel2 += (avg_start[s][c] - fr[7 + c]) * (avg_start[s][c] - fr[7 + c]);
        }
        rate += fr[5] + fr[10] - fr[4] * avg_start[s][4] + fr[6] * rel2;
        rmag += fabs(fr[5]) + fabs(fr[4] * avg_start[s][4]) + fabs(fr[6] * rel2);
      }
      for (int r = 0; r < ns; ++r) {
        if (r == s || !(K[s][r] > 0.0)) {
          continue;
        }
        double du2 = 0.0;
        for (int c = 0; c < 3; ++c) {
          du2 += (avg_start[s][c] - avg_start[r][c]) * (avg_start[s][c] - avg_start[r][c]);
        }
        const double cap_r = 1.5 * rho[r] / mass[r], k = K[s][r] / (mass[s] + mass[r]);
        double eq = 3.0 * k * (avg_start[r][4] / cap_r - avg_start[s][4] / cap);
        rate += eq + k * mass[r] * du2;
        rmag += 3.0 * k * (fabs(avg_start[r][4] / cap_r) + fabs(avg_start[s][4] / cap)) +
                fabs(k * mass[r] * du2);
      }
      if (eint[s] == 0.5 * eint0[s]) {
        num_floored += 1;
      } else {
        err_heat =
          fmax(err_heat, fabs(eint[s] - eint0[s] + 0.5 * dt * rate) / (eint0[s] + 0.5 * dt * rmag));
      }
    }
    bool floored = false;
    for (int s = 0; s < ns; ++s) {
      num_negative += !(eint[s] > 0.0);
      floored = floored || eint[s] == 0.5 * eint0[s];
    }
    if (is_stiff || floored) {
      continue;
    }
    double mom_s[12], eint_s[4], E_s[3];
    memcpy(mom_s, mom, sizeof(mom));
    memcpy(eint_s, eint, sizeof(eint));
    memcpy(E_s, E, sizeof(E));
    fluid_em_coupling_coll_node_solve(
      ns, mass, qbym, 1.0, false, dt, dt, 1.0, 1.0, 0.5, rho, accel, fric,
      (const double(*)[GKYL_MAX_SPECIES])K, force, ext_E, B, current, mom, eint, E, avg, share
    );
    num_checked += 1;
    double mnorm = 0.0;
    for (int m = 0; m < 3 * ns; ++m) {
      mnorm = fmax(mnorm, fabs(mom0[m]) + fabs(mom_s[m]) + fabs(mom[m]));
    }
    for (int m = 0; m < 3 * ns; ++m) {
      err_mom = fmax(err_mom, fabs(0.5 * (mom_s[m] + mom[m]) - mom0[m]) / mnorm);
    }
    for (int s = 0; s < ns; ++s) {
      double enorm = eint0[s] + fabs(eint_s[s]) + fabs(eint[s]);
      err_eint = fmax(err_eint, fabs(0.5 * (eint_s[s] + eint[s]) - eint0[s]) / enorm);
    }
    double Enorm = 0.0;
    for (int d = 0; d < 3; ++d) {
      Enorm = fmax(Enorm, fabs(E0[d]) + fabs(E_s[d]) + fabs(E[d]));
    }
    for (int d = 0; d < 3; ++d) {
      err_E = fmax(err_E, fabs(0.5 * (E_s[d] + E[d]) - E0[d]) / Enorm);
    }
  }
  TEST_CHECK(num_checked > 5000 && num_projected > 5000);
  TEST_MSG("%d cases checked, %d with stiff motions", num_checked, num_projected);
  TEST_CHECK(err_gain < 1e-11);
  TEST_MSG("gains of the start off its change of the momenta by %g", err_gain);
  TEST_CHECK(err_heat < 1e-12);
  TEST_MSG(
    "heat and equilibration of the start off its change of the internal energies by %g (%d "
    "species at half their internal energy)",
    err_heat, num_floored
  );
  TEST_CHECK(num_massless > 1000 && err_massless < 1e-12);
  TEST_MSG(
    "start without masses off that with them by %g in %d cases without pairs", err_massless,
    num_massless
  );
  TEST_CHECK(num_moved == 0);
  TEST_MSG("%d flows of the averages off those of X without stiff motions", num_moved);
  TEST_CHECK(err_mom < 1e-12);
  TEST_MSG("time-centred momenta off by %g", err_mom);
  TEST_CHECK(err_eint < 1e-12);
  TEST_MSG("time-centred internal energies off by %g", err_eint);
  TEST_CHECK(err_E < 1e-12);
  TEST_MSG("time-centred E off by %g", err_E);
  TEST_CHECK(num_negative == 0);
  TEST_MSG("%d internal energies of the start not positive", num_negative);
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

// Forces in the sweeps between the solves, without a net one, on three species that collide with
// rates that differ by orders of magnitude. In the middle of the sweeps the friction balances the
// forces for any collision frequency: exactly with the solve of a whole step in the middle of the
// sweeps, and within a few percent with a solve of half a step on each side of them. The sum of the
// momenta and the energies with the work of the forces are kept.
static void
test_collision_sweep_force(void)
{
  enum { NUM = 3 };
  const double mass[NUM] = {1.0, 25.0, 60.0}, F[NUM] = {1.0e-3, -4.0e-3, 3.0e-3};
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
      struct gkyl_array *fluid[NUM], *zero[NUM], *zero5[NUM], *force[NUM];
      const struct gkyl_array *accel[NUM], *p_rhs[NUM], *nT[NUM];
      double *f[NUM], energy = 0.0, work = 0.0, mom = 0.0;
      for (int s = 0; s < NUM; ++s) {
        inp.param[s] =
          (struct gkyl_moment_em_coupling_data){.type = GKYL_EQN_EULER, .mass = mass[s]};
        for (int r = 0; r < NUM; ++r) {
          inp.nu_base[s][r] = nu * K0[s][r] / (mass[s] * mass[r]);
        }
        fluid[s] = cell_array(5);
        cell_set(fluid[s], 5, (double[]){mass[s], 0.0, 0.0, 0.0, 1.5});
        f[s] = gkyl_array_fetch(fluid[s], 0);
        force[s] = cell_array(3);
        cell_set(force[s], 1, (double[]){F[s]});
        accel[s] = zero[s] = cell_array(3);
        p_rhs[s] = zero5[s] = cell_array(5);
        nT[s] = c.nT[0];
        energy -= f[s][4];
      }
      gkyl_moment_em_coupling *slvr = gkyl_moment_em_coupling_new(inp);

      double flow[NUM] = {0.0};
      int nstep = 100 + 1000.0 / nu;
      for (int n = 0; n < nstep; ++n) {
        for (int half = 0; half < 2; ++half) {
          // the solve and half of the sweeps, and the same backwards (the solve in two halves)
          for (int sub = 0; sub < 2; ++sub) {
            if (sub != half) {
              for (int s = 0; s < NUM; ++s) {
                double mom_old = f[s][1];
                f[s][1] += 0.5 * dt * F[s];
                double work_s = 0.5 * (f[s][1] + mom_old) * 0.5 * dt * F[s] / mass[s];
                f[s][4] += work_s;
                work += work_s;
              }
            } else if (half == 0 || !is_middle) {
              gkyl_moment_em_coupling_implicit_advance(
                slvr, 0.0, is_middle ? dt : 0.5 * dt, &c.range, fluid, accel, p_rhs, 0, 0, 0, nT, 0,
                (const struct gkyl_array *const *)force,
                is_middle ? GKYL_MOMENT_STEP_WHOLE :
                            (half == 0 ? GKYL_MOMENT_STEP_FIRST_HALF : GKYL_MOMENT_STEP_SECOND_HALF)
              );
            }
          }
          for (int s = 0; s < NUM && half == 0; ++s) {
            flow[s] = f[s][1] / mass[s];
          }
        }
      }
      double err = 0.0;
      for (int s = 0; s < NUM; ++s) {
        double fric = 0.0;
        for (int r = 0; r < NUM; ++r) {
          fric += nu * K0[s][r] * (flow[s] - flow[r]);
        }
        err = fmax(err, fabs(fric / F[s] - 1.0));
        mom += f[s][1];
        energy += f[s][4];
      }
      TEST_CHECK(err < (is_middle ? 1e-8 : 0.05));
      TEST_MSG(
        "middle %d, nu dt %g: error of the balance of friction and forces %g", is_middle, nu * dt,
        err
      );
      TEST_CHECK(fabs(mom) < 1e-12);
      // round-off of the internal energies, 1.5 of each species, in up to 1e4 steps
      TEST_CHECK(fabs(energy - work) < 1e-10);
      TEST_MSG(
        "middle %d, nu dt %g: energy gain %.16g, work %.16g", is_middle, nu * dt, energy, work
      );
      for (int s = 0; s < NUM; ++s) {
        gkyl_array_release(fluid[s]);
        gkyl_array_release(force[s]);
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

TEST_LIST = {
  {"energy", test_energy},
  {"transport_rhs", test_transport_rhs},
  {"neutral_with_charged", test_neutral_with_charged},
  {"ten_moment", test_ten_moment},
  {"collision_friction", test_collision_friction},
  {"collision_node_solve", test_collision_node_solve},
  {"collision_node_start", test_collision_node_start},
  {"collision_ohm", test_collision_ohm},
  {"collision_sweep_force", test_collision_sweep_force},
  {"sr_energy", test_sr_energy},
  {"gr_coupling", test_gr_coupling},
  {"gr_flat", test_gr_flat},
  {NULL, NULL}
};
