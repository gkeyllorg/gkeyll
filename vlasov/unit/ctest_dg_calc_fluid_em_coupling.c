// Tests of the nodal locally implicit fluid-Maxwell source update of p=1 DG fluids
// (gkyl_dg_calc_fluid_em_coupling, Wang et al. JCP 2020 in the unknowns [Mbar, eps0 Ebar]):
//   * static field, B = 0: a pure electric push M^{n+1} = M^n + dt (q/m) rho E;
//   * plasma oscillation in a uniform cell: the quadratic invariant |M|^2/(2 rho) + eps0 |E|^2/2
//     is conserved to round-off (and the fluid internal energy is untouched: the fluid energy
//     gains exactly the change of |M|^2/(2 rho)), the numerical frequency is the implicit midpoint one,
//     (2/dt) atan(omega_p dt/2), and its error against omega_p is second order in dt;
//   * cyclotron rotation in a static field: |M| is conserved, the rotation per step is
//     2 atan(Omega dt/2);
//   * varying rho, E, B (1x, 2x, 3x, two species): the modal momentum increment equals the
//     exact weak projection of dt (q/m)(rho Ebar + Mbar x B) with Ebar, Mbar the modal
//     half-step fields (products of two p=1 fields are integrated exactly by the 2-point
//     rule: no aliasing), Ampere's law holds mode by mode, and the kinetic plus field energy
//     is conserved node by node;
//   * resistive layer: the coefficients g2, phi, phi2 are correctly rounded on both sides of the
//     series threshold and exact at sigma dt = 0; with a neutral species E alone is damped by
//     exp(-sigma dt) at each node, also for sigma dt >> 1 (no sign change), and E = -J_app/(eps0 sigma)
//     is steady; with the varying state (two species, 1x, 2x, 3x) the nodal energy changes by the
//     external work minus eps0 sigma int |E|^2 dt; sigma = 0 gives bitwise the result without a
//     layer, and sigma dt = 1e-13 agrees with it to round-off.
//   * direct solve of a node (fluid_em_coupling_node_solve) with one to three species, omega_p dt
//     and Omega dt from 1e-3 to 1e3, B = 0, a static field and a resistive layer: the residuals of
//     the momentum equations and of Ampere's law are at round-off of the largest term of each
//     equation, and without external terms and layer the quadratic invariant is conserved to
//     round-off (the momenta do not lose accuracy where omega_p dt >> 1).
//   * direct solve of a node at strong magnetization (omega_p dt to 1e6, Omega dt to 1e12): a
//     node with B along z and the same node rotated to a general orientation agree to round-off
//     (the solve keeps the parts of its vectors along and across B apart).
//   * direct solve of a node with an external electric field up to 1e6 times E (omega_p dt to
//     1e6): the node with (E, E_ext) and the node with (E + E_ext, 0) have the same momenta to
//     round-off and fields that differ by E_ext (the shielded impulse of E_ext does not enter the
//     momenta).
//   * any number of species (3 to GKYL_MAX_SPECIES, 1x, 2x, 3x): Ampere's law mode by mode and
//     the nodal energy balance, with species without an energy among them; the updater holds one
//     reference to each of its arrays.
//   * the solve on the device against the host (1 to GKYL_MAX_SPECIES species, 1x, 2x, 3x).
//   * collisions with static species (the friction -nu M + V and the relaxation of the internal
//     energy, integrated exactly in the solve; fluid_em_coupling_fric_*):
//     - the variance coefficient psi, correctly rounded on both sides of its series threshold;
//     - the direct solve of a node with one to three species, nu dt from 0 to 1e8 in any
//       combination with omega_p dt and Omega dt from 1e-3 to 1e3, B = 0, a static field and a
//       resistive layer: the residuals of the momentum equations and of Ampere's law at round-off
//       of the largest term of each equation;
//     - without friction, the kernels with collisions against the kernels without (1x, 2x, 3x,
//       two species, varying state, layer): the same fluids and field to round-off;
//     - friction alone (no field): M^{n+1} = exp(-nu dt) M^n + (1 - exp(-nu dt)) V/nu and
//       e^{n+1} = exp(-lam dt) e^n + (1 - exp(-lam dt)) C/lam, to round-off for nu dt from 1e-10
//       to 1e3 (the solve is exact, with no loss on either side of the series threshold);
//     - the balance of the friction with the Lorentz force of a static field,
//       nu M = (q/m)(rho E + M x B) + V (the Pedersen and Hall drifts), and that of the internal
//       energy, lam e = C + P: steady states of the step for nu dt from 1e-6 to 1e12 and
//       Omega/nu from 0 to 1e3, to round-off; from another state a step with nu dt = 1e12 ends
//       at the balance to 1e-11 of the departure;
//     - the solve with collisions on the device against the host (1x, 2x, 3x);
//     - one step against the solution of the equations (friction, gyration, electric field and
//       the frictional heating; RK4 with 4000 substeps): the errors of the momentum and of the
//       internal energy fall by 8 (between 7 and 9) when dt is halved, at nu dt = 0.004 (a
//       second-order step).
#include <math.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_fluid_em_coupling.h>
#include <gkyl_dg_calc_fluid_em_coupling_priv.h>
#include <gkyl_fluid_em_coupling_kernels.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

static struct gkyl_array *
mkarr(long nc, long size)
{
  return gkyl_array_new(GKYL_DOUBLE, nc, size);
}

// Set the cell-average value of block `blk` (nb basis components) to `val` in every cell.
static void
set_const_block(struct gkyl_array *arr, int blk, int nb, double val, int cdim)
{
  gkyl_array_shiftc(arr, val * pow(sqrt(2.0), cdim), blk * nb);
}

struct setup {
  int cdim, nc;
  struct gkyl_rect_grid grid;
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext;
  struct gkyl_array *app_accel[2], *ext_em, *app_current, *fluid[2], *em;
  // The form in which the source solve takes them: the external fields and the applied current
  // at the nodes, and the expansion of the other known currents of the step.
  struct gkyl_array *ext_em_nodal, *app_current_nodal, *curl_current;
};

static void
setup_init(struct setup *s, int cdim, int ns)
{
  double lower[3] = {-1.0, -1.0, -1.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {5, 3, 2}, ghost[3] = {1, 1, 1};
  s->cdim = cdim;
  gkyl_rect_grid_init(&s->grid, cdim, lower, upper, cells);
  gkyl_cart_modal_serendip(&s->basis, cdim, 1);
  gkyl_create_grid_ranges(&s->grid, ghost, &s->local_ext, &s->local);
  s->nc = s->basis.num_basis;
  long vol = s->local_ext.volume;
  for (int i = 0; i < ns; ++i) {
    s->app_accel[i] = mkarr(3 * s->nc, vol);
    s->fluid[i] = mkarr(5 * s->nc, vol); // [rho, rho ux, rho uy, rho uz, E]
    gkyl_array_clear(s->app_accel[i], 0.0);
    gkyl_array_clear(s->fluid[i], 0.0);
  }
  s->ext_em = mkarr(8 * s->nc, vol);
  s->app_current = mkarr(3 * s->nc, vol);
  s->em = mkarr(8 * s->nc, vol);
  gkyl_array_clear(s->ext_em, 0.0);
  gkyl_array_clear(s->app_current, 0.0);
  gkyl_array_clear(s->em, 0.0);
  s->ext_em_nodal = mkarr(6 * s->nc, vol); // nc = 2^cdim nodes
  s->app_current_nodal = mkarr(3 * s->nc, vol);
  s->curl_current = mkarr(3 * s->nc, vol);
  gkyl_array_clear(s->ext_em_nodal, 0.0);
  gkyl_array_clear(s->app_current_nodal, 0.0);
  gkyl_array_clear(s->curl_current, 0.0);
}

static void
setup_release(struct setup *s, int ns)
{
  for (int i = 0; i < ns; ++i) {
    gkyl_array_release(s->app_accel[i]);
    gkyl_array_release(s->fluid[i]);
  }
  gkyl_array_release(s->ext_em);
  gkyl_array_release(s->app_current);
  gkyl_array_release(s->em);
  gkyl_array_release(s->ext_em_nodal);
  gkyl_array_release(s->app_current_nodal);
  gkyl_array_release(s->curl_current);
}

// Values of num_comp expansions at the 2^cdim Gauss-Legendre nodes of each cell (row-major, the
// last direction fastest), stored node after node: the form in which the source solve takes the
// external fields and the applied current.
static void
expansions_to_nodes(
  const struct setup *s, int num_comp, const struct gkyl_array *modal, struct gkyl_array *nodal
)
{
  int cdim = s->cdim, nb = s->nc, node_lower[3] = {0, 0, 0}, node_upper[3] = {1, 1, 1};
  struct gkyl_range node_range;
  gkyl_range_init(&node_range, cdim, node_lower, node_upper);
  for (long loc = 0; loc < s->local_ext.volume; ++loc) {
    const double *m = gkyl_array_cfetch(modal, loc);
    double *o = gkyl_array_fetch(nodal, loc);
    struct gkyl_range_iter node_iter;
    gkyl_range_iter_init(&node_iter, &node_range);
    while (gkyl_range_iter_next(&node_iter)) {
      double eta[3], basis_at_node[8];
      for (int d = 0; d < cdim; ++d) {
        eta[d] = gkyl_gauss_ordinates_2[node_iter.idx[d]];
      }
      s->basis.eval(eta, basis_at_node);
      long q = gkyl_range_idx(&node_range, node_iter.idx);
      for (int c = 0; c < num_comp; ++c) {
        o[q * num_comp + c] = 0.0;
        for (int k = 0; k < nb; ++k) {
          o[q * num_comp + c] += m[c * nb + k] * basis_at_node[k];
        }
      }
    }
  }
}

// The updater of the source solve of a setup: it holds the applied accelerations, the external
// fields and the applied current at the nodes, the other known currents and the resistive layer
// (NULL: none) of the setup.
static struct gkyl_dg_calc_fluid_em_coupling *
updater_new(
  const struct setup *s, int num_species, const double *qbym, const bool *has_energy,
  double epsilon0, bool is_field_static, const struct gkyl_array *sigma
)
{
  const struct gkyl_array *app_accel[2] = {s->app_accel[0], s->app_accel[num_species - 1]};
  return gkyl_dg_calc_fluid_em_coupling_inew(&(struct gkyl_dg_calc_fluid_em_coupling_inp){
    .conf_basis = &s->basis,
    .conf_range = &s->local,
    .num_species = num_species,
    .qbym = qbym,
    .has_energy = has_energy,
    .app_accel = app_accel,
    .ext_em = s->ext_em_nodal,
    .app_current = s->app_current_nodal,
    .curl_current = s->curl_current,
    .sigma = sigma,
    .epsilon0 = epsilon0,
    .is_field_static = is_field_static,
    .use_gpu = false,
  });
}

// The source solve with the external fields and the applied current of the setup, which the tests
// set as expansions, at the nodes of the solve.
static void
advance(const struct gkyl_dg_calc_fluid_em_coupling *up, struct setup *s, double dt)
{
  expansions_to_nodes(s, 6, s->ext_em, s->ext_em_nodal);
  expansions_to_nodes(s, 3, s->app_current, s->app_current_nodal);
  gkyl_dg_calc_fluid_em_coupling_advance(up, dt, s->fluid, s->em);
}

static double
avg(const struct gkyl_array *arr, long loc, int blk, int nb, int cdim)
{
  const double *d = gkyl_array_cfetch(arr, loc);
  return d[blk * nb] / pow(sqrt(2.0), cdim);
}

// Static field, B = 0: M^{n+1} = M^n + dt (q/m) rho E, E unchanged.
static void
test_static_E_push(int cdim)
{
  struct setup s;
  setup_init(&s, cdim, 1);
  int nb = s.nc;
  double qbym[1] = {-2.0}, eps0 = 1.0, dt = 0.37;
  double rho = 3.0, Ex = 2.0, Ey = -0.5, Ez = 1.0, Mx = 1.0, My = 4.0, Mz = -2.0, E0 = 7.0;
  set_const_block(s.fluid[0], 0, nb, rho, cdim);
  set_const_block(s.fluid[0], 1, nb, Mx, cdim);
  set_const_block(s.fluid[0], 2, nb, My, cdim);
  set_const_block(s.fluid[0], 3, nb, Mz, cdim);
  set_const_block(s.fluid[0], 4, nb, E0, cdim);
  set_const_block(s.em, 0, nb, Ex, cdim);
  set_const_block(s.em, 1, nb, Ey, cdim);
  set_const_block(s.em, 2, nb, Ez, cdim);

  struct gkyl_dg_calc_fluid_em_coupling *up = updater_new(&s, 1, qbym, NULL, eps0, true, NULL);
  advance(up, &s, dt);

  double Mxn = Mx + dt * qbym[0] * rho * Ex, Myn = My + dt * qbym[0] * rho * Ey,
         Mzn = Mz + dt * qbym[0] * rho * Ez;
  double En = E0 + 0.5 * (Mxn * Mxn + Myn * Myn + Mzn * Mzn - Mx * Mx - My * My - Mz * Mz) / rho;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local_ext, iter.idx);
    TEST_CHECK(gkyl_compare(avg(s.fluid[0], loc, 0, nb, cdim), rho, 1e-14));
    TEST_CHECK(gkyl_compare(avg(s.fluid[0], loc, 1, nb, cdim), Mxn, 1e-12));
    TEST_CHECK(gkyl_compare(avg(s.fluid[0], loc, 2, nb, cdim), Myn, 1e-12));
    TEST_CHECK(gkyl_compare(avg(s.fluid[0], loc, 3, nb, cdim), Mzn, 1e-12));
    TEST_CHECK(gkyl_compare(avg(s.fluid[0], loc, 4, nb, cdim), En, 1e-12));
    TEST_CHECK(gkyl_compare(avg(s.em, loc, 0, nb, cdim), Ex, 1e-14));
    TEST_CHECK(gkyl_compare(avg(s.em, loc, 1, nb, cdim), Ey, 1e-14));
    for (int b = 0; b < 5; ++b) {
      for (int k = 1; k < nb; ++k) {
        const double *f = gkyl_array_cfetch(s.fluid[0], loc);
        TEST_CHECK(fabs(f[b * nb + k]) < 1e-13);
      }
    }
  }
  gkyl_dg_calc_fluid_em_coupling_release(up);
  setup_release(&s, 1);
}

// Plasma oscillation in a uniform cell: returns the phase error of E_x after t_end against
// omega_p t_end; checks the invariant and the implicit-midpoint frequency to round-off.
static double
plasma_oscillation(double dt, double t_end)
{
  struct setup s;
  setup_init(&s, 1, 1);
  int nb = s.nc;
  double qbym[1] = {-1.0}, eps0 = 2.0, rho = 3.0, E0 = 0.7, Eint = 4.5;
  double wp = sqrt(qbym[0] * qbym[0] * rho / eps0);
  set_const_block(s.fluid[0], 0, nb, rho, 1);
  set_const_block(s.fluid[0], 4, nb, Eint, 1); // fluid energy: internal only (M = 0)
  set_const_block(s.em, 0, nb, E0, 1);
  struct gkyl_dg_calc_fluid_em_coupling *up = updater_new(&s, 1, qbym, NULL, eps0, false, NULL);
  long loc = gkyl_range_idx(&s.local_ext, s.local.lower);
  double inv0 = 0.5 * eps0 * E0 * E0, wnum = 2.0 / dt * atan(0.5 * wp * dt);
  int nsteps = (int)round(t_end / dt);
  for (int n = 1; n <= nsteps; ++n) {
    advance(up, &s, dt);
    double Mx = avg(s.fluid[0], loc, 1, nb, 1), Ex = avg(s.em, loc, 0, nb, 1),
           Ef = avg(s.fluid[0], loc, 4, nb, 1);
    double inv = 0.5 * Mx * Mx / rho + 0.5 * eps0 * Ex * Ex;
    TEST_CHECK(gkyl_compare(inv, inv0, 1e-13));
    TEST_MSG("dt=%g step %d: invariant %g vs %g", dt, n, inv, inv0);
    // the fluid energy follows the bulk kinetic energy: the internal energy is untouched
    TEST_CHECK(gkyl_compare(Ef - 0.5 * Mx * Mx / rho, Eint, 1e-13));
    TEST_MSG("dt=%g step %d: internal energy %g vs %g", dt, n, Ef - 0.5 * Mx * Mx / rho, Eint);
    // exact solution of the implicit midpoint rule
    TEST_CHECK(gkyl_compare(Ex, E0 * cos(wnum * n * dt), 1e-12));
    TEST_MSG("dt=%g step %d: Ex %g vs midpoint %g", dt, n, Ex, E0 * cos(wnum * n * dt));
  }
  double Ex = avg(s.em, loc, 0, nb, 1);
  double err = fabs(Ex - E0 * cos(wp * t_end));
  gkyl_dg_calc_fluid_em_coupling_release(up);
  setup_release(&s, 1);
  return err;
}

static void
test_plasma_oscillation()
{
  double e1 = plasma_oscillation(0.2, 4.0), e2 = plasma_oscillation(0.1, 4.0),
         e3 = plasma_oscillation(0.05, 4.0);
  TEST_CHECK(e1 / e2 > 3.8 && e1 / e2 < 4.2);
  TEST_MSG("error ratio dt 0.2/0.1: %g (errors %g %g)", e1 / e2, e1, e2);
  TEST_CHECK(e2 / e3 > 3.9 && e2 / e3 < 4.1);
  TEST_MSG("error ratio dt 0.1/0.05: %g (errors %g %g)", e2 / e3, e2, e3);
}

// Cyclotron rotation in a static field: |M| conserved, rotation 2 atan(Omega dt/2) per step.
static void
test_cyclotron()
{
  struct setup s;
  setup_init(&s, 2, 1);
  int nb = s.nc, cdim = 2;
  double qbym[1] = {1.5}, eps0 = 1.0, rho = 2.0, Bz = 0.8, dt = 0.3, M0 = 1.3;
  set_const_block(s.fluid[0], 0, nb, rho, cdim);
  set_const_block(s.fluid[0], 1, nb, M0, cdim);
  set_const_block(s.ext_em, 5, nb, Bz, cdim); // external B_z
  struct gkyl_dg_calc_fluid_em_coupling *up = updater_new(&s, 1, qbym, NULL, eps0, true, NULL);
  long loc = gkyl_range_idx(&s.local_ext, s.local.lower);
  double omega = qbym[0] * Bz, dphi = 2.0 * atan(0.5 * omega * dt);
  for (int n = 1; n <= 20; ++n) {
    advance(up, &s, dt);
    double Mx = avg(s.fluid[0], loc, 1, nb, cdim), My = avg(s.fluid[0], loc, 2, nb, cdim);
    TEST_CHECK(gkyl_compare(sqrt(Mx * Mx + My * My), M0, 1e-13));
    TEST_CHECK(fabs(avg(s.fluid[0], loc, 4, nb, cdim)) < 1e-13); // no work: |M| is conserved
    // dM/dt = qbym M x B: (Mx, My) rotates clockwise for omega > 0
    TEST_CHECK(gkyl_compare(Mx, M0 * cos(n * dphi), 1e-12));
    TEST_CHECK(gkyl_compare(My, -M0 * sin(n * dphi), 1e-12));
    TEST_MSG("step %d: (%g, %g) vs (%g, %g)", n, Mx, My, M0 * cos(n * dphi), -M0 * sin(n * dphi));
  }
  gkyl_dg_calc_fluid_em_coupling_release(up);
  setup_release(&s, 1);
}

// Varying fields: two species, non-uniform rho, M, E, B (and external B) projected onto p=1.
static void
eval_fields(double t, const double *xn, double *restrict fout, void *ctx)
{
  int cdim = *(int *)ctx;
  double x = xn[0], y = cdim > 1 ? xn[1] : 0.3, z = cdim > 2 ? xn[2] : -0.2;
  // [rho0, rho1, M0(3), M1(3), E(3), B(3), Bext(3), a0(3), Japp(3)] = 23 components
  fout[0] = 2.0 + 0.5 * sin(x) * cos(y) + 0.2 * z;
  fout[1] = 1.0 + 0.3 * cos(x) + 0.1 * sin(y) * z;
  fout[2] = 0.4 * sin(y) + 0.1 * x;
  fout[3] = -0.3 + 0.2 * cos(x) * sin(z);
  fout[4] = 0.5 * x * y;
  fout[5] = 0.2 * cos(y) - 0.1 * z;
  fout[6] = 0.6 * sin(x);
  fout[7] = -0.2 + 0.3 * x * z;
  fout[8] = 0.8 * cos(x) + 0.2 * y;
  fout[9] = -0.5 * sin(y) * z;
  fout[10] = 0.3 + 0.4 * x;
  fout[11] = 1.0 + 0.4 * sin(x) * cos(y);
  fout[12] = 0.6 * cos(x) * sin(z) + 0.5 * sin(y);
  fout[13] = -0.5 + 0.3 * sin(y) * cos(z) + 0.2 * x;
  fout[14] = 0.2 * y;
  fout[15] = -0.3 * x;
  fout[16] = 0.7;
  fout[17] = 0.1 * sin(x);
  fout[18] = -0.2 * cos(y);
  fout[19] = 0.15 * z;
  fout[20] = 0.05 * x * y;
  fout[21] = -0.1;
  fout[22] = 0.2 * sin(z);
}

static const double gl4_x[4] = {
  -0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526
};
static const double gl4_w[4] = {
  0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538
};

// Spatially varying state of two species and the fields: projections of eval_fields, with a
// varying internal energy on top of the bulk kinetic energy.
static void
set_varying_state(struct setup *sp, int cdim)
{
  struct setup s = *sp;
  int nb = s.nc;
  struct gkyl_array *all = mkarr(23 * nb, s.local_ext.volume);
  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&s.grid, &s.basis, 8, 23, eval_fields, &cdim);
  gkyl_proj_on_basis_advance(proj, 0.0, &s.local_ext, all);
  gkyl_proj_on_basis_release(proj);
  struct gkyl_array *tmp = mkarr(nb, s.local_ext.volume);
  // scatter the blocks
  for (int c = 0; c < 23; ++c) {
    gkyl_array_set_offset(tmp, 1.0, all, c * nb);
    struct gkyl_array *dst = 0;
    int blk = 0;
    if (c < 2) {
      dst = s.fluid[c];
      blk = 0;
    } else if (c < 5) {
      dst = s.fluid[0];
      blk = c - 2 + 1;
    } else if (c < 8) {
      dst = s.fluid[1];
      blk = c - 5 + 1;
    } else if (c < 11) {
      dst = s.em;
      blk = c - 8;
    } else if (c < 14) {
      dst = s.em;
      blk = c - 11 + 3;
    } else if (c < 17) {
      dst = s.ext_em;
      blk = c - 14 + 3;
    } else if (c < 20) {
      dst = s.app_accel[0];
      blk = c - 17;
    } else {
      dst = s.app_current;
      blk = c - 20;
    }
    gkyl_array_set_offset(dst, 1.0, tmp, blk * nb);
  }
  // fluid energies: a varying internal energy on top of the bulk kinetic energy
  gkyl_array_set_offset(tmp, 1.0, all, 0);
  gkyl_array_set_offset(s.fluid[0], 2.5, tmp, 4 * nb);
  gkyl_array_set_offset(tmp, 1.0, all, 1 * nb);
  gkyl_array_set_offset(s.fluid[1], 1.5, tmp, 4 * nb);
  gkyl_array_release(tmp);
  gkyl_array_release(all);
}

static void
test_varying(int cdim)
{
  struct setup s;
  setup_init(&s, cdim, 2);
  int nb = s.nc;
  double qbym[2] = {-1.0, 0.5}, eps0 = 1.3, dt = 0.21;
  set_varying_state(&s, cdim);
  struct gkyl_array *M_old[2] = {
    mkarr(5 * nb, s.local_ext.volume), mkarr(5 * nb, s.local_ext.volume)
  };
  struct gkyl_array *em_old = mkarr(8 * nb, s.local_ext.volume);
  gkyl_array_copy(M_old[0], s.fluid[0]);
  gkyl_array_copy(M_old[1], s.fluid[1]);
  gkyl_array_copy(em_old, s.em);

  struct gkyl_dg_calc_fluid_em_coupling *up = updater_new(&s, 2, qbym, NULL, eps0, false, NULL);
  advance(up, &s, dt);

  int nq = 1;
  for (int d = 0; d < cdim; ++d) {
    nq *= 4;
  }
  double max_err = 0.0, max_amp = 0.0, max_ferr = 0.0, max_eerr = 0.0, max_Eferr = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local_ext, iter.idx);
    const double *em_n = gkyl_array_cfetch(s.em, loc), *em_o = gkyl_array_cfetch(em_old, loc);
    const double *ext = gkyl_array_cfetch(s.ext_em, loc),
                 *Ja = gkyl_array_cfetch(s.app_current, loc);
    // Ampere's law mode by mode: eps0 (E_new - E_old) = -dt (sum_s qbym_s Mbar_s + J_app)
    for (int c = 0; c < 3; ++c) {
      for (int k = 0; k < nb; ++k) {
        double lhs = eps0 * (em_n[c * nb + k] - em_o[c * nb + k]);
        double rhs = -dt * Ja[c * nb + k];
        for (int sp = 0; sp < 2; ++sp) {
          const double *Mn = gkyl_array_cfetch(s.fluid[sp], loc),
                       *Mo = gkyl_array_cfetch(M_old[sp], loc);
          rhs -= dt * qbym[sp] * 0.5 * (Mn[(1 + c) * nb + k] + Mo[(1 + c) * nb + k]);
        }
        max_ferr = fmax(max_ferr, fabs(lhs - rhs));
      }
    }
    // Momentum: modal increment vs exact weak projection of dt qbym (rho Ebar + Mbar x B)
    // + dt rho (qbym E_ext + a), by 4-point quadrature of the p=1 fields' products.
    for (int sp = 0; sp < 2; ++sp) {
      const double *Mn = gkyl_array_cfetch(s.fluid[sp], loc),
                   *Mo = gkyl_array_cfetch(M_old[sp], loc);
      const double *rho = Mn,
                   *acc =
                     gkyl_array_cfetch(s.app_accel[sp], loc); // density: leading block, unchanged
      double ref[24] = {0.0};
      for (int n = 0; n < nq; ++n) {
        double z[3], w = 1.0;
        int m = n;
        for (int d = cdim - 1; d >= 0; --d) {
          z[d] = gl4_x[m % 4];
          w *= gl4_w[m % 4];
          m /= 4;
        }
        double rq = s.basis.eval_expand(z, rho), Eb[3], B[3], Mb[3], Ee[3], aq[3];
        for (int c = 0; c < 3; ++c) {
          Eb[c] =
            0.5 * (s.basis.eval_expand(z, &em_n[c * nb]) + s.basis.eval_expand(z, &em_o[c * nb]));
          B[c] = s.basis.eval_expand(z, &em_o[(3 + c) * nb]) +
                 s.basis.eval_expand(z, &ext[(3 + c) * nb]);
          Mb[c] = 0.5 * (s.basis.eval_expand(z, &Mn[(1 + c) * nb]) +
                         s.basis.eval_expand(z, &Mo[(1 + c) * nb]));
          Ee[c] = s.basis.eval_expand(z, &ext[c * nb]);
          aq[c] = s.basis.eval_expand(z, &acc[c * nb]);
        }
        double F[3] = {
          Mb[1] * B[2] - Mb[2] * B[1], Mb[2] * B[0] - Mb[0] * B[2], Mb[0] * B[1] - Mb[1] * B[0]
        };
        for (int c = 0; c < 3; ++c) {
          double src = dt * (qbym[sp] * (rq * (Eb[c] + Ee[c]) + F[c]) + rq * aq[c]);
          for (int k = 0; k < nb; ++k) {
            double unit[8] = {0.0};
            unit[k] = 1.0;
            ref[c * nb + k] += w * s.basis.eval_expand(z, unit) * src;
          }
        }
      }
      for (int k = 0; k < 3 * nb; ++k) {
        max_err = fmax(max_err, fabs(Mn[nb + k] - Mo[nb + k] - ref[k]));
        max_amp = fmax(max_amp, fabs(ref[k]));
      }
      for (int k = 0; k < nb; ++k) {
        TEST_CHECK(Mn[k] == Mo[k]); // the density is untouched
      }
    }
    // Energy at the 2-point nodes: sum_s (|M_new|^2 - |M_old|^2)/(2 rho) + eps0 (|E_new|^2 - |E_old|^2)/2
    // = dt sum_s Mbar.(qbym E_ext + a) - dt Ebar.J_app   (work of the external terms only)
    int node_lower[3] = {0, 0, 0}, node_upper[3] = {1, 1, 1};
    struct gkyl_range node_range;
    gkyl_range_init(&node_range, cdim, node_lower, node_upper);
    struct gkyl_range_iter node_iter;
    gkyl_range_iter_init(&node_iter, &node_range);
    while (gkyl_range_iter_next(&node_iter)) {
      double z[3];
      for (int d = 0; d < cdim; ++d) {
        z[d] = gkyl_gauss_ordinates_2[node_iter.idx[d]];
      }
      double de = 0.0, work = 0.0;
      for (int c = 0; c < 3; ++c) {
        double En = s.basis.eval_expand(z, &em_n[c * nb]),
               Eo = s.basis.eval_expand(z, &em_o[c * nb]);
        de += 0.5 * eps0 * (En * En - Eo * Eo);
        work -= dt * 0.5 * (En + Eo) * s.basis.eval_expand(z, &Ja[c * nb]);
      }
      for (int sp = 0; sp < 2; ++sp) {
        const double *Mn = gkyl_array_cfetch(s.fluid[sp], loc),
                     *Mo = gkyl_array_cfetch(M_old[sp], loc);
        const double *acc = gkyl_array_cfetch(s.app_accel[sp], loc);
        double rq = s.basis.eval_expand(z, Mn), dke = 0.0;
        for (int c = 0; c < 3; ++c) {
          double a = s.basis.eval_expand(z, &Mn[(1 + c) * nb]),
                 b = s.basis.eval_expand(z, &Mo[(1 + c) * nb]);
          dke += 0.5 * (a * a - b * b) / rq;
          work += dt * 0.5 * (a + b) *
                  (qbym[sp] * s.basis.eval_expand(z, &ext[c * nb]) +
                   s.basis.eval_expand(z, &acc[c * nb]));
        }
        de += dke;
        // the fluid energy gains exactly the nodal change of the bulk kinetic energy
        double dEf = s.basis.eval_expand(z, &Mn[4 * nb]) - s.basis.eval_expand(z, &Mo[4 * nb]);
        max_Eferr = fmax(max_Eferr, fabs(dEf - dke));
      }
      max_eerr = fmax(max_eerr, fabs(de - work));
    }
  }
  TEST_CHECK(max_amp > 0.01);
  TEST_CHECK(max_err < 1e-12 * max_amp);
  TEST_MSG(
    "cdim=%d: momentum increment vs exact weak projection %g (amplitude %g)", cdim, max_err, max_amp
  );
  TEST_CHECK(max_ferr < 1e-12);
  TEST_MSG("cdim=%d: Ampere residual %g", cdim, max_ferr);
  TEST_CHECK(max_eerr < 1e-12);
  TEST_MSG("cdim=%d: nodal energy residual %g", cdim, max_eerr);
  TEST_CHECK(max_Eferr < 1e-12);
  TEST_MSG("cdim=%d: fluid energy vs bulk kinetic energy change %g", cdim, max_Eferr);

  gkyl_array_release(em_old);
  gkyl_array_release(M_old[0]);
  gkyl_array_release(M_old[1]);
  gkyl_dg_calc_fluid_em_coupling_release(up);
  setup_release(&s, 2);
}

// A species without an energy (isothermal fluid): the momenta, the field and the energy of the
// other species are those of the solve in which both carry one, and its fifth block is not
// written.
static void
test_no_energy(int cdim)
{
  struct setup s_ref, s_iso;
  setup_init(&s_ref, cdim, 2);
  setup_init(&s_iso, cdim, 2);
  set_varying_state(&s_ref, cdim);
  set_varying_state(&s_iso, cdim);
  int nb = s_ref.nc;
  double qbym[2] = {-1.0, 0.5}, eps0 = 1.3, dt = 0.21, sentinel = -7.5;
  // the fifth block of the isothermal species holds a sentinel
  struct gkyl_array *block = mkarr(nb, s_iso.local_ext.volume);
  gkyl_array_clear(block, 0.0);
  gkyl_array_set_offset(s_iso.fluid[0], 1.0, block, 4 * nb);
  gkyl_array_release(block);
  set_const_block(s_iso.fluid[0], 4, nb, sentinel, cdim);
  struct gkyl_array *fluid_old = mkarr(5 * nb, s_iso.local_ext.volume);
  gkyl_array_copy(fluid_old, s_iso.fluid[0]);

  bool has_energy[2] = {false, true};
  struct gkyl_dg_calc_fluid_em_coupling *up_ref =
    updater_new(&s_ref, 2, qbym, NULL, eps0, false, NULL);
  struct gkyl_dg_calc_fluid_em_coupling *up_iso =
    updater_new(&s_iso, 2, qbym, has_energy, eps0, false, NULL);
  advance(up_ref, &s_ref, dt);
  advance(up_iso, &s_iso, dt);

  double max_diff = 0.0, max_sentinel = 0.0, max_change = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s_ref.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s_ref.local_ext, iter.idx);
    const double *f0_ref = gkyl_array_cfetch(s_ref.fluid[0], loc);
    const double *f0_iso = gkyl_array_cfetch(s_iso.fluid[0], loc);
    const double *f1_ref = gkyl_array_cfetch(s_ref.fluid[1], loc);
    const double *f1_iso = gkyl_array_cfetch(s_iso.fluid[1], loc);
    const double *em_ref = gkyl_array_cfetch(s_ref.em, loc);
    const double *em_iso = gkyl_array_cfetch(s_iso.em, loc);
    for (int k = 0; k < 4 * nb; ++k) {
      max_diff = fmax(max_diff, fabs(f0_ref[k] - f0_iso[k]));
    }
    for (int k = 0; k < 5 * nb; ++k) {
      max_diff = fmax(max_diff, fabs(f1_ref[k] - f1_iso[k]));
    }
    for (int k = 0; k < 3 * nb; ++k) {
      max_diff = fmax(max_diff, fabs(em_ref[k] - em_iso[k]));
    }
    max_sentinel = fmax(max_sentinel, fabs(f0_iso[4 * nb] - sentinel * pow(sqrt(2.0), cdim)));
    for (int k = 1; k < nb; ++k) {
      max_sentinel = fmax(max_sentinel, fabs(f0_iso[4 * nb + k]));
    }
    // the solve changes the momentum (the comparison is not of untouched states)
    const double *f0_old = gkyl_array_cfetch(fluid_old, loc);
    max_change = fmax(max_change, fabs(f0_iso[nb] - f0_old[nb]));
  }
  TEST_CHECK(max_diff == 0.0);
  TEST_MSG("largest difference from the solve with energies: %g", max_diff);
  TEST_CHECK(max_sentinel == 0.0);
  TEST_MSG("fifth block of the isothermal species changed by %g", max_sentinel);
  TEST_CHECK(max_change > 0.0);

  gkyl_array_release(fluid_old);
  gkyl_dg_calc_fluid_em_coupling_release(up_ref);
  gkyl_dg_calc_fluid_em_coupling_release(up_iso);
  setup_release(&s_ref, 2);
  setup_release(&s_iso, 2);
}

void
test_static_E_push_1x()
{
  test_static_E_push(1);
}
void
test_static_E_push_2x()
{
  test_static_E_push(2);
}
void
test_varying_1x()
{
  test_varying(1);
}
void
test_varying_2x()
{
  test_varying(2);
}
void
test_varying_3x()
{
  test_varying(3);
}
void
test_no_energy_1x()
{
  test_no_energy(1);
}
void
test_no_energy_2x()
{
  test_no_energy(2);
}
void
test_no_energy_3x()
{
  test_no_energy(3);
}

// Resistive layer, 1x: a neutral species (q/m = 0) decouples the fluid, so E alone is damped by
// exp(-sigma dt) at each node; sigma varies linearly in each cell, so the two nodes have different
// factors. B and the fluid are unchanged. The damped field is exact to round-off relative to the
// field before the step: E^{n+1} = (phi/phi2) Ebar - (phi^2/phi2 - g2) E^n is the difference of
// two terms of the size (phi^2/phi2) E^n, about 1/(sigma dt) of E^n where sigma dt is large, and
// the expansion carries both nodes. It keeps the sign of E^n.
static void
test_resistive_layer(double dt)
{
  struct setup s;
  setup_init(&s, 1, 1);
  int nb = s.nc;
  double qbym[1] = {0.0}, eps0 = 1.0;
  double rho = 3.0, Mx = 1.0, E0 = 7.0, Ex = 2.0, Ey = -0.5, Ez = 1.0, Bz = 0.8;
  double s0 = 1.5, s1 = 0.6; // sigma = s0 + s1 eta in every cell, eta in [-1, 1]
  set_const_block(s.fluid[0], 0, nb, rho, 1);
  set_const_block(s.fluid[0], 1, nb, Mx, 1);
  set_const_block(s.fluid[0], 4, nb, E0, 1);
  set_const_block(s.em, 0, nb, Ex, 1);
  set_const_block(s.em, 1, nb, Ey, 1);
  set_const_block(s.em, 2, nb, Ez, 1);
  set_const_block(s.em, 5, nb, Bz, 1);
  struct gkyl_array *sigma = mkarr(2, s.local_ext.volume); // values at the 2 nodes
  gkyl_array_clear(sigma, 0.0);
  gkyl_array_shiftc(sigma, s0 - s1 / sqrt(3.0), 0);
  gkyl_array_shiftc(sigma, s0 + s1 / sqrt(3.0), 1);

  struct gkyl_dg_calc_fluid_em_coupling *up = updater_new(&s, 1, qbym, NULL, eps0, false, sigma);
  advance(up, &s, dt);

  double E_in[3] = {Ex, Ey, Ez};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local_ext, iter.idx);
    const double *em = gkyl_array_cfetch(s.em, loc);
    for (int nd = 0; nd < 2; ++nd) {
      double sgn = nd == 0 ? -1.0 : 1.0;
      double sig = s0 + sgn * s1 / sqrt(3.0);
      double g = exp(-sig * dt);
      for (int c = 0; c < 3; ++c) {
        // value of the p=1 expansion at the node eta = sgn/sqrt(3)
        double v = (em[c * nb] + sgn * em[c * nb + 1]) / sqrt(2.0);
        TEST_CHECK(fabs(v - g * E_in[c]) <= 1e-14 * fabs(E_in[c]));
        TEST_MSG(
          "dt = %g, node %d, component %d: E = %.17g, exp(-sigma dt) E^n = %.17g (E^n = %g)", dt,
          nd, c, v, g * E_in[c], E_in[c]
        );
        TEST_CHECK(v * E_in[c] > 0.0);
      }
    }
    TEST_CHECK(gkyl_compare(avg(s.em, loc, 5, nb, 1), Bz, 1e-15));
    TEST_CHECK(gkyl_compare(avg(s.fluid[0], loc, 1, nb, 1), Mx, 1e-15));
    TEST_CHECK(gkyl_compare(avg(s.fluid[0], loc, 4, nb, 1), E0, 1e-15));
  }
  gkyl_array_release(sigma);
  gkyl_dg_calc_fluid_em_coupling_release(up);
  setup_release(&s, 1);
}

// Resistive layer coefficients against references computed with 80-digit decimal arithmetic
// (series for x < 1): g2 = exp(-x), phi = (1 - g2)/x, phi2 = (1 - phi)/x.
static void
test_layer_coeffs(void)
{
  const double ref[][4] = {
    {1e-300, 1, 1, 0.5},
    {1e-12, 0.99999999999900002, 0.99999999999949996, 0.49999999999983336},
    {1e-06, 0.99999900000050002, 0.99999950000016669, 0.499999833333375},
    {0.01, 0.99004983374916811, 0.99501662508319466, 0.49833749168053576},
    {0.5, 0.60653065971263342, 0.78693868057473315, 0.4261226388505337},
    {0.999999999999, 0.36787944117181021, 0.6321205588288219, 0.36787944117154597},
    {1.0, 0.36787944117144233, 0.63212055882855767, 0.36787944117144233},
    {1.000000000001, 0.36787944117107441, 0.63212055882829343, 0.36787944117133869},
    {3.0, 0.049787068367863944, 0.31673764387737868, 0.22775411870754045},
    {40.0, 4.2483542552915889e-18, 0.025000000000000001, 0.024375000000000001},
    {800.0, 0, 0.00125, 0.0012484375}
  };
  for (int i = 0; i < (int)(sizeof ref / sizeof ref[0]); ++i) {
    double g2, phi, phi2;
    fluid_em_coupling_layer_coeffs(ref[i][0], &g2, &phi, &phi2);
    TEST_CHECK(gkyl_compare(g2, ref[i][1], 1e-15));
    TEST_CHECK(gkyl_compare(phi, ref[i][2], 1e-15));
    TEST_CHECK(gkyl_compare(phi2, ref[i][3], 1e-15));
    TEST_MSG("x = %g: g2 %.17g phi %.17g phi2 %.17g", ref[i][0], g2, phi, phi2);
  }
  double g2, phi, phi2;
  fluid_em_coupling_layer_coeffs(0.0, &g2, &phi, &phi2);
  TEST_CHECK(g2 == 1.0 && phi == 1.0 && phi2 == 0.5);
}

// Resistive layer balance, 1x: a neutral species and an applied current J leave E = -J/(eps0 sigma)
// steady (sigma uniform), for sigma dt below and well above 1.
static void
test_resistive_balance(double dt)
{
  struct setup s;
  setup_init(&s, 1, 1);
  int nb = s.nc;
  double qbym[1] = {0.0}, eps0 = 1.3, sig = 2.5;
  double J[3] = {0.7, -1.1, 0.4};
  set_const_block(s.fluid[0], 0, nb, 1.0, 1);
  for (int c = 0; c < 3; ++c) {
    set_const_block(s.app_current, c, nb, J[c], 1);
    set_const_block(s.em, c, nb, -J[c] / (eps0 * sig), 1);
  }
  struct gkyl_array *sigma = mkarr(nb, s.local_ext.volume); // values at the nb = 2 nodes
  gkyl_array_clear(sigma, 0.0);
  for (int n = 0; n < nb; ++n) {
    gkyl_array_shiftc(sigma, sig, n);
  }

  struct gkyl_dg_calc_fluid_em_coupling *up = updater_new(&s, 1, qbym, NULL, eps0, false, sigma);
  advance(up, &s, dt);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local_ext, iter.idx);
    for (int c = 0; c < 3; ++c) {
      TEST_CHECK(gkyl_compare(avg(s.em, loc, c, nb, 1), -J[c] / (eps0 * sig), 1e-14));
    }
  }
  gkyl_array_release(sigma);
  gkyl_dg_calc_fluid_em_coupling_release(up);
  setup_release(&s, 1);
}

static void
eval_sigma(double t, const double *xn, double *restrict fout, void *ctx)
{
  const double *c = ctx; // {cdim, scale}
  double y = c[0] > 1 ? xn[1] : 0.3, z = c[0] > 2 ? xn[2] : -0.2;
  fout[0] = c[1] * (2.0 + sin(3.0 * xn[0]) + 0.5 * cos(2.0 * y) * cos(z));
}

// Values of f at the 2^cdim Gauss-Legendre nodes of each cell (row-major, the last direction
// fastest), the form in which the source solve takes sigma.
static void
sample_at_nodes(const struct setup *s, evalf_t f, void *ctx, struct gkyl_array *out)
{
  int cdim = s->cdim, node_lower[3] = {0, 0, 0}, node_upper[3] = {1, 1, 1};
  struct gkyl_range node_range;
  gkyl_range_init(&node_range, cdim, node_lower, node_upper);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    double xc[3], x[3];
    gkyl_rect_grid_cell_center(&s->grid, iter.idx, xc);
    double *o = gkyl_array_fetch(out, gkyl_range_idx(&s->local_ext, iter.idx));
    struct gkyl_range_iter node_iter;
    gkyl_range_iter_init(&node_iter, &node_range);
    while (gkyl_range_iter_next(&node_iter)) {
      for (int d = 0; d < cdim; ++d) {
        x[d] = xc[d] + 0.5 * s->grid.dx[d] * gkyl_gauss_ordinates_2[node_iter.idx[d]];
      }
      f(0.0, x, &o[gkyl_range_idx(&node_range, node_iter.idx)], ctx);
    }
  }
}

static double
layer_phi(double x)
{
  return x > 0.0 ? -expm1(-x) / x : 1.0;
}

// Resistive layer with the varying state (two species, E, B, external fields, applied
// acceleration and current) and a varying sigma: at each node the change of
// sum_s |M_s|^2/(2 rho_s) + eps0 |E|^2/2 equals dt sum_s Mbar_s.(qbym_s E_ext + a_s) - dt J_app.Ebar
// - eps0 sigma int |E|^2 dt, with E(t) = E^n exp(-sigma t) + S (1 - exp(-sigma t))/sigma the exact
// solution for the midpoint current S, and Ebar its time average.
static void
test_resistive_energy(int cdim, double scale)
{
  struct setup s;
  setup_init(&s, cdim, 2);
  int nb = s.nc;
  double qbym[2] = {-1.0, 0.5}, eps0 = 1.3, dt = 0.21;
  set_varying_state(&s, cdim);
  struct gkyl_array *sigma = mkarr(nb, s.local_ext.volume); // values at the nb = 2^cdim nodes
  double sig_ctx[2] = {cdim, scale};
  sample_at_nodes(&s, eval_sigma, sig_ctx, sigma);
  struct gkyl_array *M_old[2] = {
    mkarr(5 * nb, s.local_ext.volume), mkarr(5 * nb, s.local_ext.volume)
  };
  struct gkyl_array *em_old = mkarr(8 * nb, s.local_ext.volume);
  gkyl_array_copy(M_old[0], s.fluid[0]);
  gkyl_array_copy(M_old[1], s.fluid[1]);
  gkyl_array_copy(em_old, s.em);

  struct gkyl_dg_calc_fluid_em_coupling *up = updater_new(&s, 2, qbym, NULL, eps0, false, sigma);
  advance(up, &s, dt);

  double max_eerr = 0.0, max_loss = 0.0, min_x = 1e300, max_x = 0.0;
  int node_lower[3] = {0, 0, 0}, node_upper[3] = {1, 1, 1};
  struct gkyl_range node_range;
  gkyl_range_init(&node_range, cdim, node_lower, node_upper);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s.local_ext, iter.idx);
    const double *em_n = gkyl_array_cfetch(s.em, loc), *em_o = gkyl_array_cfetch(em_old, loc);
    const double *ext = gkyl_array_cfetch(s.ext_em, loc);
    const double *Ja = gkyl_array_cfetch(s.app_current, loc);
    const double *sg = gkyl_array_cfetch(sigma, loc);
    struct gkyl_range_iter node_iter;
    gkyl_range_iter_init(&node_iter, &node_range);
    while (gkyl_range_iter_next(&node_iter)) {
      double z[3];
      for (int d = 0; d < cdim; ++d) {
        z[d] = gkyl_gauss_ordinates_2[node_iter.idx[d]];
      }
      double sig = sg[gkyl_range_idx(&node_range, node_iter.idx)], x = sig * dt;
      min_x = fmin(min_x, x);
      max_x = fmax(max_x, x);
      double g2 = exp(-x), phi = layer_phi(x), phi2x = layer_phi(2.0 * x);
      double I1 = dt * phi2x, I2 = dt * dt * (phi - phi2x) / x,
             I3 = dt * dt * dt * (1.0 - 2.0 * phi + phi2x) / (x * x);
      double de = 0.0, work = 0.0, intE2 = 0.0;
      for (int c = 0; c < 3; ++c) {
        double En = s.basis.eval_expand(z, &em_n[c * nb]),
               Eo = s.basis.eval_expand(z, &em_o[c * nb]);
        double S = (En - g2 * Eo) / (dt * phi); // midpoint current of the exact solution
        double Ebar = phi * Eo + (1.0 - phi) / x * dt * S;
        de += 0.5 * eps0 * (En * En - Eo * Eo);
        work -= dt * Ebar * s.basis.eval_expand(z, &Ja[c * nb]);
        intE2 += Eo * Eo * I1 + 2.0 * Eo * S * I2 + S * S * I3;
      }
      for (int sp = 0; sp < 2; ++sp) {
        const double *Mn = gkyl_array_cfetch(s.fluid[sp], loc),
                     *Mo = gkyl_array_cfetch(M_old[sp], loc);
        const double *acc = gkyl_array_cfetch(s.app_accel[sp], loc);
        double rq = s.basis.eval_expand(z, Mn);
        for (int c = 0; c < 3; ++c) {
          double a = s.basis.eval_expand(z, &Mn[(1 + c) * nb]),
                 b = s.basis.eval_expand(z, &Mo[(1 + c) * nb]);
          de += 0.5 * (a * a - b * b) / rq;
          work += dt * 0.5 * (a + b) *
                  (qbym[sp] * s.basis.eval_expand(z, &ext[c * nb]) +
                   s.basis.eval_expand(z, &acc[c * nb]));
        }
      }
      double loss = eps0 * sig * intE2;
      max_loss = fmax(max_loss, loss);
      max_eerr = fmax(max_eerr, fabs(de - (work - loss)));
    }
  }
  TEST_CHECK(max_loss > 1e-3);
  TEST_CHECK(max_eerr < 1e-12);
  TEST_MSG(
    "cdim=%d, sigma dt in [%g, %g]: nodal energy residual %g (largest loss %g)", cdim, min_x, max_x,
    max_eerr, max_loss
  );
  gkyl_array_release(sigma);
  gkyl_array_release(em_old);
  gkyl_array_release(M_old[0]);
  gkyl_array_release(M_old[1]);
  gkyl_dg_calc_fluid_em_coupling_release(up);
  setup_release(&s, 2);
}

// Resistive layer and no layer, 2x varying state: sigma = 0 gives bitwise the result of
// sigma = NULL, and sigma dt = 1e-13 agrees with it to round-off.
static void
test_resistive_null(void)
{
  int cdim = 2;
  double qbym[2] = {-1.0, 0.5}, eps0 = 1.3, dt = 0.21;
  double sig_vals[2] = {0.0, 1e-13 / 0.21};
  struct setup s0;
  setup_init(&s0, cdim, 2);
  set_varying_state(&s0, cdim);
  int nb = s0.nc;
  struct gkyl_dg_calc_fluid_em_coupling *up = updater_new(&s0, 2, qbym, NULL, eps0, false, NULL);
  advance(up, &s0, dt);

  for (int k = 0; k < 2; ++k) {
    struct setup s1;
    setup_init(&s1, cdim, 2);
    set_varying_state(&s1, cdim);
    struct gkyl_array *sigma = mkarr(nb, s1.local_ext.volume); // values at the nb = 4 nodes
    gkyl_array_clear(sigma, 0.0);
    for (int n = 0; n < nb; ++n) {
      gkyl_array_shiftc(sigma, sig_vals[k], n);
    }
    struct gkyl_dg_calc_fluid_em_coupling *up_layer =
      updater_new(&s1, 2, qbym, NULL, eps0, false, sigma);
    advance(up_layer, &s1, dt);
    gkyl_dg_calc_fluid_em_coupling_release(up_layer);
    long n_em = s0.em->size * s0.em->ncomp, n_fl = s0.fluid[0]->size * s0.fluid[0]->ncomp;
    if (k == 0) {
      TEST_CHECK(memcmp(s0.em->data, s1.em->data, n_em * sizeof(double)) == 0);
      for (int sp = 0; sp < 2; ++sp) {
        TEST_CHECK(memcmp(s0.fluid[sp]->data, s1.fluid[sp]->data, n_fl * sizeof(double)) == 0);
      }
    } else {
      double max_diff = 0.0;
      const double *a = s0.em->data, *b = s1.em->data;
      for (long i = 0; i < n_em; ++i) {
        max_diff = fmax(max_diff, fabs(a[i] - b[i]));
      }
      for (int sp = 0; sp < 2; ++sp) {
        a = s0.fluid[sp]->data;
        b = s1.fluid[sp]->data;
        for (long i = 0; i < n_fl; ++i) {
          max_diff = fmax(max_diff, fabs(a[i] - b[i]));
        }
      }
      TEST_CHECK(max_diff < 1e-12);
      TEST_MSG("sigma dt = 1e-13: largest difference to no layer %g", max_diff);
    }
    gkyl_array_release(sigma);
    setup_release(&s1, 2);
  }
  gkyl_dg_calc_fluid_em_coupling_release(up);
  setup_release(&s0, 2);
}

void
test_resistive_layer_1x()
{
  test_resistive_layer(0.37);
}
void
test_resistive_layer_stiff()
{
  test_resistive_layer(4.0);
}

void
test_resistive_balance_1x()
{
  test_resistive_balance(0.3);
}
void
test_resistive_balance_stiff()
{
  test_resistive_balance(7.0);
}
void
test_resistive_energy_1x()
{
  test_resistive_energy(1, 1.0);
}
void
test_resistive_energy_2x()
{
  test_resistive_energy(2, 1.0);
}
void
test_resistive_energy_3x()
{
  test_resistive_energy(3, 1.0);
}
void
test_resistive_energy_stiff()
{
  test_resistive_energy(2, 20.0);
}

// Deterministic pseudo-random number in (-1, 1).
static double
node_rand(unsigned *seed)
{
  *seed = *seed * 1664525u + 1013904223u;
  return 2.0 * ((*seed >> 8) / 16777216.0) - 1.0;
}

// The direct solve of a node over stiff and non-stiff regimes. With the midpoint values
// Mbar = (M^{n+1} + M^n)/2 and Ebar = (E^{n+1} + (phi^2/phi2 - g2) E^n) phi2/phi recovered from
// the result, the residuals of
//   Mbar_s - h_s (rho_s Ebar + Mbar_s x B) = M_s^n + dt/2 rho_s (qbym_s E_ext + a_s),
//   eps0 Ebar + dt phi2 sum_s qbym_s Mbar_s = eps0 phi E^n - dt phi2 J_app
// (no sum for a static field) are compared with the largest term of each equation. Without
// external terms and layer, sum_s |M_s|^2/(2 rho_s) + eps0 |E|^2/2 is conserved.
static void
test_node_solve(void)
{
  double freq_dt[4] = {1.0e-3, 1.0, 30.0, 1.0e3}, layer_x[3] = {0.0, 0.7, 50.0};
  double qbym[3] = {-1836.0, 1.0, 0.0625}, eps0 = 1.3, dt = 0.37;
  unsigned seed = 2026u;
  double max_mom = 0.0, max_amp = 0.0, max_inv = 0.0;
  for (int ns = 1; ns <= 3; ++ns) {
    for (int iw = 0; iw < 4; ++iw) {
      for (int ic = -1; ic < 4; ++ic) { // -1: B = 0
        for (int is_static = 0; is_static < 2; ++is_static) {
          for (int ix = 0; ix < 4; ++ix) { // 3: no external terms, no layer (invariant)
            bool is_free = ix == 3;
            double g2, phi, phi2;
            fluid_em_coupling_layer_coeffs(is_free ? 0.0 : layer_x[ix], &g2, &phi, &phi2);
            double B_mag = ic < 0 ? 0.0 : freq_dt[ic] / (dt * fabs(qbym[0]));
            // momenta and accelerations species after species, [3 s + c]
            double rho[3], M[9], M_old[9], accel[9], E[3], E_old[3], ext_E[3], B[3], J[3];
            for (int s = 0; s < ns; ++s) {
              rho[s] = eps0 * freq_dt[iw] * freq_dt[iw] / (dt * dt * qbym[s] * qbym[s]) *
                       (1.0 + 0.3 * node_rand(&seed));
              for (int c = 0; c < 3; ++c) {
                M[3 * s + c] = M_old[3 * s + c] = rho[s] * node_rand(&seed);
                accel[3 * s + c] = is_free ? 0.0 : node_rand(&seed);
              }
            }
            for (int c = 0; c < 3; ++c) {
              E[c] = E_old[c] = node_rand(&seed);
              ext_E[c] = is_free ? 0.0 : node_rand(&seed);
              J[c] = is_free ? 0.0 : node_rand(&seed);
              B[c] = B_mag * node_rand(&seed);
            }
            fluid_em_coupling_node_solve(
              ns, qbym, eps0, is_static, dt, g2, phi, phi2, rho, accel, ext_E, B, J, M, E
            );

            double Ebar[3], amp_res[3], amp_scale[3];
            for (int c = 0; c < 3; ++c) {
              Ebar[c] = (E[c] + (phi * phi / phi2 - g2) * E_old[c]) * phi2 / phi;
              amp_res[c] = eps0 * Ebar[c] - eps0 * phi * E_old[c] + dt * phi2 * J[c];
              amp_scale[c] = fmax(fabs(eps0 * Ebar[c]), fabs(eps0 * phi * E_old[c]));
            }
            double inv_old = 0.0, inv_new = 0.0;
            for (int s = 0; s < ns; ++s) {
              double h = 0.5 * dt * qbym[s], Mbar[3];
              for (int c = 0; c < 3; ++c) {
                Mbar[c] = 0.5 * (M[3 * s + c] + M_old[3 * s + c]);
                inv_old += 0.5 * M_old[3 * s + c] * M_old[3 * s + c] / rho[s];
                inv_new += 0.5 * M[3 * s + c] * M[3 * s + c] / rho[s];
              }
              double MxB[3] = {
                Mbar[1] * B[2] - Mbar[2] * B[1], Mbar[2] * B[0] - Mbar[0] * B[2],
                Mbar[0] * B[1] - Mbar[1] * B[0]
              };
              for (int c = 0; c < 3; ++c) {
                double rhs =
                  M_old[3 * s + c] + 0.5 * dt * rho[s] * (qbym[s] * ext_E[c] + accel[3 * s + c]);
                double res = Mbar[c] - h * (rho[s] * Ebar[c] + MxB[c]) - rhs;
                double scale = fmax(
                  fmax(fabs(Mbar[c]), fabs(rhs)), fmax(fabs(h * rho[s] * Ebar[c]), fabs(h * MxB[c]))
                );
                // the equation as a whole: its largest term over the three components
                for (int d = 0; d < 3; ++d) {
                  scale = fmax(scale, fmax(fabs(Mbar[d]), fabs(M_old[3 * s + d])));
                }
                max_mom = fmax(max_mom, fabs(res) / scale);
                if (!is_static) {
                  amp_res[c] += dt * phi2 * qbym[s] * Mbar[c];
                  amp_scale[c] = fmax(amp_scale[c], fabs(dt * phi2 * qbym[s] * Mbar[c]));
                }
              }
            }
            double amp_max = fmax(amp_scale[0], fmax(amp_scale[1], amp_scale[2]));
            for (int c = 0; c < 3; ++c) {
              max_amp = fmax(max_amp, fabs(amp_res[c]) / amp_max);
              inv_old += 0.5 * eps0 * E_old[c] * E_old[c];
              inv_new += 0.5 * eps0 * E[c] * E[c];
            }
            if (is_free && !is_static) {
              max_inv = fmax(max_inv, fabs(inv_new - inv_old) / inv_old);
            }
          }
        }
      }
    }
  }
  TEST_CHECK(max_mom < 1e-12);
  TEST_MSG("momentum residual relative to the largest term %g", max_mom);
  TEST_CHECK(max_amp < 1e-12);
  TEST_MSG("Ampere residual relative to the largest term %g", max_amp);
  TEST_CHECK(max_inv < 1e-12);
  TEST_MSG("relative change of the quadratic invariant %g", max_inv);
}

// Product of a 3x3 matrix, or of its transpose, with a vector.
static void
mat_vec(const double mat[3][3], bool is_transpose, const double *v, double *out)
{
  for (int i = 0; i < 3; ++i) {
    out[i] = 0.0;
    for (int j = 0; j < 3; ++j) {
      out[i] += (is_transpose ? mat[j][i] : mat[i][j]) * v[j];
    }
  }
}

// The direct solve of a node at strong magnetization, omega_p dt from 1e-2 to 1e6 and Omega dt
// from 1 to 1e12 (one to three species: electrons, ions and a heavy species; a pair and a third
// species; three species of which two have the same charge to mass ratio). With B along z the
// Cartesian components of a vector are its parts along and across B. The same node rotated to a
// general orientation, solved, and rotated back gives the same result to round-off only if the
// solve keeps the two parts apart, since the field responds less along B than across it by up to
// 1 + min(sum_s (omega_ps dt)^2/4, max_s (Omega_s dt)^2/4).
static void
test_node_solve_magnetized(void)
{
  // rotations about z and x by angles with exactly representable sine and cosine
  const double rot_z[3][3] = {{0.6, -0.8, 0.0}, {0.8, 0.6, 0.0}, {0.0, 0.0, 1.0}};
  const double rot_x[3][3] = {
    {1.0, 0.0, 0.0}, {0.0, 5.0 / 13.0, -12.0 / 13.0}, {0.0, 12.0 / 13.0, 5.0 / 13.0}
  };
  double rot[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      rot[i][j] = 0.0;
      for (int k = 0; k < 3; ++k) {
        rot[i][j] += rot_x[i][k] * rot_z[k][j];
      }
    }
  }
  double plasma_dt[5] = {1.0e-2, 1.0, 1.0e2, 1.0e4, 1.0e6};
  double gyro_dt[6] = {1.0, 1.0e2, 1.0e4, 1.0e6, 1.0e8, 1.0e12};
  double qbym_sets[3][3] = {{-1836.0, 1.0, 0.0625}, {-1.0, 1.0, 0.25}, {-1.0, 1.0, -1.0}};
  double eps0 = 1.3, dt = 0.37, zero[3] = {0.0, 0.0, 0.0};
  unsigned seed = 4242u;
  double max_mom = 0.0, max_field = 0.0;
  for (int iw = 0; iw < 5; ++iw) {
    for (int ic = 0; ic < 6; ++ic) {
      for (int rep = 0; rep < 60; ++rep) {
        const double *qbym = qbym_sets[rep % 3];
        int ns = 1 + rep % 3;
        double B[3] = {0.0, 0.0, gyro_dt[ic] / (dt * fabs(qbym[0]))}, B_rot[3];
        double rho[3], M[9], M_old[9], M_rot[9], accel[9], accel_rot[9];
        double E[3], E_old[3], E_rot[3], J[3], J_rot[3];
        for (int s = 0; s < ns; ++s) {
          rho[s] = eps0 * plasma_dt[iw] * plasma_dt[iw] / (dt * dt * qbym[s] * qbym[s]) *
                   (1.0 + 0.3 * node_rand(&seed));
          for (int c = 0; c < 3; ++c) {
            M[3 * s + c] = M_old[3 * s + c] = rho[s] * node_rand(&seed);
            accel[3 * s + c] = node_rand(&seed);
          }
          mat_vec(rot, false, &M[3 * s], &M_rot[3 * s]);
          mat_vec(rot, false, &accel[3 * s], &accel_rot[3 * s]);
        }
        for (int c = 0; c < 3; ++c) {
          E[c] = E_old[c] = node_rand(&seed);
          J[c] = node_rand(&seed);
        }
        mat_vec(rot, false, E, E_rot);
        mat_vec(rot, false, B, B_rot);
        mat_vec(rot, false, J, J_rot);
        fluid_em_coupling_node_solve(
          ns, qbym, eps0, false, dt, 1.0, 1.0, 0.5, rho, accel, zero, B, J, M, E
        );
        fluid_em_coupling_node_solve(
          ns, qbym, eps0, false, dt, 1.0, 1.0, 0.5, rho, accel_rot, zero, B_rot, J_rot, M_rot, E_rot
        );
        // differences in units of the old and the new vector
        double back[3], norm_sq = 0.0, diff = 0.0;
        mat_vec(rot, true, E_rot, back);
        for (int c = 0; c < 3; ++c) {
          norm_sq += E[c] * E[c] + E_old[c] * E_old[c];
          diff = fmax(diff, fabs(back[c] - E[c]));
        }
        max_field = fmax(max_field, diff / sqrt(norm_sq));
        for (int s = 0; s < ns; ++s) {
          mat_vec(rot, true, &M_rot[3 * s], back);
          norm_sq = 0.0;
          diff = 0.0;
          for (int c = 0; c < 3; ++c) {
            norm_sq += M[3 * s + c] * M[3 * s + c] + M_old[3 * s + c] * M_old[3 * s + c];
            diff = fmax(diff, fabs(back[c] - M[3 * s + c]));
          }
          max_mom = fmax(max_mom, diff / sqrt(norm_sq));
        }
      }
    }
  }
  TEST_CHECK(max_mom < 1.0e-12);
  TEST_MSG("momentum of the rotated node against the node with B along z %.3e", max_mom);
  TEST_CHECK(max_field < 1.0e-12);
  TEST_MSG("E of the rotated node against the node with B along z %.3e", max_field);
}

// The direct solve of a node with an external electric field up to 1e6 times E, omega_p dt from
// 1e-2 to 1e6 and Omega dt from 0 to 1e8 (one to three species). Without a resistive layer, E_ext
// adds to the time-centred E in the momentum equations, so the node with (E, E_ext) and the node
// with (E + E_ext, 0) have the same momenta and fields that differ by E_ext. For omega_p dt >> 1
// the field of the plasma shields E_ext, and the momenta agree to their own round-off only if
// the impulse dt/2 rho_s qbym_s E_ext does not enter them as a term that has to cancel. The sum
// E + E_ext of the second node is rounded, which moves its momenta by round-off of the part of
// the impulse that is not shielded, impulse/(1 + sum_s (omega_ps dt)^2/4): that is added to the
// scale of the momenta.
static void
test_node_solve_ext_field(void)
{
  double plasma_dt[5] = {1.0e-2, 1.0, 1.0e2, 1.0e4, 1.0e6};
  double gyro_dt[5] = {0.0, 1.0, 1.0e2, 1.0e4, 1.0e8}, ext_mag[3] = {1.0, 1.0e3, 1.0e6};
  double qbym_sets[3][3] = {{-1836.0, 1.0, 0.0625}, {-1.0, 1.0, 0.25}, {-1.0, 1.0, -1.0}};
  double eps0 = 1.3, dt = 0.37, zero[3] = {0.0, 0.0, 0.0};
  unsigned seed = 777u;
  double max_mom = 0.0, max_field = 0.0;
  for (int iw = 0; iw < 5; ++iw) {
    for (int ie = 0; ie < 3; ++ie) {
      for (int ic = 0; ic < 5; ++ic) {
        for (int rep = 0; rep < 30; ++rep) {
          const double *qbym = qbym_sets[rep % 3];
          int ns = 1 + rep % 3;
          double rho[3], M[9], M_old[9], M_sum[9], accel[9];
          double E[3], E_old[3], E_sum[3], ext_E[3], B[3], J[3];
          double stiff_plasma = 0.0;
          for (int s = 0; s < ns; ++s) {
            rho[s] = eps0 * plasma_dt[iw] * plasma_dt[iw] / (dt * dt * qbym[s] * qbym[s]) *
                     (1.0 + 0.3 * node_rand(&seed));
            stiff_plasma += 0.25 * dt * dt * qbym[s] * qbym[s] * rho[s] / eps0;
            for (int c = 0; c < 3; ++c) {
              M[3 * s + c] = M_old[3 * s + c] = M_sum[3 * s + c] = rho[s] * node_rand(&seed);
              accel[3 * s + c] = node_rand(&seed);
            }
          }
          double ext_sq = 0.0;
          for (int c = 0; c < 3; ++c) {
            E[c] = E_old[c] = node_rand(&seed);
            ext_E[c] = ext_mag[ie] * node_rand(&seed);
            J[c] = node_rand(&seed);
            B[c] = gyro_dt[ic] / (dt * fabs(qbym[0])) * node_rand(&seed);
            E_sum[c] = E_old[c] + ext_E[c];
            ext_sq += ext_E[c] * ext_E[c];
          }
          fluid_em_coupling_node_solve(
            ns, qbym, eps0, false, dt, 1.0, 1.0, 0.5, rho, accel, ext_E, B, J, M, E
          );
          fluid_em_coupling_node_solve(
            ns, qbym, eps0, false, dt, 1.0, 1.0, 0.5, rho, accel, zero, B, J, M_sum, E_sum
          );
          double norm_sq = ext_sq, diff = 0.0;
          for (int c = 0; c < 3; ++c) {
            norm_sq += E[c] * E[c] + E_old[c] * E_old[c];
            diff = fmax(diff, fabs(E_sum[c] - ext_E[c] - E[c]));
          }
          max_field = fmax(max_field, diff / sqrt(norm_sq));
          for (int s = 0; s < ns; ++s) {
            double impulse = 0.5 * dt * fabs(qbym[s]) * rho[s] * sqrt(ext_sq);
            norm_sq = 0.0;
            diff = 0.0;
            for (int c = 0; c < 3; ++c) {
              norm_sq += M[3 * s + c] * M[3 * s + c] + M_old[3 * s + c] * M_old[3 * s + c];
              diff = fmax(diff, fabs(M_sum[3 * s + c] - M[3 * s + c]));
            }
            max_mom = fmax(max_mom, diff / (sqrt(norm_sq) + impulse / (1.0 + stiff_plasma)));
          }
        }
      }
    }
  }
  TEST_CHECK(max_mom < 1.0e-13);
  TEST_MSG("momentum with (E, E_ext) against (E + E_ext, 0) %.3e", max_mom);
  TEST_CHECK(max_field < 1.0e-12);
  TEST_MSG("E with (E, E_ext) against (E + E_ext, 0), less E_ext %.3e", max_field);
}

// The known currents of the step, 2x varying state: the applied current given at the nodes and
// the same current given as an expansion with the other known currents give the same update to
// round-off (the solve takes their sum at each node).
static void
test_current_split(void)
{
  int cdim = 2;
  struct setup s0, s1;
  setup_init(&s0, cdim, 2);
  setup_init(&s1, cdim, 2);
  int nb = s0.nc;
  double qbym[2] = {-1.0, 0.5}, eps0 = 1.3, dt = 0.21;
  set_varying_state(&s0, cdim);
  set_varying_state(&s1, cdim);
  gkyl_array_copy(s1.curl_current, s1.app_current);
  gkyl_array_clear(s1.app_current, 0.0);

  struct gkyl_dg_calc_fluid_em_coupling *up = updater_new(&s0, 2, qbym, NULL, eps0, false, NULL);
  struct gkyl_array *em_old = mkarr(8 * nb, s0.local_ext.volume);
  gkyl_array_copy(em_old, s0.em);
  struct gkyl_dg_calc_fluid_em_coupling *up_split =
    updater_new(&s1, 2, qbym, NULL, eps0, false, NULL);
  advance(up, &s0, dt);
  advance(up_split, &s1, dt);
  gkyl_dg_calc_fluid_em_coupling_release(up_split);

  double max_diff = 0.0, max_change = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s0.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s0.local, iter.idx);
    const double *em0 = gkyl_array_cfetch(s0.em, loc), *em1 = gkyl_array_cfetch(s1.em, loc);
    const double *em_start = gkyl_array_cfetch(em_old, loc);
    for (int k = 0; k < 3 * nb; ++k) {
      max_diff = fmax(max_diff, fabs(em0[k] - em1[k]));
      max_change = fmax(max_change, fabs(em0[k] - em_start[k]));
    }
    for (int i = 0; i < 2; ++i) {
      const double *f0 = gkyl_array_cfetch(s0.fluid[i], loc),
                   *f1 = gkyl_array_cfetch(s1.fluid[i], loc);
      for (int k = 0; k < 5 * nb; ++k) {
        max_diff = fmax(max_diff, fabs(f0[k] - f1[k]));
      }
    }
  }
  TEST_CHECK(max_change > 1.0e-2); // the step changes E
  TEST_CHECK(max_diff < 1.0e-14);
  TEST_MSG("largest difference %g (largest change of E %g)", max_diff, max_change);

  gkyl_array_release(em_old);
  gkyl_dg_calc_fluid_em_coupling_release(up);
  setup_release(&s0, 2);
  setup_release(&s1, 2);
}

// A state of any number of species for the solve of the updater: every array of the solve with
// values that vary from cell to cell and from mode to mode, positive densities at the nodes, and
// species that alternate in the sign of their charge and, if mixed_energy, in carrying an energy.
struct multi_data {
  int cdim, num_nodes, num_species;
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext;
  double qbym[GKYL_MAX_SPECIES];
  bool has_energy[GKYL_MAX_SPECIES];
  struct gkyl_array *app_accel[GKYL_MAX_SPECIES], *fluid[GKYL_MAX_SPECIES];
  struct gkyl_array *ext_em, *app_current, *curl_current, *sigma, *em;
};

// A value in [-0.5, 0.5) that depends on its four labels.
static double
multi_value(int array, int species, long loc, int comp)
{
  double x = 43758.5453 * sin(12.9898 * array + 78.233 * species + 0.37719 * loc + 4.581 * comp);
  return x - floor(x) - 0.5;
}

static void
multi_fill(struct gkyl_array *arr, int array, int species, double scale)
{
  for (long loc = 0; loc < arr->size; ++loc) {
    double *d = gkyl_array_fetch(arr, loc);
    for (int k = 0; k < arr->ncomp; ++k) {
      d[k] = scale * multi_value(array, species, loc, k);
    }
  }
}

static struct multi_data
multi_data_new(int cdim, int num_species, bool mixed_energy)
{
  struct multi_data dat = {.cdim = cdim, .num_species = num_species};
  double lower[3] = {-1.0, -1.0, -1.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {5, 3, 2}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  gkyl_cart_modal_serendip(&dat.basis, cdim, 1);
  gkyl_create_grid_ranges(&grid, ghost, &dat.local_ext, &dat.local);
  int nb = dat.basis.num_basis;
  long vol = dat.local_ext.volume;
  dat.num_nodes = nb;
  for (int n = 0; n < num_species; ++n) {
    dat.qbym[n] = (n % 2 == 0 ? -1.0 : 0.5) / (1.0 + 0.3 * n);
    dat.has_energy[n] = !mixed_energy || n % 3 != 1;
    dat.app_accel[n] = mkarr(3 * nb, vol);
    dat.fluid[n] = mkarr(5 * nb, vol);
    multi_fill(dat.app_accel[n], 0, n, 0.4);
    multi_fill(dat.fluid[n], 1, n, 1.0);
    for (long loc = 0; loc < vol; ++loc) {
      double *fluid_d = gkyl_array_fetch(dat.fluid[n], loc);
      // density: an average between 1.5 and 2.5 and small higher modes, so positive at the nodes
      for (int k = 0; k < nb; ++k) {
        fluid_d[k] *= 0.1;
      }
      fluid_d[0] = (2.0 + multi_value(2, n, loc, 0)) * pow(sqrt(2.0), cdim);
      // energy: the average well above the bulk kinetic energy
      fluid_d[4 * nb] += 5.0 * pow(sqrt(2.0), cdim);
    }
  }
  dat.ext_em = mkarr(6 * nb, vol); // at the nodes
  dat.app_current = mkarr(3 * nb, vol); // at the nodes
  dat.curl_current = mkarr(3 * nb, vol);
  dat.sigma = mkarr(nb, vol); // at the nodes, between 0.5 and 1.5
  dat.em = mkarr(8 * nb, vol);
  multi_fill(dat.ext_em, 3, 0, 0.6);
  multi_fill(dat.app_current, 4, 0, 0.3);
  multi_fill(dat.curl_current, 5, 0, 0.5);
  multi_fill(dat.sigma, 6, 0, 1.0);
  for (int k = 0; k < nb; ++k) {
    gkyl_array_shiftc(dat.sigma, 1.0, k);
  }
  multi_fill(dat.em, 7, 0, 1.5);
  return dat;
}

static void
multi_data_release(struct multi_data *dat)
{
  for (int n = 0; n < dat->num_species; ++n) {
    gkyl_array_release(dat->app_accel[n]);
    gkyl_array_release(dat->fluid[n]);
  }
  gkyl_array_release(dat->ext_em);
  gkyl_array_release(dat->app_current);
  gkyl_array_release(dat->curl_current);
  gkyl_array_release(dat->sigma);
  gkyl_array_release(dat->em);
}

// The updater of a multi-species state, with the arrays given (those of the state, or their
// copies on the device).
static struct gkyl_dg_calc_fluid_em_coupling *
multi_updater_new(
  const struct multi_data *dat, struct gkyl_array *const app_accel[],
  const struct gkyl_array *ext_em, const struct gkyl_array *app_current,
  const struct gkyl_array *curl_current, const struct gkyl_array *sigma, bool is_field_static,
  bool use_gpu
)
{
  const struct gkyl_array *accels[GKYL_MAX_SPECIES];
  for (int n = 0; n < dat->num_species; ++n) {
    accels[n] = app_accel[n];
  }
  return gkyl_dg_calc_fluid_em_coupling_inew(&(struct gkyl_dg_calc_fluid_em_coupling_inp){
    .conf_basis = &dat->basis,
    .conf_range = &dat->local,
    .num_species = dat->num_species,
    .qbym = dat->qbym,
    .has_energy = dat->has_energy,
    .app_accel = accels,
    .ext_em = ext_em,
    .app_current = app_current,
    .curl_current = curl_current,
    .sigma = sigma,
    .epsilon0 = 1.3,
    .is_field_static = is_field_static,
    .use_gpu = use_gpu,
  });
}

// Any number of species (no layer, the known currents as an expansion): the densities and the
// energy block of a species without an energy are untouched, Ampere's law holds mode by mode, and
// at every node the kinetic plus field energy changes by the work of the external terms and of
// the known current, and the energy of a species that has one by its bulk kinetic energy. The
// updater holds one reference to each of its arrays while it lives.
static void
test_multi_species(int cdim, int num_species)
{
  struct multi_data dat = multi_data_new(cdim, num_species, true);
  int nb = dat.num_nodes;
  double eps0 = 1.3, dt = 0.21;
  gkyl_array_clear(dat.app_current, 0.0);

  struct gkyl_array *fluid_old[GKYL_MAX_SPECIES];
  for (int n = 0; n < num_species; ++n) {
    fluid_old[n] = mkarr(5 * nb, dat.local_ext.volume);
    gkyl_array_copy(fluid_old[n], dat.fluid[n]);
  }
  struct gkyl_array *em_old = mkarr(8 * nb, dat.local_ext.volume);
  gkyl_array_copy(em_old, dat.em);

  struct gkyl_dg_calc_fluid_em_coupling *up = multi_updater_new(
    &dat, dat.app_accel, dat.ext_em, dat.app_current, dat.curl_current, NULL, false, false
  );
  TEST_CHECK(dat.ext_em->ref_count.count == 2);
  TEST_CHECK(dat.app_accel[num_species - 1]->ref_count.count == 2);
  gkyl_dg_calc_fluid_em_coupling_advance(up, dt, dat.fluid, dat.em);
  gkyl_dg_calc_fluid_em_coupling_release(up);
  TEST_CHECK(dat.ext_em->ref_count.count == 1);
  TEST_CHECK(dat.app_current->ref_count.count == 1);
  TEST_CHECK(dat.curl_current->ref_count.count == 1);
  TEST_CHECK(dat.app_accel[num_species - 1]->ref_count.count == 1);

  int node_lower[3] = {0, 0, 0}, node_upper[3] = {1, 1, 1};
  struct gkyl_range node_range;
  gkyl_range_init(&node_range, cdim, node_lower, node_upper);
  double max_ampere = 0.0, max_energy = 0.0, max_fluid_energy = 0.0, max_change = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &dat.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&dat.local, iter.idx);
    const double *em_n = gkyl_array_cfetch(dat.em, loc), *em_o = gkyl_array_cfetch(em_old, loc);
    const double *ext = gkyl_array_cfetch(dat.ext_em, loc);
    const double *curl = gkyl_array_cfetch(dat.curl_current, loc);
    // Ampere's law mode by mode: eps0 (E_new - E_old) = -dt (sum_s qbym_s Mbar_s + J)
    for (int c = 0; c < 3; ++c) {
      for (int k = 0; k < nb; ++k) {
        double lhs = eps0 * (em_n[c * nb + k] - em_o[c * nb + k]);
        double rhs = -dt * curl[c * nb + k];
        for (int n = 0; n < num_species; ++n) {
          const double *fn = gkyl_array_cfetch(dat.fluid[n], loc),
                       *fo = gkyl_array_cfetch(fluid_old[n], loc);
          rhs -= dt * dat.qbym[n] * 0.5 * (fn[(1 + c) * nb + k] + fo[(1 + c) * nb + k]);
        }
        max_ampere = fmax(max_ampere, fabs(lhs - rhs));
        max_change = fmax(max_change, fabs(lhs));
      }
    }
    for (int k = 3 * nb; k < 8 * nb; ++k) {
      TEST_CHECK(em_n[k] == em_o[k]); // B and the correction potentials are untouched
    }
    for (int n = 0; n < num_species; ++n) {
      const double *fn = gkyl_array_cfetch(dat.fluid[n], loc),
                   *fo = gkyl_array_cfetch(fluid_old[n], loc);
      for (int k = 0; k < nb; ++k) {
        TEST_CHECK(fn[k] == fo[k]); // the density is untouched
        TEST_CHECK(dat.has_energy[n] || fn[4 * nb + k] == fo[4 * nb + k]);
      }
    }
    // energy at the nodes
    struct gkyl_range_iter node_iter;
    gkyl_range_iter_init(&node_iter, &node_range);
    while (gkyl_range_iter_next(&node_iter)) {
      long q = gkyl_range_idx(&node_range, node_iter.idx);
      double z[3];
      for (int d = 0; d < cdim; ++d) {
        z[d] = gkyl_gauss_ordinates_2[node_iter.idx[d]];
      }
      double de = 0.0, work = 0.0;
      for (int c = 0; c < 3; ++c) {
        double e_new = dat.basis.eval_expand(z, &em_n[c * nb]),
               e_old = dat.basis.eval_expand(z, &em_o[c * nb]);
        de += 0.5 * eps0 * (e_new * e_new - e_old * e_old);
        work -= dt * 0.5 * (e_new + e_old) * dat.basis.eval_expand(z, &curl[c * nb]);
      }
      for (int n = 0; n < num_species; ++n) {
        const double *fn = gkyl_array_cfetch(dat.fluid[n], loc),
                     *fo = gkyl_array_cfetch(fluid_old[n], loc);
        const double *acc = gkyl_array_cfetch(dat.app_accel[n], loc);
        double rho = dat.basis.eval_expand(z, fn), dke = 0.0;
        TEST_CHECK(rho > 0.5);
        for (int c = 0; c < 3; ++c) {
          double m_new = dat.basis.eval_expand(z, &fn[(1 + c) * nb]),
                 m_old = dat.basis.eval_expand(z, &fo[(1 + c) * nb]);
          dke += 0.5 * (m_new * m_new - m_old * m_old) / rho;
          work += dt * 0.5 * (m_new + m_old) *
                  (dat.qbym[n] * ext[6 * q + c] + dat.basis.eval_expand(z, &acc[c * nb]));
        }
        de += dke;
        if (dat.has_energy[n]) {
          double de_fluid =
            dat.basis.eval_expand(z, &fn[4 * nb]) - dat.basis.eval_expand(z, &fo[4 * nb]);
          max_fluid_energy = fmax(max_fluid_energy, fabs(de_fluid - dke));
        }
      }
      max_energy = fmax(max_energy, fabs(de - work));
    }
  }
  TEST_CHECK(max_change > 0.01);
  TEST_CHECK(max_ampere < 1e-12);
  TEST_MSG("%dx, %d species: Ampere residual %g", cdim, num_species, max_ampere);
  TEST_CHECK(max_energy < 1e-12);
  TEST_MSG("%dx, %d species: nodal energy residual %g", cdim, num_species, max_energy);
  TEST_CHECK(max_fluid_energy < 1e-12);
  TEST_MSG(
    "%dx, %d species: fluid energy against the bulk kinetic energy %g", cdim, num_species,
    max_fluid_energy
  );

  for (int n = 0; n < num_species; ++n) {
    gkyl_array_release(fluid_old[n]);
  }
  gkyl_array_release(em_old);
  multi_data_release(&dat);
}

static void
test_multi_species_1x(void)
{
  test_multi_species(1, 3);
  test_multi_species(1, 5);
}

static void
test_multi_species_2x(void)
{
  test_multi_species(2, 3);
  test_multi_species(2, GKYL_MAX_SPECIES);
}

static void
test_multi_species_3x(void)
{
  test_multi_species(3, 4);
  test_multi_species(3, GKYL_MAX_SPECIES);
}

#ifdef GKYL_HAVE_CUDA

// A new device array with the values of a host array.
static struct gkyl_array *
mkarr_dev(const struct gkyl_array *arr_ho)
{
  struct gkyl_array *arr_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, arr_ho->ncomp, arr_ho->size);
  gkyl_array_copy(arr_dev, arr_ho);
  return arr_dev;
}

// The largest difference between a host array and a device array, against the largest value.
static void
check_host_dev(
  const char *name, int cdim, int num_species, const struct gkyl_array *arr_ho,
  const struct gkyl_array *arr_dev
)
{
  struct gkyl_array *arr_dev_ho = gkyl_array_new(GKYL_DOUBLE, arr_ho->ncomp, arr_ho->size);
  gkyl_array_copy(arr_dev_ho, arr_dev);
  double max_val = 0.0, max_diff = 0.0;
  for (long i = 0; i < arr_ho->size; ++i) {
    const double *ho_d = gkyl_array_cfetch(arr_ho, i), *dev_d = gkyl_array_cfetch(arr_dev_ho, i);
    for (int k = 0; k < arr_ho->ncomp; ++k) {
      max_val = fmax(max_val, fabs(ho_d[k]));
      max_diff = fmax(max_diff, fabs(ho_d[k] - dev_d[k]));
    }
  }
  TEST_CHECK(max_val > 0.0);
  TEST_CHECK(max_diff <= 1e-13 * max_val);
  TEST_MSG(
    "%dx, %d species, %s: device differs from host by %g (largest value %g)", cdim, num_species,
    name, max_diff, max_val
  );
  gkyl_array_release(arr_dev_ho);
}

// The solve on the device against the host, with every term (applied accelerations, external
// fields, applied and known currents, with a resistive layer or a static field without one, species
// with and without an energy), two steps in a row: the second reads the arrays the updater holds
// after their values changed.
static void
test_device(int cdim, int num_species, bool is_field_static)
{
  struct multi_data dat = multi_data_new(cdim, num_species, true);
  double dt = 0.21;

  struct gkyl_array *app_accel_dev[GKYL_MAX_SPECIES], *fluid_dev[GKYL_MAX_SPECIES];
  for (int n = 0; n < num_species; ++n) {
    app_accel_dev[n] = mkarr_dev(dat.app_accel[n]);
    fluid_dev[n] = mkarr_dev(dat.fluid[n]);
  }
  struct gkyl_array *ext_em_dev = mkarr_dev(dat.ext_em);
  struct gkyl_array *app_current_dev = mkarr_dev(dat.app_current);
  struct gkyl_array *curl_current_dev = mkarr_dev(dat.curl_current);
  struct gkyl_array *sigma_dev = mkarr_dev(dat.sigma);
  struct gkyl_array *em_dev = mkarr_dev(dat.em);

  struct gkyl_dg_calc_fluid_em_coupling *up = multi_updater_new(
    &dat, dat.app_accel, dat.ext_em, dat.app_current, dat.curl_current,
    is_field_static ? NULL : dat.sigma, is_field_static, false
  );
  struct gkyl_dg_calc_fluid_em_coupling *up_dev = multi_updater_new(
    &dat, app_accel_dev, ext_em_dev, app_current_dev, curl_current_dev,
    is_field_static ? NULL : sigma_dev, is_field_static, true
  );
  TEST_CHECK(ext_em_dev->ref_count.count == 2);
  for (int step = 0; step < 2; ++step) {
    gkyl_dg_calc_fluid_em_coupling_advance(up, dt, dat.fluid, dat.em);
    gkyl_dg_calc_fluid_em_coupling_advance(up_dev, dt, fluid_dev, em_dev);
    for (int n = 0; n < num_species; ++n) {
      check_host_dev("fluid", cdim, num_species, dat.fluid[n], fluid_dev[n]);
    }
    check_host_dev("field", cdim, num_species, dat.em, em_dev);
    // other known currents and external fields for the second step
    gkyl_array_scale(dat.curl_current, -0.7);
    gkyl_array_scale(curl_current_dev, -0.7);
    gkyl_array_scale(dat.ext_em, 1.3);
    gkyl_array_scale(ext_em_dev, 1.3);
  }
  gkyl_dg_calc_fluid_em_coupling_release(up);
  gkyl_dg_calc_fluid_em_coupling_release(up_dev);
  TEST_CHECK(ext_em_dev->ref_count.count == 1);

  for (int n = 0; n < num_species; ++n) {
    gkyl_array_release(app_accel_dev[n]);
    gkyl_array_release(fluid_dev[n]);
  }
  gkyl_array_release(ext_em_dev);
  gkyl_array_release(app_current_dev);
  gkyl_array_release(curl_current_dev);
  gkyl_array_release(sigma_dev);
  gkyl_array_release(em_dev);
  multi_data_release(&dat);
}

static void
test_device_1x(void)
{
  test_device(1, 1, false);
  test_device(1, 2, false);
  test_device(1, 3, false);
  test_device(1, 3, true);
}

static void
test_device_2x(void)
{
  test_device(2, 2, true);
  test_device(2, 3, false);
  test_device(2, GKYL_MAX_SPECIES, false);
}

static void
test_device_3x(void)
{
  test_device(3, 2, false);
  test_device(3, 5, true);
  test_device(3, GKYL_MAX_SPECIES, false);
}

#endif

// ---- Collisions with static species ----

// The variance coefficient against values computed with 80 digits, on both sides of the
// threshold of its series (x = 1), and its limits.
static void
test_fric_psi(void)
{
  const double ref[][2] = {{1e-300, 0.33333333333333333}, {1e-12, 0.33333333333322222},
                           {1e-06, 0.33333322222224444},  {0.01, 0.33222444197560611},
                           {0.5, 0.2830275631460666},     {0.999999999999, 0.24203560745283916},
                           {1.0, 0.24203560745276536},    {1.000000000001, 0.24203560745269154},
                           {1.5, 0.20870023916165012},    {3.0, 0.14122559015159861},
                           {40.0, 0.012491781722550953},  {800.0, 0.00062499902099150847}};
  for (int i = 0; i < (int)(sizeof ref / sizeof ref[0]); ++i) {
    double g, phi, phi2;
    fluid_em_coupling_layer_coeffs(ref[i][0], &g, &phi, &phi2);
    double psi = fluid_em_coupling_fric_psi(ref[i][0], g, phi, phi2);
    // the closed form (x >= 1) loses up to 13 round-offs at the threshold
    TEST_CHECK(gkyl_compare(psi, ref[i][1], ref[i][0] < 1.0 ? 1e-15 : 5e-15));
    TEST_MSG("x = %g: psi %.17g, reference %.17g", ref[i][0], psi, ref[i][1]);
  }
  TEST_CHECK(fluid_em_coupling_fric_psi(0.0, 1.0, 1.0, 0.5) == 1.0 / 3.0);
}

// The direct solve of a node with friction, over stiff and non-stiff regimes of the friction, of
// the plasma oscillation and of the gyration. With x_s = nu_s dt and (g_s, phi_s, phi2_s) its
// coefficients, the solve returns the time averages Mbar_s of
//   Mbar_s - h_s (rho_s Ebar + Mbar_s x B) = R0_s + h_s rho_s E_ext,   h_s = dt phi2_s qbym_s,
//   eps0 Ebar + dt phi2 sum_s qbym_s Mbar_s = eps0 phi E^n - dt phi2 J_app
// (no sum for a static field) for given R0_s; the residuals are compared with the largest term
// of each equation.
static void
test_fric_node_solve(void)
{
  double freq_dt[4] = {1.0e-3, 1.0, 30.0, 1.0e3}, layer_x[3] = {0.0, 0.7, 50.0};
  double fric_x[6] = {0.0, 1.0e-3, 1.0, 30.0, 1.0e3, 1.0e8};
  double qbym[3] = {-1836.0, 1.0, 0.0625}, eps0 = 1.3, dt = 0.37;
  unsigned seed = 4711u;
  double max_mom = 0.0, max_amp = 0.0;
  for (int ns = 1; ns <= 3; ++ns) {
    for (int iw = 0; iw < 4; ++iw) {
      for (int ic = -1; ic < 4; ++ic) { // -1: B = 0
        for (int is_static = 0; is_static < 2; ++is_static) {
          for (int ix = 0; ix < 3; ++ix) {
            for (int rep = 0; rep < 6; ++rep) {
              double g2, phi, phi2;
              fluid_em_coupling_layer_coeffs(layer_x[ix], &g2, &phi, &phi2);
              double B_mag = ic < 0 ? 0.0 : freq_dt[ic] / (dt * fabs(qbym[0]));
              double rho[3], fphi2[3], rhs[9], Mbar[9], E[3], E_old[3], ext_E[3], B[3], J[3];
              for (int s = 0; s < ns; ++s) {
                // the friction of each species from the list, in every combination over rep
                double g, p;
                fluid_em_coupling_layer_coeffs(fric_x[(rep + 2 * s) % 6], &g, &p, &fphi2[s]);
                rho[s] = eps0 * freq_dt[iw] * freq_dt[iw] / (dt * dt * qbym[s] * qbym[s]) *
                         (1.0 + 0.3 * node_rand(&seed));
                for (int c = 0; c < 3; ++c) {
                  rhs[3 * s + c] = rho[s] * node_rand(&seed);
                }
              }
              for (int c = 0; c < 3; ++c) {
                E[c] = E_old[c] = node_rand(&seed);
                ext_E[c] = node_rand(&seed);
                J[c] = node_rand(&seed);
                B[c] = B_mag * node_rand(&seed);
              }
              fluid_em_coupling_fric_node_solve(
                ns, qbym, eps0, is_static, dt, g2, phi, phi2, fphi2, rho, rhs, ext_E, B, J, Mbar, E
              );

              double Ebar[3], amp_res[3], amp_scale[3];
              for (int c = 0; c < 3; ++c) {
                Ebar[c] = (E[c] + (phi * phi / phi2 - g2) * E_old[c]) * phi2 / phi;
                amp_res[c] = eps0 * Ebar[c] - eps0 * phi * E_old[c] + dt * phi2 * J[c];
                amp_scale[c] = fmax(fabs(eps0 * Ebar[c]), fabs(eps0 * phi * E_old[c]));
              }
              for (int s = 0; s < ns; ++s) {
                double h = dt * fphi2[s] * qbym[s];
                const double *Mb = &Mbar[3 * s];
                double MxB[3] = {
                  Mb[1] * B[2] - Mb[2] * B[1], Mb[2] * B[0] - Mb[0] * B[2],
                  Mb[0] * B[1] - Mb[1] * B[0]
                };
                for (int c = 0; c < 3; ++c) {
                  double right = rhs[3 * s + c] + h * rho[s] * ext_E[c];
                  double res = Mb[c] - h * (rho[s] * Ebar[c] + MxB[c]) - right;
                  double scale = fmax(
                    fmax(fabs(Mb[c]), fabs(right)),
                    fmax(fabs(h * rho[s] * Ebar[c]), fabs(h * MxB[c]))
                  );
                  // the equation as a whole: its largest term over the three components
                  for (int d = 0; d < 3; ++d) {
                    scale = fmax(scale, fmax(fabs(Mb[d]), fabs(rhs[3 * s + d])));
                  }
                  max_mom = fmax(max_mom, fabs(res) / scale);
                  if (!is_static) {
                    amp_res[c] += dt * phi2 * qbym[s] * Mb[c];
                    amp_scale[c] = fmax(amp_scale[c], fabs(dt * phi2 * qbym[s] * Mb[c]));
                  }
                }
              }
              double amp_max = fmax(amp_scale[0], fmax(amp_scale[1], amp_scale[2]));
              for (int c = 0; c < 3; ++c) {
                max_amp = fmax(max_amp, fabs(amp_res[c]) / amp_max);
              }
            }
          }
        }
      }
    }
  }
  TEST_CHECK(max_mom < 2e-13);
  TEST_MSG("momentum residual relative to the largest term %g", max_mom);
  TEST_CHECK(max_amp < 2e-15);
  TEST_MSG("Ampere residual relative to the largest term %g", max_amp);
}

// Kernels without and with collisions with static species, by cdim.
static const fluid_em_coupling_t fric_plain_kernels[3] = {
  fluid_em_coupling_1x_ser_p1, fluid_em_coupling_2x_ser_p1, fluid_em_coupling_3x_ser_p1
};
static const fluid_em_coupling_fric_t fric_kernels[3] = {
  fluid_em_coupling_fric_1x_ser_p1, fluid_em_coupling_fric_2x_ser_p1,
  fluid_em_coupling_fric_3x_ser_p1
};

// Without friction the kernel with collisions is the kernel without: two species in a cell with
// a varying state, external fields, currents and a layer.
static void
test_fric_null(int cdim)
{
  int nn = 1 << cdim; // nodes and basis functions
  double qbym[GKYL_MAX_SPECIES] = {-25.0, 1.0}, eps0 = 0.7, dt = 0.4;
  bool has_energy[GKYL_MAX_SPECIES] = {true, true};
  unsigned seed = 77u + cdim;
  double fluid[2][2][5 * 8], accel[2][3 * 8], em[2][8 * 8], ext_em[6 * 8], app[3 * 8];
  double curl[3 * 8], sigma[8], fric[2][FLUID_EM_COUPLING_NUM_FRIC * 8];
  double avg[2][FLUID_EM_COUPLING_NUM_FRIC_AVG * 8];
  double amp = pow(sqrt(2.0), cdim); // coefficient of a unit cell average
  for (int s = 0; s < 2; ++s) {
    for (int i = 0; i < 5 * nn; ++i) {
      fluid[0][s][i] = 0.1 * node_rand(&seed);
    }
    fluid[0][s][0] += 1.5 * amp; // density
    fluid[0][s][4 * nn] += 3.0 * amp; // energy
    for (int i = 0; i < 3 * nn; ++i) {
      accel[s][i] = 0.3 * node_rand(&seed);
    }
    for (int i = 0; i < FLUID_EM_COUPLING_NUM_FRIC * nn; ++i) {
      fric[s][i] = 0.0;
    }
    memcpy(fluid[1][s], fluid[0][s], sizeof(double[5 * nn]));
  }
  for (int i = 0; i < 8 * nn; ++i) {
    em[0][i] = em[1][i] = node_rand(&seed);
  }
  for (int i = 0; i < 6 * nn; ++i) {
    ext_em[i] = node_rand(&seed);
  }
  for (int i = 0; i < 3 * nn; ++i) {
    app[i] = node_rand(&seed);
    curl[i] = node_rand(&seed);
  }
  for (int i = 0; i < nn; ++i) {
    sigma[i] = 1.0 + node_rand(&seed);
  }
  const double *accels[GKYL_MAX_SPECIES] = {accel[0], accel[1]};
  const double *frics[GKYL_MAX_SPECIES] = {fric[0], fric[1]};
  double *avgs[GKYL_MAX_SPECIES] = {avg[0], avg[1]};
  double *plain[GKYL_MAX_SPECIES] = {fluid[0][0], fluid[0][1]};
  double *with[GKYL_MAX_SPECIES] = {fluid[1][0], fluid[1][1]};
  fric_plain_kernels[cdim - 1](
    2, qbym, has_energy, eps0, false, dt, accels, ext_em, app, curl, sigma, NULL, NULL, plain, em[0]
  );
  fric_kernels[cdim - 1](
    2, qbym, has_energy, eps0, false, dt, accels, ext_em, app, curl, sigma, NULL, NULL, frics, avgs,
    with, em[1]
  );
  double err = 0.0;
  for (int s = 0; s < 2; ++s) {
    for (int i = 0; i < 5 * nn; ++i) {
      err = fmax(err, fabs(fluid[1][s][i] - fluid[0][s][i]));
    }
  }
  for (int i = 0; i < 8 * nn; ++i) {
    err = fmax(err, fabs(em[1][i] - em[0][i]));
  }
  // (the states are of order one)
  TEST_CHECK(err < 5e-15);
  TEST_MSG("%dx: largest difference of the two kernels %g", cdim, err);
}

static void
test_fric_null_1x(void)
{
  test_fric_null(1);
}

static void
test_fric_null_2x(void)
{
  test_fric_null(2);
}

static void
test_fric_null_3x(void)
{
  test_fric_null(3);
}

// Nodal values and expansions of one p = 1 expansion of a cell, by cdim.
typedef void (*jacob_transform_t)(const double *in, double *out);
static const jacob_transform_t jacob_to_nodal[3] = {
  fluid_em_coupling_1x_ser_p1_nodal, fluid_em_coupling_2x_ser_p1_nodal,
  fluid_em_coupling_3x_ser_p1_nodal
};
static const jacob_transform_t jacob_to_modal[3] = {
  fluid_em_coupling_1x_ser_p1_modal, fluid_em_coupling_2x_ser_p1_modal,
  fluid_em_coupling_3x_ser_p1_modal
};

// The expansions in of a cell (num_comp of them) times the node values jac, in out.
static void
cell_times_nodes(int cdim, int num_comp, const double *jac, const double *in, double *out)
{
  int nn = (int)pow(2.0, cdim);
  for (int c = 0; c < num_comp; ++c) {
    double q[8];
    jacob_to_nodal[cdim - 1](&in[c * nn], q);
    for (int n = 0; n < nn; ++n) {
      q[n] *= jac[n];
    }
    jacob_to_modal[cdim - 1](q, &out[c * nn]);
  }
}

// Largest difference of two arrays of n values.
static double
max_diff(int n, const double *a, const double *b)
{
  double err = 0.0;
  for (int i = 0; i < n; ++i) {
    err = fmax(err, fabs(a[i] - b[i]));
  }
  return err;
}

// The states of a mapped grid: the fluid states, the field and the other known currents times the
// node values of the Jacobian, given to the kernel, give the physical solve times the Jacobian
// (rho and B unchanged), and the time averages of the friction are those of the physical solve.
// With jacob_em NULL the field and the currents are the physical ones. Two species with external
// fields, currents, a layer and collisions with static species, with and without the friction.
static void
test_jacob(int cdim)
{
  int nn = (int)pow(2.0, cdim); // nodes and basis functions
  double qbym[GKYL_MAX_SPECIES] = {-25.0, 1.0}, eps0 = 0.7, dt = 0.4;
  bool has_energy[GKYL_MAX_SPECIES] = {true, true};
  unsigned seed = 91u + cdim;
  double fl_p[2][5 * 8], fl_j[2][5 * 8], fl_ref[2][5 * 8], accel[2][3 * 8];
  double em_p[8 * 8], em_j[8 * 8], em_ref[8 * 8], ext_em[6 * 8], app[3 * 8];
  double curl_p[3 * 8], curl_j[3 * 8], sigma[8], jac[8];
  double fric[2][FLUID_EM_COUPLING_NUM_FRIC * 8];
  double avg_p[2][FLUID_EM_COUPLING_NUM_FRIC_AVG * 8], avg_j[2][FLUID_EM_COUPLING_NUM_FRIC_AVG * 8];
  double amp = pow(sqrt(2.0), cdim); // coefficient of a unit cell average
  for (int s = 0; s < 2; ++s) {
    for (int i = 0; i < 5 * nn; ++i) {
      fl_p[s][i] = 0.1 * node_rand(&seed);
    }
    fl_p[s][0] += 1.5 * amp; // density
    fl_p[s][4 * nn] += 3.0 * amp; // energy
    for (int i = 0; i < 3 * nn; ++i) {
      accel[s][i] = 0.3 * node_rand(&seed);
    }
    // [nu, V (3), lam, C, W_0, u_c (3), sum_n W_n |u_n - u_c|^2] at each node
    for (int n = 0; n < nn; ++n) {
      double *fr = &fric[s][FLUID_EM_COUPLING_NUM_FRIC * n];
      fr[0] = 0.8 + 0.3 * node_rand(&seed);
      fr[4] = 0.5 + 0.2 * node_rand(&seed);
      fr[6] = 0.2 + 0.1 * node_rand(&seed);
      fr[10] = 0.05 + 0.02 * node_rand(&seed);
      for (int c = 0; c < 3; ++c) {
        fr[1 + c] = 0.1 * node_rand(&seed);
        fr[7 + c] = 0.1 * node_rand(&seed);
      }
      fr[5] = 0.1 * node_rand(&seed);
    }
  }
  for (int i = 0; i < 8 * nn; ++i) {
    em_p[i] = node_rand(&seed);
  }
  for (int i = 0; i < 6 * nn; ++i) {
    ext_em[i] = node_rand(&seed);
  }
  for (int i = 0; i < 3 * nn; ++i) {
    app[i] = node_rand(&seed);
    curl_p[i] = node_rand(&seed);
  }
  for (int n = 0; n < nn; ++n) {
    sigma[n] = 1.0 + node_rand(&seed);
    jac[n] = 1.0 + 0.4 * node_rand(&seed);
  }
  const double *accels[GKYL_MAX_SPECIES] = {accel[0], accel[1]};
  const double *frics[GKYL_MAX_SPECIES] = {fric[0], fric[1]};

  for (int with_fric = 0; with_fric < 2; ++with_fric) {
    for (int has_jacob_em = 0; has_jacob_em < 2; ++has_jacob_em) {
      // the physical solve, times the Jacobian
      double *phys[GKYL_MAX_SPECIES] = {fl_ref[0], fl_ref[1]};
      double *avgs_p[GKYL_MAX_SPECIES] = {avg_p[0], avg_p[1]};
      memcpy(fl_ref, fl_p, sizeof(fl_p));
      memcpy(em_ref, em_p, sizeof(em_p));
      if (with_fric) {
        fric_kernels[cdim - 1](
          2, qbym, has_energy, eps0, false, dt, accels, ext_em, app, curl_p, sigma, NULL, NULL,
          frics, avgs_p, phys, em_ref
        );
      } else {
        fric_plain_kernels[cdim - 1](
          2, qbym, has_energy, eps0, false, dt, accels, ext_em, app, curl_p, sigma, NULL, NULL,
          phys, em_ref
        );
      }
      for (int s = 0; s < 2; ++s) {
        cell_times_nodes(cdim, 5, jac, fl_ref[s], fl_ref[s]);
      }
      if (has_jacob_em) {
        cell_times_nodes(cdim, 6, jac, em_ref, em_ref);
      }

      // the solve of the states with the Jacobian
      double *mapped[GKYL_MAX_SPECIES] = {fl_j[0], fl_j[1]};
      double *avgs_j[GKYL_MAX_SPECIES] = {avg_j[0], avg_j[1]};
      for (int s = 0; s < 2; ++s) {
        cell_times_nodes(cdim, 5, jac, fl_p[s], fl_j[s]);
      }
      memcpy(em_j, em_p, sizeof(em_p));
      memcpy(curl_j, curl_p, sizeof(curl_p));
      if (has_jacob_em) {
        cell_times_nodes(cdim, 6, jac, em_p, em_j);
        cell_times_nodes(cdim, 3, jac, curl_p, curl_j);
      }
      double em_in[8 * 8];
      memcpy(em_in, em_j, sizeof(em_j));
      const double *jacob_em = has_jacob_em ? jac : NULL;
      if (with_fric) {
        fric_kernels[cdim - 1](
          2, qbym, has_energy, eps0, false, dt, accels, ext_em, app, curl_j, sigma, jac, jacob_em,
          frics, avgs_j, mapped, em_j
        );
      } else {
        fric_plain_kernels[cdim - 1](
          2, qbym, has_energy, eps0, false, dt, accels, ext_em, app, curl_j, sigma, jac, jacob_em,
          mapped, em_j
        );
      }

      // (the states are of order one)
      double err_fluid =
        fmax(max_diff(5 * nn, fl_j[0], fl_ref[0]), max_diff(5 * nn, fl_j[1], fl_ref[1]));
      double err_e = max_diff(3 * nn, em_j, em_ref);
      double err_b = max_diff(5 * nn, &em_j[3 * nn], &em_in[3 * nn]);
      double err_avg = 0.0;
      for (int s = 0; s < 2 && with_fric; ++s) {
        err_avg = fmax(err_avg, max_diff(FLUID_EM_COUPLING_NUM_FRIC_AVG * nn, avg_j[s], avg_p[s]));
      }
      TEST_CHECK(err_fluid < 2e-14 && err_e < 2e-14 && err_avg < 2e-14);
      TEST_MSG(
        "%dx, friction %d, jacob_em %d: differences of the fluids %g, of E %g, of the averages %g",
        cdim, with_fric, has_jacob_em, err_fluid, err_e, err_avg
      );
      TEST_CHECK(err_b == 0.0);
      TEST_MSG("%dx: B and the potentials changed by %g", cdim, err_b);
    }
  }
}

static void
test_jacob_1x(void)
{
  test_jacob(1);
}

static void
test_jacob_2x(void)
{
  test_jacob(2);
}

static void
test_jacob_3x(void)
{
  test_jacob(3);
}

// One species in a 1x cell with a uniform state, for the kernel with collisions: the state
// [rho, M (3), energy], the field [E, B] (static), the coefficients of the collisions (the same
// at the two nodes), and after a step the new state and the time averages.
struct fric_cell {
  double rho, M[3], energy, E[3], B[3];
  double fric[FLUID_EM_COUPLING_NUM_FRIC];
  double avg[FLUID_EM_COUPLING_NUM_FRIC_AVG];
};

static void
fric_cell_step(struct fric_cell *cell, double qbym_s, double dt)
{
  double qbym[GKYL_MAX_SPECIES] = {qbym_s};
  bool has_energy[GKYL_MAX_SPECIES] = {true};
  double fluid[10] = {0.0}, accel[6] = {0.0}, em[16] = {0.0}, ext_em[12] = {0.0};
  double app[6] = {0.0}, curl[6] = {0.0}, fric[2 * FLUID_EM_COUPLING_NUM_FRIC];
  double avg[2 * FLUID_EM_COUPLING_NUM_FRIC_AVG];
  fluid[0] = sqrt(2.0) * cell->rho;
  fluid[8] = sqrt(2.0) * cell->energy;
  for (int c = 0; c < 3; ++c) {
    fluid[2 * (1 + c)] = sqrt(2.0) * cell->M[c];
    em[2 * c] = sqrt(2.0) * cell->E[c];
    em[2 * (3 + c)] = sqrt(2.0) * cell->B[c];
  }
  for (int n = 0; n < 2; ++n) {
    memcpy(&fric[FLUID_EM_COUPLING_NUM_FRIC * n], cell->fric, sizeof(cell->fric));
  }
  const double *accels[GKYL_MAX_SPECIES] = {accel};
  const double *frics[GKYL_MAX_SPECIES] = {fric};
  double *avgs[GKYL_MAX_SPECIES] = {avg};
  double *fluids[GKYL_MAX_SPECIES] = {fluid};
  fluid_em_coupling_fric_1x_ser_p1(
    1, qbym, has_energy, 1.0, true, dt, accels, ext_em, app, curl, 0, NULL, NULL, frics, avgs,
    fluids, em
  );
  cell->energy = fluid[8] / sqrt(2.0);
  for (int c = 0; c < 3; ++c) {
    cell->M[c] = fluid[2 * (1 + c)] / sqrt(2.0);
  }
  memcpy(cell->avg, avg, sizeof(cell->avg));
}

static double
fric_cell_internal(const struct fric_cell *cell)
{
  double m2 = cell->M[0] * cell->M[0] + cell->M[1] * cell->M[1] + cell->M[2] * cell->M[2];
  return cell->energy - 0.5 * m2 / cell->rho;
}

// Friction and relaxation alone (no field; no frictional heating, W_0 = 0): the exact solution
// for nu dt across the threshold of the series and far to both sides of it.
static void
test_fric_decay(void)
{
  double xs[8] = {1e-10, 1e-3, 0.5, 0.999999999999, 1.000000000001, 20.0, 300.0, 1e3};
  double nu = 2.5, lam = 0.37 * 2.5;
  double err_mom = 0.0, err_en = 0.0;
  for (int i = 0; i < 8; ++i) {
    double dt = xs[i] / nu;
    struct fric_cell cell = {
      .rho = 1.7,
      .M = {0.51, -0.34, 0.85},
      .fric = {nu, 0.3, 0.9, -0.6, lam, 1.1, 0.0, 0.2, -0.1, 0.4, 0.0},
    };
    double e0 = 0.8, m2 = 0.51 * 0.51 + 0.34 * 0.34 + 0.85 * 0.85;
    cell.energy = e0 + 0.5 * m2 / cell.rho;
    struct fric_cell start = cell;
    fric_cell_step(&cell, 0.0, dt);
    double mom_mag = 0.0, err_step = 0.0;
    for (int c = 0; c < 3; ++c) {
      // M_inf + (M_0 - M_inf) exp(-x), with 1 - exp(-x) from expm1
      double M_inf = start.fric[1 + c] / nu;
      double exact = start.M[c] - expm1(-xs[i]) * (M_inf - start.M[c]);
      mom_mag = fmax(mom_mag, fmax(fabs(start.M[c]), fabs(M_inf)));
      err_step = fmax(err_step, fabs(cell.M[c] - exact));
    }
    err_mom = fmax(err_mom, err_step / mom_mag);
    double e_inf = start.fric[5] / lam;
    double e_exact = e0 - expm1(-lam * dt) * (e_inf - e0);
    err_en = fmax(err_en, fabs(fric_cell_internal(&cell) - e_exact) / fmax(e0, e_inf));
  }
  TEST_CHECK(err_mom < 1e-15);
  TEST_MSG("largest error of the momentum %g", err_mom);
  TEST_CHECK(err_en < 5e-16);
  TEST_MSG("largest error of the internal energy %g", err_en);
}

// The balance of the friction with the Lorentz force of a static field and that of the internal
// energy: steady states of the step at any dt. M solves nu M - M x w = F, w = qbym B and
// F = qbym rho E + V: M = [nu^2 F + nu F x w + w (w . F)] / (nu (nu^2 + |w|^2)).
static void
test_fric_steady(void)
{
  double xs[6] = {1e-6, 1e-2, 1.0, 1e2, 1e6, 1e12}, gyro[4] = {0.0, 1e-3, 1.0, 1e3};
  double nu = 3.0, lam = 1.4, qbym = -7.0;
  double err_mom = 0.0, err_en = 0.0, err_far = 0.0;
  for (int ig = 0; ig < 4; ++ig) {
    for (int ix = 0; ix < 6; ++ix) {
      double dt = xs[ix] / nu;
      struct fric_cell cell = {
        .rho = 0.9,
        .E = {0.4, -0.7, 0.2},
        .B = {0.3, 0.5, -0.8},
        .fric = {nu, 0.3, 0.9, -0.6, lam, 1.1, 0.6, 0.2, -0.1, 0.4, 0.05},
      };
      double B_norm = sqrt(0.09 + 0.25 + 0.64), w[3], F[3], w_sq = 0.0, w_dot_F = 0.0;
      for (int c = 0; c < 3; ++c) {
        cell.B[c] *= gyro[ig] * nu / (fabs(qbym) * B_norm);
        w[c] = qbym * cell.B[c];
        F[c] = qbym * cell.rho * cell.E[c] + cell.fric[1 + c];
        w_sq += w[c] * w[c];
        w_dot_F += w[c] * F[c];
      }
      double F_x_w[3] = {
        F[1] * w[2] - F[2] * w[1], F[2] * w[0] - F[0] * w[2], F[0] * w[1] - F[1] * w[0]
      };
      double M_bal[3], rel_sq = 0.0, m2 = 0.0, mom_mag = 0.0;
      for (int c = 0; c < 3; ++c) {
        M_bal[c] = (nu * nu * F[c] + nu * F_x_w[c] + w[c] * w_dot_F) / (nu * (nu * nu + w_sq));
        double rel = M_bal[c] / cell.rho - cell.fric[7 + c];
        rel_sq += rel * rel;
        m2 += M_bal[c] * M_bal[c];
        mom_mag = fmax(mom_mag, fabs(M_bal[c]));
      }
      double e_bal = (cell.fric[5] + cell.fric[6] * rel_sq + cell.fric[10]) / lam;

      // from the balance
      struct fric_cell bal = cell;
      memcpy(bal.M, M_bal, sizeof(M_bal));
      bal.energy = e_bal + 0.5 * m2 / cell.rho;
      fric_cell_step(&bal, qbym, dt);
      for (int c = 0; c < 3; ++c) {
        err_mom = fmax(err_mom, fabs(bal.M[c] - M_bal[c]) / mom_mag);
      }
      err_en = fmax(err_en, fabs(fric_cell_internal(&bal) - e_bal) / e_bal);

      // from another state, at the largest step: the balance, to 3 / (nu dt) of the departure
      if (ix == 5) {
        struct fric_cell far = cell;
        far.M[0] = M_bal[0] + mom_mag;
        far.M[1] = M_bal[1] - 2.0 * mom_mag;
        far.M[2] = M_bal[2] + 0.5 * mom_mag;
        far.energy =
          3.0 * e_bal +
          0.5 * (far.M[0] * far.M[0] + far.M[1] * far.M[1] + far.M[2] * far.M[2]) / cell.rho;
        fric_cell_step(&far, qbym, dt);
        for (int c = 0; c < 3; ++c) {
          err_far = fmax(err_far, fabs(far.M[c] - M_bal[c]) / mom_mag);
        }
      }
    }
  }
  TEST_CHECK(err_mom < 2e-15);
  TEST_MSG("largest departure of the momentum from the balance %g", err_mom);
  TEST_CHECK(err_en < 2e-15);
  TEST_MSG("largest departure of the internal energy from the balance %g", err_en);
  TEST_CHECK(err_far < 1e-11);
  TEST_MSG("largest distance from the balance after a step with nu dt = 1e12 %g", err_far);
}

// Right-hand side of the equations of a species in a static field with collisions with static
// species, y = [M (3), e].
static void
fric_ode_rhs(const struct fric_cell *cell, double qbym, const double y[4], double dy[4])
{
  const double *fr = cell->fric, *E = cell->E, *B = cell->B;
  double MxB[3] = {y[1] * B[2] - y[2] * B[1], y[2] * B[0] - y[0] * B[2], y[0] * B[1] - y[1] * B[0]};
  double rel_sq = 0.0;
  for (int c = 0; c < 3; ++c) {
    double rel = y[c] / cell->rho - fr[7 + c];
    rel_sq += rel * rel;
    dy[c] = qbym * (cell->rho * E[c] + MxB[c]) - fr[0] * y[c] + fr[1 + c];
  }
  dy[3] = -fr[4] * y[3] + fr[5] + fr[6] * rel_sq + fr[10];
}

// Error of one step of the kernel over dt, of the momentum and of the internal energy, against
// the solution of the equations (RK4 with 4000 substeps).
static void
fric_step_error(double dt, double err[2])
{
  double qbym = -7.0;
  struct fric_cell cell = {
    .rho = 0.9,
    .M = {0.5, -0.3, 0.8},
    .E = {0.4, -0.7, 0.2},
    .B = {0.3, 0.5, -0.8},
    .fric = {3.0, 0.3, 0.9, -0.6, 1.4, 1.1, 0.6, 0.2, -0.1, 0.4, 0.05},
  };
  double e0 = 0.7;
  cell.energy = e0 + 0.5 * (0.25 + 0.09 + 0.64) / cell.rho;
  double y[4] = {cell.M[0], cell.M[1], cell.M[2], e0};
  int num_sub = 4000;
  double h = dt / num_sub;
  for (int i = 0; i < num_sub; ++i) {
    double k1[4], k2[4], k3[4], k4[4], tmp[4];
    fric_ode_rhs(&cell, qbym, y, k1);
    for (int c = 0; c < 4; ++c) {
      tmp[c] = y[c] + 0.5 * h * k1[c];
    }
    fric_ode_rhs(&cell, qbym, tmp, k2);
    for (int c = 0; c < 4; ++c) {
      tmp[c] = y[c] + 0.5 * h * k2[c];
    }
    fric_ode_rhs(&cell, qbym, tmp, k3);
    for (int c = 0; c < 4; ++c) {
      tmp[c] = y[c] + h * k3[c];
    }
    fric_ode_rhs(&cell, qbym, tmp, k4);
    for (int c = 0; c < 4; ++c) {
      y[c] += h * (k1[c] + 2.0 * k2[c] + 2.0 * k3[c] + k4[c]) / 6.0;
    }
  }
  fric_cell_step(&cell, qbym, dt);
  err[0] = 0.0;
  for (int c = 0; c < 3; ++c) {
    err[0] = fmax(err[0], fabs(cell.M[c] - y[c]));
  }
  err[1] = fabs(fric_cell_internal(&cell) - y[3]);
}

// Order of the step: friction, gyration, electric field and frictional heating together.
static void
test_fric_order(void)
{
  double err[2], err_half[2];
  fric_step_error(0.00125, err);
  fric_step_error(0.000625, err_half);
  TEST_CHECK(err[0] / err_half[0] > 7.0 && err[0] / err_half[0] < 9.0);
  TEST_MSG("momentum: errors %g and %g, ratio %g", err[0], err_half[0], err[0] / err_half[0]);
  TEST_CHECK(err[1] / err_half[1] > 7.0 && err[1] / err_half[1] < 9.0);
  TEST_MSG("internal energy: errors %g and %g, ratio %g", err[1], err_half[1], err[1] / err_half[1]);
}

#ifdef GKYL_HAVE_CUDA

// The solve with collisions with static species on the device against the host: every species
// with coefficients of its friction and relaxation that vary from node to node (nu dt from 0 to
// 30; none for every third species), a resistive layer, and the time averages the solve returns.
static void
test_device_fric(int cdim, int num_species)
{
  struct multi_data dat = multi_data_new(cdim, num_species, false);
  double dt = 0.21;
  int nn = dat.num_nodes;
  long vol = dat.local_ext.volume;

  struct gkyl_array *fric[GKYL_MAX_SPECIES], *avg[GKYL_MAX_SPECIES];
  struct gkyl_array *fric_dev[GKYL_MAX_SPECIES], *avg_dev[GKYL_MAX_SPECIES];
  struct gkyl_array *app_accel_dev[GKYL_MAX_SPECIES], *fluid_dev[GKYL_MAX_SPECIES];
  const struct gkyl_array *accels[GKYL_MAX_SPECIES], *accels_dev[GKYL_MAX_SPECIES];
  const struct gkyl_array *frics[GKYL_MAX_SPECIES], *frics_dev[GKYL_MAX_SPECIES];
  for (int n = 0; n < num_species; ++n) {
    fric[n] = mkarr(FLUID_EM_COUPLING_NUM_FRIC * nn, vol);
    avg[n] = mkarr(FLUID_EM_COUPLING_NUM_FRIC_AVG * nn, vol);
    gkyl_array_clear(fric[n], 0.0);
    gkyl_array_clear(avg[n], 0.0);
    for (long loc = 0; loc < vol; ++loc) {
      double *fric_d = gkyl_array_fetch(fric[n], loc);
      for (int q = 0; q < nn; ++q) {
        double *fr = &fric_d[FLUID_EM_COUPLING_NUM_FRIC * q];
        double rate = n % 3 == 2 ? 0.0 : 150.0 * (0.5 + multi_value(11, n, loc, q));
        fr[0] = rate;
        fr[4] = 0.4 * rate;
        fr[5] = rate * (0.6 + multi_value(12, n, loc, q));
        fr[6] = 0.3 * rate * (0.5 + multi_value(13, n, loc, q));
        fr[10] = 0.1 * rate * (0.5 + multi_value(14, n, loc, q));
        for (int k = 0; k < 3; ++k) {
          fr[1 + k] = rate * multi_value(15, n, loc, 3 * q + k);
          fr[7 + k] = multi_value(16, n, loc, 3 * q + k);
        }
      }
    }
    fric_dev[n] = mkarr_dev(fric[n]);
    avg_dev[n] = mkarr_dev(avg[n]);
    app_accel_dev[n] = mkarr_dev(dat.app_accel[n]);
    fluid_dev[n] = mkarr_dev(dat.fluid[n]);
    accels[n] = dat.app_accel[n];
    accels_dev[n] = app_accel_dev[n];
    frics[n] = fric[n];
    frics_dev[n] = fric_dev[n];
  }
  struct gkyl_array *ext_em_dev = mkarr_dev(dat.ext_em);
  struct gkyl_array *app_current_dev = mkarr_dev(dat.app_current);
  struct gkyl_array *curl_current_dev = mkarr_dev(dat.curl_current);
  struct gkyl_array *sigma_dev = mkarr_dev(dat.sigma);
  struct gkyl_array *em_dev = mkarr_dev(dat.em);

  struct gkyl_dg_calc_fluid_em_coupling_inp inp = {
    .conf_basis = &dat.basis,
    .conf_range = &dat.local,
    .num_species = num_species,
    .qbym = dat.qbym,
    .has_energy = dat.has_energy,
    .app_accel = accels,
    .ext_em = dat.ext_em,
    .app_current = dat.app_current,
    .curl_current = dat.curl_current,
    .sigma = dat.sigma,
    .fric = frics,
    .fric_avg = avg,
    .epsilon0 = 1.3,
    .is_field_static = false,
    .use_gpu = false,
  };
  struct gkyl_dg_calc_fluid_em_coupling *up = gkyl_dg_calc_fluid_em_coupling_inew(&inp);
  inp.app_accel = accels_dev;
  inp.ext_em = ext_em_dev;
  inp.app_current = app_current_dev;
  inp.curl_current = curl_current_dev;
  inp.sigma = sigma_dev;
  inp.fric = frics_dev;
  inp.fric_avg = avg_dev;
  inp.use_gpu = true;
  struct gkyl_dg_calc_fluid_em_coupling *up_dev = gkyl_dg_calc_fluid_em_coupling_inew(&inp);

  gkyl_dg_calc_fluid_em_coupling_advance(up, dt, dat.fluid, dat.em);
  gkyl_dg_calc_fluid_em_coupling_advance(up_dev, dt, fluid_dev, em_dev);
  for (int n = 0; n < num_species; ++n) {
    check_host_dev("fluid", cdim, num_species, dat.fluid[n], fluid_dev[n]);
    check_host_dev("time averages", cdim, num_species, avg[n], avg_dev[n]);
  }
  check_host_dev("field", cdim, num_species, dat.em, em_dev);
  gkyl_dg_calc_fluid_em_coupling_release(up);
  gkyl_dg_calc_fluid_em_coupling_release(up_dev);

  for (int n = 0; n < num_species; ++n) {
    gkyl_array_release(fric[n]);
    gkyl_array_release(avg[n]);
    gkyl_array_release(fric_dev[n]);
    gkyl_array_release(avg_dev[n]);
    gkyl_array_release(app_accel_dev[n]);
    gkyl_array_release(fluid_dev[n]);
  }
  gkyl_array_release(ext_em_dev);
  gkyl_array_release(app_current_dev);
  gkyl_array_release(curl_current_dev);
  gkyl_array_release(sigma_dev);
  gkyl_array_release(em_dev);
  multi_data_release(&dat);
}

static void
test_device_fric_all(void)
{
  test_device_fric(1, 2);
  test_device_fric(2, 3);
  test_device_fric(3, 5);
}

#endif

// At polynomial order 1 the Serendipity and tensor bases coincide: the implicit fluid-EM source
// solve takes the same kernels for both, in 1x to 3x.
static void
test_p1_tensor_kernels(void)
{
  enum gkyl_basis_type ser = GKYL_BASIS_MODAL_SERENDIPITY, ten = GKYL_BASIS_MODAL_TENSOR;
  for (int cdim = 1; cdim <= 3; ++cdim) {
    TEST_CHECK(
      choose_fluid_em_coupling_kern(ser, cdim, 1) &&
      choose_fluid_em_coupling_kern(ser, cdim, 1) == choose_fluid_em_coupling_kern(ten, cdim, 1)
    );
    TEST_CHECK(
      choose_fluid_em_coupling_sr_kern(ser, cdim, 1) &&
      choose_fluid_em_coupling_sr_kern(ser, cdim, 1) ==
        choose_fluid_em_coupling_sr_kern(ten, cdim, 1)
    );
    TEST_CHECK(
      choose_fluid_em_coupling_fric_kern(ser, cdim, 1) &&
      choose_fluid_em_coupling_fric_kern(ser, cdim, 1) ==
        choose_fluid_em_coupling_fric_kern(ten, cdim, 1)
    );
  }
}

TEST_LIST = {
  {"p1_tensor_kernels", test_p1_tensor_kernels},
  {"static_E_push_1x", test_static_E_push_1x},
  {"static_E_push_2x", test_static_E_push_2x},
  {"plasma_oscillation", test_plasma_oscillation},
  {"cyclotron", test_cyclotron},
  {"varying_1x", test_varying_1x},
  {"varying_2x", test_varying_2x},
  {"varying_3x", test_varying_3x},
  {"current_split", test_current_split},
  {"no_energy_1x", test_no_energy_1x},
  {"no_energy_2x", test_no_energy_2x},
  {"no_energy_3x", test_no_energy_3x},
  {"resistive_layer_1x", test_resistive_layer_1x},
  {"resistive_layer_stiff", test_resistive_layer_stiff},
  {"layer_coeffs", test_layer_coeffs},
  {"resistive_balance_1x", test_resistive_balance_1x},
  {"resistive_balance_stiff", test_resistive_balance_stiff},
  {"resistive_energy_1x", test_resistive_energy_1x},
  {"resistive_energy_2x", test_resistive_energy_2x},
  {"resistive_energy_3x", test_resistive_energy_3x},
  {"resistive_energy_stiff", test_resistive_energy_stiff},
  {"resistive_null", test_resistive_null},
  {"node_solve", test_node_solve},
  {"node_solve_magnetized", test_node_solve_magnetized},
  {"node_solve_ext_field", test_node_solve_ext_field},
  {"multi_species_1x", test_multi_species_1x},
  {"multi_species_2x", test_multi_species_2x},
  {"multi_species_3x", test_multi_species_3x},
  {"fric_psi", test_fric_psi},
  {"fric_node_solve", test_fric_node_solve},
  {"fric_null_1x", test_fric_null_1x},
  {"fric_null_2x", test_fric_null_2x},
  {"fric_null_3x", test_fric_null_3x},
  {"jacob_1x", test_jacob_1x},
  {"jacob_2x", test_jacob_2x},
  {"jacob_3x", test_jacob_3x},
  {"fric_decay", test_fric_decay},
  {"fric_steady", test_fric_steady},
  {"fric_order", test_fric_order},
#ifdef GKYL_HAVE_CUDA
  {"device_1x", test_device_1x},
  {"device_2x", test_device_2x},
  {"device_3x", test_device_3x},
  {"device_fric", test_device_fric_all},
#endif
  {NULL, NULL}
};
