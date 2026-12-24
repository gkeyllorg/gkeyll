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
//   * the source step of the split (fluid_em_coupling_step_*, gkyl_dg_calc_fluid_em_coupling_step):
//     - the kernels (1x, 2x, 3x; three species, one isothermal; collisions with static species,
//       and among the species; from a step before of 0, of the same and of another length, and the
//       step of the output; uniform and mapped grids) return at every node the node step of the
//       physical states times the Jacobian, with its share, averages and rep; outputs given as
//       NULL change nothing else; without collisions equal steps are the solve of the run;
//     - the updater: without collisions equal steps are advance to the last bit (rep 0); with
//       static partners every cell is the kernel, and the step of the output keeps the share.
//   - The blend of the output (fluid_em_coupling_blend_{1,2,3}x_ser_p1): density, momenta and E
//     blend linearly, the internal energy and the pressure tensor of a ten-moment species are the
//     blends of those of the two states (positive definite for w in [0, 1]), B and the potentials
//     are kept; the ten-moment blend of the app after a rotation and relaxation of any stiffness
//     keeps the smallest eigenvalue of the pressure tensor above that before the step.
#include <float.h>
#include <math.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_fluid_em_coupling.h>
#include <gkyl_dg_calc_fluid_em_coupling_priv.h>
#include <gkyl_fluid_coll_static.h>
#include <gkyl_fluid_em_coupling_kernels.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_ten_moment_frame.h>
#include <gkyl_wv_sr_euler.h>
#include <gkyl_wv_sr_euler_priv.h>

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

// Node values (8 at most) of an expansion times the node values of a Jacobian (NULL: 1), and the
// expansion of node values times them.
static void
step_test_nodal(int cdim, const double *in, const double *jac, double *out)
{
  int nn = 1 << cdim;
  jacob_to_nodal[cdim - 1](in, out);
  for (int n = 0; n < nn; ++n) {
    out[n] /= jac ? jac[n] : 1.0;
  }
}

static void
step_test_modal(int cdim, const double *in, const double *jac, double *out)
{
  int nn = 1 << cdim;
  double q[8];
  for (int n = 0; n < nn; ++n) {
    q[n] = in[n] * (jac ? jac[n] : 1.0);
  }
  jacob_to_modal[cdim - 1](q, out);
}

// The source step of the split (fluid_em_coupling_step_{1,2,3}x_ser_p1) of three Newtonian species,
// the last isothermal, with collisions with static species (of the first and the last), without
// and with collisions among the species with an energy, from a step before of 0 (the start), of the
// same length and of another, and the step of the output, with the field, a layer, applied fields
// and currents, on a uniform and on a mapped grid (the Jacobians of the fluids and of the field
// different): every node returns the node step (fluid_em_coupling_coll_node_split_step) of the
// physical states times the Jacobian, with its projector of the share (not written by the step of
// the output), averages and the work of its kicks; the density, B, the potentials and the energy
// block of the isothermal species are unchanged, and the outputs given as NULL (the projector of
// a species, the averages, rep) change nothing else.
// Without collisions, the step of equal steps h is the solve over h of the run (the kicks the
// change of variables of the implicit midpoint rule, with the layer too), and rep is 0.
static void
test_step_kernel(int cdim)
{
  const fluid_em_coupling_step_t steps[3] = {
    fluid_em_coupling_step_1x_ser_p1, fluid_em_coupling_step_2x_ser_p1,
    fluid_em_coupling_step_3x_ser_p1
  };
  int nn = 1 << cdim, ns = 3;
  double qbym[GKYL_MAX_SPECIES] = {-3.0, 1.0, 0.5}, mass[GKYL_MAX_SPECIES] = {0.3, 1.0, 2.0};
  // heat capacities per particle of gas_gamma 1.4 and 2 (the isothermal species has none)
  double cv[GKYL_MAX_SPECIES] = {2.5, 1.0, 1.5};
  double eps0 = 0.7, h = 0.3;
  bool has_energy[GKYL_MAX_SPECIES] = {true, true, false}, is_sr[GKYL_MAX_SPECIES] = {false};
  struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES];
  memset(sr_eos, 0, sizeof(sr_eos));
  const int pair[1][2] = {{0, 1}};
  unsigned seed = 211u + cdim;
  // physical node values
  double fq[3][5][8], emq[8][8], accq[3][3][8], Fq[3][3][8],
    shoq[3][FLUID_EM_COUPLING_COLL_NUM_SPLIT][8], curlq[3][8];
  double ext_em[6 * 8], app[3 * 8], sigma[8], coefq[8], jac[8], jac_em[8];
  double fric[3][FLUID_EM_COUPLING_COLL_NUM_STATIC * 8];
  for (int n = 0; n < nn; ++n) {
    for (int s = 0; s < ns; ++s) {
      double rho = 1.5 + 0.3 * node_rand(&seed), m2 = 0.0;
      fq[s][0][n] = rho;
      for (int c = 0; c < 3; ++c) {
        fq[s][1 + c][n] = 0.4 * node_rand(&seed);
        m2 += fq[s][1 + c][n] * fq[s][1 + c][n];
        accq[s][c][n] = 0.3 * node_rand(&seed);
        Fq[s][c][n] = 0.6 * rho * node_rand(&seed);
      }
      // the energy block of the isothermal species is not part of its state
      fq[s][4][n] = has_energy[s] ? 2.0 + 0.5 * node_rand(&seed) + 0.5 * m2 / rho : 7.0;
      for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) {
        shoq[s][c][n] = 0.2 * node_rand(&seed);
      }
      // [nu, V (3), lam, C, W_0, u_c (3), sum_n W_n |u_n - u_c|^2]
      double *fr = &fric[s][FLUID_EM_COUPLING_COLL_NUM_STATIC * n];
      fr[0] = 1.5 + 0.5 * node_rand(&seed);
      fr[4] = 0.5 + 0.2 * node_rand(&seed);
      fr[5] = 0.3 + 0.1 * node_rand(&seed);
      fr[6] = 0.2 + 0.1 * node_rand(&seed);
      fr[10] = 0.05 + 0.02 * node_rand(&seed);
      for (int c = 0; c < 3; ++c) {
        fr[1 + c] = 0.2 * node_rand(&seed);
        fr[7 + c] = 0.1 * node_rand(&seed);
      }
    }
    for (int c = 0; c < 8; ++c) {
      emq[c][n] = (c < 3 ? 0.5 : 1.5) * node_rand(&seed);
    }
    for (int c = 0; c < 6; ++c) {
      ext_em[6 * n + c] = 0.3 * node_rand(&seed);
    }
    for (int c = 0; c < 3; ++c) {
      app[3 * n + c] = 0.2 * node_rand(&seed);
      curlq[c][n] = 0.3 * node_rand(&seed);
    }
    sigma[n] = 0.6 + 0.3 * node_rand(&seed);
    coefq[n] = 0.8 + 0.4 * node_rand(&seed);
    jac[n] = 1.0 + 0.4 * node_rand(&seed);
    jac_em[n] = 1.0 + 0.4 * node_rand(&seed);
  }
  // the applied accelerations are physical expansions
  double acc[3][3 * 8];
  for (int s = 0; s < ns; ++s) {
    for (int c = 0; c < 3; ++c) {
      step_test_modal(cdim, accq[s][c], NULL, &acc[s][c * nn]);
    }
  }
  const double *accels[GKYL_MAX_SPECIES] = {acc[0], acc[1], acc[2]};
  const double *coefs[1] = {coefq};

  double max_node = 0.0, max_null = 0.0, max_plain = 0.0, max_plain_rep = 0.0;
  bool fixed = true;
  const double dt_olds[4] = {0.0, h, 0.6 * h, h};
  for (int with_mass = 0; with_mass < 3; ++with_mass) {
    // 0: collisions with static species, 1: and among the species, 2: no collisions
    const bool has_coll = with_mass == 1, has_fric = with_mass < 2;
    const double *frics[GKYL_MAX_SPECIES] = {fric[0], NULL, fric[2]};
    for (int kind = 0; kind < 4; ++kind) {
      const bool is_sync = kind == 3;
      const double dt_old = dt_olds[kind], dt_new = is_sync ? dt_old : h;
      for (int is_mapped = 0; is_mapped < 2; ++is_mapped) {
        const double *jk = is_mapped ? jac : NULL, *jek = is_mapped ? jac_em : NULL;
        // the expansions of the states of the grid
        double fl[3][40], em[64], curl[24], frc[3][24],
          sho[3][FLUID_EM_COUPLING_COLL_NUM_SPLIT * 8];
        for (int s = 0; s < ns; ++s) {
          for (int c = 0; c < 5; ++c) {
            step_test_modal(cdim, fq[s][c], c < 4 || has_energy[s] ? jk : NULL, &fl[s][c * nn]);
          }
          for (int c = 0; c < 3; ++c) {
            step_test_modal(cdim, Fq[s][c], jk, &frc[s][c * nn]);
          }
          for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) {
            step_test_modal(cdim, shoq[s][c], jk, &sho[s][c * nn]);
          }
        }
        for (int c = 0; c < 8; ++c) {
          step_test_modal(cdim, emq[c], c < 6 ? jek : NULL, &em[c * nn]);
        }
        for (int c = 0; c < 3; ++c) {
          step_test_modal(cdim, curlq[c], jek, &curl[c * nn]);
        }
        double fl_in[3][40], em_in[64];
        memcpy(fl_in, fl, sizeof(fl));
        memcpy(em_in, em, sizeof(em));

        // the projector at the nodes (ns values per node), which the step of the output keeps
        double avgk[3][FLUID_EM_COUPLING_COLL_NUM_AVG * 8], prk[3][3 * 8], repk[8], wshk[8];
        for (int s = 0; s < ns; ++s) {
          for (int i = 0; i < ns * nn; ++i) {
            prk[s][i] = 7.0;
          }
        }
        double *fluid[GKYL_MAX_SPECIES] = {fl[0], fl[1], fl[2]};
        double *avgs[GKYL_MAX_SPECIES] = {avgk[0], avgk[1], avgk[2]};
        double *projs[GKYL_MAX_SPECIES] = {prk[0], prk[1], prk[2]};
        const double *forces[GKYL_MAX_SPECIES] = {frc[0], frc[1], frc[2]};
        // the transport step before took back no share of the second species (nor of any species
        // without collisions)
        const double *shares_old[GKYL_MAX_SPECIES] = {sho[0], NULL, sho[2]};
        const bool has_old = dt_old > 0.0 && has_fric;
        steps[cdim - 1](
          ns, has_coll ? mass : NULL, cv, qbym, has_energy, is_sr, sr_eos, eps0, false, dt_old,
          dt_new, is_sync, accels, ext_em, app, curl, sigma, jk, jek, has_coll ? 1 : 0, pair,
          has_coll ? coefs : NULL, has_fric ? frics : NULL, forces, has_old ? shares_old : NULL,
          avgs, projs, repk, wshk, fluid, em
        );

        // the outputs given as NULL change nothing else, and are not written
        double fl2[3][40], em2[64], prk2[3][3 * 8];
        memcpy(fl2, fl_in, sizeof(fl_in));
        memcpy(em2, em_in, sizeof(em_in));
        for (int s = 0; s < ns; ++s) {
          for (int i = 0; i < ns * nn; ++i) {
            prk2[s][i] = s == 1 ? 9.0 : 7.0;
          }
        }
        double *fluid2[GKYL_MAX_SPECIES] = {fl2[0], fl2[1], fl2[2]};
        double *projs2[GKYL_MAX_SPECIES] = {prk2[0], NULL, prk2[2]};
        steps[cdim - 1](
          ns, has_coll ? mass : NULL, cv, qbym, has_energy, is_sr, sr_eos, eps0, false, dt_old,
          dt_new, is_sync, accels, ext_em, app, curl, sigma, jk, jek, has_coll ? 1 : 0, pair,
          has_coll ? coefs : NULL, has_fric ? frics : NULL, forces, has_old ? shares_old : NULL,
          NULL, projs2, NULL, NULL, fluid2, em2
        );
        for (int s = 0; s < ns; ++s) {
          max_null = fmax(max_null, max_diff(5 * nn, fl2[s], fl[s]));
        }
        max_null = fmax(max_null, max_diff(8 * nn, em2, em));
        for (int i = 0; i < ns * nn; ++i) {
          max_null = fmax(max_null, fabs(prk2[1][i] - 9.0));
          max_null = fmax(max_null, fabs(prk2[0][i] - prk[0][i]));
        }

        // the density, B, the potentials and the energy block of the isothermal species are kept
        for (int s = 0; s < ns; ++s) {
          for (int i = 0; i < nn; ++i) {
            fixed = fixed && fl[s][i] == fl_in[s][i];
            fixed = fixed && (has_energy[s] || fl[s][4 * nn + i] == fl_in[s][4 * nn + i]);
          }
        }
        for (int i = 3 * nn; i < 8 * nn; ++i) {
          fixed = fixed && em[i] == em_in[i];
        }

        // the node step of the physical values
        double newq[3][5][8], newE[3][8], newrep[8], newwsh[8];
        for (int s = 0; s < ns; ++s) {
          for (int c = 0; c < 5; ++c) {
            step_test_nodal(cdim, &fl[s][c * nn], jk, newq[s][c]);
          }
        }
        for (int c = 0; c < 3; ++c) {
          step_test_nodal(cdim, &em[c * nn], jek, newE[c]);
        }
        step_test_nodal(cdim, repk, jk, newrep);
        step_test_nodal(cdim, wshk, jk, newwsh);
        for (int n = 0; n < nn; ++n) {
          double rho[3], M[9], eint[3], en[3], F[9], a[9], E[3], B[3], J[3], rhot = 0.0;
          double sho_n[3][FLUID_EM_COUPLING_COLL_NUM_SPLIT], K[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
          double avg_n[3][FLUID_EM_COUPLING_COLL_NUM_AVG], pr_n[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
          for (int s = 0; s < ns; ++s) {
            for (int r = 0; r < ns; ++r) {
              pr_n[s][r] = 7.0;
            }
          }
          double rep_n = 0.0, wsh_n = 0.0, extE[3];
          const double *fric_n[GKYL_MAX_SPECIES];
          memset(K, 0, sizeof(K));
          if (has_coll) {
            K[0][1] = K[1][0] = coefq[n];
          }
          for (int s = 0; s < ns; ++s) {
            double m2 = 0.0;
            rho[s] = fq[s][0][n];
            rhot += rho[s];
            for (int c = 0; c < 3; ++c) {
              M[3 * s + c] = fq[s][1 + c][n];
              m2 += M[3 * s + c] * M[3 * s + c];
              F[3 * s + c] = Fq[s][c][n];
              a[3 * s + c] = accq[s][c][n];
            }
            en[s] = has_energy[s] ? fq[s][4][n] : 0.0;
            eint[s] = has_energy[s] ? en[s] - 0.5 * m2 / rho[s] : 0.0;
            for (int c = 0; c < FLUID_EM_COUPLING_COLL_NUM_SPLIT; ++c) {
              sho_n[s][c] = s == 1 ? 0.0 : shoq[s][c][n];
            }
            fric_n[s] = has_fric && frics[s] ? &frics[s][FLUID_EM_COUPLING_COLL_NUM_STATIC * n] : 0;
          }
          double M_old[9], eint_old[3];
          memcpy(M_old, M, sizeof(M));
          memcpy(eint_old, eint, sizeof(eint));
          for (int c = 0; c < 3; ++c) {
            E[c] = emq[c][n];
            extE[c] = ext_em[6 * n + c];
            B[c] = emq[3 + c][n] + ext_em[6 * n + 3 + c];
            J[c] = curlq[c][n] + app[3 * n + c];
          }
          fluid_em_coupling_coll_node_split_step(
            ns, has_coll ? mass : NULL, cv, qbym, eps0, false, dt_old, dt_new, is_sync,
            sigma[n] * 0.5 * (dt_old + dt_new), has_energy, rho, a, fric_n,
            (const double(*)[GKYL_MAX_SPECIES])K, F,
            dt_old > 0.0 && has_fric ? (const double(*)[FLUID_EM_COUPLING_COLL_NUM_SPLIT])sho_n :
                                       NULL,
            extE, B, J, M, eint, E, avg_n, pr_n, &rep_n, &wsh_n
          );
          double *err = &max_node;
          for (int c = 0; c < 3; ++c) {
            *err = fmax(*err, fabs(newE[c][n] - E[c]));
          }
          for (int s = 0; s < ns; ++s) {
            double dm2 = 0.0;
            for (int c = 0; c < 3; ++c) {
              *err = fmax(*err, fabs(newq[s][1 + c][n] - M[3 * s + c]) / rho[s]);
              dm2 += (M[3 * s + c] - M_old[3 * s + c]) * (M[3 * s + c] + M_old[3 * s + c]);
            }
            if (has_energy[s]) {
              double en_new = en[s] + 0.5 * dm2 / rho[s] + (eint[s] - eint_old[s]);
              *err = fmax(*err, fabs(newq[s][4][n] - en_new) / rho[s]);
            }
            for (int r = 0; r < ns; ++r) {
              *err = fmax(*err, fabs(prk[s][ns * n + r] - pr_n[s][r]));
            }
            for (int c = 0; has_fric && c < FLUID_EM_COUPLING_COLL_NUM_AVG; ++c) {
              double v = avgk[s][FLUID_EM_COUPLING_COLL_NUM_AVG * n + c];
              *err = fmax(*err, fabs(v - avg_n[s][c]) / (1.0 + fabs(avg_n[s][c])));
            }
          }
          *err = fmax(*err, fabs(newrep[n] - rep_n) / rhot);
          *err = fmax(*err, fabs(newwsh[n] - wsh_n) / rhot);
        }

        // without collisions, equal steps are the solve of the run
        if (with_mass == 2 && kind == 1) {
          double flp[3][40], emp[64];
          memcpy(flp, fl_in, sizeof(fl_in));
          memcpy(emp, em_in, sizeof(em_in));
          double *fluidp[GKYL_MAX_SPECIES] = {flp[0], flp[1], flp[2]};
          fric_plain_kernels[cdim - 1](
            ns, qbym, has_energy, eps0, false, h, accels, ext_em, app, curl, sigma, jk, jek, fluidp,
            emp
          );
          for (int s = 0; s < ns; ++s) {
            max_plain = fmax(max_plain, max_diff(5 * nn, flp[s], fl[s]));
          }
          max_plain = fmax(max_plain, max_diff(8 * nn, emp, em));
          for (int n = 0; n < nn; ++n) {
            max_plain_rep = fmax(max_plain_rep, fabs(newrep[n]));
          }
        }
      }
    }
  }
  TEST_CHECK(max_node < 1.0e-12);
  TEST_MSG("%dx: kernel against the node step %.3e", cdim, max_node);
  TEST_CHECK(max_null == 0.0);
  TEST_MSG("%dx: outputs given as NULL changed the rest by %.3e", cdim, max_null);
  TEST_CHECK(fixed);
  TEST_MSG("%dx: the density, B, the potentials or an isothermal energy block changed", cdim);
  TEST_CHECK(max_plain < 1.0e-13 && max_plain_rep < 1.0e-13);
  TEST_MSG(
    "%dx: equal steps without collisions against the solve of the run %.3e, rep %.3e", cdim,
    max_plain, max_plain_rep
  );
}

static void
test_step_kernel_1x(void)
{
  test_step_kernel(1);
}

static void
test_step_kernel_2x(void)
{
  test_step_kernel(2);
}

static void
test_step_kernel_3x(void)
{
  test_step_kernel(3);
}

// The updater of the source step of the split (gkyl_dg_calc_fluid_em_coupling_step) with three
// species (one isothermal) and a force: without collisions, the step of equal steps is advance to
// the last bit and clears rep; with collisions with static species, a projector of the share and
// heat capacities other than 3/2, every cell is the kernel of the step (the averages and the
// projector too), the step of the output keeps the projector, and no node fails.
// Largest difference in cell loc of the mean field of a solve (em_mean, [Ex, Ey, Ez]) from the
// mean of the fields before (em0) and after (em) it, relative to the largest of them.
static double
em_mean_diff(
  int nn, const struct gkyl_array *em_mean, const struct gkyl_array *em0,
  const struct gkyl_array *em, long loc
)
{
  const double *m = gkyl_array_cfetch(em_mean, loc), *e0 = gkyl_array_cfetch(em0, loc);
  const double *e1 = gkyl_array_cfetch(em, loc);
  double d = 0.0, scale = 0.0;
  for (int k = 0; k < 3 * nn; ++k) {
    d = fmax(d, fabs(m[k] - 0.5 * (e0[k] + e1[k])));
    scale = fmax(scale, fmax(fabs(e0[k]), fabs(e1[k])));
  }
  return d / fmax(scale, 1.0e-300);
}

static void
test_step_updater(void)
{
  int cdim = 2, ns = 3;
  struct multi_data dat = multi_data_new(cdim, ns, true);
  int nn = dat.num_nodes;
  long vol = dat.local_ext.volume;
  double h = 0.21;
  struct gkyl_array *force[GKYL_MAX_SPECIES], *fric[GKYL_MAX_SPECIES], *avg[GKYL_MAX_SPECIES];
  struct gkyl_array *proj[GKYL_MAX_SPECIES], *share_old[GKYL_MAX_SPECIES];
  struct gkyl_array *fluid0[GKYL_MAX_SPECIES], *fluid1[GKYL_MAX_SPECIES];
  const struct gkyl_array *accels[GKYL_MAX_SPECIES], *forces[GKYL_MAX_SPECIES];
  const struct gkyl_array *frics[GKYL_MAX_SPECIES];
  for (int n = 0; n < ns; ++n) {
    force[n] = mkarr(3 * nn, vol);
    multi_fill(force[n], 8, n, 1.0);
    fric[n] = mkarr(FLUID_EM_COUPLING_COLL_NUM_STATIC * nn, vol);
    avg[n] = mkarr(FLUID_EM_COUPLING_COLL_NUM_AVG * nn, vol);
    proj[n] = mkarr(ns * nn, vol);
    share_old[n] = mkarr(GKYL_DG_CALC_FLUID_EM_COUPLING_NUM_SHARE * nn, vol);
    multi_fill(share_old[n], 9, n, 0.2);
    fluid0[n] = mkarr(5 * nn, vol);
    fluid1[n] = mkarr(5 * nn, vol);
    gkyl_array_copy(fluid0[n], dat.fluid[n]);
    gkyl_array_clear(avg[n], 0.0);
    for (long loc = 0; loc < vol; ++loc) {
      double *fric_d = gkyl_array_fetch(fric[n], loc);
      for (int q = 0; q < nn; ++q) {
        double *fr = &fric_d[FLUID_EM_COUPLING_COLL_NUM_STATIC * q];
        double rate = 3.0 * (0.6 + multi_value(11, n, loc, q));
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
    accels[n] = dat.app_accel[n];
    forces[n] = force[n];
    frics[n] = fric[n];
  }
  struct gkyl_array *em0 = mkarr(8 * nn, vol), *em1 = mkarr(8 * nn, vol), *rep = mkarr(nn, vol);
  struct gkyl_array *wshare = mkarr(nn, vol);
  struct gkyl_array *em_mean = mkarr(3 * nn, vol);
  gkyl_array_copy(em0, dat.em);
  struct gkyl_dg_calc_fluid_em_coupling_inp inp = {
    .conf_basis = &dat.basis,
    .conf_range = &dat.local,
    .num_species = ns,
    .qbym = dat.qbym,
    .has_energy = dat.has_energy,
    .app_accel = accels,
    .ext_em = dat.ext_em,
    .app_current = dat.app_current,
    .curl_current = dat.curl_current,
    .sigma = dat.sigma,
    .force = forces,
    .epsilon0 = 1.3,
  };

  // without collisions: the step of equal steps is advance
  struct gkyl_dg_calc_fluid_em_coupling *up = gkyl_dg_calc_fluid_em_coupling_inew(&inp);
  gkyl_array_clear(rep, 1.0);
  gkyl_array_clear(wshare, 1.0);
  TEST_CHECK(
    gkyl_dg_calc_fluid_em_coupling_step(
      up, h, h, false, NULL, dat.fluid, dat.em, rep, wshare, em_mean
    ) == 0
  );
  for (int n = 0; n < ns; ++n) {
    gkyl_array_copy(fluid1[n], fluid0[n]);
  }
  gkyl_array_copy(em1, em0);
  gkyl_dg_calc_fluid_em_coupling_advance(up, h, fluid1, em1);
  double max_plain = 0.0, max_rep = 0.0, max_mean = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &dat.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&dat.local, iter.idx);
    max_mean = fmax(max_mean, em_mean_diff(nn, em_mean, em0, dat.em, loc));
    for (int n = 0; n < ns; ++n) {
      max_plain = fmax(
        max_plain,
        max_diff(5 * nn, gkyl_array_cfetch(dat.fluid[n], loc), gkyl_array_cfetch(fluid1[n], loc))
      );
    }
    max_plain = fmax(
      max_plain, max_diff(8 * nn, gkyl_array_cfetch(dat.em, loc), gkyl_array_cfetch(em1, loc))
    );
    const double *rep_d = gkyl_array_cfetch(rep, loc), *wshare_d = gkyl_array_cfetch(wshare, loc);
    for (int k = 0; k < nn; ++k) {
      max_rep = fmax(max_rep, fmax(fabs(rep_d[k]), fabs(wshare_d[k])));
    }
  }
  TEST_CHECK(max_plain == 0.0 && max_rep == 0.0);
  TEST_MSG("equal steps without collisions against advance %.3e, rep %.3e", max_plain, max_rep);
  TEST_CHECK(max_mean < 1.0e-15);
  TEST_MSG("mean field of the solve against (E^n + E^{n+1})/2 %.3e", max_mean);
  gkyl_dg_calc_fluid_em_coupling_release(up);

  // with collisions with static species (and heat capacities of gas_gamma 1.4 and 2): every cell
  // is the kernel
  double cv[GKYL_MAX_SPECIES] = {2.5, 1.0, 1.5};
  inp.cv = cv;
  inp.fric = frics;
  inp.fric_avg = avg;
  inp.proj = proj;
  up = gkyl_dg_calc_fluid_em_coupling_inew(&inp);
  const struct gkyl_array *shares_old[GKYL_MAX_SPECIES] = {share_old[0], share_old[1], share_old[2]};
  double max_kernel = 0.0, max_kept = 0.0;
  for (int kind = 0; kind < 3; ++kind) {
    // a step from another step, then the step of the output (which keeps the projector)
    const bool is_sync = kind == 2;
    const double dt_old = kind == 0 ? 0.6 * h : h;
    for (int n = 0; n < ns; ++n) {
      gkyl_array_copy(dat.fluid[n], fluid0[n]);
      gkyl_array_copy(fluid1[n], fluid0[n]);
      gkyl_array_clear(proj[n], kind == 2 ? 5.0 : 0.0);
    }
    gkyl_array_copy(dat.em, em0);
    gkyl_array_copy(em1, em0);
    TEST_CHECK(
      gkyl_dg_calc_fluid_em_coupling_step(
        up, dt_old, h, is_sync, shares_old, dat.fluid, dat.em, rep, wshare, em_mean
      ) == 0
    );
    gkyl_range_iter_init(&iter, &dat.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&dat.local, iter.idx);
      const double *app_accels[GKYL_MAX_SPECIES], *frics_d[GKYL_MAX_SPECIES];
      const double *forces_d[GKYL_MAX_SPECIES], *sho_d[GKYL_MAX_SPECIES];
      double *fluids[GKYL_MAX_SPECIES], avg_k[3][FLUID_EM_COUPLING_COLL_NUM_AVG * 8];
      double pr_k[3][3 * 8], rep_k[8], wsh_k[8], *avgs[GKYL_MAX_SPECIES], *prs[GKYL_MAX_SPECIES];
      for (int n = 0; n < ns; ++n) {
        app_accels[n] = gkyl_array_cfetch(dat.app_accel[n], loc);
        frics_d[n] = gkyl_array_cfetch(fric[n], loc);
        forces_d[n] = gkyl_array_cfetch(force[n], loc);
        sho_d[n] = gkyl_array_cfetch(share_old[n], loc);
        fluids[n] = gkyl_array_fetch(fluid1[n], loc);
        avgs[n] = avg_k[n];
        prs[n] = pr_k[n];
      }
      bool is_sr[GKYL_MAX_SPECIES] = {false};
      fluid_em_coupling_step_2x_ser_p1(
        ns, NULL, cv, dat.qbym, dat.has_energy, is_sr, NULL, 1.3, false, dt_old, h, is_sync,
        app_accels, gkyl_array_cfetch(dat.ext_em, loc), gkyl_array_cfetch(dat.app_current, loc),
        gkyl_array_cfetch(dat.curl_current, loc), gkyl_array_cfetch(dat.sigma, loc), NULL, NULL, 0,
        NULL, NULL, frics_d, forces_d, sho_d, avgs, prs, rep_k, wsh_k, fluids,
        gkyl_array_fetch(em1, loc)
      );
      for (int n = 0; n < ns; ++n) {
        max_kernel =
          fmax(max_kernel, max_diff(5 * nn, gkyl_array_cfetch(dat.fluid[n], loc), fluids[n]));
        max_kernel = fmax(
          max_kernel,
          max_diff(FLUID_EM_COUPLING_COLL_NUM_AVG * nn, gkyl_array_cfetch(avg[n], loc), avg_k[n])
        );
        const double *pr_d = gkyl_array_cfetch(proj[n], loc);
        for (int k = 0; k < ns * nn; ++k) {
          if (is_sync) {
            max_kept = fmax(max_kept, fabs(pr_d[k] - 5.0));
          } else {
            max_kernel = fmax(max_kernel, fabs(pr_d[k] - pr_k[n][k]));
          }
        }
      }
      max_kernel = fmax(
        max_kernel, max_diff(8 * nn, gkyl_array_cfetch(dat.em, loc), gkyl_array_cfetch(em1, loc))
      );
      max_kernel = fmax(max_kernel, max_diff(nn, gkyl_array_cfetch(rep, loc), rep_k));
      max_kernel = fmax(max_kernel, max_diff(nn, gkyl_array_cfetch(wshare, loc), wsh_k));
      max_mean = fmax(max_mean, em_mean_diff(nn, em_mean, em0, dat.em, loc));
    }
  }
  TEST_CHECK(max_kernel == 0.0);
  TEST_MSG("updater against the kernel %.3e", max_kernel);
  TEST_CHECK(max_mean < 1.0e-15);
  TEST_MSG("mean field of the solve against (E^n + E^{n+1})/2 %.3e", max_mean);
  TEST_CHECK(max_kept == 0.0);
  TEST_MSG("projector changed by the step of the output %.3e", max_kept);
  gkyl_dg_calc_fluid_em_coupling_release(up);

  for (int n = 0; n < ns; ++n) {
    TEST_CHECK(force[n]->ref_count.count == 1 && proj[n]->ref_count.count == 1);
    gkyl_array_release(force[n]);
    gkyl_array_release(fric[n]);
    gkyl_array_release(avg[n]);
    gkyl_array_release(proj[n]);
    gkyl_array_release(share_old[n]);
    gkyl_array_release(fluid0[n]);
    gkyl_array_release(fluid1[n]);
  }
  gkyl_array_release(em0);
  gkyl_array_release(em1);
  gkyl_array_release(rep);
  gkyl_array_release(wshare);
  gkyl_array_release(em_mean);
  multi_data_release(&dat);
}

// The updater of a split with collisions (pair 0-2, species 1 an isothermal spectator; with sr,
// two special relativistic Synge gases in 1x on a mapped grid), its force, projector, share and a
// right-hand side of a stage, for gkyl_dg_calc_fluid_em_coupling_stage_share and _transport_force.
struct share_data {
  struct multi_data dat;
  bool is_sr;
  struct gkyl_wv_eqn *sr_eqn;
  struct sr_euler_eos eos;
  struct gkyl_array *coef, *jacob, *force[GKYL_MAX_SPECIES], *proj[GKYL_MAX_SPECIES];
  struct gkyl_array *share[GKYL_MAX_SPECIES], *rhs[GKYL_MAX_SPECIES], *rhs_in[GKYL_MAX_SPECIES];
  struct gkyl_dg_calc_fluid_em_coupling *up;
};

// A state of the relativistic test at node q of cell loc: rest-frame density, Theta and four-velocity.
static void
share_sr_prim(int species, long loc, int q, double *rho, double *theta, double *u)
{
  *rho = 1.0 + 0.3 * multi_value(20, species, loc, q);
  *theta = 0.5 + 0.4 * multi_value(21, species, loc, q);
  for (int c = 0; c < 3; ++c) {
    u[c] = (c == 0 ? 0.6 : 0.3) * multi_value(22 + c, species, loc, q);
  }
}

static struct share_data
share_data_new(bool is_sr)
{
  struct share_data sd = {.is_sr = is_sr};
  const int cdim = is_sr ? 1 : 2, ns = is_sr ? 2 : 3;
  sd.dat = multi_data_new(cdim, ns, !is_sr);
  const int nn = sd.dat.num_nodes;
  const long vol = sd.dat.local_ext.volume;
  sd.coef = mkarr(nn, vol);
  gkyl_array_clear(sd.coef, 1.0);
  sd.jacob = mkarr(nn, vol);
  multi_fill(sd.jacob, 26, 0, 0.6);
  for (int k = 0; k < nn; ++k) {
    gkyl_array_shiftc(sd.jacob, 1.0, k);
  }
  if (is_sr) {
    sd.sr_eqn = gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
      .eos = WV_SR_EULER_EOS_SYNGE,
      .vdim = 3,
      .rp_type = WV_SR_EULER_RP_HLLC,
    });
    sd.eos = sr_euler_eos_init(WV_SR_EULER_EOS_SYNGE, 0.0, 3);
    // states at the nodes times the Jacobian
    for (int n = 0; n < ns; ++n) {
      for (long loc = 0; loc < vol; ++loc) {
        const double *jac = gkyl_array_cfetch(sd.jacob, loc);
        double qn[5][2];
        for (int q = 0; q < nn; ++q) {
          double rho, theta, u[3], st[5];
          share_sr_prim(n, loc, q, &rho, &theta, u);
          sr_euler_cons_vars(&sd.eos, rho, theta, u, st);
          for (int c = 0; c < 5; ++c) {
            qn[c][q] = jac[q] * st[c];
          }
        }
        double *fl = gkyl_array_fetch(sd.dat.fluid[n], loc);
        for (int c = 0; c < 5; ++c) {
          jacob_to_modal[0](qn[c], &fl[c * nn]);
        }
      }
    }
  }
  for (int n = 0; n < ns; ++n) {
    sd.force[n] = mkarr(3 * nn, vol);
    multi_fill(sd.force[n], 27, n, 0.5);
    sd.proj[n] = mkarr(ns * nn, vol);
    sd.share[n] = mkarr(GKYL_DG_CALC_FLUID_EM_COUPLING_NUM_SHARE * nn, vol);
    sd.rhs[n] = mkarr(5 * nn, vol);
    sd.rhs_in[n] = mkarr(5 * nn, vol);
  }
  // a projector of zero column sums between the pair, at each node: [[a, -b], [-a, b]]
  const int last = ns - 1;
  for (long loc = 0; loc < vol; ++loc) {
    for (int n = 0; n < ns; ++n) {
      double *pr = gkyl_array_fetch(sd.proj[n], loc);
      for (int q = 0; q < nn; ++q) {
        const double a = 0.5 + 0.4 * multi_value(28, 0, loc, q);
        const double b = 0.5 + 0.4 * multi_value(29, 0, loc, q);
        for (int r = 0; r < ns; ++r) {
          double v = 0.0;
          if (n == 0 || n == last) {
            v = r == 0 ? a : (r == last ? -b : 0.0);
            v *= n == 0 ? 1.0 : -1.0;
          }
          pr[ns * q + r] = v;
        }
      }
    }
  }
  static const double mass[GKYL_MAX_SPECIES] = {1.0, 1.0, 1.0};
  static const int pair[2][1][2] = {{{0, 2}}, {{0, 1}}};
  const struct gkyl_array *accels[GKYL_MAX_SPECIES], *forces[GKYL_MAX_SPECIES];
  const struct gkyl_wv_eqn *sr_eqns[GKYL_MAX_SPECIES];
  for (int n = 0; n < ns; ++n) {
    accels[n] = sd.dat.app_accel[n];
    forces[n] = sd.force[n];
    sr_eqns[n] = sd.sr_eqn;
  }
  const struct gkyl_array *coefs[1] = {sd.coef};
  struct gkyl_dg_calc_fluid_em_coupling_inp inp = {
    .conf_basis = &sd.dat.basis,
    .conf_range = &sd.dat.local,
    .num_species = ns,
    .qbym = sd.dat.qbym,
    .has_energy = sd.dat.has_energy,
    .sr_eqn = is_sr ? sr_eqns : NULL,
    .app_accel = accels,
    .ext_em = sd.dat.ext_em,
    .app_current = sd.dat.app_current,
    .curl_current = sd.dat.curl_current,
    .jacob = is_sr ? sd.jacob : NULL,
    .mass = mass,
    .num_pairs = 1,
    .pair = pair[is_sr ? 1 : 0],
    .coef = coefs,
    .force = forces,
    .proj = sd.proj,
    .epsilon0 = 1.0,
  };
  sd.up = gkyl_dg_calc_fluid_em_coupling_inew(&inp);
  return sd;
}

static void
share_data_release(struct share_data *sd)
{
  gkyl_dg_calc_fluid_em_coupling_release(sd->up);
  for (int n = 0; n < sd->dat.num_species; ++n) {
    gkyl_array_release(sd->force[n]);
    gkyl_array_release(sd->proj[n]);
    gkyl_array_release(sd->share[n]);
    gkyl_array_release(sd->rhs[n]);
    gkyl_array_release(sd->rhs_in[n]);
  }
  gkyl_array_release(sd->coef);
  gkyl_array_release(sd->jacob);
  if (sd->sr_eqn) {
    gkyl_wv_eqn_release(sd->sr_eqn);
  }
  multi_data_release(&sd->dat);
}

// Node values of component c (nn values) of an expansion of ncomp blocks.
static void
share_nodal(int cdim, const struct gkyl_array *arr, long loc, int c, double *out)
{
  const double *d = gkyl_array_cfetch(arr, loc);
  jacob_to_nodal[cdim - 1](&d[c * (1 << cdim)], out);
}

// The share a stage of the transport step of Newtonian species takes back
// (gkyl_dg_calc_fluid_em_coupling_stage_share), three species in 2x (the second isothermal, a
// spectator) with a projector of zero column sums between the first and the last, a colliding
// pair: at the nodes the momentum of the stage loses P_s = sum_r proj_sr fhat'_r, fhat' = fhat
// less the force rho_s a of the common acceleration a = (fhat_0 + fhat_2)/(rho_0 + rho_2) of the
// pair, fhat = R_M - u R_rho, and the energy P_s . u_s (the internal energy of the stage is
// unchanged), the momenta lose nothing in total, the densities, the spectator and its energy block
// are unchanged, and the share accumulates the stages of SSP-RK3: the first sets it (P/6,
// D = -P), the second adds P/6 and D += P, the third adds 2P/3 and scales D at each node by
// |D|^2/(|D|^2 + 4 |Q|^2), with Q = P_1 + P_2 - 2 P_3. A stage that moves the mass at the velocity
// of the state of the stage (R_M = u R_rho) takes no share.
static void
test_stage_share(void)
{
  struct share_data sd = share_data_new(false);
  const int cdim = sd.dat.cdim, ns = sd.dat.num_species, nn = sd.dat.num_nodes, last = ns - 1;
  const int nsh = GKYL_DG_CALC_FLUID_EM_COUPLING_NUM_SHARE;
  const double dt = 0.3;
  // the stages of SSP-RK3 the passes take, their weights in the share and in D; the last pass
  // moves the mass at the velocity of the state (the first stage of a step)
  const int rk_stage[4] = {1, 2, 3, 1};
  const double weight[4] = {1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0};
  double max_node = 0.0, max_sum = 0.0, max_share = 0.0, max_gal = 0.0, min_phi = 1.0;
  bool kept = true;
  struct gkyl_range_iter iter;
  for (int pass = 0; pass < 4; ++pass) {
    for (int n = 0; n < ns; ++n) {
      multi_fill(sd.rhs[n], 30 + pass, n, 1.0);
    }
    if (pass == 3) {
      gkyl_range_iter_init(&iter, &sd.dat.local);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&sd.dat.local, iter.idx);
        for (int n = 0; n < ns; ++n) {
          double fq[4][8], rq[4][8];
          for (int c = 0; c < 4; ++c) {
            share_nodal(cdim, sd.dat.fluid[n], loc, c, fq[c]);
            share_nodal(cdim, sd.rhs[n], loc, c, rq[c]);
          }
          double *rh = gkyl_array_fetch(sd.rhs[n], loc);
          for (int c = 0; c < 3; ++c) {
            for (int q = 0; q < nn; ++q) {
              rq[1 + c][q] = fq[1 + c][q] / fq[0][q] * rq[0][q];
            }
            jacob_to_modal[cdim - 1](rq[1 + c], &rh[(1 + c) * nn]);
          }
        }
      }
    }
    for (int n = 0; n < ns; ++n) {
      gkyl_array_copy(sd.rhs_in[n], sd.rhs[n]);
    }
    // the share before the pass at the first cell, to check the accumulation there
    double share_before[3][GKYL_DG_CALC_FLUID_EM_COUPLING_NUM_SHARE * 8];
    long loc0 = gkyl_range_idx(&sd.dat.local, sd.dat.local.lower);
    for (int n = 0; n < ns; ++n) {
      memcpy(share_before[n], gkyl_array_cfetch(sd.share[n], loc0), sizeof(double) * nsh * nn);
    }
    gkyl_dg_calc_fluid_em_coupling_stage_share(
      sd.up, dt, rk_stage[pass], (const struct gkyl_array *const *)sd.dat.fluid, sd.rhs, sd.share
    );
    gkyl_range_iter_init(&iter, &sd.dat.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&sd.dat.local, iter.idx);
      const double *proj_d[GKYL_MAX_SPECIES];
      double fq[3][4][8], rq[3][5][8], rq1[3][5][8], shq[3][7][8], fhat[3][3][8];
      for (int n = 0; n < ns; ++n) {
        proj_d[n] = gkyl_array_cfetch(sd.proj[n], loc);
        for (int c = 0; c < 5; ++c) {
          if (c < 4) {
            share_nodal(cdim, sd.dat.fluid[n], loc, c, fq[n][c]);
          }
          share_nodal(cdim, sd.rhs_in[n], loc, c, rq[n][c]);
          share_nodal(cdim, sd.rhs[n], loc, c, rq1[n][c]);
        }
        for (int c = 0; c < nsh; ++c) {
          share_nodal(cdim, sd.share[n], loc, c, shq[n][c]);
        }
        for (int c = 0; c < 3; ++c) {
          for (int q = 0; q < nn; ++q) {
            fhat[n][c][q] = rq[n][1 + c][q] - fq[n][1 + c][q] / fq[n][0][q] * rq[n][0][q];
          }
        }
      }
      // the common acceleration of the pair out of fhat, at the densities of the stage
      for (int q = 0; q < nn; ++q) {
        const double rho0 = fq[0][0][q], rho2 = fq[last][0][q];
        for (int c = 0; c < 3; ++c) {
          const double a = (fhat[0][c][q] + fhat[last][c][q]) / (rho0 + rho2);
          fhat[0][c][q] -= rho0 * a;
          fhat[last][c][q] -= rho2 * a;
        }
      }
      for (int q = 0; q < nn; ++q) {
        double dsum[3] = {0.0};
        for (int n = 0; n < ns; ++n) {
          double P[3], work = 0.0;
          for (int c = 0; c < 3; ++c) {
            P[c] = 0.0;
            for (int r = 0; r < ns; ++r) {
              P[c] += proj_d[n][ns * q + r] * fhat[r][c][q];
            }
            work += P[c] * fq[n][1 + c][q] / fq[n][0][q];
            max_node = fmax(max_node, fabs(rq1[n][1 + c][q] - (rq[n][1 + c][q] - P[c])));
            dsum[c] += rq1[n][1 + c][q] - rq[n][1 + c][q];
            if (pass == 3) {
              max_gal = fmax(max_gal, fabs(rq1[n][1 + c][q] - rq[n][1 + c][q]));
              max_gal = fmax(max_gal, fabs(shq[n][c][q]) + fabs(shq[n][4 + c][q]));
            }
            if (pass == 0) {
              max_share = fmax(max_share, fabs(shq[n][c][q] - weight[0] * P[c]));
              max_share = fmax(max_share, fabs(shq[n][4 + c][q] + P[c]));
            }
          }
          kept = kept && rq1[n][0][q] == rq[n][0][q];
          if (sd.dat.has_energy[n]) {
            max_node = fmax(max_node, fabs(rq1[n][4][q] - (rq[n][4][q] - work)));
            if (pass == 0) {
              max_share = fmax(max_share, fabs(shq[n][3][q] - weight[0] * work));
            }
          } else {
            kept = kept && rq1[n][4][q] == rq[n][4][q];
            for (int c = 0; c < nsh; ++c) {
              kept = kept && shq[n][c][q] == 0.0;
            }
          }
        }
        for (int c = 0; c < 3; ++c) {
          max_sum = fmax(max_sum, fabs(dsum[c]));
        }
      }
      // the later stages add their weighted shares to the mean, the second its share to D, and the
      // third scales D at each node by the limit of its phase (at the first cell)
      if ((pass == 1 || pass == 2) && loc == loc0) {
        for (int n = 0; n < ns; ++n) {
          const double *sh = gkyl_array_cfetch(sd.share[n], loc);
          const double *r0 = gkyl_array_cfetch(sd.rhs_in[n], loc),
                       *r1 = gkyl_array_cfetch(sd.rhs[n], loc);
          double Pm[3][8];
          for (int c = 0; c < 3; ++c) {
            for (int k = 0; k < nn; ++k) {
              Pm[c][k] = r0[(1 + c) * nn + k] - r1[(1 + c) * nn + k];
              const double want = share_before[n][c * nn + k] + weight[pass] * Pm[c][k];
              max_share = fmax(max_share, fabs(sh[c * nn + k] - want));
              if (pass == 1) {
                const double want_d = share_before[n][(4 + c) * nn + k] + Pm[c][k];
                max_share = fmax(max_share, fabs(sh[(4 + c) * nn + k] - want_d));
              }
            }
          }
          if (pass == 2) {
            // P_1 + P_2 = 6 times the mean before the stage, P_3 at the nodes
            double mq[3][8], dq[3][8], pq[3][8], dq_new[3][8];
            for (int c = 0; c < 3; ++c) {
              jacob_to_nodal[cdim - 1](&share_before[n][c * nn], mq[c]);
              jacob_to_nodal[cdim - 1](&share_before[n][(4 + c) * nn], dq[c]);
              jacob_to_nodal[cdim - 1](Pm[c], pq[c]);
              jacob_to_nodal[cdim - 1](&sh[(4 + c) * nn], dq_new[c]);
            }
            for (int q = 0; q < nn; ++q) {
              double dd = 0.0, qq = 0.0;
              for (int c = 0; c < 3; ++c) {
                double Q = 6.0 * mq[c][q] - 2.0 * pq[c][q];
                dd += dq[c][q] * dq[c][q];
                qq += Q * Q;
              }
              double phi = dd + 4.0 * qq > 0.0 ? dd / (dd + 4.0 * qq) : 1.0;
              min_phi = fmin(min_phi, phi);
              for (int c = 0; c < 3; ++c) {
                max_share = fmax(max_share, fabs(dq_new[c][q] - phi * dq[c][q]));
              }
            }
          }
        }
      }
    }
  }
  TEST_CHECK(max_node < 1.0e-14);
  TEST_MSG("stage at the nodes against P = proj fhat' and its work %.3e", max_node);
  TEST_CHECK(max_sum < 1.0e-14);
  TEST_MSG("total momentum the stage lost %.3e", max_sum);
  TEST_CHECK(max_share < 1.0e-14);
  TEST_MSG("accumulated share and D against the weighted stages %.3e", max_share);
  // the random stages of the test are far from linear in time
  TEST_CHECK(min_phi < 0.5);
  TEST_MSG("smallest scale of D at a node %.3e", min_phi);
  TEST_CHECK(max_gal < 1.0e-14);
  TEST_MSG("share of a stage that moves the mass at the velocity of the state %.3e", max_gal);
  TEST_CHECK(kept);
  TEST_MSG("the densities, the spectator or its share changed");
  share_data_release(&sd);
}

// The limit of D = P_2 - P_1 in the third stage (gkyl_dg_calc_fluid_em_coupling_stage_share), with
// the share linear in the right-hand side of the stages (Newtonian species at a fixed state): a
// third stage at the mean of the first two (a share linear in time, as of a force that ramps) keeps
// D, and one that repeats the first (Q = P_1 + P_2 - 2 P_3 = D) scales it by 1/5 at every node.
static void
test_stage_share_limit(void)
{
  for (int kind = 0; kind < 2; ++kind) {
    struct share_data sd = share_data_new(false);
    const int ns = sd.dat.num_species, nn = sd.dat.num_nodes;
    const double dt = 0.3, scale = kind == 0 ? 1.0 : 0.2;
    struct gkyl_array *rhs1[GKYL_MAX_SPECIES], *rhs2[GKYL_MAX_SPECIES], *d2[GKYL_MAX_SPECIES];
    for (int n = 0; n < ns; ++n) {
      rhs1[n] = gkyl_array_new(GKYL_DOUBLE, sd.rhs[n]->ncomp, sd.rhs[n]->size);
      rhs2[n] = gkyl_array_new(GKYL_DOUBLE, sd.rhs[n]->ncomp, sd.rhs[n]->size);
      d2[n] = gkyl_array_new(GKYL_DOUBLE, sd.share[n]->ncomp, sd.share[n]->size);
      multi_fill(sd.rhs[n], 40, n, 1.0);
      gkyl_array_copy(rhs1[n], sd.rhs[n]);
    }
    gkyl_dg_calc_fluid_em_coupling_stage_share(
      sd.up, dt, 1, (const struct gkyl_array *const *)sd.dat.fluid, sd.rhs, sd.share
    );
    for (int n = 0; n < ns; ++n) {
      multi_fill(sd.rhs[n], 41, n, 1.0);
      gkyl_array_copy(rhs2[n], sd.rhs[n]);
    }
    gkyl_dg_calc_fluid_em_coupling_stage_share(
      sd.up, dt, 2, (const struct gkyl_array *const *)sd.dat.fluid, sd.rhs, sd.share
    );
    for (int n = 0; n < ns; ++n) {
      gkyl_array_copy(d2[n], sd.share[n]);
      if (kind == 0) {
        gkyl_array_set(sd.rhs[n], 0.5, rhs1[n]);
        gkyl_array_accumulate(sd.rhs[n], 0.5, rhs2[n]);
      } else {
        gkyl_array_copy(sd.rhs[n], rhs1[n]);
      }
    }
    gkyl_dg_calc_fluid_em_coupling_stage_share(
      sd.up, dt, 3, (const struct gkyl_array *const *)sd.dat.fluid, sd.rhs, sd.share
    );
    double max_err = 0.0, max_d = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &sd.dat.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&sd.dat.local, iter.idx);
      for (int n = 0; n < ns; ++n) {
        const double *sh = gkyl_array_cfetch(sd.share[n], loc);
        const double *sh2 = gkyl_array_cfetch(d2[n], loc);
        for (int k = 4 * nn; k < 7 * nn; ++k) {
          max_err = fmax(max_err, fabs(sh[k] - scale * sh2[k]));
          max_d = fmax(max_d, fabs(sh2[k]));
        }
      }
    }
    TEST_CHECK(max_d > 1.0e-2 && max_err < 1.0e-14 * max_d);
    TEST_MSG(
      "third stage %s: D against %g of that of the second stage %.3e (D up to %.3e)",
      kind == 0 ? "linear in time" : "repeating the first", scale, max_err, max_d
    );
    for (int n = 0; n < ns; ++n) {
      gkyl_array_release(rhs1[n]);
      gkyl_array_release(rhs2[n]);
      gkyl_array_release(d2[n]);
    }
    share_data_release(&sd);
  }
}

// The limit of D = P_2 - P_1 in the third stage for three species
// (gkyl_dg_calc_fluid_em_coupling_stage_share): Newtonian species in 1x, pairs (0, 1) at both nodes
// and (1, 2) at the first only,
// the projector of the motions at densities off those of the stages, and stages with an independent
// force on each species. The share couples the three species at the first node and the first two at
// the second; each such set takes one factor, |D|^2/(|D|^2 + 4 |Q|^2) with the squares summed over
// the set, so that with no static partner the D of a set sums to zero after the limit as before it
// (the factors of the species alone differ, and their sum would not). With a static partner of the
// middle species the set takes one factor still.
static void
test_stage_share_limit_sets(void)
{
  const int ns = 3;
  struct multi_data dat = multi_data_new(1, ns, false);
  const int nn = dat.num_nodes;
  const long vol = dat.local_ext.volume;
  const double dt = 0.4, dt_proj = 0.5;
  const int nsh = GKYL_DG_CALC_FLUID_EM_COUPLING_NUM_SHARE;
  struct gkyl_array *coef[2], *fric = mkarr(GKYL_FLUID_COLL_STATIC_NUM_COEF * nn, vol);
  struct gkyl_array *force[GKYL_MAX_SPECIES], *proj[GKYL_MAX_SPECIES], *share[GKYL_MAX_SPECIES];
  struct gkyl_array *rhs[GKYL_MAX_SPECIES], *rhs_in[GKYL_MAX_SPECIES], *before[GKYL_MAX_SPECIES];
  for (int p = 0; p < 2; ++p) {
    coef[p] = mkarr(nn, vol);
    for (long loc = 0; loc < vol; ++loc) {
      double *c = gkyl_array_fetch(coef[p], loc);
      c[0] = 1.0;
      c[1] = p == 0 ? 1.0 : 0.0;
    }
  }
  gkyl_array_clear(fric, 0.0);
  for (long loc = 0; loc < vol; ++loc) {
    double *fr = gkyl_array_fetch(fric, loc);
    for (int q = 0; q < nn; ++q) {
      fr[FLUID_EM_COUPLING_COLL_NUM_STATIC * q] = 0.7;
    }
  }
  for (int n = 0; n < ns; ++n) {
    force[n] = mkarr(3 * nn, vol);
    gkyl_array_clear(force[n], 0.0);
    proj[n] = mkarr(ns * nn, vol);
    share[n] = mkarr(nsh * nn, vol);
    before[n] = mkarr(nsh * nn, vol);
    rhs[n] = mkarr(5 * nn, vol);
    rhs_in[n] = mkarr(5 * nn, vol);
  }
  static const double mass[GKYL_MAX_SPECIES] = {1.0, 1.0, 1.0};
  static const int pair[2][2] = {{0, 1}, {1, 2}};
  const struct gkyl_array *accels[GKYL_MAX_SPECIES], *forces[GKYL_MAX_SPECIES];
  const struct gkyl_array *frics[GKYL_MAX_SPECIES] = {0, fric, 0};
  for (int n = 0; n < ns; ++n) {
    accels[n] = dat.app_accel[n];
    forces[n] = force[n];
  }
  const struct gkyl_array *coefs[2] = {coef[0], coef[1]};

  double max_phi = 0.0, max_sum = 0.0, max_d = 0.0, spread = 0.0;
  bool sets_ok = true;
  for (int kind = 0; kind < 2; ++kind) {
    const bool has_static = kind == 1;
    struct gkyl_dg_calc_fluid_em_coupling_inp inp = {
      .conf_basis = &dat.basis,
      .conf_range = &dat.local,
      .num_species = ns,
      .qbym = dat.qbym,
      .has_energy = dat.has_energy,
      .app_accel = accels,
      .ext_em = dat.ext_em,
      .app_current = dat.app_current,
      .curl_current = dat.curl_current,
      .mass = mass,
      .num_pairs = 2,
      .pair = pair,
      .coef = coefs,
      .fric = has_static ? frics : NULL,
      .force = forces,
      .proj = proj,
      .epsilon0 = 1.0,
    };
    struct gkyl_dg_calc_fluid_em_coupling *up = gkyl_dg_calc_fluid_em_coupling_inew(&inp);
    // the projector of the motions at the nodes, at densities of the source step
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &dat.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&dat.local, iter.idx);
      double fq[3][4][2];
      for (int n = 0; n < ns; ++n) {
        for (int c = 0; c < 4; ++c) {
          share_nodal(1, dat.fluid[n], loc, c, fq[n][c]);
        }
      }
      double *pr_d[GKYL_MAX_SPECIES];
      for (int n = 0; n < ns; ++n) {
        pr_d[n] = gkyl_array_fetch(proj[n], loc);
      }
      for (int q = 0; q < nn; ++q) {
        double rho_src[GKYL_MAX_SPECIES], K[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {{0.0}};
        double fric_q[FLUID_EM_COUPLING_COLL_NUM_STATIC] = {0.7};
        const double *fric_n[GKYL_MAX_SPECIES] = {0, has_static ? fric_q : 0, 0};
        for (int n = 0; n < ns; ++n) {
          rho_src[n] = fq[n][0][q] * (1.0 + 0.3 * multi_value(60, n, loc, q));
        }
        K[0][1] = K[1][0] = 2.0;
        K[1][2] = K[2][1] = q == 0 ? 2.0 : 0.0;
        struct fluid_em_coupling_coll_motions mot;
        fluid_em_coupling_coll_motions_new(ns, rho_src, fric_n, K, &mot);
        double pr[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
        fluid_em_coupling_coll_proj(ns, dt_proj, rho_src, &mot, pr);
        for (int n = 0; n < ns; ++n) {
          for (int r = 0; r < ns; ++r) {
            pr_d[n][ns * q + r] = pr[n][r];
          }
        }
      }
    }
    // three stages, each with an independent force on each species
    for (int stage = 1; stage <= 3; ++stage) {
      for (int n = 0; n < ns; ++n) {
        multi_fill(rhs[n], 70 + stage, n, 1.0);
        gkyl_array_copy(rhs_in[n], rhs[n]);
        gkyl_array_copy(before[n], share[n]);
      }
      gkyl_dg_calc_fluid_em_coupling_stage_share(
        up, dt, stage, (const struct gkyl_array *const *)dat.fluid, rhs, share
      );
    }
    gkyl_range_iter_init(&iter, &dat.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&dat.local, iter.idx);
      // D and the mean (P_1 + P_2)/6 before the third stage, P_3, and D after it, at the nodes
      double d_old[3][3][2], mean[3][3][2], p3[3][3][2], d_new[3][3][2];
      for (int n = 0; n < ns; ++n) {
        for (int c = 0; c < 3; ++c) {
          double r0[2], r1[2];
          share_nodal(1, before[n], loc, 4 + c, d_old[n][c]);
          share_nodal(1, before[n], loc, c, mean[n][c]);
          share_nodal(1, share[n], loc, 4 + c, d_new[n][c]);
          share_nodal(1, rhs_in[n], loc, 1 + c, r0);
          share_nodal(1, rhs[n], loc, 1 + c, r1);
          for (int q = 0; q < nn; ++q) {
            p3[n][c][q] = r0[q] - r1[q];
          }
        }
      }
      const double *pr_d[GKYL_MAX_SPECIES];
      for (int n = 0; n < ns; ++n) {
        pr_d[n] = gkyl_array_cfetch(proj[n], loc);
      }
      for (int q = 0; q < nn; ++q) {
        // the sets: all three at the first node, (0, 1) and (2) at the second
        bool couples_12 = pr_d[1][ns * q + 2] != 0.0 || pr_d[2][ns * q + 1] != 0.0;
        bool couples_01 = pr_d[0][ns * q + 1] != 0.0 || pr_d[1][ns * q + 0] != 0.0;
        sets_ok = sets_ok && couples_01 && (couples_12 == (q == 0));
        const int set[2][3] = {{0, 0, 0}, {0, 0, 2}};
        double dd[3], qq[3];
        for (int n = 0; n < ns; ++n) {
          dd[n] = 0.0;
          qq[n] = 0.0;
          for (int c = 0; c < 3; ++c) {
            const double Q = 6.0 * mean[n][c][q] - 2.0 * p3[n][c][q];
            dd[n] += d_old[n][c][q] * d_old[n][c][q];
            qq[n] += Q * Q;
          }
        }
        for (int g = 0; g < ns; ++g) {
          double dd_set = 0.0, qq_set = 0.0, sum[3] = {0.0}, phi_min = 1.0, phi_max = 0.0;
          int num = 0;
          for (int n = 0; n < ns; ++n) {
            if (set[q][n] == g) {
              num += 1;
              dd_set += dd[n];
              qq_set += qq[n];
              const double phi_n = dd[n] + 4.0 * qq[n] > 0.0 ? dd[n] / (dd[n] + 4.0 * qq[n]) : 1.0;
              phi_min = fmin(phi_min, phi_n);
              phi_max = fmax(phi_max, phi_n);
            }
          }
          if (num == 0) {
            continue;
          }
          const double phi = dd_set + 4.0 * qq_set > 0.0 ? dd_set / (dd_set + 4.0 * qq_set) : 1.0;
          for (int n = 0; n < ns; ++n) {
            for (int c = 0; set[q][n] == g && c < 3; ++c) {
              max_phi = fmax(max_phi, fabs(d_new[n][c][q] - phi * d_old[n][c][q]));
              max_d = fmax(max_d, fabs(d_old[n][c][q]));
              sum[c] += d_new[n][c][q];
            }
          }
          if (num > 1) {
            spread = fmax(spread, phi_max - phi_min);
            for (int c = 0; !has_static && c < 3; ++c) {
              max_sum = fmax(max_sum, fabs(sum[c]));
            }
          }
        }
      }
    }
    gkyl_dg_calc_fluid_em_coupling_release(up);
  }
  TEST_CHECK(sets_ok);
  TEST_MSG("the projector does not couple the species as the pairs do");
  TEST_CHECK(max_phi < 1.0e-14 * max_d);
  TEST_MSG("D against one factor for each set %.3e (D up to %.3e)", max_phi, max_d);
  TEST_CHECK(max_sum < 1.0e-14 * max_d);
  TEST_MSG("sum of D over a set with no static partner after the limit %.3e", max_sum);
  TEST_CHECK(spread > 1.0e-2);
  TEST_MSG("largest spread of the factors of the species alone in a set %.3e", spread);

  for (int p = 0; p < 2; ++p) {
    gkyl_array_release(coef[p]);
  }
  gkyl_array_release(fric);
  for (int n = 0; n < ns; ++n) {
    gkyl_array_release(force[n]);
    gkyl_array_release(proj[n]);
    gkyl_array_release(share[n]);
    gkyl_array_release(before[n]);
    gkyl_array_release(rhs[n]);
    gkyl_array_release(rhs_in[n]);
  }
  multi_data_release(&dat);
}

// The share of a stage with the projector of the motions of the source step at other densities
// than those of the stage (gkyl_dg_calc_fluid_em_coupling_stage_share): three Newtonian species in
// 1x, pairs (0, 1) at both nodes and (1, 2) at the first only, the projector at densities off those
// of the stage by up to 15%:
//  - the force of a common acceleration of each group at the densities of the stage (the three
//    species at the first node, the first two at the second) has no share, though the projector
//    alone gives it one;
//  - with a static partner of the middle species (its group then has no common acceleration to
//    remove) the share is the projector of the force;
//  - with the projector at the densities of the stage the share of any force is the projector of
//    it (the common acceleration it removes is in the null space of the projector).
static void
test_stage_share_inertia(void)
{
  const int ns = 3;
  struct multi_data dat = multi_data_new(1, ns, false);
  const int nn = dat.num_nodes;
  const long vol = dat.local_ext.volume;
  const double dt = 0.4, dt_proj = 0.5;
  struct gkyl_array *coef[2], *fric[GKYL_MAX_SPECIES] = {0}, *force[GKYL_MAX_SPECIES];
  struct gkyl_array *proj[GKYL_MAX_SPECIES], *share[GKYL_MAX_SPECIES], *rhs[GKYL_MAX_SPECIES];
  struct gkyl_array *rhs_in[GKYL_MAX_SPECIES];
  for (int p = 0; p < 2; ++p) {
    coef[p] = mkarr(nn, vol);
    for (long loc = 0; loc < vol; ++loc) {
      double *c = gkyl_array_fetch(coef[p], loc);
      c[0] = 1.0;
      c[1] = p == 0 ? 1.0 : 0.0;
    }
  }
  fric[1] = mkarr(GKYL_FLUID_COLL_STATIC_NUM_COEF * nn, vol);
  gkyl_array_clear(fric[1], 0.0);
  for (long loc = 0; loc < vol; ++loc) {
    double *fr = gkyl_array_fetch(fric[1], loc);
    for (int q = 0; q < nn; ++q) {
      fr[FLUID_EM_COUPLING_COLL_NUM_STATIC * q] = 0.7;
    }
  }
  for (int n = 0; n < ns; ++n) {
    force[n] = mkarr(3 * nn, vol);
    gkyl_array_clear(force[n], 0.0);
    proj[n] = mkarr(ns * nn, vol);
    share[n] = mkarr(GKYL_DG_CALC_FLUID_EM_COUPLING_NUM_SHARE * nn, vol);
    rhs[n] = mkarr(5 * nn, vol);
    rhs_in[n] = mkarr(5 * nn, vol);
  }
  static const double mass[GKYL_MAX_SPECIES] = {1.0, 1.0, 1.0};
  static const int pair[2][2] = {{0, 1}, {1, 2}};
  const struct gkyl_array *accels[GKYL_MAX_SPECIES], *forces[GKYL_MAX_SPECIES];
  const struct gkyl_array *frics[GKYL_MAX_SPECIES] = {0, fric[1], 0};
  for (int n = 0; n < ns; ++n) {
    accels[n] = dat.app_accel[n];
    forces[n] = force[n];
  }
  const struct gkyl_array *coefs[2] = {coef[0], coef[1]};

  double max_common = 0.0, max_bare = 0.0, max_static = 0.0, max_same = 0.0;
  for (int kind = 0; kind < 3; ++kind) {
    // 0: a common acceleration, 1: with the static partner, 2: the projector at the densities of
    // the stage
    const bool has_static = kind == 1, is_same = kind == 2;
    struct gkyl_dg_calc_fluid_em_coupling_inp inp = {
      .conf_basis = &dat.basis,
      .conf_range = &dat.local,
      .num_species = ns,
      .qbym = dat.qbym,
      .has_energy = dat.has_energy,
      .app_accel = accels,
      .ext_em = dat.ext_em,
      .app_current = dat.app_current,
      .curl_current = dat.curl_current,
      .mass = mass,
      .num_pairs = 2,
      .pair = pair,
      .coef = coefs,
      .fric = has_static ? frics : NULL,
      .force = forces,
      .proj = proj,
      .epsilon0 = 1.0,
    };
    struct gkyl_dg_calc_fluid_em_coupling *up = gkyl_dg_calc_fluid_em_coupling_inew(&inp);
    // the projector of the motions at the nodes, at the densities of the source step, and the
    // right-hand sides of the stage
    double fq_all[64][3][4][2], fhat_all[64][3][3][2], pr_all[64][3][3 * 2];
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &dat.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&dat.local, iter.idx);
      double(*fq)[4][2] = fq_all[loc], (*fhat)[3][2] = fhat_all[loc];
      double rq[3][5][2];
      for (int n = 0; n < ns; ++n) {
        for (int c = 0; c < 4; ++c) {
          share_nodal(1, dat.fluid[n], loc, c, fq[n][c]);
        }
      }
      for (int q = 0; q < nn; ++q) {
        double rho_src[GKYL_MAX_SPECIES], K[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES] = {{0.0}};
        double fric_q[FLUID_EM_COUPLING_COLL_NUM_STATIC] = {0.7};
        const double *fric_n[GKYL_MAX_SPECIES] = {0, has_static ? fric_q : 0, 0};
        for (int n = 0; n < ns; ++n) {
          rho_src[n] = fq[n][0][q] * (is_same ? 1.0 : 1.0 + 0.3 * multi_value(60, n, loc, q));
        }
        K[0][1] = K[1][0] = 2.0;
        K[1][2] = K[2][1] = q == 0 ? 2.0 : 0.0;
        struct fluid_em_coupling_coll_motions mot;
        fluid_em_coupling_coll_motions_new(ns, rho_src, fric_n, K, &mot);
        double pr[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
        fluid_em_coupling_coll_proj(ns, dt_proj, rho_src, &mot, pr);
        for (int n = 0; n < ns; ++n) {
          for (int r = 0; r < ns; ++r) {
            pr_all[loc][n][ns * q + r] = pr[n][r];
          }
        }
        // the acceleration force of the stage: a common acceleration of each group at the
        // densities of the stage (any force of the third species at the second node), or any
        double acc[3];
        for (int c = 0; c < 3; ++c) {
          acc[c] = 0.8 * multi_value(61, c, loc, q);
        }
        for (int n = 0; n < ns; ++n) {
          rq[n][0][q] = 0.5 * multi_value(62, n, loc, q);
          for (int c = 0; c < 3; ++c) {
            const bool is_common = kind == 0 && (q == 0 || n < 2);
            fhat[n][c][q] = is_common ? fq[n][0][q] * acc[c] : 0.6 * multi_value(63 + c, n, loc, q);
            rq[n][1 + c][q] = fq[n][1 + c][q] / fq[n][0][q] * rq[n][0][q] + fhat[n][c][q];
          }
          rq[n][4][q] = 0.3 * multi_value(66, n, loc, q);
        }
      }
      for (int n = 0; n < ns; ++n) {
        double *pr_d = gkyl_array_fetch(proj[n], loc);
        for (int k = 0; k < ns * nn; ++k) {
          pr_d[k] = pr_all[loc][n][k];
        }
        double *rh = gkyl_array_fetch(rhs[n], loc);
        for (int c = 0; c < 5; ++c) {
          jacob_to_modal[0](rq[n][c], &rh[c * nn]);
        }
      }
    }
    for (int n = 0; n < ns; ++n) {
      gkyl_array_copy(rhs_in[n], rhs[n]);
    }
    gkyl_dg_calc_fluid_em_coupling_stage_share(
      up, dt, 1, (const struct gkyl_array *const *)dat.fluid, rhs, share
    );
    gkyl_range_iter_init(&iter, &dat.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&dat.local, iter.idx);
      double rq[3][3][2], rq1[3][3][2];
      for (int n = 0; n < ns; ++n) {
        for (int c = 0; c < 3; ++c) {
          share_nodal(1, rhs_in[n], loc, 1 + c, rq[n][c]);
          share_nodal(1, rhs[n], loc, 1 + c, rq1[n][c]);
        }
      }
      for (int q = 0; q < nn; ++q) {
        for (int n = 0; n < ns; ++n) {
          for (int c = 0; c < 3; ++c) {
            // the share the stage took, and the projector of the force of the stage
            const double P = rq[n][c][q] - rq1[n][c][q];
            double P_bare = 0.0;
            for (int r = 0; r < ns; ++r) {
              P_bare += pr_all[loc][n][ns * q + r] * fhat_all[loc][r][c][q];
            }
            if (kind == 0) {
              max_common = fmax(max_common, fabs(P));
            } else if (kind == 1) {
              max_static = fmax(max_static, fabs(P - P_bare));
            } else {
              max_same = fmax(max_same, fabs(P - P_bare));
            }
          }
        }
        if (kind == 0) {
          // the projector alone shares the common acceleration of the first two species
          double bare = 0.0;
          for (int r = 0; r < ns; ++r) {
            bare += pr_all[loc][0][ns * q + r] * fhat_all[loc][r][0][q];
          }
          max_bare = fmax(max_bare, fabs(bare) / (fabs(fhat_all[loc][0][0][q]) + 1.0e-3));
        }
      }
    }
    gkyl_dg_calc_fluid_em_coupling_release(up);
  }
  TEST_CHECK(max_common < 1.0e-14);
  TEST_MSG("share of a common acceleration at the densities of the stage %.3e", max_common);
  TEST_CHECK(max_bare > 1.0e-2);
  TEST_MSG("largest relative share of the projector alone %.3e", max_bare);
  TEST_CHECK(max_static < 1.0e-14);
  TEST_MSG("share with a static partner against the projector of the force %.3e", max_static);
  TEST_CHECK(max_same < 1.0e-14);
  TEST_MSG("share with the projector of the stage against that of the force %.3e", max_same);

  for (int p = 0; p < 2; ++p) {
    gkyl_array_release(coef[p]);
  }
  gkyl_array_release(fric[1]);
  for (int n = 0; n < ns; ++n) {
    gkyl_array_release(force[n]);
    gkyl_array_release(proj[n]);
    gkyl_array_release(share[n]);
    gkyl_array_release(rhs[n]);
    gkyl_array_release(rhs_in[n]);
  }
  multi_data_release(&dat);
}

// The force of the transport step (gkyl_dg_calc_fluid_em_coupling_transport_force): of Newtonian
// species (2x) at the nodes (M_new - u_old rho_new)/dt plus the share, which a step that moves the
// mass at the old velocity reduces to the share; of special relativistic species (1x, a mapped
// grid) the share alone for a step to states of the same four-velocity (any density and Theta),
// and S_new - S_old (to the square of the change) for a small kick of the momenta at fixed D and
// entropy.
static void
test_transport_force(void)
{
  double max_newt = 0.0, max_gal = 0.0, max_sr_same = 0.0, max_sr_kick = 0.0;
  const double dt = 0.25;
  for (int is_sr = 0; is_sr < 2; ++is_sr) {
    struct share_data sd = share_data_new(is_sr);
    const int cdim = sd.dat.cdim, ns = sd.dat.num_species, nn = sd.dat.num_nodes;
    const long vol = sd.dat.local_ext.volume;
    struct gkyl_array *fl_new[GKYL_MAX_SPECIES], *frc[GKYL_MAX_SPECIES];
    for (int n = 0; n < ns; ++n) {
      fl_new[n] = mkarr(5 * nn, vol);
      frc[n] = mkarr(3 * nn, vol);
      multi_fill(sd.share[n], 40, n, 0.3);
    }
    for (int kind = 0; kind < 2; ++kind) {
      // Newtonian: 0 any new state, 1 the old velocity; relativistic: 0 the old four-velocity,
      // 1 a small kick of the momenta along the isentrope
      for (int n = 0; n < ns; ++n) {
        gkyl_array_copy(fl_new[n], sd.dat.fluid[n]);
        for (long loc = 0; loc < vol; ++loc) {
          double *fn = gkyl_array_fetch(fl_new[n], loc);
          double oq[5][8], nq[5][8];
          for (int c = 0; c < 5; ++c) {
            share_nodal(cdim, sd.dat.fluid[n], loc, c, oq[c]);
            share_nodal(cdim, sd.dat.fluid[n], loc, c, nq[c]);
          }
          const double *jac = gkyl_array_cfetch(sd.jacob, loc);
          for (int q = 0; q < nn; ++q) {
            if (!is_sr) {
              nq[0][q] *= 1.0 + 0.2 * multi_value(41, n, loc, q);
              for (int c = 0; c < 3; ++c) {
                nq[1 + c][q] = kind == 1 ? oq[1 + c][q] / oq[0][q] * nq[0][q] :
                                           nq[1 + c][q] + 0.3 * multi_value(42 + c, n, loc, q);
              }
              continue;
            }
            double rho, theta, u[3], st[5];
            share_sr_prim(n, loc, q, &rho, &theta, u);
            if (kind == 0) {
              sr_euler_cons_vars(
                &sd.eos, rho * (1.0 + 0.3 * multi_value(45, n, loc, q)),
                theta * (1.0 + 0.3 * multi_value(46, n, loc, q)), u, st
              );
            } else {
              // the kick dS at fixed D and entropy: tau by v . dS to first order
              double old[5], dS[3], vdS = 0.0;
              sr_euler_cons_vars(&sd.eos, rho, theta, u, old);
              struct sr_euler_prim prim;
              sr_euler_prim_vars(&sd.eos, old, &prim);
              for (int c = 0; c < 5; ++c) {
                st[c] = old[c];
              }
              for (int c = 0; c < 3; ++c) {
                dS[c] = 1.0e-6 * multi_value(47 + c, n, loc, q);
                st[1 + c] += dS[c];
                vdS += prim.u[c] / prim.w * dS[c];
              }
              st[4] += vdS;
            }
            for (int c = 0; c < 5; ++c) {
              nq[c][q] = jac[q] * st[c];
            }
          }
          for (int c = 0; c < 5; ++c) {
            jacob_to_modal[cdim - 1](nq[c], &fn[c * nn]);
          }
        }
      }
      gkyl_dg_calc_fluid_em_coupling_transport_force(
        sd.up, dt, (const struct gkyl_array *const *)sd.dat.fluid,
        (const struct gkyl_array *const *)fl_new, (const struct gkyl_array *const *)sd.share, frc
      );
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &sd.dat.local);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&sd.dat.local, iter.idx);
        for (int n = 0; n < ns; ++n) {
          double oq[4][8], nq[4][8], Fq[3][8], shq[3][8];
          for (int c = 0; c < 4; ++c) {
            share_nodal(cdim, sd.dat.fluid[n], loc, c, oq[c]);
            share_nodal(cdim, fl_new[n], loc, c, nq[c]);
            if (c < 3) {
              share_nodal(cdim, frc[n], loc, c, Fq[c]);
              share_nodal(cdim, sd.share[n], loc, c, shq[c]);
            }
          }
          for (int c = 0; c < 3; ++c) {
            for (int q = 0; q < nn; ++q) {
              const double F = Fq[c][q] - shq[c][q];
              if (!is_sr) {
                const double want = (nq[1 + c][q] - oq[1 + c][q] / oq[0][q] * nq[0][q]) / dt;
                max_newt = fmax(max_newt, fabs(F - want));
                if (kind == 1) {
                  max_gal = fmax(max_gal, fabs(F));
                }
              } else if (kind == 0) {
                max_sr_same = fmax(max_sr_same, fabs(F) / (fabs(nq[1 + c][q]) + 1.0));
              } else {
                const double dS = (nq[1 + c][q] - oq[1 + c][q]) / dt;
                max_sr_kick = fmax(max_sr_kick, fabs(F - dS) / 1.0e-6);
              }
            }
          }
        }
      }
    }
    for (int n = 0; n < ns; ++n) {
      gkyl_array_release(fl_new[n]);
      gkyl_array_release(frc[n]);
    }
    share_data_release(&sd);
  }
  TEST_CHECK(max_newt < 1.0e-13);
  TEST_MSG("Newtonian force against (M_new - u_old rho_new)/dt plus the share %.3e", max_newt);
  TEST_CHECK(max_gal < 1.0e-13);
  TEST_MSG("Newtonian step that moves the mass at the old velocity %.3e", max_gal);
  TEST_CHECK(max_sr_same < 1.0e-12);
  TEST_MSG("relativistic step to the old four-velocity %.3e", max_sr_same);
  TEST_CHECK(max_sr_kick < 1.0e-4);
  TEST_MSG("relativistic isentropic kick against dS/dt, relative to the kick %.3e", max_sr_kick);
}

// The share of a stage of special relativistic species (gkyl_dg_calc_fluid_em_coupling_stage_share,
// two Synge gases in 1x on a mapped grid, a colliding pair): a stage to states of the same
// four-velocity takes no share; one that kicks the momenta by dt R_S at fixed D and entropy takes
// P = proj R_S' (to the size of the kick), R_S' = R_S less the force I_s a of the common
// acceleration a = sum R_S/sum I of the pair at the inertias I = D h W of the stage, with the work
// P . v of the state of the stage, and the momenta lose nothing in total.
static void
test_stage_share_sr(void)
{
  struct share_data sd = share_data_new(true);
  const int cdim = sd.dat.cdim, ns = sd.dat.num_species, nn = sd.dat.num_nodes;
  const double dt = 0.2;
  double max_same = 0.0, max_kick = 0.0, max_work = 0.0, max_sum = 0.0;
  for (int kind = 0; kind < 2; ++kind) {
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &sd.dat.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&sd.dat.local, iter.idx);
      const double *jac = gkyl_array_cfetch(sd.jacob, loc);
      for (int n = 0; n < ns; ++n) {
        double rq[5][2];
        for (int q = 0; q < nn; ++q) {
          double rho, theta, u[3], old[5], st[5];
          share_sr_prim(n, loc, q, &rho, &theta, u);
          sr_euler_cons_vars(&sd.eos, rho, theta, u, old);
          if (kind == 0) {
            sr_euler_cons_vars(
              &sd.eos, rho * (1.0 + 0.3 * multi_value(50, n, loc, q)),
              theta * (1.0 + 0.3 * multi_value(51, n, loc, q)), u, st
            );
          } else {
            struct sr_euler_prim prim;
            sr_euler_prim_vars(&sd.eos, old, &prim);
            double vdS = 0.0;
            for (int c = 0; c < 5; ++c) {
              st[c] = old[c];
            }
            for (int c = 0; c < 3; ++c) {
              const double dS = 1.0e-6 * multi_value(52 + c, n, loc, q);
              st[1 + c] += dS;
              vdS += prim.u[c] / prim.w * dS;
            }
            st[4] += vdS;
          }
          for (int c = 0; c < 5; ++c) {
            rq[c][q] = jac[q] * (st[c] - old[c]) / dt;
          }
        }
        double *rh = gkyl_array_fetch(sd.rhs[n], loc);
        for (int c = 0; c < 5; ++c) {
          jacob_to_modal[0](rq[c], &rh[c * nn]);
        }
      }
    }
    for (int n = 0; n < ns; ++n) {
      gkyl_array_copy(sd.rhs_in[n], sd.rhs[n]);
    }
    gkyl_dg_calc_fluid_em_coupling_stage_share(
      sd.up, dt, 1, (const struct gkyl_array *const *)sd.dat.fluid, sd.rhs, sd.share
    );
    gkyl_range_iter_init(&iter, &sd.dat.local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&sd.dat.local, iter.idx);
      const double *proj_d[GKYL_MAX_SPECIES];
      double fq[2][5][2], rq[2][5][2], rq1[2][5][2];
      for (int n = 0; n < ns; ++n) {
        proj_d[n] = gkyl_array_cfetch(sd.proj[n], loc);
        for (int c = 0; c < 5; ++c) {
          share_nodal(cdim, sd.dat.fluid[n], loc, c, fq[n][c]);
          share_nodal(cdim, sd.rhs_in[n], loc, c, rq[n][c]);
          share_nodal(cdim, sd.rhs[n], loc, c, rq1[n][c]);
        }
      }
      const double *jac = gkyl_array_cfetch(sd.jacob, loc);
      for (int q = 0; q < nn; ++q) {
        // R_S less the force of the common acceleration of the pair
        double inertia[2], fcor[2][3];
        for (int r = 0; r < ns; ++r) {
          double st_r[5];
          for (int c = 0; c < 5; ++c) {
            st_r[c] = fq[r][c][q] / jac[q];
          }
          struct sr_euler_prim prim_r;
          sr_euler_prim_vars(&sd.eos, st_r, &prim_r);
          inertia[r] = st_r[0] * prim_r.h * prim_r.w;
        }
        for (int c = 0; c < 3; ++c) {
          const double a = (rq[0][1 + c][q] + rq[1][1 + c][q]) / (inertia[0] + inertia[1]);
          for (int r = 0; r < ns; ++r) {
            fcor[r][c] = rq[r][1 + c][q] - inertia[r] * a;
          }
        }
        double dsum[3] = {0.0};
        for (int n = 0; n < ns; ++n) {
          double st[5], dP[3], work = 0.0;
          for (int c = 0; c < 5; ++c) {
            st[c] = fq[n][c][q] / jac[q];
          }
          struct sr_euler_prim prim;
          sr_euler_prim_vars(&sd.eos, st, &prim);
          for (int c = 0; c < 3; ++c) {
            double P = 0.0;
            for (int r = 0; r < ns; ++r) {
              P += proj_d[n][ns * q + r] * fcor[r][c];
            }
            dP[c] = rq[n][1 + c][q] - rq1[n][1 + c][q];
            work += dP[c] * prim.u[c] / prim.w;
            dsum[c] += dP[c];
            if (kind == 0) {
              max_same = fmax(max_same, fabs(dP[c]) / (fabs(fq[n][1 + c][q]) / dt + 1.0));
            } else {
              max_kick = fmax(max_kick, fabs(dP[c] - P) * dt / 1.0e-6);
            }
          }
          max_work = fmax(max_work, fabs(rq[n][4][q] - rq1[n][4][q] - work));
          max_work = fmax(max_work, fabs(rq[n][0][q] - rq1[n][0][q]));
        }
        for (int c = 0; c < 3; ++c) {
          max_sum = fmax(max_sum, fabs(dsum[c]));
        }
      }
    }
  }
  TEST_CHECK(max_same < 1.0e-12);
  TEST_MSG("share of a stage to the same four-velocity %.3e", max_same);
  TEST_CHECK(max_kick < 1.0e-4);
  TEST_MSG("share of an isentropic kick against proj R_S, relative to the kick %.3e", max_kick);
  TEST_CHECK(max_work < 1.0e-13);
  TEST_MSG("energy of the share against P . v, or D changed %.3e", max_work);
  TEST_CHECK(max_sum < 1.0e-13);
  TEST_MSG("total momentum the stage lost %.3e", max_sum);
  share_data_release(&sd);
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

// Smallest eigenvalue of a symmetric tensor (11, 12, 13, 22, 23, 33).
static double
blend_test_min_eig(const double *p)
{
  double q = (p[0] + p[3] + p[5]) / 3.0, off = p[1] * p[1] + p[2] * p[2] + p[4] * p[4];
  double p2 =
    (p[0] - q) * (p[0] - q) + (p[3] - q) * (p[3] - q) + (p[5] - q) * (p[5] - q) + 2.0 * off;
  if (!(p2 > 0.0)) {
    return q;
  }
  double pp = sqrt(p2 / 6.0);
  double b[6];
  for (int k = 0; k < 6; ++k) {
    b[k] = (p[k] - (k == 0 || k == 3 || k == 5 ? q : 0.0)) / pp;
  }
  double det = b[0] * (b[3] * b[5] - b[4] * b[4]) - b[1] * (b[1] * b[5] - b[4] * b[2]) +
               b[2] * (b[1] * b[4] - b[3] * b[2]);
  double r = fmax(-1.0, fmin(1.0, 0.5 * det));
  return q + 2.0 * pp * cos(acos(r) / 3.0 + 2.0 * M_PI / 3.0);
}

// A random positive definite pressure tensor (11, 12, 13, 22, 23, 33), L L^T + floor I.
static void
blend_test_pressure(unsigned *seed, double floor, double *p)
{
  double L[3][3] = {{0.0}};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j <= i; ++j) {
      L[i][j] = i == j ? 0.5 + 0.5 * fabs(node_rand(seed)) : 0.6 * node_rand(seed);
    }
  }
  const int ij[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  for (int k = 0; k < 6; ++k) {
    double v = 0.0;
    for (int m = 0; m < 3; ++m) {
      v += L[ij[k][0]][m] * L[ij[k][1]][m];
    }
    p[k] = v + (ij[k][0] == ij[k][1] ? floor : 0.0);
  }
}

// The blend of the output (fluid_em_coupling_blend_{1,2,3}x_ser_p1) of an Euler, an isothermal
// Euler and a ten-moment species with the field, on a uniform and on a mapped grid, at w = 0, 1/2,
// 1 and random weights in [0, 1]: at every node the density, the momenta and E are the linear
// blends; the internal energy of the Euler species and the pressure tensor of the ten-moment one
// are the linear blends of those of the two states (so the smallest eigenvalue of the pressure
// tensor is at least the blend of the smallest eigenvalues); B and the potentials are unchanged;
// w = 0 and 1 return the two states.
static void
test_blend_kernel(int cdim)
{
  const fluid_em_coupling_blend_t blends[3] = {
    fluid_em_coupling_blend_1x_ser_p1, fluid_em_coupling_blend_2x_ser_p1,
    fluid_em_coupling_blend_3x_ser_p1
  };
  const int ij[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  int nn = 1 << cdim, ns = 3, ncomp[GKYL_MAX_SPECIES] = {5, 4, 10};
  bool has_energy[GKYL_MAX_SPECIES] = {true, false, false}, is_sr[GKYL_MAX_SPECIES] = {false};
  struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES];
  memset(sr_eos, 0, sizeof(sr_eos));
  unsigned seed = 331u + cdim;
  double err_lin = 0.0, err_e = 0.0, err_p = 0.0, err_end = 0.0, err_eig = 0.0;
  bool fixed = true;
  for (int it = 0; it < 400; ++it) {
    const bool mapped = it % 2 == 1;
    const int kind = (it / 2) % 4;
    const double w = kind == 0 ? 0.0 :
                     kind == 1 ? 1.0 :
                     kind == 2 ? 0.5 :
                                 0.5 + 0.5 * node_rand(&seed);
    double jac[8], qo[3][10][8], qn[3][10][8], eo[8], en[8], po[6][8], pn[6][8];
    double lo[8], ln[8];
    for (int n = 0; n < nn; ++n) {
      jac[n] = mapped ? 1.0 + 0.4 * node_rand(&seed) : 1.0;
      for (int s = 0; s < ns; ++s) {
        // the source step keeps the density
        double rho = 1.0 + 0.3 * node_rand(&seed), m2o = 0.0, m2n = 0.0;
        qo[s][0][n] = qn[s][0][n] = rho;
        for (int c = 0; c < 3; ++c) {
          qo[s][1 + c][n] = 0.5 * node_rand(&seed);
          qn[s][1 + c][n] = 0.5 * node_rand(&seed);
          m2o += qo[s][1 + c][n] * qo[s][1 + c][n];
          m2n += qn[s][1 + c][n] * qn[s][1 + c][n];
        }
        if (s == 0) {
          eo[n] = 1.0 + 0.5 * node_rand(&seed);
          en[n] = 1.0 + 0.5 * node_rand(&seed);
          qo[s][4][n] = eo[n] + 0.5 * m2o / rho;
          qn[s][4][n] = en[n] + 0.5 * m2n / rho;
        } else if (s == 2) {
          double pa[6], pb[6];
          blend_test_pressure(&seed, 0.05, pa);
          blend_test_pressure(&seed, 0.05, pb);
          lo[n] = blend_test_min_eig(pa);
          ln[n] = blend_test_min_eig(pb);
          for (int k = 0; k < 6; ++k) {
            po[k][n] = pa[k];
            pn[k][n] = pb[k];
            qo[s][4 + k][n] = pa[k] + qo[s][1 + ij[k][0]][n] * qo[s][1 + ij[k][1]][n] / rho;
            qn[s][4 + k][n] = pb[k] + qn[s][1 + ij[k][0]][n] * qn[s][1 + ij[k][1]][n] / rho;
          }
        }
      }
    }
    double fo[3][10 * 8], fb[3][10 * 8], fn[3][10 * 8], emo[8 * 8], emb[8 * 8], emn[8 * 8];
    for (int s = 0; s < ns; ++s) {
      for (int c = 0; c < ncomp[s]; ++c) {
        step_test_modal(cdim, qo[s][c], mapped ? jac : NULL, &fo[s][c * nn]);
        step_test_modal(cdim, qn[s][c], mapped ? jac : NULL, &fn[s][c * nn]);
      }
      memcpy(fb[s], fn[s], sizeof(double[10 * 8]));
    }
    for (int k = 0; k < 8 * nn; ++k) {
      emo[k] = node_rand(&seed);
      emn[k] = emb[k] = node_rand(&seed);
    }
    const double *fo_p[GKYL_MAX_SPECIES] = {fo[0], fo[1], fo[2]};
    double *fb_p[GKYL_MAX_SPECIES] = {fb[0], fb[1], fb[2]};
    blends[cdim - 1](
      ns, ncomp, has_energy, is_sr, sr_eos, mapped ? jac : NULL, w, fo_p, fb_p, emo, emb
    );
    for (int s = 0; s < ns; ++s) {
      double qb[10][8];
      for (int c = 0; c < ncomp[s]; ++c) {
        step_test_nodal(cdim, &fb[s][c * nn], mapped ? jac : NULL, qb[c]);
      }
      for (int k = 0; kind < 2 && k < ncomp[s] * nn; ++k) {
        const double *ref = kind == 0 ? fo[s] : fn[s];
        err_end = fmax(err_end, fabs(fb[s][k] - ref[k]) / (1.0 + fabs(ref[k])));
      }
      for (int n = 0; n < nn; ++n) {
        for (int c = 0; c < 4; ++c) {
          double lin = (1.0 - w) * qo[s][c][n] + w * qn[s][c][n];
          err_lin = fmax(err_lin, fabs(qb[c][n] - lin));
        }
        double m2 = 0.0;
        for (int c = 0; c < 3; ++c) {
          m2 += qb[1 + c][n] * qb[1 + c][n];
        }
        if (s == 0) {
          double e_lin = (1.0 - w) * eo[n] + w * en[n];
          err_e = fmax(err_e, fabs(qb[4][n] - 0.5 * m2 / qb[0][n] - e_lin) / e_lin);
        } else if (s == 2) {
          double pb[6], tr = 0.0;
          for (int k = 0; k < 6; ++k) {
            pb[k] = qb[4 + k][n] - qb[1 + ij[k][0]][n] * qb[1 + ij[k][1]][n] / qb[0][n];
            tr += ij[k][0] == ij[k][1] ? pb[k] : 0.0;
          }
          for (int k = 0; k < 6; ++k) {
            err_p = fmax(err_p, fabs(pb[k] - ((1.0 - w) * po[k][n] + w * pn[k][n])) / tr);
          }
          double bound = (1.0 - w) * lo[n] + w * ln[n];
          err_eig = fmax(err_eig, (bound - blend_test_min_eig(pb)) / bound);
        }
      }
    }
    double Eb[8], Eo[8], En[8];
    for (int c = 0; c < 3; ++c) {
      jacob_to_nodal[cdim - 1](&emb[c * nn], Eb);
      jacob_to_nodal[cdim - 1](&emo[c * nn], Eo);
      jacob_to_nodal[cdim - 1](&emn[c * nn], En);
      for (int n = 0; n < nn; ++n) {
        err_lin = fmax(err_lin, fabs(Eb[n] - ((1.0 - w) * Eo[n] + w * En[n])));
      }
    }
    for (int k = 3 * nn; k < 8 * nn; ++k) {
      fixed = fixed && emb[k] == emn[k];
    }
  }
  TEST_CHECK(err_lin < 1.0e-14);
  TEST_MSG("%dx: density, momenta or E off the linear blend by %.3e", cdim, err_lin);
  TEST_CHECK(err_e < 1.0e-13);
  TEST_MSG("%dx: internal energy off the linear blend by %.3e", cdim, err_e);
  TEST_CHECK(err_p < 1.0e-13);
  TEST_MSG("%dx: pressure tensor off the linear blend by %.3e", cdim, err_p);
  TEST_CHECK(err_eig < 1.0e-12);
  TEST_MSG("%dx: smallest eigenvalue of the pressure tensor below the blend by %.3e", cdim, err_eig);
  TEST_CHECK(err_end < 1.0e-15);
  TEST_MSG("%dx: w = 0 or 1 off the state by %.3e", cdim, err_end);
  TEST_CHECK(fixed);
  TEST_MSG("%dx: B or the potentials changed", cdim);
}

static void
test_blend_kernel_1x(void)
{
  test_blend_kernel(1);
}

static void
test_blend_kernel_2x(void)
{
  test_blend_kernel(2);
}

static void
test_blend_kernel_3x(void)
{
  test_blend_kernel(3);
}

// The blend of the output of a ten-moment species, as the app takes it at a point (one cell of
// equal node values): the pressure-tensor source of a step (gkyl_ten_moment_frame_pressure_source:
// a rotation about B and a relaxation at k0, with the momentum of a force), the relaxation of the
// blend over half the step (gkyl_ten_moment_frame_pressure_blend) and the blend kernel at w = 1/2.
// The smallest eigenvalue of the blended pressure tensor is at least that of the tensor before the
// step, for any rotation and relaxation, stiff ones too (the blend is (1 - sqrt(fac)) pbar I +
// sqrt(fac) (p + R p R^T)/2 in the frame of the blended momentum). The review's case (diag(4, 1, 1)
// turned by B_z = 2 over h = 1 without relaxation) blends to diag(2.5, 2.5, 1).
static void
test_blend_ten_moment(void)
{
  const int ij[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  int ncomp[GKYL_MAX_SPECIES] = {10};
  bool has_energy[GKYL_MAX_SPECIES] = {false}, is_sr[GKYL_MAX_SPECIES] = {false};
  struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES];
  memset(sr_eos, 0, sizeof(sr_eos));
  unsigned seed = 977u;
  double err_case = 0.0, err_eig = 0.0;
  for (int it = 0; it < 4001; ++it) {
    const bool is_case = it == 0;
    double rho = is_case ? 1.0 : 1.0 + 0.5 * node_rand(&seed), qbym = 1.0, B[3], mo[3], mn[3];
    double p[6], k0 = 0.0, dt = 1.0;
    if (is_case) {
      const double pc[6] = {4.0, 0.0, 0.0, 1.0, 0.0, 1.0};
      memcpy(p, pc, sizeof(p));
      B[0] = B[1] = 0.0;
      B[2] = 2.0;
      mo[0] = mo[1] = mo[2] = mn[0] = mn[1] = mn[2] = 0.0;
    } else {
      blend_test_pressure(&seed, 1.0e-3, p);
      for (int c = 0; c < 3; ++c) {
        B[c] = 3.0 * node_rand(&seed);
        mo[c] = rho * node_rand(&seed);
        mn[c] = mo[c] + 2.0 * rho * node_rand(&seed);
      }
      // none, slow, stiff and underflowing relaxations
      const int kk = it % 4;
      k0 = kk == 0 ? 0.0 : kk == 1 ? 0.1 : kk == 2 ? 30.0 : 1.0e4;
      dt = 0.1 + 2.0 * fabs(node_rand(&seed));
    }
    double lmin = blend_test_min_eig(p), Po[6], Pn[6];
    for (int k = 0; k < 6; ++k) {
      Po[k] = p[k] + mo[ij[k][0]] * mo[ij[k][1]] / rho;
      Pn[k] = Po[k];
    }
    gkyl_ten_moment_frame_pressure_source(qbym, B, k0, dt, rho, mo, mn, Pn);
    double p_turned[6];
    for (int k = 0; k < 6; ++k) {
      p_turned[k] = Pn[k] - mn[ij[k][0]] * mn[ij[k][1]] / rho;
    }
    gkyl_ten_moment_frame_pressure_blend(k0, dt, 0.5, rho, mo, Po, mn, Pn);
    // one cell of equal node values (1x: the constant expansion sqrt(2) times the value)
    double fo[20] = {0.0}, fb[20] = {0.0};
    const double qo[10] = {rho, mo[0], mo[1], mo[2], Po[0], Po[1], Po[2], Po[3], Po[4], Po[5]};
    const double qn[10] = {rho, mn[0], mn[1], mn[2], Pn[0], Pn[1], Pn[2], Pn[3], Pn[4], Pn[5]};
    for (int c = 0; c < 10; ++c) {
      fo[2 * c] = sqrt(2.0) * qo[c];
      fb[2 * c] = sqrt(2.0) * qn[c];
    }
    const double *fo_p[GKYL_MAX_SPECIES] = {fo};
    double *fb_p[GKYL_MAX_SPECIES] = {fb};
    fluid_em_coupling_blend_1x_ser_p1(
      1, ncomp, has_energy, is_sr, sr_eos, NULL, 0.5, fo_p, fb_p, NULL, NULL
    );
    double pb[6], mb[3];
    for (int c = 0; c < 3; ++c) {
      mb[c] = fb[2 * (1 + c)] / sqrt(2.0);
    }
    for (int k = 0; k < 6; ++k) {
      pb[k] = fb[2 * (4 + k)] / sqrt(2.0) - mb[ij[k][0]] * mb[ij[k][1]] / (fb[0] / sqrt(2.0));
    }
    if (is_case) {
      const double ref[6] = {2.5, 0.0, 0.0, 2.5, 0.0, 1.0};
      for (int k = 0; k < 6; ++k) {
        err_case = fmax(err_case, fabs(pb[k] - ref[k]));
      }
      TEST_CHECK(fabs(p_turned[0] - 1.0) < 1.0e-12 && fabs(p_turned[3] - 4.0) < 1.0e-12);
      TEST_MSG("the turn of the review's case: (%.15g, %.15g)", p_turned[0], p_turned[3]);
    }
    err_eig = fmax(err_eig, (lmin - blend_test_min_eig(pb)) / lmin);
  }
  TEST_CHECK(err_case < 1.0e-14);
  TEST_MSG("the review's case blends off diag(2.5, 2.5, 1) by %.3e", err_case);
  TEST_CHECK(err_eig < 1.0e-10);
  TEST_MSG("smallest eigenvalue of the blend below that before the step by %.3e", err_eig);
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
  {"step_kernel_1x", test_step_kernel_1x},
  {"step_kernel_2x", test_step_kernel_2x},
  {"step_kernel_3x", test_step_kernel_3x},
  {"step_updater", test_step_updater},
  {"stage_share", test_stage_share},
  {"stage_share_sr", test_stage_share_sr},
  {"stage_share_inertia", test_stage_share_inertia},
  {"stage_share_limit", test_stage_share_limit},
  {"stage_share_limit_sets", test_stage_share_limit_sets},
  {"transport_force", test_transport_force},
  {"blend_kernel_1x", test_blend_kernel_1x},
  {"blend_kernel_2x", test_blend_kernel_2x},
  {"blend_kernel_3x", test_blend_kernel_3x},
  {"blend_ten_moment", test_blend_ten_moment},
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
