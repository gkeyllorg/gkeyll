// Tests of the collisions of a species with static species (gkyl_fluid_coll_static: a friction
// and a relaxation of the internal energy from the exchange coefficients of the Greene closure
// with each static species), on random node values in 1x, 2x and 3x, with three static species:
//   * the coefficients [nu, V, lam, C, W_0, u_c, spread] against their sums over the static
//     species, and the heating about the centre of the static flows,
//     W_0 |u - u_c|^2 + spread, against sum_n W_n |u - u_n|^2, to round-off;
//   * the explicit source: at every node the momentum and energy sources are the sums over the
//     static species of the Greene exchange R_n = K_n (u_n - u),
//     Q_n = u . R_n + K_n [3 (T_n - T) + m_n |u_n - u|^2] / (m + m_n); the rate of the step bound
//     gains the largest of nu and lam over the nodes of the cell; a right-hand side that carries
//     the position-map Jacobian gains the Jacobian times the source;
//   * the gains per unit time from each static species at the state of the species: the cell
//     averages of the Jacobian times R_n and Q_n, which sum over the static species to the cell
//     averages of the explicit source;
//   * the source solve with these collisions (gkyl_dg_calc_fluid_em_coupling, two charged
//     species and the electric field, nu dt from 1e-3 to 1e6): in every cell the change of the
//     momentum of a species less the impulse of the Lorentz force at the time averages, and the
//     change of its energy less the work of the electric field at them, are the gains from its
//     static species at the time averages the solve returns, to round-off of the largest term
//     (the gains of a step are consistent with the step at every nu dt);
//   * the updater on the device against the host.
#include <math.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_fluid_em_coupling.h>
#include <gkyl_fluid_coll_static.h>
#include <gkyl_fluid_coll_static_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

#define NUM_STATIC 3
#define NUM_COEF GKYL_FLUID_COLL_STATIC_NUM_COEF
#define NUM_AVG GKYL_FLUID_COLL_STATIC_NUM_AVG

// Deterministic pseudo-random number in (0, 1).
static double
test_rand(unsigned *seed)
{
  *seed = *seed * 1664525u + 1013904223u;
  return ((*seed >> 8) + 0.5) / 16777216.0;
}

static struct gkyl_array *
test_array_new(bool use_gpu, size_t ncomp, size_t size)
{
  struct gkyl_array *arr = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size) :
                                     gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  gkyl_array_clear(arr, 0.0);
  return arr;
}

// A species with NUM_STATIC static species on a grid: the node values [n, u (3), vtsq] of all of
// them and the exchange coefficients (random; coef_scale times order one), a Jacobian that
// differs from cell to cell, and the updater.
struct test_setup {
  int cdim, num_nodes;
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext;
  double mass, partner_mass[NUM_STATIC];
  struct gkyl_array *prim, *partner_prim[NUM_STATIC], *coef[NUM_STATIC], *jacob;
  struct gkyl_fluid_coll_static *up;
};

static struct test_setup
test_setup_new(int cdim, double coef_scale, unsigned seed)
{
  struct test_setup set = {
    .cdim = cdim,
    .mass = 1.0 / 16.0,
    .partner_mass = {28.0 / 16.0, 2.0, 1.0},
  };
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {3, 2, 2}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  gkyl_cart_modal_serendip(&set.basis, cdim, 1);
  gkyl_create_grid_ranges(&grid, ghost, &set.local_ext, &set.local);
  int nn = set.num_nodes = set.basis.num_basis;
  long vol = set.local_ext.volume;
  set.prim = test_array_new(false, 5 * nn, vol);
  // the Jacobian at the nodes (the same at every node of a cell)
  set.jacob = test_array_new(false, nn, vol);
  gkyl_array_clear(set.jacob, 1.0);
  for (int i = 0; i < NUM_STATIC; ++i) {
    set.partner_prim[i] = test_array_new(false, 5 * nn, vol);
    set.coef[i] = test_array_new(false, nn, vol);
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &set.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&set.local, iter.idx);
    double *jacob_d = gkyl_array_fetch(set.jacob, loc);
    double jacob_cell = 0.5 + 2.0 * test_rand(&seed);
    for (int q = 0; q < nn; ++q) {
      jacob_d[q] = jacob_cell;
    }
    for (int i = -1; i < NUM_STATIC; ++i) {
      // (i = -1: the species)
      double *prim_d = gkyl_array_fetch(i < 0 ? set.prim : set.partner_prim[i], loc);
      double mass = i < 0 ? set.mass : set.partner_mass[i];
      for (int q = 0; q < nn; ++q) {
        prim_d[q] = 0.5 + test_rand(&seed);
        prim_d[4 * nn + q] = (0.2 + test_rand(&seed)) / mass;
        for (int k = 0; k < 3; ++k) {
          prim_d[(1 + k) * nn + q] = test_rand(&seed) - 0.5;
        }
        if (i >= 0) {
          double *coef_d = gkyl_array_fetch(set.coef[i], loc);
          coef_d[q] = coef_scale * (0.2 + test_rand(&seed));
        }
      }
    }
  }
  struct gkyl_fluid_coll_static_inp inp = {
    .conf_basis = &set.basis,
    .mass = set.mass,
    .num_partners = NUM_STATIC,
    .prim = set.prim,
    .use_gpu = false,
  };
  for (int i = 0; i < NUM_STATIC; ++i) {
    inp.partner_mass[i] = set.partner_mass[i];
    inp.partner_prim[i] = set.partner_prim[i];
    inp.coef[i] = set.coef[i];
  }
  set.up = gkyl_fluid_coll_static_inew(&inp);
  return set;
}

static void
test_setup_release(struct test_setup *set)
{
  gkyl_fluid_coll_static_release(set->up);
  gkyl_array_release(set->prim);
  gkyl_array_release(set->jacob);
  for (int i = 0; i < NUM_STATIC; ++i) {
    gkyl_array_release(set->partner_prim[i]);
    gkyl_array_release(set->coef[i]);
  }
}

// The Greene exchange of the species with the static species i at the node q of a cell, for the
// flow and the temperature given: momentum (3) and energy per unit time.
static void
test_greene_rates(
  const struct test_setup *set, long loc, int q, int i, const double flow[3], double temp,
  double rates[4]
)
{
  int nn = set->num_nodes;
  const double *partner_d = gkyl_array_cfetch(set->partner_prim[i], loc);
  const double *coef_d = gkyl_array_cfetch(set->coef[i], loc);
  double mass_n = set->partner_mass[i], du_sq = 0.0, work = 0.0;
  for (int k = 0; k < 3; ++k) {
    double du = partner_d[(1 + k) * nn + q] - flow[k];
    rates[k] = coef_d[q] * du;
    work += flow[k] * rates[k];
    du_sq += du * du;
  }
  double temp_n = mass_n * partner_d[4 * nn + q];
  rates[3] = work + coef_d[q] * (3.0 * (temp_n - temp) + mass_n * du_sq) / (set->mass + mass_n);
}

static void
test_coefs(int cdim)
{
  struct test_setup set = test_setup_new(cdim, 1.0, 101u + cdim);
  int nn = set.num_nodes;
  struct gkyl_array *fric = test_array_new(false, NUM_COEF * nn, set.local_ext.volume);
  gkyl_fluid_coll_static_coefs(set.up, &set.local, fric);

  double err = 0.0, err_heat = 0.0;
  unsigned seed = 5u;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &set.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&set.local, iter.idx);
    const double *prim_d = gkyl_array_cfetch(set.prim, loc);
    const double *fric_d = gkyl_array_cfetch(fric, loc);
    for (int q = 0; q < nn; ++q) {
      const double *fr = &fric_d[NUM_COEF * q];
      double ref[NUM_COEF] = {0.0}, flow[3], heat = 0.0;
      for (int k = 0; k < 3; ++k) {
        flow[k] = 2.0 * test_rand(&seed) - 1.0; // any flow of the species
      }
      for (int i = 0; i < NUM_STATIC; ++i) {
        const double *partner_d = gkyl_array_cfetch(set.partner_prim[i], loc);
        const double *coef_d = gkyl_array_cfetch(set.coef[i], loc);
        double mass_sum = set.mass + set.partner_mass[i];
        double wgt = coef_d[q] * set.partner_mass[i] / mass_sum;
        ref[0] += coef_d[q] / (set.mass * prim_d[q]);
        ref[4] += 2.0 * coef_d[q] / (mass_sum * prim_d[q]);
        ref[5] += 3.0 * coef_d[q] * set.partner_mass[i] * partner_d[4 * nn + q] / mass_sum;
        ref[6] += wgt;
        for (int k = 0; k < 3; ++k) {
          double flow_n = partner_d[(1 + k) * nn + q];
          ref[1 + k] += coef_d[q] * flow_n;
          ref[7 + k] += wgt * flow_n; // (divided by W_0 below)
          heat += wgt * (flow[k] - flow_n) * (flow[k] - flow_n);
        }
      }
      double rel_sq = 0.0;
      for (int k = 0; k < 3; ++k) {
        ref[7 + k] /= ref[6];
        rel_sq += (flow[k] - fr[7 + k]) * (flow[k] - fr[7 + k]);
      }
      for (int c = 0; c < 10; ++c) {
        err = fmax(err, fabs(fr[c] - ref[c]) / fmax(fabs(ref[c]), 1.0));
      }
      err_heat = fmax(err_heat, fabs(fr[6] * rel_sq + fr[10] - heat) / heat);
    }
  }
  TEST_CHECK(err < 1e-15);
  TEST_MSG("%dx: largest error of the coefficients %g", cdim, err);
  TEST_CHECK(err_heat < 1e-15);
  TEST_MSG("%dx: largest error of the heating about the centre %g", cdim, err_heat);

  gkyl_array_release(fric);
  test_setup_release(&set);
}

// The explicit source and the gains per unit time.
static void
test_rhs(int cdim)
{
  struct test_setup set = test_setup_new(cdim, 1.0, 211u + cdim);
  int nn = set.num_nodes;
  long vol = set.local_ext.volume;
  dg_conf_nodal_kern_t to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[cdim - 1];
  struct gkyl_array *fric = test_array_new(false, NUM_COEF * nn, vol);
  struct gkyl_array *state = test_array_new(false, NUM_AVG * nn, vol);
  struct gkyl_array *transfer = test_array_new(false, 4 * NUM_STATIC, vol);
  // right-hand sides of the physical state and of the state times the Jacobian, and their rates
  struct gkyl_array *rhs = test_array_new(false, 5 * nn, vol);
  struct gkyl_array *rhs_jacob = test_array_new(false, 5 * nn, vol);
  struct gkyl_array *cflrate = test_array_new(false, 1, vol);
  struct gkyl_array *cflrate_jacob = test_array_new(false, 1, vol);
  gkyl_array_clear(cflrate, 0.25);

  // a Jacobian that differs from node to node
  unsigned seed_jacob = 977u + cdim;
  struct gkyl_range_iter iter_jacob;
  gkyl_range_iter_init(&iter_jacob, &set.local);
  while (gkyl_range_iter_next(&iter_jacob)) {
    double *jacob_d = gkyl_array_fetch(set.jacob, gkyl_range_idx(&set.local, iter_jacob.idx));
    for (int q = 0; q < nn; ++q) {
      jacob_d[q] = 0.5 + 2.0 * test_rand(&seed_jacob);
    }
  }

  gkyl_fluid_coll_static_coefs(set.up, &set.local, fric);
  gkyl_fluid_coll_static_rhs(set.up, &set.local, 0, fric, state, cflrate, rhs);
  gkyl_fluid_coll_static_rhs(set.up, &set.local, set.jacob, fric, state, cflrate_jacob, rhs_jacob);
  gkyl_fluid_coll_static_transfer(set.up, &set.local, 1.0, set.jacob, state, transfer);

  double err_src = 0.0, err_rate = 0.0, err_jacob = 0.0, err_gain = 0.0, err_sum = 0.0;
  double mag_jacob = 0.0;
  double err_state = 0.0, err_dens = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &set.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&set.local, iter.idx);
    const double *prim_d = gkyl_array_cfetch(set.prim, loc);
    const double *fric_d = gkyl_array_cfetch(fric, loc);
    const double *state_d = gkyl_array_cfetch(state, loc);
    const double *rhs_d = gkyl_array_cfetch(rhs, loc);
    const double *rhs_jacob_d = gkyl_array_cfetch(rhs_jacob, loc);
    const double *jacob_d = gkyl_array_cfetch(set.jacob, loc);
    const double *transfer_d = gkyl_array_cfetch(transfer, loc);
    const double *cflrate_d = gkyl_array_cfetch(cflrate, loc);
    double src[4][FLUID_COLL_STATIC_MAX_NODES], rate = 0.0, mag = 0.0, err_cell = 0.0;
    double gain_ref[NUM_STATIC][4] = {{0.0}}, src_avg[4] = {0.0};
    for (int c = 0; c < 4; ++c) {
      to_nodal(&rhs_d[(1 + c) * nn], src[c]);
    }
    for (int i = 0; i < nn; ++i) {
      // the density is not changed
      err_dens = fmax(err_dens, fabs(rhs_d[i]));
    }
    // with the Jacobian the source at a node is the source there times the Jacobian there
    for (int c = 0; c < 4; ++c) {
      double src_jacob[FLUID_COLL_STATIC_MAX_NODES];
      to_nodal(&rhs_jacob_d[(1 + c) * nn], src_jacob);
      for (int q = 0; q < nn; ++q) {
        err_jacob = fmax(err_jacob, fabs(src_jacob[q] - jacob_d[q] * src[c][q]));
        mag_jacob = fmax(mag_jacob, fabs(jacob_d[q] * src[c][q]));
      }
    }
    for (int i = 0; i < nn; ++i) {
      err_dens = fmax(err_dens, fabs(rhs_jacob_d[i]));
    }
    for (int q = 0; q < nn; ++q) {
      double flow[3] = {prim_d[nn + q], prim_d[2 * nn + q], prim_d[3 * nn + q]};
      double temp = set.mass * prim_d[4 * nn + q], total[4] = {0.0};
      for (int i = 0; i < NUM_STATIC; ++i) {
        double rates[4];
        test_greene_rates(&set, loc, q, i, flow, temp, rates);
        for (int c = 0; c < 4; ++c) {
          total[c] += rates[c];
          mag = fmax(mag, fabs(rates[c]));
          gain_ref[i][c] += jacob_d[q] * rates[c] / nn;
        }
      }
      for (int c = 0; c < 4; ++c) {
        err_cell = fmax(err_cell, fabs(src[c][q] - total[c]));
        src_avg[c] += jacob_d[q] * src[c][q] / nn;
      }
      rate = fmax(rate, fmax(fric_d[NUM_COEF * q], fric_d[NUM_COEF * q + 4]));
      for (int k = 0; k < 3; ++k) {
        err_state = fmax(err_state, fabs(state_d[NUM_AVG * q + k] - flow[k]));
      }
      err_state = fmax(err_state, fabs(state_d[NUM_AVG * q + 3]));
      err_state = fmax(err_state, fabs(state_d[NUM_AVG * q + 4] - 1.5 * prim_d[q] * temp));
    }
    err_src = fmax(err_src, err_cell / mag);
    err_rate = fmax(err_rate, fabs(cflrate_d[0] - 0.25 - rate) / rate);
    for (int c = 0; c < 4; ++c) {
      double sum = 0.0;
      for (int i = 0; i < NUM_STATIC; ++i) {
        err_gain = fmax(err_gain, fabs(transfer_d[4 * i + c] - gain_ref[i][c]) / mag);
        sum += transfer_d[4 * i + c];
      }
      err_sum = fmax(err_sum, fabs(sum - src_avg[c]) / mag);
    }
  }
  TEST_CHECK(err_dens == 0.0);
  TEST_MSG("%dx: largest source of the density %g", cdim, err_dens);
  TEST_CHECK(err_src < 5e-15);
  TEST_MSG("%dx: largest error of the source at a node %g", cdim, err_src);
  TEST_CHECK(err_rate < 1e-15);
  TEST_MSG("%dx: largest error of the rate of the step bound %g", cdim, err_rate);
  TEST_CHECK(err_jacob < 5e-15 * mag_jacob);
  TEST_MSG(
    "%dx: largest error of the source with the Jacobian %g of %g", cdim, err_jacob, mag_jacob
  );
  TEST_CHECK(err_state < 1e-15);
  TEST_MSG("%dx: largest error of the node values of the species %g", cdim, err_state);
  TEST_CHECK(err_gain < 1e-15);
  TEST_MSG("%dx: largest error of the gains per unit time %g", cdim, err_gain);
  TEST_CHECK(err_sum < 2e-15);
  TEST_MSG("%dx: largest difference of the gains and the source %g", cdim, err_sum);

  gkyl_array_release(fric);
  gkyl_array_release(state);
  gkyl_array_release(transfer);
  gkyl_array_release(rhs);
  gkyl_array_release(rhs_jacob);
  gkyl_array_release(cflrate);
  gkyl_array_release(cflrate_jacob);
  test_setup_release(&set);
}

// The source solve with the collisions: two charged species (the first collides with the static
// species of the setup, the second with none) and the electric field, with the exchange
// coefficients scaled so that nu dt is of the order of fric_x. In every cell the change of the
// momentum and of the energy of the first species, less the impulse and the work of the
// Lorentz force at the time averages, against its gains from the static species.
static void
test_source_balance(int cdim, double fric_x)
{
  double dt = 0.3, eps0 = 0.8, qbym[2] = {-16.0, 1.0};
  struct test_setup set = test_setup_new(cdim, fric_x / (16.0 * dt), 307u + cdim);
  int nn = set.num_nodes;
  long vol = set.local_ext.volume;
  dg_conf_nodal_kern_t to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[cdim - 1];
  dg_conf_nodal_kern_t to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[cdim - 1];
  unsigned seed = 9u + cdim;

  struct gkyl_array *fluid[2], *fluid0[2], *fric[2], *avg[2], *accel[2];
  for (int s = 0; s < 2; ++s) {
    fluid[s] = test_array_new(false, 5 * nn, vol);
    fluid0[s] = test_array_new(false, 5 * nn, vol);
    fric[s] = test_array_new(false, NUM_COEF * nn, vol);
    avg[s] = test_array_new(false, NUM_AVG * nn, vol);
    accel[s] = test_array_new(false, 3 * nn, vol);
  }
  struct gkyl_array *em = test_array_new(false, 8 * nn, vol);
  struct gkyl_array *em0 = test_array_new(false, 8 * nn, vol);
  struct gkyl_array *ext_em = test_array_new(false, 6 * nn, vol);
  struct gkyl_array *app_current = test_array_new(false, 3 * nn, vol);
  struct gkyl_array *curl_current = test_array_new(false, 3 * nn, vol);
  struct gkyl_array *transfer = test_array_new(false, 4 * NUM_STATIC, vol);

  // The states: the first species from the node values of the setup, the second random; a
  // random field.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &set.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&set.local, iter.idx);
    const double *prim_d = gkyl_array_cfetch(set.prim, loc);
    for (int s = 0; s < 2; ++s) {
      double nodal[5][FLUID_COLL_STATIC_MAX_NODES];
      double *fluid_d = gkyl_array_fetch(fluid[s], loc);
      for (int q = 0; q < nn; ++q) {
        double dens = s == 0 ? prim_d[q] : 0.5 + test_rand(&seed);
        double mass = s == 0 ? set.mass : 1.0;
        double vtsq = s == 0 ? prim_d[4 * nn + q] : 0.2 + test_rand(&seed), flow_sq = 0.0;
        nodal[0][q] = mass * dens;
        for (int k = 0; k < 3; ++k) {
          double flow = s == 0 ? prim_d[(1 + k) * nn + q] : test_rand(&seed) - 0.5;
          flow_sq += flow * flow;
          nodal[1 + k][q] = mass * dens * flow;
        }
        nodal[4][q] = mass * dens * (0.5 * flow_sq + 1.5 * vtsq);
      }
      for (int c = 0; c < 5; ++c) {
        to_modal(nodal[c], &fluid_d[c * nn]);
      }
    }
    double *em_d = gkyl_array_fetch(em, loc);
    for (int i = 0; i < 6 * nn; ++i) {
      em_d[i] = test_rand(&seed) - 0.5;
    }
  }
  for (int s = 0; s < 2; ++s) {
    gkyl_array_copy(fluid0[s], fluid[s]);
  }
  gkyl_array_copy(em0, em);

  gkyl_fluid_coll_static_coefs(set.up, &set.local, fric[0]);
  struct gkyl_dg_calc_fluid_em_coupling *slvr =
    gkyl_dg_calc_fluid_em_coupling_inew(&(struct gkyl_dg_calc_fluid_em_coupling_inp){
      .conf_basis = &set.basis,
      .conf_range = &set.local,
      .num_species = 2,
      .qbym = qbym,
      .app_accel = (const struct gkyl_array *const *)accel,
      .ext_em = ext_em,
      .app_current = app_current,
      .curl_current = curl_current,
      .fric = (const struct gkyl_array *const *)fric,
      .fric_avg = avg,
      .epsilon0 = eps0,
      .is_field_static = false,
      .use_gpu = false,
    });
  gkyl_dg_calc_fluid_em_coupling_advance(slvr, dt, fluid, em);
  gkyl_fluid_coll_static_transfer(set.up, &set.local, dt, set.jacob, avg[0], transfer);

  double err_mom = 0.0, err_en = 0.0, x_max = 0.0;
  gkyl_range_iter_init(&iter, &set.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&set.local, iter.idx);
    const double *jacob_d = gkyl_array_cfetch(set.jacob, loc);
    const double *avg_d = gkyl_array_cfetch(avg[0], loc);
    const double *fric_d = gkyl_array_cfetch(fric[0], loc);
    const double *transfer_d = gkyl_array_cfetch(transfer, loc);
    const double *fluid_d = gkyl_array_cfetch(fluid[0], loc);
    const double *fluid0_d = gkyl_array_cfetch(fluid0[0], loc);
    const double *em_d = gkyl_array_cfetch(em, loc), *em0_d = gkyl_array_cfetch(em0, loc);
    double nodal[5][FLUID_COLL_STATIC_MAX_NODES], nodal0[5][FLUID_COLL_STATIC_MAX_NODES];
    double field[6][FLUID_COLL_STATIC_MAX_NODES], field0[3][FLUID_COLL_STATIC_MAX_NODES];
    for (int c = 0; c < 5; ++c) {
      to_nodal(&fluid_d[c * nn], nodal[c]);
      to_nodal(&fluid0_d[c * nn], nodal0[c]);
    }
    for (int c = 0; c < 6; ++c) {
      to_nodal(&em_d[c * nn], field[c]);
    }
    for (int c = 0; c < 3; ++c) {
      to_nodal(&em0_d[c * nn], field0[c]);
    }
    // cell averages of the change less the impulse (work) of the Lorentz force, and the gains
    double res[4] = {0.0}, mag[4] = {0.0}, gain[4] = {0.0};
    for (int q = 0; q < nn; ++q) {
      double rho = nodal0[0][q], Mbar[3], Ebar[3], B[3], work = 0.0;
      for (int k = 0; k < 3; ++k) {
        Mbar[k] = rho * avg_d[NUM_AVG * q + k];
        Ebar[k] = 0.5 * (field[k][q] + field0[k][q]);
        B[k] = field[3 + k][q];
        work += dt * qbym[0] * Mbar[k] * Ebar[k];
      }
      double MxB[3] = {
        Mbar[1] * B[2] - Mbar[2] * B[1], Mbar[2] * B[0] - Mbar[0] * B[2],
        Mbar[0] * B[1] - Mbar[1] * B[0]
      };
      for (int k = 0; k < 3; ++k) {
        double impulse = dt * qbym[0] * (rho * Ebar[k] + MxB[k]);
        res[k] += (nodal[1 + k][q] - nodal0[1 + k][q] - impulse) / nn;
        mag[k] = fmax(mag[k], fmax(fabs(nodal0[1 + k][q]), fabs(impulse)));
      }
      res[3] += (nodal[4][q] - nodal0[4][q] - work) / nn;
      mag[3] = fmax(mag[3], fmax(fabs(nodal0[4][q]), fabs(work)));
      x_max = fmax(x_max, fric_d[NUM_COEF * q] * dt);
    }
    for (int i = 0; i < NUM_STATIC; ++i) {
      for (int c = 0; c < 4; ++c) {
        gain[c] += transfer_d[4 * i + c] / jacob_d[0];
        mag[c] = fmax(mag[c], fabs(transfer_d[4 * i + c] / jacob_d[0]));
      }
    }
    for (int k = 0; k < 3; ++k) {
      err_mom = fmax(err_mom, fabs(res[k] - gain[k]) / mag[k]);
    }
    err_en = fmax(err_en, fabs(res[3] - gain[3]) / mag[3]);
  }
  TEST_CHECK(x_max > 0.5 * fric_x && x_max < 100.0 * fric_x);
  TEST_MSG("%dx: largest nu dt %g for %g", cdim, x_max, fric_x);
  TEST_CHECK(err_mom < 2e-14);
  TEST_MSG("%dx, nu dt to %g: largest error of the momentum balance %g", cdim, x_max, err_mom);
  TEST_CHECK(err_en < 2e-14);
  TEST_MSG("%dx, nu dt to %g: largest error of the energy balance %g", cdim, x_max, err_en);

  gkyl_dg_calc_fluid_em_coupling_release(slvr);
  for (int s = 0; s < 2; ++s) {
    gkyl_array_release(fluid[s]);
    gkyl_array_release(fluid0[s]);
    gkyl_array_release(fric[s]);
    gkyl_array_release(avg[s]);
    gkyl_array_release(accel[s]);
  }
  gkyl_array_release(em);
  gkyl_array_release(em0);
  gkyl_array_release(ext_em);
  gkyl_array_release(app_current);
  gkyl_array_release(curl_current);
  gkyl_array_release(transfer);
  test_setup_release(&set);
}

static void
test_coefs_1x(void)
{
  test_coefs(1);
}

static void
test_coefs_2x(void)
{
  test_coefs(2);
}

static void
test_coefs_3x(void)
{
  test_coefs(3);
}

static void
test_rhs_1x(void)
{
  test_rhs(1);
}

static void
test_rhs_2x(void)
{
  test_rhs(2);
}

static void
test_rhs_3x(void)
{
  test_rhs(3);
}

static void
test_source_balance_1x(void)
{
  test_source_balance(1, 1.0e-3);
  test_source_balance(1, 1.0);
  test_source_balance(1, 1.0e3);
  test_source_balance(1, 1.0e6);
}

static void
test_source_balance_2x(void)
{
  test_source_balance(2, 1.0);
  test_source_balance(2, 1.0e6);
}

static void
test_source_balance_3x(void)
{
  test_source_balance(3, 1.0);
  test_source_balance(3, 1.0e6);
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
  const char *name, int cdim, const struct gkyl_array *arr_ho, const struct gkyl_array *arr_dev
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
  TEST_MSG("%dx %s: the host array is zero", cdim, name);
  TEST_CHECK(max_diff <= 1e-13 * max_val);
  TEST_MSG(
    "%dx %s: device differs from host by %g (largest value %g)", cdim, name, max_diff, max_val
  );
  gkyl_array_release(arr_dev_ho);
}

// The coefficients, the explicit source and the gains on the device against the host.
static void
test_device(int cdim)
{
  struct test_setup set = test_setup_new(cdim, 1.0, 401u + cdim);
  int nn = set.num_nodes;
  long vol = set.local_ext.volume;
  struct gkyl_array *prim_dev = mkarr_dev(set.prim), *jacob_dev = mkarr_dev(set.jacob);
  struct gkyl_fluid_coll_static_inp inp = {
    .conf_basis = &set.basis,
    .mass = set.mass,
    .num_partners = NUM_STATIC,
    .prim = prim_dev,
    .use_gpu = true,
  };
  struct gkyl_array *partner_dev[NUM_STATIC], *coef_dev[NUM_STATIC];
  for (int i = 0; i < NUM_STATIC; ++i) {
    partner_dev[i] = mkarr_dev(set.partner_prim[i]);
    coef_dev[i] = mkarr_dev(set.coef[i]);
    inp.partner_mass[i] = set.partner_mass[i];
    inp.partner_prim[i] = partner_dev[i];
    inp.coef[i] = coef_dev[i];
  }
  struct gkyl_fluid_coll_static *up_dev = gkyl_fluid_coll_static_inew(&inp);

  // [0]: host, [1]: device
  struct gkyl_array *fric[2], *state[2], *cflrate[2], *rhs[2], *transfer[2];
  for (int d = 0; d < 2; ++d) {
    fric[d] = test_array_new(d == 1, NUM_COEF * nn, vol);
    state[d] = test_array_new(d == 1, NUM_AVG * nn, vol);
    cflrate[d] = test_array_new(d == 1, 1, vol);
    rhs[d] = test_array_new(d == 1, 5 * nn, vol);
    transfer[d] = test_array_new(d == 1, 4 * NUM_STATIC, vol);
  }
  const struct gkyl_fluid_coll_static *ups[2] = {set.up, up_dev};
  const struct gkyl_array *jacobs[2] = {set.jacob, jacob_dev};
  for (int d = 0; d < 2; ++d) {
    gkyl_fluid_coll_static_coefs(ups[d], &set.local, fric[d]);
    gkyl_fluid_coll_static_rhs(ups[d], &set.local, jacobs[d], fric[d], state[d], cflrate[d], rhs[d]);
    gkyl_fluid_coll_static_transfer(ups[d], &set.local, 0.7, jacobs[d], state[d], transfer[d]);
  }
  check_host_dev("coefficients", cdim, fric[0], fric[1]);
  check_host_dev("node values", cdim, state[0], state[1]);
  check_host_dev("rate", cdim, cflrate[0], cflrate[1]);
  check_host_dev("source", cdim, rhs[0], rhs[1]);
  check_host_dev("gains", cdim, transfer[0], transfer[1]);

  for (int d = 0; d < 2; ++d) {
    gkyl_array_release(fric[d]);
    gkyl_array_release(state[d]);
    gkyl_array_release(cflrate[d]);
    gkyl_array_release(rhs[d]);
    gkyl_array_release(transfer[d]);
  }
  gkyl_fluid_coll_static_release(up_dev);
  gkyl_array_release(prim_dev);
  gkyl_array_release(jacob_dev);
  for (int i = 0; i < NUM_STATIC; ++i) {
    gkyl_array_release(partner_dev[i]);
    gkyl_array_release(coef_dev[i]);
  }
  test_setup_release(&set);
}

static void
test_device_1x(void)
{
  test_device(1);
}

static void
test_device_2x(void)
{
  test_device(2);
}

static void
test_device_3x(void)
{
  test_device(3);
}

#endif

TEST_LIST = {
  {"coefs_1x", test_coefs_1x},
  {"coefs_2x", test_coefs_2x},
  {"coefs_3x", test_coefs_3x},
  {"rhs_1x", test_rhs_1x},
  {"rhs_2x", test_rhs_2x},
  {"rhs_3x", test_rhs_3x},
  {"source_balance_1x", test_source_balance_1x},
  {"source_balance_2x", test_source_balance_2x},
  {"source_balance_3x", test_source_balance_3x},
#ifdef GKYL_HAVE_CUDA
  {"device_1x", test_device_1x},
  {"device_2x", test_device_2x},
  {"device_3x", test_device_3x},
#endif
  {NULL, NULL}
};
