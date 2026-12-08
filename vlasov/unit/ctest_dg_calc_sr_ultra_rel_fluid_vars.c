// Tests of the fluid-variables updater of the SR Euler equations of an ultra-relativistic gas: the
// primitive variables at the interior Gauss-Legendre nodes, their output expansions, the vertex
// positivity limiter and the characteristic limiter.
#include <acutest.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_sr_ultra_rel_fluid_vars.h>
#include <gkyl_dg_calc_sr_ultra_rel_fluid_vars_priv.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_sr_ultra_rel_euler.h>
#include <gkyl_wv_sr_ultra_rel_euler_priv.h>

typedef void (*nodal_t)(const double *in, double *out);
static const nodal_t to_modal[3] = {
  dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
  dg_conf_nodal_conf_to_modal_3x_ser_p1
};

// A different adiabatic index per dimension.
static const double gas_gammas[3] = {4.0 / 3.0, 5.0 / 3.0, 1.1};

// Uniform random number in [0, 1) (linear congruential generator).
static double
rnd(uint64_t *s)
{
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (*s >> 11) * 0x1.0p-53;
}

// Coordinates of interior Gauss-Legendre node n (gkyl_dg_conf_nodal order, last direction fastest).
static void
node_coord(int cdim, int n, double *z)
{
  for (int d = 0; d < cdim; ++d) {
    z[d] = (n >> (cdim - 1 - d)) & 1 ? 1.0 / sqrt(3.0) : -1.0 / sqrt(3.0);
  }
}

static struct gkyl_wv_eqn *
mk_eqn(int cdim)
{
  return gkyl_wv_sr_ultra_rel_euler_inew(&(struct gkyl_wv_sr_ultra_rel_euler_inp){
    .gas_gamma = gas_gammas[cdim - 1],
    .rp_type = WV_SR_ULTRA_REL_EULER_RP_ROE,
  });
}

// States built from primitive variables chosen at the nodes are recovered: the node primitives
// [v, p, 1/W^2] and the output expansions [e, v] at the nodes.
static void
test_prim(int cdim)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  struct gkyl_range range;
  int cells[3] = {3, 2, 2};
  gkyl_range_init_from_shape(&range, cdim, cells);

  double gas_gamma = gas_gammas[cdim - 1];
  struct gkyl_wv_eqn *eqn = mk_eqn(cdim);
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up = gkyl_dg_calc_sr_ultra_rel_fluid_vars_inew(
    &(struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp){.wv_eqn = eqn, .cbasis = &basis}
  );
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 4 * nb, range.volume);
  struct gkyl_array *prim = gkyl_array_new(GKYL_DOUBLE, 5 * nb, range.volume);
  struct gkyl_array *prim_out = gkyl_array_new(GKYL_DOUBLE, 4 * nb, range.volume);
  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, 5 * nb, range.volume);

  // Node primitives: e in [0.5, 1.5], W |v| up to 10.
  uint64_t st = 7;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range, iter.idx);
    double *ref_d = gkyl_array_fetch(ref, loc);
    double qn[4 * 8];
    for (int n = 0; n < nb; ++n) {
      double e = 0.5 + rnd(&st);
      double u[3] = {10.0 * (2.0 * rnd(&st) - 1.0), rnd(&st) - 0.5, 3.0 * (rnd(&st) - 0.5)};
      double w = sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
      double vel[3] = {u[0] / w, u[1] / w, u[2] / w}, q[4];
      gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, e, vel, q);
      for (int m = 0; m < 4; ++m) {
        qn[m * nb + n] = q[m];
      }
      ref_d[n] = e;
      for (int c = 0; c < 3; ++c) {
        ref_d[(1 + c) * nb + n] = vel[c];
      }
      ref_d[4 * nb + n] = 1.0 / (w * w);
    }
    double *fluid_d = gkyl_array_fetch(fluid, loc);
    for (int m = 0; m < 4; ++m) {
      to_modal[cdim - 1](&qn[m * nb], &fluid_d[m * nb]);
    }
  }

  gkyl_dg_calc_sr_ultra_rel_fluid_vars_advance(up, &range, fluid, prim);
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_prim_out(up, &range, fluid, prim_out);

  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range, iter.idx);
    const double *ref_d = gkyl_array_cfetch(ref, loc);
    const double *prim_d = gkyl_array_cfetch(prim, loc);
    const double *prim_out_d = gkyl_array_cfetch(prim_out, loc);
    for (int n = 0; n < nb; ++n) {
      // Node primitives [v_x, v_y, v_z, p, 1/W^2].
      for (int c = 0; c < 3; ++c) {
        TEST_CHECK(fabs(prim_d[c * nb + n] - ref_d[(1 + c) * nb + n]) < 1.0e-12);
      }
      TEST_CHECK(gkyl_compare(prim_d[3 * nb + n], (gas_gamma - 1.0) * ref_d[n], 1.0e-9));
      TEST_CHECK(gkyl_compare(prim_d[4 * nb + n], ref_d[4 * nb + n], 1.0e-9));
      // Output expansions [e, v_x, v_y, v_z] evaluated at the node.
      double z[3];
      node_coord(cdim, n, z);
      TEST_CHECK(gkyl_compare(basis.eval_expand(z, &prim_out_d[0]), ref_d[n], 1.0e-9));
      for (int c = 0; c < 3; ++c) {
        double v = basis.eval_expand(z, &prim_out_d[(1 + c) * nb]);
        TEST_CHECK(fabs(v - ref_d[(1 + c) * nb + n]) < 1.0e-12);
      }
    }
  }

  gkyl_array_release(fluid);
  gkyl_array_release(prim);
  gkyl_array_release(prim_out);
  gkyl_array_release(ref);
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_release(up);
  gkyl_wv_eqn_release(eqn);
}

// Values of the four components of an expansion at vertex v (bit d of v: upper side of d).
static void
vertex_state(const struct gkyl_basis *basis, int cdim, int v, const double *f, double *u)
{
  double z[3];
  for (int d = 0; d < cdim; ++d) {
    z[d] = (v >> d) & 1 ? 1.0 : -1.0;
  }
  for (int m = 0; m < 4; ++m) {
    u[m] = basis->eval_expand(z, &f[m * basis->num_basis]);
  }
}

// Vertex limiter on random cells whose slopes add up to at most 40% of the average energy at a
// node: vertex q = E - |S| at or above its floor, cell averages unchanged, admissible cells
// untouched, and the slopes at the exact limiting factor (bisection).
static void
test_positivity(int cdim)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis, nv = 1 << cdim;
  struct gkyl_range range;
  int cells[3] = {500, 1, 1};
  gkyl_range_init_from_shape(&range, cdim, cells);

  struct gkyl_wv_eqn *eqn = mk_eqn(cdim);
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up = gkyl_dg_calc_sr_ultra_rel_fluid_vars_inew(
    &(struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp){.wv_eqn = eqn, .cbasis = &basis}
  );
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 4 * nb, range.volume);
  struct gkyl_array *fluid_in = gkyl_array_new(GKYL_DOUBLE, 4 * nb, range.volume);

  double norm = pow(2.0, 0.5 * cdim), eps = 1.0e-2;
  uint64_t st = 11;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    double *f = gkyl_array_fetch(fluid, gkyl_range_idx(&range, iter.idx));
    double e = 0.5 + rnd(&st);
    double vel[3] = {0.5 * (2.0 * rnd(&st) - 1.0), 0.5 * (2.0 * rnd(&st) - 1.0), rnd(&st) - 0.5};
    double q0[4];
    gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, e, vel, q0);
    for (int m = 0; m < 4; ++m) {
      f[m * nb] = q0[m] * norm;
      for (int k = 1; k < nb; ++k) {
        f[m * nb + k] = 0.4 / (nb - 1) * (2.0 * rnd(&st) - 1.0) * q0[0] * norm;
      }
    }
  }
  gkyl_array_copy(fluid_in, fluid);

  gkyl_dg_calc_sr_ultra_rel_fluid_vars_positivity(up, &range, eps, fluid);

  int num_limited = 0, num_untouched = 0;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range, iter.idx);
    const double *g = gkyl_array_cfetch(fluid, loc);
    const double *f = gkyl_array_cfetch(fluid_in, loc);
    double avg[4];
    for (int m = 0; m < 4; ++m) {
      TEST_CHECK(g[m * nb] == f[m * nb]);
      avg[m] = f[m * nb] / norm;
    }
    double q_avg = sr_ultra_rel_euler_q(avg);

    // Was the cell admissible at its vertices before the limiter?
    double qmin = DBL_MAX;
    for (int v = 0; v < nv; ++v) {
      double uv[4];
      vertex_state(&basis, cdim, v, f, uv);
      qmin = fmin(qmin, sr_ultra_rel_euler_q(uv));
    }
    bool admissible = qmin >= eps * q_avg;
    for (int k = 0; admissible && k < 4 * nb; ++k) {
      TEST_CHECK(g[k] == f[k]);
    }
    num_limited += !admissible;
    num_untouched += admissible;

    // Vertex floor after the limiter; q of a vertex is known to about 64 DBL_EPSILON E.
    for (int v = 0; v < nv; ++v) {
      double uv[4];
      vertex_state(&basis, cdim, v, g, uv);
      TEST_CHECK(sr_ultra_rel_euler_q(uv) + 64.0 * DBL_EPSILON * uv[0] >= eps * q_avg);
    }

    // The factor of the slopes equals the largest common factor that keeps the vertex q at the
    // floor.
    if (!admissible) {
      double lo = 0.0, hi = 1.0;
      for (int it = 0; it < 80; ++it) {
        double t = 0.5 * (lo + hi), qt = DBL_MAX;
        for (int v = 0; v < nv; ++v) {
          double ft[32], uv[4];
          for (int k = 0; k < 4 * nb; ++k) {
            ft[k] = k % nb == 0 ? f[k] : t * f[k];
          }
          vertex_state(&basis, cdim, v, ft, uv);
          qt = fmin(qt, sr_ultra_rel_euler_q(uv));
        }
        if (qt >= eps * q_avg) {
          lo = t;
        } else {
          hi = t;
        }
      }
      for (int m = 0; m < 4; ++m) {
        double th = g[m * nb + 1] / f[m * nb + 1];
        TEST_CHECK(fabs(th - lo) < 1.0e-12);
        TEST_MSG("cell %d, component %d: theta %.16g, exact %.16g", iter.idx[0], m, th, lo);
      }
    }
  }
  // Cells of both kinds at this slope size.
  TEST_CHECK(num_limited > 100 && num_untouched > 20);
  TEST_MSG("%d cells limited, %d untouched", num_limited, num_untouched);

  gkyl_array_release(fluid);
  gkyl_array_release(fluid_in);
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_release(up);
  gkyl_wv_eqn_release(eqn);
}

// A cell whose average is itself inadmissible (E <= |S|) is left as is.
static void
test_positivity_inadmissible()
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, 1);
  struct gkyl_range range;
  gkyl_range_init_from_shape(&range, 1, (int[]){1});
  struct gkyl_wv_eqn *eqn = mk_eqn(1);
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up = gkyl_dg_calc_sr_ultra_rel_fluid_vars_inew(
    &(struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp){.wv_eqn = eqn, .cbasis = &basis}
  );
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 8, range.volume);
  double f0[8] = {1.0, 0.3, 0.9, -0.2, 0.5, 0.1, 0.0, 0.4};
  double *f = gkyl_array_fetch(fluid, 0);
  for (int k = 0; k < 8; ++k) {
    f[k] = f0[k];
  }
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_positivity(up, &range, 1.0e-2, fluid);
  for (int k = 0; k < 8; ++k) {
    TEST_CHECK(f[k] == f0[k]);
  }
  gkyl_array_release(fluid);
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_release(up);
  gkyl_wv_eqn_release(eqn);
}

static void
test_prim_1x()
{
  test_prim(1);
}

static void
test_prim_2x()
{
  test_prim(2);
}

static void
test_prim_3x()
{
  test_prim(3);
}

static void
test_positivity_1x()
{
  test_positivity(1);
}

static void
test_positivity_2x()
{
  test_positivity(2);
}

static void
test_positivity_3x()
{
  test_positivity(3);
}

// Cells of the characteristic limiter tests: 3^cdim cells with one ghost layer on the Cartesian
// geometry, and the middle cell alone.
struct lim_setup {
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext, centre;
  struct gkyl_wave_geom *geom;
};

static void
lim_setup_init(struct lim_setup *ls, int cdim)
{
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {3, 3, 3}, ghost[3] = {1, 1, 1}, mid[3] = {2, 2, 2};
  gkyl_rect_grid_init(&ls->grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&ls->grid, ghost, &ls->local_ext, &ls->local);
  gkyl_sub_range_init(&ls->centre, &ls->local_ext, mid, mid);
  ls->geom = gkyl_wave_geom_new(&ls->grid, &ls->local_ext, NULL, NULL, false);
}

// Primitive variables of the state of energy density e and velocity v.
static struct sr_ultra_rel_euler_prim
ur_prim(double gas_gamma, double e, const double *v)
{
  struct sr_ultra_rel_euler_prim prim = {
    .e = e,
    .p = (gas_gamma - 1.0) * e,
    .v = {v[0], v[1], v[2]},
    .w2inv = 1.0 - (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]),
  };
  return prim;
}

// Eigenvectors of the flux Jacobian along x at the state of energy density e and velocity v, as
// rows r[k], with their speeds lam[k]: r[0], r[1] the acoustic eigenvectors of lambda-+,
// [1, lambda, v_y t, v_z t] with t = (1 - lambda v_x)/(1 - v_x^2), and r[2], r[3] the derivatives
// of the state along v_y and v_z at fixed e and other velocity components (central differences).
static void
ur_eigvecs(double gas_gamma, double e, const double *v, double r[4][4], double lam[4])
{
  struct sr_ultra_rel_euler_prim prim = ur_prim(gas_gamma, e, v);
  double mid, half;
  sr_ultra_rel_euler_speeds_mid(gas_gamma, &prim, &mid, &half);
  lam[0] = mid - half;
  lam[1] = mid + half;
  for (int s = 0; s < 2; ++s) {
    double t = (1.0 - lam[s] * v[0]) / (1.0 - v[0] * v[0]);
    double rs[4] = {1.0, lam[s], v[1] * t, v[2] * t};
    for (int m = 0; m < 4; ++m) {
      r[s][m] = rs[m];
    }
  }
  double eps = 1.0e-5;
  for (int k = 1; k <= 2; ++k) {
    double qp[4], qm[4], vp[3] = {v[0], v[1], v[2]}, vm[3] = {v[0], v[1], v[2]};
    vp[k] += eps;
    vm[k] -= eps;
    sr_ultra_rel_euler_cons_vars(gas_gamma, e, vp, qp);
    sr_ultra_rel_euler_cons_vars(gas_gamma, e, vm, qm);
    for (int m = 0; m < 4; ++m) {
      r[1 + k][m] = (qp[m] - qm[m]) / (2.0 * eps);
    }
    lam[1 + k] = v[0];
  }
}

// |A r - lambda r| (largest component) by central differences of the flux along r, against the
// largest component of r.
static double
ur_eig_residual(double gas_gamma, const double *q, const double *r, double lam)
{
  double rmax = 0.0, qmax = 0.0;
  for (int m = 0; m < 4; ++m) {
    rmax = fmax(rmax, fabs(r[m]));
    qmax = fmax(qmax, fabs(q[m]));
  }
  double eps = 1.0e-6 * qmax / rmax, qp[4], qm[4], fp[4], fm[4];
  for (int m = 0; m < 4; ++m) {
    qp[m] = q[m] + eps * r[m];
    qm[m] = q[m] - eps * r[m];
  }
  struct sr_ultra_rel_euler_prim pp, pm;
  sr_ultra_rel_euler_prim_vars(gas_gamma, qp, &pp);
  sr_ultra_rel_euler_prim_vars(gas_gamma, qm, &pm);
  sr_ultra_rel_euler_flux(qp, &pp, fp);
  sr_ultra_rel_euler_flux(qm, &pm, fm);
  double res = 0.0;
  for (int m = 0; m < 4; ++m) {
    res = fmax(res, fabs((fp[m] - fm[m]) / (2.0 * eps) - lam * r[m]));
  }
  return res / rmax;
}

// Limit the middle cell, in which the slope along d is slope (global components), all cells
// carrying the average q (global) except the two neighbors along d, whose averages are offset so
// that limiter_fac times their differences with the middle cell are diff. Returns the limited
// slope; checks that every other coefficient of the middle cell is untouched.
static void
lim_run_cell(
  const struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up, const struct lim_setup *ls, int cdim,
  int nb, double fac, int d, const double *q, const double *slope, const double *diff,
  struct gkyl_array *fluid, double *out
)
{
  double norm = pow(2.0, 0.5 * cdim);
  gkyl_array_clear(fluid, 0.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ls->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *f = gkyl_array_fetch(fluid, gkyl_range_idx(&ls->local_ext, iter.idx));
    for (int m = 0; m < 4; ++m) {
      f[m * nb] = q[m] * norm;
    }
  }
  int mid[3] = {2, 2, 2}, nb_idx[3] = {2, 2, 2};
  double *fc = gkyl_array_fetch(fluid, gkyl_range_idx(&ls->local_ext, mid));
  for (int e = -1; e <= 1; e += 2) {
    nb_idx[d] = 2 + e;
    double *fn = gkyl_array_fetch(fluid, gkyl_range_idx(&ls->local_ext, nb_idx));
    for (int m = 0; m < 4; ++m) {
      fn[m * nb] = fc[m * nb] + e * diff[m] / fac;
    }
  }
  for (int m = 0; m < 4; ++m) {
    fc[m * nb + 1 + d] = slope[m];
  }
  double before[4 * 8];
  for (int k = 0; k < 4 * nb; ++k) {
    before[k] = fc[k];
  }
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter(up, &ls->centre, fluid);
  bool others = true;
  for (int m = 0; m < 4; ++m) {
    out[m] = fc[m * nb + 1 + d];
    for (int k = 0; k < nb; ++k) {
      others = others && (k == 1 + d || fc[m * nb + k] == before[m * nb + k]);
    }
  }
  TEST_CHECK(others);
}

// Characteristic limiter on single cells, for random states with tangential velocities (|v| up to
// 0.95) in every direction, with limiter_fac = 0.4:
// - the four vectors of ur_eigvecs are eigenvectors (central differences of the flux, 1e-6);
// - for every pair of them (a, b), the slope alpha r_a + beta r_b with neighbor differences
//   0.5 alpha r_a - beta r_b keeps 0.5 alpha r_a (the minmod of the amplitudes of b, of differing
//   signs, is zero): the limiter decomposes on these eigenvectors, the shear wave by its two
//   primitive amplitudes;
// - a slope with all four amplitudes and neighbor differences of the same signs and larger is
//   kept exactly, and with zero neighbor differences it is removed to round-off.
static void
test_limiter(int cdim)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  struct lim_setup ls;
  lim_setup_init(&ls, cdim);
  double gas_gamma = gas_gammas[cdim - 1], fac = 0.4;
  struct gkyl_wv_eqn *eqn = mk_eqn(cdim);
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up =
    gkyl_dg_calc_sr_ultra_rel_fluid_vars_inew(&(struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp){
      .wv_eqn = eqn,
      .cbasis = &basis,
      .geom = ls.geom,
      .limiter_fac = fac,
    });
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 4 * nb, ls.local_ext.volume);
  int mid[3] = {2, 2, 2};
  const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(ls.geom, mid);

  uint64_t st = 17 + cdim;
  double max_eig = 0.0, max_pair = 0.0, max_zero = 0.0;
  int n_kept = 0, n_cases = 0;
  for (int t = 0; t < 20; ++t) {
    double e = 0.5 + rnd(&st), v[3], vmag = 0.95 * rnd(&st), v2 = 0.0;
    for (int i = 0; i < 3; ++i) {
      v[i] = 2.0 * rnd(&st) - 1.0;
      v2 += v[i] * v[i];
    }
    for (int i = 0; i < 3; ++i) {
      v[i] *= vmag / sqrt(v2);
    }
    double q_loc[4], r[4][4], lam[4];
    sr_ultra_rel_euler_cons_vars(gas_gamma, e, v, q_loc);
    ur_eigvecs(gas_gamma, e, v, r, lam);
    double qmax = 0.0;
    for (int m = 0; m < 4; ++m) {
      qmax = fmax(qmax, fabs(q_loc[m]));
    }
    for (int k = 0; k < 4; ++k) {
      max_eig = fmax(max_eig, ur_eig_residual(gas_gamma, q_loc, r[k], lam[k]));
      double rmax = 0.0;
      for (int m = 0; m < 4; ++m) {
        rmax = fmax(rmax, fabs(r[k][m]));
      }
      for (int m = 0; m < 4; ++m) {
        r[k][m] *= 0.01 * qmax / rmax;
      }
    }
    for (int d = 0; d < cdim; ++d) {
      // the state and the vectors in the frame of the faces along d, to the global frame
      const double *nrm = cg->norm[d], *t1 = cg->tau1[d], *t2 = cg->tau2[d];
      double q[4], rg[4][4];
      sr_ultra_rel_euler_rot_to_global(eqn, t1, t2, nrm, q_loc, q);
      for (int k = 0; k < 4; ++k) {
        sr_ultra_rel_euler_rot_to_global(eqn, t1, t2, nrm, r[k], rg[k]);
      }
      double slope[4], diff[4], out[4];
      for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
          if (a == b) {
            continue;
          }
          double alpha = (rnd(&st) < 0.5 ? -1.0 : 1.0) * (0.5 + rnd(&st));
          double beta = (rnd(&st) < 0.5 ? -1.0 : 1.0) * (0.5 + rnd(&st));
          double smax = 0.0, err = 0.0;
          for (int m = 0; m < 4; ++m) {
            slope[m] = alpha * rg[a][m] + beta * rg[b][m];
            diff[m] = 0.5 * alpha * rg[a][m] - beta * rg[b][m];
            smax = fmax(smax, fabs(slope[m]));
          }
          lim_run_cell(up, &ls, cdim, nb, fac, d, q, slope, diff, fluid, out);
          for (int m = 0; m < 4; ++m) {
            err = fmax(err, fabs(out[m] - 0.5 * alpha * rg[a][m]));
          }
          max_pair = fmax(max_pair, err / smax);
        }
      }
      // all four amplitudes: neighbor differences 1.5 to 2.5 times larger, then zero
      double smax = 0.0, err = 0.0;
      for (int m = 0; m < 4; ++m) {
        slope[m] = diff[m] = 0.0;
      }
      for (int k = 0; k < 4; ++k) {
        double c = (rnd(&st) < 0.5 ? -1.0 : 1.0) * (0.5 + rnd(&st)), g = 1.5 + rnd(&st);
        for (int m = 0; m < 4; ++m) {
          slope[m] += c * rg[k][m];
          diff[m] += g * c * rg[k][m];
        }
      }
      lim_run_cell(up, &ls, cdim, nb, fac, d, q, slope, diff, fluid, out);
      bool kept = true;
      for (int m = 0; m < 4; ++m) {
        kept = kept && out[m] == slope[m];
        diff[m] = 0.0;
        smax = fmax(smax, fabs(slope[m]));
      }
      n_kept += kept;
      n_cases += 1;
      lim_run_cell(up, &ls, cdim, nb, fac, d, q, slope, diff, fluid, out);
      for (int m = 0; m < 4; ++m) {
        err = fmax(err, fabs(out[m]));
      }
      max_zero = fmax(max_zero, err / smax);
    }
  }
  TEST_CHECK(max_eig < 1.0e-6);
  TEST_MSG("%dx: eigenvector residual %g", cdim, max_eig);
  TEST_CHECK(max_pair < 1.0e-8);
  TEST_MSG("%dx: pair limiting error %g of the slope", cdim, max_pair);
  TEST_CHECK(n_kept == n_cases);
  TEST_MSG("%dx: %d of %d unlimited slopes kept exactly", cdim, n_kept, n_cases);
  TEST_CHECK(max_zero < 1.0e-11);
  TEST_MSG("%dx: slope left by zero neighbor differences %g of the slope", cdim, max_zero);

  gkyl_array_release(fluid);
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_release(up);
  gkyl_wave_geom_release(ls.geom);
  gkyl_wv_eqn_release(eqn);
}

static void
test_limiter_1x()
{
  test_limiter(1);
}

static void
test_limiter_2x()
{
  test_limiter(2);
}

static void
test_limiter_3x()
{
  test_limiter(3);
}

// Mirror symmetry in 1x: random cells (|v| up to 0.95, slopes that the limiter clips in most
// cells) and their mirror images x -> -x (neighbors swapped, S_x and the slopes of the other
// components change sign) give limited slopes that are mirror images to round-off.
static void
test_limiter_mirror()
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, 1);
  struct lim_setup ls;
  lim_setup_init(&ls, 1);
  double gas_gamma = gas_gammas[0];
  struct gkyl_wv_eqn *eqn = mk_eqn(1);
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up =
    gkyl_dg_calc_sr_ultra_rel_fluid_vars_inew(&(struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp){
      .wv_eqn = eqn,
      .cbasis = &basis,
      .geom = ls.geom,
    });
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 8, ls.local_ext.volume);
  struct gkyl_array *mirror = gkyl_array_new(GKYL_DOUBLE, 8, ls.local_ext.volume);
  uint64_t st = 5;
  double max_diff = 0.0;
  int n_limited = 0;
  for (int t = 0; t < 200; ++t) {
    for (int i = 1; i <= 3; ++i) {
      double e = 0.5 + rnd(&st), v[3], vmag = 0.95 * rnd(&st), v2 = 0.0;
      for (int k = 0; k < 3; ++k) {
        v[k] = 2.0 * rnd(&st) - 1.0;
        v2 += v[k] * v[k];
      }
      for (int k = 0; k < 3; ++k) {
        v[k] *= vmag / sqrt(v2);
      }
      double q[4];
      sr_ultra_rel_euler_cons_vars(gas_gamma, e, v, q);
      double *f = gkyl_array_fetch(fluid, i), *g = gkyl_array_fetch(mirror, 4 - i);
      for (int m = 0; m < 4; ++m) {
        double sgn = m == 1 ? -1.0 : 1.0;
        f[2 * m] = sqrt(2.0) * q[m];
        f[2 * m + 1] = 0.3 * (2.0 * rnd(&st) - 1.0) * f[2 * m];
        g[2 * m] = sgn * f[2 * m];
        g[2 * m + 1] = -sgn * f[2 * m + 1];
      }
    }
    double before[8];
    const double *fc = gkyl_array_cfetch(fluid, 2), *gc = gkyl_array_cfetch(mirror, 2);
    for (int k = 0; k < 8; ++k) {
      before[k] = fc[k];
    }
    gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter(up, &ls.centre, fluid);
    gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter(up, &ls.centre, mirror);
    bool changed = false;
    for (int m = 0; m < 4; ++m) {
      double sgn = m == 1 ? -1.0 : 1.0;
      changed = changed || fc[2 * m + 1] != before[2 * m + 1];
      max_diff = fmax(max_diff, fabs(gc[2 * m + 1] + sgn * fc[2 * m + 1]) / fabs(fc[0]));
    }
    n_limited += changed;
  }
  TEST_CHECK(n_limited > 100);
  TEST_MSG("%d of 200 middle cells limited", n_limited);
  TEST_CHECK(max_diff < 1.0e-13);
  TEST_MSG("mirror images differ by %g of the energy", max_diff);

  gkyl_array_release(fluid);
  gkyl_array_release(mirror);
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_release(up);
  gkyl_wave_geom_release(ls.geom);
  gkyl_wv_eqn_release(eqn);
}

// Coefficient positions under the exchange of x and y: f(y, x) has the coefficient f[k] at
// perm[k] (a generic point and its mirror image identify the basis functions).
static void
mirror_xy_perm(const struct gkyl_basis *basis, int *perm)
{
  double z[3] = {0.31, -0.67, 0.43}, zm[3] = {-0.67, 0.31, 0.43}, b[8], bm[8];
  basis->eval(z, b);
  basis->eval(zm, bm);
  for (int k = 0; k < basis->num_basis; ++k) {
    for (int j = 0; j < basis->num_basis; ++j) {
      if (fabs(bm[k] - b[j]) < 1.0e-12) {
        perm[k] = j;
      }
    }
  }
}

// Image of a state array under the exchange of x and y, on a range of equal extents in x and y:
// the cell (i, j, k) takes the state of (j, i, k), with the coefficients at perm and S_x and S_y
// (components 1 and 2) exchanged.
static void
mirror_xy(
  const struct gkyl_range *range, int num_eq, int nb, const int *perm, const struct gkyl_array *in,
  struct gkyl_array *out
)
{
  const int comp[5] = {0, 2, 1, 3, 4};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, range);
  while (gkyl_range_iter_next(&iter)) {
    int idx_m[3] = {iter.idx[1], iter.idx[0], iter.idx[2]};
    const double *fin = gkyl_array_cfetch(in, gkyl_range_idx(range, idx_m));
    double *fout = gkyl_array_fetch(out, gkyl_range_idx(range, iter.idx));
    for (int m = 0; m < num_eq; ++m) {
      for (int k = 0; k < nb; ++k) {
        fout[comp[m] * nb + perm[k]] = fin[m * nb + k];
      }
    }
  }
}

// Diagonal mirror symmetry in 2x and 3x: random cells (random node states with e in [0.5, 1.5] and W |v| up to 3.7, whose slopes the limiter clips
// in many cells) and their images under the
// exchange of x and y give limited states that are images of each other to round-off: the limiter
// does not depend on the order of the directions.
static void
test_limiter_diagonal(int cdim)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis, ncomp = 4 * nb, perm[8];
  mirror_xy_perm(&basis, perm);
  struct lim_setup ls;
  lim_setup_init(&ls, cdim);
  struct gkyl_wv_eqn *eqn = mk_eqn(cdim);
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up =
    gkyl_dg_calc_sr_ultra_rel_fluid_vars_inew(&(struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp){
      .wv_eqn = eqn,
      .cbasis = &basis,
      .geom = ls.geom,
    });
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, ncomp, ls.local_ext.volume);
  struct gkyl_array *before = gkyl_array_new(GKYL_DOUBLE, ncomp, ls.local_ext.volume);
  struct gkyl_array *image = gkyl_array_new(GKYL_DOUBLE, ncomp, ls.local_ext.volume);
  struct gkyl_array *image_out = gkyl_array_new(GKYL_DOUBLE, ncomp, ls.local_ext.volume);
  uint64_t st = 29 + cdim;
  for (long i = 0; i < fluid->size; ++i) {
    double qn[4 * 8];
    for (int n = 0; n < nb; ++n) {
      double e = 0.5 + rnd(&st);
      double u[3] = {3.0 * (2.0 * rnd(&st) - 1.0), 2.0 * rnd(&st) - 1.0, rnd(&st) - 0.5};
      double w = sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
      double vel[3] = {u[0] / w, u[1] / w, u[2] / w}, q[4];
      gkyl_wv_sr_ultra_rel_euler_cons_vars(eqn, e, vel, q);
      for (int m = 0; m < 4; ++m) {
        qn[m * nb + n] = q[m];
      }
    }
    double *fluid_d = gkyl_array_fetch(fluid, i);
    for (int m = 0; m < 4; ++m) {
      to_modal[cdim - 1](&qn[m * nb], &fluid_d[m * nb]);
    }
  }
  gkyl_array_copy(before, fluid);
  mirror_xy(&ls.local_ext, 4, nb, perm, fluid, image);

  gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter(up, &ls.local, fluid);
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_limiter(up, &ls.local, image);
  mirror_xy(&ls.local_ext, 4, nb, perm, fluid, image_out);

  double max_diff = 0.0, max_change = 0.0, max_val = 0.0;
  int n_mixed = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ls.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&ls.local, iter.idx);
    const double *f = gkyl_array_cfetch(fluid, loc), *f0 = gkyl_array_cfetch(before, loc);
    const double *g = gkyl_array_cfetch(image, loc), *h = gkyl_array_cfetch(image_out, loc);
    for (int k = 0; k < ncomp; ++k) {
      max_diff = fmax(max_diff, fabs(g[k] - h[k]));
      max_change = fmax(max_change, fabs(f[k] - f0[k]));
      max_val = fmax(max_val, fabs(f0[k]));
    }
    // The coefficient after the slopes (xy) of S_x changed.
    n_mixed += f[nb + cdim + 1] != f0[nb + cdim + 1];
  }
  TEST_CHECK(max_change > 1.0e-2 * max_val);
  TEST_MSG("largest change by the limiter %g of the largest coefficient", max_change / max_val);
  TEST_CHECK(2 * n_mixed > ls.local.volume);
  TEST_MSG("xy coefficient of S_x changed in %d of %ld cells", n_mixed, ls.local.volume);
  TEST_CHECK(max_diff < 1.0e-14 * max_val);
  TEST_MSG("images differ by %g of the largest coefficient", max_diff / max_val);

  gkyl_array_release(fluid);
  gkyl_array_release(before);
  gkyl_array_release(image);
  gkyl_array_release(image_out);
  gkyl_dg_calc_sr_ultra_rel_fluid_vars_release(up);
  gkyl_wave_geom_release(ls.geom);
  gkyl_wv_eqn_release(eqn);
}

static void
test_limiter_diagonal_2x()
{
  test_limiter_diagonal(2);
}

static void
test_limiter_diagonal_3x()
{
  test_limiter_diagonal(3);
}

TEST_LIST = {
  {"prim_1x", test_prim_1x},
  {"prim_2x", test_prim_2x},
  {"prim_3x", test_prim_3x},
  {"positivity_1x", test_positivity_1x},
  {"positivity_2x", test_positivity_2x},
  {"positivity_3x", test_positivity_3x},
  {"positivity_inadmissible", test_positivity_inadmissible},
  {"limiter_1x", test_limiter_1x},
  {"limiter_2x", test_limiter_2x},
  {"limiter_3x", test_limiter_3x},
  {"limiter_mirror", test_limiter_mirror},
  {"limiter_diagonal_2x", test_limiter_diagonal_2x},
  {"limiter_diagonal_3x", test_limiter_diagonal_3x},
  {NULL, NULL}
};
