// Tests of the fluid-variables updater of the SR Euler equations of an ultra-relativistic gas: the
// primitive variables at the interior Gauss-Legendre nodes, their output expansions, and the
// vertex positivity limiter.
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

TEST_LIST = {
  {"prim_1x", test_prim_1x},
  {"prim_2x", test_prim_2x},
  {"prim_3x", test_prim_3x},
  {"positivity_1x", test_positivity_1x},
  {"positivity_2x", test_positivity_2x},
  {"positivity_3x", test_positivity_3x},
  {"positivity_inadmissible", test_positivity_inadmissible},
  {NULL, NULL}
};
