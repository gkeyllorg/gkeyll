// Tests of the SR Euler fluid-variables updater: the primitive variables at the interior
// Gauss-Legendre nodes, their output expansions, and the vertex positivity limiter.
#include <acutest.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_sr_fluid_vars.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_range.h>
#include <gkyl_wv_sr_euler.h>
#include <gkyl_wv_sr_euler_priv.h>

typedef void (*nodal_t)(const double *in, double *out);
static const nodal_t to_modal[3] = {
  dg_conf_nodal_conf_to_modal_1x_ser_p1, dg_conf_nodal_conf_to_modal_2x_ser_p1,
  dg_conf_nodal_conf_to_modal_3x_ser_p1
};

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
  // A different equation of state per dimension: Synge vdim 3, RC and ideal.
  enum gkyl_wv_sr_euler_eos eos[3] = {
    WV_SR_EULER_EOS_SYNGE, WV_SR_EULER_EOS_RC, WV_SR_EULER_EOS_IDEAL
  };
  return gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = eos[cdim - 1],
    .gas_gamma = 4.0 / 3.0,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
  });
}

// States built from primitive variables chosen at the nodes are recovered exactly: the node
// primitives [v, p, cs^2] and the output expansions [rho, v, p] at the nodes.
static void
test_prim(int cdim)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  struct gkyl_range range;
  int cells[3] = {3, 2, 2};
  gkyl_range_init_from_shape(&range, cdim, cells);

  struct gkyl_wv_eqn *eqn = mk_eqn(cdim);
  const struct sr_euler_eos *eos = &container_of(eqn, struct wv_sr_euler, eqn)->eos;
  struct gkyl_dg_calc_sr_fluid_vars *up = gkyl_dg_calc_sr_fluid_vars_inew(
    &(struct gkyl_dg_calc_sr_fluid_vars_inp){.wv_eqn = eqn, .cbasis = &basis}
  );
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 5 * nb, range.volume);
  struct gkyl_array *prim = gkyl_array_new(GKYL_DOUBLE, 5 * nb, range.volume);
  struct gkyl_array *prim_out = gkyl_array_new(GKYL_DOUBLE, 5 * nb, range.volume);
  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, 7 * nb, range.volume);

  // Node primitives: rho in [0.5, 1.5], Theta from 1e-3 to 10, |u| up to 10.
  uint64_t st = 7;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range, iter.idx);
    double *ref_d = gkyl_array_fetch(ref, loc);
    double qn[5 * 8];
    for (int n = 0; n < nb; ++n) {
      double rho = 0.5 + rnd(&st), theta = pow(10.0, -3.0 + 4.0 * rnd(&st));
      double u[3] = {10.0 * (2.0 * rnd(&st) - 1.0), rnd(&st) - 0.5, 3.0 * (rnd(&st) - 0.5)};
      double q[5];
      gkyl_wv_sr_euler_cons_vars(eqn, rho, theta, u, q);
      for (int m = 0; m < 5; ++m) {
        qn[m * nb + n] = q[m];
      }
      double hm1, dh;
      sr_euler_eos_hm1_dh(eos, theta, &hm1, &dh);
      double w = sqrt(1.0 + u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
      ref_d[n] = rho;
      for (int c = 0; c < 3; ++c) {
        ref_d[(1 + c) * nb + n] = u[c] / w;
      }
      ref_d[4 * nb + n] = rho * theta;
      ref_d[5 * nb + n] = sr_euler_cs2(theta, 1.0 + hm1, dh);
    }
    double *fluid_d = gkyl_array_fetch(fluid, loc);
    for (int m = 0; m < 5; ++m) {
      to_modal[cdim - 1](&qn[m * nb], &fluid_d[m * nb]);
    }
  }

  gkyl_dg_calc_sr_fluid_vars_advance(up, &range, fluid, prim);
  gkyl_dg_calc_sr_fluid_vars_prim_out(up, &range, fluid, prim_out);

  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range, iter.idx);
    const double *ref_d = gkyl_array_cfetch(ref, loc);
    const double *prim_d = gkyl_array_cfetch(prim, loc);
    const double *prim_out_d = gkyl_array_cfetch(prim_out, loc);
    for (int n = 0; n < nb; ++n) {
      // Node primitives [v_x, v_y, v_z, p, cs^2].
      for (int c = 0; c < 3; ++c) {
        TEST_CHECK(fabs(prim_d[c * nb + n] - ref_d[(1 + c) * nb + n]) < 1.0e-12);
      }
      TEST_CHECK(gkyl_compare(prim_d[3 * nb + n], ref_d[4 * nb + n], 1.0e-9));
      TEST_CHECK(gkyl_compare(prim_d[4 * nb + n], ref_d[5 * nb + n], 1.0e-9));
      // Output expansions [rho, v_x, v_y, v_z, p] evaluated at the node.
      double z[3];
      node_coord(cdim, n, z);
      TEST_CHECK(gkyl_compare(basis.eval_expand(z, &prim_out_d[0]), ref_d[n], 1.0e-9));
      for (int c = 0; c < 3; ++c) {
        double v = basis.eval_expand(z, &prim_out_d[(1 + c) * nb]);
        TEST_CHECK(fabs(v - ref_d[(1 + c) * nb + n]) < 1.0e-12);
      }
      TEST_CHECK(gkyl_compare(basis.eval_expand(z, &prim_out_d[4 * nb]), ref_d[4 * nb + n], 1.0e-9)
      );
    }
  }

  gkyl_array_release(fluid);
  gkyl_array_release(prim);
  gkyl_array_release(prim_out);
  gkyl_array_release(ref);
  gkyl_dg_calc_sr_fluid_vars_release(up);
  gkyl_wv_eqn_release(eqn);
}

// Values of the five components of an expansion at vertex v (bit d of v: upper side of d).
static void
vertex_state(const struct gkyl_basis *basis, int cdim, int v, const double *f, double *u)
{
  double z[3];
  for (int d = 0; d < cdim; ++d) {
    z[d] = (v >> d) & 1 ? 1.0 : -1.0;
  }
  for (int m = 0; m < 5; ++m) {
    u[m] = basis->eval_expand(z, &f[m * basis->num_basis]);
  }
}

// Vertex limiter on random cells with slopes up to 60% of the averages: vertex D and q at or
// above their floors, cell averages unchanged, admissible cells untouched, and the q step at the
// exact limiting factor (bisection after the D step).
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
  struct gkyl_dg_calc_sr_fluid_vars *up = gkyl_dg_calc_sr_fluid_vars_inew(
    &(struct gkyl_dg_calc_sr_fluid_vars_inp){.wv_eqn = eqn, .cbasis = &basis}
  );
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 5 * nb, range.volume);
  struct gkyl_array *fluid_in = gkyl_array_new(GKYL_DOUBLE, 5 * nb, range.volume);

  double norm = pow(2.0, 0.5 * cdim), eps = 1.0e-2;
  uint64_t st = 11;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    double *f = gkyl_array_fetch(fluid, gkyl_range_idx(&range, iter.idx));
    double rho = 0.5 + rnd(&st), theta = 0.05 + 2.0 * rnd(&st);
    double u[3] = {2.0 * rnd(&st) - 1.0, 2.0 * rnd(&st) - 1.0, rnd(&st) - 0.5};
    double q0[5];
    gkyl_wv_sr_euler_cons_vars(eqn, rho, theta, u, q0);
    for (int m = 0; m < 5; ++m) {
      f[m * nb] = q0[m] * norm;
      double scale = fabs(q0[m] + (m == 0 || m == 4 ? 0.0 : q0[4]));
      for (int k = 1; k < nb; ++k) {
        f[m * nb + k] = 0.6 * (2.0 * rnd(&st) - 1.0) * scale * norm;
      }
    }
  }
  gkyl_array_copy(fluid_in, fluid);

  gkyl_dg_calc_sr_fluid_vars_positivity(up, &range, eps, fluid);

  int num_limited = 0;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&range, iter.idx);
    const double *g = gkyl_array_cfetch(fluid, loc);
    const double *f = gkyl_array_cfetch(fluid_in, loc);
    double avg[5];
    for (int m = 0; m < 5; ++m) {
      TEST_CHECK(g[m * nb] == f[m * nb]);
      avg[m] = f[m * nb] / norm;
    }
    double q_avg = sr_euler_q(avg);

    // Was the cell admissible at its vertices before the limiter?
    double dmin = DBL_MAX, qmin = DBL_MAX;
    for (int v = 0; v < nv; ++v) {
      double uv[5];
      vertex_state(&basis, cdim, v, f, uv);
      dmin = fmin(dmin, uv[0]);
      qmin = fmin(qmin, sr_euler_q(uv));
    }
    bool admissible = dmin >= eps * avg[0] && qmin >= eps * q_avg;
    for (int k = 0; admissible && k < 5 * nb; ++k) {
      TEST_CHECK(g[k] == f[k]);
    }
    num_limited += !admissible;

    // Vertex floors after the limiter; q of a vertex is known to about 64 DBL_EPSILON E.
    for (int v = 0; v < nv; ++v) {
      double uv[5];
      vertex_state(&basis, cdim, v, g, uv);
      TEST_CHECK(uv[0] >= eps * avg[0] * (1.0 - 1.0e-12));
      TEST_CHECK(sr_euler_q(uv) + 64.0 * DBL_EPSILON * (uv[4] + uv[0]) >= eps * q_avg);
    }

    // The q step: the factor of the energy slopes after the D step equals the largest common
    // factor that keeps the vertex q at the floor.
    double th_d = 1.0;
    for (int v = 0; v < nv; ++v) {
      double uv[5];
      vertex_state(&basis, cdim, v, f, uv);
      if (uv[0] < eps * avg[0]) {
        th_d = fmin(th_d, (avg[0] - eps * avg[0]) / (avg[0] - uv[0]));
      }
    }
    double fd[40];
    for (int k = 0; k < 5 * nb; ++k) {
      fd[k] = (k < nb && k % nb != 0) ? th_d * f[k] : f[k];
    }
    double qmin_d = DBL_MAX;
    for (int v = 0; v < nv; ++v) {
      double uv[5];
      vertex_state(&basis, cdim, v, fd, uv);
      qmin_d = fmin(qmin_d, sr_euler_q(uv));
    }
    if (qmin_d < eps * q_avg) {
      double lo = 0.0, hi = 1.0;
      for (int it = 0; it < 80; ++it) {
        double t = 0.5 * (lo + hi), qt = DBL_MAX;
        for (int v = 0; v < nv; ++v) {
          double ft[40], uv[5];
          for (int k = 0; k < 5 * nb; ++k) {
            ft[k] = k % nb == 0 ? fd[k] : t * fd[k];
          }
          vertex_state(&basis, cdim, v, ft, uv);
          qt = fmin(qt, sr_euler_q(uv));
        }
        if (qt >= eps * q_avg) {
          lo = t;
        } else {
          hi = t;
        }
      }
      double th = g[4 * nb + 1] / fd[4 * nb + 1];
      TEST_CHECK(fabs(th - lo) < 1.0e-12);
      TEST_MSG("cell %d: theta %.16g, exact %.16g", iter.idx[0], th, lo);
    }
  }
  // Most cells need the limiter at this slope size.
  TEST_CHECK(num_limited > 100);

  gkyl_array_release(fluid);
  gkyl_array_release(fluid_in);
  gkyl_dg_calc_sr_fluid_vars_release(up);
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
  {NULL, NULL}
};
