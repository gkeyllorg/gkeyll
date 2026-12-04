// Tests of the SR Euler fluid-variables updater: the primitive variables at the interior
// Gauss-Legendre nodes, their output expansions, and the vertex positivity limiter.
#include <acutest.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_sr_fluid_vars.h>
#include <gkyl_dg_calc_sr_fluid_vars_priv.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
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

// Random admissible states at the nodes of every cell of an array [D, S, tau].
static void
fill_random_states(
  const struct gkyl_wv_eqn *eqn, int cdim, int nb, uint64_t *st, struct gkyl_array *fluid
)
{
  for (long i = 0; i < fluid->size; ++i) {
    double qn[5 * 8];
    for (int n = 0; n < nb; ++n) {
      double rho = 0.5 + rnd(st), theta = pow(10.0, -3.0 + 4.0 * rnd(st));
      double u[3] = {2.0 * (2.0 * rnd(st) - 1.0), rnd(st) - 0.5, 3.0 * (rnd(st) - 0.5)};
      double q[5];
      gkyl_wv_sr_euler_cons_vars(eqn, rho, theta, u, q);
      for (int m = 0; m < 5; ++m) {
        qn[m * nb + n] = q[m];
      }
    }
    double *fluid_d = gkyl_array_fetch(fluid, i);
    for (int m = 0; m < 5; ++m) {
      to_modal[cdim - 1](&qn[m * nb], &fluid_d[m * nb]);
    }
  }
}

// The ghost cells of an inflow boundary: at every node the rest-frame density and the
// temperature of the held state and the four-velocity of the same node of the boundary cell (the
// recovery of the primitive variables is exact to 1e-9 of the pressure); the interior is not
// touched. use_gpu: the updater and its arrays are on the device.
static void
test_bc_inflow(int cdim, bool use_gpu)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {4, 3, 2}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  enum gkyl_wv_sr_euler_eos eos_type[2] = {WV_SR_EULER_EOS_RC, WV_SR_EULER_EOS_SYNGE};
  for (int e = 0; e < 2; ++e) {
    struct gkyl_wv_sr_euler_inp eqn_inp = {
      .eos = eos_type[e],
      .gas_gamma = 5.0 / 3.0,
      .vdim = 3,
      .rp_type = WV_SR_EULER_RP_HLLC,
      .use_gpu = false,
    };
    // the equation of the host, for the states and the checks, and that of the updater
    struct gkyl_wv_eqn *eqn = gkyl_wv_sr_euler_inew(&eqn_inp);
    eqn_inp.use_gpu = use_gpu;
    struct gkyl_wv_eqn *eqn_run = gkyl_wv_sr_euler_inew(&eqn_inp);
    struct gkyl_dg_calc_sr_fluid_vars *up =
      gkyl_dg_calc_sr_fluid_vars_inew(&(struct gkyl_dg_calc_sr_fluid_vars_inp){
        .wv_eqn = eqn_run,
        .cbasis = &basis,
        .use_gpu = use_gpu,
      });
    struct gkyl_dg_calc_sr_fluid_vars *up_ho = gkyl_dg_calc_sr_fluid_vars_inew(
      &(struct gkyl_dg_calc_sr_fluid_vars_inp){.wv_eqn = eqn, .cbasis = &basis, .use_gpu = false}
    );

    struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 5 * nb, local_ext.volume);
    struct gkyl_array *fixed = gkyl_array_new(GKYL_DOUBLE, 5 * nb, local_ext.volume);
    struct gkyl_array *before = gkyl_array_new(GKYL_DOUBLE, 5 * nb, local_ext.volume);
    uint64_t st = 101 + 7 * cdim + e;
    fill_random_states(eqn, cdim, nb, &st, fluid);
    fill_random_states(eqn, cdim, nb, &st, fixed);
    gkyl_array_copy(before, fluid);
    struct gkyl_array *fluid_run = fluid, *fixed_run = fixed;
#ifdef GKYL_HAVE_CUDA
    if (use_gpu) {
      fluid_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nb, local_ext.volume);
      fixed_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nb, local_ext.volume);
      gkyl_array_copy(fluid_run, fluid);
      gkyl_array_copy(fixed_run, fixed);
    }
#endif

    double max_err = 0.0, max_interior = 0.0;
    for (int dir = 0; dir < cdim; ++dir) {
      for (int edge = 0; edge < 2; ++edge) {
        struct gkyl_range skin_r, ghost_r;
        gkyl_skin_ghost_ranges(
          &skin_r, &ghost_r, dir, edge == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE, &local_ext, ghost
        );
        // every edge starts from the same state
        gkyl_array_copy(fluid_run, before);
        gkyl_dg_calc_sr_fluid_vars_bc_inflow(
          up, dir, edge == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE, &ghost_r, fixed_run, fluid_run
        );
        gkyl_array_copy(fluid, fluid_run);

        struct gkyl_range_iter iter;
        gkyl_range_iter_init(&iter, &ghost_r);
        while (gkyl_range_iter_next(&iter)) {
          int idx_skin[GKYL_MAX_DIM];
          for (int d = 0; d < cdim; ++d) {
            idx_skin[d] = iter.idx[d];
          }
          idx_skin[dir] += edge == 0 ? 1 : -1;
          long loc = gkyl_range_idx(&local_ext, iter.idx);
          double qn[5 * 8];
          struct sr_euler_prim prim_ghost[8], prim_fixed[8], prim_skin[8];
          sr_fluid_vars_cell_prim(up_ho, gkyl_array_cfetch(fluid, loc), qn, prim_ghost);
          sr_fluid_vars_cell_prim(up_ho, gkyl_array_cfetch(fixed, loc), qn, prim_fixed);
          sr_fluid_vars_cell_prim(
            up_ho, gkyl_array_cfetch(before, gkyl_range_idx(&local_ext, idx_skin)), qn, prim_skin
          );
          for (int n = 0; n < nb; ++n) {
            max_err = fmax(max_err, fabs(prim_ghost[n].rho / prim_fixed[n].rho - 1.0));
            max_err = fmax(max_err, fabs(prim_ghost[n].theta / prim_fixed[n].theta - 1.0));
            for (int c = 0; c < 3; ++c) {
              max_err =
                fmax(max_err, fabs(prim_ghost[n].u[c] - prim_skin[n].u[c]) / prim_skin[n].w);
            }
          }
        }
        gkyl_range_iter_init(&iter, &local);
        while (gkyl_range_iter_next(&iter)) {
          long loc = gkyl_range_idx(&local_ext, iter.idx);
          const double *now_d = gkyl_array_cfetch(fluid, loc);
          const double *before_d = gkyl_array_cfetch(before, loc);
          for (int k = 0; k < 5 * nb; ++k) {
            max_interior = fmax(max_interior, fabs(now_d[k] - before_d[k]));
          }
        }
      }
    }
    TEST_CHECK(max_err < 1.0e-7);
    TEST_MSG("%dx, equation of state %d: ghost primitives off by %.3e", cdim, e, max_err);
    TEST_CHECK(max_interior == 0.0);
    TEST_MSG("%dx, equation of state %d: interior changed by %.3e", cdim, e, max_interior);

#ifdef GKYL_HAVE_CUDA
    if (use_gpu) {
      gkyl_array_release(fluid_run);
      gkyl_array_release(fixed_run);
    }
#endif
    gkyl_array_release(fluid);
    gkyl_array_release(fixed);
    gkyl_array_release(before);
    gkyl_dg_calc_sr_fluid_vars_release(up);
    gkyl_dg_calc_sr_fluid_vars_release(up_ho);
    gkyl_wv_eqn_release(eqn);
    gkyl_wv_eqn_release(eqn_run);
  }
}

// The ghost cells of an open boundary: a boundary cell whose mean momentum along the normal
// points into the domain gets the ghost cell of the inflow boundary (the held density and
// temperature with the four-velocity of the boundary cell at every node); any other boundary cell
// is copied; the interior is not touched. use_gpu: the updater and its arrays are on the device.
static void
test_bc_open(int cdim, bool use_gpu)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {4, 3, 2}, ghost[3] = {1, 1, 1};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_wv_sr_euler_inp eqn_inp = {
    .eos = WV_SR_EULER_EOS_RC,
    .gas_gamma = 5.0 / 3.0,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
    .use_gpu = false,
  };
  struct gkyl_wv_eqn *eqn = gkyl_wv_sr_euler_inew(&eqn_inp);
  eqn_inp.use_gpu = use_gpu;
  struct gkyl_wv_eqn *eqn_run = gkyl_wv_sr_euler_inew(&eqn_inp);
  struct gkyl_dg_calc_sr_fluid_vars *up =
    gkyl_dg_calc_sr_fluid_vars_inew(&(struct gkyl_dg_calc_sr_fluid_vars_inp){
      .wv_eqn = eqn_run,
      .cbasis = &basis,
      .use_gpu = use_gpu,
    });
  struct gkyl_dg_calc_sr_fluid_vars *up_ho = gkyl_dg_calc_sr_fluid_vars_inew(
    &(struct gkyl_dg_calc_sr_fluid_vars_inp){.wv_eqn = eqn, .cbasis = &basis, .use_gpu = false}
  );

  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 5 * nb, local_ext.volume);
  struct gkyl_array *held = gkyl_array_new(GKYL_DOUBLE, 5 * nb, local_ext.volume);
  struct gkyl_array *before = gkyl_array_new(GKYL_DOUBLE, 5 * nb, local_ext.volume);
  uint64_t st = 211 + 7 * cdim;
  fill_random_states(eqn, cdim, nb, &st, fluid);
  fill_random_states(eqn, cdim, nb, &st, held);
  gkyl_array_copy(before, fluid);
  struct gkyl_array *fluid_run = fluid, *held_run = held;
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    fluid_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nb, local_ext.volume);
    held_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nb, local_ext.volume);
    gkyl_array_copy(held_run, held);
  }
#endif

  double max_err = 0.0, max_copy = 0.0, max_interior = 0.0;
  int num_in = 0, num_out = 0;
  // every boundary is done twice, the second time with the momentum of every cell reversed, so
  // that each boundary cell is an inflow cell in one and an outflow cell in the other
  for (int side = 0; side < 2 * cdim * 2; ++side) {
    int dir = (side / 2) % cdim, edge = side % 2;
    if (side == 2 * cdim) {
      for (long loc = 0; loc < local_ext.volume; ++loc) {
        double *before_d = gkyl_array_fetch(before, loc);
        for (int k = nb; k < 4 * nb; ++k) {
          before_d[k] = -before_d[k];
        }
      }
    }
    {
      struct gkyl_range skin_r, ghost_r;
      gkyl_skin_ghost_ranges(
        &skin_r, &ghost_r, dir, edge == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE, &local_ext, ghost
      );
      int sign = edge == 0 ? -1 : 1;
      gkyl_array_copy(fluid_run, before);
      gkyl_dg_calc_sr_fluid_vars_bc_open(
        up, dir, edge == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE, &ghost_r, held_run, fluid_run
      );
      gkyl_array_copy(fluid, fluid_run);

      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &ghost_r);
      while (gkyl_range_iter_next(&iter)) {
        int idx_skin[GKYL_MAX_DIM];
        for (int d = 0; d < cdim; ++d) {
          idx_skin[d] = iter.idx[d];
        }
        idx_skin[dir] -= sign;
        long loc = gkyl_range_idx(&local_ext, iter.idx);
        const double *ghost_d = gkyl_array_cfetch(fluid, loc);
        const double *skin_d = gkyl_array_cfetch(before, gkyl_range_idx(&local_ext, idx_skin));
        bool is_inflow = sign * skin_d[(1 + dir) * nb] < 0.0;
        num_in += is_inflow ? 1 : 0;
        num_out += is_inflow ? 0 : 1;
        if (!is_inflow) {
          for (int k = 0; k < 5 * nb; ++k) {
            max_copy = fmax(max_copy, fabs(ghost_d[k] - skin_d[k]));
          }
          continue;
        }
        double qn[5 * 8];
        struct sr_euler_prim prim_ghost[8], prim_held[8], prim_skin[8];
        sr_fluid_vars_cell_prim(up_ho, ghost_d, qn, prim_ghost);
        sr_fluid_vars_cell_prim(up_ho, gkyl_array_cfetch(held, loc), qn, prim_held);
        sr_fluid_vars_cell_prim(up_ho, skin_d, qn, prim_skin);
        for (int n = 0; n < nb; ++n) {
          max_err = fmax(max_err, fabs(prim_ghost[n].rho / prim_held[n].rho - 1.0));
          max_err = fmax(max_err, fabs(prim_ghost[n].theta / prim_held[n].theta - 1.0));
          for (int c = 0; c < 3; ++c) {
            max_err = fmax(max_err, fabs(prim_ghost[n].u[c] - prim_skin[n].u[c]) / prim_skin[n].w);
          }
        }
      }
      gkyl_range_iter_init(&iter, &local);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&local_ext, iter.idx);
        const double *now_d = gkyl_array_cfetch(fluid, loc);
        const double *before_d = gkyl_array_cfetch(before, loc);
        for (int k = 0; k < 5 * nb; ++k) {
          max_interior = fmax(max_interior, fabs(now_d[k] - before_d[k]));
        }
      }
    }
  }
  TEST_CHECK(max_err < 1.0e-7);
  TEST_MSG("%dx: ghost primitives of the inflow cells off by %.3e", cdim, max_err);
  TEST_CHECK(max_copy == 0.0);
  TEST_MSG("%dx: ghost cells of the outflow cells differ from the copy by %.3e", cdim, max_copy);
  TEST_CHECK(max_interior == 0.0);
  TEST_MSG("%dx: interior changed by %.3e", cdim, max_interior);
  // every boundary cell took each branch once
  TEST_CHECK(num_in == num_out && num_in > 0);

#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    gkyl_array_release(fluid_run);
    gkyl_array_release(held_run);
  }
#endif
  gkyl_array_release(fluid);
  gkyl_array_release(held);
  gkyl_array_release(before);
  gkyl_dg_calc_sr_fluid_vars_release(up);
  gkyl_dg_calc_sr_fluid_vars_release(up_ho);
  gkyl_wv_eqn_release(eqn);
  gkyl_wv_eqn_release(eqn_run);
}

static void
test_bc_open_1x()
{
  test_bc_open(1, false);
}

static void
test_bc_open_2x()
{
  test_bc_open(2, false);
}

static void
test_bc_open_3x()
{
  test_bc_open(3, false);
}

static void
test_bc_inflow_1x()
{
  test_bc_inflow(1, false);
}

static void
test_bc_inflow_2x()
{
  test_bc_inflow(2, false);
}

static void
test_bc_inflow_3x()
{
  test_bc_inflow(3, false);
}

#ifdef GKYL_HAVE_CUDA

static void
test_bc_inflow_device_2x()
{
  test_bc_inflow(2, true);
}

static void
test_bc_inflow_device_3x()
{
  test_bc_inflow(3, true);
}

static void
test_bc_open_device_2x()
{
  test_bc_open(2, true);
}

static void
test_bc_open_device_3x()
{
  test_bc_open(3, true);
}

#endif

#ifdef GKYL_HAVE_CUDA

// The largest difference between a host array and a device array, against the largest value. The
// recovery of the primitive variables is an iteration, exact to 1e-9 of the pressure (test_prim),
// so the two agree to a part of that and not to round-off.
static void
check_host_dev(
  const char *name, int cdim, int eos, const struct gkyl_array *arr_ho,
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
  TEST_CHECK(max_diff <= 1e-10 * max_val);
  TEST_MSG(
    "%dx, equation of state %d, %s: device differs from host by %g (largest value %g)", cdim, eos,
    name, max_diff, max_val
  );
  gkyl_array_release(arr_dev_ho);
}

// The updater on the device against the host for every equation of state (the Synge gas in one
// and three velocity dimensions reads its tables from device memory): the node primitives, the
// output expansions, the positivity limiter on states whose slopes are too steep, the explicit
// Lorentz force with its rate, and the mass flux.
static void
test_device(int cdim)
{
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, 1);
  int nb = basis.num_basis;
  struct gkyl_range range;
  int cells[3] = {5, 3, 2};
  gkyl_range_init_from_shape(&range, cdim, cells);

  enum gkyl_wv_sr_euler_eos eos_type[5] = {
    WV_SR_EULER_EOS_IDEAL, WV_SR_EULER_EOS_RC, WV_SR_EULER_EOS_SYNGE, WV_SR_EULER_EOS_SYNGE,
    WV_SR_EULER_EOS_SYNGE
  };
  int eos_vdim[5] = {3, 3, 1, 2, 3};
  for (int e = 0; e < 5; ++e) {
    struct gkyl_wv_sr_euler_inp eqn_inp = {
      .eos = eos_type[e],
      .gas_gamma = 4.0 / 3.0,
      .vdim = eos_vdim[e],
      .rp_type = WV_SR_EULER_RP_HLLC,
      .use_gpu = false,
    };
    struct gkyl_wv_eqn *eqn = gkyl_wv_sr_euler_inew(&eqn_inp);
    eqn_inp.use_gpu = true;
    struct gkyl_wv_eqn *eqn_dev = gkyl_wv_sr_euler_inew(&eqn_inp);
    struct gkyl_dg_calc_sr_fluid_vars *up = gkyl_dg_calc_sr_fluid_vars_inew(
      &(struct gkyl_dg_calc_sr_fluid_vars_inp){.wv_eqn = eqn, .cbasis = &basis, .use_gpu = false}
    );
    struct gkyl_dg_calc_sr_fluid_vars *up_dev = gkyl_dg_calc_sr_fluid_vars_inew(
      &(struct gkyl_dg_calc_sr_fluid_vars_inp){.wv_eqn = eqn_dev, .cbasis = &basis, .use_gpu = true}
    );

    // host arrays [0] and device arrays [1]
    struct gkyl_array *fluid[2], *prim[2], *prim_out[2], *steep[2];
    fluid[0] = gkyl_array_new(GKYL_DOUBLE, 5 * nb, range.volume);
    steep[0] = gkyl_array_new(GKYL_DOUBLE, 5 * nb, range.volume);
    // Node primitives: rho in [0.5, 1.5], Theta from 1e-3 to 10, |u| up to 10.
    uint64_t st = 11 + e;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &range);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&range, iter.idx);
      double qn[5 * 8];
      for (int n = 0; n < nb; ++n) {
        double rho = 0.5 + rnd(&st), theta = pow(10.0, -3.0 + 4.0 * rnd(&st));
        double u[3] = {10.0 * (2.0 * rnd(&st) - 1.0), rnd(&st) - 0.5, 3.0 * (rnd(&st) - 0.5)};
        double q[5];
        gkyl_wv_sr_euler_cons_vars(eqn, rho, theta, u, q);
        for (int m = 0; m < 5; ++m) {
          qn[m * nb + n] = q[m];
        }
      }
      double *fluid_d = gkyl_array_fetch(fluid[0], loc), *steep_d = gkyl_array_fetch(steep[0], loc);
      for (int m = 0; m < 5; ++m) {
        to_modal[cdim - 1](&qn[m * nb], &fluid_d[m * nb]);
        // the same averages with slopes four times as steep
        for (int k = 0; k < nb; ++k) {
          steep_d[m * nb + k] = (k == 0 ? 1.0 : 4.0) * fluid_d[m * nb + k];
        }
      }
    }
    fluid[1] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nb, range.volume);
    steep[1] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nb, range.volume);
    gkyl_array_copy(fluid[1], fluid[0]);
    gkyl_array_copy(steep[1], steep[0]);
    struct gkyl_array *steep_before = gkyl_array_new(GKYL_DOUBLE, 5 * nb, range.volume);
    gkyl_array_copy(steep_before, steep[0]);
    const struct gkyl_dg_calc_sr_fluid_vars *ups[2] = {up, up_dev};
    for (int w = 0; w < 2; ++w) {
      prim[w] = w == 0 ? gkyl_array_new(GKYL_DOUBLE, 5 * nb, range.volume) :
                         gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nb, range.volume);
      prim_out[w] = w == 0 ? gkyl_array_new(GKYL_DOUBLE, 5 * nb, range.volume) :
                             gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nb, range.volume);
      gkyl_dg_calc_sr_fluid_vars_advance(ups[w], &range, fluid[w], prim[w]);
      gkyl_dg_calc_sr_fluid_vars_prim_out(ups[w], &range, fluid[w], prim_out[w]);
      gkyl_dg_calc_sr_fluid_vars_positivity(ups[w], &range, 1.0e-2, steep[w]);
    }
    check_host_dev("node primitives", cdim, e, prim[0], prim[1]);
    check_host_dev("output expansions", cdim, e, prim_out[0], prim_out[1]);
    check_host_dev("limited state", cdim, e, steep[0], steep[1]);
    // the explicit Lorentz force with its rate, and the mass flux
    struct gkyl_array *qmem[2], *omega_p_sq[2], *cflrate[2], *rhs[2], *mass_flux[2];
    qmem[0] = gkyl_array_new(GKYL_DOUBLE, 6 * nb, range.volume);
    omega_p_sq[0] = gkyl_array_new(GKYL_DOUBLE, 1, range.volume);
    for (long i = 0; i < range.volume; ++i) {
      double *qmem_d = gkyl_array_fetch(qmem[0], i), *omega_d = gkyl_array_fetch(omega_p_sq[0], i);
      for (int k = 0; k < 6 * nb; ++k) {
        qmem_d[k] = (k % nb == 0 ? 2.0 : 0.2) * (rnd(&st) - 0.5);
      }
      omega_d[0] = 0.5 + rnd(&st);
    }
    for (int w = 0; w < 2; ++w) {
      if (w == 1) {
        qmem[1] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 6 * nb, range.volume);
        omega_p_sq[1] = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, range.volume);
        gkyl_array_copy(qmem[1], qmem[0]);
        gkyl_array_copy(omega_p_sq[1], omega_p_sq[0]);
      }
      cflrate[w] = w == 0 ? gkyl_array_new(GKYL_DOUBLE, 1, range.volume) :
                            gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, range.volume);
      rhs[w] = w == 0 ? gkyl_array_new(GKYL_DOUBLE, 5 * nb, range.volume) :
                        gkyl_array_cu_dev_new(GKYL_DOUBLE, 5 * nb, range.volume);
      mass_flux[w] = w == 0 ? gkyl_array_new(GKYL_DOUBLE, 3 * nb, range.volume) :
                              gkyl_array_cu_dev_new(GKYL_DOUBLE, 3 * nb, range.volume);
      gkyl_array_clear(cflrate[w], 0.0);
      gkyl_array_clear(rhs[w], 0.0);
      gkyl_dg_calc_sr_fluid_vars_em_source(
        ups[w], &range, qmem[w], omega_p_sq[w], fluid[w], prim[w], cflrate[w], rhs[w]
      );
      gkyl_dg_calc_sr_fluid_vars_mass_flux(ups[w], &range, fluid[w], prim[w], mass_flux[w]);
    }
    check_host_dev("Lorentz force", cdim, e, rhs[0], rhs[1]);
    check_host_dev("rate of the Lorentz force", cdim, e, cflrate[0], cflrate[1]);
    check_host_dev("mass flux", cdim, e, mass_flux[0], mass_flux[1]);
    for (int w = 0; w < 2; ++w) {
      gkyl_array_release(qmem[w]);
      gkyl_array_release(omega_p_sq[w]);
      gkyl_array_release(cflrate[w]);
      gkyl_array_release(rhs[w]);
      gkyl_array_release(mass_flux[w]);
    }
    // the limiter acted
    double max_change = 0.0;
    for (long i = 0; i < steep_before->size; ++i) {
      const double *a = gkyl_array_cfetch(steep_before, i), *b = gkyl_array_cfetch(steep[0], i);
      for (int k = 0; k < 5 * nb; ++k) {
        max_change = fmax(max_change, fabs(a[k] - b[k]));
      }
    }
    TEST_CHECK(max_change > 1.0e-3);

    for (int w = 0; w < 2; ++w) {
      gkyl_array_release(fluid[w]);
      gkyl_array_release(steep[w]);
      gkyl_array_release(prim[w]);
      gkyl_array_release(prim_out[w]);
    }
    gkyl_array_release(steep_before);
    gkyl_dg_calc_sr_fluid_vars_release(up);
    gkyl_dg_calc_sr_fluid_vars_release(up_dev);
    gkyl_wv_eqn_release(eqn);
    gkyl_wv_eqn_release(eqn_dev);
  }
}

static void
test_device_1x()
{
  test_device(1);
}

static void
test_device_2x()
{
  test_device(2);
}

static void
test_device_3x()
{
  test_device(3);
}

#endif

TEST_LIST = {
  {"prim_1x", test_prim_1x},
  {"prim_2x", test_prim_2x},
  {"prim_3x", test_prim_3x},
  {"positivity_1x", test_positivity_1x},
  {"positivity_2x", test_positivity_2x},
  {"positivity_3x", test_positivity_3x},
  {"bc_inflow_1x", test_bc_inflow_1x},
  {"bc_inflow_2x", test_bc_inflow_2x},
  {"bc_inflow_3x", test_bc_inflow_3x},
  {"bc_open_1x", test_bc_open_1x},
  {"bc_open_2x", test_bc_open_2x},
  {"bc_open_3x", test_bc_open_3x},
#ifdef GKYL_HAVE_CUDA
  {"bc_inflow_device_2x", test_bc_inflow_device_2x},
  {"bc_inflow_device_3x", test_bc_inflow_device_3x},
  {"bc_open_device_2x", test_bc_open_device_2x},
  {"bc_open_device_3x", test_bc_open_device_3x},
  {"device_1x", test_device_1x},
  {"device_2x", test_device_2x},
  {"device_3x", test_device_3x},
#endif
  {NULL, NULL}
};
