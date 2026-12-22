// Tests of the fluid-variables updater of the SR Euler equations of an ultra-relativistic gas: the
// primitive variables at the interior Gauss-Legendre nodes and their output expansions.
#include <acutest.h>

#include <math.h>
#include <stdint.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_calc_sr_ultra_rel_fluid_vars.h>
#include <gkyl_dg_calc_sr_ultra_rel_fluid_vars_priv.h>
#include <gkyl_dg_conf_nodal_kernels.h>
#include <gkyl_dg_metric_records.h>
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

// Records of the identity map of a grid of the cells of range (one entry shared by all cells),
// on the device with use_gpu.
static struct gkyl_dg_metric_records *
identity_records(const struct gkyl_basis *basis, const struct gkyl_range *range, bool use_gpu)
{
  int cdim = basis->ndim, cells[3];
  double lower[3] = {0.0, 0.0, 0.0}, upper[3] = {1.0, 1.0, 1.0};
  for (int d = 0; d < cdim; ++d) {
    cells[d] = range->upper[d] - range->lower[d] + 1;
  }
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  return gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
    .grid = &grid,
    .conf_basis = basis,
    .range = range,
    .use_gpu = use_gpu,
  });
}

static struct gkyl_wv_eqn *
mk_eqn(int cdim)
{
  return gkyl_wv_sr_ultra_rel_euler_inew(&(struct gkyl_wv_sr_ultra_rel_euler_inp){
    .gas_gamma = gas_gammas[cdim - 1],
    .rp_type = WV_SR_ULTRA_REL_EULER_RP_HLLC,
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
  struct gkyl_dg_metric_records *rec = identity_records(&basis, &range, false);
  struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *up =
    gkyl_dg_calc_sr_ultra_rel_fluid_vars_inew(&(struct gkyl_dg_calc_sr_ultra_rel_fluid_vars_inp){
      .wv_eqn = eqn,
      .cbasis = &basis,
      .records = rec,
    });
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
  gkyl_dg_metric_records_release(rec);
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

TEST_LIST =
  {{"prim_1x", test_prim_1x}, {"prim_2x", test_prim_2x}, {"prim_3x", test_prim_3x}, {NULL, NULL}};
