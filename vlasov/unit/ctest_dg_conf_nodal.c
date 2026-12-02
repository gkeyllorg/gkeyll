// The conversions between modal expansions and the configuration-nodal, velocity-modal form:
// they must agree with the basis functions, invert each other, act block by block, and turn
// p=1 weak products into pointwise products at the nodes.
#include <math.h>
#include <stdlib.h>

#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_conf_nodal.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

#define NUM_BLOCKS 3 // expansions per cell
#define NUM_CELLS 4 // cells per direction
#define NUM_VMODES 3 // velocity modes of the 1v hybrid basis

// Agreement relative to the larger of 1 and the magnitudes: the values can be near zero.
static bool
close_to(double a, double b, double tol)
{
  return fabs(a - b) <= tol * fmax(1.0, fmax(fabs(a), fabs(b)));
}

static double
rnd(void)
{
  return 2.0 * rand() / (double)RAND_MAX - 1.0;
}

static void
eval_zero(double t, const double *xn, double *fout, void *ctx)
{
  fout[0] = 0.0;
}

// Coordinates [node][cdim] of the nodes: the ordinates of the projection updater with two points
// per direction, node for node, so the conversions order their nodes as the quadrature does.
static double *
quad_nodes(const struct gkyl_basis *cbasis)
{
  int cdim = cbasis->ndim, cells[GKYL_MAX_DIM];
  double grid_lower[GKYL_MAX_DIM], grid_upper[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    grid_lower[d] = -1.0;
    grid_upper[d] = 1.0;
    cells[d] = 1;
  }
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, grid_lower, grid_upper, cells);
  struct gkyl_proj_on_basis *proj = gkyl_proj_on_basis_new(&grid, cbasis, 2, 1, eval_zero, 0);
  int num_nodes = gkyl_proj_on_basis_get_tot_quad(proj);
  TEST_CHECK(num_nodes == cbasis->num_basis);
  double *nodes = gkyl_malloc(num_nodes * cdim * sizeof(double));
  for (int q = 0; q < num_nodes; ++q) {
    const double *ord = gkyl_proj_on_basis_fetch_ordinate(proj, q);
    for (int d = 0; d < cdim; ++d) {
      nodes[q * cdim + d] = ord[d];
    }
  }
  gkyl_proj_on_basis_release(proj);
  return nodes;
}

static void
fill_random(struct gkyl_array *arr)
{
  double *arr_d = arr->data;
  for (size_t i = 0; i < arr->size * arr->ncomp; ++i) {
    arr_d[i] = rnd();
  }
}

static void
test_conf(int cdim)
{
  struct gkyl_basis cbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  int nc = cbasis.num_basis;
  int lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  for (int d = 0; d < cdim; ++d) {
    lower[d] = 1;
    upper[d] = NUM_CELLS;
  }
  struct gkyl_range crange;
  gkyl_range_init(&crange, cdim, lower, upper);

  struct gkyl_array *fmodal = gkyl_array_new(GKYL_DOUBLE, NUM_BLOCKS * nc, crange.volume);
  struct gkyl_array *gmodal = gkyl_array_new(GKYL_DOUBLE, NUM_BLOCKS * nc, crange.volume);
  struct gkyl_array *fg = gkyl_array_new(GKYL_DOUBLE, NUM_BLOCKS * nc, crange.volume);
  struct gkyl_array *fnodal = gkyl_array_new(GKYL_DOUBLE, NUM_BLOCKS * nc, crange.volume);
  struct gkyl_array *gnodal = gkyl_array_new(GKYL_DOUBLE, NUM_BLOCKS * nc, crange.volume);
  struct gkyl_array *fgnodal = gkyl_array_new(GKYL_DOUBLE, NUM_BLOCKS * nc, crange.volume);
  struct gkyl_array *back = gkyl_array_new(GKYL_DOUBLE, NUM_BLOCKS * nc, crange.volume);
  fill_random(fmodal);
  fill_random(gmodal);
  for (int b = 0; b < NUM_BLOCKS; ++b) {
    gkyl_dg_mul_op_range(&cbasis, b, fg, b, fmodal, b, gmodal, &crange);
  }

  double *nodes = quad_nodes(&cbasis);
  struct gkyl_dg_conf_nodal *up = gkyl_dg_conf_nodal_inew(&(struct gkyl_dg_conf_nodal_inp){
    .conf_basis = &cbasis,
    .phase_basis = 0,
    .use_gpu = false,
  });
  gkyl_dg_conf_nodal_conf_to_nodal(up, &crange, fmodal, fnodal);
  gkyl_dg_conf_nodal_conf_to_nodal(up, &crange, gmodal, gnodal);
  gkyl_dg_conf_nodal_conf_to_nodal(up, &crange, fg, fgnodal);
  gkyl_dg_conf_nodal_conf_to_modal(up, &crange, fnodal, back);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &crange);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&crange, iter.idx);
    const double *fmodal_d = gkyl_array_cfetch(fmodal, loc);
    const double *fnodal_d = gkyl_array_cfetch(fnodal, loc);
    const double *gnodal_d = gkyl_array_cfetch(gnodal, loc);
    const double *fgnodal_d = gkyl_array_cfetch(fgnodal, loc);
    const double *back_d = gkyl_array_cfetch(back, loc);
    for (int b = 0; b < NUM_BLOCKS; ++b) {
      for (int q = 0; q < nc; ++q) {
        const double *x = &nodes[q * cdim];
        // node values of the expansion, and the weak product as the product of node values
        TEST_CHECK(close_to(fnodal_d[b * nc + q], cbasis.eval_expand(x, &fmodal_d[b * nc]), 1e-14));
        TEST_CHECK(
          close_to(fgnodal_d[b * nc + q], fnodal_d[b * nc + q] * gnodal_d[b * nc + q], 1e-13)
        );
      }
      for (int i = 0; i < nc; ++i) {
        TEST_CHECK(close_to(back_d[b * nc + i], fmodal_d[b * nc + i], 1e-14));
      }
    }
  }

  gkyl_dg_conf_nodal_release(up);
  gkyl_free(nodes);
  gkyl_array_release(fmodal);
  gkyl_array_release(gmodal);
  gkyl_array_release(fg);
  gkyl_array_release(fnodal);
  gkyl_array_release(gnodal);
  gkyl_array_release(fgnodal);
  gkyl_array_release(back);
}

static void
test_phase(int cdim)
{
  struct gkyl_basis cbasis, pbasis, vbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_ser_hybrid(&pbasis, cdim, 1);
  gkyl_cart_modal_serendip(&vbasis, 1, 2);
  int np = pbasis.num_basis, nc = cbasis.num_basis;
  TEST_CHECK(np == nc * NUM_VMODES);

  int lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  for (int d = 0; d < cdim + 1; ++d) {
    lower[d] = 1;
    upper[d] = NUM_CELLS;
  }
  struct gkyl_range prange;
  gkyl_range_init(&prange, cdim + 1, lower, upper);

  struct gkyl_array *fmodal = gkyl_array_new(GKYL_DOUBLE, NUM_BLOCKS * np, prange.volume);
  struct gkyl_array *fnodal = gkyl_array_new(GKYL_DOUBLE, NUM_BLOCKS * np, prange.volume);
  struct gkyl_array *back = gkyl_array_new(GKYL_DOUBLE, NUM_BLOCKS * np, prange.volume);
  fill_random(fmodal);
  gkyl_array_clear(back, 0.0);

  double *nodes = quad_nodes(&cbasis);
  struct gkyl_dg_conf_nodal *up = gkyl_dg_conf_nodal_inew(&(struct gkyl_dg_conf_nodal_inp){
    .conf_basis = &cbasis,
    .phase_basis = &pbasis,
    .use_gpu = false,
  });
  gkyl_dg_conf_nodal_phase_to_nodal(up, &prange, fmodal, fnodal);
  gkyl_dg_conf_nodal_phase_to_modal_accumulate(up, &prange, fnodal, back);

  // 3-point Gauss-Legendre quadrature in the velocity, exact for the products of p=2 functions.
  static const double gv[3] = {-0.7745966692414834, 0.0, 0.7745966692414834};
  static const double wv[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &prange);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&prange, iter.idx);
    const double *fmodal_d = gkyl_array_cfetch(fmodal, loc);
    const double *fnodal_d = gkyl_array_cfetch(fnodal, loc);
    const double *back_d = gkyl_array_cfetch(back, loc);
    for (int b = 0; b < NUM_BLOCKS; ++b) {
      for (int q = 0; q < nc; ++q) {
        // the velocity modes of the expansion at node q
        double eta[4], vel_modes[NUM_VMODES] = {0.0};
        for (int d = 0; d < cdim; ++d) {
          eta[d] = nodes[q * cdim + d];
        }
        for (int m = 0; m < 3; ++m) {
          double vel_basis[NUM_VMODES];
          eta[cdim] = gv[m];
          vbasis.eval(&gv[m], vel_basis);
          double value = pbasis.eval_expand(eta, &fmodal_d[b * np]);
          for (int j = 0; j < NUM_VMODES; ++j) {
            vel_modes[j] += wv[m] * value * vel_basis[j];
          }
        }
        for (int j = 0; j < NUM_VMODES; ++j) {
          TEST_CHECK(close_to(fnodal_d[b * np + q * NUM_VMODES + j], vel_modes[j], 1e-13));
        }
      }
      for (int i = 0; i < np; ++i) {
        TEST_CHECK(close_to(back_d[b * np + i], fmodal_d[b * np + i], 1e-13));
      }
    }
  }

  gkyl_dg_conf_nodal_release(up);
  gkyl_free(nodes);
  gkyl_array_release(fmodal);
  gkyl_array_release(fnodal);
  gkyl_array_release(back);
}

static void
test_conf_1x(void)
{
  test_conf(1);
}

static void
test_conf_2x(void)
{
  test_conf(2);
}

static void
test_conf_3x(void)
{
  test_conf(3);
}

static void
test_phase_1x1v(void)
{
  test_phase(1);
}

static void
test_phase_2x1v(void)
{
  test_phase(2);
}

static void
test_phase_3x1v(void)
{
  test_phase(3);
}

#ifdef GKYL_HAVE_CUDA

// Largest difference between two host arrays, against the largest value of the first.
static void
check_same(const char *name, int cdim, const struct gkyl_array *ref, const struct gkyl_array *arr)
{
  const double *ref_d = ref->data, *arr_d = arr->data;
  double max_val = 0.0, max_diff = 0.0;
  for (size_t i = 0; i < ref->size * ref->ncomp; ++i) {
    max_val = fmax(max_val, fabs(ref_d[i]));
    max_diff = fmax(max_diff, fabs(ref_d[i] - arr_d[i]));
  }
  TEST_CHECK(max_val > 0.1);
  TEST_CHECK(max_diff <= 1e-14 * max_val);
  TEST_MSG(
    "%dx %s: differs from the host updater by %g (largest value %g)", cdim, name, max_diff, max_val
  );
}

// The four conversions of an updater created on the device against those of the host updater,
// on device arrays and on host arrays (which the device updater converts as the host one does).
static void
test_device(int cdim)
{
  struct gkyl_basis cbasis, pbasis;
  gkyl_cart_modal_serendip(&cbasis, cdim, 1);
  gkyl_cart_modal_ser_hybrid(&pbasis, cdim, 1);
  int lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  for (int d = 0; d < cdim + 1; ++d) {
    lower[d] = 1;
    upper[d] = NUM_CELLS;
  }
  struct gkyl_range crange, prange;
  gkyl_range_init(&crange, cdim, lower, upper);
  gkyl_range_init(&prange, cdim + 1, lower, upper);

  struct gkyl_dg_conf_nodal_inp inp = {.conf_basis = &cbasis, .phase_basis = &pbasis};
  struct gkyl_dg_conf_nodal *up_ho = gkyl_dg_conf_nodal_inew(&inp);
  inp.use_gpu = true;
  struct gkyl_dg_conf_nodal *up_dev = gkyl_dg_conf_nodal_inew(&inp);

  typedef void (*convert_t)(
    const struct gkyl_dg_conf_nodal *up, const struct gkyl_range *range,
    const struct gkyl_array *fin, struct gkyl_array *fout
  );
  convert_t convert[4] = {
    gkyl_dg_conf_nodal_conf_to_nodal, gkyl_dg_conf_nodal_conf_to_modal,
    gkyl_dg_conf_nodal_phase_to_nodal, gkyl_dg_conf_nodal_phase_to_modal_accumulate
  };
  const char *names[4] = {"conf_to_nodal", "conf_to_modal", "phase_to_nodal", "phase_to_modal"};
  for (int i = 0; i < 4; ++i) {
    const struct gkyl_range *range = i < 2 ? &crange : &prange;
    int num_comp = NUM_BLOCKS * (i < 2 ? cbasis.num_basis : pbasis.num_basis);
    struct gkyl_array *fin = gkyl_array_new(GKYL_DOUBLE, num_comp, range->volume);
    struct gkyl_array *fout_ho = gkyl_array_new(GKYL_DOUBLE, num_comp, range->volume);
    struct gkyl_array *fout = gkyl_array_new(GKYL_DOUBLE, num_comp, range->volume);
    struct gkyl_array *fin_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, num_comp, range->volume);
    struct gkyl_array *fout_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, num_comp, range->volume);
    fill_random(fin);
    gkyl_array_copy(fin_dev, fin);
    // the accumulating conversion adds to its output
    gkyl_array_clear(fout_ho, 0.0);
    gkyl_array_clear(fout, 0.0);
    gkyl_array_clear(fout_dev, 0.0);

    convert[i](up_ho, range, fin, fout_ho);
    convert[i](up_dev, range, fin, fout);
    check_same(names[i], cdim, fout_ho, fout);
    convert[i](up_dev, range, fin_dev, fout_dev);
    gkyl_array_copy(fout, fout_dev);
    check_same(names[i], cdim, fout_ho, fout);

    gkyl_array_release(fin);
    gkyl_array_release(fout_ho);
    gkyl_array_release(fout);
    gkyl_array_release(fin_dev);
    gkyl_array_release(fout_dev);
  }
  gkyl_dg_conf_nodal_release(up_ho);
  gkyl_dg_conf_nodal_release(up_dev);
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
  {"conf_1x", test_conf_1x},
  {"conf_2x", test_conf_2x},
  {"conf_3x", test_conf_3x},
  {"phase_1x1v", test_phase_1x1v},
  {"phase_2x1v", test_phase_2x1v},
  {"phase_3x1v", test_phase_3x1v},
#ifdef GKYL_HAVE_CUDA
  {"device_1x", test_device_1x},
  {"device_2x", test_device_2x},
  {"device_3x", test_device_3x},
#endif
  {NULL, NULL}
};
