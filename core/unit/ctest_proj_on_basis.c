#ifdef __linux__
#ifndef _GNU_SOURCE
#define _GNU_SOURCE // sched_getaffinity, sched_setaffinity, CPU_* macros
#endif
#endif

#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_proj_on_basis_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>

#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif
#ifdef GKYL_HAVE_CUDA
#include <cuda_runtime.h>
#endif

void
evalFunc(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0];
  fout[0] = x * x;
}

void
test_proj_on_basis_1_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0}, upper[] = {2.0};
  int cells[] = {2};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, poly_order);

  // projection updater for dist-function
  gkyl_proj_on_basis *projDistf =
    gkyl_proj_on_basis_new(&grid, &basis, poly_order + 1, 1, evalFunc, NULL);

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  TEST_CHECK(gkyl_compare(1.885618083164127, dfl[0], 1e-12));
  TEST_CHECK(gkyl_compare(-1.632993161855453, dfl[1], 1e-12));

  // right cell
  double *dfr = gkyl_array_fetch(distf, 1);
  TEST_CHECK(gkyl_compare(1.885618083164127, dfr[0], 1e-12));
  TEST_CHECK(gkyl_compare(1.632993161855453, dfr[1], 1e-12));

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

void
test_proj_on_basis_2_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0}, upper[] = {2.0};
  int cells[] = {2};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 1, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 1, poly_order);

  gkyl_proj_on_basis *projDistf = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &grid,
    .basis = &basis,
    .qtype = GKYL_GAUSS_LOBATTO_QUAD,
    .num_quad = 3,
    .num_ret_vals = 1,
    .eval = evalFunc,
  });

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  TEST_CHECK(gkyl_compare(1.885618083164127, dfl[0], 1e-12));
  TEST_CHECK(gkyl_compare(-1.632993161855453, dfl[1], 1e-12));

  // right cell
  double *dfr = gkyl_array_fetch(distf, 1);
  TEST_CHECK(gkyl_compare(1.885618083164127, dfr[0], 1e-12));
  TEST_CHECK(gkyl_compare(1.632993161855453, dfr[1], 1e-12));

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

void
test_proj_on_basis_2_2d_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0, -2.0}, upper[] = {2.0, 2.0};
  int cells[] = {2, 2};
  int ndim = sizeof(cells) / sizeof(cells[0]);
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  gkyl_proj_on_basis *projDistf = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &grid,
    .basis = &basis,
    .qtype = GKYL_GAUSS_LOBATTO_QUAD,
    .num_quad = poly_order + 1,
    .num_ret_vals = 1,
    .eval = evalFunc,
  });

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  double xval, xc, dx, xlog, basisval, fval, dgval;
  dx = 2.;

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  xval = -2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 2. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[0]);

  xc = -1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 2. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[1], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[1]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfl[2], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[2]);
  TEST_CHECK(gkyl_compare(dgval, dfl[3], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[3]);

  // right cell
  double *dfr = gkyl_array_fetch(distf, 2);
  xval = 2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 2. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[0]);

  xc = 1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 2. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[1], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[1]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfr[2], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[2]);
  TEST_CHECK(gkyl_compare(dgval, dfr[3], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[3]);

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

void
test_proj_on_basis_2_3d_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0, -2.0, -2.0}, upper[] = {2.0, 2.0, 2.0};
  int cells[] = {2, 2, 2};
  int ndim = sizeof(cells) / sizeof(cells[0]);
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  gkyl_proj_on_basis *projDistf = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &grid,
    .basis = &basis,
    .qtype = GKYL_GAUSS_LOBATTO_QUAD,
    .num_quad = poly_order + 1,
    .num_ret_vals = 1,
    .eval = evalFunc,
  });

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  double xval, xc, dx, xlog, basisval, fval, dgval;
  dx = 2.;

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  xval = -2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[0]);

  xc = -1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[1], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[1]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfl[2], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[3], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[4], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[5], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[6], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[7], 1e-12));

  // right cell
  double *dfr = gkyl_array_fetch(distf, 4);
  xval = 2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[0]);

  xc = 1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[1], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[1]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfr[2], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[3], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[4], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[5], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[6], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[7], 1e-12));

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

void
evalFuncP(double t, const double *xn, double *restrict fout, void *ctx)
{
  double x = xn[0], y = xn[1], z = xn[2];
  fout[0] = z * z;
}

void
test_proj_on_basis_3_3d_ho()
{
  int poly_order = 1;
  double lower[] = {-2.0, -2.0, -2.0}, upper[] = {2.0, 2.0, 2.0};
  int cells[] = {2, 2, 2};
  int ndim = sizeof(cells) / sizeof(cells[0]);
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, ndim, lower, upper, cells);

  // basis functions
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, ndim, poly_order);

  gkyl_proj_on_basis *projDistf = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &grid,
    .basis = &basis,
    .qtype = GKYL_GAUSS_LOBATTO_QUAD,
    .num_quad = poly_order + 1,
    .num_ret_vals = 1,
    .eval = evalFuncP,
  });

  // create array range: no ghost-cells
  int nghost[GKYL_MAX_DIM] = {0};
  struct gkyl_range arr_range, arr_ext_range;
  gkyl_create_grid_ranges(&grid, nghost, &arr_ext_range, &arr_range);

  // create distribution function
  struct gkyl_array *distf = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, arr_range.volume);

  // project distribution function on basis
  gkyl_proj_on_basis_advance(projDistf, 0.0, &arr_range, distf);

  double xval, xc, dx, xlog, basisval, fval, dgval;
  dx = 2.;

  // left cell
  double *dfl = gkyl_array_fetch(distf, 0);
  xval = -2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[0]);

  xc = -1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfl[3], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfl[3]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfl[1], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[2], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[4], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[5], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[6], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfl[7], 1e-12));

  // right cell
  double *dfr = gkyl_array_fetch(distf, 1);
  xval = 2.;
  basisval = 1. / pow(sqrt(2.), ndim);
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[0], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[0]);

  xc = 1.;
  xlog = (xval - xc) / (dx / 2.);
  basisval = (sqrt(3.) / pow(sqrt(2.), ndim)) * xlog;
  fval = pow(xval, 2);
  dgval = 4. * fval * basisval;
  TEST_CHECK(gkyl_compare(dgval, dfr[3], 1e-12));
  TEST_MSG("Expected: %.13e | Produced: %.13e", dgval, dfr[3]);

  dgval = 0.;
  TEST_CHECK(gkyl_compare(dgval, dfr[1], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[2], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[4], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[5], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[6], 1e-12));
  TEST_CHECK(gkyl_compare(dgval, dfr[7], 1e-12));

  gkyl_proj_on_basis_release(projDistf);
  gkyl_array_release(distf);
}

static void
eval_three_ho(double t, const double *xn, double *restrict fout, void *ctx)
{
  fout[0] = 1.0 + 0.5 * xn[0] - 0.3 * xn[1] * xn[2];
  fout[1] = sin(xn[0] + 0.7 * xn[1]) + 0.2 * xn[2];
  fout[2] = cos(xn[1] - 0.4 * xn[2]) + xn[0] * xn[0];
}

void
test_proj_on_basis_batched_ho(void)
{
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 3, (double[]){-1, 0, -2}, (double[]){1, 2, 1}, (int[]){6, 5, 5});
  struct gkyl_basis b;
  gkyl_cart_modal_serendip(&b, 3, 2);
  struct gkyl_range loc, ext, sub;
  gkyl_create_grid_ranges(&grid, (int[]){1, 1, 1}, &ext, &loc);
  gkyl_sub_range_init(&sub, &ext, (int[]){1, 2, 1}, (int[]){6, 5, 5});

  int nc = 3 * b.num_basis;
  gkyl_proj_on_basis *p = gkyl_proj_on_basis_new(&grid, &b, 3, 3, eval_three_ho, 0);
  int nq = gkyl_proj_on_basis_get_tot_quad(p);
  struct gkyl_array *wide = gkyl_array_new(GKYL_DOUBLE, nc + 4, ext.volume),
                    *narrow = gkyl_array_new(GKYL_DOUBLE, b.num_basis, ext.volume),
                    *fq = gkyl_array_new(GKYL_DOUBLE, 3, nq);
  gkyl_array_clear(wide, -9.0);
  gkyl_proj_on_basis_advance(p, 0.0, &sub, wide);
  gkyl_proj_on_basis_advance(p, 0.0, &sub, narrow);

  double ref[nc], xc[3], xq[3];
  struct gkyl_range_iter it;
  gkyl_range_iter_init(&it, &ext);
  while (gkyl_range_iter_next(&it)) {
    long idx = gkyl_range_idx(&ext, it.idx);
    const double *w = gkyl_array_cfetch(wide, idx), *n = gkyl_array_cfetch(narrow, idx);
    bool in = gkyl_range_contains_idx(&sub, it.idx);
    for (int k = in ? nc : 0; k < nc + 4; ++k) {
      TEST_CHECK(w[k] == -9.0);
    }
    if (!in) {
      continue;
    }
    gkyl_rect_grid_cell_center(&grid, it.idx, xc);
    for (int q = 0; q < nq; ++q) {
      const double *eta = gkyl_proj_on_basis_fetch_ordinate(p, q);
      for (int d = 0; d < 3; ++d) {
        xq[d] = xc[d] + 0.5 * grid.dx[d] * eta[d];
      }
      eval_three_ho(0.0, xq, gkyl_array_fetch(fq, q), 0);
    }
    gkyl_proj_on_basis_quad(p, fq, ref);
    for (int k = 0; k < nc; ++k) {
      TEST_CHECK(
        fabs(w[k] - ref[k]) <= 1e-13 * fmax(1.0, fabs(ref[k])) && (k >= b.num_basis || w[k] == n[k])
      );
    }
  }
  gkyl_array_release(fq);
  gkyl_array_release(narrow);
  gkyl_array_release(wide);
  gkyl_proj_on_basis_release(p);
}

static const double staged_sentinel = -3.25;
static const double staged_tail_sentinel = 7.5;

struct staged_eval_trace {
  int ndim;
  bool concurrent;
  long calls;
  uint64_t hash;
  uint64_t point_sum;
  long generation;
  long threads;
};

static long staged_trace_generations;
static __thread long staged_trace_seen_generation;

static void
staged_trace_reset(struct staged_eval_trace *trace)
{
  trace->calls = 0;
  trace->hash = 14695981039346656037u;
  trace->point_sum = 0;
  trace->generation = ++staged_trace_generations;
  trace->threads = 0;
}

static void
staged_trace_record(void *ctx, const double *xn)
{
  struct staged_eval_trace *trace = ctx;
  uint64_t point = 14695981039346656037u;
  for (int d = 0; d < trace->ndim; ++d) {
    uint64_t bits;
    memcpy(&bits, &xn[d], sizeof(bits));
    for (int b = 0; b < 8; ++b) {
      point = (point ^ ((bits >> (8 * b)) & 0xff)) * 1099511628211u;
      if (!trace->concurrent) {
        trace->hash = (trace->hash ^ ((bits >> (8 * b)) & 0xff)) * 1099511628211u;
      }
    }
  }
  __atomic_fetch_add(&trace->calls, 1, __ATOMIC_RELAXED);
  __atomic_fetch_add(&trace->point_sum, point, __ATOMIC_RELAXED);
  if (staged_trace_seen_generation != trace->generation) {
    staged_trace_seen_generation = trace->generation;
    __atomic_fetch_add(&trace->threads, 1, __ATOMIC_RELAXED);
  }
}

static int
staged_avail_cpus(void)
{
#ifdef __linux__
  cpu_set_t cpus;
  TEST_ASSERT(sched_getaffinity(0, sizeof(cpus), &cpus) == 0);
  return CPU_COUNT(&cpus);
#elif defined(_SC_NPROCESSORS_ONLN)
  long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
  return nprocs > 0 ? (int)nprocs : 1;
#else
  return 1;
#endif
}

static gkyl_proj_on_basis *
staged_proj_new(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *basis, int num_quad, int num_ret_vals,
  evalf_t eval, void *ctx, bool parallel
)
{
  return gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = grid,
    .basis = basis,
    .qtype = GKYL_GAUSS_QUAD,
    .num_quad = num_quad,
    .num_ret_vals = num_ret_vals,
    .eval = eval,
    .ctx = ctx,
    .eval_thread_safe = parallel,
  });
}

static void
staged_fill_sentinels(struct gkyl_array *arr)
{
  double *data = arr->data;
  for (size_t elem = 0; elem < arr->size * arr->ncomp; ++elem) {
    data[elem] = staged_sentinel - 0x1p-12 * (double)elem;
  }
}

static void
eval_staged_1d(double t, const double *xn, double *restrict fout, void *ctx)
{
  staged_trace_record(ctx, xn);
  fout[0] = cos(3.0 * xn[0]) + t;
}

static void
eval_staged_2d(double t, const double *xn, double *restrict fout, void *ctx)
{
  staged_trace_record(ctx, xn);
  fout[0] = sin(xn[0]) * cos(2.0 * xn[1]);
  fout[1] = exp(-xn[0] * xn[0]) + xn[1] / 3.0;
  fout[2] = 1.0 / (2.0 + xn[0] * xn[1]) + t;
}

static void
eval_staged_2d_other(double t, const double *xn, double *restrict fout, void *ctx)
{
  staged_trace_record(ctx, xn);
  fout[0] = cos(xn[0]) + xn[1];
  fout[1] = 2.0 + sin(xn[0] * xn[1]);
  fout[2] = xn[0] * xn[0] - t;
}

static void
eval_staged_3d(double t, const double *xn, double *restrict fout, void *ctx)
{
  staged_trace_record(ctx, xn);
  fout[0] = 1.0 + 0.5 * xn[0] - 0.3 * xn[1] * xn[2] + t;
  fout[1] = sin(xn[0] + 0.7 * xn[1]) + 0.2 * xn[2];
}

static void
eval_staged_3x3v(double t, const double *xn, double *restrict fout, void *ctx)
{
  staged_trace_record(ctx, xn);
  double vsq = xn[3] * xn[3] + xn[4] * xn[4] + xn[5] * xn[5];
  fout[0] = exp(-0.5 * vsq) * (1.0 + 0.3 * sin(xn[0]) + 0.2 * cos(xn[1] * xn[2])) + t;
}

static void
staged_conf_init(
  int ndim, int poly_order, struct gkyl_rect_grid *grid, struct gkyl_basis *basis,
  struct gkyl_range *local_ext, struct gkyl_range *local
)
{
  int cells[] = {5, 7, 4};
  double lower[] = {-1.0, 0.0, -0.5}, upper[] = {1.0, 3.0, 1.5};
  int nghost[] = {1, 1, 1};
  gkyl_rect_grid_init(grid, ndim, lower, upper, cells);
  gkyl_cart_modal_serendip(basis, ndim, poly_order);
  gkyl_create_grid_ranges(grid, nghost, local_ext, local);
}

static void
staged_phase_3x3v_init(
  struct gkyl_rect_grid *grid, struct gkyl_basis *basis, struct gkyl_range *local_ext,
  struct gkyl_range *local
)
{
  int cells[] = {3, 2, 2, 4, 3, 5};
  double lower[] = {0.0, -1.0, 0.5, -3.0, -2.5, -4.0}, upper[] = {2.0, 1.0, 1.5, 3.0, 2.5, 4.0};
  int nghost[] = {1, 1, 1, 0, 0, 0};
  gkyl_rect_grid_init(grid, 6, lower, upper, cells);
  gkyl_cart_modal_hybrid(basis, 3, 3);
  gkyl_create_grid_ranges(grid, nghost, local_ext, local);
}

static void
check_staged_case(
  const gkyl_proj_on_basis *proj, struct staged_eval_trace *trace,
  const struct gkyl_range *arr_range, const struct gkyl_range *update_range, int ncomp,
  size_t budget_bytes, bool use_gpu
)
{
  double tm = 0.125;
  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, ncomp, arr_range->volume);
  staged_fill_sentinels(ref);
  struct gkyl_array *out = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, arr_range->volume) :
                                     gkyl_array_new(GKYL_DOUBLE, ncomp, arr_range->volume);
  gkyl_array_copy(out, ref);

  bool concurrent = proj_on_basis_eval_thread_safe(proj);
  trace->concurrent = false;
  staged_trace_reset(trace);
  gkyl_proj_on_basis_advance(proj, tm, update_range, ref);
  struct staged_eval_trace ref_trace = *trace;

  trace->concurrent = concurrent;
  staged_trace_reset(trace);
  proj_on_basis_advance_staged_budget(proj, tm, update_range, out, budget_bytes);
  trace->concurrent = false;

  struct gkyl_array *out_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, arr_range->volume);
  gkyl_array_copy(out_ho, out);
  TEST_CHECK(memcmp(out_ho->data, ref->data, ref->size * ref->esznc) == 0);
  TEST_CHECK(trace->calls == ref_trace.calls && trace->point_sum == ref_trace.point_sum);
  TEST_CHECK(concurrent || trace->hash == ref_trace.hash);
  TEST_MSG(
    "budget %zu, ncomp %d, vol %ld, nsplit %d, tid %d, calls %ld/%ld, par %d, threads %ld/%d",
    budget_bytes, ncomp, update_range->volume, update_range->nsplit, update_range->tid,
    trace->calls, ref_trace.calls, concurrent, trace->threads, staged_avail_cpus()
  );
  TEST_CHECK(trace->threads <= staged_avail_cpus());
  TEST_CHECK((concurrent && use_gpu) || trace->threads <= 1);

  gkyl_array_release(out_ho);
  gkyl_array_release(out);
  gkyl_array_release(ref);
}

static void
check_staged_splits(
  const gkyl_proj_on_basis *proj, struct staged_eval_trace *trace,
  const struct gkyl_range *arr_range, const struct gkyl_range *inner, int ncomp, int num_nsplit,
  const int *nsplits, int num_budget, const size_t *budgets, bool use_gpu
)
{
  struct gkyl_range arr_copy = *arr_range, inner_copy = *inner;
  for (int kind = 0; kind < 3; ++kind) {
    long volume = kind == 0 ? arr_range->volume : inner->volume;
    for (int isplit = 0; isplit < num_nsplit; ++isplit) {
      int nsplit = nsplits[isplit] > 0 ? nsplits[isplit] : (int)volume + 3;
      for (int tid = 0; tid < nsplit; ++tid) {
        if (nsplits[isplit] == 0 && tid > 1 && tid != (int)volume - 1 && tid != (int)volume &&
            tid != nsplit - 1) {
          continue;
        }
        struct gkyl_range split_range;
        if (kind == 0) {
          split_range = gkyl_range_split(&arr_copy, nsplit, tid);
        } else if (kind == 1) {
          split_range = gkyl_range_split(&inner_copy, nsplit, tid);
        } else {
          struct gkyl_range parent = gkyl_range_split(&arr_copy, nsplit, tid);
          gkyl_sub_range_init(&split_range, &parent, inner->lower, inner->upper);
        }
        for (int b = 0; b < num_budget; ++b) {
          check_staged_case(proj, trace, arr_range, &split_range, ncomp, budgets[b], use_gpu);
        }
      }
    }
  }
}

struct staged_nested_ctx {
  struct staged_eval_trace trace;
  const gkyl_proj_on_basis *inner;
  const struct gkyl_range *inner_range;
  struct gkyl_array *out;
  size_t budget_bytes;
  int num_coeff;
};

static void
staged_mark_tails(struct gkyl_array *arr, int num_coeff)
{
  struct gkyl_array *host = gkyl_array_new(GKYL_DOUBLE, arr->ncomp, arr->size);
  gkyl_array_copy(host, arr);
  double *data = host->data;
  for (size_t cell = 0; cell < host->size; ++cell) {
    for (size_t k = (size_t)num_coeff; k < host->ncomp; ++k) {
      size_t elem = cell * host->ncomp + k;
      data[elem] = staged_tail_sentinel - 0x1p-12 * (double)elem;
    }
  }
  gkyl_array_copy(arr, host);
  gkyl_array_release(host);
}

static void
eval_staged_2d_nested(double t, const double *xn, double *restrict fout, void *ctx)
{
  struct staged_nested_ctx *nest = ctx;
  if (nest->inner != NULL) {
    const gkyl_proj_on_basis *inner = nest->inner;
    nest->inner = NULL;
    proj_on_basis_advance_staged_budget(inner, t, nest->inner_range, nest->out, nest->budget_bytes);
    staged_mark_tails(nest->out, nest->num_coeff);
  }
  eval_staged_2d(t, xn, fout, &nest->trace);
}

static void
run_staged_core_suite(bool use_gpu, bool parallel)
{
  // Empty range (upper < lower) must perform zero callbacks and preserve sentinels.
  {
    struct gkyl_rect_grid grid;
    struct gkyl_basis basis;
    struct gkyl_range local, local_ext, empty_rng;
    staged_conf_init(1, 1, &grid, &basis, &local_ext, &local);
    gkyl_range_init(&empty_rng, 1, (int[]){2}, (int[]){1});
    TEST_CHECK(empty_rng.volume == 0);
    struct staged_eval_trace trace = {.ndim = 1};
    gkyl_proj_on_basis *proj =
      staged_proj_new(&grid, &basis, 2, 1, eval_staged_1d, &trace, parallel);
    check_staged_case(proj, &trace, &local_ext, &empty_rng, basis.num_basis, 0, use_gpu);
    TEST_CHECK(trace.calls == 0);
    gkyl_proj_on_basis_release(proj);
  }

  // 1D with tail (ncomp > num_coeff), splits, and empty split tids.
  {
    struct gkyl_rect_grid grid;
    struct gkyl_basis basis;
    struct gkyl_range local, local_ext;
    staged_conf_init(1, 1, &grid, &basis, &local_ext, &local);
    struct staged_eval_trace trace = {.ndim = 1};
    gkyl_proj_on_basis *proj =
      staged_proj_new(&grid, &basis, 2, 1, eval_staged_1d, &trace, parallel);
    int ncomp = basis.num_basis + 2;
    size_t esznc = (size_t)ncomp * sizeof(double);
    size_t budgets[] = {0, esznc, 2 * esznc, GKYL_PROJ_ON_BASIS_STAGED_BYTES};
    for (size_t b = 0; b < sizeof(budgets) / sizeof(budgets[0]); ++b) {
      check_staged_case(proj, &trace, &local_ext, &local_ext, ncomp, budgets[b], use_gpu);
      check_staged_case(proj, &trace, &local_ext, &local, ncomp, budgets[b], use_gpu);
    }
    int nsplits[] = {2, 3, 0};
    check_staged_splits(proj, &trace, &local_ext, &local, ncomp, 3, nsplits, 4, budgets, use_gpu);
    gkyl_proj_on_basis_release(proj);
  }

  // 2D p2 with 3 return values: exact, tail (> num_coeff), and narrow (< num_coeff).
  {
    struct gkyl_rect_grid grid;
    struct gkyl_basis basis;
    struct gkyl_range local, local_ext;
    staged_conf_init(2, 2, &grid, &basis, &local_ext, &local);
    struct staged_eval_trace trace = {.ndim = 2};
    gkyl_proj_on_basis *proj =
      staged_proj_new(&grid, &basis, 3, 3, eval_staged_2d, &trace, parallel);
    int ncomps[] = {3 * basis.num_basis, 3 * basis.num_basis + 2, basis.num_basis};
    int nsplits[] = {2, 7, 0};
    for (int ci = 0; ci < 3; ++ci) {
      int ncomp = ncomps[ci];
      size_t esznc = (size_t)ncomp * sizeof(double);
      size_t budgets[] = {esznc, 2 * esznc, 9 * esznc, 23 * esznc, GKYL_PROJ_ON_BASIS_STAGED_BYTES};
      for (size_t b = 0; b < sizeof(budgets) / sizeof(budgets[0]); ++b) {
        check_staged_case(proj, &trace, &local_ext, &local_ext, ncomp, budgets[b], use_gpu);
        check_staged_case(proj, &trace, &local_ext, &local, ncomp, budgets[b], use_gpu);
      }
      size_t split_budgets[] = {2 * esznc, 23 * esznc, GKYL_PROJ_ON_BASIS_STAGED_BYTES};
      check_staged_splits(
        proj, &trace, &local_ext, &local, ncomp, 3, nsplits, 3, split_budgets, use_gpu
      );
    }
    gkyl_proj_on_basis_release(proj);
  }

  // 3D sub-range with ghosts and 2 return values.
  {
    struct gkyl_rect_grid grid;
    struct gkyl_basis basis;
    struct gkyl_range local, local_ext;
    staged_conf_init(3, 1, &grid, &basis, &local_ext, &local);
    struct staged_eval_trace trace = {.ndim = 3};
    gkyl_proj_on_basis *proj =
      staged_proj_new(&grid, &basis, 2, 2, eval_staged_3d, &trace, parallel);
    int ncomp = 2 * basis.num_basis;
    size_t esznc = (size_t)ncomp * sizeof(double);
    size_t budgets[] = {esznc, 7 * esznc, 31 * esznc, GKYL_PROJ_ON_BASIS_STAGED_BYTES};
    for (size_t b = 0; b < sizeof(budgets) / sizeof(budgets[0]); ++b) {
      check_staged_case(proj, &trace, &local_ext, &local_ext, ncomp, budgets[b], use_gpu);
      check_staged_case(proj, &trace, &local_ext, &local, ncomp, budgets[b], use_gpu);
    }
    gkyl_proj_on_basis_release(proj);
  }

  // 6D 3x3v hybrid p1 phase space (multiple budgets + split ranges).
  {
    struct gkyl_rect_grid grid;
    struct gkyl_basis basis;
    struct gkyl_range local, local_ext;
    staged_phase_3x3v_init(&grid, &basis, &local_ext, &local);
    struct staged_eval_trace trace = {.ndim = 6};
    gkyl_proj_on_basis *proj =
      staged_proj_new(&grid, &basis, 2, 1, eval_staged_3x3v, &trace, parallel);
    size_t esznc = (size_t)basis.num_basis * sizeof(double);
    size_t budgets[] = {0,          esznc,       7 * esznc,
                        60 * esznc, 181 * esznc, GKYL_PROJ_ON_BASIS_STAGED_BYTES};
    for (size_t b = 0; b < sizeof(budgets) / sizeof(budgets[0]); ++b) {
      check_staged_case(proj, &trace, &local_ext, &local_ext, basis.num_basis, budgets[b], use_gpu);
      check_staged_case(proj, &trace, &local_ext, &local, basis.num_basis, budgets[b], use_gpu);
    }
    int nsplits[] = {3, 7};
    size_t split_budgets[] = {7 * esznc, 181 * esznc, GKYL_PROJ_ON_BASIS_STAGED_BYTES};
    check_staged_splits(
      proj, &trace, &local_ext, &local, basis.num_basis, 2, nsplits, 3, split_budgets, use_gpu
    );
    gkyl_proj_on_basis_release(proj);
  }
}

static void
run_staged_nested(bool use_gpu)
{
  struct gkyl_rect_grid grid;
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext;
  staged_conf_init(2, 2, &grid, &basis, &local_ext, &local);

  struct staged_nested_ctx nest = {.trace = {.ndim = 2}};
  struct staged_eval_trace inner_trace = {.ndim = 2};
  gkyl_proj_on_basis *outer =
    gkyl_proj_on_basis_new(&grid, &basis, 3, 3, eval_staged_2d_nested, &nest);
  gkyl_proj_on_basis *inner =
    gkyl_proj_on_basis_new(&grid, &basis, 3, 3, eval_staged_2d_other, &inner_trace);

  int num_coeff = 3 * basis.num_basis;
  struct gkyl_range local_copy = local;
  struct gkyl_range halves[] = {
    gkyl_range_split(&local_copy, 2, 0), gkyl_range_split(&local_copy, 2, 1)
  };
  for (int tail = 0; tail <= 2; tail += 2) {
    int ncomp = num_coeff + tail;
    size_t esznc = (size_t)ncomp * sizeof(double);
    size_t budgets[] = {esznc, 9 * esznc, 23 * esznc, GKYL_PROJ_ON_BASIS_STAGED_BYTES};
    for (size_t b = 0; b < sizeof(budgets) / sizeof(budgets[0]); ++b) {
      for (int a_tid = 0; a_tid < 2; ++a_tid) {
        double tm = 0.125;
        struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
        staged_fill_sentinels(ref);
        struct gkyl_array *out = use_gpu ?
                                   gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, local_ext.volume) :
                                   gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
        gkyl_array_copy(out, ref);

        staged_trace_reset(&inner_trace);
        gkyl_proj_on_basis_advance(inner, tm, &halves[1 - a_tid], ref);
        struct staged_eval_trace inner_ref_trace = inner_trace;
        staged_mark_tails(ref, num_coeff);
        nest = (struct staged_nested_ctx){.trace = {.ndim = 2}};
        staged_trace_reset(&nest.trace);
        gkyl_proj_on_basis_advance(outer, tm, &halves[a_tid], ref);
        struct staged_eval_trace outer_ref_trace = nest.trace;

        nest = (struct staged_nested_ctx){
          .trace = {.ndim = 2},
          .inner = inner,
          .inner_range = &halves[1 - a_tid],
          .out = out,
          .budget_bytes = budgets[b],
          .num_coeff = num_coeff,
        };
        staged_trace_reset(&nest.trace);
        staged_trace_reset(&inner_trace);
        proj_on_basis_advance_staged_budget(outer, tm, &halves[a_tid], out, budgets[b]);
        TEST_CHECK(nest.inner == NULL);
        TEST_CHECK(
          nest.trace.calls == outer_ref_trace.calls && nest.trace.hash == outer_ref_trace.hash
        );
        TEST_CHECK(
          inner_trace.calls == inner_ref_trace.calls && inner_trace.hash == inner_ref_trace.hash
        );

        struct gkyl_array *out_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
        gkyl_array_copy(out_ho, out);
        TEST_CHECK(memcmp(out_ho->data, ref->data, ref->size * ref->esznc) == 0);
        TEST_MSG("nested tail=%d budget=%zu a_tid=%d", tail, budgets[b], a_tid);

        gkyl_array_release(out_ho);
        gkyl_array_release(out);
        gkyl_array_release(ref);
      }
    }
  }

  gkyl_proj_on_basis_release(inner);
  gkyl_proj_on_basis_release(outer);
}

void
test_proj_on_basis_staged_ho(void)
{
  run_staged_core_suite(false, false);
  run_staged_core_suite(false, true);
  run_staged_nested(false);
}

#ifdef GKYL_HAVE_CUDA
void
test_proj_on_basis_staged_dev(void)
{
  run_staged_core_suite(true, false);
  run_staged_nested(true);
}

void
test_proj_on_basis_staged_parallel_dev(void)
{
  // Unrestricted affinity parity across 1D/2D/3D/3x3v + splits + tail + narrow.
  run_staged_core_suite(true, true);

#ifdef __linux__
  // Explicit thread-count sweep via CPU affinity restriction.
  cpu_set_t saved;
  TEST_ASSERT(sched_getaffinity(0, sizeof(saved), &saved) == 0);
  int req_cpus[] = {1, 2, 3, 8};
  for (size_t i = 0; i < sizeof(req_cpus) / sizeof(req_cpus[0]); ++i) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    int kept = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE && kept < req_cpus[i]; ++cpu) {
      if (CPU_ISSET(cpu, &saved)) {
        CPU_SET(cpu, &mask);
        kept += 1;
      }
    }
    TEST_ASSERT(sched_setaffinity(0, sizeof(mask), &mask) == 0);

    struct gkyl_rect_grid grid;
    struct gkyl_basis basis;
    struct gkyl_range local, local_ext;
    staged_phase_3x3v_init(&grid, &basis, &local_ext, &local);
    struct staged_eval_trace trace = {.ndim = 6};
    gkyl_proj_on_basis *proj = staged_proj_new(&grid, &basis, 2, 1, eval_staged_3x3v, &trace, true);
    size_t esznc = (size_t)basis.num_basis * sizeof(double);
    check_staged_case(proj, &trace, &local_ext, &local_ext, basis.num_basis, 181 * esznc, true);
    check_staged_case(
      proj, &trace, &local_ext, &local_ext, basis.num_basis, GKYL_PROJ_ON_BASIS_STAGED_BYTES, true
    );
    if (kept >= 2) {
      TEST_CHECK(trace.threads > 1 && trace.threads <= kept);
      TEST_MSG("requested %d CPUs, kept %d, observed %ld threads", req_cpus[i], kept, trace.threads);
    }
    gkyl_proj_on_basis_release(proj);
  }
  TEST_ASSERT(sched_setaffinity(0, sizeof(saved), &saved) == 0);
#endif

  // Multi-chunk concurrent stress test on 3x3v.
  struct gkyl_rect_grid grid;
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext;
  staged_phase_3x3v_init(&grid, &basis, &local_ext, &local);
  struct staged_eval_trace trace = {.ndim = 6};
  gkyl_proj_on_basis *proj = staged_proj_new(&grid, &basis, 2, 1, eval_staged_3x3v, &trace, true);
  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  struct gkyl_array *out = gkyl_array_cu_dev_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  struct gkyl_array *out_ho = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  gkyl_proj_on_basis_advance(proj, 0.25, &local_ext, ref);
  size_t esznc = (size_t)basis.num_basis * sizeof(double);
  for (int rep = 0; rep < 4; ++rep) {
    trace.concurrent = true;
    staged_trace_reset(&trace);
    proj_on_basis_advance_staged_budget(proj, 0.25, &local_ext, out, 61 * esznc);
    trace.concurrent = false;
    gkyl_array_copy(out_ho, out);
    TEST_CHECK(memcmp(out_ho->data, ref->data, ref->size * ref->esznc) == 0);
  }
  gkyl_array_release(out_ho);
  gkyl_array_release(out);
  gkyl_array_release(ref);
  gkyl_proj_on_basis_release(proj);
}

static void
eval_staged_fp_env(double t, const double *xn, double *restrict fout, void *ctx)
{
  staged_trace_record(ctx, xn);
  volatile double tiny = 0x1p-1050 * (1.0 + xn[0] * xn[0]); // subnormal: 0 under FTZ
  volatile double num = xn[0] + xn[1];
  volatile double den = 3.0;
  fout[0] = num / den + tiny * 0x1p60;
}

void
test_proj_on_basis_staged_fp_env_dev(void)
{
  struct gkyl_rect_grid grid;
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext;
  staged_conf_init(2, 2, &grid, &basis, &local_ext, &local);
  struct staged_eval_trace trace = {.ndim = 2};
  gkyl_proj_on_basis *proj = staged_proj_new(&grid, &basis, 3, 1, eval_staged_fp_env, &trace, true);
  int ncomp = basis.num_basis;

  fenv_t orig_env;
  fegetenv(&orig_env);
#if defined(__x86_64__) || defined(__i386__)
  unsigned int orig_mxcsr = _mm_getcsr();
#endif

  // Mode 0: FE_TONEAREST with FTZ/DAZ explicitly cleared.
  fesetround(FE_TONEAREST);
#if defined(__x86_64__) || defined(__i386__)
  _mm_setcsr(_mm_getcsr() & ~0x8040u);
#endif
  struct gkyl_array *ref_near = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  staged_fill_sentinels(ref_near);
  staged_trace_reset(&trace);
  gkyl_proj_on_basis_advance(proj, 0.0, &local_ext, ref_near);

  struct gkyl_array *out = gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  struct gkyl_array *out_ho = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  size_t esznc = (size_t)ncomp * sizeof(double);
  size_t budgets[] = {esznc, 9 * esznc, GKYL_PROJ_ON_BASIS_STAGED_BYTES};
  trace.concurrent = true;
  for (size_t b = 0; b < sizeof(budgets) / sizeof(budgets[0]); ++b) {
    gkyl_array_clear(out, -1.0);
    staged_trace_reset(&trace);
    proj_on_basis_advance_staged_budget(proj, 0.0, &local_ext, out, budgets[b]);
    gkyl_array_copy(out_ho, out);
    TEST_CHECK(memcmp(out_ho->data, ref_near->data, ref_near->size * ref_near->esznc) == 0);
    TEST_MSG("FE_TONEAREST+noFTZ budget %zu bytes, threads %ld", budgets[b], trace.threads);
  }
  trace.concurrent = false;

  // Mode 1: FE_UPWARD with FTZ/DAZ explicitly set on x86.
  fesetround(FE_UPWARD);
#if defined(__x86_64__) || defined(__i386__)
  _mm_setcsr(_mm_getcsr() | 0x8040u);
#endif
  struct gkyl_array *ref_up = gkyl_array_new(GKYL_DOUBLE, ncomp, local_ext.volume);
  staged_fill_sentinels(ref_up);
  staged_trace_reset(&trace);
  gkyl_proj_on_basis_advance(proj, 0.0, &local_ext, ref_up);

  trace.concurrent = true;
  for (size_t b = 0; b < sizeof(budgets) / sizeof(budgets[0]); ++b) {
    gkyl_array_copy(out, ref_near);
    staged_trace_reset(&trace);
    proj_on_basis_advance_staged_budget(proj, 0.0, &local_ext, out, budgets[b]);
    gkyl_array_copy(out_ho, out);
    TEST_CHECK(memcmp(out_ho->data, ref_up->data, ref_up->size * ref_up->esznc) == 0);
    TEST_MSG("FE_UPWARD+FTZ budget %zu bytes, threads %ld", budgets[b], trace.threads);
  }
  trace.concurrent = false;

#if defined(__x86_64__) || defined(__i386__)
  _mm_setcsr(orig_mxcsr);
#endif
  fesetenv(&orig_env);
  TEST_CHECK(memcmp(ref_near->data, ref_up->data, ref_near->size * ref_near->esznc) != 0);
  TEST_MSG("FP environment change must alter the serial reference");

  gkyl_array_release(out_ho);
  gkyl_array_release(out);
  gkyl_array_release(ref_up);
  gkyl_array_release(ref_near);
  gkyl_proj_on_basis_release(proj);
}

void
test_proj_on_basis_staged_capture_abort_dev(void)
{
  struct gkyl_rect_grid grid;
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext;
  staged_conf_init(1, 1, &grid, &basis, &local_ext, &local);
  struct staged_eval_trace trace = {.ndim = 1};
  gkyl_proj_on_basis *proj = staged_proj_new(&grid, &basis, 2, 1, eval_staged_1d, &trace, false);

  struct gkyl_array *ref = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  staged_fill_sentinels(ref);
  struct gkyl_array *out = gkyl_array_cu_dev_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  struct gkyl_array *out_ho = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  gkyl_array_copy(out, ref);

  cudaStream_t st = 0;
  TEST_ASSERT(cudaStreamCreate(&st) == cudaSuccess);
  gkyl_cu_capture_abort_clear();
  gkyl_cu_set_active_stream(st);
  staged_trace_reset(&trace);
  gkyl_proj_on_basis_advance_staged(proj, 0.0, &local_ext, out);
  TEST_CHECK(gkyl_cu_capture_aborted());
  TEST_CHECK(trace.calls == 0);
  gkyl_cu_set_active_stream(0);
  gkyl_cu_capture_abort_clear();
  TEST_ASSERT(cudaStreamDestroy(st) == cudaSuccess);

  gkyl_array_copy(out_ho, out);
  TEST_CHECK(memcmp(out_ho->data, ref->data, ref->size * ref->esznc) == 0);

  gkyl_array_release(out_ho);
  gkyl_array_release(out);
  gkyl_array_release(ref);
  gkyl_proj_on_basis_release(proj);
}
#endif

TEST_LIST = {
  {"test_proj_on_basis_1_ho", test_proj_on_basis_1_ho},
  {"test_proj_on_basis_2_ho", test_proj_on_basis_2_ho},
  {"test_proj_on_basis_2_2d_ho", test_proj_on_basis_2_2d_ho},
  {"test_proj_on_basis_2_3d_ho", test_proj_on_basis_2_3d_ho},
  {"test_proj_on_basis_3_3d_ho", test_proj_on_basis_3_3d_ho},
  {"test_proj_on_basis_batched_ho", test_proj_on_basis_batched_ho},
  {"test_proj_on_basis_staged_ho", test_proj_on_basis_staged_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_proj_on_basis_staged_dev", test_proj_on_basis_staged_dev},
  {"test_proj_on_basis_staged_parallel_dev", test_proj_on_basis_staged_parallel_dev},
  {"test_proj_on_basis_staged_fp_env_dev", test_proj_on_basis_staged_fp_env_dev},
  {"test_proj_on_basis_staged_capture_abort_dev", test_proj_on_basis_staged_capture_abort_dev},
#endif
  {NULL, NULL}
};
