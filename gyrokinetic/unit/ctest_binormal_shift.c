#include <acutest.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_reduce.h>
#include <gkyl_basis.h>
#include <gkyl_binormal_shift.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_twistshift_dg.h>

#include <math.h>

// Test setup: x in [0,1], periodic y in [0,1], z in [-pi,pi].
struct bs_test_ctx {
  double shift_amp; // Amplitude of the shift.
  bool shift_varies_in_z; // Whether the shift depends on z.
  bool field_varies_in_y; // Whether the field depends on y.
};

static double
bs_test_shift(double x, double z, const struct bs_test_ctx *ctx)
{
  double zfac = ctx->shift_varies_in_z ? z / M_PI : 1.0;
  return ctx->shift_amp * (1.0 + x) * zfac;
}

static void
bs_test_shift_func(double t, const double *xn, double *fout, void *ctx)
{
  fout[0] = bs_test_shift(xn[0], xn[1], ctx);
}

// Shift as a function of x only, for twistshift_dg (z-independent case).
static void
bs_test_shift_x_func(double t, const double *xn, double *fout, void *ctx)
{
  fout[0] = bs_test_shift(xn[0], M_PI, ctx);
}

static double
bs_test_field(double x, double y, double z, const struct bs_test_ctx *ctx)
{
  double yfac = ctx->field_varies_in_y ? 0.5 * cos(2.0 * M_PI * y) + 0.3 * sin(4.0 * M_PI * y) :
                                         0.0;
  return (1.0 + 0.2 * z) * (1.0 + yfac * sin(M_PI * x) + 0.4 * x * x);
}

static void
bs_test_field_func(double t, const double *xn, double *fout, void *ctx)
{
  fout[0] = bs_test_field(xn[0], xn[1], xn[2], ctx);
}

// Exact shifted field fin(x, y - S(x,z), z).
static void
bs_test_shifted_field_func(double t, const double *xn, double *fout, void *ctx)
{
  double y = xn[1] - bs_test_shift(xn[0], xn[2], ctx);
  fout[0] = bs_test_field(xn[0], y - floor(y), xn[2], ctx);
}

struct bs_test_setup {
  struct gkyl_rect_grid grid;
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext;
};

static void
bs_test_setup_init(struct bs_test_setup *s, const int *cells)
{
  double lower[] = {0.0, 0.0, -M_PI}, upper[] = {1.0, 1.0, M_PI};
  gkyl_rect_grid_init(&s->grid, 3, lower, upper, cells);
  gkyl_cart_modal_serendip(&s->basis, 3, 1);
  int ghost[] = {1, 1, 1};
  gkyl_create_grid_ranges(&s->grid, ghost, &s->local_ext, &s->local);
}

static struct gkyl_array *
bs_test_project(struct bs_test_setup *s, evalf_t func, void *ctx)
{
  struct gkyl_array *f = gkyl_array_new(GKYL_DOUBLE, s->basis.num_basis, s->local_ext.volume);
  gkyl_array_clear(f, 0.0);
  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &s->grid,
    .basis = &s->basis,
    .num_quad = 8,
    .num_ret_vals = 1,
    .eval = func,
    .ctx = ctx,
  });
  gkyl_proj_on_basis_advance(proj, 0.0, &s->local, f);
  gkyl_proj_on_basis_release(proj);
  return f;
}

// Shift fin_ho with the updater (on the host or device) and return the result on the host.
static struct gkyl_array *
bs_test_shift_field(
  struct bs_test_setup *s, struct bs_test_ctx *ctx, int num_quad, struct gkyl_array *fin_ho,
  bool use_gpu
)
{
  struct gkyl_binormal_shift *bs = gkyl_binormal_shift_inew(&(struct gkyl_binormal_shift_inp){
    .shift_dir = 1,
    .shear_dir = 0,
    .par_dir = 2,
    .grid = &s->grid,
    .basis = &s->basis,
    .local = &s->local,
    .local_ext = &s->local_ext,
    .shift_func = bs_test_shift_func,
    .shift_func_ctx = ctx,
    .num_quad = num_quad,
    .use_gpu = use_gpu,
  });

  int nb = s->basis.num_basis;
  long vol = s->local_ext.volume;
  struct gkyl_array *fin = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nb, vol) :
                                     gkyl_array_acquire(fin_ho);
  struct gkyl_array *fout = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nb, vol) :
                                      gkyl_array_new(GKYL_DOUBLE, nb, vol);
  gkyl_array_copy(fin, fin_ho);
  gkyl_array_clear(fout, 0.0);

  gkyl_binormal_shift_advance(bs, fin, fout);

  struct gkyl_array *fout_ho = gkyl_array_new(GKYL_DOUBLE, nb, vol);
  gkyl_array_copy(fout_ho, fout);

  gkyl_array_release(fin);
  gkyl_array_release(fout);
  gkyl_binormal_shift_release(bs);
  return fout_ho;
}

// Maximum absolute difference of the coefficients over the local range.
static double
bs_test_max_diff(
  const struct bs_test_setup *s, const struct gkyl_array *a, const struct gkyl_array *b
)
{
  double max_diff = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->local, iter.idx);
    const double *a_c = gkyl_array_cfetch(a, loc), *b_c = gkyl_array_cfetch(b, loc);
    for (int k = 0; k < s->basis.num_basis; ++k) {
      max_diff = fmax(max_diff, fabs(a_c[k] - b_c[k]));
    }
  }
  return max_diff;
}

// L2 norm of a-b over the domain (orthonormal basis).
static double
bs_test_l2_diff(
  const struct bs_test_setup *s, const struct gkyl_array *a, const struct gkyl_array *b
)
{
  double cell_vol = s->grid.cellVolume / 8.0, sum = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&s->local, iter.idx);
    const double *a_c = gkyl_array_cfetch(a, loc), *b_c = gkyl_array_cfetch(b, loc);
    for (int k = 0; k < s->basis.num_basis; ++k) {
      sum += cell_vol * pow(a_c[k] - b_c[k], 2);
    }
  }
  return sqrt(sum);
}

// Integral of the field over the domain.
static double
bs_test_integral(const struct bs_test_setup *s, const struct gkyl_array *f)
{
  double sum = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->local);
  while (gkyl_range_iter_next(&iter)) {
    const double *f_c = gkyl_array_cfetch(f, gkyl_range_idx(&s->local, iter.idx));
    sum += f_c[0];
  }
  return sum * s->grid.cellVolume / pow(2.0, 1.5);
}

static void
test_binormal_shift_zero_shift(bool use_gpu)
{
  // S = 0 is the identity.
  struct bs_test_setup s;
  bs_test_setup_init(&s, (int[]){4, 8, 6});
  struct bs_test_ctx ctx = {.shift_amp = 0.0, .shift_varies_in_z = true, .field_varies_in_y = true};
  struct gkyl_array *fin = bs_test_project(&s, bs_test_field_func, &ctx);
  for (int nq = 2; nq <= 4; ++nq) {
    struct gkyl_array *fout = bs_test_shift_field(&s, &ctx, nq, fin, use_gpu);
    double diff = bs_test_max_diff(&s, fin, fout);
    TEST_CHECK(diff < 1e-13);
    TEST_MSG("num_quad=%d: max |fout - fin| = %g", nq, diff);
    gkyl_array_release(fout);
  }
  gkyl_array_release(fin);
}

static void
test_binormal_shift_y_independent(bool use_gpu)
{
  // A field that does not depend on y is unchanged by any shift.
  struct bs_test_setup s;
  bs_test_setup_init(&s, (int[]){4, 8, 6});
  struct bs_test_ctx ctx = {
    .shift_amp = 0.37,
    .shift_varies_in_z = true,
    .field_varies_in_y = false,
  };
  struct gkyl_array *fin = bs_test_project(&s, bs_test_field_func, &ctx);
  struct gkyl_array *fout = bs_test_shift_field(&s, &ctx, 3, fin, use_gpu);
  double diff = bs_test_max_diff(&s, fin, fout);
  TEST_CHECK(diff < 1e-12);
  TEST_MSG("max |fout - fin| = %g", diff);
  gkyl_array_release(fout);
  gkyl_array_release(fin);
}

static void
test_binormal_shift_conservation(bool use_gpu)
{
  // The integral over the domain is conserved for a sheared, z-dependent shift.
  struct bs_test_setup s;
  bs_test_setup_init(&s, (int[]){4, 8, 6});
  struct bs_test_ctx ctx = {.shift_amp = 0.37, .shift_varies_in_z = true, .field_varies_in_y = true};
  struct gkyl_array *fin = bs_test_project(&s, bs_test_field_func, &ctx);
  double int_in = bs_test_integral(&s, fin);
  for (int nq = 2; nq <= 5; ++nq) {
    struct gkyl_array *fout = bs_test_shift_field(&s, &ctx, nq, fin, use_gpu);
    double int_out = bs_test_integral(&s, fout);
    TEST_CHECK(gkyl_compare_double(int_in, int_out, 1e-13));
    TEST_MSG("num_quad=%d: integral in = %.16e, out = %.16e", nq, int_in, int_out);
    gkyl_array_release(fout);
  }
  gkyl_array_release(fin);
}

static void
test_binormal_shift_multi_block(bool use_gpu)
{
  // An array with several num_basis blocks is shifted block by block.
  struct bs_test_setup s;
  bs_test_setup_init(&s, (int[]){4, 8, 6});
  struct bs_test_ctx ctx = {.shift_amp = 0.37, .shift_varies_in_z = true, .field_varies_in_y = true};
  struct gkyl_array *fin = bs_test_project(&s, bs_test_field_func, &ctx);
  struct gkyl_array *fout = bs_test_shift_field(&s, &ctx, 4, fin, use_gpu);

  int nb = s.basis.num_basis;
  long vol = s.local_ext.volume;
  struct gkyl_binormal_shift *bs = gkyl_binormal_shift_inew(&(struct gkyl_binormal_shift_inp){
    .shift_dir = 1,
    .shear_dir = 0,
    .par_dir = 2,
    .grid = &s.grid,
    .basis = &s.basis,
    .local = &s.local,
    .local_ext = &s.local_ext,
    .shift_func = bs_test_shift_func,
    .shift_func_ctx = &ctx,
    .num_quad = 4,
    .use_gpu = use_gpu,
  });
  // Blocks: fin and 2*fin.
  struct gkyl_array *fin2_ho = gkyl_array_new(GKYL_DOUBLE, 2 * nb, vol);
  gkyl_array_set_offset(fin2_ho, 1.0, fin, 0);
  gkyl_array_set_offset(fin2_ho, 2.0, fin, nb);
  struct gkyl_array *fin2 = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * nb, vol) :
                                      gkyl_array_acquire(fin2_ho);
  struct gkyl_array *fout2 = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, 2 * nb, vol) :
                                       gkyl_array_new(GKYL_DOUBLE, 2 * nb, vol);
  gkyl_array_copy(fin2, fin2_ho);
  gkyl_binormal_shift_advance(bs, fin2, fout2);
  struct gkyl_array *fout2_ho = gkyl_array_new(GKYL_DOUBLE, 2 * nb, vol);
  gkyl_array_copy(fout2_ho, fout2);

  struct gkyl_array *blk = gkyl_array_new(GKYL_DOUBLE, nb, vol);
  for (int b = 0; b < 2; ++b) {
    gkyl_array_set_offset_range(blk, 1.0 / (b + 1), fout2_ho, b * nb, &s.local);
    double diff = bs_test_max_diff(&s, blk, fout);
    TEST_CHECK(diff < 1e-13);
    TEST_MSG("block %d: max |fout - single-block shift| = %g", b, diff);
  }

  gkyl_array_release(blk);
  gkyl_array_release(fout2_ho);
  gkyl_array_release(fout2);
  gkyl_array_release(fin2);
  gkyl_array_release(fin2_ho);
  gkyl_binormal_shift_release(bs);
  gkyl_array_release(fout);
  gkyl_array_release(fin);
}

static void
test_binormal_shift_z_independent_matches_twistshift(void)
{
  // For a shift that does not depend on z the result equals twistshift_dg
  // applied to each z plane.
  struct bs_test_setup s;
  bs_test_setup_init(&s, (int[]){4, 8, 6});
  struct bs_test_ctx ctx = {
    .shift_amp = 0.37,
    .shift_varies_in_z = false,
    .field_varies_in_y = true,
  };
  struct gkyl_array *fin = bs_test_project(&s, bs_test_field_func, &ctx);
  struct gkyl_array *fout = bs_test_shift_field(&s, &ctx, 2, fin, false);

  struct gkyl_array *fref = gkyl_array_new(GKYL_DOUBLE, s.basis.num_basis, s.local_ext.volume);
  gkyl_array_copy(fref, fin);
  for (int k = s.local.lower[2]; k <= s.local.upper[2]; ++k) {
    int lo[] = {s.local.lower[0], s.local.lower[1], k},
        hi[] = {s.local.upper[0], s.local.upper[1], k};
    struct gkyl_range plane_r;
    gkyl_sub_range_init(&plane_r, &s.local_ext, lo, hi);
    struct gkyl_twistshift_dg *ts = gkyl_twistshift_dg_inew(&(struct gkyl_twistshift_dg_inp){
      .bc_dir = 2,
      .shift_dir = 1,
      .shear_dir = 0,
      .edge = GKYL_LOWER_EDGE,
      .cdim = 3,
      .bcdir_ext_update_r = &plane_r,
      .num_ghost = (int[]){1, 1, 1},
      .basis = &s.basis,
      .grid = &s.grid,
      .shift_func = bs_test_shift_x_func,
      .shift_func_ctx = &ctx,
      .use_gpu = false,
    });
    gkyl_twistshift_dg_advance(ts, fref, fref);
    gkyl_twistshift_dg_release(ts);
  }

  double diff = bs_test_max_diff(&s, fref, fout);
  TEST_CHECK(diff < 1e-13);
  TEST_MSG("max |fout - twistshift| = %g", diff);
  gkyl_array_release(fref);
  gkyl_array_release(fout);
  gkyl_array_release(fin);
}

static void
test_binormal_shift_convergence(void)
{
  // The L2 error relative to the projection of the exact shifted field
  // decreases at second order when all directions are refined.
  struct bs_test_ctx ctx = {.shift_amp = 0.37, .shift_varies_in_z = true, .field_varies_in_y = true};
  const int num_res = 3, nq[] = {2, 4};
  double err[2][3];
  for (int iq = 0; iq < 2; ++iq) {
    for (int r = 0; r < num_res; ++r) {
      int fac = 1 << r;
      struct bs_test_setup s;
      bs_test_setup_init(&s, (int[]){4 * fac, 8 * fac, 6 * fac});
      struct gkyl_array *fin = bs_test_project(&s, bs_test_field_func, &ctx);
      struct gkyl_array *fex = bs_test_project(&s, bs_test_shifted_field_func, &ctx);
      struct gkyl_array *fout = bs_test_shift_field(&s, &ctx, nq[iq], fin, false);
      err[iq][r] = bs_test_l2_diff(&s, fout, fex);
      gkyl_array_release(fout);
      gkyl_array_release(fex);
      gkyl_array_release(fin);
    }
    for (int r = 1; r < num_res; ++r) {
      double order = log2(err[iq][r - 1] / err[iq][r]);
      TEST_CHECK(order > 1.8);
      TEST_MSG(
        "num_quad=%d: L2 errors %g -> %g, order %g", nq[iq], err[iq][r - 1], err[iq][r], order
      );
    }
  }
}

#ifdef GKYL_HAVE_CUDA
static void
test_binormal_shift_gpu_matches_cpu(void)
{
  struct bs_test_setup s;
  bs_test_setup_init(&s, (int[]){4, 8, 6});
  struct bs_test_ctx ctx = {.shift_amp = 0.37, .shift_varies_in_z = true, .field_varies_in_y = true};
  struct gkyl_array *fin = bs_test_project(&s, bs_test_field_func, &ctx);
  struct gkyl_array *fout_ho = bs_test_shift_field(&s, &ctx, 4, fin, false);
  struct gkyl_array *fout_dev = bs_test_shift_field(&s, &ctx, 4, fin, true);
  double diff = bs_test_max_diff(&s, fout_ho, fout_dev);
  TEST_CHECK(diff < 1e-13);
  TEST_MSG("max |GPU - CPU| = %g", diff);
  gkyl_array_release(fout_dev);
  gkyl_array_release(fout_ho);
  gkyl_array_release(fin);
}
#endif

void
test_binormal_shift_multi_block_ho(void)
{
  test_binormal_shift_multi_block(false);
}

void
test_binormal_shift_zero_shift_ho(void)
{
  test_binormal_shift_zero_shift(false);
}

void
test_binormal_shift_y_independent_ho(void)
{
  test_binormal_shift_y_independent(false);
}

void
test_binormal_shift_conservation_ho(void)
{
  test_binormal_shift_conservation(false);
}

#ifdef GKYL_HAVE_CUDA
void
test_binormal_shift_zero_shift_dev(void)
{
  test_binormal_shift_zero_shift(true);
}

void
test_binormal_shift_y_independent_dev(void)
{
  test_binormal_shift_y_independent(true);
}

void
test_binormal_shift_conservation_dev(void)
{
  test_binormal_shift_conservation(true);
}

void
test_binormal_shift_multi_block_dev(void)
{
  test_binormal_shift_multi_block(true);
}
#endif

TEST_LIST = {
  {"binormal_shift_zero_shift_ho", test_binormal_shift_zero_shift_ho},
  {"binormal_shift_y_independent_ho", test_binormal_shift_y_independent_ho},
  {"binormal_shift_conservation_ho", test_binormal_shift_conservation_ho},
  {"binormal_shift_multi_block_ho", test_binormal_shift_multi_block_ho},
  {"binormal_shift_z_independent_matches_twistshift",
   test_binormal_shift_z_independent_matches_twistshift},
  {"binormal_shift_convergence", test_binormal_shift_convergence},
#ifdef GKYL_HAVE_CUDA
  {"binormal_shift_zero_shift_dev", test_binormal_shift_zero_shift_dev},
  {"binormal_shift_y_independent_dev", test_binormal_shift_y_independent_dev},
  {"binormal_shift_conservation_dev", test_binormal_shift_conservation_dev},
  {"binormal_shift_multi_block_dev", test_binormal_shift_multi_block_dev},
  {"binormal_shift_gpu_matches_cpu", test_binormal_shift_gpu_matches_cpu},
#endif
  {NULL, NULL}
};
