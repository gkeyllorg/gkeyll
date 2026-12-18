/* Test the fem_poisson_perp_floating updater, which solves
 *   -nabla_perp . (eps nabla_perp phi) = rho
 * with the potential on the lower-x boundary and/or on biased lines being an unknown constant
 * that leaves no net charge on that set. 2x (x,z) or 3x (x,y,z) slab, periodic y, Dirichlet
 * upper x.
 *
 * test_slab: eps = eps0, rho = rho0 and a floating lower-x boundary, for which
 *   phi = phi_up + rho0 (1 - x^2)/(2 eps0),
 * so the floating potential is phi_up + rho0/(2 eps0). A nonzero phi_up exercises the offset
 * from the rhs = 0 solution.
 *
 * test_sets: spatially varying eps (with eps_xy != 0 in 3x) and rho, biased lines at the lower
 * and upper z ends of an interior x, and every combination of floating sets. Checks that the
 * bilinear form used for the capacitance matches the solver's, that the potential is constant
 * on each floating set, that each floating set carries no net charge, and that the solution
 * equals a direct solve with the floating potentials imposed as Dirichlet/bias values.
 */

#include <acutest.h>
#include <gkyl_array.h>
#include <gkyl_array_integrate.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_fem_poisson_perp.h>
#include <gkyl_fem_poisson_perp_floating.h>
#include <gkyl_null_comm.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <math.h>

static struct gkyl_array *
mkarr(bool use_gpu, long nc, long size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, size) :
                   gkyl_array_new(GKYL_DOUBLE, nc, size);
}

static const double eps0 = 1.5, rho0 = 2.0;

// The context of the functions below is the number of dimensions; y is ignorable in 2x.
static void
eval_eps_const(double t, const double *xn, double *fout, void *ctx)
{
  int ndim = *(int *)ctx;
  fout[0] = eps0;
  if (ndim == 3) {
    fout[1] = 0.0;
    fout[2] = eps0;
  }
}

static void
eval_rho_const(double t, const double *xn, double *fout, void *ctx)
{
  fout[0] = rho0;
}

static void
eval_eps_vary(double t, const double *xn, double *fout, void *ctx)
{
  int ndim = *(int *)ctx;
  double x = xn[0], y = ndim == 3 ? xn[1] : 0.0, z = xn[ndim - 1];
  fout[0] = 1.0 + 0.5 * x + 0.2 * cos(2.0 * M_PI * y) + 0.1 * sin(z);
  if (ndim == 3) {
    fout[1] = 0.3 + 0.1 * sin(2.0 * M_PI * y) * cos(z);
    fout[2] = 2.0 + x + 0.3 * sin(2.0 * M_PI * y);
  }
}

static void
eval_rho_vary(double t, const double *xn, double *fout, void *ctx)
{
  int ndim = *(int *)ctx;
  double x = xn[0], y = ndim == 3 ? xn[1] : 0.0, z = xn[ndim - 1];
  fout[0] = 0.5 + sin(M_PI * x) * cos(2.0 * M_PI * y) * (1.0 + 0.3 * z) + x * sin(z);
}

// Grid, ranges, coefficients and host updaters used to check the solution.
struct slab {
  bool use_gpu;
  int ndim, zdir;
  struct gkyl_rect_grid grid;
  struct gkyl_basis basis;
  struct gkyl_range local, local_ext;
  struct gkyl_comm *comm;
  struct gkyl_array *eps, *rho; // On the device if use_gpu.
  struct gkyl_array *eps_ho, *rho_ho, *buffer_ho;
  struct gkyl_array_integrate *integ, *integ_form;
};

static void
slab_new(struct slab *sl, int ndim, bool vary, bool use_gpu)
{
  sl->use_gpu = use_gpu;
  sl->ndim = ndim;
  sl->zdir = ndim - 1;
  // x in [0,1], z in [-pi,pi] and, in 3x, y in [0,1].
  double lower[] = {0.0, ndim == 3 ? 0.0 : -M_PI, -M_PI};
  double upper[] = {1.0, ndim == 3 ? 1.0 : M_PI, M_PI};
  int cells[] = {8, ndim == 3 ? 6 : 4, 4};
  gkyl_rect_grid_init(&sl->grid, ndim, lower, upper, cells);
  gkyl_cart_modal_serendip(&sl->basis, ndim, 1);
  int ghost[] = {1, 1, 1};
  gkyl_create_grid_ranges(&sl->grid, ghost, &sl->local_ext, &sl->local);
  sl->comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.use_gpu = use_gpu});

  int nb = sl->basis.num_basis, num_eps = ndim == 3 ? 3 : 1;
  long vol = sl->local_ext.volume;
  sl->eps_ho = mkarr(false, num_eps * nb, vol);
  sl->rho_ho = mkarr(false, nb, vol);
  sl->buffer_ho = mkarr(false, nb, vol);
  gkyl_proj_on_basis *proj_eps = gkyl_proj_on_basis_new(
    &sl->grid, &sl->basis, 3, num_eps, vary ? eval_eps_vary : eval_eps_const, &sl->ndim
  );
  gkyl_proj_on_basis *proj_rho = gkyl_proj_on_basis_new(
    &sl->grid, &sl->basis, 3, 1, vary ? eval_rho_vary : eval_rho_const, &sl->ndim
  );
  gkyl_proj_on_basis_advance(proj_eps, 0.0, &sl->local, sl->eps_ho);
  gkyl_proj_on_basis_advance(proj_rho, 0.0, &sl->local, sl->rho_ho);
  gkyl_proj_on_basis_release(proj_eps);
  gkyl_proj_on_basis_release(proj_rho);

  sl->eps = mkarr(use_gpu, num_eps * nb, vol);
  sl->rho = mkarr(use_gpu, nb, vol);
  gkyl_array_copy(sl->eps, sl->eps_ho);
  gkyl_array_copy(sl->rho, sl->rho_ho);

  sl->integ =
    gkyl_array_integrate_new(&sl->grid, &sl->basis, 1, GKYL_ARRAY_INTEGRATE_OP_NONE, false);
  sl->integ_form = gkyl_array_integrate_new(
    &sl->grid, &sl->basis, 1, GKYL_ARRAY_INTEGRATE_OP_EPS_GRADPERP_SQ, false
  );
}

static void
slab_release(struct slab *sl)
{
  gkyl_comm_release(sl->comm);
  gkyl_array_release(sl->eps);
  gkyl_array_release(sl->rho);
  gkyl_array_release(sl->eps_ho);
  gkyl_array_release(sl->rho_ho);
  gkyl_array_release(sl->buffer_ho);
  gkyl_array_integrate_release(sl->integ);
  gkyl_array_integrate_release(sl->integ_form);
}

// a(f,f) = int eps |grad_perp f|^2 of a host field.
static double
slab_form(struct slab *sl, const struct gkyl_array *fin)
{
  double out[1];
  gkyl_array_integrate_advance(sl->integ_form, fin, 1.0, sl->eps_ho, &sl->local, &sl->local, out);
  return out[0];
}

// a(f,g) of two host fields.
static double
slab_cross_form(struct slab *sl, const struct gkyl_array *fin, const struct gkyl_array *gin)
{
  gkyl_array_set(sl->buffer_ho, 1.0, fin);
  gkyl_array_accumulate(sl->buffer_ho, 1.0, gin);
  return 0.5 * (slab_form(sl, sl->buffer_ho) - slab_form(sl, fin) - slab_form(sl, gin));
}

// int f g of two host fields.
static double
slab_inner(struct slab *sl, const struct gkyl_array *fin, const struct gkyl_array *gin)
{
  double out[1];
  gkyl_dg_mul_op_range(&sl->basis, 0, sl->buffer_ho, 0, fin, 0, gin, &sl->local);
  gkyl_array_integrate_advance(sl->integ, sl->buffer_ho, 1.0, NULL, &sl->local, NULL, out);
  return out[0];
}

// Maximum deviation from val of a host field on the nodes at the logical coordinate x_node
// (-1 or 1) of the cells with x index ix. If z_ends, only on the nodes at the ends of z.
static double
slab_dev_x_nodes(
  struct slab *sl, const struct gkyl_array *fin, int ix, double x_node, bool z_ends, double val
)
{
  double dev = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &sl->local);
  while (gkyl_range_iter_next(&iter)) {
    if (iter.idx[0] != ix) {
      continue;
    }
    const double *fin_c = gkyl_array_cfetch(fin, gkyl_range_idx(&sl->local, iter.idx));
    for (int corner = 0; corner < 4; corner++) {
      // Logical coordinates of the node (y is overwritten by z in 2x).
      double z_node = corner / 2 ? 1.0 : -1.0;
      double node[3] = {x_node, corner % 2 ? 1.0 : -1.0};
      node[sl->zdir] = z_node;
      int iz_end = z_node < 0.0 ? sl->local.lower[sl->zdir] : sl->local.upper[sl->zdir];
      if (!z_ends || iter.idx[sl->zdir] == iz_end) {
        dev = fmax(dev, fabs(sl->basis.eval_expand(node, fin_c) - val));
      }
    }
  }
  return dev;
}

static void
test_slab(int ndim, bool use_gpu)
{
  struct slab sl;
  slab_new(&sl, ndim, false, use_gpu);

  double phi_up = 0.3;
  struct gkyl_poisson_bc bcs = {
    .lo_type = {GKYL_POISSON_DIRICHLET, GKYL_POISSON_PERIODIC},
    .up_type = {GKYL_POISSON_DIRICHLET, GKYL_POISSON_PERIODIC},
    .lo_value = {{7.0}}, // Ignored.
    .up_value = {{phi_up}},
  };
  struct gkyl_fem_poisson_perp_floating_inp inp = {
    .grid = &sl.grid,
    .basis = sl.basis,
    .local = &sl.local,
    .local_ext = &sl.local_ext,
    .bcs = &bcs,
    .float_lower_x = true,
    .epsilon = sl.eps,
    .comm = sl.comm,
    .use_gpu = use_gpu,
  };
  struct gkyl_fem_poisson_perp_floating *floating = gkyl_fem_poisson_perp_floating_inew(&inp);
  TEST_CHECK(gkyl_fem_poisson_perp_floating_num_sets(floating) == 1);

  struct gkyl_array *phi = mkarr(use_gpu, sl.basis.num_basis, sl.local_ext.volume);
  struct gkyl_array *phi_ho = mkarr(false, sl.basis.num_basis, sl.local_ext.volume);
  gkyl_fem_poisson_perp_floating_advance(floating, sl.rho, phi);
  gkyl_fem_poisson_perp_floating_accumulate(floating, phi);
  gkyl_array_copy(phi_ho, phi);

  // Floating potential.
  double potential = gkyl_fem_poisson_perp_floating_potentials(floating)[0];
  double potential_exact = phi_up + rho0 / (2.0 * eps0);
  TEST_CHECK(gkyl_compare(potential, potential_exact, 1e-12));
  TEST_MSG("potential %.14e, expected %.14e", potential, potential_exact);

  // The FEM solution of this 1D problem is exact at the nodes.
  double err = slab_dev_x_nodes(&sl, phi_ho, sl.local.lower[0], -1.0, false, potential_exact);
  for (int ix = sl.local.lower[0]; ix <= sl.local.upper[0]; ix++) {
    double x_up = sl.grid.lower[0] + ix * sl.grid.dx[0];
    double phi_exact = phi_up + rho0 * (1.0 - x_up * x_up) / (2.0 * eps0);
    err = fmax(err, slab_dev_x_nodes(&sl, phi_ho, ix, 1.0, false, phi_exact));
  }
  TEST_CHECK(err < 1e-12);
  TEST_MSG("max nodal error %.3e", err);

  gkyl_array_release(phi);
  gkyl_array_release(phi_ho);
  gkyl_fem_poisson_perp_floating_release(floating);
  slab_release(&sl);
}

static void
test_sets(int ndim, bool float_lower_x, bool float_bias_lines, bool use_gpu)
{
  struct slab sl;
  slab_new(&sl, ndim, true, use_gpu);
  int nb = sl.basis.num_basis;
  long vol = sl.local_ext.volume;

  double phi_lo = 0.7, phi_up = 0.3, phi_line = 0.2; // Values of the sets that do not float.
  int ix_line = 4; // The lines are on the upper x face of this cell.
  double x_line = sl.grid.lower[0] + ix_line * sl.grid.dx[0];
  struct gkyl_poisson_bc bcs = {
    .lo_type = {GKYL_POISSON_DIRICHLET, GKYL_POISSON_PERIODIC},
    .up_type = {GKYL_POISSON_DIRICHLET, GKYL_POISSON_PERIODIC},
    .lo_value = {{phi_lo}},
    .up_value = {{phi_up}},
  };
  struct gkyl_poisson_bias_line lines[] = {
    {
      .perp_dirs = {0, sl.zdir},
      .perp_coords = {x_line, sl.grid.lower[sl.zdir]},
      .val = phi_line,
    },
    {
      .perp_dirs = {0, sl.zdir},
      .perp_coords = {x_line, sl.grid.upper[sl.zdir]},
      .val = phi_line,
    },
  };
  struct gkyl_poisson_bias_line_list line_list = {.num_bias_line = 2, .bl = lines};
  struct gkyl_fem_poisson_perp_floating_inp inp = {
    .grid = &sl.grid,
    .basis = sl.basis,
    .local = &sl.local,
    .local_ext = &sl.local_ext,
    .bcs = &bcs,
    .bias_line_list = &line_list,
    .float_lower_x = float_lower_x,
    .float_bias_lines = float_bias_lines,
    .epsilon = sl.eps,
    .comm = sl.comm,
    .use_gpu = use_gpu,
  };
  struct gkyl_fem_poisson_perp_floating *floating = gkyl_fem_poisson_perp_floating_inew(&inp);
  int num_sets = gkyl_fem_poisson_perp_floating_num_sets(floating);
  TEST_CHECK(num_sets == (float_lower_x ? 1 : 0) + (float_bias_lines ? 1 : 0));

  struct gkyl_array *phi = mkarr(use_gpu, nb, vol), *rho_zero = mkarr(use_gpu, nb, vol);
  struct gkyl_array *phi_ho = mkarr(false, nb, vol), *phi_zero_ho = mkarr(false, nb, vol);
  struct gkyl_array *phi_homog_ho = mkarr(false, nb, vol);
  struct gkyl_array *response_ho[GKYL_FEM_POISSON_PERP_FLOATING_MAX_SETS];

  // Grounded solutions with rho = 0 and with rho. Their difference vanishes on every pinned
  // node, so it must be a-orthogonal to the unit responses if the form matches the solver's.
  gkyl_array_clear(rho_zero, 0.0);
  gkyl_fem_poisson_perp_floating_advance(floating, rho_zero, phi);
  gkyl_array_copy(phi_zero_ho, phi);
  gkyl_fem_poisson_perp_floating_advance(floating, sl.rho, phi);
  gkyl_array_copy(phi_homog_ho, phi);
  gkyl_array_accumulate(phi_homog_ho, -1.0, phi_zero_ho);
  double form_homog = slab_form(&sl, phi_homog_ho);
  for (int k = 0; k < num_sets; k++) {
    response_ho[k] = mkarr(false, nb, vol);
    gkyl_array_copy(response_ho[k], gkyl_fem_poisson_perp_floating_response(floating, k));
    double cross = slab_cross_form(&sl, response_ho[k], phi_homog_ho);
    TEST_CHECK(fabs(cross) < 1e-11 * sqrt(slab_form(&sl, response_ho[k]) * form_homog));
    TEST_MSG("set %d: a(psi,phi_homog) = %.3e", k, cross);
  }

  // Full solution.
  gkyl_fem_poisson_perp_floating_accumulate(floating, phi);
  gkyl_array_copy(phi_ho, phi);
  const double *potentials = gkyl_fem_poisson_perp_floating_potentials(floating);
  double potential_lo = float_lower_x ? potentials[0] : phi_lo;
  double potential_line = float_bias_lines ? potentials[num_sets - 1] : phi_line;

  // The potential is constant on the lower-x boundary and on the lines (the latter are seen
  // by the cells on either side of them in x).
  double dev_lo = slab_dev_x_nodes(&sl, phi_ho, sl.local.lower[0], -1.0, false, potential_lo);
  TEST_CHECK(dev_lo < 1e-11);
  TEST_MSG("deviation on the lower-x boundary %.3e", dev_lo);
  double dev_line = fmax(
    slab_dev_x_nodes(&sl, phi_ho, ix_line, 1.0, true, potential_line),
    slab_dev_x_nodes(&sl, phi_ho, ix_line + 1, -1.0, true, potential_line)
  );
  TEST_CHECK(dev_line < 1e-11);
  TEST_MSG("deviation on the lines %.3e", dev_line);

  // Each floating set carries no net charge: a(psi_k,phi) = int rho psi_k.
  for (int k = 0; k < num_sets; k++) {
    double charge = slab_inner(&sl, sl.rho_ho, response_ho[k]);
    double flux = slab_cross_form(&sl, response_ho[k], phi_ho);
    TEST_CHECK(fabs(flux - charge) < 1e-10 * fmax(1.0, fabs(charge)));
    TEST_MSG("set %d: a(psi,phi) = %.14e, int rho psi = %.14e", k, flux, charge);
  }

  // Same solution as a direct solve with the floating potentials imposed.
  bcs.lo_value[0].v[0] = potential_lo;
  lines[0].val = potential_line;
  lines[1].val = potential_line;
  struct gkyl_fem_poisson_perp *poisson = gkyl_fem_poisson_perp_new(
    &sl.local, &sl.grid, sl.basis, &bcs, &line_list, sl.eps, NULL, use_gpu
  );
  struct gkyl_array *phi_direct = mkarr(use_gpu, nb, vol);
  struct gkyl_array *phi_direct_ho = mkarr(false, nb, vol);
  gkyl_fem_poisson_perp_set_rhs(poisson, sl.rho);
  gkyl_fem_poisson_perp_solve(poisson, phi_direct);
  gkyl_array_copy(phi_direct_ho, phi_direct);
  double diff = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &sl.local);
  while (gkyl_range_iter_next(&iter)) {
    long linidx = gkyl_range_idx(&sl.local, iter.idx);
    const double *phi_c = gkyl_array_cfetch(phi_ho, linidx);
    const double *phi_direct_c = gkyl_array_cfetch(phi_direct_ho, linidx);
    for (int i = 0; i < nb; i++) {
      diff = fmax(diff, fabs(phi_c[i] - phi_direct_c[i]));
    }
  }
  TEST_CHECK(diff < 1e-11);
  TEST_MSG("max difference with the direct solve %.3e", diff);

  gkyl_fem_poisson_perp_release(poisson);
  gkyl_array_release(phi_direct);
  gkyl_array_release(phi_direct_ho);
  for (int k = 0; k < num_sets; k++) {
    gkyl_array_release(response_ho[k]);
  }
  gkyl_array_release(phi);
  gkyl_array_release(rho_zero);
  gkyl_array_release(phi_ho);
  gkyl_array_release(phi_zero_ho);
  gkyl_array_release(phi_homog_ho);
  gkyl_fem_poisson_perp_floating_release(floating);
  slab_release(&sl);
}

void
test_floating_slab_2x_ho(void)
{
  test_slab(2, false);
}

void
test_floating_slab_3x_ho(void)
{
  test_slab(3, false);
}

void
test_floating_lower_x_2x_ho(void)
{
  test_sets(2, true, false, false);
}

void
test_floating_lower_x_3x_ho(void)
{
  test_sets(3, true, false, false);
}

void
test_floating_lines_2x_ho(void)
{
  test_sets(2, false, true, false);
}

void
test_floating_lines_3x_ho(void)
{
  test_sets(3, false, true, false);
}

void
test_floating_both_2x_ho(void)
{
  test_sets(2, true, true, false);
}

void
test_floating_both_3x_ho(void)
{
  test_sets(3, true, true, false);
}

#ifdef GKYL_HAVE_CUDA
void
test_floating_slab_2x_dev(void)
{
  test_slab(2, true);
}

void
test_floating_slab_3x_dev(void)
{
  test_slab(3, true);
}

void
test_floating_lower_x_2x_dev(void)
{
  test_sets(2, true, false, true);
}

void
test_floating_lower_x_3x_dev(void)
{
  test_sets(3, true, false, true);
}

void
test_floating_lines_2x_dev(void)
{
  test_sets(2, false, true, true);
}

void
test_floating_lines_3x_dev(void)
{
  test_sets(3, false, true, true);
}

void
test_floating_both_2x_dev(void)
{
  test_sets(2, true, true, true);
}

void
test_floating_both_3x_dev(void)
{
  test_sets(3, true, true, true);
}
#endif

TEST_LIST = {
  {"test_slab_2x", test_floating_slab_2x_ho},
  {"test_slab_3x", test_floating_slab_3x_ho},
  {"test_lower_x_2x", test_floating_lower_x_2x_ho},
  {"test_lower_x_3x", test_floating_lower_x_3x_ho},
  {"test_lines_2x", test_floating_lines_2x_ho},
  {"test_lines_3x", test_floating_lines_3x_ho},
  {"test_both_2x", test_floating_both_2x_ho},
  {"test_both_3x", test_floating_both_3x_ho},
#ifdef GKYL_HAVE_CUDA
  {"gpu_test_slab_2x", test_floating_slab_2x_dev},
  {"gpu_test_slab_3x", test_floating_slab_3x_dev},
  {"gpu_test_lower_x_2x", test_floating_lower_x_2x_dev},
  {"gpu_test_lower_x_3x", test_floating_lower_x_3x_dev},
  {"gpu_test_lines_2x", test_floating_lines_2x_dev},
  {"gpu_test_lines_3x", test_floating_lines_3x_dev},
  {"gpu_test_both_2x", test_floating_both_2x_dev},
  {"gpu_test_both_3x", test_floating_both_3x_dev},
#endif
  {NULL, NULL}
};
