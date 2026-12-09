#include <acutest.h>
#include <math.h>
#include <gkyl_array.h>
#include <gkyl_array_rio.h>
#include <gkyl_array_ops.h>
#include <gkyl_eval_on_nodes.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_util.h>
#include <gkyl_basis.h>
#include <gkyl_nodal_ops.h>
#ifdef GKYL_HAVE_CUDA
#include <cuda_runtime.h>
#endif

void
check_same(
  struct gkyl_range range, struct gkyl_basis basis, struct gkyl_array *field1,
  struct gkyl_array *field2
)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &range);
  while (gkyl_range_iter_next(&iter)) {
    long lidx = gkyl_range_idx(&range, iter.idx);
    const double *f1 = gkyl_array_cfetch(field1, lidx);
    const double *f2 = gkyl_array_cfetch(field2, lidx);
    for (int i = 0; i < basis.num_basis; i++) {
      TEST_CHECK(gkyl_compare(f1[i], f2[i], 1e-10));
    }
  }
}

void
proj_func(double t, const double *xn, double *fout, void *ctx)
{
  fout[0] = cos(xn[0]) * sin(xn[1]);
}

void
proj_func3d(double t, const double *xn, double *fout, void *ctx)
{
  fout[0] = cos(2 * xn[0]) * sin(xn[1]) * xn[2] * xn[2] * xn[2];
}

void
test_nodal_ops_p1_2x_ho()
{
  // create  grid, ranges, basis
  double lower[] = {0.0, -1.5}, upper[] = {1.5, 1.5};
  int cells[] = {8, 16};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);
  struct gkyl_range local, local_ext;
  int nghost[GKYL_MAX_CDIM] = {1, 1};
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);
  int poly_order = 1;
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 2, poly_order);
  bool use_gpu = false;
#ifdef GKYL_HAVE_CUDA
  use_gpu = true;
  struct gkyl_basis *basis_on_dev = gkyl_cu_malloc(sizeof(struct gkyl_basis));
  gkyl_cart_modal_serendip_cu_dev(basis_on_dev, 2, poly_order);
#else
  struct gkyl_basis *basis_on_dev = &basis;
#endif

  // Project initial function
  struct gkyl_array *funcdg = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  struct gkyl_eval_on_nodes *eon = gkyl_eval_on_nodes_new(&grid, &basis, 1, &proj_func, 0);
  gkyl_eval_on_nodes_advance(eon, 0.0, &local, funcdg);
  // gkyl_grid_sub_array_write(&grid, &local, 0, funcdg, "proj_func.gkyl");
#ifdef GKYL_HAVE_CUDA
  struct gkyl_array *funcdg_dev =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  gkyl_array_copy(funcdg_dev, funcdg);
#else
  struct gkyl_array *funcdg_dev = funcdg;
#endif

  // Construct nrange and nodal field
  int nodes[3] = {1, 1, 1};
  for (int d = 0; d < grid.ndim; ++d) {
    nodes[d] = grid.cells[d] + 1;
  }
  struct gkyl_range nrange;
  gkyl_range_init_from_shape(&nrange, grid.ndim, nodes);
  struct gkyl_array *nodal_fld = gkyl_array_new(GKYL_DOUBLE, grid.ndim, nrange.volume);
#ifdef GKYL_HAVE_CUDA
  struct gkyl_array *nodal_fld_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, grid.ndim, nrange.volume);
#else
  struct gkyl_array *nodal_fld_dev = nodal_fld;
#endif

  // Create output field
  struct gkyl_array *funcdg2 = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
#ifdef GKYL_HAVE_CUDA
  struct gkyl_array *funcdg2_dev =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
#else
  struct gkyl_array *funcdg2_dev = funcdg2;
#endif

  // Trnasform forward and back
  struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&basis, &grid, use_gpu);
  gkyl_nodal_ops_m2n(n2m, basis_on_dev, &grid, &nrange, &local, 1, nodal_fld_dev, funcdg_dev, false);
  gkyl_nodal_ops_n2m(
    n2m, basis_on_dev, &grid, &nrange, &local, 1, nodal_fld_dev, funcdg2_dev, false
  );

#ifdef GKYL_HAVE_CUDA
  gkyl_array_copy(funcdg2, funcdg2_dev);
#endif
  check_same(local, basis, funcdg, funcdg2);
  // gkyl_grid_sub_array_write(&grid, &local, 0, funcdg2, "proj_func2.gkyl");

#ifdef GKYL_HAVE_CUDA
  gkyl_cu_free(basis_on_dev);
  gkyl_array_release(funcdg_dev);
  gkyl_array_release(funcdg2_dev);
  gkyl_array_release(nodal_fld_dev);
#endif
  gkyl_array_release(funcdg);
  gkyl_array_release(funcdg2);
  gkyl_array_release(nodal_fld);
  gkyl_eval_on_nodes_release(eon);
  gkyl_nodal_ops_release(n2m);
}

void
test_nodal_ops_p1_3x_ho()
{
  // create  grid, ranges, basis
  double lower[] = {0.0, -1.5, -1.0}, upper[] = {1.5, 1.5, 1.0};
  int cells[] = {2, 4, 2};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 3, lower, upper, cells);
  struct gkyl_range local, local_ext;
  int nghost[GKYL_MAX_CDIM] = {1, 1, 1};
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);
  int poly_order = 1;
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 3, poly_order);
  bool use_gpu = false;
#ifdef GKYL_HAVE_CUDA
  use_gpu = true;
  struct gkyl_basis *basis_on_dev = gkyl_cu_malloc(sizeof(struct gkyl_basis));
  gkyl_cart_modal_serendip_cu_dev(basis_on_dev, 3, poly_order);
#else
  struct gkyl_basis *basis_on_dev = &basis;
#endif

  // Project initial function
  struct gkyl_array *funcdg = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  struct gkyl_eval_on_nodes *eon = gkyl_eval_on_nodes_new(&grid, &basis, 1, &proj_func3d, 0);
  gkyl_eval_on_nodes_advance(eon, 0.0, &local, funcdg);
  // gkyl_grid_sub_array_write(&grid, &local, 0, funcdg, "proj_func3d.gkyl");
#ifdef GKYL_HAVE_CUDA
  struct gkyl_array *funcdg_dev =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  gkyl_array_copy(funcdg_dev, funcdg);
#else
  struct gkyl_array *funcdg_dev = funcdg;
#endif

  // Construct nrange and nodal field
  int nodes[3] = {1, 1, 1};
  for (int d = 0; d < grid.ndim; ++d) {
    nodes[d] = grid.cells[d] + 1;
  }
  struct gkyl_range nrange;
  gkyl_range_init_from_shape(&nrange, grid.ndim, nodes);
  struct gkyl_array *nodal_fld = gkyl_array_new(GKYL_DOUBLE, grid.ndim, nrange.volume);
#ifdef GKYL_HAVE_CUDA
  struct gkyl_array *nodal_fld_dev = gkyl_array_cu_dev_new(GKYL_DOUBLE, grid.ndim, nrange.volume);
#else
  struct gkyl_array *nodal_fld_dev = nodal_fld;
#endif

  // Create output field
  struct gkyl_array *funcdg2 = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
#ifdef GKYL_HAVE_CUDA
  struct gkyl_array *funcdg2_dev =
    gkyl_array_cu_dev_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
#else
  struct gkyl_array *funcdg2_dev = funcdg2;
#endif

  // Trnasform forward and back
  struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&basis, &grid, use_gpu);
  gkyl_nodal_ops_m2n(n2m, basis_on_dev, &grid, &nrange, &local, 1, nodal_fld_dev, funcdg_dev, false);
  gkyl_nodal_ops_n2m(
    n2m, basis_on_dev, &grid, &nrange, &local, 1, nodal_fld_dev, funcdg2_dev, false
  );

#ifdef GKYL_HAVE_CUDA
  gkyl_array_copy(funcdg2, funcdg2_dev);
#endif
  check_same(local, basis, funcdg, funcdg2);
  // gkyl_grid_sub_array_write(&grid, &local, 0, funcdg2, "proj_func3d_2.gkyl");

#ifdef GKYL_HAVE_CUDA
  gkyl_cu_free(basis_on_dev);
  gkyl_array_release(funcdg_dev);
  gkyl_array_release(funcdg2_dev);
  gkyl_array_release(nodal_fld_dev);
#endif
  gkyl_array_release(funcdg);
  gkyl_array_release(funcdg2);
  gkyl_array_release(nodal_fld);
  gkyl_eval_on_nodes_release(eon);
  gkyl_nodal_ops_release(n2m);
}

void
test_nodal_ops_p1_interior_2x_ho()
{
  // create  grid, ranges, basis
  double lower[] = {0.0, -1.5}, upper[] = {1.5, 1.5};
  int cells[] = {2, 4};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);
  struct gkyl_range local, local_ext;
  int nghost[GKYL_MAX_CDIM] = {1, 1};
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);
  int poly_order = 1;
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 2, poly_order);
  bool use_gpu = false;
  struct gkyl_basis *basis_on_dev = &basis;

  // Project initial function
  struct gkyl_array *funcdg = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  struct gkyl_eval_on_nodes *eon = gkyl_eval_on_nodes_new(&grid, &basis, 1, &proj_func, 0);
  gkyl_eval_on_nodes_advance(eon, 0.0, &local, funcdg);
  // gkyl_grid_sub_array_write(&grid, &local, 0, funcdg, "proj_func.gkyl");
  struct gkyl_array *funcdg_dev = funcdg;

  // Construct nrange and nodal field
  int nodes[3] = {1, 1, 1};
  for (int d = 0; d < grid.ndim; ++d) {
    nodes[d] = 2 * grid.cells[d];
  }
  struct gkyl_range nrange;
  gkyl_range_init_from_shape(&nrange, grid.ndim, nodes);
  struct gkyl_array *nodal_fld = gkyl_array_new(GKYL_DOUBLE, 1, nrange.volume);
  struct gkyl_array *nodal_fld_dev = nodal_fld;

  // Create output field
  struct gkyl_array *funcdg2 = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  struct gkyl_array *funcdg2_dev = funcdg2;

  // Trnasform forward and back
  struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&basis, &grid, use_gpu);
  gkyl_nodal_ops_m2n(n2m, basis_on_dev, &grid, &nrange, &local, 1, nodal_fld_dev, funcdg_dev, true);
  gkyl_nodal_ops_n2m(n2m, basis_on_dev, &grid, &nrange, &local, 1, nodal_fld_dev, funcdg2_dev, true);

  check_same(local, basis, funcdg, funcdg2);
  // gkyl_grid_sub_array_write(&grid, &local, 0, funcdg2, "proj_func2.gkyl");

  gkyl_array_release(funcdg);
  gkyl_array_release(funcdg2);
  gkyl_array_release(nodal_fld);
  gkyl_eval_on_nodes_release(eon);
  gkyl_nodal_ops_release(n2m);
}

void
test_nodal_ops_p1_interior_3x_ho()
{
  // create  grid, ranges, basis
  double lower[] = {0.0, -1.5, -1.0}, upper[] = {1.5, 1.5, 1.0};
  int cells[] = {2, 4, 2};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 3, lower, upper, cells);
  struct gkyl_range local, local_ext;
  int nghost[GKYL_MAX_CDIM] = {1, 1, 1};
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);
  int poly_order = 1;
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, 3, poly_order);
  bool use_gpu = false;
  struct gkyl_basis *basis_on_dev = &basis;

  // Project initial function
  struct gkyl_array *funcdg = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  struct gkyl_eval_on_nodes *eon = gkyl_eval_on_nodes_new(&grid, &basis, 1, &proj_func3d, 0);
  gkyl_eval_on_nodes_advance(eon, 0.0, &local, funcdg);
  // gkyl_grid_sub_array_write(&grid, &local, 0, funcdg, "proj_func3d.gkyl");
  struct gkyl_array *funcdg_dev = funcdg;

  // Construct nrange and nodal field
  int nodes[3] = {1, 1, 1};
  for (int d = 0; d < grid.ndim; ++d) {
    nodes[d] = grid.cells[d] * 2;
  }
  struct gkyl_range nrange;
  gkyl_range_init_from_shape(&nrange, grid.ndim, nodes);
  struct gkyl_array *nodal_fld = gkyl_array_new(GKYL_DOUBLE, grid.ndim, nrange.volume);
  struct gkyl_array *nodal_fld_dev = nodal_fld;

  // Create output field
  struct gkyl_array *funcdg2 = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  struct gkyl_array *funcdg2_dev = funcdg2;

  // Trnasform forward and back
  struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&basis, &grid, use_gpu);
  gkyl_nodal_ops_m2n(n2m, basis_on_dev, &grid, &nrange, &local, 1, nodal_fld_dev, funcdg_dev, true);
  gkyl_nodal_ops_n2m(n2m, basis_on_dev, &grid, &nrange, &local, 1, nodal_fld_dev, funcdg2_dev, true);

  check_same(local, basis, funcdg, funcdg2);
  // gkyl_grid_sub_array_write(&grid, &local, 0, funcdg2, "proj_func3d_2.gkyl");

  gkyl_array_release(funcdg);
  gkyl_array_release(funcdg2);
  gkyl_array_release(nodal_fld);
  gkyl_eval_on_nodes_release(eon);
  gkyl_nodal_ops_release(n2m);
}

void
test_p2_btype(enum gkyl_basis_type basis_type)
{
  // create  grid
  double lower[] = {0.0, -1.5}, upper[] = {1.5, 1.5};
  // as ellipitical surfaces are exact, we only need 1 cell in each
  // direction
  int cells[] = {8, 16};

  int poly_order = 2;
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, 2, lower, upper, cells);

  //  ranges
  struct gkyl_range local, local_ext;
  int nghost[GKYL_MAX_CDIM] = {1, 1};
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);

  //  basis function
  struct gkyl_basis basis;
  if (basis_type == GKYL_BASIS_MODAL_SERENDIPITY) {
    gkyl_cart_modal_serendip(&basis, 2, poly_order);
  }
  if (basis_type == GKYL_BASIS_MODAL_TENSOR) {
    gkyl_cart_modal_tensor(&basis, 2, poly_order);
  }

  struct gkyl_array *funcdg = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);

  gkyl_eval_on_nodes *eon = gkyl_eval_on_nodes_new(&grid, &basis, 1, &proj_func, 0);
  gkyl_eval_on_nodes_advance(eon, 0.0, &local, funcdg);
  gkyl_eval_on_nodes_release(eon);
  // gkyl_grid_sub_array_write(&grid, &local, 0, funcdg, "proj_func.gkyl");

  int nodes[3] = {1, 1, 1};

  for (int d = 0; d < grid.ndim; ++d) {
    nodes[d] = 2 * (grid.cells[d]) + 1;
  }

  struct gkyl_range nrange;
  gkyl_range_init_from_shape(&nrange, grid.ndim, nodes);

  struct gkyl_array *nodal_fld = gkyl_array_new(GKYL_DOUBLE, grid.ndim, nrange.volume);
  struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&basis, &grid, false);
  gkyl_nodal_ops_m2n(n2m, &basis, &grid, &nrange, &local, 1, nodal_fld, funcdg, false);

  struct gkyl_array *funcdg2 = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, local_ext.volume);
  gkyl_nodal_ops_n2m(n2m, &basis, &grid, &nrange, &local, 1, nodal_fld, funcdg2, false);
  gkyl_nodal_ops_release(n2m);
  check_same(local, basis, funcdg, funcdg2);
  // gkyl_grid_sub_array_write(&grid, &local, 0, funcdg2, "proj_func2.gkyl");

  gkyl_array_release(funcdg);
  gkyl_array_release(funcdg2);
  gkyl_array_release(nodal_fld);
}

void
test_nodal_ops_p2_ser_ho()
{
  return test_p2_btype(GKYL_BASIS_MODAL_SERENDIPITY);
}

void
test_nodal_ops_p2_tensor_ho()
{
  return test_p2_btype(GKYL_BASIS_MODAL_TENSOR);
}

#ifdef GKYL_HAVE_CUDA
void
test_nodal_ops_fast_dev()
{
  // Direct p1 GPU nodal_ops must not escalate cudaLimitStackSize.
  size_t sb = 0, sa = 0;
  cudaDeviceGetLimit(&sb, cudaLimitStackSize);
  test_nodal_ops_p1_2x_ho();
  test_nodal_ops_p1_3x_ho();
  cudaDeviceSynchronize();
  cudaDeviceGetLimit(&sa, cudaLimitStackSize);
  TEST_CHECK(sa == sb);

  // 2x and 3x p2 serendipity non-RDC fast path via public gkyl_nodal_ops_m2n / n2m.
  for (int ndim = 2; ndim <= 3; ++ndim) {
    struct gkyl_rect_grid grid;
    gkyl_rect_grid_init(
      &grid, ndim, (double[]){0.0, -1.5, -1.0}, (double[]){1.5, 1.5, 1.0},
      ndim == 2 ? (int[]){4, 6} : (int[]){2, 3, 2}
    );
    struct gkyl_range loc, ext, nrng;
    gkyl_create_grid_ranges(&grid, (int[]){1, 1, 1}, &ext, &loc);
    int nn[3] = {2 * grid.cells[0] + 1, 2 * grid.cells[1] + 1, ndim > 2 ? 2 * grid.cells[2] + 1 : 1};
    gkyl_range_init_from_shape(&nrng, ndim, nn);
    struct gkyl_basis b, *bd = gkyl_cart_modal_serendip_cu_dev_new(ndim, 2);
    gkyl_cart_modal_serendip(&b, ndim, 2);

    struct gkyl_array *fh = gkyl_array_new(GKYL_DOUBLE, b.num_basis, ext.volume),
                      *fd = gkyl_array_cu_dev_new(GKYL_DOUBLE, b.num_basis, ext.volume),
                      *f2d = gkyl_array_cu_dev_new(GKYL_DOUBLE, b.num_basis, ext.volume),
                      *f2h = gkyl_array_new(GKYL_DOUBLE, b.num_basis, ext.volume),
                      *nd = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, nrng.volume);
    struct gkyl_eval_on_nodes *eon =
      gkyl_eval_on_nodes_new(&grid, &b, 1, ndim == 2 ? &proj_func : &proj_func3d, 0);
    gkyl_eval_on_nodes_advance(eon, 0.0, &loc, fh);
    gkyl_array_copy(fd, fh);
    struct gkyl_nodal_ops *nop = gkyl_nodal_ops_new(&b, &grid, true);
    gkyl_nodal_ops_m2n(nop, bd, &grid, &nrng, &loc, 1, nd, fd, false);
    gkyl_nodal_ops_n2m(nop, bd, &grid, &nrng, &loc, 1, nd, f2d, false);
    gkyl_array_copy(f2h, f2d);
    check_same(loc, b, fh, f2h);

    gkyl_nodal_ops_release(nop);
    gkyl_cart_modal_basis_release_cu(bd);
    gkyl_eval_on_nodes_release(eon);
    struct gkyl_array *rel[] = {fh, fd, f2d, f2h, nd};
    for (int i = 0; i < 5; ++i) {
      gkyl_array_release(rel[i]);
    }
  }
}
#endif

TEST_LIST = {
  {"test_nodal_ops_p1_interior_2x_ho", test_nodal_ops_p1_interior_2x_ho},
  {"test_nodal_ops_p1_interior_3x_ho", test_nodal_ops_p1_interior_3x_ho},
  {"test_nodal_ops_p1_2x_ho", test_nodal_ops_p1_2x_ho},
  {"test_nodal_ops_p1_3x_ho", test_nodal_ops_p1_3x_ho},
  {"test_nodal_ops_p2_ser_ho", test_nodal_ops_p2_ser_ho},
  {"test_nodal_ops_p2_tensor_ho", test_nodal_ops_p2_tensor_ho},
#ifdef GKYL_HAVE_CUDA
  {"test_nodal_ops_fast_dev", test_nodal_ops_fast_dev},
#endif
  {NULL, NULL}
};
