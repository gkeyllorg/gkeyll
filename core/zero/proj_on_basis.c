#include <string.h>
#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_mat.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>

struct gkyl_proj_on_basis {
  struct gkyl_rect_grid grid;
  int num_quad; // number of quadrature points to use in each direction
  int num_ret_vals; // number of values returned by eval function
  evalf_t eval; // function to project
  void *ctx; // evaluation context

  int num_basis; // number of basis functions
  int tot_quad; // total number of quadrature points
  struct gkyl_array *ordinates; // ordinates for quadrature
  struct gkyl_array *weights; // weights for quadrature
  struct gkyl_array *basis_at_ords; // basis functions at ordinates
  // Quadrature matrix: weights[imu]*basis_k(ordinate imu), column-major tot_quad x num_basis.
  double *wbasis;

  proj_on_basis_c2p_t c2p; // Function transformin comp to phys coords.
  void *c2p_ctx; // Context for the c2p mapping.
};

// Identity comp to phys coord mapping, for when user doesn't provide a map.
static inline void
c2p_identity(const double *xcomp, double *xphys, void *ctx)
{
  struct gkyl_rect_grid *grid = ctx;
  int ndim = grid->ndim;
  for (int d = 0; d < ndim; d++) {
    xphys[d] = xcomp[d];
  }
}

struct gkyl_proj_on_basis *
gkyl_proj_on_basis_new(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *basis, int num_quad, int num_ret_vals,
  evalf_t eval, void *ctx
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
    .c2p_func = 0,
    .c2p_func_ctx = NULL,
  });
}

struct gkyl_proj_on_basis *
gkyl_proj_on_basis_inew(const struct gkyl_proj_on_basis_inp *inp)
{
  struct gkyl_proj_on_basis *up = gkyl_malloc(sizeof(struct gkyl_proj_on_basis));

  up->grid = *inp->grid;
  int num_quad = up->num_quad = inp->num_quad == 0 ? inp->basis->poly_order + 1 : inp->num_quad;
  int num_ret_vals = up->num_ret_vals = inp->num_ret_vals;
  up->eval = inp->eval;
  up->ctx = inp->ctx;
  up->num_basis = inp->basis->num_basis;

  if (inp->c2p_func == 0) {
    up->c2p = c2p_identity;
    up->c2p_ctx = &up->grid; // Use grid as the context since all we need is ndim.
  } else {
    up->c2p = inp->c2p_func;
    up->c2p_ctx = inp->c2p_func_ctx;
  }

  double ordinates1[num_quad], weights1[num_quad];

  if (inp->qtype == GKYL_GAUSS_QUAD) {
    if (num_quad <= gkyl_gauss_max) {
      // use pre-computed values if possible (these are more accurate
      // than computing them on the fly)
      memcpy(ordinates1, gkyl_gauss_ordinates[num_quad], sizeof(double[num_quad]));
      memcpy(weights1, gkyl_gauss_weights[num_quad], sizeof(double[num_quad]));
    } else {
      gkyl_gauleg(-1, 1, ordinates1, weights1, num_quad);
    }
  } else if (inp->qtype == GKYL_GAUSS_LOBATTO_QUAD) {
    assert((num_quad > 1) && (num_quad <= gkyl_gauss_max));

    // Gauss-Lobatto quadrature
    memcpy(ordinates1, gkyl_gauss_lobatto_ordinates[num_quad], sizeof(double[num_quad]));
    memcpy(weights1, gkyl_gauss_lobatto_weights[num_quad], sizeof(double[num_quad]));
  } else {
    fprintf(stderr, "Quadrature type not available. Exiting... \n");
    assert(false);
  }

  // create range to loop over quadrature points
  int qshape[GKYL_MAX_DIM];
  for (int i = 0; i < inp->grid->ndim; ++i) {
    qshape[i] = num_quad;
  }
  struct gkyl_range qrange;
  gkyl_range_init_from_shape(&qrange, inp->grid->ndim, qshape);

  int tot_quad = up->tot_quad = qrange.volume;

  // create ordinates and weights for multi-D quadrature
  up->ordinates = gkyl_array_new(GKYL_DOUBLE, inp->grid->ndim, tot_quad);
  up->weights = gkyl_array_new(GKYL_DOUBLE, 1, tot_quad);

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &qrange);

  while (gkyl_range_iter_next(&iter)) {
    long node = gkyl_range_idx(&qrange, iter.idx);

    // set ordinates
    double *ord = gkyl_array_fetch(up->ordinates, node);
    for (int i = 0; i < inp->grid->ndim; ++i) {
      ord[i] = ordinates1[iter.idx[i] - qrange.lower[i]];
    }

    // set weights
    double *wgt = gkyl_array_fetch(up->weights, node);
    wgt[0] = 1.0;
    for (int i = 0; i < qrange.ndim; ++i) {
      wgt[0] *= weights1[iter.idx[i] - qrange.lower[i]];
    }
  }

  // pre-compute basis functions at ordinates
  up->basis_at_ords = gkyl_array_new(GKYL_DOUBLE, inp->basis->num_basis, tot_quad);
  for (int n = 0; n < tot_quad; ++n) {
    inp->basis->eval(gkyl_array_fetch(up->ordinates, n), gkyl_array_fetch(up->basis_at_ords, n));
  }

  // ... and weighted by the quadrature weights, as the matrix of the projection.
  int num_basis = inp->basis->num_basis;
  up->wbasis = gkyl_malloc(sizeof(double[tot_quad * num_basis]));
  const double *wgt = up->weights->data, *bao = up->basis_at_ords->data;
  for (int k = 0; k < num_basis; ++k) {
    for (int imu = 0; imu < tot_quad; ++imu) {
      up->wbasis[k * tot_quad + imu] = wgt[imu] * bao[k + num_basis * imu];
    }
  }

  return up;
}

int
gkyl_proj_on_basis_get_tot_quad(const struct gkyl_proj_on_basis *up)
{
  return up->tot_quad;
}

double *
gkyl_proj_on_basis_fetch_ordinate(const struct gkyl_proj_on_basis *up, long node)
{
  return gkyl_array_fetch(up->ordinates, node);
}

static inline void
log_to_comp(
  int ndim, const double *eta, const double *GKYL_RESTRICT dx, const double *GKYL_RESTRICT xc,
  double *GKYL_RESTRICT xout
)
{
  // Convert logical to computational coordinates.
  for (int d = 0; d < ndim; ++d) {
    xout[d] = 0.5 * dx[d] * eta[d] + xc[d];
  }
}

void
gkyl_proj_on_basis_quad(
  const struct gkyl_proj_on_basis *up, const struct gkyl_array *fun_at_ords, double *f
)
{
  int num_basis = up->num_basis;
  int tot_quad = up->tot_quad;
  int num_ret_vals = up->num_ret_vals;

  const double *GKYL_RESTRICT weights = up->weights->data;
  const double *GKYL_RESTRICT basis_at_ords = up->basis_at_ords->data;
  const double *GKYL_RESTRICT func_at_ords = fun_at_ords->data;

  // arrangement of f is as:
  // c0[0], c0[1], ... c1[0], c1[1], ....
  // where c0, c1, ... are components of f (num_ret_vals)
  int offset = 0;
  for (int n = 0; n < num_ret_vals; ++n) {
    for (int k = 0; k < num_basis; ++k) {
      f[offset + k] = 0.0;
    }

    for (int imu = 0; imu < tot_quad; ++imu) {
      double tmp = weights[imu] * func_at_ords[n + num_ret_vals * imu];
      for (int k = 0; k < num_basis; ++k) {
        f[offset + k] += tmp * basis_at_ords[k + num_basis * imu];
      }
    }
    offset += num_basis;
  }
}

// Cells projected per matrix-matrix product in gkyl_proj_on_basis_advance.
#define PROJ_ON_BASIS_BATCH 256

void
gkyl_proj_on_basis_advance(
  const struct gkyl_proj_on_basis *up, double tm, const struct gkyl_range *update_range,
  struct gkyl_array *arr
)
{
  double xc[GKYL_MAX_DIM], xmu[GKYL_MAX_DIM];

  int num_ret_vals = up->num_ret_vals;
  int num_basis = up->num_basis;
  int tot_quad = up->tot_quad;
  int ncoeff = num_ret_vals * num_basis; // leading components of arr set in each cell
  // Components written per cell. A caller may project more values than the array holds
  // (the serial loop wrote past the element, the next cell overwriting the excess, and past
  // the array at its end): keep the leading ones, which is what every projected cell held.
  int nwrite = (int)GKYL_MIN2((long)ncoeff, (long)arr->ncomp);

  // The function is evaluated cell by cell and node by node, the order of a serial loop
  // over the cells (callbacks may keep state), into the columns of a batch of cells:
  //   fun (column-major, tot_quad x R, R = num_ret_vals*ncells): column c*num_ret_vals + n
  //   holds component n at the nodes of cell c.
  // The coefficients of the batch are then one product (BLAS dgemm),
  //   coeff (column-major, num_basis x R) = wbasis^T * fun,
  // whose columns c*num_ret_vals + n, n < num_ret_vals, are the coefficients of cell c,
  // contiguous and laid out as in arr.
  int max_cells = (int)GKYL_MIN2(PROJ_ON_BASIS_BATCH, GKYL_MAX2(update_range->volume, 1));
  double *fun = gkyl_malloc(sizeof(double[tot_quad * num_ret_vals * max_cells]));
  double *coeff = gkyl_malloc(sizeof(double[ncoeff * max_cells]));
  double *fnode = gkyl_malloc(sizeof(double[num_ret_vals]));
  long *lidx = gkyl_malloc(sizeof(long[max_cells]));

  const struct gkyl_mat wmat = {.nr = tot_quad, .nc = num_basis, .data = up->wbasis};

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_range);
  bool more = gkyl_range_iter_next(&iter);
  while (more) {
    int ncells = 0;
    for (; more && ncells < max_cells; more = gkyl_range_iter_next(&iter)) {
      gkyl_rect_grid_cell_center(&up->grid, iter.idx, xc);
      double *fun_c = &fun[ncells * num_ret_vals * tot_quad];
      for (int i = 0; i < tot_quad; ++i) {
        log_to_comp(up->grid.ndim, gkyl_array_cfetch(up->ordinates, i), up->grid.dx, xc, xmu);
        up->c2p(xmu, xmu, up->c2p_ctx);
        if (num_ret_vals == 1) {
          up->eval(tm, xmu, &fun_c[i], up->ctx);
        } else {
          up->eval(tm, xmu, fnode, up->ctx);
          for (int n = 0; n < num_ret_vals; ++n) {
            fun_c[n * tot_quad + i] = fnode[n];
          }
        }
      }
      lidx[ncells] = gkyl_range_idx(update_range, iter.idx);
      ncells += 1;
    }

    struct gkyl_mat fmat = {.nr = tot_quad, .nc = num_ret_vals * ncells, .data = fun};
    struct gkyl_mat cmat = {.nr = num_basis, .nc = num_ret_vals * ncells, .data = coeff};
    gkyl_mat_mm(1.0, 0.0, GKYL_TRANS, &wmat, GKYL_NO_TRANS, &fmat, &cmat, false);

    if (nwrite > 0) {
      for (int c = 0; c < ncells; ++c) {
        memcpy(gkyl_array_fetch(arr, lidx[c]), &coeff[c * ncoeff], (size_t)nwrite * sizeof(double));
      }
    }
  }

  gkyl_free(lidx);
  gkyl_free(fnode);
  gkyl_free(coeff);
  gkyl_free(fun);
}

void
gkyl_proj_on_basis_release(struct gkyl_proj_on_basis *up)
{
  gkyl_array_release(up->ordinates);
  gkyl_array_release(up->weights);
  gkyl_array_release(up->basis_at_ords);
  gkyl_free(up->wbasis);
  gkyl_free(up);
}
