#include <string.h>
#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_proj_on_basis_priv.h>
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
  // Weighted basis table: weights[imu] * basis_k(ordinate imu), row-major
  // tot_quad x num_basis so each cell projects with one thread-safe loop.
  double *wbasis;

  proj_on_basis_c2p_t c2p; // Function transformin comp to phys coords.
  void *c2p_ctx; // Context for the c2p mapping.

  bool eval_thread_safe; // True if eval and c2p may run concurrently on host threads.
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
  up->eval_thread_safe = inp->eval_thread_safe;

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

  // Precompute weighted basis table weights[imu] * basis_k(ordinate imu) in
  // row-major order (tot_quad x num_basis) for cache-friendly per-cell AXPY.
  int num_basis = inp->basis->num_basis;
  up->wbasis = gkyl_malloc((size_t)tot_quad * (size_t)num_basis * sizeof(double));
  const double *wgt = up->weights->data, *bao = up->basis_at_ords->data;
  for (int imu = 0; imu < tot_quad; ++imu) {
    for (int k = 0; k < num_basis; ++k) {
      up->wbasis[(size_t)imu * (size_t)num_basis + (size_t)k] =
        wgt[imu] * bao[(size_t)k + (size_t)num_basis * (size_t)imu];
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

// Project one cell's evaluated quadrature values onto the basis using the
// precomputed weighted basis table. Computing each cell independently on the
// calling thread avoids external BLAS thread-pool oversubscription, preserves
// the caller's FP rounding/FTZ environment, and guarantees bit-for-bit
// invariance across chunk sizes, range splits, and worker thread counts.
static void
proj_on_basis_quad_cell(
  int num_basis, int tot_quad, int num_ret_vals, int nwrite, const double *GKYL_RESTRICT wbasis,
  const double *GKYL_RESTRICT fun, double *GKYL_RESTRICT coeff, double *GKYL_RESTRICT out
)
{
  for (int n = 0; n < num_ret_vals; ++n) {
    double *GKYL_RESTRICT cn = &coeff[(size_t)n * (size_t)num_basis];
    for (int k = 0; k < num_basis; ++k) {
      cn[k] = 0.0;
    }

    const double *GKYL_RESTRICT wb = wbasis;
    for (int imu = 0; imu < tot_quad; ++imu) {
      double fval = fun[(size_t)imu * (size_t)num_ret_vals + (size_t)n];
      for (int k = 0; k < num_basis; ++k) {
        cn[k] += fval * wb[k];
      }
      wb += num_basis;
    }
  }

  if (nwrite > 0) {
    memcpy(out, coeff, (size_t)nwrite * sizeof(double));
  }
}

void
gkyl_proj_on_basis_advance(
  const struct gkyl_proj_on_basis *up, double tm, const struct gkyl_range *update_range,
  struct gkyl_array *arr
)
{
  if (update_range->volume <= 0 || gkyl_range_split_len(update_range) <= 0) {
    return;
  }

  double xc[GKYL_MAX_DIM], xmu[GKYL_MAX_DIM];

  int num_ret_vals = up->num_ret_vals;
  int num_basis = up->num_basis;
  int tot_quad = up->tot_quad;
  int ncoeff = num_ret_vals * num_basis;
  // Clamp writes to arr->ncomp so narrow output arrays never overflow.
  int nwrite = (int)GKYL_MIN2((size_t)ncoeff, arr->ncomp);

  double *fun = gkyl_malloc((size_t)tot_quad * (size_t)num_ret_vals * sizeof(double));
  double *coeff = gkyl_malloc((size_t)ncoeff * sizeof(double));

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_range);
  while (gkyl_range_iter_next(&iter)) {
    gkyl_rect_grid_cell_center(&up->grid, iter.idx, xc);

    for (int i = 0; i < tot_quad; ++i) {
      log_to_comp(up->grid.ndim, gkyl_array_cfetch(up->ordinates, i), up->grid.dx, xc, xmu);
      up->c2p(xmu, xmu, up->c2p_ctx);
      up->eval(tm, xmu, &fun[(size_t)i * (size_t)num_ret_vals], up->ctx);
    }

    long lidx = gkyl_range_idx(update_range, iter.idx);
    double *out_cell = nwrite > 0 ? gkyl_array_fetch(arr, lidx) : NULL;
    proj_on_basis_quad_cell(
      num_basis, tot_quad, num_ret_vals, nwrite, up->wbasis, fun, coeff, out_cell
    );
  }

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

int
proj_on_basis_num_coeff(const struct gkyl_proj_on_basis *up)
{
  return up->num_ret_vals * up->num_basis;
}

bool
proj_on_basis_eval_thread_safe(const struct gkyl_proj_on_basis *up)
{
  return up->eval_thread_safe;
}
