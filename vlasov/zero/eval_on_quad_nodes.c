#include <assert.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_eval_on_quad_nodes.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_range.h>

struct gkyl_eval_on_quad_nodes {
  int ndim; // dimension of the grid
  int num_nodes; // number of Gauss-Legendre points per cell
  int num_ret_vals; // number of values the function returns
  struct gkyl_range range; // range whose cells are sampled
  evalf_t eval; // function to sample
  void *ctx; // context for eval
  // Physical coordinates of the points, ndim per point, of the cells in the order of an iteration
  // over the range.
  double *nodes_phys;
};

int
gkyl_eval_on_quad_nodes_num_nodes(const struct gkyl_basis *basis)
{
  int num_nodes = 1;
  for (int d = 0; d < basis->ndim; ++d) {
    num_nodes *= basis->poly_order + 1;
  }
  return num_nodes;
}

struct gkyl_eval_on_quad_nodes *
gkyl_eval_on_quad_nodes_inew(const struct gkyl_eval_on_quad_nodes_inp *inp)
{
  struct gkyl_eval_on_quad_nodes *up = gkyl_malloc(sizeof(*up));
  int ndim = inp->basis->ndim, num_quad = inp->basis->poly_order + 1;
  assert(num_quad <= gkyl_gauss_max);
  up->ndim = ndim;
  up->num_nodes = gkyl_eval_on_quad_nodes_num_nodes(inp->basis);
  up->num_ret_vals = inp->num_ret_vals;
  up->range = *inp->range;
  up->eval = inp->eval;
  up->ctx = inp->ctx;

  // Tensor Gauss-Legendre points, row-major (the last direction fastest).
  int node_shape[GKYL_MAX_DIM];
  for (int d = 0; d < ndim; ++d) {
    node_shape[d] = num_quad;
  }
  struct gkyl_range node_range;
  gkyl_range_init_from_shape(&node_range, ndim, node_shape);

  up->nodes_phys = gkyl_malloc(sizeof(double[inp->range->volume * up->num_nodes * ndim]));
  double *node_phys = up->nodes_phys;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, inp->range);
  while (gkyl_range_iter_next(&iter)) {
    double xc[GKYL_MAX_DIM], xcomp[GKYL_MAX_DIM];
    gkyl_rect_grid_cell_center(inp->grid, iter.idx, xc);
    struct gkyl_range_iter node_iter;
    gkyl_range_iter_init(&node_iter, &node_range);
    while (gkyl_range_iter_next(&node_iter)) {
      for (int d = 0; d < ndim; ++d) {
        xcomp[d] =
          xc[d] + 0.5 * inp->grid->dx[d] * gkyl_gauss_ordinates[num_quad][node_iter.idx[d]];
      }
      if (inp->c2p_func) {
        inp->c2p_func(xcomp, node_phys, inp->c2p_func_ctx);
      } else {
        memcpy(node_phys, xcomp, sizeof(double[ndim]));
      }
      node_phys += ndim;
    }
  }
  return up;
}

void
gkyl_eval_on_quad_nodes_advance(
  const struct gkyl_eval_on_quad_nodes *up, double tm, struct gkyl_array *out
)
{
  assert(out->ncomp == up->num_ret_vals * up->num_nodes);
  const double *node_phys = up->nodes_phys;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->range);
  while (gkyl_range_iter_next(&iter)) {
    double *out_c = gkyl_array_fetch(out, gkyl_range_idx(&up->range, iter.idx));
    for (int q = 0; q < up->num_nodes; ++q) {
      up->eval(tm, node_phys, &out_c[q * up->num_ret_vals], up->ctx);
      node_phys += up->ndim;
    }
  }
}

void
gkyl_eval_on_quad_nodes_release(struct gkyl_eval_on_quad_nodes *up)
{
  gkyl_free(up->nodes_phys);
  gkyl_free(up);
}
