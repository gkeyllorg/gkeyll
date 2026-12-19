#include <assert.h>
#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_vlasov_wall.h>
#include <gkyl_dg_vlasov_wall_priv.h>
#include <gkyl_gauss_quad_data.h>

// Reference coordinates of tensor-product node number node of num_per_dir Gauss-Legendre nodes
// in each of the directions with is_dir set (the first such direction varies slowest), and the
// product of their weights. The coordinates of the other directions are left as they are.
static double
wall_tensor_node(int ndim, const bool *is_dir, int num_per_dir, int node, double *coords)
{
  double weight = 1.0;
  int rem = node;
  for (int d = ndim - 1; d >= 0; --d) {
    if (is_dir[d]) {
      int digit = rem % num_per_dir;
      rem /= num_per_dir;
      coords[d] = gkyl_gauss_ordinates[num_per_dir][digit];
      weight *= gkyl_gauss_weights[num_per_dir][digit];
    }
  }
  return weight;
}

// Number of tensor-product nodes of num_per_dir nodes in num_dirs directions.
static int
wall_num_nodes(int num_per_dir, int num_dirs)
{
  int num = 1;
  for (int d = 0; d < num_dirs; ++d) {
    num *= num_per_dir;
  }
  return num;
}

// Nodes and tables of the walls normal to direction dir.
static void
wall_dir_init(
  struct gkyl_dg_vlasov_wall *up, const struct gkyl_basis *basis, int dir, int num_conf_per_dir
)
{
  struct dg_vlasov_wall_dir *wd = &up->dirs[dir];
  int cdim = up->cdim, vdim = up->vdim, pdim = up->pdim, num_basis = up->num_basis;
  int num_line = up->num_line_nodes;

  bool is_conf_tan[GKYL_MAX_DIM] = {false}, is_vel_tan[GKYL_MAX_DIM] = {false};
  for (int d = 0; d < cdim; ++d) {
    is_conf_tan[d] = d != dir;
  }
  for (int b = 0; b < vdim; ++b) {
    is_vel_tan[b] = b != dir;
  }
  wd->num_conf_nodes = wall_num_nodes(num_conf_per_dir, cdim - 1);
  wd->num_vel_nodes = wall_num_nodes(num_line, vdim - 1);
  int num_tan = wd->num_conf_nodes * wd->num_vel_nodes;

  wd->conf_node_coords = gkyl_array_new(GKYL_DOUBLE, cdim, wd->num_conf_nodes);
  wd->vel_node_coords = gkyl_array_new(GKYL_DOUBLE, vdim, wd->num_vel_nodes);
  wd->tan_weights = gkyl_array_new(GKYL_DOUBLE, 1, num_tan);
  double conf_weights[wd->num_conf_nodes], vel_weights[wd->num_vel_nodes];
  for (int nc = 0; nc < wd->num_conf_nodes; ++nc) {
    double *coords = gkyl_array_fetch(wd->conf_node_coords, nc);
    coords[dir] = 0.0;
    conf_weights[nc] = wall_tensor_node(cdim, is_conf_tan, num_conf_per_dir, nc, coords);
  }
  for (int nv = 0; nv < wd->num_vel_nodes; ++nv) {
    double *coords = gkyl_array_fetch(wd->vel_node_coords, nv);
    coords[dir] = 0.0;
    vel_weights[nv] = wall_tensor_node(vdim, is_vel_tan, num_line, nv, coords);
  }
  for (int nc = 0; nc < wd->num_conf_nodes; ++nc) {
    for (int nv = 0; nv < wd->num_vel_nodes; ++nv) {
      double *tan_weight = gkyl_array_fetch(wd->tan_weights, nc * wd->num_vel_nodes + nv);
      tan_weight[0] = conf_weights[nc] * vel_weights[nv];
    }
  }

  // The basis functions that do not depend on the coordinate normal to the wall: those with the
  // same value at both ends of that coordinate and at its centre, at a point with all other
  // coordinates off the roots of the Legendre polynomials.
  double point[GKYL_MAX_DIM], vals[3][GKYL_DG_VLASOV_WALL_MAX_BASIS];
  for (int d = 0; d < pdim; ++d) {
    point[d] = 0.3 + 0.07 * d;
  }
  const double normal[3] = {-1.0, 0.0, 1.0};
  for (int i = 0; i < 3; ++i) {
    point[dir] = normal[i];
    basis->eval(point, vals[i]);
  }
  int modes[GKYL_DG_VLASOV_WALL_MAX_BASIS];
  wd->num_face_modes = 0;
  for (int k = 0; k < num_basis; ++k) {
    if (vals[0][k] == vals[1][k] && vals[1][k] == vals[2][k]) {
      modes[wd->num_face_modes++] = k;
    }
  }
  wd->face_modes = gkyl_array_new(GKYL_INT, wd->num_face_modes, 1);
  int *face_modes = gkyl_array_fetch(wd->face_modes, 0);
  for (int m = 0; m < wd->num_face_modes; ++m) {
    face_modes[m] = modes[m];
  }

  // Legendre coefficients along the line of those basis functions at each tangential node, by
  // Gauss-Legendre quadrature at the nodes of the line (exact: both factors have at most the
  // order of the nodes less one).
  wd->line_coefs = gkyl_array_new(GKYL_DOUBLE, wd->num_face_modes * num_line, num_tan);
  gkyl_array_clear(wd->line_coefs, 0.0);
  for (int nc = 0; nc < wd->num_conf_nodes; ++nc) {
    const double *conf_node = gkyl_array_cfetch(wd->conf_node_coords, nc);
    for (int nv = 0; nv < wd->num_vel_nodes; ++nv) {
      const double *vel_node = gkyl_array_cfetch(wd->vel_node_coords, nv);
      double *coefs = gkyl_array_fetch(wd->line_coefs, nc * wd->num_vel_nodes + nv);
      for (int d = 0; d < cdim; ++d) {
        point[d] = conf_node[d];
      }
      for (int b = 0; b < vdim; ++b) {
        point[cdim + b] = vel_node[b];
      }
      for (int q = 0; q < num_line; ++q) {
        double basis_vals[GKYL_DG_VLASOV_WALL_MAX_BASIS], pol[GKYL_DG_VLASOV_WALL_MAX_NODES];
        point[cdim + dir] = up->line_nodes[q];
        basis->eval(point, basis_vals);
        dg_vlasov_wall_legendre(num_line, up->line_nodes[q], pol);
        for (int m = 0; m < wd->num_face_modes; ++m) {
          for (int j = 0; j < num_line; ++j) {
            coefs[m * num_line + j] +=
              (j + 0.5) * up->line_weights[q] * pol[j] * basis_vals[face_modes[m]];
          }
        }
      }
    }
  }
}

// One wall: its boundary cells, the Hamiltonian at its points and the basis functions on it.
static void
wall_edge_init(
  struct gkyl_dg_vlasov_wall *up, const struct gkyl_dg_vlasov_wall_inp *inp, int dir, int e
)
{
  struct dg_vlasov_wall_edge *edge = &up->edges[dir][e];
  const struct dg_vlasov_wall_dir *wd = &up->dirs[dir];
  int cdim = up->cdim, vdim = up->vdim, pdim = up->pdim, num_basis = up->num_basis;
  int num_line = up->num_line_nodes;
  edge->dir = dir;
  edge->side = e == 0 ? -1 : 1;
  if (e == 0) {
    gkyl_range_shorten_from_above(&edge->skin, &up->phase_range, dir, 1);
  } else {
    gkyl_range_shorten_from_below(&edge->skin, &up->phase_range, dir, 1);
  }

  long num_cells = 1, num_conf_cells = 1;
  for (int d = pdim - 1; d >= 0; --d) {
    edge->stride[d] = d == dir ? 0 : num_cells;
    num_cells *= d == dir ? 1 : gkyl_range_shape(&edge->skin, d);
  }
  for (int d = cdim - 1; d >= 0; --d) {
    edge->conf_stride[d] = d == dir ? 0 : num_conf_cells;
    num_conf_cells *= d == dir ? 1 : gkyl_range_shape(&edge->skin, d);
  }
  edge->out_modes = gkyl_array_new(GKYL_DOUBLE, wd->num_face_modes, num_cells);
  edge->points = gkyl_array_new(
    GKYL_DOUBLE, GKYL_DG_VLASOV_WALL_POINT_SIZE * wd->num_conf_nodes, num_conf_cells
  );

  // Hamiltonian at the tangential nodes of the configuration-space cells of the wall.
  struct gkyl_range conf_skin;
  int conf_lower[GKYL_MAX_CDIM], conf_upper[GKYL_MAX_CDIM];
  for (int d = 0; d < cdim; ++d) {
    conf_lower[d] = edge->skin.lower[d];
    conf_upper[d] = edge->skin.upper[d];
  }
  gkyl_range_init(&conf_skin, cdim, conf_lower, conf_upper);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &conf_skin);
  while (gkyl_range_iter_next(&iter)) {
    double *points = gkyl_array_fetch(
      edge->points, dg_vlasov_wall_cell(cdim, edge->conf_stride, conf_lower, iter.idx)
    );
    for (int nc = 0; nc < wd->num_conf_nodes; ++nc) {
      const double *conf_node = gkyl_array_cfetch(wd->conf_node_coords, nc);
      double xc[GKYL_MAX_CDIM] = {0.0};
      for (int d = 0; d < cdim; ++d) {
        double center = up->grid.lower[d] + (iter.idx[d] - 0.5) * up->grid.dx[d];
        xc[d] = center + 0.5 * up->grid.dx[d] * conf_node[d];
      }
      xc[dir] = e == 0 ? up->grid.lower[dir] : up->grid.upper[dir];
      struct gkyl_dg_vlasov_wall_point wall_point = {
        .mom_metric = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
      };
      if (inp->wall_point) {
        inp->wall_point(dir, e, xc, &wall_point, inp->wall_point_ctx);
      }
      double *point = points + GKYL_DG_VLASOV_WALL_POINT_SIZE * nc;
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          point[3 * a + b] = wall_point.mom_metric[a][b];
        }
        point[9 + a] = wall_point.shift[a];
      }
      // Fundamental: the wall moves at V along its normal with respect to the observers of the
      // Hamiltonian, below the speed of light only outside of the horizons.
      if (up->is_rel && !(fabs(point[9 + dir]) < sqrt(point[3 * dir + dir]))) {
        gkyl_exit("gkyl_dg_vlasov_wall_inew: a reflecting wall of a relativistic species is at "
                  "rest in the coordinates, and must lie outside of the horizons.");
      }
    }
  }

  // Basis functions at the nodes of the face of a boundary cell on the wall.
  int num_tan = wd->num_conf_nodes * wd->num_vel_nodes;
  edge->basis_face = gkyl_array_new(GKYL_DOUBLE, num_basis, (long)num_tan * num_line);
  double point[GKYL_MAX_DIM];
  point[dir] = edge->side;
  for (int nc = 0; nc < wd->num_conf_nodes; ++nc) {
    const double *conf_node = gkyl_array_cfetch(wd->conf_node_coords, nc);
    for (int nv = 0; nv < wd->num_vel_nodes; ++nv) {
      const double *vel_node = gkyl_array_cfetch(wd->vel_node_coords, nv);
      for (int d = 0; d < cdim; ++d) {
        if (d != dir) {
          point[d] = conf_node[d];
        }
      }
      for (int b = 0; b < vdim; ++b) {
        point[cdim + b] = vel_node[b];
      }
      for (int q = 0; q < num_line; ++q) {
        point[cdim + dir] = up->line_nodes[q];
        long node = ((long)nc * wd->num_vel_nodes + nv) * num_line + q;
        inp->phase_basis->eval(point, gkyl_array_fetch(edge->basis_face, node));
      }
    }
  }
}

// Move an array of the updater to the device: a device array with the values of the host one,
// which is released.
static void
wall_array_to_dev(struct gkyl_array **arr)
{
  struct gkyl_array *arr_ho = *arr;
  *arr = gkyl_array_cu_dev_new(arr_ho->type, arr_ho->ncomp, arr_ho->size);
  gkyl_array_copy(*arr, arr_ho);
  gkyl_array_release(arr_ho);
}

// The updater on the device: the arrays of the updater move to the device, and a copy of the
// updater whose arrays, equation and velocity map are the device ones is stored there.
static void
wall_dev_new(struct gkyl_dg_vlasov_wall *up)
{
  struct gkyl_dg_vlasov_wall up_dev = *up;
  up_dev.equation = up->equation->on_dev;
  up_dev.vmap = up->vmap->on_dev;
  for (int d = 0; d < up->cdim; ++d) {
    struct dg_vlasov_wall_dir *wd = &up->dirs[d], *wd_dev = &up_dev.dirs[d];
    if (wd->face_modes) {
      wall_array_to_dev(&wd->conf_node_coords);
      wall_array_to_dev(&wd->vel_node_coords);
      wall_array_to_dev(&wd->tan_weights);
      wall_array_to_dev(&wd->face_modes);
      wall_array_to_dev(&wd->line_coefs);
      wd_dev->conf_node_coords = wd->conf_node_coords->on_dev;
      wd_dev->vel_node_coords = wd->vel_node_coords->on_dev;
      wd_dev->tan_weights = wd->tan_weights->on_dev;
      wd_dev->face_modes = wd->face_modes->on_dev;
      wd_dev->line_coefs = wd->line_coefs->on_dev;
    }
    for (int e = 0; e < 2; ++e) {
      struct dg_vlasov_wall_edge *edge = &up->edges[d][e], *edge_dev = &up_dev.edges[d][e];
      if (edge->is_active) {
        wall_array_to_dev(&edge->out_modes);
        wall_array_to_dev(&edge->points);
        wall_array_to_dev(&edge->basis_face);
        edge_dev->out_modes = edge->out_modes->on_dev;
        edge_dev->points = edge->points->on_dev;
        edge_dev->basis_face = edge->basis_face->on_dev;
      }
    }
  }
  up->on_dev = gkyl_cu_malloc(sizeof(*up));
  gkyl_cu_memcpy(up->on_dev, &up_dev, sizeof(*up), GKYL_CU_MEMCPY_H2D);
}

struct gkyl_dg_vlasov_wall *
gkyl_dg_vlasov_wall_inew(const struct gkyl_dg_vlasov_wall_inp *inp)
{
  struct gkyl_dg_vlasov_wall *up = gkyl_malloc(sizeof(*up));
  const struct gkyl_basis *basis = inp->phase_basis;

  up->grid = *inp->phase_grid;
  up->cdim = inp->cdim;
  up->pdim = basis->ndim;
  up->vdim = up->pdim - up->cdim;
  up->num_basis = basis->num_basis;
  assert(up->num_basis <= GKYL_DG_VLASOV_WALL_MAX_BASIS);
  up->phase_range = *inp->phase_range;
  up->vel_range = inp->vel_map->local_vel;
  up->equation = gkyl_dg_eqn_acquire(inp->equation);
  up->vel_map = gkyl_vlasov_velocity_map_acquire(inp->vel_map);
  up->vmap = inp->vel_map->vmap;
  up->is_rel = inp->is_rel;
  up->use_gpu = inp->use_gpu;

  // The hybrid bases have order 2 in the velocity directions.
  bool is_hybrid = basis->b_type == GKYL_BASIS_MODAL_SER_HYBRID ||
                   basis->b_type == GKYL_BASIS_MODAL_TENSOR_HYBRID;
  int vel_order = is_hybrid ? 2 : basis->poly_order;
  up->num_line_nodes = vel_order + 1;
  up->num_quad = vel_order + 2;
  assert(up->num_line_nodes <= GKYL_DG_VLASOV_WALL_MAX_NODES);
  assert(up->num_quad <= GKYL_DG_VLASOV_WALL_MAX_QUAD);
  for (int q = 0; q < up->num_line_nodes; ++q) {
    up->line_nodes[q] = gkyl_gauss_ordinates[up->num_line_nodes][q];
    up->line_weights[q] = gkyl_gauss_weights[up->num_line_nodes][q];
    dg_vlasov_wall_legendre(up->num_line_nodes, up->line_nodes[q], up->line_pol[q]);
  }
  for (int g = 0; g < up->num_quad; ++g) {
    up->quad_nodes[g] = gkyl_gauss_ordinates[up->num_quad][g];
    up->quad_weights[g] = gkyl_gauss_weights[up->num_quad][g];
  }

  for (int d = 0; d < up->cdim; ++d) {
    // A wall normal to a direction whose momentum the grid does not carry has no flux.
    bool is_active[2] = {inp->is_wall[d][0] && d < up->vdim, inp->is_wall[d][1] && d < up->vdim};
    up->dirs[d] = (struct dg_vlasov_wall_dir){0};
    if (is_active[0] || is_active[1]) {
      wall_dir_init(up, basis, d, basis->poly_order + 1);
    }
    for (int e = 0; e < 2; ++e) {
      up->edges[d][e] = (struct dg_vlasov_wall_edge){.is_active = is_active[e]};
      if (is_active[e]) {
        wall_edge_init(up, inp, d, e);
      }
    }
  }
  up->on_dev = up;
  if (up->use_gpu) {
    wall_dev_new(up);
  }
  return up;
}

void
gkyl_dg_vlasov_wall_advance(
  struct gkyl_dg_vlasov_wall *up, const struct gkyl_array *fin, struct gkyl_array *rhs
)
{
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    gkyl_dg_vlasov_wall_advance_cu(up, fin, rhs);
    return;
  }
#endif
  for (int d = 0; d < up->cdim; ++d) {
    for (int e = 0; e < 2; ++e) {
      struct dg_vlasov_wall_edge *edge = &up->edges[d][e];
      if (!edge->is_active) {
        continue;
      }
      // The flux that leaves through the wall, in every boundary cell.
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &edge->skin);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&edge->skin, iter.idx);
        long cell = dg_vlasov_wall_cell(up->pdim, edge->stride, edge->skin.lower, iter.idx);
        dg_vlasov_wall_out_modes(
          up, edge, iter.idx, gkyl_array_cfetch(fin, loc), gkyl_array_fetch(edge->out_modes, cell)
        );
      }
      // The flux that returns, into every boundary cell.
      gkyl_range_iter_init(&iter, &edge->skin);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&edge->skin, iter.idx);
        dg_vlasov_wall_push_cell(up, edge, iter.idx, gkyl_array_fetch(rhs, loc));
      }
    }
  }
}

void
gkyl_dg_vlasov_wall_release(struct gkyl_dg_vlasov_wall *up)
{
  for (int d = 0; d < up->cdim; ++d) {
    struct dg_vlasov_wall_dir *wd = &up->dirs[d];
    if (wd->face_modes) {
      gkyl_array_release(wd->conf_node_coords);
      gkyl_array_release(wd->vel_node_coords);
      gkyl_array_release(wd->tan_weights);
      gkyl_array_release(wd->face_modes);
      gkyl_array_release(wd->line_coefs);
    }
    for (int e = 0; e < 2; ++e) {
      struct dg_vlasov_wall_edge *edge = &up->edges[d][e];
      if (edge->is_active) {
        gkyl_array_release(edge->out_modes);
        gkyl_array_release(edge->points);
        gkyl_array_release(edge->basis_face);
      }
    }
  }
  if (up->use_gpu) {
    gkyl_cu_free(up->on_dev);
  }
  gkyl_dg_eqn_release(up->equation);
  gkyl_vlasov_velocity_map_release(up->vel_map);
  gkyl_free(up);
}
