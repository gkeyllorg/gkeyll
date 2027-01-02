#include <assert.h>
#include <math.h>
#include <string.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_pkpm_remap_flux_surf.h>
#include <gkyl_dg_pkpm_remap_flux_surf_priv.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_util.h>

void
dg_pkpm_remap_flux_surf_setup(
  struct gkyl_dg_pkpm_remap_flux_surf *up, const struct gkyl_dg_pkpm_remap_flux_surf_inp *inp
)
{
  assert(inp->conf_basis->poly_order == 1);
  assert(
    (inp->conf_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
     inp->conf_basis->b_type == GKYL_BASIS_MODAL_TENSOR)
  );
  assert(inp->num_face_nodes >= 3);

  int cdim = inp->conf_basis->ndim, n_face = inp->num_face_nodes, nc = inp->conf_basis->num_basis;
  assert(inp->phase_basis->ndim == cdim + 1);
  up->phase_grid = *inp->phase_grid;
  up->cdim = cdim;
  up->num_conf_basis = nc;
  up->num_vel_cells = inp->phase_grid->cells[cdim];
  up->num_surf_basis = inp->phase_basis->num_basis / 2;
  up->num_trans_modes = nc / 2;
  up->num_nodes = 1;
  for (int d = 1; d < cdim; ++d) {
    up->num_nodes *= n_face;
  }
  // The node geometry holds the terms of the map at the nodes of the faces of this updater (a face of a
  // 1x grid is one node).
  assert(inp->node_geom && inp->node_geom->cdim == cdim && inp->node_geom->num_quad == 2);
  assert(inp->node_geom->num_surf_nodes == up->num_nodes);
  assert(cdim == 1 || inp->node_geom->num_surf_quad == n_face);
  up->node_geom = gkyl_dg_node_geom_acquire(inp->node_geom);
  up->face_map = inp->node_geom->face_map;
  up->map_stride = inp->node_geom->map_stride;
  up->face = inp->node_geom->face;
  up->stride = inp->node_geom->stride;
  // The exterior side of each edge: the boundary cell on its opposite face with its distributions
  // (copy), on the edge without them (absorbing), or its image in the wall (reflecting), which
  // takes its traces on the edge and its distributions from the image in the face frame.
  for (int e = 0; e < 2 * GKYL_MAX_CDIM; ++e) {
    up->edge_ext_side[e] = 0;
    up->edge_has_dist[e] = 1;
    up->edge_wall[e] = 0;
  }
  bool has_wall = false;
  for (int e = 0; e < 2 * cdim; ++e) {
    int edge = e < cdim ? -1 : 1;
    assert(
      inp->bc[e] == GKYL_DG_FLUID_FLUX_BC_NONE || inp->bc[e] == GKYL_DG_FLUID_FLUX_BC_COPY ||
      inp->bc[e] == GKYL_DG_FLUID_FLUX_BC_ABSORB || inp->bc[e] == GKYL_DG_FLUID_FLUX_BC_REFLECT
    );
    if (inp->bc[e] == GKYL_DG_FLUID_FLUX_BC_COPY) {
      up->edge_ext_side[e] = -edge;
    } else if (inp->bc[e] == GKYL_DG_FLUID_FLUX_BC_ABSORB) {
      up->edge_ext_side[e] = edge;
      up->edge_has_dist[e] = 0;
    } else if (inp->bc[e] == GKYL_DG_FLUID_FLUX_BC_REFLECT) {
      up->edge_ext_side[e] = edge;
      up->edge_has_dist[e] = 0;
      up->edge_wall[e] = 1;
      has_wall = true;
    }
  }

  int nv = up->num_vel_cells, nn = up->num_nodes, na = up->num_trans_modes;
  // The physical edges of the velocity cells from the (continuous, piecewise-linear) velocity
  // map, w = vmap[0]/sqrt(2) + sqrt(3/2) vmap[1] eta in a cell: the lower edge of every cell
  // and the upper edge of the last. The Jacobian of a cell is constant in it.
  assert(inp->vel_range->upper[0] - inp->vel_range->lower[0] + 1 == nv);
  struct pkpm_vel_map vm = pkpm_vel_map_borrow(inp->vel_map);
  up->vel_edges = gkyl_malloc((nv + 1) * sizeof(double));
  up->vel_jacob = gkyl_malloc(nv * sizeof(double));
  for (int k = 0; k < nv; ++k) {
    const double *vmap = pkpm_vel_map_vmap(&vm, inp->vel_range->lower[0] + k);
    double w_center = 0.7071067811865475 * vmap[0], half_dw = 1.224744871391589 * vmap[1];
    up->vel_edges[k] = w_center - half_dw;
    if (k == nv - 1) {
      up->vel_edges[nv] = w_center + half_dw;
    }
    up->vel_jacob[k] = pkpm_vel_map_jacob(&vm, inp->vel_range->lower[0] + k)[0];
  }
  up->vel_center = gkyl_malloc(nv * sizeof(double));
  up->vel_dw = gkyl_malloc(nv * sizeof(double));
  up->vel_rdw2 = gkyl_malloc(nv * sizeof(double));
  double dw_min = up->vel_edges[1] - up->vel_edges[0];
  for (int k = 0; k < nv; ++k) {
    up->vel_center[k] = 0.5 * (up->vel_edges[k + 1] + up->vel_edges[k]);
    up->vel_dw[k] = up->vel_edges[k + 1] - up->vel_edges[k];
    up->vel_rdw2[k] = 2.0 / up->vel_dw[k];
    dw_min = fmin(dw_min, up->vel_dw[k]);
  }
  up->vel_tol = 1e-13 * dw_min;
  // The image in a wall that reverses w takes the mirrored velocity cell: the edges of the cells
  // are mirrored about zero.
  for (int k = 0; k <= nv; ++k) {
    assert(!has_wall || fabs(up->vel_edges[k] + up->vel_edges[nv - k]) <= 1e-12 * dw_min * nv);
  }

  // The kernels take the velocity modes of the basis to be the p=2 Legendre functions
  // [1, eta, 3 eta^2 - 1] times the factors pkpmRemapFluxVelNorm of their generator: checked
  // here at the ordinates of their 3-point Gauss-Legendre rule.
  struct gkyl_basis vel_basis;
  gkyl_cart_modal_serendip(&vel_basis, 1, 2);
  assert(vel_basis.num_basis == PKPM_NUM_VEL_MODES);
  double eta_edge = 1.0, modes_edge[PKPM_NUM_VEL_MODES];
  vel_basis.eval(&eta_edge, modes_edge);
  double vel_norm[PKPM_NUM_VEL_MODES] = {modes_edge[0], modes_edge[1], 0.5 * modes_edge[2]};
  for (int g = 0; g < 3; ++g) {
    double eta = gkyl_gauss_ordinates[3][g], vel_modes[PKPM_NUM_VEL_MODES];
    vel_basis.eval(&eta, vel_modes);
    double shape[PKPM_NUM_VEL_MODES] = {1.0, eta, 3.0 * eta * eta - 1.0};
    for (int m = 0; m < PKPM_NUM_VEL_MODES; ++m) {
      assert(fabs(vel_modes[m] - vel_norm[m] * shape[m]) < 1e-14);
    }
  }

  // Gauss-Legendre rule of the transverse directions of a face, in row-major order, and the
  // transverse modes (the p=1 basis in those directions) and the configuration basis of each
  // side at its nodes. In 1x the face is a point: one node of unit weight and a unit mode.
  int num_trans = cdim - 1;
  double ordinates1[n_face], weights1[n_face];
  if (n_face <= gkyl_gauss_max) {
    memcpy(ordinates1, gkyl_gauss_ordinates[n_face], sizeof(double[n_face]));
    memcpy(weights1, gkyl_gauss_weights[n_face], sizeof(double[n_face]));
  } else {
    gkyl_gauleg(-1.0, 1.0, ordinates1, weights1, n_face);
  }
  struct gkyl_basis trans_basis;
  if (num_trans > 0) {
    gkyl_cart_modal_serendip(&trans_basis, num_trans, 1);
    assert(trans_basis.num_basis == na);
  }
  up->psi = gkyl_malloc(nn * na * sizeof(double));
  up->wpsi = gkyl_malloc(nn * na * sizeof(double));
  for (int d = 0; d < 3; ++d) {
    up->conf_trace[d] = 0;
  }
  for (int d = 0; d < cdim; ++d) {
    up->conf_trace[d] = gkyl_malloc(2 * nn * nc * sizeof(double));
  }
  int face_lower[GKYL_MAX_CDIM] = {0}, face_upper[GKYL_MAX_CDIM] = {0};
  for (int t = 0; t < num_trans; ++t) {
    face_upper[t] = n_face - 1;
  }
  struct gkyl_range face_range;
  gkyl_range_init(&face_range, num_trans > 0 ? num_trans : 1, face_lower, face_upper);
  assert(face_range.volume == nn);
  struct gkyl_range_iter face_iter;
  gkyl_range_iter_init(&face_iter, &face_range);
  while (gkyl_range_iter_next(&face_iter)) {
    long i = gkyl_range_idx(&face_range, face_iter.idx);
    double z_trans[GKYL_MAX_CDIM], weight = 1.0;
    for (int t = 0; t < num_trans; ++t) {
      z_trans[t] = ordinates1[face_iter.idx[t]];
      weight *= weights1[face_iter.idx[t]];
    }
    if (num_trans > 0) {
      trans_basis.eval(z_trans, &up->psi[i * na]);
    } else {
      up->psi[i * na] = 1.0;
    }
    for (int a = 0; a < na; ++a) {
      up->wpsi[i * na + a] = weight * up->psi[i * na + a];
    }
    for (int d = 0; d < cdim; ++d) {
      for (int s = 0; s < 2; ++s) {
        double z[GKYL_MAX_CDIM];
        z[d] = s == 0 ? 1.0 : -1.0; // the left cell at its upper edge, the right cell at its lower
        for (int t = 0, dt = 0; dt < cdim; ++dt) {
          if (dt != d) {
            z[dt] = z_trans[t++];
          }
        }
        inp->conf_basis->eval(z, &up->conf_trace[d][(s * nn + i) * nc]);
      }
    }
  }

  // The Gauss-Legendre nodes of a cell (those of gkyl_dg_conf_nodal, row-major): for every
  // direction the upper node of the line through each node along it, and the factor of the
  // linear extrapolation from the two nodes of a line to a face.
  up->node_to_face = 0.5 / gkyl_gauss_ordinates[2][1];
  int node_lower[GKYL_MAX_CDIM], node_upper[GKYL_MAX_CDIM];
  for (int d = 0; d < cdim; ++d) {
    node_lower[d] = 0;
    node_upper[d] = 1;
  }
  struct gkyl_range node_range;
  gkyl_range_init(&node_range, cdim, node_lower, node_upper);
  up->num_cell_nodes = node_range.volume;
  assert(up->num_cell_nodes == nc);
  up->line_upper = gkyl_malloc(cdim * up->num_cell_nodes * sizeof(int));
  struct gkyl_range_iter node_iter;
  gkyl_range_iter_init(&node_iter, &node_range);
  while (gkyl_range_iter_next(&node_iter)) {
    long q = gkyl_range_idx(&node_range, node_iter.idx);
    for (int d = 0; d < cdim; ++d) {
      int idx_up[GKYL_MAX_CDIM];
      gkyl_copy_int_arr(cdim, node_iter.idx, idx_up);
      idx_up[d] = 1;
      up->line_upper[d * up->num_cell_nodes + q] = gkyl_range_idx(&node_range, idx_up);
    }
  }

  up->column = 0;
  up->owner_column = 0;
  up->block_traces = 0;
  up->remap_flux = 0;
  up->label_flux = 0;
  up->cell_speed = 0;
  up->nodes = 0;
  up->mesh = 0;
  up->node_X = 0;
  up->node_Y = 0;
  up->node_P = 0;
  up->node_cell = 0;
  up->tables_dev = 0;
  up->line_upper_dev = 0;
  up->buffer_dev = 0;
  up->num_buffer_faces = 0;
}

gkyl_dg_pkpm_remap_flux_surf *
gkyl_dg_pkpm_remap_flux_surf_inew(const struct gkyl_dg_pkpm_remap_flux_surf_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_pkpm_remap_flux_surf_cu_dev_inew(inp);
  }
#endif
  struct gkyl_dg_pkpm_remap_flux_surf *up = gkyl_malloc(sizeof(*up));
  dg_pkpm_remap_flux_surf_setup(up, inp);
  dg_pkpm_remap_flux_surf_choose_kernels(up);
  for (int d = 0; d < up->cdim; ++d) {
    assert(up->trace[d] && up->from_face[d] && up->store[d]);
  }

  int nv = up->num_vel_cells, nn = up->num_nodes;
  int nflux = PKPM_DIST_NUM_BLOCKS * up->num_surf_basis, nslot = nv + 1;
  int ncoef = PKPM_REMAP_FLUX_NUM_COEFF;
  up->column = gkyl_malloc(2 * nv * sizeof(long));
  up->owner_column = gkyl_malloc(nv * sizeof(long));
  up->block_traces = gkyl_malloc(2 * nv * nflux * sizeof(double));
  up->remap_flux = gkyl_malloc(2 * nv * nflux * sizeof(double));
  up->label_flux = gkyl_malloc(nv * nflux * sizeof(double));
  up->cell_speed = gkyl_malloc(nv * 2 * sizeof(double));
  up->nodes = gkyl_malloc(nn * sizeof(struct pkpm_remap_flux_node));
  up->mesh = gkyl_malloc(
    gkyl_supermesh_1d_max_intervals(nv + 1, nv + 1, 3) * sizeof(struct gkyl_supermesh_1d_interval)
  );
  up->node_X = gkyl_malloc(2 * nv * ncoef * sizeof(double));
  up->node_Y = gkyl_malloc(2 * nslot * ncoef * sizeof(double));
  up->node_P = gkyl_malloc(2 * nslot * ncoef * sizeof(double));
  up->node_cell = gkyl_malloc(2 * nslot * PKPM_RF_CELL_NUM * sizeof(double));
  // Slot 0 of each side, the labels outside its grid: no blocks, a projection that receives
  // zero, and every share of the flux counted as outside. The slots of the cells are inside.
  for (int s = 0; s < 2; ++s) {
    for (int m = 0; m < ncoef; ++m) {
      up->node_Y[s * nslot * ncoef + m] = 0.0;
      up->node_P[s * nslot * ncoef + m] = 0.0;
    }
    for (int k = 0; k < nslot; ++k) {
      double *cell = &up->node_cell[(s * nslot + k) * PKPM_RF_CELL_NUM];
      cell[PKPM_RF_CELL_ETA0] = 0.0;
      cell[PKPM_RF_CELL_ETA1] = 0.0;
      cell[PKPM_RF_CELL_OUT] = k == 0 ? 1.0 : 0.0;
    }
  }

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

// The face between the configuration cells idx_l (lower) and idx_r (upper) in direction dir;
// edge = -1 (+1) on a face of the lower (upper) edge of the direction with a flux boundary
// condition, 0 on every other face. The fluxes, the blend and the rates of the face are stored on
// idx_r, which holds its terms of the map. Every face runs the same operations: the remap flux and
// the label-paired flux of every node, combined with the blend weight of the face.
static void
remap_flux_face(
  struct gkyl_dg_pkpm_remap_flux_surf *up, int dir, int edge, const int *idx_l, const int *idx_r,
  const struct gkyl_range *conf_range_ext, const struct gkyl_range *phase_range,
  const struct gkyl_range *phase_range_ext, const struct gkyl_array *bvar,
  const struct gkyl_array *bvar_edge, const struct gkyl_array *fluid, const struct gkyl_array *u,
  const struct gkyl_array *xi, const struct gkyl_array *theta, const struct gkyl_array *fin,
  struct gkyl_array *conf_flux_surf, struct gkyl_array *fluid_flux_surf,
  struct gkyl_array *rate_surf_f, struct gkyl_array *rate_surf_fluid, struct gkyl_array *blend
)
{
  int cdim = up->cdim, nv = up->num_vel_cells, nk = up->num_surf_basis;
  int nflux = PKPM_DIST_NUM_BLOCKS * nk, na = up->num_trans_modes, nn = up->num_nodes;
  int num_fluid = PKPM_FLUID_NUM_COMP * na;
  const int *idx[2] = {idx_l, idx_r};
  long cloc[2];
  const double *bvar_s[2], *fluid_s[2], *u_s[2], *xi_s[2], *theta_s[2];
  int rem_dir[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < cdim; ++d) {
    rem_dir[d] = 1;
  }
  for (int s = 0; s < 2; ++s) {
    cloc[s] = gkyl_range_idx(conf_range_ext, idx[s]);
  }
  // The cell of each side (its own, or the boundary cell for the exterior side of an edge with a
  // flux boundary condition), the face of that cell its traces are taken on, and the terms of the
  // map of that face. The field direction of each side is that of its own cell, or for the
  // exterior side of such an edge the one the field gives on the face.
  struct pkpm_remap_flux_sides sides;
  pkpm_remap_flux_face_sides(up, dir, edge, cloc[0], cloc[1], &sides);
  const struct gkyl_dg_map_face *side_map[2];
  for (int s = 0; s < 2; ++s) {
    long side_loc = cloc[sides.cell[s]];
    bvar_s[s] = sides.b_edge[s] ? gkyl_array_cfetch(bvar_edge, cloc[s]) :
                                  gkyl_array_cfetch(bvar, cloc[s]);
    fluid_s[s] = gkyl_array_cfetch(fluid, side_loc);
    u_s[s] = gkyl_array_cfetch(u, side_loc);
    xi_s[s] = gkyl_array_cfetch(xi, side_loc);
    theta_s[s] = gkyl_array_cfetch(theta, side_loc);
    side_map[s] = gkyl_dg_node_geom_face_map(up->face_map, up->map_stride, nn, dir, sides.map[s]);

    int col_idx[GKYL_MAX_DIM] = {0};
    for (int d = 0; d < cdim; ++d) {
      col_idx[d] = idx[sides.cell[s]][d];
    }
    struct gkyl_range column;
    gkyl_range_deflate(&column, phase_range_ext, rem_dir, col_idx);
    for (int k = 0; k < nv; ++k) {
      int jv = phase_range->lower[cdim] + k;
      up->column[s * nv + k] = gkyl_range_idx(&column, &jv);
    }
  }
  int owner_idx[GKYL_MAX_DIM] = {0};
  for (int d = 0; d < cdim; ++d) {
    owner_idx[d] = idx_r[d];
  }
  struct gkyl_range owner_range;
  gkyl_range_deflate(&owner_range, phase_range_ext, rem_dir, owner_idx);
  for (int k = 0; k < nv; ++k) {
    int jv = phase_range->lower[cdim] + k;
    up->owner_column[k] = gkyl_range_idx(&owner_range, &jv);
  }

  const struct gkyl_dg_map_face *face_map =
    gkyl_dg_node_geom_face_map(up->face_map, up->map_stride, nn, dir, cloc[1]);
  const struct gkyl_gr_face_frame *frame =
    gkyl_dg_node_geom_face_frames(up->face, up->stride, nn, dir, cloc[1]);

  // 1. The modal block traces of both velocity columns, once per face. The stored blocks carry
  // the velocity-space Jacobian of their velocity cell, divided out here; the Jacobian of the grid
  // is divided out at the nodes. A side with distributions takes them on its own side of the
  // face (the cell of side 0 on its upper face, that of side 1 on its lower face); the traces of
  // an empty side are zero.
  for (int k = 0; k < nv; ++k) {
    double jvinv = 1.0 / up->vel_jacob[k];
    up->trace[dir](
      jvinv, gkyl_array_cfetch(fin, up->column[k]), gkyl_array_cfetch(fin, up->column[nv + k]),
      &up->block_traces[k * nflux], &up->block_traces[(nv + k) * nflux]
    );
    for (int s = 0; s < 2; ++s) {
      double *side_traces = &up->block_traces[(s * nv + k) * nflux];
      for (int m = 0; m < nflux; ++m) {
        side_traces[m] = sides.has_dist[s] ? side_traces[m] : 0.0;
      }
    }
  }

  // 2. The traces of the frame and the face coefficients of every node. The thermal speed of each
  // side on this face comes from 1/xi^2 along the node lines of its cell.
  double xi_face[2][PKPM_MAX_CONF_BASIS];
  const double *xi_face_s[2] = {xi_face[0], xi_face[1]};
  for (int s = 0; s < 2; ++s) {
    pkpm_remap_flux_xi_face(
      up, dir, sides.trace[s] == 0 ? 1.0 : -1.0, fluid_s[s], xi_s[s], xi_face[s]
    );
  }
  int admissible = 1;
  for (int i = 0; i < nn; ++i) {
    admissible = pkpm_remap_flux_node_traces(
                   up, dir, i, &frame[i], sides.trace, sides.b_edge, sides.wall, bvar_s, fluid_s,
                   u_s, xi_face_s, theta_s, &up->nodes[i]
                 ) &&
                 admissible;
  }

  // 3. The remap flux and the label-paired flux of every node, kinetic and fluid, the shares of
  // the remap flux summed over the nodes, and the largest speeds of the flux in every velocity
  // cell.
  double fluid_remap[PKPM_FLUID_NUM_COMP * PKPM_REMAP_FLUX_MAX_TRANS_MODES] = {0.0};
  double fluid_label[PKPM_FLUID_NUM_COMP * PKPM_REMAP_FLUX_MAX_TRANS_MODES] = {0.0};
  double share[PKPM_RF_SHARE_NUM] = {0.0};
  for (int m = 0; m < 2 * nv * nflux; ++m) {
    up->remap_flux[m] = 0.0;
  }
  for (int m = 0; m < nv * nflux; ++m) {
    up->label_flux[m] = 0.0;
  }
  for (int m = 0; m < 2 * nv; ++m) {
    up->cell_speed[m] = 0.0;
  }
  for (int i = 0; i < nn; ++i) {
    struct pkpm_remap_flux_node *nd = &up->nodes[i];
    // The transverse modes at the node times the reciprocal of the Jacobian of each side there,
    // and the weight of the node times the area element of the face and the transverse modes.
    double psi_side[2][PKPM_REMAP_FLUX_MAX_TRANS_MODES], wpsi[PKPM_REMAP_FLUX_MAX_TRANS_MODES];
    const double *psi[2] = {psi_side[0], psi_side[1]};
    double rjac[2] = {side_map[0][i].rjac[sides.trace[0]], side_map[1][i].rjac[sides.trace[1]]};
    for (int a = 0; a < na; ++a) {
      psi_side[0][a] = rjac[0] * up->psi[i * na + a];
      psi_side[1][a] = rjac[1] * up->psi[i * na + a];
      wpsi[a] = face_map[i].area * up->wpsi[i * na + a];
    }
    double speed_fac =
      face_map[i].area * fmax(face_map[i].rjac[sides.recv[0]], face_map[i].rjac[sides.recv[1]]);
    double mom[PKPM_RF_NUM_MOMS], node_flux[PKPM_FLUID_NUM_COMP];
    pkpm_remap_flux_node_frame(nd, admissible);
    pkpm_remap_flux_node_remap(up, dir, psi, wpsi, nd, nflux, mom, share);
    pkpm_remap_flux_node_fluid(nd, mom, nd->rho_bar, nd->u_bar, nd->xi_bar, nd->b_bar, node_flux);
    for (int m = 0; m < PKPM_FLUID_NUM_COMP; ++m) {
      for (int a = 0; a < na; ++a) {
        fluid_remap[m * na + a] += wpsi[a] * node_flux[m];
      }
    }
    pkpm_remap_flux_node_label(up, dir, wpsi, speed_fac, nd, nflux, node_flux);
    for (int m = 0; m < PKPM_FLUID_NUM_COMP; ++m) {
      for (int a = 0; a < na; ++a) {
        fluid_label[m * na + a] += wpsi[a] * node_flux[m];
      }
    }
  }

  // 4. The rates of the face, from the largest speeds of every velocity cell (which carry the
  // terms of the map of their nodes).
  double rate = 1.5 * (2.0 / up->phase_grid.dx[dir]);
  double alpha_fluid = 0.0;
  for (int k = 0; k < nv; ++k) {
    ((double *)gkyl_array_fetch(rate_surf_f, up->owner_column[k]))[dir] =
      rate * up->cell_speed[2 * k];
    alpha_fluid = fmax(alpha_fluid, up->cell_speed[2 * k + 1]);
  }
  ((double *)gkyl_array_fetch(rate_surf_fluid, cloc[1]))[dir] = rate * alpha_fluid;

  // 5. The blend: the largest share of the remap flux outside the receiving grid, and 1 on a face
  // that is not admissible. The flux is (1 - blend) remap + blend label-paired; both sides'
  // kinetic fluxes go on the owning cell of the face, times the velocity-space Jacobian of the
  // velocity cell that receives them (the flux of the stored blocks).
  double face_blend = admissible ? pkpm_remap_flux_blend(share) : 1.0;
  double remap_weight = 1.0 - face_blend;
  double *fluid_flux = &((double *)gkyl_array_fetch(fluid_flux_surf, cloc[1]))[dir * num_fluid];
  for (int m = 0; m < num_fluid; ++m) {
    fluid_flux[m] = remap_weight * fluid_remap[m] + face_blend * fluid_label[m];
  }
  for (int k = 0; k < nv; ++k) {
    double *out =
      &((double *)gkyl_array_fetch(conf_flux_surf, up->owner_column[k]))[2 * dir * nflux];
    const double *label = &up->label_flux[k * nflux];
    for (int s = 0; s < 2; ++s) {
      const double *remap = &up->remap_flux[(s * nv + k) * nflux];
      for (int m = 0; m < nflux; ++m) {
        out[s * nflux + m] = up->vel_jacob[k] * (remap_weight * remap[m] + face_blend * label[m]);
      }
    }
  }
  ((double *)gkyl_array_fetch(blend, cloc[1]))[dir] = face_blend;
}

void
gkyl_dg_pkpm_remap_flux_surf_advance(
  struct gkyl_dg_pkpm_remap_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *conf_range_ext, const struct gkyl_range *phase_range,
  const struct gkyl_range *phase_range_ext, const struct gkyl_array *bvar,
  const struct gkyl_array *bvar_edge, const struct gkyl_array *fluid, const struct gkyl_array *u,
  const struct gkyl_array *xi, const struct gkyl_array *theta, const struct gkyl_array *fin,
  struct gkyl_array *conf_flux_surf, struct gkyl_array *fluid_flux_surf,
  struct gkyl_array *rate_surf_f, struct gkyl_array *rate_surf_fluid, struct gkyl_array *cflrate_f,
  struct gkyl_array *cflrate_fluid, struct gkyl_array *blend
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(conf_flux_surf)) {
    return gkyl_dg_pkpm_remap_flux_surf_advance_cu(
      up, conf_range, conf_range_ext, phase_range, phase_range_ext, bvar, bvar_edge, fluid, u, xi,
      theta, fin, conf_flux_surf, fluid_flux_surf, rate_surf_f, rate_surf_fluid, cflrate_f,
      cflrate_fluid, blend
    );
  }
#endif
  int cdim = up->cdim, pdim = cdim + 1;
  int idx_l[GKYL_MAX_DIM], idx_r[GKYL_MAX_DIM], idx_up[GKYL_MAX_DIM];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    for (int dir = 0; dir < cdim; ++dir) {
      // Lower face: the lower neighbor (interior or ghost) is the l side. On the lower edge of
      // the range with a flux boundary condition the face takes its exterior side from this cell.
      gkyl_copy_int_arr(cdim, iter.idx, idx_l);
      idx_l[dir] = idx_l[dir] - 1;
      int edge_lo = (iter.idx[dir] == conf_range->lower[dir] && up->edge_ext_side[dir] != 0) ? -1 :
                                                                                               0;
      remap_flux_face(
        up, dir, edge_lo, idx_l, iter.idx, conf_range_ext, phase_range, phase_range_ext, bvar,
        bvar_edge, fluid, u, xi, theta, fin, conf_flux_surf, fluid_flux_surf, rate_surf_f,
        rate_surf_fluid, blend
      );
      // Upper end of the range: the face owned by the upper neighbor, with the current cell as
      // the l side.
      if (iter.idx[dir] == conf_range->upper[dir]) {
        gkyl_copy_int_arr(cdim, iter.idx, idx_r);
        idx_r[dir] = idx_r[dir] + 1;
        int edge_up = up->edge_ext_side[dir + cdim] != 0 ? 1 : 0;
        remap_flux_face(
          up, dir, edge_up, iter.idx, idx_r, conf_range_ext, phase_range, phase_range_ext, bvar,
          bvar_edge, fluid, u, xi, theta, fin, conf_flux_surf, fluid_flux_surf, rate_surf_f,
          rate_surf_fluid, blend
        );
      }
    }
  }

  // A cell takes, in each direction, the larger of the rates of its two faces (its own lower
  // face and that of its upper neighbor); the rates of the directions add.
  gkyl_range_iter_init(&iter, phase_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(phase_range_ext, iter.idx);
    const double *rate_lo = gkyl_array_cfetch(rate_surf_f, loc);
    double *cflrate_d = gkyl_array_fetch(cflrate_f, loc);
    for (int dir = 0; dir < cdim; ++dir) {
      gkyl_copy_int_arr(pdim, iter.idx, idx_up);
      idx_up[dir] = idx_up[dir] + 1;
      const double *rate_up =
        gkyl_array_cfetch(rate_surf_f, gkyl_range_idx(phase_range_ext, idx_up));
      cflrate_d[0] += fmax(rate_lo[dir], rate_up[dir]);
    }
  }
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range_ext, iter.idx);
    const double *rate_lo = gkyl_array_cfetch(rate_surf_fluid, loc);
    double *cflrate_d = gkyl_array_fetch(cflrate_fluid, loc);
    for (int dir = 0; dir < cdim; ++dir) {
      gkyl_copy_int_arr(cdim, iter.idx, idx_up);
      idx_up[dir] = idx_up[dir] + 1;
      const double *rate_up =
        gkyl_array_cfetch(rate_surf_fluid, gkyl_range_idx(conf_range_ext, idx_up));
      cflrate_d[0] += fmax(rate_lo[dir], rate_up[dir]);
    }
  }
}

int
gkyl_dg_pkpm_remap_flux_surf_num_surf_basis(const struct gkyl_dg_pkpm_remap_flux_surf *up)
{
  return up->num_surf_basis;
}

int
gkyl_dg_pkpm_remap_flux_surf_num_surf_basis_fluid(const struct gkyl_dg_pkpm_remap_flux_surf *up)
{
  return up->num_trans_modes;
}

void
gkyl_dg_pkpm_remap_flux_surf_release(struct gkyl_dg_pkpm_remap_flux_surf *up)
{
  gkyl_dg_node_geom_release(up->node_geom);
  gkyl_free(up->vel_edges);
  gkyl_free(up->vel_center);
  gkyl_free(up->vel_dw);
  gkyl_free(up->vel_rdw2);
  gkyl_free(up->vel_jacob);
  gkyl_free(up->psi);
  gkyl_free(up->wpsi);
  for (int d = 0; d < up->cdim; ++d) {
    gkyl_free(up->conf_trace[d]);
  }
  gkyl_free(up->line_upper);
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->tables_dev);
    gkyl_cu_free(up->line_upper_dev);
    gkyl_cu_free(up->buffer_dev);
    gkyl_cu_free(up->on_dev);
  } else {
    gkyl_free(up->column);
    gkyl_free(up->owner_column);
    gkyl_free(up->block_traces);
    gkyl_free(up->remap_flux);
    gkyl_free(up->label_flux);
    gkyl_free(up->cell_speed);
    gkyl_free(up->nodes);
    gkyl_free(up->mesh);
    gkyl_free(up->node_X);
    gkyl_free(up->node_Y);
    gkyl_free(up->node_P);
    gkyl_free(up->node_cell);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_pkpm_remap_flux_surf *
gkyl_dg_pkpm_remap_flux_surf_cu_dev_inew(const struct gkyl_dg_pkpm_remap_flux_surf_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_dg_pkpm_remap_flux_surf_advance_cu(
  struct gkyl_dg_pkpm_remap_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *conf_range_ext, const struct gkyl_range *phase_range,
  const struct gkyl_range *phase_range_ext, const struct gkyl_array *bvar,
  const struct gkyl_array *bvar_edge, const struct gkyl_array *fluid, const struct gkyl_array *u,
  const struct gkyl_array *xi, const struct gkyl_array *theta, const struct gkyl_array *fin,
  struct gkyl_array *conf_flux_surf, struct gkyl_array *fluid_flux_surf,
  struct gkyl_array *rate_surf_f, struct gkyl_array *rate_surf_fluid, struct gkyl_array *cflrate_f,
  struct gkyl_array *cflrate_fluid, struct gkyl_array *blend
)
{
  assert(false);
}

#endif
