// Private header: not for direct use
#pragma once

#include <assert.h>
#include <math.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_dg_map.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_dg_pkpm_remap_flux_surf.h>
#include <gkyl_pkpm_harm_coeffs.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_pkpm_remap_flux_kernels.h>
#include <gkyl_pkpm_vel_map_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_supermesh_1d.h>
#include <gkyl_util.h>

typedef void (*pkpm_remap_flux_trace_t)(
  double jvinv, const double *f_l, const double *f_r, double *GKYL_RESTRICT G_l,
  double *GKYL_RESTRICT G_r
);
typedef void (*pkpm_remap_flux_store_t)(
  const double *wpsi, const double *rot, const double *proj, double *GKYL_RESTRICT flux
);

typedef void (*pkpm_remap_flux_interval_t)(
  const double *fc, double w_lo, double w_up, const double *side_l, const double *side_r,
  const double *cell_l, const double *cell_r, const double *Y_l, const double *Y_r,
  double *GKYL_RESTRICT P_l, double *GKYL_RESTRICT P_r, double *GKYL_RESTRICT mom,
  double *GKYL_RESTRICT share
);

typedef void (*pkpm_remap_flux_interval_flux_t)(
  const double *fc, double w_lo, double w_up, const double *side_l, const double *side_r,
  const double *cell_l, const double *cell_r, const double *Y_l, const double *Y_r,
  double *GKYL_RESTRICT flux_pts, double *GKYL_RESTRICT mom, double *GKYL_RESTRICT share
);

typedef void (*pkpm_remap_flux_to_face_t)(
  const double *psi, const double *rot, const double *fwd, const double *G, double *GKYL_RESTRICT X,
  double *GKYL_RESTRICT Y
);
typedef void (*pkpm_remap_flux_from_face_t)(
  const double *wpsi, const double *rot, const double *bck, const double *P,
  double *GKYL_RESTRICT flux
);
typedef void (*pkpm_remap_flux_label_t)(
  const double *fc, double w_center, double dw, const double *X_l, const double *X_r,
  double *GKYL_RESTRICT proj, double *GKYL_RESTRICT mom_l, double *GKYL_RESTRICT mom_r,
  double *GKYL_RESTRICT speed
);

// for use in kernel tables
typedef struct {
  pkpm_remap_flux_trace_t kernels[3];
} gkyl_dg_pkpm_remap_flux_trace_kern_list;
typedef struct {
  pkpm_remap_flux_from_face_t kernels[3];
} gkyl_dg_pkpm_remap_flux_from_face_kern_list;
typedef struct {
  pkpm_remap_flux_store_t kernels[3];
} gkyl_dg_pkpm_remap_flux_store_kern_list;

// Block traces of each side per velocity cell (p=1 serendipity only; indexed [cdim-1].kernels[dir])
GKYL_CU_D static const gkyl_dg_pkpm_remap_flux_trace_kern_list ser_pkpm_remap_flux_trace_kernels[] =
  {
    {pkpm_remap_flux_trace_x_1x1v_ser_p1, NULL, NULL}, // 0
    {pkpm_remap_flux_trace_x_2x1v_ser_p1, pkpm_remap_flux_trace_y_2x1v_ser_p1, NULL}, // 1
    {pkpm_remap_flux_trace_x_3x1v_ser_p1, pkpm_remap_flux_trace_y_3x1v_ser_p1,
     pkpm_remap_flux_trace_z_3x1v_ser_p1} // 2
};

// Store of Legendre projections into surface modes (p=1 serendipity only; indexed [cdim-1].kernels[dir])
GKYL_CU_D static const gkyl_dg_pkpm_remap_flux_store_kern_list ser_pkpm_remap_flux_store_kernels[] =
  {
    {pkpm_remap_flux_store_x_1x1v_ser_p1, NULL, NULL}, // 0
    {pkpm_remap_flux_store_x_2x1v_ser_p1, pkpm_remap_flux_store_y_2x1v_ser_p1, NULL}, // 1
    {pkpm_remap_flux_store_x_3x1v_ser_p1, pkpm_remap_flux_store_y_3x1v_ser_p1,
     pkpm_remap_flux_store_z_3x1v_ser_p1} // 2
};

// Blocks of one velocity cell of a side at a transverse node, in the frame of the side and in
// the face frame (p=1 serendipity only; indexed [cdim-1])
GKYL_CU_D static const pkpm_remap_flux_to_face_t ser_pkpm_remap_flux_to_face_kernels[] = {
  pkpm_remap_flux_to_face_1x1v_ser_p1, pkpm_remap_flux_to_face_2x1v_ser_p1,
  pkpm_remap_flux_to_face_3x1v_ser_p1
};

// Face-frame projection of one velocity cell of a side at a transverse node back in the frame of
// the side, into the surface modes (p=1 serendipity only; indexed [cdim-1].kernels[dir])
GKYL_CU_D static const gkyl_dg_pkpm_remap_flux_from_face_kern_list
  ser_pkpm_remap_flux_from_face_kernels[] = {
    {pkpm_remap_flux_from_face_x_1x1v_ser_p1, NULL, NULL}, // 0
    {pkpm_remap_flux_from_face_x_2x1v_ser_p1, pkpm_remap_flux_from_face_y_2x1v_ser_p1, NULL}, // 1
    {pkpm_remap_flux_from_face_x_3x1v_ser_p1, pkpm_remap_flux_from_face_y_3x1v_ser_p1,
     pkpm_remap_flux_from_face_z_3x1v_ser_p1} // 2
};

// Legendre coefficients in w of the eight blocks of one velocity cell at a node, [mode][block].
#define PKPM_REMAP_FLUX_NUM_COEFF (PKPM_NUM_VEL_MODES * PKPM_DIST_NUM_BLOCKS)
// Largest number of transverse modes of a face (3x).
#define PKPM_REMAP_FLUX_MAX_TRANS_MODES (PKPM_MAX_CONF_BASIS / 2)

// Traces of the frame at one transverse node of a face, and the map of one side to the face frame.
// The vectors of a node are held by their components in the frame of the node (rot of the node).
struct pkpm_remap_flux_side {
  double rho, u[3], xi, b[3], theta; // traces at the node
  struct pkpm_harm_face_map map; // the map to the face frame
  double kin[PKPM_RF_SIDE_NUM]; // the part of the map the interval kernels read (PKPM_RF_SIDE_*)
  double fwd[PKPM_FRAME_NUM]; // factors of the change of frame to the face frame (PKPM_FRAME_*)
  double bck[PKPM_FRAME_NUM]; // factors of the change of frame back to the side
};

// The frame and the coefficients of the flux at one transverse node of a face.
struct pkpm_remap_flux_node {
  // Frame of the node, the unit normal of the face and its two tangents: rot[3 a + i], component
  // i of vector a in the basis of the stored state.
  double rot[9];
  struct pkpm_remap_flux_side side[2];
  double rho_bar, u_bar[3], xi_bar, b_bar[3]; // the face frame
  double fc[PKPM_FC_NUM]; // face coefficients (pkpm_harm_face_coef)
  double kinks[3]; // sorted face-frame labels where the HLL weights have kinks
  int num_kinks;
  // A node of a wall: the side that is the image of the other side in the face frame (-1: none),
  // whether the image reverses the label w (the field goes through the wall) or keeps it (the
  // field is mirrored), and the two directions along which the image reflects the vector blocks,
  // in the frame of the node: the unit vector of the normal of the face across the field
  // direction of the face frame (zero where that direction is along the normal), and that field
  // direction where the image reverses w (zero where it keeps w).
  int image_side;
  int image_flip;
  double image_dir[3];
  double image_par[3];
};

// The cells that give the two sides of a face. On a face between two cells each side is its own
// cell on its own face. On a face of an edge with a flux boundary condition the exterior side is
// the boundary cell on one of its two faces, with or without its distributions.
struct pkpm_remap_flux_sides {
  int cell[2]; // Cell of the state of side s: 0 the lower cell of the face, 1 the upper.
  int trace[2]; // Face of that cell its traces are taken on: 0 its upper face, 1 its lower.
  long map[2]; // Cell that owns that face: the Jacobian of side s is its rjac[trace[s]].
  int has_dist[2]; // Whether the side has distributions (0: an empty side).
  // Side of the face of the cell that receives the flux of side s, whose Jacobian on the face the
  // rate takes: its own, or that of the boundary cell for the exterior side of an edge.
  int recv[2];
  // Whether the field direction of side s is the one the field gives on the face, an expansion
  // over the face (the exterior side of an edge), and not the trace of its cell.
  int b_edge[2];
  // Whether side s is the image of the other side in a wall (the exterior side of a reflecting
  // edge): its flow is the flow of the boundary cell with the component along the normal reversed.
  int wall[2];
};

struct gkyl_dg_pkpm_remap_flux_surf {
  struct gkyl_rect_grid phase_grid; // Phase-space grid.
  int cdim; // Configuration-space dimensions.
  int num_conf_basis; // Configuration-space basis size.
  int num_vel_cells; // Cells of the velocity grid.
  int num_surf_basis; // Surface modes per block, direction and side of the kinetic flux.
  int num_trans_modes; // Transverse modes of a face, the surface modes of the fluid flux.
  int num_nodes; // Transverse nodes of a face.
  int num_cell_nodes; // Gauss-Legendre nodes of a cell.
  const struct gkyl_dg_node_geom *node_geom; // Node geometry (acquired).
  // Terms of the map on the lower faces (struct gkyl_dg_map_face; borrowed from the node geometry) and
  // their cell stride.
  const struct gkyl_array *face_map;
  int map_stride;
  // Frames of the nodes of the lower faces (struct gkyl_gr_face_frame; borrowed from the node geometry)
  // and their cell stride.
  const struct gkyl_array *face;
  int stride;
  // Flux boundary condition of each edge ([d] the lower edge of direction d, [d + cdim] the upper):
  // the face of the boundary cell that gives the exterior side (-1 its lower face, +1 its upper, 0
  // an edge without one, whose faces take the ghost cell), and whether the exterior side has the
  // distributions of the boundary cell.
  int edge_ext_side[2 * GKYL_MAX_CDIM];
  int edge_has_dist[2 * GKYL_MAX_CDIM];
  int edge_wall[2 * GKYL_MAX_CDIM]; // Whether the edge is a reflecting wall.
  pkpm_remap_flux_trace_t trace[3]; // Block traces in each direction.
  pkpm_remap_flux_to_face_t to_face; // Blocks of a velocity cell at a node, in both frames.
  // One interval of the velocity supermesh of a transverse node: the flux at its 3 Gauss-Legendre
  // points (exact, the flux being at most cubic there), projected onto the cell of each side, with
  // its face-frame moments and its shares for the blend.
  pkpm_remap_flux_interval_t interval;
  // The flux part of interval: a caller that owns one of the two cells (a device thread) follows
  // it with pkpm_remap_flux_interval_proj_1v_p2 for its own cell.
  pkpm_remap_flux_interval_flux_t interval_flux;
  pkpm_remap_flux_from_face_t from_face[3]; // Face-frame projection back to a side, stored.
  // Label-paired flux of one velocity cell at a transverse node: the flux of the two sides paired
  // at equal w at the 3 Gauss-Legendre points of the cell, and its speed bounds there.
  pkpm_remap_flux_label_t label;
  pkpm_remap_flux_store_t store[3]; // Store of projections in each direction.

  double *psi; // Transverse modes at the nodes, [node][mode].
  double *wpsi; // Node weight times the transverse modes, [node][mode].
  double *conf_trace[3]; // Conf basis at the face nodes per direction, [side][node][basis].
  double *vel_edges; // Edges of the velocity grid.
  double *vel_center; // Center of each velocity cell.
  double *vel_dw; // Width of each velocity cell.
  double *vel_rdw2; // 2/width of each velocity cell.
  double *vel_jacob; // Velocity-space Jacobian of each velocity cell (the stored blocks carry it).
  double vel_tol; // Tolerance of the merge of the velocity edges (from the narrowest cell).

  // Gauss-Legendre nodes of a cell (those of gkyl_dg_conf_nodal).
  dg_conf_nodal_kern_t conf_to_nodal; // Expansion to node values.
  dg_conf_nodal_kern_t conf_to_modal; // Node values to expansion.
  int *line_upper; // Upper node of the line through a node along a direction, [dir][node].
  double node_to_face; // Distance from the midpoint of a line's nodes to a face over their spacing.

  // Workspace for one face.
  long *column; // Phase index of each velocity cell of the cell of each side, [side][cell].
  long *owner_column; // Phase index of each velocity cell of the owning cell of the face, [cell].
  double *block_traces; // Modal block traces, [side][cell][block][mode].
  double *remap_flux; // Remap flux of the face, [side][cell][block][mode].
  double *label_flux; // Label-paired flux of the face (both sides receive it), [cell][block][mode].
  // Largest speeds of the flux over the nodes of the face and the Gauss-Legendre points of each
  // velocity cell, [cell][fastest signal in either direction, largest spread of the two bounds].
  double *cell_speed;
  struct pkpm_remap_flux_node *nodes; // Frame of every node.
  // Workspace for one transverse node. A side has a slot per velocity cell (slot = cell + 1) and
  // slot 0 for the labels outside its grid, where it has no blocks: an interval of the supermesh
  // then reads and writes the slots of its two cells with no test.
  struct gkyl_supermesh_1d_interval *mesh; // Supermesh.
  double *node_X; // Blocks in the frame of the side, [side][cell][mode][block].
  double *node_Y; // Blocks in the face frame, [side][slot][mode][block] (slot 0: zero).
  double *node_P; // Projection of the face-frame flux, [side][slot][mode][block].
  double *node_cell; // Cell coordinate of each slot (PKPM_RF_CELL_*), [side][slot].

  // Device version. The host copy keeps the device pointers to release them; the device copy has
  // its tables in tables_dev and its workspace of the faces of one launch in buffer_dev.
  double *tables_dev; // Tables of doubles of the device copy, in one allocation.
  int *line_upper_dev; // line_upper of the device copy.
  double *buffer_dev; // Workspace of the faces of one launch, [face][doubles of a face].
  long num_buffer_faces; // Faces the workspace holds (the most one launch computes).

  uint32_t flags;
  struct gkyl_dg_pkpm_remap_flux_surf *on_dev; // pointer to itself or device data
};

/**
 * Sizes and tables of the updater (shared by the host and device constructors); the kernels and
 * the workspace are not set.
 *
 * @param up Updater to fill.
 * @param inp Input parameters.
 */
void dg_pkpm_remap_flux_surf_setup(
  struct gkyl_dg_pkpm_remap_flux_surf *up, const struct gkyl_dg_pkpm_remap_flux_surf_inp *inp
);

// Set the kernels of the updater (the device copy sets its own in a device kernel).
GKYL_CU_D static void
dg_pkpm_remap_flux_surf_choose_kernels(struct gkyl_dg_pkpm_remap_flux_surf *up)
{
  int cdim = up->cdim;
  up->to_face = ser_pkpm_remap_flux_to_face_kernels[cdim - 1];
  up->interval = pkpm_remap_flux_interval_1v_p2;
  up->interval_flux = pkpm_remap_flux_interval_flux_1v_p2;
  up->label = pkpm_remap_flux_label_1v_p2;
  for (int d = 0; d < cdim; ++d) {
    up->trace[d] = ser_pkpm_remap_flux_trace_kernels[cdim - 1].kernels[d];
    up->from_face[d] = ser_pkpm_remap_flux_from_face_kernels[cdim - 1].kernels[d];
    up->store[d] = ser_pkpm_remap_flux_store_kernels[cdim - 1].kernels[d];
  }
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[cdim - 1];
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[cdim - 1];
}

// Value at the node of a p=1 field from its modal coefficients.
GKYL_CU_DH static inline double
pkpm_remap_flux_trace_at(int num_basis, const double *table, const double *coeff)
{
  double val = 0.0;
  for (int m = 0; m < num_basis; ++m) {
    val += table[m] * coeff[m];
  }
  return val;
}

// The sides of the face of direction dir between the cells at the linear indices loc_l (lower) and
// loc_r (upper). edge = 0: a face between two cells. edge = -1 (+1): a face of the lower (upper)
// edge of the direction, which has a flux boundary condition; its exterior side is the boundary
// cell on the face of the condition.
GKYL_CU_DH static inline void
pkpm_remap_flux_face_sides(
  const struct gkyl_dg_pkpm_remap_flux_surf *up, int dir, int edge, long loc_l, long loc_r,
  struct pkpm_remap_flux_sides *sides
)
{
  for (int s = 0; s < 2; ++s) {
    sides->cell[s] = s;
    sides->trace[s] = s;
    sides->map[s] = loc_r;
    sides->has_dist[s] = 1;
    sides->recv[s] = s;
    sides->b_edge[s] = 0;
    sides->wall[s] = 0;
  }
  if (edge != 0) {
    int e = edge < 0 ? dir : dir + up->cdim;
    int ext = edge < 0 ? 0 : 1, skin = 1 - ext;
    long loc_skin = edge < 0 ? loc_r : loc_l, loc_ghost = edge < 0 ? loc_l : loc_r;
    sides->cell[ext] = skin;
    sides->trace[ext] = up->edge_ext_side[e] > 0 ? 0 : 1;
    sides->map[ext] =
      gkyl_dg_node_geom_skin_face_loc(edge, up->edge_ext_side[e], loc_skin, loc_ghost);
    sides->has_dist[ext] = up->edge_has_dist[e];
    sides->recv[ext] = skin;
    sides->b_edge[ext] = 1;
    sides->wall[ext] = up->edge_wall[e];
  }
}

// The largest share of the flux outside the receiving side's velocity grid.
GKYL_CU_DH static inline double
pkpm_remap_flux_blend(const double *share)
{
  double momentum = 0.0, energy = 0.0;
  for (int s = 0; s < 2; ++s) {
    if (share[PKPM_RF_SHARE_MOM_TOT + s] > 0.0) {
      momentum =
        fmax(momentum, share[PKPM_RF_SHARE_MOM_OUT + s] / share[PKPM_RF_SHARE_MOM_TOT + s]);
    }
    if (share[PKPM_RF_SHARE_EN_TOT + s] > 0.0) {
      energy = fmax(energy, share[PKPM_RF_SHARE_EN_OUT + s] / share[PKPM_RF_SHARE_EN_TOT + s]);
    }
  }
  return fmax(momentum, energy);
}

// Thermal speed at one face of a node line of a cell, from the values of the thermal speed and the
// density at the line's two Gauss-Legendre nodes (lower, upper); sign is +1 for the upper face and
// -1 for the lower, and node_to_face is the distance from the nodes' midpoint to the face over the
// distance between the nodes. tau = 1/xi^2 is extrapolated linearly to the face: exact where the
// pressure is uniform and the density linear. On the face beyond the hotter node the result is
// limited to the ratio of the pressure and density traces (p = rho xi^2 at the nodes, both linear
// along the line), and never below the hot node's own value. A line with a non-positive node value
// keeps its linear extrapolation.
GKYL_CU_DH static inline double
pkpm_remap_flux_xi_line(
  double xi_lo, double xi_up, double rho_lo, double rho_up, double sign, double node_to_face
)
{
  // slope factor of the linear extrapolation from the two nodes to the face
  double slope = sign * node_to_face;
  if (!(xi_lo > 0.0 && xi_up > 0.0)) {
    return 0.5 * (xi_lo + xi_up) + slope * (xi_up - xi_lo);
  }
  double tau_lo = 1.0 / (xi_lo * xi_lo), tau_up = 1.0 / (xi_up * xi_up);
  double tau_face = 0.5 * (tau_lo + tau_up) + slope * (tau_up - tau_lo);
  double sign_hot = tau_lo < tau_up ? -1.0 : 1.0;
  if (sign == sign_hot) {
    double tau_hot = fmin(tau_lo, tau_up);
    double pres_lo = rho_lo / tau_lo, pres_up = rho_up / tau_up;
    double pres_face = 0.5 * (pres_lo + pres_up) + slope * (pres_up - pres_lo);
    double rho_face = 0.5 * (rho_lo + rho_up) + slope * (rho_up - rho_lo);
    double tau_min = (pres_face > 0.0 && rho_face > 0.0) ? fmin(tau_hot, rho_face / pres_face) :
                                                           tau_hot;
    tau_face = fmax(tau_face, tau_min);
  }
  return 1.0 / sqrt(tau_face);
}

// Thermal speed of a cell on one of its faces in direction dir (sign +1: upper, -1: lower), as the
// p=1 expansion xi_face whose trace on that face interpolates the face values of the cell's node
// lines along dir (pkpm_remap_flux_xi_line) across the face.
GKYL_CU_DH static inline void
pkpm_remap_flux_xi_face(
  const struct gkyl_dg_pkpm_remap_flux_surf *up, int dir, double sign, const double *fluid,
  const double *xi, double *xi_face
)
{
  int num_cell_nodes = up->num_cell_nodes;
  const int *line_upper = &up->line_upper[dir * num_cell_nodes];
  double node_xi[PKPM_MAX_CONF_BASIS], node_rho[PKPM_MAX_CONF_BASIS], line[PKPM_MAX_CONF_BASIS];
  up->conf_to_nodal(xi, node_xi);
  up->conf_to_nodal(&fluid[PKPM_FLUID_RHO * up->num_conf_basis], node_rho);
  for (int q = 0; q < num_cell_nodes; ++q) {
    int q_up = line_upper[q];
    if (q_up != q) {
      line[q] = pkpm_remap_flux_xi_line(
        node_xi[q], node_xi[q_up], node_rho[q], node_rho[q_up], sign, up->node_to_face
      );
      line[q_up] = line[q];
    }
  }
  up->conf_to_modal(line, xi_face);
}

// Fill the frame of one transverse node of a face of direction dir, whose frame is frame:
// the traces of both sides, their vectors by their components in the frame of the node, and the
// coefficients of the flux through the first direction of the frame, the normal of the face.
// The fluid state, the flow, the thermal speed and theta of side s are traced on the face trace[s]
// of their cell (0 its upper face, 1 its lower). The field direction bvar[s] of side s is the
// expansion of its cell, traced on the face itself, or where b_edge[s] the expansion over the
// face that the field gives for the exterior side of an edge. Returns whether both sides admit the
// frame map.
GKYL_CU_DH static inline int
pkpm_remap_flux_node_traces(
  const struct gkyl_dg_pkpm_remap_flux_surf *up, int dir, int node,
  const struct gkyl_gr_face_frame *frame, const int *trace, const int *b_edge, const int *wall,
  const double *const *bvar, const double *const *fluid, const double *const *u,
  const double *const *xi, const double *const *theta, struct pkpm_remap_flux_node *nd
)
{
  int nc = up->num_conf_basis, nn = up->num_nodes, na = up->num_trans_modes, admissible = 1;
  for (int i = 0; i < 3; ++i) {
    nd->rot[i] = frame->norm[i];
    nd->rot[3 + i] = frame->tau1[i];
    nd->rot[6 + i] = frame->tau2[i];
  }
  for (int s = 0; s < 2; ++s) {
    const double *table = &up->conf_trace[dir][(trace[s] * nn + node) * nc];
    const double *table_b = &up->conf_trace[dir][(s * nn + node) * nc];
    struct pkpm_remap_flux_side *sd = &nd->side[s];
    sd->rho = pkpm_remap_flux_trace_at(nc, table, fluid[s]);
    sd->xi = pkpm_remap_flux_trace_at(nc, table, xi[s]);
    sd->theta = pkpm_remap_flux_trace_at(nc, table, theta[s]);
    double u_node[3], b_node[3];
    for (int k = 0; k < 3; ++k) {
      u_node[k] = pkpm_remap_flux_trace_at(nc, table, &u[s][k * nc]);
      b_node[k] = b_edge[s] ? pkpm_remap_flux_trace_at(na, &up->psi[node * na], &bvar[s][k * na]) :
                              pkpm_remap_flux_trace_at(nc, table_b, &bvar[s][k * nc]);
    }
    pkpm_harm_vec_to_frame(nd->rot, u_node, sd->u);
    pkpm_harm_vec_to_frame(nd->rot, b_node, sd->b);
    // the image of the flow in a wall: its component along the normal of the face reversed
    sd->u[0] = wall[s] ? -sd->u[0] : sd->u[0];
    admissible = admissible && sd->rho > 0.0 && sd->xi > 0.0;
  }
  const struct pkpm_remap_flux_side *sl = &nd->side[0], *sr = &nd->side[1];
  // At a wall the image reverses the label w where the field goes through the wall, its
  // components along the normal on the two sides of the same sign, and where the two field
  // directions are opposite images of each other (which decides for a field along the wall); it
  // keeps the label where the field is mirrored.
  double b_normal = sl->b[0] * sr->b[0];
  double b_image = -sl->b[0] * sr->b[0] + sl->b[1] * sr->b[1] + sl->b[2] * sr->b[2];
  nd->image_side = wall[0] ? 0 : (wall[1] ? 1 : -1);
  nd->image_flip = (b_normal > 0.0 || b_image < 0.0) ? 1 : 0;
  for (int k = 0; k < PKPM_FC_NUM; ++k) {
    nd->fc[k] = 0.0;
  }
  pkpm_harm_face_coef(
    0, sl->u[0], sr->u[0], sl->xi, sr->xi, sl->b, sr->b, sl->theta, sr->theta, 1, nd->fc
  );
  return admissible;
}

// Fluid flux [F_rho, F (3), F_E] of the moments mom of the kinetic flux at a node, in a frame of
// density rho, flow u, thermal speed xi and field direction b whose vectors are held by their
// components in the frame of the node (pkpm_harm_fluid_moment_map): the momentum flux is returned
// in the basis of the stored state.
GKYL_CU_DH static inline void
pkpm_remap_flux_node_fluid(
  const struct pkpm_remap_flux_node *nd, const double *mom, double rho, const double *u, double xi,
  const double *b, double *flux
)
{
  double flux_frame[PKPM_FLUID_NUM_COMP];
  pkpm_harm_fluid_moment_map(mom, rho, u, xi, b, flux_frame);
  flux[0] = flux_frame[0];
  pkpm_harm_vec_from_frame(nd->rot, &flux_frame[1], &flux[1]);
  flux[4] = flux_frame[4];
}

// The image of the eight blocks of one velocity mode in a wall, in the face frame: F and G kept,
// the vector blocks reflected along dir and along par (orthogonal unit vectors, or zero), all
// times parity.
GKYL_CU_DH static inline void
pkpm_remap_flux_image_blocks(
  const double *dir, const double *par, double parity, const double *in, double *GKYL_RESTRICT out
)
{
  out[0] = parity * in[0];
  out[1] = parity * in[1];
  for (int v = 2; v < 8; v += 3) {
    double along_dir = dir[0] * in[v] + dir[1] * in[v + 1] + dir[2] * in[v + 2];
    double along_par = par[0] * in[v] + par[1] * in[v + 1] + par[2] * in[v + 2];
    for (int k = 0; k < 3; ++k) {
      out[v + k] = parity * (in[v + k] - 2.0 * dir[k] * along_dir - 2.0 * par[k] * along_par);
    }
  }
}

// At a node of a wall, the map of the image side to the face frame and the directions of its
// reflection. The image of the boundary cell in the face frame is, at the label wbar, the blocks
// of the boundary cell at s wbar (s = -1 where the image reverses the label), with the vector
// blocks reflected, within the plane across the field direction of the face frame, along the
// normal of the face, and for s = -1 also along that field direction: the component of a vector
// block along the normal then changes sign whatever its direction, and with it the flux of F and G
// it carries through the face. On a velocity grid whose cell edges are mirrored about zero the image with
// s = -1 has the grid of the boundary cell with the opposite shift along the field direction, and
// in each cell the expansion of the mirrored cell with its odd modes reversed.
GKYL_CU_DH static inline void
pkpm_remap_flux_node_image_map(struct pkpm_remap_flux_node *nd)
{
  for (int k = 0; k < 3; ++k) {
    nd->image_dir[k] = 0.0;
    nd->image_par[k] = 0.0;
  }
  if (nd->image_side < 0) {
    return;
  }
  // normal of the face (the first direction of the frame of the node) across the field direction
  double across[3], mag_sq = 0.0;
  for (int k = 0; k < 3; ++k) {
    across[k] = (k == 0 ? 1.0 : 0.0) - nd->b_bar[k] * nd->b_bar[0];
    mag_sq += across[k] * across[k];
  }
  double mag_inv = mag_sq > 1.0e-24 ? 1.0 / sqrt(mag_sq) : 0.0;
  for (int k = 0; k < 3; ++k) {
    nd->image_dir[k] = mag_inv * across[k];
    nd->image_par[k] = nd->image_flip ? nd->b_bar[k] : 0.0;
  }
  struct pkpm_remap_flux_side *image = &nd->side[nd->image_side];
  const struct pkpm_remap_flux_side *source = &nd->side[1 - nd->image_side];
  double shift_sign = nd->image_flip ? -1.0 : 1.0;
  image->map.r = source->map.r;
  image->map.c_par = shift_sign * source->map.c_par;
  image->kin[PKPM_RF_SIDE_R] = source->kin[PKPM_RF_SIDE_R];
  image->kin[PKPM_RF_SIDE_C] = shift_sign * source->kin[PKPM_RF_SIDE_C];
  image->kin[PKPM_RF_SIDE_KINV] = source->kin[PKPM_RF_SIDE_KINV];
  image->kin[PKPM_RF_SIDE_EG] = source->kin[PKPM_RF_SIDE_EG];
  image->kin[PKPM_RF_SIDE_CC] = source->kin[PKPM_RF_SIDE_CC];
  double along = 0.0;
  for (int k = 0; k < 3; ++k) {
    along += nd->image_dir[k] * source->kin[PKPM_RF_SIDE_CPERP + k];
  }
  for (int k = 0; k < 3; ++k) {
    image->kin[PKPM_RF_SIDE_CPERP + k] =
      source->kin[PKPM_RF_SIDE_CPERP + k] - 2.0 * nd->image_dir[k] * along;
  }
}

// The blocks of one velocity cell of the image side of a node of a wall, [mode][block], in the
// face frame (Y_image) and as the image side holds them for the label-paired flux (X_image), from
// those of its source cell on the other side (the same cell, or the mirrored one where the image
// reverses the label): the image of every mode, the odd mode reversed where the label is.
GKYL_CU_DH static inline void
pkpm_remap_flux_cell_image(
  const struct pkpm_remap_flux_node *nd, const double *X_source, const double *Y_source,
  double *GKYL_RESTRICT X_image, double *GKYL_RESTRICT Y_image
)
{
  for (int m = 0; m < PKPM_NUM_VEL_MODES; ++m) {
    double parity = (nd->image_flip && m == 1) ? -1.0 : 1.0;
    pkpm_remap_flux_image_blocks(
      nd->image_dir, nd->image_par, parity, &X_source[m * PKPM_DIST_NUM_BLOCKS],
      &X_image[m * PKPM_DIST_NUM_BLOCKS]
    );
    pkpm_remap_flux_image_blocks(
      nd->image_dir, nd->image_par, parity, &Y_source[m * PKPM_DIST_NUM_BLOCKS],
      &Y_image[m * PKPM_DIST_NUM_BLOCKS]
    );
  }
}

// The blocks of the image side of a node of a wall, in the face frame (node_Y) and as the image
// side holds them for the label-paired flux (node_X), from those of the other side: velocity cell
// k of the image is cell k of the other side, or its mirrored cell with the odd mode reversed
// where the image reverses the label. node_X is [side][cell][mode][block], node_Y
// [side][slot][mode][block] with slot = cell + 1.
GKYL_CU_DH static inline void
pkpm_remap_flux_node_image(
  int num_vel_cells, const struct pkpm_remap_flux_node *nd, double *node_X, double *node_Y
)
{
  int nv = num_vel_cells, nslot = nv + 1, ncoef = PKPM_REMAP_FLUX_NUM_COEFF;
  int image = nd->image_side, source = 1 - image;
  for (int k = 0; k < nv; ++k) {
    int k_source = nd->image_flip ? nv - 1 - k : k;
    pkpm_remap_flux_cell_image(
      nd, &node_X[(source * nv + k_source) * ncoef],
      &node_Y[(source * nslot + k_source + 1) * ncoef], &node_X[(image * nv + k) * ncoef],
      &node_Y[(image * nslot + k + 1) * ncoef]
    );
  }
}

// The face frame of a node and the map of each side to it, and the kinks of the HLL weights. A
// face that is not admissible (a non-positive density or thermal-speed trace at one of its nodes)
// takes the label-paired flux alone: its remap flux carries no weight and is formed with unit
// density and thermal speed on both sides, which keeps it finite.
GKYL_CU_DH static inline void
pkpm_remap_flux_node_frame(struct pkpm_remap_flux_node *nd, int admissible)
{
  double rho[2], xi[2];
  for (int s = 0; s < 2; ++s) {
    rho[s] = admissible ? nd->side[s].rho : 1.0;
    xi[s] = admissible ? nd->side[s].xi : 1.0;
  }
  const struct pkpm_remap_flux_side *sl = &nd->side[0], *sr = &nd->side[1];
  nd->rho_bar = 0.5 * (rho[0] + rho[1]);
  nd->xi_bar = 0.5 * (xi[0] + xi[1]);
  double bmag = 0.0;
  for (int k = 0; k < 3; ++k) {
    nd->u_bar[k] = 0.5 * (sl->u[k] + sr->u[k]);
    nd->b_bar[k] = 0.5 * (sl->b[k] + sr->b[k]);
    bmag += nd->b_bar[k] * nd->b_bar[k];
  }
  bmag = bmag > 0.0 ? 1.0 / sqrt(bmag) : 0.0;
  for (int k = 0; k < 3; ++k) {
    nd->b_bar[k] *= bmag;
  }
  for (int s = 0; s < 2; ++s) {
    struct pkpm_remap_flux_side *sd = &nd->side[s];
    pkpm_harm_face_map(
      rho[s], sd->u, xi[s], nd->rho_bar, nd->u_bar, nd->xi_bar, nd->b_bar, &sd->map
    );
    pkpm_harm_frame_factors(sd->map.K, sd->map.r, sd->map.c_perp, sd->fwd);
    pkpm_harm_frame_factors(sd->map.K_inv, sd->map.r_inv, sd->map.c_perp_inv, sd->bck);
    sd->kin[PKPM_RF_SIDE_R] = sd->map.r;
    sd->kin[PKPM_RF_SIDE_C] = sd->map.c_par;
    sd->kin[PKPM_RF_SIDE_KINV] = sd->map.K_inv;
    sd->kin[PKPM_RF_SIDE_EG] = sd->bck[PKPM_FRAME_K2];
    sd->kin[PKPM_RF_SIDE_CC] = sd->bck[PKPM_FRAME_CC];
    for (int k = 0; k < 3; ++k) {
      sd->kin[PKPM_RF_SIDE_CPERP + k] = sd->map.c_perp_inv[k];
    }
  }
  pkpm_remap_flux_node_image_map(nd);
  double a0 = nd->fc[PKPM_FC_A0], a1 = nd->fc[PKPM_FC_A1], c = nd->fc[PKPM_FC_C];
  nd->num_kinks = 0;
  if (fabs(a1) > 0.0) {
    double z = -a0 / a1;
    if (c > 0.0) {
      double z1 = (-c - a0) / a1, z2 = (c - a0) / a1;
      nd->kinks[0] = fmin(z1, z2);
      nd->kinks[1] = z;
      nd->kinks[2] = fmax(z1, z2);
      nd->num_kinks = 3;
    } else {
      nd->kinks[0] = z;
      nd->num_kinks = 1;
    }
  }
}

// The remap flux of one transverse node of a face: every velocity cell of both sides goes to the
// face frame, the flux is integrated over each interval of the supermesh of the two mapped grids
// and projected on the cells of both sides, and every projection goes back to its side and into
// the remap flux of the face. psi[s] holds the transverse modes at the node times the reciprocal
// of the Jacobian of side s there (the blocks of the node are then those of the plasma), and wpsi
// the weight of the node times the area element of the face and the transverse modes. Returns the
// face-frame moments of the flux in mom and adds to the shares of the face.
GKYL_CU_DH static inline void
pkpm_remap_flux_node_remap(
  const struct gkyl_dg_pkpm_remap_flux_surf *up, int dir, const double *const *psi,
  const double *wpsi, const struct pkpm_remap_flux_node *nd, int nflux, double *mom, double *share
)
{
  int nv = up->num_vel_cells, nslot = nv + 1;
  int ncoef = PKPM_REMAP_FLUX_NUM_COEFF;
  for (int s = 0; s < 2; ++s) {
    const struct pkpm_remap_flux_side *sd = &nd->side[s];
    for (int k = 0; k < nv; ++k) {
      long slot = s * nslot + k + 1;
      if (s != nd->image_side) {
        up->to_face(
          psi[s], nd->rot, sd->fwd, &up->block_traces[(s * nv + k) * nflux],
          &up->node_X[(s * nv + k) * ncoef], &up->node_Y[slot * ncoef]
        );
      }
      // eta = 2 (r wbar + c - w_center)/dw at the face-frame label wbar
      double *cell = &up->node_cell[slot * PKPM_RF_CELL_NUM];
      cell[PKPM_RF_CELL_ETA0] = (sd->map.c_par - up->vel_center[k]) * up->vel_rdw2[k];
      cell[PKPM_RF_CELL_ETA1] = sd->map.r * up->vel_rdw2[k];
      for (int m = 0; m < ncoef; ++m) {
        up->node_P[slot * ncoef + m] = 0.0;
      }
    }
  }

  // The image side of a node of a wall: the image of the other side in the face frame.
  if (nd->image_side >= 0) {
    pkpm_remap_flux_node_image(nv, nd, up->node_X, up->node_Y);
  }

  int num_intervals = gkyl_supermesh_1d_merge(
    nv + 1, up->vel_edges, nd->side[0].map.r, nd->side[0].map.c_par, nv + 1, up->vel_edges,
    nd->side[1].map.r, nd->side[1].map.c_par, nd->num_kinks, nd->kinks, up->vel_tol, up->mesh
  );
  for (int m = 0; m < PKPM_RF_NUM_MOMS; ++m) {
    mom[m] = 0.0;
  }
  for (int q = 0; q < num_intervals; ++q) {
    const struct gkyl_supermesh_1d_interval *iv = &up->mesh[q];
    long slot_l = iv->k_l + 1, slot_r = nslot + iv->k_r + 1;
    up->interval(
      nd->fc, iv->lo, iv->up, nd->side[0].kin, nd->side[1].kin,
      &up->node_cell[slot_l * PKPM_RF_CELL_NUM], &up->node_cell[slot_r * PKPM_RF_CELL_NUM],
      &up->node_Y[slot_l * ncoef], &up->node_Y[slot_r * ncoef], &up->node_P[slot_l * ncoef],
      &up->node_P[slot_r * ncoef], mom, share
    );
  }

  for (int s = 0; s < 2; ++s) {
    for (int k = 0; k < nv; ++k) {
      up->from_face[dir](
        wpsi, nd->rot, nd->side[s].bck, &up->node_P[(s * nslot + k + 1) * ncoef],
        &up->remap_flux[(s * nv + k) * nflux]
      );
    }
  }
}

// The label-paired flux of one transverse node of a face, into the label-paired flux of the
// face: the flux of the two sides paired at equal w, one velocity cell at a time (the blocks in
// the frame of each side are those pkpm_remap_flux_node_remap left for the node), with wpsi the
// weight of the node times the area element of the face and the transverse modes. Returns its
// fluid flux, the moment map of each one-sided contribution in the frame of that side, and raises
// the speeds of the cells of the face to those of this node times speed_fac (the area element of
// the face times the larger reciprocal of the Jacobians of its two sides at the node).
GKYL_CU_DH static inline void
pkpm_remap_flux_node_label(
  const struct gkyl_dg_pkpm_remap_flux_surf *up, int dir, const double *wpsi, double speed_fac,
  const struct pkpm_remap_flux_node *nd, int nflux, double *fluid_flux
)
{
  int nv = up->num_vel_cells, ncoef = PKPM_REMAP_FLUX_NUM_COEFF;
  double moms[2][PKPM_RF_NUM_MOMS];
  for (int s = 0; s < 2; ++s) {
    for (int m = 0; m < PKPM_RF_NUM_MOMS; ++m) {
      moms[s][m] = 0.0;
    }
  }
  for (int k = 0; k < nv; ++k) {
    double proj[PKPM_REMAP_FLUX_NUM_COEFF], speed[2] = {0.0, 0.0};
    up->label(
      nd->fc, up->vel_center[k], up->vel_dw[k], &up->node_X[k * ncoef],
      &up->node_X[(nv + k) * ncoef], proj, moms[0], moms[1], speed
    );
    up->cell_speed[2 * k] = fmax(up->cell_speed[2 * k], speed_fac * speed[0]);
    up->cell_speed[2 * k + 1] = fmax(up->cell_speed[2 * k + 1], speed_fac * speed[1]);
    up->store[dir](wpsi, nd->rot, proj, &up->label_flux[k * nflux]);
  }
  for (int m = 0; m < PKPM_FLUID_NUM_COMP; ++m) {
    fluid_flux[m] = 0.0;
  }
  for (int s = 0; s < 2; ++s) {
    const struct pkpm_remap_flux_side *sd = &nd->side[s];
    double side_flux[PKPM_FLUID_NUM_COMP];
    pkpm_remap_flux_node_fluid(nd, moms[s], sd->rho, sd->u, sd->xi, sd->b, side_flux);
    for (int m = 0; m < PKPM_FLUID_NUM_COMP; ++m) {
      fluid_flux[m] += side_flux[m];
    }
  }
}
