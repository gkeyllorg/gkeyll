/* -*- c++ -*- */

#include <cassert>
#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_pkpm_remap_flux_surf.h>
#include <gkyl_dg_pkpm_remap_flux_surf_priv.h>
#include <gkyl_util.h>
}

// Largest number of surface modes of the kinetic flux of a face, all blocks (3x).
#define REMAP_FLUX_MAX_FLUX (PKPM_DIST_NUM_BLOCKS * (PKPM_MAX_PHASE_BASIS / 2))
// Threads of a warp: the sums over the velocity cells take the threads of a warp first.
#define REMAP_FLUX_WARP_SIZE 32

// Faces of a block: as many as fill a warp with a thread per velocity cell of each (at least one),
// so that grids of few velocity cells use the whole warp.
static inline int
remap_flux_faces_per_block(int num_vel_cells)
{
  return num_vel_cells >= REMAP_FLUX_WARP_SIZE ? 1 : REMAP_FLUX_WARP_SIZE / num_vel_cells;
}

// Sums of one thread over the supermesh intervals and the velocity cell it owns at a node, added
// up over the threads of the block: the face-frame moments and the shares of the remap flux, and
// the moments of the two one-sided contributions of the label-paired flux.
enum {
  REMAP_FLUX_PART_MOM = 0,
  REMAP_FLUX_PART_SHARE = REMAP_FLUX_PART_MOM + PKPM_RF_NUM_MOMS,
  REMAP_FLUX_PART_MOM_L = REMAP_FLUX_PART_SHARE + PKPM_RF_SHARE_NUM,
  REMAP_FLUX_PART_MOM_R = REMAP_FLUX_PART_MOM_L + PKPM_RF_NUM_MOMS,
  REMAP_FLUX_PART_NUM = REMAP_FLUX_PART_MOM_R + PKPM_RF_NUM_MOMS
};

// Fluid fluxes of a node: of the remap flux and of the two one-sided contributions of the
// label-paired flux, [REMAP_FLUX_NODE_FLUID_*][PKPM_FLUID_NUM_COMP].
enum {
  REMAP_FLUX_NODE_FLUID_REMAP,
  REMAP_FLUX_NODE_FLUID_L,
  REMAP_FLUX_NODE_FLUID_R,
  REMAP_FLUX_NODE_FLUID_NUM
};

// Intervals of the supermesh of a node (REMAP_FLUX_COUNT_*).
enum {
  REMAP_FLUX_COUNT_INTERVALS, // intervals of the supermesh of the node
  REMAP_FLUX_COUNT_MAX_RUN, // most intervals of the supermesh of the node in one cell
  REMAP_FLUX_COUNT_NUM
};

// The intervals of the supermesh in one velocity cell of one side are consecutive.
enum {
  REMAP_FLUX_RUN_FIRST, // first interval in the cell
  REMAP_FLUX_RUN_COUNT, // intervals in the cell
  REMAP_FLUX_RUN_NUM
};

// Workspace of one face, shared by the threads of the block: the frame, the supermesh and its runs
// of every transverse node, and the buffers of the node being taken. A side has a slot per
// velocity cell (slot = cell + 1) and slot 0 for the labels outside its grid, where it has no
// blocks; thread t owns the velocity cell t, slot t + 1 of both sides.
struct remap_flux_face_buffer {
  double *node_Y; // Blocks in the face frame, [side][slot][mode][block] (slot 0: zero).
  double *flux_pts; // Flux at the points of each interval, [interval][PKPM_RF_NUM_FLUX_PTS].
  double *node_cell; // Cell coordinate of each slot (PKPM_RF_CELL_*), [side][slot].
  double *xi_face; // Thermal speed of each side on the face, [side][PKPM_MAX_CONF_BASIS].
  double *speed; // Largest speed of the fluid fluxes of each thread.
  // Sums over the velocity cells of each warp at each node, [node][warp][REMAP_FLUX_PART_NUM];
  // those of warp 0 end as the sums over all the velocity cells.
  double *node_part;
  double *node_fluid; // Fluid fluxes of each node, [node][REMAP_FLUX_NODE_FLUID_*][comp].
  int *runs; // Intervals of each velocity cell, [node][side][cell][REMAP_FLUX_RUN_NUM].
  int *counts; // Intervals of the supermesh of each node, [node][REMAP_FLUX_COUNT_NUM].
  int *admissible; // Whether every node of the face admits the frame map.
  struct pkpm_remap_flux_node *node; // Frame of each node.
  struct gkyl_supermesh_1d_interval *mesh; // Supermesh of each node, [node][interval].
};

// Doubles a struct takes in the workspace.
#define REMAP_FLUX_NUM_DOUBLES(type) ((long)((sizeof(type) + sizeof(double) - 1) / sizeof(double)))

// Doubles of the ints of the workspace.
GKYL_CU_DH static inline long
remap_flux_int_doubles(long num_ints)
{
  return (num_ints * (long)sizeof(int) + (long)sizeof(double) - 1) / (long)sizeof(double);
}

// Doubles of the workspace of one face.
GKYL_CU_DH static inline long
remap_flux_face_buffer_size(int num_vel_cells, int num_nodes)
{
  long nv = num_vel_cells, nslot = nv + 1, nn = num_nodes;
  long num_warps = (nv + REMAP_FLUX_WARP_SIZE - 1) / REMAP_FLUX_WARP_SIZE;
  long num_intervals = gkyl_supermesh_1d_max_intervals(nslot, nslot, 3);
  return 2 * nslot * PKPM_REMAP_FLUX_NUM_COEFF + num_intervals * PKPM_RF_NUM_FLUX_PTS +
         2 * nslot * PKPM_RF_CELL_NUM + 2 * PKPM_MAX_CONF_BASIS + nv +
         nn * num_warps * REMAP_FLUX_PART_NUM +
         nn * REMAP_FLUX_NODE_FLUID_NUM * PKPM_FLUID_NUM_COMP +
         remap_flux_int_doubles(nn * 2 * nv * REMAP_FLUX_RUN_NUM) +
         remap_flux_int_doubles(nn * REMAP_FLUX_COUNT_NUM + 1) +
         nn * REMAP_FLUX_NUM_DOUBLES(struct pkpm_remap_flux_node) +
         nn * num_intervals * REMAP_FLUX_NUM_DOUBLES(struct gkyl_supermesh_1d_interval);
}

// The buffers of the workspace of one face, which starts at base.
GKYL_CU_DH static inline struct remap_flux_face_buffer
remap_flux_face_buffer_at(double *base, int num_vel_cells, int num_nodes)
{
  long nv = num_vel_cells, nslot = nv + 1, nn = num_nodes;
  long num_warps = (nv + REMAP_FLUX_WARP_SIZE - 1) / REMAP_FLUX_WARP_SIZE;
  long num_intervals = gkyl_supermesh_1d_max_intervals(nslot, nslot, 3);
  struct remap_flux_face_buffer buf;
  buf.node_Y = base;
  buf.flux_pts = buf.node_Y + 2 * nslot * PKPM_REMAP_FLUX_NUM_COEFF;
  buf.node_cell = buf.flux_pts + num_intervals * PKPM_RF_NUM_FLUX_PTS;
  buf.xi_face = buf.node_cell + 2 * nslot * PKPM_RF_CELL_NUM;
  buf.speed = buf.xi_face + 2 * PKPM_MAX_CONF_BASIS;
  buf.node_part = buf.speed + nv;
  buf.node_fluid = buf.node_part + nn * num_warps * REMAP_FLUX_PART_NUM;
  double *runs = buf.node_fluid + nn * REMAP_FLUX_NODE_FLUID_NUM * PKPM_FLUID_NUM_COMP;
  buf.runs = (int *)runs;
  double *counts = runs + remap_flux_int_doubles(nn * 2 * nv * REMAP_FLUX_RUN_NUM);
  buf.counts = (int *)counts;
  buf.admissible = buf.counts + nn * REMAP_FLUX_COUNT_NUM;
  double *node = counts + remap_flux_int_doubles(nn * REMAP_FLUX_COUNT_NUM + 1);
  buf.node = (struct pkpm_remap_flux_node *)node;
  buf.mesh =
    (struct gkyl_supermesh_1d_interval *)(node +
                                          nn * REMAP_FLUX_NUM_DOUBLES(struct pkpm_remap_flux_node));
  return buf;
}

// The run of intervals of every velocity cell of both sides, from the sorted intervals of the
// supermesh. Returns the most intervals in one cell.
GKYL_CU_DH static inline int
remap_flux_interval_runs(
  int num_vel_cells, int num_intervals, const struct gkyl_supermesh_1d_interval *mesh, int *runs
)
{
  for (int i = 0; i < 2 * num_vel_cells * REMAP_FLUX_RUN_NUM; ++i) {
    runs[i] = 0;
  }
  int max_count = 0;
  for (int q = 0; q < num_intervals; ++q) {
    for (int s = 0; s < 2; ++s) {
      int cell = s == 0 ? mesh[q].k_l : mesh[q].k_r;
      if (cell >= 0) {
        int *run = &runs[(s * num_vel_cells + cell) * REMAP_FLUX_RUN_NUM];
        if (run[REMAP_FLUX_RUN_COUNT] == 0) {
          run[REMAP_FLUX_RUN_FIRST] = q;
        }
        assert(run[REMAP_FLUX_RUN_FIRST] + run[REMAP_FLUX_RUN_COUNT] == q);
        run[REMAP_FLUX_RUN_COUNT] += 1;
        max_count = GKYL_MAX2(max_count, run[REMAP_FLUX_RUN_COUNT]);
      }
    }
  }
  return max_count;
}

// A thread block per faces_per_block faces of direction dir, with a thread per velocity cell of
// each (the faces of a block are independent; they share its barriers). The owning cell of face
// face_offset + blockIdx.x faces_per_block + threadIdx.x/num_vel_cells of face_range is the upper
// cell of the face. The operations are those
// of remap_flux_face of the host, with the work of the face that is not per velocity cell shared
// out by node: the threads first form the frame, the supermesh and its runs of a node each; then,
// node after node, they share out the intervals of the supermesh for their flux, each projects the
// flux of the intervals in its own velocity cell, and the sums over the velocity cells are taken
// in pairs of threads; at the end the threads form the fluid fluxes of a node each, and add them
// up over the nodes in their order. The results are those of the sums over the velocity cells and
// the nodes in that order (of the original device kernel).
__global__ static void
gkyl_dg_pkpm_remap_flux_surf_face_cu_kernel(
  const struct gkyl_dg_pkpm_remap_flux_surf *up, int dir, long face_offset, int faces_per_block,
  struct gkyl_range face_range, struct gkyl_range conf_range_ext, struct gkyl_range phase_range,
  struct gkyl_range phase_range_ext, const struct gkyl_array *bvar,
  const struct gkyl_array *bvar_edge, const struct gkyl_array *fluid,
  const struct gkyl_array *u, const struct gkyl_array *xi, const struct gkyl_array *theta,
  const struct gkyl_array *fin, struct gkyl_array *conf_flux_surf,
  struct gkyl_array *fluid_flux_surf, struct gkyl_array *rate_surf_f,
  struct gkyl_array *rate_surf_fluid, struct gkyl_array *blend
)
{
  int cdim = up->cdim, nv = up->num_vel_cells, nk = up->num_surf_basis, nslot = nv + 1;
  int nflux = PKPM_DIST_NUM_BLOCKS * nk, na = up->num_trans_modes, nn = up->num_nodes;
  int num_fluid = PKPM_FLUID_NUM_COMP * na, ncoef = PKPM_REMAP_FLUX_NUM_COEFF;
  int max_intervals = gkyl_supermesh_1d_max_intervals(nslot, nslot, 3);
  int face = blockIdx.x * faces_per_block + threadIdx.x / nv;
  int cell = threadIdx.x % nv, slot = cell + 1;
  // The warps of the velocity cells of the face (their sums), and the threads of the hardware warp
  // of this thread (the faces of a block of several fit in one).
  int lane = cell % REMAP_FLUX_WARP_SIZE, warp = cell / REMAP_FLUX_WARP_SIZE;
  int num_warps = (nv + REMAP_FLUX_WARP_SIZE - 1) / REMAP_FLUX_WARP_SIZE;
  int warp_threads = GKYL_MIN2(REMAP_FLUX_WARP_SIZE, nv - warp * REMAP_FLUX_WARP_SIZE);
  int hw_threads = GKYL_MIN2(
    REMAP_FLUX_WARP_SIZE,
    (int)blockDim.x - (int)(threadIdx.x / REMAP_FLUX_WARP_SIZE) * REMAP_FLUX_WARP_SIZE
  );
  unsigned warp_mask = hw_threads == REMAP_FLUX_WARP_SIZE ? 0xffffffffu : (1u << hw_threads) - 1u;
  bool is_first = cell == 0;
  struct remap_flux_face_buffer buf =
    remap_flux_face_buffer_at(&up->buffer_dev[face * remap_flux_face_buffer_size(nv, nn)], nv, nn);

  // The two cells of the face, and the velocity cell of this thread in the column of each.
  int idx[2][GKYL_MAX_DIM];
  gkyl_sub_range_inv_idx(&face_range, face_offset + face, idx[1]);
  gkyl_copy_int_arr(cdim, idx[1], idx[0]);
  idx[0][dir] = idx[0][dir] - 1;
  long cloc[2], ploc[2];
  for (int s = 0; s < 2; ++s) {
    cloc[s] = gkyl_range_idx(&conf_range_ext, idx[s]);
    idx[s][cdim] = phase_range.lower[cdim] + cell;
    ploc[s] = gkyl_range_idx(&phase_range_ext, idx[s]);
  }
  // The cell of each side (its own, or the boundary cell for the exterior side of an edge with a
  // flux boundary condition), the face of that cell its traces are taken on, and the terms of the
  // map of that face. The field direction of each side is that of its own cell, or for the
  // exterior side of such an edge the one the field gives on the face.
  int edge = 0;
  edge = (idx[1][dir] == face_range.lower[dir] && up->edge_ext_side[dir] != 0) ? -1 : edge;
  edge = (idx[1][dir] == face_range.upper[dir] && up->edge_ext_side[dir + cdim] != 0) ? 1 : edge;
  struct pkpm_remap_flux_sides sides;
  pkpm_remap_flux_face_sides(up, dir, edge, cloc[0], cloc[1], &sides);
  const struct gkyl_dg_map_face *side_map[2];
  for (int s = 0; s < 2; ++s) {
    side_map[s] = gkyl_dg_node_geom_face_map(up->face_map, up->map_stride, nn, dir, sides.map[s]);
  }
  const struct gkyl_dg_map_face *face_map =
    gkyl_dg_node_geom_face_map(up->face_map, up->map_stride, nn, dir, cloc[1]);
  const struct gkyl_gr_face_frame *frame =
    gkyl_dg_node_geom_face_frames(up->face, up->stride, nn, dir, cloc[1]);
  double rate = 1.5 * (2.0 / up->phase_grid.dx[dir]);

  // 1. The modal block traces of this thread's velocity cell on both sides. The remap flux of the
  // cell is summed over the nodes directly in conf_flux_surf, the label-paired flux in label_flux.
  double block_traces[2][REMAP_FLUX_MAX_FLUX], label_flux[REMAP_FLUX_MAX_FLUX];
  double cell_speed[2] = {0.0, 0.0};
  double jvinv = 1.0 / up->vel_jacob[cell];
  up->trace[dir](
    jvinv, (const double *)gkyl_array_cfetch(fin, ploc[sides.cell[0]]),
    (const double *)gkyl_array_cfetch(fin, ploc[sides.cell[1]]), block_traces[0], block_traces[1]
  );
  // A side with distributions takes them on its own side of the face; the traces of an empty side
  // are zero.
  for (int s = 0; s < 2; ++s) {
    for (int m = 0; m < nflux; ++m) {
      block_traces[s][m] = sides.has_dist[s] ? block_traces[s][m] : 0.0;
    }
  }
  // At a wall, the traces of the mirrored velocity cell of the boundary cell, which the image
  // takes at the nodes where it reverses w.
  int wall_side = sides.wall[0] ? 0 : (sides.wall[1] ? 1 : -1);
  double mirror_traces[REMAP_FLUX_MAX_FLUX];
  if (wall_side >= 0) {
    int source = 1 - wall_side, cell_mirror = nv - 1 - cell;
    int idx_mirror[GKYL_MAX_DIM];
    gkyl_copy_int_arr(cdim, idx[sides.cell[source]], idx_mirror);
    idx_mirror[cdim] = phase_range.lower[cdim] + cell_mirror;
    const double *f_mirror =
      (const double *)gkyl_array_cfetch(fin, gkyl_range_idx(&phase_range_ext, idx_mirror));
    double unused_traces[REMAP_FLUX_MAX_FLUX];
    up->trace[dir](
      1.0 / up->vel_jacob[cell_mirror], f_mirror, f_mirror,
      source == 0 ? mirror_traces : unused_traces, source == 0 ? unused_traces : mirror_traces
    );
  }
  double *out = &((double *)gkyl_array_fetch(conf_flux_surf, ploc[1]))[2 * dir * nflux];
  for (int m = 0; m < 2 * nflux; ++m) {
    out[m] = 0.0;
  }
  for (int m = 0; m < nflux; ++m) {
    label_flux[m] = 0.0;
  }

  // 2. The thermal speed of each side on this face, and slot 0 of each side: the labels outside
  // its grid, with no blocks and every share of the flux counted as outside (a side per thread).
  const double *bvar_s[2], *fluid_s[2], *u_s[2], *xi_face_s[2], *theta_s[2];
  for (int s = 0; s < 2; ++s) {
    long side_loc = cloc[sides.cell[s]];
    bvar_s[s] = sides.b_edge[s] ? (const double *)gkyl_array_cfetch(bvar_edge, cloc[s]) :
                                  (const double *)gkyl_array_cfetch(bvar, cloc[s]);
    fluid_s[s] = (const double *)gkyl_array_cfetch(fluid, side_loc);
    u_s[s] = (const double *)gkyl_array_cfetch(u, side_loc);
    theta_s[s] = (const double *)gkyl_array_cfetch(theta, side_loc);
    xi_face_s[s] = &buf.xi_face[s * PKPM_MAX_CONF_BASIS];
  }
  for (int s = cell; s < 2; s += nv) {
    pkpm_remap_flux_xi_face(
      up, dir, sides.trace[s] == 0 ? 1.0 : -1.0, fluid_s[s],
      (const double *)gkyl_array_cfetch(xi, cloc[sides.cell[s]]),
      &buf.xi_face[s * PKPM_MAX_CONF_BASIS]
    );
    for (int m = 0; m < ncoef; ++m) {
      buf.node_Y[s * nslot * ncoef + m] = 0.0;
    }
    double *node_cell = &buf.node_cell[s * nslot * PKPM_RF_CELL_NUM];
    node_cell[PKPM_RF_CELL_ETA0] = 0.0;
    node_cell[PKPM_RF_CELL_ETA1] = 0.0;
    node_cell[PKPM_RF_CELL_OUT] = 1.0;
  }
  if (is_first) {
    buf.admissible[0] = 1;
  }
  __syncthreads();

  // 3. The traces at every node, whether every node of the face admits the frame map, and the
  // frame, the supermesh of the two mapped velocity grids and its runs of every node (a node per
  // thread).
  int node_admissible = 1;
  for (int i = cell; i < nn; i += nv) {
    node_admissible =
      pkpm_remap_flux_node_traces(
        up, dir, i, &frame[i], sides.trace, sides.b_edge, sides.wall, bvar_s, fluid_s, u_s, xi_face_s, theta_s,
        &buf.node[i]
      ) &&
                      node_admissible;
  }
  if (!node_admissible) {
    buf.admissible[0] = 0;
  }
  __syncthreads();
  int admissible = buf.admissible[0];
  for (int i = cell; i < nn; i += nv) {
    struct pkpm_remap_flux_node *nd = &buf.node[i];
    struct gkyl_supermesh_1d_interval *mesh = &buf.mesh[i * max_intervals];
    pkpm_remap_flux_node_frame(nd, admissible);
    int num_intervals = gkyl_supermesh_1d_merge(
      nv + 1, up->vel_edges, nd->side[0].map.r, nd->side[0].map.c_par, nv + 1, up->vel_edges,
      nd->side[1].map.r, nd->side[1].map.c_par, nd->num_kinks, nd->kinks, up->vel_tol, mesh
    );
    int *counts = &buf.counts[i * REMAP_FLUX_COUNT_NUM];
    counts[REMAP_FLUX_COUNT_INTERVALS] = num_intervals;
    counts[REMAP_FLUX_COUNT_MAX_RUN] =
      remap_flux_interval_runs(nv, num_intervals, mesh, &buf.runs[i * 2 * nv * REMAP_FLUX_RUN_NUM]);
  }
  __syncthreads();

  // 4. The remap flux and the label-paired flux of every node. A node reads the frame, the
  // supermesh and the runs of its own; the slots of the face frame and the cell coordinates are
  // rewritten only after the barrier that follows the intervals of the previous node, and the
  // flux at the points of the intervals only after the barrier that follows the slots.
  for (int i = 0; i < nn; ++i) {
    // The transverse modes at the node times the reciprocal of the Jacobian of each side there,
    // and the weight of the node times the area element of the face and the transverse modes.
    double psi[2][PKPM_REMAP_FLUX_MAX_TRANS_MODES], wpsi[PKPM_REMAP_FLUX_MAX_TRANS_MODES];
    double rjac[2] = {side_map[0][i].rjac[sides.trace[0]], side_map[1][i].rjac[sides.trace[1]]};
    for (int a = 0; a < na; ++a) {
      psi[0][a] = rjac[0] * up->psi[i * na + a];
      psi[1][a] = rjac[1] * up->psi[i * na + a];
      wpsi[a] = face_map[i].area * up->wpsi[i * na + a];
    }
    double speed_fac =
      face_map[i].area * fmax(face_map[i].rjac[sides.recv[0]], face_map[i].rjac[sides.recv[1]]);
    const struct pkpm_remap_flux_node *nd = &buf.node[i];
    const struct gkyl_supermesh_1d_interval *mesh = &buf.mesh[i * max_intervals];
    const int *runs = &buf.runs[i * 2 * nv * REMAP_FLUX_RUN_NUM];
    const int *counts = &buf.counts[i * REMAP_FLUX_COUNT_NUM];

    // The blocks of this thread's velocity cell in the frame of each side and in the face frame.
    double node_X[2][PKPM_REMAP_FLUX_NUM_COEFF];
    for (int s = 0; s < 2; ++s) {
      const struct pkpm_remap_flux_side *sd = &nd->side[s];
      double *node_cell = &buf.node_cell[(s * nslot + slot) * PKPM_RF_CELL_NUM];
      if (s != nd->image_side) {
        up->to_face(
          psi[s], nd->rot, sd->fwd, block_traces[s], node_X[s],
          &buf.node_Y[(s * nslot + slot) * ncoef]
        );
      }
      // eta = 2 (r wbar + c - w_center)/dw at the face-frame label wbar
      node_cell[PKPM_RF_CELL_ETA0] = (sd->map.c_par - up->vel_center[cell]) * up->vel_rdw2[cell];
      node_cell[PKPM_RF_CELL_ETA1] = sd->map.r * up->vel_rdw2[cell];
      node_cell[PKPM_RF_CELL_OUT] = 0.0;
    }
    // The image side of a node of a wall: the image, in the face frame, of this thread's cell of
    // the other side, or of its mirrored cell where the image reverses w.
    if (nd->image_side >= 0) {
      int image = nd->image_side, source = 1 - image;
      double X_source[PKPM_REMAP_FLUX_NUM_COEFF], Y_source[PKPM_REMAP_FLUX_NUM_COEFF];
      up->to_face(
        psi[source], nd->rot, nd->side[source].fwd,
        nd->image_flip ? mirror_traces : block_traces[source], X_source, Y_source
      );
      pkpm_remap_flux_cell_image(
        nd, X_source, Y_source, node_X[image], &buf.node_Y[(image * nslot + slot) * ncoef]
      );
    }
    __syncthreads();

    // The flux at the points of every interval of the supermesh, with its moments and shares:
    // the threads of the block share out the intervals.
    int num_intervals = counts[REMAP_FLUX_COUNT_INTERVALS];
    double part[REMAP_FLUX_PART_NUM];
    for (int m = 0; m < REMAP_FLUX_PART_NUM; ++m) {
      part[m] = 0.0;
    }
    for (int q = cell; q < num_intervals; q += nv) {
      const struct gkyl_supermesh_1d_interval *iv = &mesh[q];
      long slot_l = iv->k_l + 1, slot_r = nslot + iv->k_r + 1;
      up->interval_flux(
        nd->fc, iv->lo, iv->up, nd->side[0].kin, nd->side[1].kin,
        &buf.node_cell[slot_l * PKPM_RF_CELL_NUM], &buf.node_cell[slot_r * PKPM_RF_CELL_NUM],
        &buf.node_Y[slot_l * ncoef], &buf.node_Y[slot_r * ncoef],
        &buf.flux_pts[q * PKPM_RF_NUM_FLUX_PTS], &part[REMAP_FLUX_PART_MOM],
        &part[REMAP_FLUX_PART_SHARE]
      );
    }
    __syncthreads();

    // The projection of the flux onto this thread's velocity cell, as a cell of the left side and
    // as one of the right, from the intervals in the cell (the threads of the block take theirs
    // together, one per pass); then the projections back in the frame of each side, into the
    // remap flux of the face, and the label-paired flux of the cell.
    int max_run = counts[REMAP_FLUX_COUNT_MAX_RUN];
    double node_P[2][PKPM_REMAP_FLUX_NUM_COEFF];
    for (int s = 0; s < 2; ++s) {
      for (int m = 0; m < ncoef; ++m) {
        node_P[s][m] = 0.0;
      }
    }
    for (int j = 0; j < max_run; ++j) {
      for (int s = 0; s < 2; ++s) {
        const int *run = &runs[(s * nv + cell) * REMAP_FLUX_RUN_NUM];
        if (j < run[REMAP_FLUX_RUN_COUNT]) {
          int q = run[REMAP_FLUX_RUN_FIRST] + j;
          pkpm_remap_flux_interval_proj_1v_p2(
            mesh[q].lo, mesh[q].up, &buf.node_cell[(s * nslot + slot) * PKPM_RF_CELL_NUM],
            &buf.flux_pts[q * PKPM_RF_NUM_FLUX_PTS], node_P[s]
          );
        }
      }
    }
    for (int s = 0; s < 2; ++s) {
      up->from_face[dir](wpsi, nd->rot, nd->side[s].bck, node_P[s], &out[s * nflux]);
    }
    double proj[PKPM_REMAP_FLUX_NUM_COEFF], speed[2] = {0.0, 0.0};
    up->label(
      nd->fc, up->vel_center[cell], up->vel_dw[cell], node_X[0], node_X[1], proj,
      &part[REMAP_FLUX_PART_MOM_L], &part[REMAP_FLUX_PART_MOM_R], speed
    );
    cell_speed[0] = fmax(cell_speed[0], speed_fac * speed[0]);
    cell_speed[1] = fmax(cell_speed[1], speed_fac * speed[1]);
    up->store[dir](wpsi, nd->rot, proj, label_flux);

    // The sums over the velocity cells of each warp, in pairs of threads (cell c takes c + stride
    // when c is a multiple of 2 stride); the first thread of the warp ends with them.
    double *node_part = &buf.node_part[(i * num_warps + warp) * REMAP_FLUX_PART_NUM];
    for (int m = 0; m < REMAP_FLUX_PART_NUM; ++m) {
      double sum = part[m];
      for (int stride = 1; stride < warp_threads; stride *= 2) {
        double other = __shfl_down_sync(warp_mask, sum, stride);
        if (lane % (2 * stride) == 0 && lane + stride < warp_threads) {
          sum += other;
        }
      }
      if (lane == 0) {
        node_part[m] = sum;
      }
    }
  }

  // 5. The rate of the kinetic flux of the face from the largest speeds of this velocity cell
  // (which carry the terms of the map of their nodes), and the sums over the warps, in pairs as within a warp.
  buf.speed[cell] = cell_speed[1];
  ((double *)gkyl_array_fetch(rate_surf_f, ploc[1]))[dir] = rate * cell_speed[0];
  __syncthreads();
  for (int stride = 1; stride < num_warps; stride *= 2) {
    for (int k = cell; k < nn * num_warps * REMAP_FLUX_PART_NUM; k += nv) {
      int w = (k / REMAP_FLUX_PART_NUM) % num_warps;
      if (w % (2 * stride) == 0 && w + stride < num_warps) {
        buf.node_part[k] += buf.node_part[k + stride * REMAP_FLUX_PART_NUM];
      }
    }
    __syncthreads();
  }

  // 6. The fluid fluxes of every node (a node per thread).
  for (int i = cell; i < nn; i += nv) {
    const double *sum = &buf.node_part[i * num_warps * REMAP_FLUX_PART_NUM];
    const struct pkpm_remap_flux_node *nd = &buf.node[i];
    double *node_fluid = &buf.node_fluid[i * REMAP_FLUX_NODE_FLUID_NUM * PKPM_FLUID_NUM_COMP];
    pkpm_remap_flux_node_fluid(
      nd, &sum[REMAP_FLUX_PART_MOM], nd->rho_bar, nd->u_bar, nd->xi_bar, nd->b_bar,
      &node_fluid[REMAP_FLUX_NODE_FLUID_REMAP * PKPM_FLUID_NUM_COMP]
    );
    for (int s = 0; s < 2; ++s) {
      const struct pkpm_remap_flux_side *sd = &nd->side[s];
      pkpm_remap_flux_node_fluid(
        nd, &sum[s == 0 ? REMAP_FLUX_PART_MOM_L : REMAP_FLUX_PART_MOM_R], sd->rho, sd->u, sd->xi,
        sd->b, &node_fluid[(REMAP_FLUX_NODE_FLUID_L + s) * PKPM_FLUID_NUM_COMP]
      );
    }
  }
  __syncthreads();

  // 7. The blend: the largest share of the remap flux outside the receiving grid, and 1 on a face
  // that is not admissible (every thread, from the shares of the nodes in their order); the rate
  // of the fluid flux (the first thread); the fluid flux of the face, from the fluid fluxes of the
  // nodes in their order (a mode of a component per thread); and the kinetic flux of the face.
  double share[PKPM_RF_SHARE_NUM];
  for (int m = 0; m < PKPM_RF_SHARE_NUM; ++m) {
    share[m] = 0.0;
  }
  for (int i = 0; i < nn; ++i) {
    const double *sum = &buf.node_part[i * num_warps * REMAP_FLUX_PART_NUM];
    for (int m = 0; m < PKPM_RF_SHARE_NUM; ++m) {
      share[m] += sum[REMAP_FLUX_PART_SHARE + m];
    }
  }
  double face_blend = admissible ? pkpm_remap_flux_blend(share) : 1.0;
  double remap_weight = 1.0 - face_blend;
  if (is_first) {
    double alpha_fluid = 0.0;
    for (int t = 0; t < nv; ++t) {
      alpha_fluid = fmax(alpha_fluid, buf.speed[t]);
    }
    ((double *)gkyl_array_fetch(rate_surf_fluid, cloc[1]))[dir] = rate * alpha_fluid;
    ((double *)gkyl_array_fetch(blend, cloc[1]))[dir] = face_blend;
  }
  double *fluid_flux = &((double *)gkyl_array_fetch(fluid_flux_surf, cloc[1]))[dir * num_fluid];
  for (int k = cell; k < num_fluid; k += nv) {
    int m = k / na, a = k % na;
    double fluid_remap = 0.0, fluid_label = 0.0;
    for (int i = 0; i < nn; ++i) {
      const double *node_fluid =
        &buf.node_fluid[i * REMAP_FLUX_NODE_FLUID_NUM * PKPM_FLUID_NUM_COMP];
      double wpsi = face_map[i].area * up->wpsi[i * na + a];
      fluid_remap += wpsi * node_fluid[REMAP_FLUX_NODE_FLUID_REMAP * PKPM_FLUID_NUM_COMP + m];
      fluid_label += wpsi * node_fluid[REMAP_FLUX_NODE_FLUID_L * PKPM_FLUID_NUM_COMP + m];
      fluid_label += wpsi * node_fluid[REMAP_FLUX_NODE_FLUID_R * PKPM_FLUID_NUM_COMP + m];
    }
    fluid_flux[k] = remap_weight * fluid_remap + face_blend * fluid_label;
  }
  for (int s = 0; s < 2; ++s) {
    for (int m = 0; m < nflux; ++m) {
      out[s * nflux + m] =
        up->vel_jacob[cell] * (remap_weight * out[s * nflux + m] + face_blend * label_flux[m]);
    }
  }
}

// A cell takes, in each direction, the larger of the rates of its two faces (its own lower face
// and that of its upper neighbor); the rates of the directions add. One thread per cell.
__global__ static void
gkyl_dg_pkpm_remap_flux_surf_rate_cu_kernel(
  int cdim, struct gkyl_range range, struct gkyl_range range_ext,
  const struct gkyl_array *rate_surf, struct gkyl_array *cflrate
)
{
  int idx[GKYL_MAX_DIM], idx_up[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < range.volume;
       linc += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&range, linc, idx);
    long loc = gkyl_range_idx(&range_ext, idx);
    const double *rate_lo = (const double *)gkyl_array_cfetch(rate_surf, loc);
    double *cflrate_d = (double *)gkyl_array_fetch(cflrate, loc);
    for (int dir = 0; dir < cdim; ++dir) {
      gkyl_copy_int_arr(range.ndim, idx, idx_up);
      idx_up[dir] = idx_up[dir] + 1;
      const double *rate_up =
        (const double *)gkyl_array_cfetch(rate_surf, gkyl_range_idx(&range_ext, idx_up));
      cflrate_d[0] += fmax(rate_lo[dir], rate_up[dir]);
    }
  }
}

void
gkyl_dg_pkpm_remap_flux_surf_advance_cu(
  struct gkyl_dg_pkpm_remap_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *conf_range_ext, const struct gkyl_range *phase_range,
  const struct gkyl_range *phase_range_ext, const struct gkyl_array *bvar,
  const struct gkyl_array *bvar_edge,
  const struct gkyl_array *fluid, const struct gkyl_array *u, const struct gkyl_array *xi,
  const struct gkyl_array *theta, const struct gkyl_array *fin, struct gkyl_array *conf_flux_surf,
  struct gkyl_array *fluid_flux_surf, struct gkyl_array *rate_surf_f,
  struct gkyl_array *rate_surf_fluid, struct gkyl_array *cflrate_f,
  struct gkyl_array *cflrate_fluid, struct gkyl_array *blend
)
{
  int cdim = up->cdim;
  for (int dir = 0; dir < cdim; ++dir) {
    // The faces of the direction by their owning cells: every interior cell (its lower face) and
    // the upper ghost layer (the upper boundary faces).
    int lower[GKYL_MAX_CDIM], upper[GKYL_MAX_CDIM];
    for (int d = 0; d < cdim; ++d) {
      lower[d] = conf_range->lower[d];
      upper[d] = conf_range->upper[d] + (d == dir ? 1 : 0);
    }
    struct gkyl_range face_range;
    gkyl_range_init(&face_range, cdim, lower, upper);
    for (long face_offset = 0; face_offset < face_range.volume;
         face_offset += up->num_buffer_faces) {
      // the faces in whole blocks of faces_per_block, then the rest a face per block
      long num_faces = GKYL_MIN2(up->num_buffer_faces, face_range.volume - face_offset);
      int faces_per_block = remap_flux_faces_per_block(up->num_vel_cells);
      long num_blocks[2] = {num_faces / faces_per_block, num_faces % faces_per_block};
      long block_offset[2] = {face_offset, face_offset + num_blocks[0] * faces_per_block};
      for (int k = 0; k < 2; ++k) {
        int fpb = k == 0 ? faces_per_block : 1;
        if (num_blocks[k] > 0) {
          gkyl_dg_pkpm_remap_flux_surf_face_cu_kernel<<<num_blocks[k], fpb * up->num_vel_cells>>>(
            up->on_dev, dir, block_offset[k], fpb, face_range, *conf_range_ext, *phase_range,
            *phase_range_ext, bvar->on_dev, bvar_edge ? bvar_edge->on_dev : 0, fluid->on_dev,
            u->on_dev, xi->on_dev, theta->on_dev,
            fin->on_dev, conf_flux_surf->on_dev, fluid_flux_surf->on_dev, rate_surf_f->on_dev,
            rate_surf_fluid->on_dev, blend->on_dev
          );
        }
      }
    }
  }
  gkyl_dg_pkpm_remap_flux_surf_rate_cu_kernel<<<phase_range->nblocks, phase_range->nthreads>>>(
    cdim, *phase_range, *phase_range_ext, rate_surf_f->on_dev, cflrate_f->on_dev
  );
  gkyl_dg_pkpm_remap_flux_surf_rate_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    cdim, *conf_range, *conf_range_ext, rate_surf_fluid->on_dev, cflrate_fluid->on_dev
  );
}

__global__ static void
dg_pkpm_remap_flux_surf_set_cu_dev_ptrs(struct gkyl_dg_pkpm_remap_flux_surf *up)
{
  dg_pkpm_remap_flux_surf_choose_kernels(up);
}

// Most bytes of the device workspace of the faces of one launch; a direction with more faces
// than fit takes several launches.
#define REMAP_FLUX_MAX_BUFFER_BYTES (1L << 30)

struct gkyl_dg_pkpm_remap_flux_surf *
gkyl_dg_pkpm_remap_flux_surf_cu_dev_inew(const struct gkyl_dg_pkpm_remap_flux_surf_inp *inp)
{
  struct gkyl_dg_pkpm_remap_flux_surf *up =
    (struct gkyl_dg_pkpm_remap_flux_surf *)gkyl_malloc(sizeof(*up));
  dg_pkpm_remap_flux_surf_setup(up, inp);
  int cdim = up->cdim, nv = up->num_vel_cells, nn = up->num_nodes, na = up->num_trans_modes;
  int nc = up->num_conf_basis;
  assert(nv <= 1024); // one thread per velocity cell in a block

  // The workspace of the faces of one launch: at most the faces of a direction (one more layer
  // of cells than the grid along it), and no more than fit the largest workspace.
  long num_faces = 0;
  for (int dir = 0; dir < cdim; ++dir) {
    long num_dir = 1;
    for (int d = 0; d < cdim; ++d) {
      num_dir *= inp->phase_grid->cells[d] + (d == dir ? 1 : 0);
    }
    num_faces = GKYL_MAX2(num_faces, num_dir);
  }
  long face_bytes = remap_flux_face_buffer_size(nv, nn) * sizeof(double);
  up->num_buffer_faces =
    GKYL_MIN2(num_faces, GKYL_MAX2(1, REMAP_FLUX_MAX_BUFFER_BYTES / face_bytes));
  up->buffer_dev = (double *)gkyl_cu_malloc(up->num_buffer_faces * face_bytes);

  // The tables of doubles in one device allocation, in the order of host_tables.
  const double *host_tables[] = {up->psi,           up->wpsi,          up->conf_trace[0],
                                 up->conf_trace[1], up->conf_trace[2], up->vel_edges,
                                 up->vel_center,    up->vel_dw,        up->vel_rdw2,
                                 up->vel_jacob};
  long table_sizes[] = {nn * na,
                        nn * na,
                        2 * nn * nc,
                        cdim > 1 ? 2 * nn * nc : 0,
                        cdim > 2 ? 2 * nn * nc : 0,
                        nv + 1,
                        nv,
                        nv,
                        nv,
                        nv};
  int num_tables = sizeof(table_sizes) / sizeof(table_sizes[0]);
  long table_offsets[sizeof(table_sizes) / sizeof(table_sizes[0])], num_table_doubles = 0;
  for (int i = 0; i < num_tables; ++i) {
    table_offsets[i] = num_table_doubles;
    num_table_doubles += table_sizes[i];
  }
  up->tables_dev = (double *)gkyl_cu_malloc(num_table_doubles * sizeof(double));
  for (int i = 0; i < num_tables; ++i) {
    if (table_sizes[i] > 0) {
      gkyl_cu_memcpy(
        up->tables_dev + table_offsets[i], host_tables[i], table_sizes[i] * sizeof(double),
        GKYL_CU_MEMCPY_H2D
      );
    }
  }
  up->line_upper_dev = (int *)gkyl_cu_malloc(cdim * up->num_cell_nodes * sizeof(int));
  gkyl_cu_memcpy(
    up->line_upper_dev, up->line_upper, cdim * up->num_cell_nodes * sizeof(int), GKYL_CU_MEMCPY_H2D
  );

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // The device copy holds the device tables and the device array of the terms of the map.
  struct gkyl_dg_pkpm_remap_flux_surf up_dev = *up;
  up_dev.face_map = inp->node_geom->face_map->on_dev;
  up_dev.face = inp->node_geom->face->on_dev;
  up_dev.psi = up->tables_dev + table_offsets[0];
  up_dev.wpsi = up->tables_dev + table_offsets[1];
  for (int d = 0; d < 3; ++d) {
    up_dev.conf_trace[d] = d < cdim ? up->tables_dev + table_offsets[2 + d] : 0;
  }
  up_dev.vel_edges = up->tables_dev + table_offsets[5];
  up_dev.vel_center = up->tables_dev + table_offsets[6];
  up_dev.vel_dw = up->tables_dev + table_offsets[7];
  up_dev.vel_rdw2 = up->tables_dev + table_offsets[8];
  up_dev.vel_jacob = up->tables_dev + table_offsets[9];
  up_dev.line_upper = up->line_upper_dev;

  struct gkyl_dg_pkpm_remap_flux_surf *up_cu =
    (struct gkyl_dg_pkpm_remap_flux_surf *)gkyl_cu_malloc(sizeof(*up_cu));
  gkyl_cu_memcpy(up_cu, &up_dev, sizeof(up_dev), GKYL_CU_MEMCPY_H2D);
  dg_pkpm_remap_flux_surf_set_cu_dev_ptrs<<<1, 1>>>(up_cu);

  up->on_dev = up_cu;
  return up;
}
