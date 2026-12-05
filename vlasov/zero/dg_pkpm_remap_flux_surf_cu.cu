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

// Values the first thread of the block shares with the others.
enum {
  REMAP_FLUX_SHARED_NUM_INTERVALS, // intervals of the supermesh of the node
  REMAP_FLUX_SHARED_MAX_INTERVALS, // most intervals of the supermesh of the node in one cell
  REMAP_FLUX_SHARED_BLEND, // weight of the label-paired flux of the face
  REMAP_FLUX_SHARED_NUM
};

// The intervals of the supermesh in one velocity cell of one side are consecutive.
enum {
  REMAP_FLUX_RUN_FIRST, // first interval in the cell
  REMAP_FLUX_RUN_COUNT, // intervals in the cell
  REMAP_FLUX_RUN_NUM
};

// Workspace of one face: the buffers of one transverse node, shared by the threads of the block.
// A side has a slot per velocity cell (slot = cell + 1) and slot 0 for the labels outside its
// grid, where it has no blocks; thread t owns the velocity cell t, slot t + 1 of both sides.
struct remap_flux_face_buffer {
  double *node_Y; // Blocks in the face frame, [side][slot][mode][block] (slot 0: zero).
  double *flux_pts; // Flux at the points of each interval, [interval][PKPM_RF_NUM_FLUX_PTS].
  double *node_cell; // Cell coordinate of each slot (PKPM_RF_CELL_*), [side][slot].
  double *part; // Sums of each thread, [thread][REMAP_FLUX_PART_NUM].
  double *shared; // Values of the first thread (REMAP_FLUX_SHARED_*).
  int *runs; // Intervals of each velocity cell, [side][cell][REMAP_FLUX_RUN_NUM].
  struct pkpm_remap_flux_node *node; // Frame of the node.
  struct gkyl_supermesh_1d_interval *mesh; // Supermesh of the node.
};

// Doubles a struct takes in the workspace.
#define REMAP_FLUX_NUM_DOUBLES(type) ((long)((sizeof(type) + sizeof(double) - 1) / sizeof(double)))

// Doubles of the workspace of one face.
GKYL_CU_DH static inline long
remap_flux_face_buffer_size(int num_vel_cells)
{
  long nv = num_vel_cells, nslot = nv + 1;
  long num_intervals = gkyl_supermesh_1d_max_intervals(nslot, nslot, 3);
  return 2 * nslot * PKPM_REMAP_FLUX_NUM_COEFF + num_intervals * PKPM_RF_NUM_FLUX_PTS +
         2 * nslot * PKPM_RF_CELL_NUM + nv * REMAP_FLUX_PART_NUM + REMAP_FLUX_SHARED_NUM +
         nv * REMAP_FLUX_NUM_DOUBLES(int[2 * REMAP_FLUX_RUN_NUM]) +
         REMAP_FLUX_NUM_DOUBLES(struct pkpm_remap_flux_node) +
         num_intervals * REMAP_FLUX_NUM_DOUBLES(struct gkyl_supermesh_1d_interval);
}

// The buffers of the workspace of one face, which starts at base.
GKYL_CU_DH static inline struct remap_flux_face_buffer
remap_flux_face_buffer_at(double *base, int num_vel_cells)
{
  long nv = num_vel_cells, nslot = nv + 1;
  long num_intervals = gkyl_supermesh_1d_max_intervals(nslot, nslot, 3);
  struct remap_flux_face_buffer buf;
  buf.node_Y = base;
  buf.flux_pts = buf.node_Y + 2 * nslot * PKPM_REMAP_FLUX_NUM_COEFF;
  buf.node_cell = buf.flux_pts + num_intervals * PKPM_RF_NUM_FLUX_PTS;
  buf.part = buf.node_cell + 2 * nslot * PKPM_RF_CELL_NUM;
  buf.shared = buf.part + nv * REMAP_FLUX_PART_NUM;
  buf.runs = (int *)(buf.shared + REMAP_FLUX_SHARED_NUM);
  double *node = (double *)buf.runs + nv * REMAP_FLUX_NUM_DOUBLES(int[2 * REMAP_FLUX_RUN_NUM]);
  buf.node = (struct pkpm_remap_flux_node *)node;
  buf.mesh =
    (struct gkyl_supermesh_1d_interval *)(node + REMAP_FLUX_NUM_DOUBLES(struct pkpm_remap_flux_node)
    );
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

// One thread block per face of direction dir, with one thread per velocity cell; the first thread
// also does the work of the face that is not per velocity cell (the frame and the supermesh of
// every node, the fluid fluxes, the blend). The owning cell of face linc + face_offset of
// face_range is the upper cell of the face. The operations are those of remap_flux_face of the
// host, with the interval kernel taken apart: the threads share out the intervals of the
// supermesh for their flux, then each projects the flux of the intervals in its own velocity
// cell. The sums over the intervals and the velocity cells are per thread first, then over the
// threads in pairs.
__global__ static void
gkyl_dg_pkpm_remap_flux_surf_face_cu_kernel(
  const struct gkyl_dg_pkpm_remap_flux_surf *up, int dir, long face_offset,
  struct gkyl_range face_range, struct gkyl_range conf_range_ext, struct gkyl_range phase_range,
  struct gkyl_range phase_range_ext, const struct gkyl_array *bvar, const struct gkyl_array *fluid,
  const struct gkyl_array *u, const struct gkyl_array *xi, const struct gkyl_array *theta,
  const struct gkyl_array *fin, struct gkyl_array *conf_flux_surf,
  struct gkyl_array *fluid_flux_surf, struct gkyl_array *rate_surf_f,
  struct gkyl_array *rate_surf_fluid, struct gkyl_array *blend
)
{
  int cdim = up->cdim, nv = up->num_vel_cells, nk = up->num_surf_basis, nslot = nv + 1;
  int nflux = PKPM_DIST_NUM_BLOCKS * nk, na = up->num_trans_modes, nn = up->num_nodes;
  int num_fluid = PKPM_FLUID_NUM_COMP * na, ncoef = PKPM_REMAP_FLUX_NUM_COEFF;
  int cell = threadIdx.x, slot = cell + 1;
  bool is_first = cell == 0;
  struct remap_flux_face_buffer buf =
    remap_flux_face_buffer_at(&up->buffer_dev[blockIdx.x * remap_flux_face_buffer_size(nv)], nv);
  struct pkpm_remap_flux_node *nd = buf.node;

  // The two cells of the face, and the velocity cell of this thread in the column of each.
  int idx[2][GKYL_MAX_DIM];
  gkyl_sub_range_inv_idx(&face_range, face_offset + blockIdx.x, idx[1]);
  gkyl_copy_int_arr(cdim, idx[1], idx[0]);
  idx[0][dir] = idx[0][dir] - 1;
  long cloc[2], ploc[2];
  double jdinv[2];
  for (int s = 0; s < 2; ++s) {
    cloc[s] = gkyl_range_idx(&conf_range_ext, idx[s]);
    jdinv[s] = 1.0 / ((const double *)gkyl_array_cfetch(up->jacob_pos, cloc[s]))[2 * dir];
    idx[s][cdim] = phase_range.lower[cdim] + cell;
    ploc[s] = gkyl_range_idx(&phase_range_ext, idx[s]);
  }
  double rate = 1.5 * (2.0 / up->phase_grid.dx[dir]) * fmax(jdinv[0], jdinv[1]);

  // 1. The modal block traces of this thread's velocity cell on both sides. The remap flux of the
  // cell is summed over the nodes directly in conf_flux_surf, the label-paired flux in label_flux.
  double block_traces[2][REMAP_FLUX_MAX_FLUX], label_flux[REMAP_FLUX_MAX_FLUX];
  double cell_speed[2] = {0.0, 0.0};
  double jvinv = 1.0 / up->vel_jacob[cell];
  up->trace[dir](
    jdinv[0] * jvinv, jdinv[1] * jvinv, (const double *)gkyl_array_cfetch(fin, ploc[0]),
    (const double *)gkyl_array_cfetch(fin, ploc[1]), block_traces[0], block_traces[1]
  );
  double *out = &((double *)gkyl_array_fetch(conf_flux_surf, ploc[1]))[2 * dir * nflux];
  for (int m = 0; m < 2 * nflux; ++m) {
    out[m] = 0.0;
  }
  for (int m = 0; m < nflux; ++m) {
    label_flux[m] = 0.0;
  }

  // 2. The thermal speed of each side on this face, whether every node of the face admits the
  // frame map, and slot 0 of each side: the labels outside its grid, with no blocks and every
  // share of the flux counted as outside (the first thread).
  double xi_face[2][PKPM_MAX_CONF_BASIS];
  const double *bvar_s[2], *fluid_s[2], *u_s[2], *xi_face_s[2], *theta_s[2];
  int admissible = 1;
  double fluid_remap[PKPM_FLUID_NUM_COMP * PKPM_REMAP_FLUX_MAX_TRANS_MODES];
  double fluid_label[PKPM_FLUID_NUM_COMP * PKPM_REMAP_FLUX_MAX_TRANS_MODES];
  double share[PKPM_RF_SHARE_NUM];
  if (is_first) {
    for (int s = 0; s < 2; ++s) {
      bvar_s[s] = (const double *)gkyl_array_cfetch(bvar, cloc[s]);
      fluid_s[s] = (const double *)gkyl_array_cfetch(fluid, cloc[s]);
      u_s[s] = (const double *)gkyl_array_cfetch(u, cloc[s]);
      theta_s[s] = (const double *)gkyl_array_cfetch(theta, cloc[s]);
      xi_face_s[s] = xi_face[s];
      pkpm_remap_flux_xi_face(
        up, dir, s == 0 ? 1.0 : -1.0, fluid_s[s], (const double *)gkyl_array_cfetch(xi, cloc[s]),
        xi_face[s]
      );
      for (int m = 0; m < ncoef; ++m) {
        buf.node_Y[s * nslot * ncoef + m] = 0.0;
      }
      double *node_cell = &buf.node_cell[s * nslot * PKPM_RF_CELL_NUM];
      node_cell[PKPM_RF_CELL_ETA0] = 0.0;
      node_cell[PKPM_RF_CELL_ETA1] = 0.0;
      node_cell[PKPM_RF_CELL_OUT] = 1.0;
    }
    for (int i = 0; i < nn; ++i) {
      admissible =
        pkpm_remap_flux_node_traces(up, dir, i, bvar_s, fluid_s, u_s, xi_face_s, theta_s, nd) &&
        admissible;
    }
    for (int m = 0; m < num_fluid; ++m) {
      fluid_remap[m] = 0.0;
      fluid_label[m] = 0.0;
    }
    for (int m = 0; m < PKPM_RF_SHARE_NUM; ++m) {
      share[m] = 0.0;
    }
  }

  // 3. The remap flux and the label-paired flux of every node.
  double *part = &buf.part[cell * REMAP_FLUX_PART_NUM];
  for (int i = 0; i < nn; ++i) {
    const double *psi = &up->psi[i * na], *wpsi = &up->wpsi[i * na];

    // The frame of the node and the supermesh of the two mapped velocity grids (the first thread).
    if (is_first) {
      pkpm_remap_flux_node_traces(up, dir, i, bvar_s, fluid_s, u_s, xi_face_s, theta_s, nd);
      pkpm_remap_flux_node_frame(nd, admissible);
      int num_intervals = gkyl_supermesh_1d_merge(
        nv + 1, up->vel_edges, nd->side[0].map.r, nd->side[0].map.c_par, nv + 1, up->vel_edges,
        nd->side[1].map.r, nd->side[1].map.c_par, nd->num_kinks, nd->kinks, up->vel_tol, buf.mesh
      );
      buf.shared[REMAP_FLUX_SHARED_NUM_INTERVALS] = num_intervals;
      buf.shared[REMAP_FLUX_SHARED_MAX_INTERVALS] =
        remap_flux_interval_runs(nv, num_intervals, buf.mesh, buf.runs);
    }
    __syncthreads();

    // The blocks of this thread's velocity cell in the frame of each side and in the face frame.
    double node_X[2][PKPM_REMAP_FLUX_NUM_COEFF];
    for (int s = 0; s < 2; ++s) {
      const struct pkpm_remap_flux_side *sd = &nd->side[s];
      double *node_cell = &buf.node_cell[(s * nslot + slot) * PKPM_RF_CELL_NUM];
      up->to_face(psi, sd->fwd, block_traces[s], node_X[s], &buf.node_Y[(s * nslot + slot) * ncoef]);
      // eta = 2 (r wbar + c - w_center)/dw at the face-frame label wbar
      node_cell[PKPM_RF_CELL_ETA0] = (sd->map.c_par - up->vel_center[cell]) * up->vel_rdw2[cell];
      node_cell[PKPM_RF_CELL_ETA1] = sd->map.r * up->vel_rdw2[cell];
      node_cell[PKPM_RF_CELL_OUT] = 0.0;
    }
    __syncthreads();

    // The flux at the points of every interval of the supermesh, with its moments and shares:
    // the threads of the block share out the intervals.
    int num_intervals = buf.shared[REMAP_FLUX_SHARED_NUM_INTERVALS];
    for (int m = 0; m < REMAP_FLUX_PART_NUM; ++m) {
      part[m] = 0.0;
    }
    for (int q = cell; q < num_intervals; q += nv) {
      const struct gkyl_supermesh_1d_interval *iv = &buf.mesh[q];
      long slot_l = iv->k_l + 1, slot_r = nslot + iv->k_r + 1;
      up->interval_flux[dir](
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
    int max_intervals = buf.shared[REMAP_FLUX_SHARED_MAX_INTERVALS];
    double node_P[2][PKPM_REMAP_FLUX_NUM_COEFF];
    for (int s = 0; s < 2; ++s) {
      for (int m = 0; m < ncoef; ++m) {
        node_P[s][m] = 0.0;
      }
    }
    for (int j = 0; j < max_intervals; ++j) {
      for (int s = 0; s < 2; ++s) {
        const int *run = &buf.runs[(s * nv + cell) * REMAP_FLUX_RUN_NUM];
        if (j < run[REMAP_FLUX_RUN_COUNT]) {
          int q = run[REMAP_FLUX_RUN_FIRST] + j;
          pkpm_remap_flux_interval_proj_1v_p2(
            buf.mesh[q].lo, buf.mesh[q].up, &buf.node_cell[(s * nslot + slot) * PKPM_RF_CELL_NUM],
            &buf.flux_pts[q * PKPM_RF_NUM_FLUX_PTS], node_P[s]
          );
        }
      }
    }
    for (int s = 0; s < 2; ++s) {
      up->from_face[dir](wpsi, nd->side[s].bck, node_P[s], &out[s * nflux]);
    }
    double proj[PKPM_REMAP_FLUX_NUM_COEFF];
    up->label[dir](
      nd->fc, up->vel_center[cell], up->vel_dw[cell], node_X[0], node_X[1], proj,
      &part[REMAP_FLUX_PART_MOM_L], &part[REMAP_FLUX_PART_MOM_R], cell_speed
    );
    up->store[dir](wpsi, proj, label_flux);
    __syncthreads();

    // The sums over the velocity cells, in pairs of threads: the first thread ends with them.
    for (int stride = 1; stride < nv; stride *= 2) {
      if (cell % (2 * stride) == 0 && cell + stride < nv) {
        const double *other = &buf.part[(cell + stride) * REMAP_FLUX_PART_NUM];
        for (int m = 0; m < REMAP_FLUX_PART_NUM; ++m) {
          part[m] += other[m];
        }
      }
      __syncthreads();
    }

    // The fluid fluxes of the node (the first thread).
    if (is_first) {
      for (int m = 0; m < PKPM_RF_SHARE_NUM; ++m) {
        share[m] += part[REMAP_FLUX_PART_SHARE + m];
      }
      double node_flux[PKPM_FLUID_NUM_COMP];
      pkpm_harm_fluid_moment_map(
        &part[REMAP_FLUX_PART_MOM], nd->rho_bar, nd->u_bar, nd->xi_bar, nd->b_bar, node_flux
      );
      for (int m = 0; m < PKPM_FLUID_NUM_COMP; ++m) {
        for (int a = 0; a < na; ++a) {
          fluid_remap[m * na + a] += wpsi[a] * node_flux[m];
        }
      }
      for (int s = 0; s < 2; ++s) {
        const struct pkpm_remap_flux_side *sd = &nd->side[s];
        pkpm_harm_fluid_moment_map(
          &part[s == 0 ? REMAP_FLUX_PART_MOM_L : REMAP_FLUX_PART_MOM_R], sd->rho, sd->u, sd->xi,
          sd->b, node_flux
        );
        for (int m = 0; m < PKPM_FLUID_NUM_COMP; ++m) {
          for (int a = 0; a < na; ++a) {
            fluid_label[m * na + a] += wpsi[a] * node_flux[m];
          }
        }
      }
    }
    __syncthreads();
  }

  // 4. The rates of the face, from the largest speeds of every velocity cell and the narrower of
  // the two cells.
  part[0] = cell_speed[1];
  ((double *)gkyl_array_fetch(rate_surf_f, ploc[1]))[dir] = rate * cell_speed[0];
  __syncthreads();

  // 5. The blend: the largest share of the remap flux outside the receiving grid, and 1 on a face
  // that is not admissible (the first thread), and the flux of the face.
  if (is_first) {
    double alpha_fluid = 0.0;
    for (int t = 0; t < nv; ++t) {
      alpha_fluid = fmax(alpha_fluid, buf.part[t * REMAP_FLUX_PART_NUM]);
    }
    ((double *)gkyl_array_fetch(rate_surf_fluid, cloc[1]))[dir] = rate * alpha_fluid;

    double face_blend = admissible ? pkpm_remap_flux_blend(share) : 1.0;
    double remap_weight = 1.0 - face_blend;
    double *fluid_flux = &((double *)gkyl_array_fetch(fluid_flux_surf, cloc[1]))[dir * num_fluid];
    for (int m = 0; m < num_fluid; ++m) {
      fluid_flux[m] = remap_weight * fluid_remap[m] + face_blend * fluid_label[m];
    }
    ((double *)gkyl_array_fetch(blend, cloc[1]))[dir] = face_blend;
    buf.shared[REMAP_FLUX_SHARED_BLEND] = face_blend;
  }
  __syncthreads();

  double face_blend = buf.shared[REMAP_FLUX_SHARED_BLEND];
  double remap_weight = 1.0 - face_blend;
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
      long num_faces = GKYL_MIN2(up->num_buffer_faces, face_range.volume - face_offset);
      gkyl_dg_pkpm_remap_flux_surf_face_cu_kernel<<<num_faces, up->num_vel_cells>>>(
        up->on_dev, dir, face_offset, face_range, *conf_range_ext, *phase_range, *phase_range_ext,
        bvar->on_dev, fluid->on_dev, u->on_dev, xi->on_dev, theta->on_dev, fin->on_dev,
        conf_flux_surf->on_dev, fluid_flux_surf->on_dev, rate_surf_f->on_dev,
        rate_surf_fluid->on_dev, blend->on_dev
      );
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
  long face_bytes = remap_flux_face_buffer_size(nv) * sizeof(double);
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

  // The device copy holds the device tables and the device array of the position map.
  struct gkyl_dg_pkpm_remap_flux_surf up_dev = *up;
  up_dev.jacob_pos = inp->pos_map->jacob_pos->on_dev;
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
