/* -*- c++ -*- */
#pragma once

// Private header, not for direct use in user code

extern "C" {
#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wave_prop.h>
#include <gkyl_wave_prop_priv.h>
#include <gkyl_wv_eqn.h>
}

#include <cassert>

// The device sweep of gkyl_wave_prop, as a template over the functions of an equation. The device
// file of an equation instantiates gkyl_wave_prop_sweep_cu with a struct EQN of static constants:
//
//   num_equations, num_waves  numbers of equations and of waves of the high-order flux (int)
//   waves_qfluct              waves, speeds and fluctuations of a face (wv_fuse_waves_qfluct_t)
//   check_inv                 invariant-domain check of a state (wv_check_inv)
//   rotate_to_local           rotation to the frame of a face (wv_rotate_to_local)
//   rotate_to_global          rotation to the global frame (wv_rotate_to_global)
//   flux                      flux of a state in the frame of a face (wv_flux_t)
//   char_parts                characteristic parts of a vector (wv_char_parts_t)
//
// The compiler knows the functions and the sizes of each instance, so it inlines the calls. The
// host object of the equation holds the instance in wave_prop_sweep_cu_func.
//
// The sweep applies the scheme of the host update (wave_prop.c) and gives the same solution up
// to round-off. A block of threads updates one tile. A tile has tile_pencils lines of cells along
// the sweep, each tile_cells long. The update of a cell reads its two faces and one more face on
// each side for the limiter, so a line has tile_cells + 3 faces. Each thread solves the Riemann
// problem of one face and stores the result in the shared memory of the block. Then each thread
// computes the second-order correction flux of its face from the stored waves, and updates one
// cell. The block solves each of its faces once, and a thread writes no cell but its own.

/**
 * Fetch the geometry of a face. A face beyond a physical boundary takes the geometry of the
 * boundary face.
 *
 * @param wg Geometry on the device.
 * @param dir Direction normal to the face.
 * @param edges Edges of the grid along dir.
 * @param idx Index of the cell above the face. The function restores idx[dir] on return.
 * @return Geometry of the cell that holds the geometry of the face.
 */
__device__ static inline const struct gkyl_wave_cell_geom *
wave_prop_sweep_face_geom(
  const struct gkyl_wave_geom *wg, int dir, struct gkyl_wave_prop_edges edges, int *idx
)
{
  int i = idx[dir];
  idx[dir] = i < edges.phys_lo ? edges.phys_lo : (i - 1 > edges.phys_up ? edges.phys_up + 1 : i);
  const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, idx);
  idx[dir] = i;
  return cg;
}

// Geometry of one face. A thread reads it from the geometry array once and keeps the copy.
struct wave_prop_sweep_face {
  double lenr; // ratio of the face area in physical space to that in computational space
  double norm[GKYL_MAX_CDIM], tau1[GKYL_MAX_CDIM], tau2[GKYL_MAX_CDIM]; // normal and tangents
};

/**
 * Copy the geometry of a face from the cell that holds it.
 *
 * @param cg Geometry of the cell above the face.
 * @param dir Direction normal to the face.
 * @return Geometry of the face.
 */
__device__ static inline struct wave_prop_sweep_face
wave_prop_sweep_face_copy(const struct gkyl_wave_cell_geom *cg, int dir)
{
  struct wave_prop_sweep_face face;
  face.lenr = cg->lenr[dir];
  for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
    face.norm[d] = cg->norm[dir][d];
    face.tau1[d] = cg->tau1[dir][d];
    face.tau2[d] = cg->tau2[dir][d];
  }
  return face;
}

/**
 * Fetch the volume factor of a cell. A cell beyond a physical boundary takes the factor of the
 * edge cell.
 *
 * @param wg Geometry on the device.
 * @param dir Direction of the sweep.
 * @param edges Edges of the grid along dir.
 * @param idx Index of the cell. The function restores idx[dir] on return.
 * @return Volume factor of the cell.
 */
__device__ static inline double
wave_prop_sweep_cell_kappa(
  const struct gkyl_wave_geom *wg, int dir, struct gkyl_wave_prop_edges edges, int *idx
)
{
  int i = idx[dir];
  idx[dir] = i < edges.phys_lo ? edges.phys_lo : (i > edges.phys_up ? edges.phys_up : i);
  double kappa = gkyl_wave_geom_get(wg, idx)->kappa;
  idx[dir] = i;
  return kappa;
}

/**
 * Compute the flux of a state through a face, in the global frame, per unit area of the face in
 * computational coordinates. The host twin is wave_prop_face_flux.
 *
 * @param eqn Equation object on the device.
 * @param face Geometry of the face.
 * @param q State, in the global frame.
 * @param flux On output, flux through the face.
 */
template <typename EQN>
__device__ static inline void
wave_prop_sweep_face_flux(
  const struct gkyl_wv_eqn *eqn, const struct wave_prop_sweep_face &face, const double *q,
  double *flux
)
{
  double qlocal[EQN::num_equations], flocal[EQN::num_equations];
  EQN::rotate_to_local(eqn, face.tau1, face.tau2, face.norm, q, qlocal);
  EQN::flux(eqn, qlocal, flocal);
  for (int m = 0; m < EQN::num_equations; ++m) {
    flocal[m] *= face.lenr;
  }
  EQN::rotate_to_global(eqn, face.tau1, face.tau2, face.norm, flocal, flux);
}

/**
 * Compute the flux of a cell state through the two faces of the cell, upper minus lower. The
 * host twin is wave_prop_cell_geom_flux.
 *
 * @param eqn Equation object on the device.
 * @param face_lo Geometry of the lower face of the cell.
 * @param face_up Geometry of the upper face of the cell.
 * @param q State of the cell, in the global frame.
 * @param geom_flux On output, flux through the upper face minus flux through the lower face.
 */
template <typename EQN>
__device__ static inline void
wave_prop_sweep_cell_geom_flux(
  const struct gkyl_wv_eqn *eqn, const struct wave_prop_sweep_face &face_lo,
  const struct wave_prop_sweep_face &face_up, const double *q, double *geom_flux
)
{
  double flux_lo[EQN::num_equations], flux_up[EQN::num_equations];
  wave_prop_sweep_face_flux<EQN>(eqn, face_lo, q, flux_lo);
  wave_prop_sweep_face_flux<EQN>(eqn, face_up, q, flux_up);
  for (int m = 0; m < EQN::num_equations; ++m) {
    geom_flux[m] = flux_up[m] - flux_lo[m];
  }
}

/**
 * Split the mean of geom_flux of the two cells of a face into its parts in the characteristic
 * fields of the mean state of the two cells. The face state and the mean are over the cells of
 * the face that hold a state. A ghost cell of a wall holds none, and the face takes the cell of
 * its other side for both. The edge cell replaces a cell beyond a physical boundary, and a face
 * beyond the boundary takes the parts of the boundary face. The parts are zero if neither cell
 * holds a state. The host twin is wave_prop_face_geom_parts.
 *
 * @param inp Input of the sweep.
 * @param face Geometry of the face whose parts this face takes.
 * @param idx Index of the cell above the face. The function restores idx[dir] on return.
 * @param geom_flux geom_flux of the cells of the line, with the cell below the face first.
 * @param parts On output, num_equations parts in the global frame, with part p at
 *   parts + p*num_equations.
 * @param speeds On output, speeds of the fields through the face.
 */
template <typename EQN>
__device__ static inline void
wave_prop_sweep_face_geom_parts(
  const struct gkyl_wave_prop_sweep_cu_inp &inp, const struct wave_prop_sweep_face &face, int *idx,
  const double *geom_flux, double *parts, double *speeds
)
{
  const int meqn = EQN::num_equations, dir = inp.dir;
  struct gkyl_wave_prop_edges edges = inp.edges;

  // face whose parts this face takes
  int iface = idx[dir];
  int i = iface < edges.phys_lo ? edges.phys_lo :
                                  (iface - 1 > edges.phys_up ? edges.phys_up + 1 : iface);
  bool is_livel = i - 1 >= edges.wall_lo && i - 1 <= edges.wall_up;
  bool is_liver = i >= edges.wall_lo && i <= edges.wall_up;
  if (!is_livel && !is_liver) {
    for (int m = 0; m < meqn * meqn; ++m) {
      parts[m] = 0.0;
    }
    for (int p = 0; p < meqn; ++p) {
      speeds[p] = 0.0;
    }
    return;
  }

  const double *tau1 = face.tau1, *tau2 = face.tau2, *norm = face.norm;
  // A side without a state takes the cell of the other side.
  int il_s = is_livel ? i - 1 : i, ir_s = is_liver ? i : i - 1;
  idx[dir] = il_s;
  const double *ql =
    (const double *)gkyl_array_cfetch(inp.qin, gkyl_range_idx(&inp.update_range, idx));
  idx[dir] = ir_s;
  const double *qr =
    (const double *)gkyl_array_cfetch(inp.qin, gkyl_range_idx(&inp.update_range, idx));
  idx[dir] = iface;
  int il_g = il_s < edges.phys_lo ? edges.phys_lo : il_s;
  int ir_g = ir_s > edges.phys_up ? edges.phys_up : ir_s;
  const double *gfl = geom_flux + (il_g - (iface - 1)) * meqn;
  const double *gfr = geom_flux + (ir_g - (iface - 1)) * meqn;

  double ql_local[EQN::num_equations], qr_local[EQN::num_equations];
  double vec[EQN::num_equations], vec_local[EQN::num_equations];
  double parts_local[EQN::num_equations * EQN::num_equations];
  EQN::rotate_to_local(inp.eqn, tau1, tau2, norm, ql, ql_local);
  EQN::rotate_to_local(inp.eqn, tau1, tau2, norm, qr, qr_local);
  for (int m = 0; m < meqn; ++m) {
    ql_local[m] = 0.5 * (ql_local[m] + qr_local[m]); // mean state, in the frame of the face
    vec[m] = 0.5 * (gfl[m] + gfr[m]);
  }
  EQN::rotate_to_local(inp.eqn, tau1, tau2, norm, vec, vec_local);
  EQN::char_parts(inp.eqn, ql_local, vec_local, parts_local, speeds);
  for (int p = 0; p < meqn; ++p) {
    EQN::rotate_to_global(inp.eqn, tau1, tau2, norm, &parts_local[p * meqn], &parts[p * meqn]);
    speeds[p] *= face.lenr;
  }
}

/**
 * Compute the limiter factor of one wave of a face from its ratio to the same wave of the upwind
 * face. A zero wave has factor 0.
 *
 * @param limiter Limiter to use.
 * @param meqn Number of equations.
 * @param s Speed of the wave.
 * @param wl Wave of the face below.
 * @param wc Wave of the face.
 * @param wr Wave of the face above.
 * @return Limiter factor of the wave.
 */
__device__ static inline double
wave_prop_sweep_limit_wave(
  enum gkyl_wave_limiter limiter, int meqn, double s, const double *wl, const double *wc,
  const double *wr
)
{
  double wnorm2 = wave_dot_prod(meqn, wc, wc);
  if (!(wnorm2 > 0)) {
    return 0.0;
  }
  double dot = s > 0 ? wave_dot_prod(meqn, wl, wc) : wave_dot_prod(meqn, wc, wr);
  return limiter_function(dot / wnorm2, limiter);
}

/**
 * Update the cells of one tile (see the top of this file).
 *
 * In pass 0 every face takes the flux of inp.ftype. A later pass updates the cells with a face
 * of a flagged cell. Such a face takes the low-order flux without second-order correction. The
 * limiter of the other face of the cell still reads the waves of inp.ftype of its neighbours.
 *
 * Each thread writes three numbers for its cell to inp.cfla: the largest CFL number and the
 * largest speed of the faces of the stencil of the cell, and 1 if the update moved the cell out
 * of the invariant domain (0 otherwise). A later pass keeps the larger of the old and the new
 * CFL number and speed.
 *
 * @param inp Input of the sweep.
 */
template <typename EQN>
__global__ static void
gkyl_wave_prop_sweep_cu_ker(struct gkyl_wave_prop_sweep_cu_inp inp)
{
  extern __shared__ double tile_mem[];
  const int meqn = EQN::num_equations, dir = inp.dir, mwaves = inp.mwaves;
  const int num_cells = inp.tile_cells, num_faces = num_cells + 3, num_pencils = inp.tile_pencils;
  const int lower = inp.update_range.lower[dir], upper = inp.update_range.upper[dir];
  const struct gkyl_wave_prop_edges edges = inp.edges;

  // Line and face of the thread. Threads next to each other read cells next to each other.
  int pencil = inp.is_dir_fastest ? threadIdx.x / num_faces : threadIdx.x % num_pencils;
  int jf = inp.is_dir_fastest ? threadIdx.x % num_faces : threadIdx.x / num_pencils;
  long tile = blockIdx.x % inp.num_tiles;
  long lin_pencil = (blockIdx.x / inp.num_tiles) * num_pencils + pencil;

  // Face jf of a line is the lower face of cell ic. Faces 1 to num_cells are the lower faces of
  // the cells of the tile, and the second-order correction needs faces 1 to num_cells + 1. The
  // last tile of a line can reach beyond the range.
  int ic = lower + tile * num_cells + jf - 1;
  bool has_face = lin_pencil < inp.pencil_range.volume && ic <= upper + 2;
  bool has_flux2 = has_face && jf >= 1 && jf <= num_cells + 1 && ic <= upper + 1;
  bool has_cell = has_flux2 && jf <= num_cells && ic <= upper;

  // Shared memory of the block: one flag, then the data of each face, then geom_flux of each
  // cell. A face has waves, speeds, amdq, apdq, flux2, three numbers (CFL number, largest speed
  // and 1 for the low-order flux), and the geometry parts with their speeds. A line has
  // geom_flux of num_faces + 1 cells, from the cell below face 0.
  int face_size = inp.face_size;
  double *waves = tile_mem + 1 + (pencil * num_faces + jf) * face_size;
  double *speeds = waves + meqn * EQN::num_waves, *amdq = speeds + EQN::num_waves;
  double *apdq = amdq + meqn, *flux2 = apdq + meqn, *nums = flux2 + meqn;
  double *geom_waves = nums + 3, *geom_speeds = geom_waves + meqn * meqn;
  double *geom_flux =
    tile_mem + 1 + num_pencils * num_faces * face_size + (pencil * (num_faces + 1) + jf) * meqn;

  // Cells, geometry and volume factors of the face. A thread without a face takes those of the
  // first cell.
  int idx[GKYL_MAX_DIM];
  long linl = 0, linr = 0;
  const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(inp.geom, inp.update_range.lower);
  double kappal = cg->kappa, kappar = cg->kappa;
  if (has_face) {
    gkyl_range_inv_idx(&inp.pencil_range, lin_pencil, idx);
    idx[dir] = ic - 1;
    linl = gkyl_range_idx(&inp.update_range, idx);
    kappal = wave_prop_sweep_cell_kappa(inp.geom, dir, edges, idx);
    idx[dir] = ic;
    linr = gkyl_range_idx(&inp.update_range, idx);
    kappar = wave_prop_sweep_cell_kappa(inp.geom, dir, edges, idx);
    cg = wave_prop_sweep_face_geom(inp.geom, dir, edges, idx);
  }
  const struct wave_prop_sweep_face face = wave_prop_sweep_face_copy(cg, dir);
  double dtdxl = inp.dtdx / kappal, dtdxr = inp.dtdx / kappar;

  // A later pass leaves the tile as it is unless a face of one of its cells is a face of a
  // flagged cell.
  bool is_low = false;
  if (inp.pass > 0) {
    int *has_low = (int *)tile_mem;
    if (threadIdx.x == 0) {
      has_low[0] = 0;
    }
    __syncthreads();
    if (has_flux2) {
      const double *flagl = (const double *)gkyl_array_cfetch(inp.cell_flags, linl);
      const double *flagr = (const double *)gkyl_array_cfetch(inp.cell_flags, linr);
      is_low = flagl[0] != 0.0 || flagr[0] != 0.0;
      if (is_low) {
        atomicOr(has_low, 1);
      }
    }
    __syncthreads();
    if (!has_low[0]) {
      return;
    }
  }

  // Flux of each cell state through the two faces of the cell. The thread computes it for the
  // cell below its face, and the thread of the last face of a line for the cell above too. A
  // cell beyond a physical boundary has no geometry and holds none. One face of the cell is
  // the face of the thread, and the thread reads the geometry of the other.
  if (inp.has_geom_flux) {
    if (has_face) {
      int num_geom_flux = (jf == num_faces - 1 || ic == upper + 2) ? 2 : 1;
      for (int k = 0; k < num_geom_flux; ++k) {
        int icg = ic - 1 + k;
        if (icg >= lower - inp.num_geom_flux_ghost && icg <= upper + inp.num_geom_flux_ghost &&
            icg >= edges.phys_lo && icg <= edges.phys_up) {
          idx[dir] = icg;
          const double *q =
            (const double *)gkyl_array_cfetch(inp.qin, gkyl_range_idx(&inp.update_range, idx));
          idx[dir] = k == 0 ? ic - 1 : ic + 1;
          const struct wave_prop_sweep_face other =
            wave_prop_sweep_face_copy(gkyl_wave_geom_get(inp.geom, idx), dir);
          wave_prop_sweep_cell_geom_flux<EQN>(
            inp.eqn, k == 0 ? other : face, k == 0 ? face : other, q, geom_flux + k * meqn
          );
        }
      }
      idx[dir] = ic;
    }
    __syncthreads();
  }

  // Riemann problem and geometry parts of the face
  if (has_face) {
    const double *tau1 = face.tau1, *tau2 = face.tau2, *norm = face.norm;
    double lenr = face.lenr;
    const double *ql = (const double *)gkyl_array_cfetch(inp.qin, linl);
    const double *qr = (const double *)gkyl_array_cfetch(inp.qin, linr);
    double phil = ((const double *)gkyl_array_cfetch(inp.phi, linl))[0];
    double phir = ((const double *)gkyl_array_cfetch(inp.phi, linr))[0];

    double speed = EQN::waves_qfluct(
      inp.eqn, inp.ftype, tau1, tau2, norm, lenr, ql, qr, phil, phir, waves, speeds, amdq, apdq
    );
    // Pass 0 takes the CFL number of the flux of inp.ftype. A later pass adds that of the
    // low-order flux.
    nums[0] = inp.pass > 0 ? 0.0 : calc_cfla(mwaves, 0.0, dtdxl, dtdxr, speeds);
    nums[1] = inp.pass > 0 ? 0.0 : speed;
    nums[2] = is_low ? 1.0 : 0.0;
    if (is_low) {
      // The neighbours keep the waves above for their limiter. The low-order flux sets two of
      // the waves, and the others have zero speed.
      double waves_low[EQN::num_equations * EQN::num_waves], speeds_low[EQN::num_waves];
      for (int mw = 2; mw < mwaves; ++mw) {
        speeds_low[mw] = 0.0;
      }
      speed = EQN::waves_qfluct(
        inp.eqn, GKYL_WV_LOW_ORDER_FLUX, tau1, tau2, norm, lenr, ql, qr, phil, phir, waves_low,
        speeds_low, amdq, apdq
      );
      nums[0] = calc_cfla(mwaves, nums[0], dtdxl, dtdxr, speeds_low);
      nums[1] = fmax(nums[1], speed);
    }

    if (inp.has_geom_face_corr) {
      wave_prop_sweep_face_geom_parts<EQN>(inp, face, idx, geom_flux, geom_waves, geom_speeds);
    }
  }
  __syncthreads();

  // Second-order correction flux of the face. The limiter reads the faces below and above. A
  // face of a ghost cell of a wall takes no correction. See wave_prop_geom_face_corr in
  // wave_prop.c for the geometry terms.
  if (has_flux2) {
    double flux2_f[EQN::num_equations];
    for (int m = 0; m < meqn; ++m) {
      flux2_f[m] = 0.0;
    }
    if (!is_low && ic - 1 >= edges.wall_lo && ic <= edges.wall_up) {
      double dtdxk = inp.dtdx / (0.5 * (kappal + kappar));
      for (int mw = 0; mw < mwaves; ++mw) {
        const double *w = &waves[mw * meqn];
        double theta = wave_prop_sweep_limit_wave(
          inp.limiter, meqn, speeds[mw], w - face_size, w, w + face_size
        );
        double sfact = 0.5 * fabs(speeds[mw]) * (1 - fabs(speeds[mw]) * dtdxk);
        for (int m = 0; m < meqn; ++m) {
          flux2_f[m] += sfact * (theta * w[m]);
        }
      }
      if (inp.has_geom_face_corr) {
        double fact = 0.5 * dtdxk;
        for (int p = 0; p < meqn; ++p) {
          const double *w = &geom_waves[p * meqn];
          double theta = wave_prop_sweep_limit_wave(
            inp.limiter, meqn, geom_speeds[p], w - face_size, w, w + face_size
          );
          for (int m = 0; m < meqn; ++m) {
            flux2_f[m] -= fact * geom_speeds[p] * (theta * w[m]);
          }
        }
      }
    }
    for (int m = 0; m < meqn; ++m) {
      flux2[m] = flux2_f[m];
    }
  }
  __syncthreads();

  // Update the cell above the face from its two faces, and check its invariant domain. A cell
  // flagged in an earlier pass keeps its flag.
  const double *nums_up = nums + face_size;
  if (has_cell && (inp.pass == 0 || is_low || nums_up[2] != 0.0)) {
    const double *qin_c = (const double *)gkyl_array_cfetch(inp.qin, linr);
    double *qout_c = (double *)gkyl_array_fetch(inp.qout, linr);
    double q_c[EQN::num_equations];
    for (int m = 0; m < meqn; ++m) {
      q_c[m] = qin_c[m];
    }
    calc_first_order_update(meqn, dtdxr, q_c, amdq + face_size, apdq);
    if (inp.has_geom_flux) {
      const double *geom_flux_c = geom_flux + meqn;
      for (int m = 0; m < meqn; ++m) {
        q_c[m] -= dtdxr * geom_flux_c[m];
      }
    }
    calc_second_order_update(meqn, dtdxr, q_c, flux2, flux2 + face_size);
    for (int m = 0; m < meqn; ++m) {
      qout_c[m] = q_c[m];
    }

    bool is_new_bad = false;
    if (inp.check_inv_domain) {
      bool is_flagged = inp.pass > 0 &&
                        ((const double *)gkyl_array_cfetch(inp.cell_flags, linr))[0] != 0.0;
      is_new_bad = !is_flagged && !EQN::check_inv(inp.eqn, q_c);
    }

    // The faces of the stencil of the cell set its CFL number: its two faces and one more on
    // each side.
    const double *nums_lo = nums - face_size, *nums_up2 = nums + 2 * face_size;
    double cfl = fmax(fmax(nums_lo[0], nums[0]), fmax(nums_up[0], nums_up2[0]));
    double max_speed = fmax(fmax(nums_lo[1], nums[1]), fmax(nums_up[1], nums_up2[1]));
    double *cfla_d = (double *)gkyl_array_fetch(inp.cfla, linr);
    cfla_d[0] = inp.pass > 0 ? fmax(cfla_d[0], cfl) : cfl;
    cfla_d[1] = inp.pass > 0 ? fmax(cfla_d[1], max_speed) : max_speed;
    cfla_d[2] = is_new_bad ? 1.0 : 0.0;
  }
}

/**
 * Launch the sweep kernel of an equation, one block per tile.
 *
 * @param inp Input of the sweep.
 */
template <typename EQN>
static void
gkyl_wave_prop_sweep_cu(const struct gkyl_wave_prop_sweep_cu_inp *inp)
{
  // The kernel lays out the face data with the sizes of EQN.
  assert(
    inp->face_size ==
    wave_prop_sweep_face_size(EQN::num_equations, EQN::num_waves, inp->has_geom_face_corr)
  );
  int num_faces = inp->tile_cells + 3;
  long num_groups = (inp->pencil_range.volume + inp->tile_pencils - 1) / inp->tile_pencils;
  size_t mem_size = sizeof(double) * wave_prop_sweep_tile_size(
                                       EQN::num_equations, inp->face_size, inp->has_geom_flux,
                                       inp->tile_pencils, inp->tile_cells
                                     );
  gkyl_wave_prop_sweep_cu_ker<EQN>
    <<<num_groups * inp->num_tiles, inp->tile_pencils * num_faces, mem_size>>>(*inp);
}
