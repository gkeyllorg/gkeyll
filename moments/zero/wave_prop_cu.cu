/* -*- c++ -*- */

extern "C" {
#include <float.h>
#include <limits.h>
#include <math.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_reduce.h>
#include <gkyl_array_ops.h>
#include <gkyl_null_comm.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wave_prop.h>
#include <gkyl_wave_prop_priv.h>
}

// The device update applies the scheme of the host update (wave_prop.c) to all the cells at once.
// The two give the same solution up to round-off. The arrays store a face at the index of the cell
// above it.

// Edges of the grid along the direction of the sweep, as the host update uses them with the
// geometry terms. The cells below phys_lo or above phys_up lie beyond a physical boundary. The
// cells below wall_lo or above wall_up lie beyond a wall. An edge without a boundary has INT_MIN
// or INT_MAX.
struct wave_prop_edges {
  int phys_lo, phys_up; // lowest and highest cell inside the physical boundaries
  int wall_lo, wall_up; // lowest and highest cell inside the walls
};

/**
 * Fetch the geometry of a face. A face beyond a physical boundary takes the geometry of the
 * boundary face.
 *
 * @param wg Geometry on the device.
 * @param ndim Number of dimensions.
 * @param dir Direction normal to the face.
 * @param edges Edges of the grid along dir.
 * @param idx Index of the cell above the face.
 * @return Geometry of the cell that holds the geometry of the face.
 */
__device__ static inline const struct gkyl_wave_cell_geom *
wave_prop_face_geom(
  const struct gkyl_wave_geom *wg, int ndim, int dir, struct wave_prop_edges edges, const int *idx
)
{
  int idxg[GKYL_MAX_DIM];
  gkyl_copy_int_arr(ndim, idx, idxg);
  int i = idx[dir];
  idxg[dir] = i < edges.phys_lo ? edges.phys_lo : (i - 1 > edges.phys_up ? edges.phys_up + 1 : i);
  return gkyl_wave_geom_get(wg, idxg);
}

/**
 * Fetch the volume factor of a cell. A cell beyond a physical boundary takes the factor of the
 * edge cell.
 *
 * @param wg Geometry on the device.
 * @param ndim Number of dimensions.
 * @param dir Direction of the sweep.
 * @param edges Edges of the grid along dir.
 * @param idx Index of the cell.
 * @return Volume factor of the cell.
 */
__device__ static inline double
wave_prop_cell_kappa(
  const struct gkyl_wave_geom *wg, int ndim, int dir, struct wave_prop_edges edges, const int *idx
)
{
  int idxc[GKYL_MAX_DIM];
  gkyl_copy_int_arr(ndim, idx, idxc);
  int i = idx[dir];
  idxc[dir] = i < edges.phys_lo ? edges.phys_lo : (i > edges.phys_up ? edges.phys_up : i);
  return gkyl_wave_geom_get(wg, idxc)->kappa;
}

/**
 * Compute the waves, speeds and fluctuations of the faces of a range, with the CFL number of
 * each face.
 *
 * @param eqn Equation object on the device.
 * @param ndim Number of dimensions.
 * @param dir Direction of the sweep.
 * @param mwaves Number of waves of a face.
 * @param dtdx Time step over the cell size along dir.
 * @param ftype Flux type (high order or low order).
 * @param update_range Range of the cells to update.
 * @param face_range Range of the faces.
 * @param edges Edges of the grid along dir.
 * @param wg Geometry on the device.
 * @param phi Mask of the embedded geometry.
 * @param qin Input state.
 * @param waves On output, waves of the faces.
 * @param speeds On output, wave speeds of the faces.
 * @param amdq On output, left-going fluctuations of the faces.
 * @param apdq On output, right-going fluctuations of the faces.
 * @param cfla On output, CFL number (component 0) and largest speed of the equation
 *   (component 1) of each face.
 */
__global__ static void
gkyl_wave_prop_waves_qfluct_cu_ker(
  gkyl_wv_eqn *eqn, int ndim, int dir, int mwaves, double dtdx, enum gkyl_wv_flux_type ftype,
  struct gkyl_range update_range, struct gkyl_range face_range, struct wave_prop_edges edges,
  const struct gkyl_wave_geom *wg, const struct gkyl_array *phi, const struct gkyl_array *qin,
  struct gkyl_array *waves, struct gkyl_array *speeds, struct gkyl_array *amdq,
  struct gkyl_array *apdq, struct gkyl_array *cfla
)
{
  int idxl[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < face_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&face_range, tid, idxr);
    gkyl_copy_int_arr(ndim, idxr, idxl);
    idxl[dir] = idxl[dir] - 1;

    long lidx = gkyl_range_idx(&update_range, idxl);
    long ridx = gkyl_range_idx(&update_range, idxr);

    const struct gkyl_wave_cell_geom *cg = wave_prop_face_geom(wg, ndim, dir, edges, idxr);
    double *speeds_d = (double *)gkyl_array_fetch(speeds, ridx);

    const double *phil = (const double *)gkyl_array_cfetch(phi, lidx);
    const double *phir = (const double *)gkyl_array_cfetch(phi, ridx);

    // The low-order flux sets two of the waves. Zero the speeds of the others.
    if (ftype == GKYL_WV_LOW_ORDER_FLUX) {
      for (int mw = 2; mw < mwaves; ++mw) {
        speeds_d[mw] = 0.0;
      }
    }
    double my_max_speed = gkyl_wv_eqn_fused_rotate_waves_qfluct(
      eqn, ftype, cg->tau1[dir], cg->tau2[dir], cg->norm[dir], cg->lenr[dir],
      (const double *)gkyl_array_cfetch(qin, lidx), (const double *)gkyl_array_cfetch(qin, ridx),
      phil[0], phir[0], (double *)gkyl_array_fetch(waves, ridx), speeds_d,
      (double *)gkyl_array_fetch(amdq, ridx), (double *)gkyl_array_fetch(apdq, ridx)
    );

    double *cfla_d = (double *)gkyl_array_fetch(cfla, ridx);
    cfla_d[0] = calc_cfla(
      mwaves, 0.0, dtdx / wave_prop_cell_kappa(wg, ndim, dir, edges, idxl),
      dtdx / wave_prop_cell_kappa(wg, ndim, dir, edges, idxr), speeds_d
    );
    cfla_d[1] = my_max_speed;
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
limit_face_wave(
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
 * Compute the second-order correction flux of the faces of a range from the limited waves. The
 * limiter of a face reads the waves of its neighbours. The faces of the ghost cells of a wall
 * take no correction flux.
 *
 * @param limiter Limiter to use.
 * @param dtdx Time step over the cell size along dir.
 * @param ndim Number of dimensions.
 * @param dir Direction of the sweep.
 * @param meqn Number of equations.
 * @param mwaves Number of waves of a face.
 * @param update_range Range of the cells to update.
 * @param face_range Range of the faces.
 * @param edges Edges of the grid along dir.
 * @param wg Geometry on the device.
 * @param waves Waves of the faces.
 * @param speeds Wave speeds of the faces.
 * @param flux2 On output, second-order correction flux of the faces.
 */
__global__ static void
gkyl_wave_prop_second_order_flux_cu_ker(
  enum gkyl_wave_limiter limiter, double dtdx, int ndim, int dir, int meqn, int mwaves,
  struct gkyl_range update_range, struct gkyl_range face_range, struct wave_prop_edges edges,
  const struct gkyl_wave_geom *wg, const struct gkyl_array *waves, const struct gkyl_array *speeds,
  struct gkyl_array *flux2
)
{
  int idxl[GKYL_MAX_DIM], idxc[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < face_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&face_range, tid, idxc);
    gkyl_copy_int_arr(ndim, idxc, idxl);
    gkyl_copy_int_arr(ndim, idxc, idxr);
    idxl[dir] = idxl[dir] - 1;
    idxr[dir] = idxr[dir] + 1;

    long linl = gkyl_range_idx(&update_range, idxl);
    long linc = gkyl_range_idx(&update_range, idxc);
    long linr = gkyl_range_idx(&update_range, idxr);

    double *flux2_d = (double *)gkyl_array_fetch(flux2, linc);
    for (int m = 0; m < meqn; ++m) {
      flux2_d[m] = 0.0;
    }
    if (idxl[dir] >= edges.wall_lo && idxc[dir] <= edges.wall_up) {
      const double *s = (const double *)gkyl_array_cfetch(speeds, linc);
      const double *wl = (const double *)gkyl_array_cfetch(waves, linl);
      const double *wc = (const double *)gkyl_array_cfetch(waves, linc);
      const double *wr = (const double *)gkyl_array_cfetch(waves, linr);
      // volume factors of the two cells of the face
      double kappal = wave_prop_cell_kappa(wg, ndim, dir, edges, idxl);
      double kappac = wave_prop_cell_kappa(wg, ndim, dir, edges, idxc);
      double dtdxk = dtdx / (0.5 * (kappal + kappac));
      for (int mw = 0; mw < mwaves; ++mw) {
        const double *w = &wc[mw * meqn];
        double theta = limit_face_wave(limiter, meqn, s[mw], &wl[mw * meqn], w, &wr[mw * meqn]);
        double sfact = 0.5 * fabs(s[mw]) * (1 - fabs(s[mw]) * dtdxk);
        for (int m = 0; m < meqn; ++m) {
          flux2_d[m] += sfact * (theta * w[m]);
        }
      }
    }
  }
}

/**
 * Compute the flux of each cell state through the two faces of the cell, upper minus lower. The
 * kernel skips the cells beyond a physical boundary, which have no geometry.
 *
 * @param eqn Equation object on the device.
 * @param ndim Number of dimensions.
 * @param dir Direction of the sweep.
 * @param update_range Range of the cells to update.
 * @param cell_range Range of the cells to compute.
 * @param edges Edges of the grid along dir.
 * @param wg Geometry on the device.
 * @param qin Input state.
 * @param geom_flux On output, flux difference of each cell.
 */
__global__ static void
gkyl_wave_prop_geom_flux_cu_ker(
  gkyl_wv_eqn *eqn, int ndim, int dir, struct gkyl_range update_range, struct gkyl_range cell_range,
  struct wave_prop_edges edges, const struct gkyl_wave_geom *wg, const struct gkyl_array *qin,
  struct gkyl_array *geom_flux
)
{
  int idxc[GKYL_MAX_DIM], idxu[GKYL_MAX_DIM];
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < cell_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&cell_range, tid, idxc);
    if (idxc[dir] < edges.phys_lo || idxc[dir] > edges.phys_up) {
      continue;
    }
    gkyl_copy_int_arr(ndim, idxc, idxu);
    idxu[dir] = idxu[dir] + 1; // cell that owns the upper face

    long linc = gkyl_range_idx(&update_range, idxc);
    wave_prop_cell_geom_flux(
      eqn, dir, gkyl_wave_geom_get(wg, idxc), gkyl_wave_geom_get(wg, idxu),
      (const double *)gkyl_array_cfetch(qin, linc), (double *)gkyl_array_fetch(geom_flux, linc)
    );
  }
}

/**
 * Split the mean of geom_flux of the two cells of each face into its parts in the
 * characteristic fields of the mean state of the two cells. The face state and the mean are over
 * the cells of the face that hold a state. A ghost cell of a wall holds none, and the face takes
 * the cell of its other side for both. The edge cell replaces a cell beyond a physical boundary,
 * and a face beyond the boundary takes the parts of the boundary face. The parts are zero if
 * neither cell holds a state.
 *
 * @param eqn Equation object on the device.
 * @param ndim Number of dimensions.
 * @param dir Direction of the sweep.
 * @param meqn Number of equations.
 * @param update_range Range of the cells to update.
 * @param face_range Range of the faces.
 * @param edges Edges of the grid along dir.
 * @param wg Geometry on the device.
 * @param qin Input state.
 * @param geom_flux Flux difference of each cell.
 * @param geom_waves On output, characteristic parts of each face.
 * @param geom_speeds On output, speeds of the characteristic fields through each face.
 */
__global__ static void
gkyl_wave_prop_geom_parts_cu_ker(
  gkyl_wv_eqn *eqn, int ndim, int dir, int meqn, struct gkyl_range update_range,
  struct gkyl_range face_range, struct wave_prop_edges edges, const struct gkyl_wave_geom *wg,
  const struct gkyl_array *qin, const struct gkyl_array *geom_flux, struct gkyl_array *geom_waves,
  struct gkyl_array *geom_speeds
)
{
  int idxf[GKYL_MAX_DIM], idxl[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < face_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&face_range, tid, idxf);
    long fidx = gkyl_range_idx(&update_range, idxf);
    double *parts = (double *)gkyl_array_fetch(geom_waves, fidx);
    double *speeds = (double *)gkyl_array_fetch(geom_speeds, fidx);

    // face whose parts this face takes
    int iface = idxf[dir];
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
      continue;
    }

    gkyl_copy_int_arr(ndim, idxf, idxl);
    gkyl_copy_int_arr(ndim, idxf, idxr);
    idxr[dir] = i;
    const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, idxr);
    // A side without a state takes the cell of the other side.
    int il_s = is_livel ? i - 1 : i, ir_s = is_liver ? i : i - 1;
    idxl[dir] = il_s;
    idxr[dir] = ir_s;
    long lidx_s = gkyl_range_idx(&update_range, idxl);
    long ridx_s = gkyl_range_idx(&update_range, idxr);
    idxl[dir] = il_s < edges.phys_lo ? edges.phys_lo : il_s;
    idxr[dir] = ir_s > edges.phys_up ? edges.phys_up : ir_s;
    wave_prop_face_geom_parts(
      eqn, dir, cg, (const double *)gkyl_array_cfetch(qin, lidx_s),
      (const double *)gkyl_array_cfetch(qin, ridx_s),
      (const double *)gkyl_array_cfetch(geom_flux, gkyl_range_idx(&update_range, idxl)),
      (const double *)gkyl_array_cfetch(geom_flux, gkyl_range_idx(&update_range, idxr)), parts,
      speeds
    );
  }
}

/**
 * Add the geometry terms to the second-order correction flux of the faces of a range. See
 * wave_prop_geom_face_corr in wave_prop.c for the terms. A face of a ghost cell of a wall takes
 * none.
 *
 * @param limiter Limiter to use.
 * @param dtdx Time step over the cell size along dir.
 * @param ndim Number of dimensions.
 * @param dir Direction of the sweep.
 * @param meqn Number of equations.
 * @param update_range Range of the cells to update.
 * @param face_range Range of the faces.
 * @param edges Edges of the grid along dir.
 * @param wg Geometry on the device.
 * @param geom_waves Characteristic parts of each face.
 * @param geom_speeds Speeds of the characteristic fields through each face.
 * @param flux2 Second-order correction flux of the faces. On output, it includes the geometry
 *   terms.
 */
__global__ static void
gkyl_wave_prop_geom_face_corr_cu_ker(
  enum gkyl_wave_limiter limiter, double dtdx, int ndim, int dir, int meqn,
  struct gkyl_range update_range, struct gkyl_range face_range, struct wave_prop_edges edges,
  const struct gkyl_wave_geom *wg, const struct gkyl_array *geom_waves,
  const struct gkyl_array *geom_speeds, struct gkyl_array *flux2
)
{
  int idxl[GKYL_MAX_DIM], idxc[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < face_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&face_range, tid, idxc);
    gkyl_copy_int_arr(ndim, idxc, idxl);
    gkyl_copy_int_arr(ndim, idxc, idxr);
    idxl[dir] = idxl[dir] - 1;
    idxr[dir] = idxr[dir] + 1;

    bool is_livel = idxl[dir] >= edges.wall_lo && idxl[dir] <= edges.wall_up;
    bool is_livec = idxc[dir] >= edges.wall_lo && idxc[dir] <= edges.wall_up;
    if (is_livel && is_livec) {
      long linl = gkyl_range_idx(&update_range, idxl);
      long linc = gkyl_range_idx(&update_range, idxc);
      long linr = gkyl_range_idx(&update_range, idxr);
      const double *s = (const double *)gkyl_array_cfetch(geom_speeds, linc);
      const double *wl = (const double *)gkyl_array_cfetch(geom_waves, linl);
      const double *wc = (const double *)gkyl_array_cfetch(geom_waves, linc);
      const double *wr = (const double *)gkyl_array_cfetch(geom_waves, linr);
      double kappal = wave_prop_cell_kappa(wg, ndim, dir, edges, idxl);
      double kappac = wave_prop_cell_kappa(wg, ndim, dir, edges, idxc);
      double fact = 0.5 * dtdx / (0.5 * (kappal + kappac));
      double *flux2_d = (double *)gkyl_array_fetch(flux2, linc);
      for (int p = 0; p < meqn; ++p) {
        const double *w = &wc[p * meqn];
        double theta = limit_face_wave(limiter, meqn, s[p], &wl[p * meqn], w, &wr[p * meqn]);
        for (int m = 0; m < meqn; ++m) {
          flux2_d[m] -= fact * s[p] * (theta * w[m]);
        }
      }
    }
  }
}

/**
 * Update the cells of a range from the fluctuations and the second-order correction fluxes of
 * their faces.
 *
 * @param dtdx Time step over the cell size along dir.
 * @param ndim Number of dimensions.
 * @param dir Direction of the sweep.
 * @param meqn Number of equations.
 * @param has_geom_flux If true, the update includes geom_flux.
 * @param update_range Range of the cells to update.
 * @param wg Geometry on the device.
 * @param qin Input state.
 * @param amdq Left-going fluctuations of the faces.
 * @param apdq Right-going fluctuations of the faces.
 * @param flux2 Second-order correction flux of the faces.
 * @param geom_flux Flux difference of each cell.
 * @param qout On output, updated state.
 */
__global__ static void
gkyl_wave_prop_update_state_cu_ker(
  double dtdx, int ndim, int dir, int meqn, bool has_geom_flux, struct gkyl_range update_range,
  const struct gkyl_wave_geom *wg, const struct gkyl_array *qin, const struct gkyl_array *amdq,
  const struct gkyl_array *apdq, const struct gkyl_array *flux2, const struct gkyl_array *geom_flux,
  struct gkyl_array *qout
)
{
  int idxc[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < update_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&update_range, tid, idxc);
    gkyl_copy_int_arr(ndim, idxc, idxr);
    idxr[dir] = idxr[dir] + 1;

    long linc = gkyl_range_idx(&update_range, idxc);
    long linr = gkyl_range_idx(&update_range, idxr);
    // The index of a cell holds the data of its lower face. The index of the cell above holds
    // the data of its upper face.
    double dtdxk = dtdx / gkyl_wave_geom_get(wg, idxc)->kappa;
    const double *qin_c = (const double *)gkyl_array_cfetch(qin, linc);
    double *qout_c = (double *)gkyl_array_fetch(qout, linc);
    for (int m = 0; m < meqn; ++m) {
      qout_c[m] = qin_c[m];
    }
    calc_first_order_update(
      meqn, dtdxk, qout_c, (const double *)gkyl_array_cfetch(amdq, linr),
      (const double *)gkyl_array_cfetch(apdq, linc)
    );
    if (has_geom_flux) {
      const double *geom_flux_c = (const double *)gkyl_array_cfetch(geom_flux, linc);
      for (int m = 0; m < meqn; ++m) {
        qout_c[m] -= dtdxk * geom_flux_c[m];
      }
    }
    calc_second_order_update(
      meqn, dtdxk, qout_c, (const double *)gkyl_array_cfetch(flux2, linc),
      (const double *)gkyl_array_cfetch(flux2, linr)
    );
  }
}

/**
 * Flag the cells of a range that left the invariant domain in this pass.
 *
 * @param eqn Equation object on the device.
 * @param pass Pass number, from 0.
 * @param update_range Range of the cells to update.
 * @param qout Updated state.
 * @param cell_flags Flags of the cells. On output, the cells flagged in this pass hold pass + 1.
 * @param new_flags On output, 1 in the cells flagged in this pass and 0 in the others.
 */
__global__ static void
gkyl_wave_prop_flag_cells_cu_ker(
  gkyl_wv_eqn *eqn, int pass, struct gkyl_range update_range, const struct gkyl_array *qout,
  struct gkyl_array *cell_flags, struct gkyl_array *new_flags
)
{
  int idxc[GKYL_MAX_DIM];
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < update_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&update_range, tid, idxc);
    long linc = gkyl_range_idx(&update_range, idxc);
    double *flag = (double *)gkyl_array_fetch(cell_flags, linc);
    double *new_flag = (double *)gkyl_array_fetch(new_flags, linc);
    new_flag[0] = 0.0;
    if (flag[0] == 0.0 &&
        !gkyl_wv_eqn_check_inv(eqn, (const double *)gkyl_array_cfetch(qout, linc))) {
      flag[0] = pass + 1;
      new_flag[0] = 1.0;
    }
  }
}

/**
 * Give the faces of the cells flagged in this pass the low-order flux without second-order
 * correction. The CFL number of such a face is the larger of those of its two fluxes.
 *
 * @param eqn Equation object on the device.
 * @param ndim Number of dimensions.
 * @param dir Direction of the sweep.
 * @param meqn Number of equations.
 * @param mwaves Number of waves of a face.
 * @param pass Pass number, from 0.
 * @param dtdx Time step over the cell size along dir.
 * @param update_range Range of the cells to update.
 * @param face_range Range of the faces.
 * @param edges Edges of the grid along dir.
 * @param wg Geometry on the device.
 * @param phi Mask of the embedded geometry.
 * @param qin Input state.
 * @param cell_flags Flags of the cells.
 * @param waves Waves of the faces, updated on the faces of the flagged cells.
 * @param speeds Wave speeds of the faces, updated on the same faces.
 * @param amdq Left-going fluctuations of the faces, updated on the same faces.
 * @param apdq Right-going fluctuations of the faces, updated on the same faces.
 * @param flux2 Second-order correction flux of the faces, zeroed on the same faces.
 * @param cfla CFL number and largest speed of each face, updated on the same faces.
 */
__global__ static void
gkyl_wave_prop_low_order_faces_cu_ker(
  gkyl_wv_eqn *eqn, int ndim, int dir, int meqn, int mwaves, int pass, double dtdx,
  struct gkyl_range update_range, struct gkyl_range face_range, struct wave_prop_edges edges,
  const struct gkyl_wave_geom *wg, const struct gkyl_array *phi, const struct gkyl_array *qin,
  const struct gkyl_array *cell_flags, struct gkyl_array *waves, struct gkyl_array *speeds,
  struct gkyl_array *amdq, struct gkyl_array *apdq, struct gkyl_array *flux2,
  struct gkyl_array *cfla
)
{
  int idxl[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < face_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&face_range, tid, idxr);
    gkyl_copy_int_arr(ndim, idxr, idxl);
    idxl[dir] = idxl[dir] - 1;

    long lidx = gkyl_range_idx(&update_range, idxl);
    long ridx = gkyl_range_idx(&update_range, idxr);
    const double *flagl = (const double *)gkyl_array_cfetch(cell_flags, lidx);
    const double *flagr = (const double *)gkyl_array_cfetch(cell_flags, ridx);
    if (flagl[0] == pass + 1 || flagr[0] == pass + 1) {
      const struct gkyl_wave_cell_geom *cg = wave_prop_face_geom(wg, ndim, dir, edges, idxr);
      const double *phil = (const double *)gkyl_array_cfetch(phi, lidx);
      const double *phir = (const double *)gkyl_array_cfetch(phi, ridx);
      double *speeds_d = (double *)gkyl_array_fetch(speeds, ridx);
      for (int mw = 2; mw < mwaves; ++mw) {
        speeds_d[mw] = 0.0;
      }
      double my_max_speed = gkyl_wv_eqn_fused_rotate_waves_qfluct(
        eqn, GKYL_WV_LOW_ORDER_FLUX, cg->tau1[dir], cg->tau2[dir], cg->norm[dir], cg->lenr[dir],
        (const double *)gkyl_array_cfetch(qin, lidx), (const double *)gkyl_array_cfetch(qin, ridx),
        phil[0], phir[0], (double *)gkyl_array_fetch(waves, ridx), speeds_d,
        (double *)gkyl_array_fetch(amdq, ridx), (double *)gkyl_array_fetch(apdq, ridx)
      );

      double *flux2_d = (double *)gkyl_array_fetch(flux2, ridx);
      for (int m = 0; m < meqn; ++m) {
        flux2_d[m] = 0.0;
      }

      double *cfla_d = (double *)gkyl_array_fetch(cfla, ridx);
      cfla_d[0] = calc_cfla(
        mwaves, cfla_d[0], dtdx / wave_prop_cell_kappa(wg, ndim, dir, edges, idxl),
        dtdx / wave_prop_cell_kappa(wg, ndim, dir, edges, idxr), speeds_d
      );
      cfla_d[1] = fmax(cfla_d[1], my_max_speed);
    }
  }
}

/**
 * Update the cells of a range in one kernel, on a grid with the same geometry in every cell.
 * A thread reads the five cell states of the stencil of its cell, solves the Riemann problems
 * of the four faces the update depends on, and writes its cell. The kernel stores no face array.
 *
 * The update equals that of the kernels that store the waves of the faces. In pass 0 every face
 * takes the flux of ftype. A later pass updates the cells with a face of a flagged cell. Such a
 * face takes the low-order flux without second-order correction. The limiter of the other face
 * of the cell still reads the waves of ftype of its neighbours.
 *
 * @param eqn Equation object on the device.
 * @param limiter Limiter to use.
 * @param ftype Flux type of the faces without a flagged cell.
 * @param dir Direction of the sweep.
 * @param meqn Number of equations.
 * @param mwaves Number of waves of a face.
 * @param pass Pass number, from 0.
 * @param dtdx Time step over the cell size along dir.
 * @param update_range Range of the cells to update.
 * @param wg Geometry on the device.
 * @param phi Mask of the embedded geometry.
 * @param qin Input state.
 * @param cell_flags Flags of the cells. Pass 0 does not read them.
 * @param qout On output, updated state.
 * @param cfla CFL number (component 0) and largest speed of the equation (component 1) of the
 *   faces of each cell. Pass 0 sets them, and a later pass adds the low-order flux of the
 *   faces of the flagged cells.
 */
__global__ static void
gkyl_wave_prop_fused_cell_cu_ker(
  gkyl_wv_eqn *eqn, enum gkyl_wave_limiter limiter, enum gkyl_wv_flux_type ftype, int dir, int meqn,
  int mwaves, int pass, double dtdx, struct gkyl_range update_range,
  const struct gkyl_wave_geom *wg, const struct gkyl_array *phi, const struct gkyl_array *qin,
  const struct gkyl_array *cell_flags, struct gkyl_array *qout, struct gkyl_array *cfla
)
{
  // Every cell has the geometry of the first.
  const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, update_range.lower);
  const double *tau1 = cg->tau1[dir], *tau2 = cg->tau2[dir], *norm = cg->norm[dir];
  double lenr = cg->lenr[dir];
  double dtdxk = dtdx / cg->kappa;

  int idx[GKYL_MAX_DIM];
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < update_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&update_range, tid, idx);
    // Cells ic-2 to ic+2 are cells 0 to 4 of the stencil. Face k of the stencil lies between
    // cells k and k+1, so faces 1 and 2 are the faces of the cell.
    int ic = idx[dir];
    long lin[5];
    for (int k = 0; k < 5; ++k) {
      idx[dir] = ic - 2 + k;
      lin[k] = gkyl_range_idx(&update_range, idx);
    }

    bool is_low[4] = {false, false, false, false};
    if (pass > 0) {
      bool is_flagged[3];
      for (int k = 0; k < 3; ++k) {
        const double *flag = (const double *)gkyl_array_cfetch(cell_flags, lin[k + 1]);
        is_flagged[k] = flag[0] != 0.0;
      }
      is_low[1] = is_flagged[0] || is_flagged[1];
      is_low[2] = is_flagged[1] || is_flagged[2];
      if (!is_low[1] && !is_low[2]) {
        continue;
      }
    }

    const double *q[5];
    double mask[5];
    for (int k = 0; k < 5; ++k) {
      q[k] = (const double *)gkyl_array_cfetch(qin, lin[k]);
      mask[k] = ((const double *)gkyl_array_cfetch(phi, lin[k]))[0];
    }

    double *cfla_d = (double *)gkyl_array_fetch(cfla, lin[2]);
    double cfl = pass > 0 ? cfla_d[0] : 0.0, max_speed = pass > 0 ? cfla_d[1] : 0.0;

    double waves[4][GKYL_WAVE_PROP_FUSED_MAX_EQN * GKYL_WAVE_PROP_FUSED_MAX_WAVES];
    double speeds[4][GKYL_WAVE_PROP_FUSED_MAX_WAVES];
    double amdq[4][GKYL_WAVE_PROP_FUSED_MAX_EQN], apdq[4][GKYL_WAVE_PROP_FUSED_MAX_EQN];

    // A face needs the waves of ftype if it or a neighbour among the faces of the cell takes
    // the second-order correction.
    bool has_waves[4] = {!is_low[1], !is_low[1] || !is_low[2], !is_low[1] || !is_low[2], !is_low[2]};
    for (int k = 0; k < 4; ++k) {
      if (has_waves[k]) {
        double speed = gkyl_wv_eqn_fused_rotate_waves_qfluct(
          eqn, ftype, tau1, tau2, norm, lenr, q[k], q[k + 1], mask[k], mask[k + 1], waves[k],
          speeds[k], amdq[k], apdq[k]
        );
        cfl = calc_cfla(mwaves, cfl, dtdxk, dtdxk, speeds[k]);
        max_speed = fmax(max_speed, speed);
      }
    }

    // second-order correction flux of the two faces of the cell
    double flux2[2][GKYL_WAVE_PROP_FUSED_MAX_EQN];
    for (int k = 1; k < 3; ++k) {
      double *flux2_k = flux2[k - 1];
      for (int m = 0; m < meqn; ++m) {
        flux2_k[m] = 0.0;
      }
      if (is_low[k]) {
        // The low-order flux sets two of the waves. The others have zero speed.
        double waves_low[GKYL_WAVE_PROP_FUSED_MAX_EQN * GKYL_WAVE_PROP_FUSED_MAX_WAVES];
        double speeds_low[GKYL_WAVE_PROP_FUSED_MAX_WAVES];
        for (int mw = 2; mw < mwaves; ++mw) {
          speeds_low[mw] = 0.0;
        }
        double speed = gkyl_wv_eqn_fused_rotate_waves_qfluct(
          eqn, GKYL_WV_LOW_ORDER_FLUX, tau1, tau2, norm, lenr, q[k], q[k + 1], mask[k], mask[k + 1],
          waves_low, speeds_low, amdq[k], apdq[k]
        );
        cfl = calc_cfla(mwaves, cfl, dtdxk, dtdxk, speeds_low);
        max_speed = fmax(max_speed, speed);
      } else {
        for (int mw = 0; mw < mwaves; ++mw) {
          const double *w = &waves[k][mw * meqn];
          double sp = speeds[k][mw];
          double theta = limit_face_wave(
            limiter, meqn, sp, &waves[k - 1][mw * meqn], w, &waves[k + 1][mw * meqn]
          );
          double sfact = 0.5 * fabs(sp) * (1 - fabs(sp) * dtdxk);
          for (int m = 0; m < meqn; ++m) {
            flux2_k[m] += sfact * (theta * w[m]);
          }
        }
      }
    }

    double *qout_c = (double *)gkyl_array_fetch(qout, lin[2]);
    for (int m = 0; m < meqn; ++m) {
      qout_c[m] = q[2][m];
    }
    calc_first_order_update(meqn, dtdxk, qout_c, amdq[2], apdq[1]);
    calc_second_order_update(meqn, dtdxk, qout_c, flux2[0], flux2[1]);

    cfla_d[0] = cfl;
    cfla_d[1] = max_speed;
  }
}

/**
 * Reduce the CFL number and the largest speed of the faces of a range over all the ranks.
 *
 * @param wv Updater object.
 * @param face_range Range of the faces, a sub-range of the arrays.
 * @param red On output, largest CFL number and largest speed.
 */
static void
wave_prop_reduce_cfla(const gkyl_wave_prop *wv, const struct gkyl_range *face_range, double *red)
{
  double red_local[2];
  gkyl_array_reduce_range(wv->cfla_ptr, wv->cfla, GKYL_MAX, face_range);
  gkyl_cu_memcpy(red_local, wv->cfla_ptr, 2 * sizeof(double), GKYL_CU_MEMCPY_D2H);
  gkyl_comm_allreduce_host(wv->comm, GKYL_DOUBLE, GKYL_MAX, 2, red_local, red);
}

/**
 * Advance one direction with the fused cell update (see gkyl_wave_prop_fused_cell_cu_ker).
 *
 * @param wv Updater object.
 * @param dt Time step.
 * @param update_range Range of the cells to update.
 * @param phi Mask of the embedded geometry.
 * @param qin Input state.
 * @param qout On output, updated state. It holds qin if the update fails.
 * @return Status of the update, with the suggested time step.
 */
static struct gkyl_wave_prop_status
wave_prop_advance_fused_cu(
  gkyl_wave_prop *wv, double dt, const struct gkyl_range *update_range,
  const struct gkyl_array *phi, const struct gkyl_array *qin, struct gkyl_array *qout
)
{
  int meqn = wv->equation->num_equations;
  // The Lax flux has two waves.
  int mwaves = wv->force_low_order_flux ? 2 : wv->equation->num_waves;
  double cfl = wv->cfl, cflm = 1.1 * cfl;
  int dir = wv->update_dirs[0];
  double dtdx = dt / wv->grid.dx[dir];
  enum gkyl_wv_flux_type ftype = wv->force_low_order_flux ? GKYL_WV_LOW_ORDER_FLUX :
                                                            GKYL_WV_HIGH_ORDER_FLUX;

  long num_bad_cells = 0;
  double red[2] = {0.0, 0.0}; // largest CFL number, largest speed
  bool is_cfl_violated = false;
  // A pass that flags cells on any rank leads to another pass, in which the cells with a face of
  // a flagged cell take the low-order flux on that face. A cell is flagged at most once, which
  // bounds the number of passes.
  for (int pass = 0;; ++pass) {
    gkyl_wave_prop_fused_cell_cu_ker<<<update_range->nblocks, update_range->nthreads>>>(
      wv->equation->on_dev, wv->limiter, ftype, dir, meqn, mwaves, pass, dtdx, *update_range,
      wv->geom->on_dev, phi->on_dev, qin->on_dev, wv->cell_flags->on_dev, qout->on_dev,
      wv->cfla->on_dev
    );
    // If the CFL number exceeds the limit, the caller repeats the step with a smaller time step.
    wave_prop_reduce_cfla(wv, update_range, red);
    is_cfl_violated = red[0] > cflm;
    if (is_cfl_violated || !wv->check_inv_domain) {
      break;
    }

    if (pass == 0) {
      gkyl_array_clear(wv->cell_flags, 0.0);
    }
    gkyl_wave_prop_flag_cells_cu_ker<<<update_range->nblocks, update_range->nthreads>>>(
      wv->equation->on_dev, pass, *update_range, qout->on_dev, wv->cell_flags->on_dev,
      wv->new_flags->on_dev
    );
    double num_new_flags = 0.0, num_new_flags_global = 0.0;
    gkyl_array_reduce_range(wv->new_flags_ptr, wv->new_flags, GKYL_SUM, update_range);
    gkyl_cu_memcpy(&num_new_flags, wv->new_flags_ptr, sizeof(double), GKYL_CU_MEMCPY_D2H);
    gkyl_comm_allreduce_host(
      wv->comm, GKYL_DOUBLE, GKYL_MAX, 1, &num_new_flags, &num_new_flags_global
    );
    num_bad_cells += (long)num_new_flags;
    if (!(num_new_flags_global > 0.0)) {
      break;
    }

    // Send the flags to the ranks and the periodic edges that share faces with the flagged cells.
    if (wv->is_flag_synced) {
      gkyl_comm_array_sync(wv->comm, &wv->update_range, &wv->update_range_ext, wv->cell_flags);
      if (wv->is_flag_periodic[dir]) {
        int per_dirs[1] = {dir};
        gkyl_comm_array_per_sync(
          wv->comm, &wv->update_range, &wv->update_range_ext, 1, per_dirs, wv->cell_flags
        );
      }
    }
  }
  if (is_cfl_violated) {
    gkyl_array_set(qout, 1.0, qin);
  }

  wv->n_bad_cells += num_bad_cells;
  wv->n_bad_advance_calls += num_bad_cells > 0 ? 1 : 0;
  wv->n_max_bad_cells = wv->n_max_bad_cells > num_bad_cells ? wv->n_max_bad_cells : num_bad_cells;

  double dt_suggested = dt * cfl / fmax(red[0], DBL_MIN);
  return (struct gkyl_wave_prop_status){
    .success = !is_cfl_violated,
    .dt_suggested = is_cfl_violated ? dt_suggested : fmax(dt_suggested, dt),
    .max_speed = red[1],
  };
}

// advance method
struct gkyl_wave_prop_status
gkyl_wave_prop_advance_cu(
  gkyl_wave_prop *wv, double tm, double dt, const struct gkyl_range *update_range,
  const struct gkyl_array *phi, const struct gkyl_array *qin, struct gkyl_array *qout
)
{
  wv->n_calls += 1;

  // Copy previous time step solution
  gkyl_array_set(qout, 1.0, qin);
  if (wv->num_up_dirs == 0) {
    return (struct gkyl_wave_prop_status){.success = 1, .dt_suggested = DBL_MAX, .max_speed = 0.0};
  }
  if (wv->is_cell_update_fused) {
    return wave_prop_advance_fused_cu(wv, dt, update_range, phi, qin, qout);
  }

  int ndim = update_range->ndim;
  int meqn = wv->equation->num_equations;
  // The Lax flux has two waves.
  int mwaves = wv->force_low_order_flux ? 2 : wv->equation->num_waves;
  double cfl = wv->cfl, cflm = 1.1 * cfl;

  // A device updater has one direction.
  int dir = wv->update_dirs[0];
  double dtdx = dt / wv->grid.dx[dir];

  // Faces that need waves: those of the cells to update and one more on each side for the
  // limiter.
  struct gkyl_range wave_range;
  int extend_lo[GKYL_MAX_DIM] = {0}, extend_up[GKYL_MAX_DIM] = {0};
  extend_lo[dir] = 1;
  extend_up[dir] = 2;
  gkyl_range_extend(&wave_range, update_range, extend_lo, extend_up);
  // Faces of the cells to update, which take a second-order correction flux.
  struct gkyl_range face_range;
  extend_lo[dir] = 0;
  extend_up[dir] = 1;
  gkyl_range_extend(&face_range, update_range, extend_lo, extend_up);
  // Cells that hold geom_flux.
  struct gkyl_range geom_flux_range;
  extend_lo[dir] = wv->num_geom_flux_ghost;
  extend_up[dir] = wv->num_geom_flux_ghost;
  gkyl_range_extend(&geom_flux_range, update_range, extend_lo, extend_up);
  // The reductions need wave_range as a sub-range of the arrays.
  struct gkyl_range wave_sub_range;
  gkyl_sub_range_init(&wave_sub_range, &wv->update_range_ext, wave_range.lower, wave_range.upper);

  int nthreads = GKYL_DEFAULT_NUM_THREADS;
  int nblocks_wave = wave_range.volume / nthreads + 1;
  int nblocks_face = face_range.volume / nthreads + 1;
  int nblocks_geom = geom_flux_range.volume / nthreads + 1;

  enum gkyl_wv_flux_type ftype = wv->force_low_order_flux ? GKYL_WV_LOW_ORDER_FLUX :
                                                            GKYL_WV_HIGH_ORDER_FLUX;

  struct wave_prop_edges edges = {
    .phys_lo = wv->is_physical_edge[dir][0] ? 1 : INT_MIN,
    .phys_up = wv->is_physical_edge[dir][1] ? wv->grid.cells[dir] : INT_MAX,
    .wall_lo = wv->is_wall_edge[dir][0] ? 1 : INT_MIN,
    .wall_up = wv->is_wall_edge[dir][1] ? wv->grid.cells[dir] : INT_MAX,
  };

  gkyl_array_clear(wv->cfla, 0.0);
  gkyl_wave_prop_waves_qfluct_cu_ker<<<nblocks_wave, nthreads>>>(
    wv->equation->on_dev, ndim, dir, mwaves, dtdx, ftype, *update_range, wave_range, edges,
    wv->geom->on_dev, phi->on_dev, qin->on_dev, wv->waves->on_dev, wv->speeds->on_dev,
    wv->amdq->on_dev, wv->apdq->on_dev, wv->cfla->on_dev
  );

  // The limiter of a face reads the waves of its neighbours, so a second kernel computes the
  // second-order correction flux after the waves of all the faces.
  gkyl_wave_prop_second_order_flux_cu_ker<<<nblocks_face, nthreads>>>(
    wv->limiter, dtdx, ndim, dir, meqn, mwaves, *update_range, face_range, edges, wv->geom->on_dev,
    wv->waves->on_dev, wv->speeds->on_dev, wv->flux2->on_dev
  );

  // Compute the flux of each cell state through the two faces of the cell, then the geometry
  // terms of the second-order correction.
  if (wv->has_geom_flux) {
    gkyl_wave_prop_geom_flux_cu_ker<<<nblocks_geom, nthreads>>>(
      wv->equation->on_dev, ndim, dir, *update_range, geom_flux_range, edges, wv->geom->on_dev,
      qin->on_dev, wv->geom_flux->on_dev
    );
  }
  if (wv->has_geom_face_corr) {
    gkyl_wave_prop_geom_parts_cu_ker<<<nblocks_wave, nthreads>>>(
      wv->equation->on_dev, ndim, dir, meqn, *update_range, wave_range, edges, wv->geom->on_dev,
      qin->on_dev, wv->geom_flux->on_dev, wv->geom_waves->on_dev, wv->geom_speeds->on_dev
    );
    gkyl_wave_prop_geom_face_corr_cu_ker<<<nblocks_face, nthreads>>>(
      wv->limiter, dtdx, ndim, dir, meqn, *update_range, face_range, edges, wv->geom->on_dev,
      wv->geom_waves->on_dev, wv->geom_speeds->on_dev, wv->flux2->on_dev
    );
  }

  // Reduce the CFL number over the faces of wave_range, as on the host. If it exceeds the limit,
  // we skip the update and the caller repeats the step with a smaller time step.
  double red[2] = {0.0, 0.0}; // largest CFL number, largest speed
  wave_prop_reduce_cfla(wv, &wave_sub_range, red);
  bool is_cfl_violated = red[0] > cflm;

  long num_bad_cells = 0;
  if (!is_cfl_violated) {
    gkyl_wave_prop_update_state_cu_ker<<<update_range->nblocks, update_range->nthreads>>>(
      dtdx, ndim, dir, meqn, wv->has_geom_flux, *update_range, wv->geom->on_dev, qin->on_dev,
      wv->amdq->on_dev, wv->apdq->on_dev, wv->flux2->on_dev, wv->geom_flux->on_dev, qout->on_dev
    );
  }

  // If a pass flags cells on any rank, their faces take the low-order flux without second-order
  // correction and we update the cells again. The new fluxes can move a neighbour of a flagged
  // cell out of the invariant domain, so the passes repeat until one flags no cell. A cell is
  // flagged at most once, which bounds the number of passes.
  if (wv->check_inv_domain && !is_cfl_violated) {
    gkyl_array_clear(wv->cell_flags, 0.0);
    for (int pass = 0;; ++pass) {
      gkyl_wave_prop_flag_cells_cu_ker<<<update_range->nblocks, update_range->nthreads>>>(
        wv->equation->on_dev, pass, *update_range, qout->on_dev, wv->cell_flags->on_dev,
        wv->new_flags->on_dev
      );
      double num_new_flags = 0.0, num_new_flags_global = 0.0;
      gkyl_array_reduce_range(wv->new_flags_ptr, wv->new_flags, GKYL_SUM, update_range);
      gkyl_cu_memcpy(&num_new_flags, wv->new_flags_ptr, sizeof(double), GKYL_CU_MEMCPY_D2H);
      gkyl_comm_allreduce_host(
        wv->comm, GKYL_DOUBLE, GKYL_MAX, 1, &num_new_flags, &num_new_flags_global
      );
      num_bad_cells += (long)num_new_flags;
      if (!(num_new_flags_global > 0.0)) {
        break;
      }

      // Send the flags to the ranks and the periodic edges that share faces with the flagged cells.
      if (wv->is_flag_synced) {
        gkyl_comm_array_sync(wv->comm, &wv->update_range, &wv->update_range_ext, wv->cell_flags);
        if (wv->is_flag_periodic[dir]) {
          int per_dirs[1] = {dir};
          gkyl_comm_array_per_sync(
            wv->comm, &wv->update_range, &wv->update_range_ext, 1, per_dirs, wv->cell_flags
          );
        }
      }

      gkyl_wave_prop_low_order_faces_cu_ker<<<nblocks_face, nthreads>>>(
        wv->equation->on_dev, ndim, dir, meqn, mwaves, pass, dtdx, *update_range, face_range, edges,
        wv->geom->on_dev, phi->on_dev, qin->on_dev, wv->cell_flags->on_dev, wv->waves->on_dev,
        wv->speeds->on_dev, wv->amdq->on_dev, wv->apdq->on_dev, wv->flux2->on_dev, wv->cfla->on_dev
      );
      wave_prop_reduce_cfla(wv, &wave_sub_range, red);
      is_cfl_violated = red[0] > cflm;
      if (is_cfl_violated) {
        break;
      }

      gkyl_wave_prop_update_state_cu_ker<<<update_range->nblocks, update_range->nthreads>>>(
        dtdx, ndim, dir, meqn, wv->has_geom_flux, *update_range, wv->geom->on_dev, qin->on_dev,
        wv->amdq->on_dev, wv->apdq->on_dev, wv->flux2->on_dev, wv->geom_flux->on_dev, qout->on_dev
      );
    }
  }

  wv->n_bad_cells += num_bad_cells;
  wv->n_bad_advance_calls += num_bad_cells > 0 ? 1 : 0;
  wv->n_max_bad_cells = wv->n_max_bad_cells > num_bad_cells ? wv->n_max_bad_cells : num_bad_cells;

  double dt_suggested = dt * cfl / fmax(red[0], DBL_MIN);

  // On failure, return the smaller stable time step. On success, the suggested time step is at
  // least dt.
  return (struct gkyl_wave_prop_status){
    .success = !is_cfl_violated,
    .dt_suggested = is_cfl_violated ? dt_suggested : fmax(dt_suggested, dt),
    .max_speed = red[1],
  };
}

__global__ static void
gkyl_wave_prop_max_dt_cu_ker(
  gkyl_wv_eqn *eqn, double dx, double cfl, struct gkyl_range update_range,
  const struct gkyl_array *qin, struct gkyl_array *cfla
)
{
  int idxc[GKYL_MAX_DIM];
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < update_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&update_range, tid, idxc);
    long linc = gkyl_range_idx(&update_range, idxc);
    const double *qc = (const double *)gkyl_array_cfetch(qin, linc);
    double *cfla_d = (double *)gkyl_array_fetch(cfla, linc);
    double my_max_speed = gkyl_wv_eqn_max_speed(eqn, qc);
    // same formula as gkyl_wave_prop_max_dt on the host
    cfla_d[0] = cfl * dx / my_max_speed;
    cfla_d[1] = cfla_d[0];
  }
}

// max dt method
double
gkyl_wave_prop_max_dt_cu(
  const gkyl_wave_prop *wv, const struct gkyl_range *update_range, const struct gkyl_array *qin
)
{
  double max_dt = DBL_MAX;
  double cfl = wv->cfl;
  // Small arrays for reducing actual cfl value over the whole domain.
  double red_cfla[2];
  double red_cfla_global[2];

  // Loop over update directions
  for (int d = 0; d < wv->num_up_dirs; ++d) {
    int dir = wv->update_dirs[d];
    double dx = wv->grid.dx[dir];
    gkyl_wave_prop_max_dt_cu_ker<<<update_range->nblocks, update_range->nthreads>>>(
      wv->equation->on_dev, dx, cfl, *update_range, qin->on_dev, wv->cfla->on_dev
    );
    // Reduce over the domain to find maximum time step
    gkyl_array_reduce_range(wv->cfla_ptr, wv->cfla, GKYL_MIN, update_range);
    gkyl_cu_memcpy(red_cfla, wv->cfla_ptr, 2 * sizeof(double), GKYL_CU_MEMCPY_D2H);
    gkyl_comm_allreduce_host(wv->comm, GKYL_DOUBLE, GKYL_MIN, 2, red_cfla, red_cfla_global);
    max_dt = fmin(max_dt, red_cfla_global[0]);
  }
  return max_dt;
}
