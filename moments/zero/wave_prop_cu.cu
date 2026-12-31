/* -*- c++ -*- */

extern "C" {
#include <float.h>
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

// The device update does for all the cells at once what the host update (wave_prop.c) does one 1D
// slice at a time: the two give the same solution up to round-off. A face is stored in the cell
// above it.

// Waves, speeds and fluctuations of the faces of face_range, and the CFL number of each face
// (component 0 of cfla) with the largest speed of the equation at the face (component 1).
__global__ static void
gkyl_wave_prop_waves_qfluct_cu_ker(
  gkyl_wv_eqn *eqn, int ndim, int dir, int mwaves, double dtdx, enum gkyl_wv_flux_type ftype,
  struct gkyl_range update_range, struct gkyl_range face_range, const struct gkyl_wave_geom *wg,
  const struct gkyl_array *phi, const struct gkyl_array *qin, struct gkyl_array *waves,
  struct gkyl_array *speeds, struct gkyl_array *amdq, struct gkyl_array *apdq,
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

    const struct gkyl_wave_cell_geom *cgl = gkyl_wave_geom_get(wg, idxl);
    const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, idxr);
    double *speeds_d = (double *)gkyl_array_fetch(speeds, ridx);

    const double *phil = (const double *)gkyl_array_cfetch(phi, lidx);
    const double *phir = (const double *)gkyl_array_cfetch(phi, ridx);

    // The low-order flux has two waves only: the speeds of the others are zero.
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
    cfla_d[0] = calc_cfla(mwaves, 0.0, dtdx / cgl->kappa, dtdx / cg->kappa, speeds_d);
    cfla_d[1] = my_max_speed;
  }
}

// Limited copies (ws) of the mwaves waves wc of a face: each is limited against the same wave of
// the upwind face (wl of the face below, wr of the face above).
__device__ static inline void
limit_face_waves(
  enum gkyl_wave_limiter limiter, int meqn, int mwaves, const double *s, const double *wl,
  const double *wc, const double *wr, double *ws
)
{
  for (int mw = 0; mw < mwaves; ++mw) {
    double dotl = wave_dot_prod(meqn, &wl[mw * meqn], &wc[mw * meqn]);
    double wnorm2 = wave_dot_prod(meqn, &wc[mw * meqn], &wc[mw * meqn]);
    double dotr = wave_dot_prod(meqn, &wc[mw * meqn], &wr[mw * meqn]);
    // A wave that is zero stays zero: the scaled wave must be set here too, or it would keep
    // its value from an earlier call.
    double theta = 0.0;
    if (wnorm2 > 0) {
      double r = s[mw] > 0 ? dotl / wnorm2 : dotr / wnorm2;
      theta = limiter_function(r, limiter);
    }
    for (int m = 0; m < meqn; ++m) {
      ws[mw * meqn + m] = wc[mw * meqn + m] * theta;
    }
  }
}

// Second-order correction flux of the faces of face_range, from the limited waves. The limited
// waves go to another array (waves_scaled): the faces are done at once, and the limiter of a face
// takes the waves of its neighbours as they were.
__global__ static void
gkyl_wave_prop_second_order_flux_cu_ker(
  enum gkyl_wave_limiter limiter, double dtdx, int ndim, int dir, int meqn, int mwaves,
  struct gkyl_range update_range, struct gkyl_range face_range, const struct gkyl_wave_geom *wg,
  const struct gkyl_array *waves, struct gkyl_array *waves_scaled, const struct gkyl_array *speeds,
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
    const double *s = (const double *)gkyl_array_cfetch(speeds, linc);
    double *ws = (double *)gkyl_array_fetch(waves_scaled, linc);
    limit_face_waves(
      limiter, meqn, mwaves, s, (const double *)gkyl_array_cfetch(waves, linl),
      (const double *)gkyl_array_cfetch(waves, linc),
      (const double *)gkyl_array_cfetch(waves, linr), ws
    );

    // the volume factors of the two cells of the face
    double kappal = gkyl_wave_geom_get(wg, idxl)->kappa;
    double kappac = gkyl_wave_geom_get(wg, idxc)->kappa;
    double *flux2_d = (double *)gkyl_array_fetch(flux2, linc);
    for (int m = 0; m < meqn; ++m) {
      flux2_d[m] = 0.0;
    }
    for (int mw = 0; mw < mwaves; ++mw) {
      calc_second_order_qflux(
        meqn, dtdx / (0.5 * (kappal + kappac)), s[mw], &ws[mw * meqn], flux2_d
      );
    }
  }
}

// Flux of the state of each cell of cell_range through its own two faces in direction dir.
__global__ static void
gkyl_wave_prop_geom_flux_cu_ker(
  gkyl_wv_eqn *eqn, int ndim, int dir, struct gkyl_range update_range, struct gkyl_range cell_range,
  const struct gkyl_wave_geom *wg, const struct gkyl_array *qin, struct gkyl_array *geom_flux
)
{
  int idxc[GKYL_MAX_DIM], idxu[GKYL_MAX_DIM];
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < cell_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&cell_range, tid, idxc);
    gkyl_copy_int_arr(ndim, idxc, idxu);
    idxu[dir] = idxu[dir] + 1; // cell that owns the upper face

    long linc = gkyl_range_idx(&update_range, idxc);
    wave_prop_cell_geom_flux(
      eqn, dir, gkyl_wave_geom_get(wg, idxc), gkyl_wave_geom_get(wg, idxu),
      (const double *)gkyl_array_cfetch(qin, linc), (double *)gkyl_array_fetch(geom_flux, linc)
    );
  }
}

// Parts of the mean of geom_flux of the two cells of each face of face_range in the
// characteristic fields of the mean state of the two cells, and the speeds of the fields.
__global__ static void
gkyl_wave_prop_geom_parts_cu_ker(
  gkyl_wv_eqn *eqn, int ndim, int dir, struct gkyl_range update_range, struct gkyl_range face_range,
  const struct gkyl_wave_geom *wg, const struct gkyl_array *qin, const struct gkyl_array *geom_flux,
  struct gkyl_array *geom_waves, struct gkyl_array *geom_speeds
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
    wave_prop_face_geom_parts(
      eqn, dir, gkyl_wave_geom_get(wg, idxr), (const double *)gkyl_array_cfetch(qin, lidx),
      (const double *)gkyl_array_cfetch(qin, ridx),
      (const double *)gkyl_array_cfetch(geom_flux, lidx),
      (const double *)gkyl_array_cfetch(geom_flux, ridx),
      (double *)gkyl_array_fetch(geom_waves, ridx), (double *)gkyl_array_fetch(geom_speeds, ridx)
    );
  }
}

// Terms of the variation of the geometry in the second-order correction flux of the faces of
// face_range: see wave_prop_geom_face_corr in wave_prop.c.
__global__ static void
gkyl_wave_prop_geom_face_corr_cu_ker(
  enum gkyl_wave_limiter limiter, double dtdx, int ndim, int dir, int meqn,
  struct gkyl_range update_range, struct gkyl_range face_range, const struct gkyl_wave_geom *wg,
  const struct gkyl_array *geom_waves, struct gkyl_array *geom_waves_scaled,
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

    long linl = gkyl_range_idx(&update_range, idxl);
    long linc = gkyl_range_idx(&update_range, idxc);
    long linr = gkyl_range_idx(&update_range, idxr);
    const double *s = (const double *)gkyl_array_cfetch(geom_speeds, linc);
    double *ws = (double *)gkyl_array_fetch(geom_waves_scaled, linc);
    limit_face_waves(
      limiter, meqn, meqn, s, (const double *)gkyl_array_cfetch(geom_waves, linl),
      (const double *)gkyl_array_cfetch(geom_waves, linc),
      (const double *)gkyl_array_cfetch(geom_waves, linr), ws
    );

    double kappal = gkyl_wave_geom_get(wg, idxl)->kappa;
    double kappac = gkyl_wave_geom_get(wg, idxc)->kappa;
    double fact = 0.5 * dtdx / (0.5 * (kappal + kappac));
    double *flux2_d = (double *)gkyl_array_fetch(flux2, linc);
    for (int p = 0; p < meqn; ++p) {
      for (int m = 0; m < meqn; ++m) {
        flux2_d[m] -= fact * s[p] * ws[p * meqn + m];
      }
    }
  }
}

// Update of the cells of update_range, from the fluctuations and the second-order correction
// fluxes of their faces and, if has_geom_flux, the flux of their state through their own faces.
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
    // A cell holds the right-going fluctuations and the correction flux of its lower face; those
    // of its upper face are in the cell above.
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

// Flags the cells of update_range that left the invariant domain in this pass (with pass + 1), and
// marks them in new_flags.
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

// The faces of face_range of the cells flagged in this pass take the low-order flux, without
// second-order correction. Their CFL number is the largest of those of the two fluxes.
__global__ static void
gkyl_wave_prop_low_order_faces_cu_ker(
  gkyl_wv_eqn *eqn, int ndim, int dir, int meqn, int mwaves, int pass, double dtdx,
  struct gkyl_range update_range, struct gkyl_range face_range, const struct gkyl_wave_geom *wg,
  const struct gkyl_array *phi, const struct gkyl_array *qin, const struct gkyl_array *cell_flags,
  struct gkyl_array *waves, struct gkyl_array *speeds, struct gkyl_array *amdq,
  struct gkyl_array *apdq, struct gkyl_array *flux2, struct gkyl_array *cfla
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
      const struct gkyl_wave_cell_geom *cgl = gkyl_wave_geom_get(wg, idxl);
      const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wg, idxr);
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
      cfla_d[0] = calc_cfla(mwaves, cfla_d[0], dtdx / cgl->kappa, dtdx / cg->kappa, speeds_d);
      cfla_d[1] = fmax(cfla_d[1], my_max_speed);
    }
  }
}

// Largest CFL number and largest speed of the faces of face_range, over all the ranks.
static void
wave_prop_reduce_cfla(const gkyl_wave_prop *wv, const struct gkyl_range *face_range, double *red)
{
  double red_local[2];
  gkyl_array_reduce_range(wv->cfla_ptr, wv->cfla, GKYL_MAX, face_range);
  gkyl_cu_memcpy(red_local, wv->cfla_ptr, 2 * sizeof(double), GKYL_CU_MEMCPY_D2H);
  gkyl_comm_allreduce_host(wv->comm, GKYL_DOUBLE, GKYL_MAX, 2, red_local, red);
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

  int ndim = update_range->ndim;
  int meqn = wv->equation->num_equations;
  //  when forced to use Lax fluxes, there are two waves only
  int mwaves = wv->force_low_order_flux ? 2 : wv->equation->num_waves;
  double cfl = wv->cfl, cflm = 1.1 * cfl;

  // The device update is for one direction per updater.
  int dir = wv->update_dirs[0];
  double dtdx = dt / wv->grid.dx[dir];

  // Faces whose waves are computed: those of the cells and one more on each side, for the
  // limiter. A face is stored in the cell above it.
  struct gkyl_range wave_range;
  int extend_lo[GKYL_MAX_DIM] = {0}, extend_up[GKYL_MAX_DIM] = {0};
  extend_lo[dir] = 1;
  extend_up[dir] = 2;
  gkyl_range_extend(&wave_range, update_range, extend_lo, extend_up);
  // Faces of the cells: those that take a second-order correction flux.
  struct gkyl_range face_range;
  extend_lo[dir] = 0;
  extend_up[dir] = 1;
  gkyl_range_extend(&face_range, update_range, extend_lo, extend_up);
  // Cells whose flux through their own faces is needed.
  struct gkyl_range geom_flux_range;
  extend_lo[dir] = wv->num_geom_flux_ghost;
  extend_up[dir] = wv->num_geom_flux_ghost;
  gkyl_range_extend(&geom_flux_range, update_range, extend_lo, extend_up);
  // The same faces as wave_range, as a sub-range of the arrays, for the reductions.
  struct gkyl_range wave_sub_range;
  gkyl_sub_range_init(&wave_sub_range, &wv->update_range_ext, wave_range.lower, wave_range.upper);

  int nthreads = GKYL_DEFAULT_NUM_THREADS;
  int nblocks_wave = wave_range.volume / nthreads + 1;
  int nblocks_face = face_range.volume / nthreads + 1;
  int nblocks_geom = geom_flux_range.volume / nthreads + 1;

  enum gkyl_wv_flux_type ftype = wv->force_low_order_flux ? GKYL_WV_LOW_ORDER_FLUX :
                                                            GKYL_WV_HIGH_ORDER_FLUX;

  gkyl_array_clear(wv->cfla, 0.0);
  gkyl_wave_prop_waves_qfluct_cu_ker<<<nblocks_wave, nthreads>>>(
    wv->equation->on_dev, ndim, dir, mwaves, dtdx, ftype, *update_range, wave_range,
    wv->geom->on_dev, phi->on_dev, qin->on_dev, wv->waves->on_dev, wv->speeds->on_dev,
    wv->amdq->on_dev, wv->apdq->on_dev, wv->cfla->on_dev
  );

  // The limiter of a face takes the waves of its neighbours: the second-order correction flux is
  // computed by another kernel, after all the waves.
  gkyl_wave_prop_second_order_flux_cu_ker<<<nblocks_face, nthreads>>>(
    wv->limiter, dtdx, ndim, dir, meqn, mwaves, *update_range, face_range, wv->geom->on_dev,
    wv->waves->on_dev, wv->waves_scaled->on_dev, wv->speeds->on_dev, wv->flux2->on_dev
  );

  // Flux of the state of each cell through its own faces, and the terms of the second-order
  // correction that come from the variation of the geometry across the cells.
  if (wv->has_geom_flux) {
    gkyl_wave_prop_geom_flux_cu_ker<<<nblocks_geom, nthreads>>>(
      wv->equation->on_dev, ndim, dir, *update_range, geom_flux_range, wv->geom->on_dev,
      qin->on_dev, wv->geom_flux->on_dev
    );
  }
  if (wv->has_geom_face_corr) {
    gkyl_wave_prop_geom_parts_cu_ker<<<nblocks_wave, nthreads>>>(
      wv->equation->on_dev, ndim, dir, *update_range, wave_range, wv->geom->on_dev, qin->on_dev,
      wv->geom_flux->on_dev, wv->geom_waves->on_dev, wv->geom_speeds->on_dev
    );
    gkyl_wave_prop_geom_face_corr_cu_ker<<<nblocks_face, nthreads>>>(
      wv->limiter, dtdx, ndim, dir, meqn, *update_range, face_range, wv->geom->on_dev,
      wv->geom_waves->on_dev, wv->geom_waves_scaled->on_dev, wv->geom_speeds->on_dev,
      wv->flux2->on_dev
    );
  }

  // Largest CFL number of all the faces whose waves were computed, as on the host: if it is above
  // the largest one allowed, the step is taken again with a smaller time step, and no cell is
  // updated.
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

  // While a pass finds cells outside of the invariant domain, on any rank, their faces take the
  // low-order flux without second-order correction and the cells are updated again. The fluxes of
  // the other faces do not change, so a neighbour of a flagged cell may only then leave the
  // domain: the passes end when none does (every cell is flagged at most once).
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

      // the faces the flagged cells share with another rank or across a periodic edge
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
        wv->equation->on_dev, ndim, dir, meqn, mwaves, pass, dtdx, *update_range, face_range,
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

  // On failure, return the smaller stable time step. On success, suggest only bigger time-step;
  // (Only way dt can reduce is if the update fails. If the code comes here the update succeeded and
  // so we should not allow dt to reduce).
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
    // as on the host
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
