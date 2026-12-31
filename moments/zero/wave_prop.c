#include <assert.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <time.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_null_comm.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wave_prop.h>
#include <gkyl_wave_prop_priv.h>
#include <gkyl_wv_embed_geo.h>

#include <gkyl_level_set.h>

gkyl_wave_prop *
gkyl_wave_prop_new(const struct gkyl_wave_prop_inp *winp)
{
  gkyl_wave_prop *up = gkyl_malloc(sizeof(*up));

  up->use_gpu = false;
#ifdef GKYL_HAVE_CUDA
  up->use_gpu = winp->use_gpu;
#endif

  up->grid = *(winp->grid);
  up->ndim = up->grid.ndim;

  up->num_up_dirs = winp->num_up_dirs;
  for (int i = 0; i < winp->num_up_dirs; ++i) {
    up->update_dirs[i] = winp->update_dirs[i];
  }

  up->limiter = winp->limiter == 0 ? GKYL_MONOTONIZED_CENTERED : winp->limiter;
  up->cfl = winp->cfl;
  up->equation = gkyl_wv_eqn_acquire(winp->equation);

  if (winp->comm) {
    up->comm = gkyl_comm_acquire(winp->comm);
  } else {
    up->comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){});
  }

  up->force_low_order_flux = winp->force_low_order_flux;
  up->check_inv_domain = winp->check_inv_domain;

  up->split_type = winp->split_type;

  // Ranges of the cells and of the cells with their ghost cells: the ones given, or those of the
  // whole grid with two ghost cells.
  int nghost[3] = {2, 2, 2};
  struct gkyl_range range, ext_range;
  gkyl_create_grid_ranges(&up->grid, nghost, &ext_range, &range);
  if (winp->update_range_ext) {
    ext_range = *winp->update_range_ext;
  }
  if (winp->update_range) {
    range = *winp->update_range;
  }
  up->update_range = range;
  up->update_range_ext = ext_range;

  int meqn = winp->equation->num_equations, mwaves = winp->equation->num_waves;

  // The flux of the state of a cell through its own faces enters where the geometry of the faces
  // varies, for an equation that has a flux function.
  up->has_geom_flux = winp->is_geom_varying && winp->equation->flux_func;
  // Terms of the variation of the geometry in the second-order correction: the flux of the states
  // of two layers of ghost cells through their own faces enters their limiter.
  up->has_geom_face_corr = up->has_geom_flux && !winp->force_low_order_flux;
  up->num_geom_flux_ghost = up->has_geom_face_corr ? 2 : 0;
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    for (int e = 0; e < 2; ++e) {
      up->is_wall_edge[d][e] = up->has_geom_face_corr && winp->is_wall_edge[d][e];
      up->is_physical_edge[d][e] = up->has_geom_face_corr && winp->is_physical_edge[d][e];
    }
  }
  if (up->has_geom_flux) {
    assert(meqn <= GKYL_WAVE_PROP_MAX_GEOM_EQN);
  }
  if (up->has_geom_face_corr) {
    assert(winp->equation->char_parts_func);
    assert(winp->split_type == GKYL_WAVE_QWAVE);
    // the upper face of the last ghost cell is held by the cell above it
    for (int i = 0; i < winp->num_up_dirs; ++i) {
      int dir = winp->update_dirs[i];
      assert(winp->geom->range.upper[dir] > ext_range.upper[dir]);
    }
  }

  // The flags of the cells outside the invariant domain are synced where the communicator knows
  // the ranges of the updater.
  up->is_flag_synced = winp->comm && winp->update_range && winp->update_range_ext;
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    up->is_flag_periodic[d] = false;
  }
  for (int i = 0; i < winp->num_periodic_dir; ++i) {
    up->is_flag_periodic[winp->periodic_dirs[i]] = true;
  }

  up->waves_scaled = up->geom_waves_scaled = 0;
  up->cfla = up->new_flags = 0;
  up->cfla_ptr = up->new_flags_ptr = 0;
  up->cell_flags = 0;
  if (up->use_gpu) {
    // The device update is for one direction per updater, with q-wave splitting, for a device
    // equation object that provides the fused wave and fluctuation function, and without
    // embedded geometry nor physical boundaries.
    assert(winp->num_up_dirs <= 1);
    assert(winp->split_type == GKYL_WAVE_QWAVE);
    assert(gkyl_wv_eqn_is_cu_dev(winp->equation));
    assert(winp->equation->fuse_waves_qfluct_func);
    assert(!winp->check_inv_domain || winp->equation->fuse_check_inv_func);
    assert(winp->equation->embed_geo == 0);
    for (int d = 0; d < GKYL_MAX_DIM; ++d) {
      assert(!up->is_wall_edge[d][0] && !up->is_wall_edge[d][1]);
      assert(!up->is_physical_edge[d][0] && !up->is_physical_edge[d][1]);
    }

    // The device update is done for all the cells at once: waves, speeds, fluctuations and
    // second-order correction fluxes of every face.
    long tot_vol = ext_range.volume;
    up->waves = gkyl_array_cu_dev_new(GKYL_DOUBLE, meqn * mwaves, tot_vol);
    up->waves_scaled = gkyl_array_cu_dev_new(GKYL_DOUBLE, meqn * mwaves, tot_vol);
    up->apdq = gkyl_array_cu_dev_new(GKYL_DOUBLE, meqn, tot_vol);
    up->amdq = gkyl_array_cu_dev_new(GKYL_DOUBLE, meqn, tot_vol);
    up->speeds = gkyl_array_cu_dev_new(GKYL_DOUBLE, mwaves, tot_vol);
    up->flux2 = gkyl_array_cu_dev_new(GKYL_DOUBLE, meqn, tot_vol);
    // (one element where the terms of the variation of the geometry are not taken)
    long geom_vol = up->has_geom_flux ? tot_vol : 1;
    long geom_corr_vol = up->has_geom_face_corr ? tot_vol : 1;
    up->geom_flux = gkyl_array_cu_dev_new(GKYL_DOUBLE, meqn, geom_vol);
    up->geom_waves = gkyl_array_cu_dev_new(GKYL_DOUBLE, meqn * meqn, geom_corr_vol);
    up->geom_waves_scaled = gkyl_array_cu_dev_new(GKYL_DOUBLE, meqn * meqn, geom_corr_vol);
    up->geom_speeds = gkyl_array_cu_dev_new(GKYL_DOUBLE, meqn, geom_corr_vol);

    up->cell_flags = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, tot_vol);
    up->new_flags = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, tot_vol);
    // CFL number and largest speed of each face
    up->cfla = gkyl_array_cu_dev_new(GKYL_DOUBLE, 2, tot_vol);
    up->cfla_ptr = gkyl_cu_malloc(2 * sizeof(double));
    up->new_flags_ptr = gkyl_cu_malloc(sizeof(double));
  } else {
    // The host update is done one 1D slice at a time: the buffers hold the faces of a slice only.
    int max_1d = 0;
    for (int d = 0; d < ext_range.ndim; ++d) {
      int shape = gkyl_range_shape(&ext_range, d);
      max_1d = max_1d > shape ? max_1d : shape;
    }
    up->waves = gkyl_array_new(GKYL_DOUBLE, meqn * mwaves, max_1d);
    up->apdq = gkyl_array_new(GKYL_DOUBLE, meqn, max_1d);
    up->amdq = gkyl_array_new(GKYL_DOUBLE, meqn, max_1d);
    up->speeds = gkyl_array_new(GKYL_DOUBLE, mwaves, max_1d);
    up->flux2 = gkyl_array_new(GKYL_DOUBLE, meqn, max_1d);
    up->geom_flux = gkyl_array_new(GKYL_DOUBLE, meqn, max_1d);
    up->geom_waves = gkyl_array_new(GKYL_DOUBLE, meqn * meqn, max_1d);
    up->geom_speeds = gkyl_array_new(GKYL_DOUBLE, meqn, max_1d);
    // (the flags are allocated in the first update, with the size of the arrays it is given)
  }

  up->geom = gkyl_wave_geom_acquire(winp->geom);

  up->n_calls = up->n_bad_advance_calls = 0;
  up->n_bad_cells = up->n_max_bad_cells = 0;

  return up;
}

static void
limit_waves(
  const gkyl_wave_prop *wv, int mwaves, const struct gkyl_range *slice_range, int lower, int upper,
  struct gkyl_array *waves, const struct gkyl_array *speed
)
{
  int meqn = wv->equation->num_equations;

  for (int mw = 0; mw < mwaves; ++mw) {
    const double *wl = gkyl_array_cfetch(waves, gkyl_ridx(*slice_range, lower - 1));
    const double *wr = gkyl_array_cfetch(waves, gkyl_ridx(*slice_range, lower));

    double dotr = wave_dot_prod(meqn, &wl[mw * meqn], &wr[mw * meqn]);

    for (int i = lower; i <= upper; ++i) {
      double dotl = dotr;

      double *GKYL_RESTRICT wi = gkyl_array_fetch(waves, gkyl_ridx(*slice_range, i));
      const double *GKYL_RESTRICT wi1 = gkyl_array_cfetch(waves, gkyl_ridx(*slice_range, i + 1));

      double wnorm2 = wave_dot_prod(meqn, &wi[mw * meqn], &wi[mw * meqn]);
      dotr = wave_dot_prod(meqn, &wi[mw * meqn], &wi1[mw * meqn]);

      if (wnorm2 > 0) {
        const double *s = gkyl_array_cfetch(speed, gkyl_ridx(*slice_range, i));
        double r = s[mw] > 0 ? dotl / wnorm2 : dotr / wnorm2;
        double theta = limiter_function(r, wv->limiter);
        wave_rescale(meqn, theta, &wi[mw * meqn], &wi[mw * meqn]);
      }
    }
  }
}

// Mask of the cell of linear index lidx: negative in a cell masked by the embedded geometry.
// Without a mask array no cell is masked.
static inline double
wave_prop_mask(const struct gkyl_array *phi, long lidx)
{
  return phi ? ((const double *)gkyl_array_cfetch(phi, lidx))[0] : 1.0;
}

// Waves, speeds and fluctuations of the face between the cells idxl and idxr in direction dir, with
// the geometry cg of the face, for a flux of type ftype. The waves and the fluctuations are in the
// global frame, and the speeds are those through the face. Returns the largest speed of the
// equation at the face.
static double
wave_prop_solve_face(
  const gkyl_wave_prop *wv, int dir, enum gkyl_wv_flux_type ftype, const int *idxl, const int *idxr,
  const struct gkyl_wave_cell_geom *cg, const struct gkyl_range *update_range,
  const struct gkyl_array *phi, const struct gkyl_array *qin, double *waves, double *s,
  double *amdq, double *apdq
)
{
  int meqn = wv->equation->num_equations, num_waves = wv->equation->num_waves;
  // When only the Lax flux is used, there are two waves only.
  int mwaves = wv->force_low_order_flux ? 2 : num_waves;

  double ql_local[meqn], qr_local[meqn], delta[meqn];
  // Sized for all waves of the equation: the low-order flux takes the first two.
  double waves_local[meqn * num_waves];
  double amdq_local[meqn], apdq_local[meqn];

  long lidx = gkyl_range_idx(update_range, idxl), ridx = gkyl_range_idx(update_range, idxr);
  double phil = wave_prop_mask(phi, lidx), phir = wave_prop_mask(phi, ridx);
  const double *tau1 = cg->tau1[dir], *tau2 = cg->tau2[dir], *norm = cg->norm[dir];

  gkyl_wv_eqn_rotate_to_local(
    wv->equation, tau1, tau2, norm, gkyl_array_cfetch(qin, lidx), ql_local
  );
  gkyl_wv_eqn_rotate_to_local(
    wv->equation, tau1, tau2, norm, gkyl_array_cfetch(qin, ridx), qr_local
  );

  if (wv->split_type == GKYL_WAVE_QWAVE) {
    calc_jump(meqn, ql_local, qr_local, delta);
  } else {
    gkyl_wv_eqn_flux_jump(wv->equation, ql_local, qr_local, delta);
  }

  // The low-order flux may have two waves only: the others are zero, and not what an earlier
  // high-order flux of the face left.
  if (ftype == GKYL_WV_LOW_ORDER_FLUX) {
    for (int mw = 2; mw < mwaves; ++mw) {
      s[mw] = 0.0;
      for (int m = 0; m < meqn; ++m) {
        waves_local[mw * meqn + m] = 0.0;
      }
    }
  }
  double max_speed =
    gkyl_wv_eqn_waves(wv->equation, ftype, delta, ql_local, qr_local, phil, phir, waves_local, s);

  double lenr = cg->lenr[dir];
  for (int mw = 0; mw < mwaves; ++mw) {
    s[mw] *= lenr; // rescale speeds
  }

  // compute fluctuations in local coordinates
  if (wv->split_type == GKYL_WAVE_QWAVE) {
    gkyl_wv_eqn_qfluct(
      wv->equation, ftype, ql_local, qr_local, phil, phir, waves_local, s, amdq_local, apdq_local
    );
  } else {
    gkyl_wv_eqn_ffluct(
      wv->equation, ftype, ql_local, qr_local, phil, phir, waves_local, s, amdq_local, apdq_local
    );
  }

  // rotate waves and fluctuations back
  for (int mw = 0; mw < mwaves; ++mw) {
    gkyl_wv_eqn_rotate_to_global(
      wv->equation, tau1, tau2, norm, &waves_local[mw * meqn], &waves[mw * meqn]
    );
  }
  gkyl_wv_eqn_rotate_to_global(wv->equation, tau1, tau2, norm, amdq_local, amdq);
  gkyl_wv_eqn_rotate_to_global(wv->equation, tau1, tau2, norm, apdq_local, apdq);

  return max_speed;
}

// Volume factor of the cell i of the slice through idx along dir. A cell beyond a physical
// boundary (below phys_lo or above phys_up) is not a cell of the grid and takes the factor of the
// edge cell.
static inline double
wave_prop_slice_kappa(
  const gkyl_wave_prop *wv, int dir, const int *idx, int i, int phys_lo, int phys_up
)
{
  int idxc[GKYL_MAX_DIM];
  gkyl_copy_int_arr(wv->ndim, idx, idxc);
  idxc[dir] = i < phys_lo ? phys_lo : (i > phys_up ? phys_up : i);
  return gkyl_wave_geom_get(wv->geom, idxc)->kappa;
}

// Whether the cell i of the slice through idxc along dir holds a state that continues the
// solution: it is not masked, and it is not a ghost cell of a wall (below wall_lo or above
// wall_up). idxc is changed.
static inline bool
wave_prop_is_live(
  const struct gkyl_range *update_range, const struct gkyl_array *phi, int dir, int *idxc, int i,
  int wall_lo, int wall_up
)
{
  idxc[dir] = i;
  return !(wave_prop_mask(phi, gkyl_range_idx(update_range, idxc)) < 0.0) && i >= wall_lo &&
         i <= wall_up;
}

// Terms of the variation of the geometry in the second-order correction flux of the faces of the
// 1D slice through idx along dir. The sweep advances the cell by the difference of the fluxes of
// its two faces, kappa q_t + d_x F(q, x) = 0, whose second-order term in the time step is
// d_x[(J/kappa) d_x F], with J the Jacobian of the flux and d_x F the whole derivative, the one
// of the state and the one of the geometry. The waves of a face hold the first, the jump of the
// flux between its two cells at the geometry of the face. The second is the mean G of geom_flux
// of the two cells, and the correction flux takes
//
//   -(1/2) dt/(dx kappa) sum_p sigma_p Z_p,
//
// with sigma_p the speeds through the face of the characteristic fields of the mean state of the
// two cells and Z_p the limited parts of G in these fields: they are limited by the limiter of
// the waves, each against the same part of the upwind face. Unlimited, this is
// -(1/2) dt/(dx kappa) J G. For a uniform geometry G is zero and so is the term. A face of a
// masked cell, or of a ghost cell of a wall, takes no term: the state beyond it does not continue
// the solution.
static void
wave_prop_geom_face_corr(
  gkyl_wave_prop *wv, int dir, double dtdx, const int *idx, const struct gkyl_range *update_range,
  const struct gkyl_range *slice_range, const struct gkyl_range *cell_slice,
  const struct gkyl_array *phi, const struct gkyl_array *qin
)
{
  const struct gkyl_wv_eqn *eqn = wv->equation;
  int meqn = eqn->num_equations;
  int loidx_c = update_range->lower[dir], upidx_c = update_range->upper[dir];

  int idxl[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  gkyl_copy_int_arr(update_range->ndim, idx, idxl);
  gkyl_copy_int_arr(update_range->ndim, idx, idxr);

  // Cells of the slice beyond a wall: below wall_lo or above wall_up; beyond a physical boundary:
  // below phys_lo or above phys_up.
  int wall_lo = wv->is_wall_edge[dir][0] ? 1 : INT_MIN;
  int wall_up = wv->is_wall_edge[dir][1] ? wv->grid.cells[dir] : INT_MAX;
  int phys_lo = wv->is_physical_edge[dir][0] ? 1 : INT_MIN;
  int phys_up = wv->is_physical_edge[dir][1] ? wv->grid.cells[dir] : INT_MAX;

  // Parts of G in the characteristic fields and speeds of the fields, of every face of the slice.
  // The state of the face is the mean over those of its two cells that hold one (unmasked, and
  // not a ghost cell of a wall), and G the mean over the same cells, with the edge cell in place
  // of a cell beyond a physical boundary: the geometry of the grid ends at the face of the
  // boundary. Zero where neither cell holds a state. A face beyond a physical boundary takes the
  // parts of the face of the boundary.
  for (int iface = loidx_c - 1; iface <= upidx_c + 2; ++iface) {
    int i = iface < phys_lo ? phys_lo : (iface - 1 > phys_up ? phys_up + 1 : iface);
    long sidx = gkyl_ridx(*slice_range, iface);
    double *parts = gkyl_array_fetch(wv->geom_waves, sidx);
    double *speeds = gkyl_array_fetch(wv->geom_speeds, sidx);
    for (int m = 0; m < meqn * meqn; ++m) {
      parts[m] = 0.0;
    }
    for (int p = 0; p < meqn; ++p) {
      speeds[p] = 0.0;
    }

    bool is_livel = wave_prop_is_live(update_range, phi, dir, idxl, i - 1, wall_lo, wall_up);
    bool is_liver = wave_prop_is_live(update_range, phi, dir, idxr, i, wall_lo, wall_up);
    if (is_livel || is_liver) {
      // cell of each side that holds a state: the other cell of the face where a side has none
      long lidx = gkyl_range_idx(update_range, idxl), ridx = gkyl_range_idx(update_range, idxr);
      long lidx_s = is_livel ? lidx : ridx, ridx_s = is_liver ? ridx : lidx;
      int il_s = is_livel ? i - 1 : i, ir_s = is_liver ? i : i - 1;
      il_s = il_s < phys_lo ? phys_lo : il_s;
      ir_s = ir_s > phys_up ? phys_up : ir_s;
      wave_prop_face_geom_parts(
        eqn, dir, gkyl_wave_geom_get(wv->geom, idxr), gkyl_array_cfetch(qin, lidx_s),
        gkyl_array_cfetch(qin, ridx_s),
        gkyl_array_cfetch(wv->geom_flux, gkyl_ridx(*cell_slice, il_s)),
        gkyl_array_cfetch(wv->geom_flux, gkyl_ridx(*cell_slice, ir_s)), parts, speeds
      );
    }
  }

  limit_waves(wv, meqn, slice_range, loidx_c, upidx_c + 1, wv->geom_waves, wv->geom_speeds);

  // Correction flux of the faces whose two cells hold a state: the parts of the other faces are
  // the limiter's reference only.
  double kappal = wave_prop_slice_kappa(wv, dir, idx, loidx_c - 1, phys_lo, phys_up);
  bool is_livel = wave_prop_is_live(update_range, phi, dir, idxl, loidx_c - 1, wall_lo, wall_up);
  for (int i = loidx_c; i <= upidx_c + 1; ++i) {
    double kappar = wave_prop_slice_kappa(wv, dir, idx, i, phys_lo, phys_up);
    bool is_liver = wave_prop_is_live(update_range, phi, dir, idxr, i, wall_lo, wall_up);
    if (is_livel && is_liver) {
      long sidx = gkyl_ridx(*slice_range, i);
      const double *parts = gkyl_array_cfetch(wv->geom_waves, sidx);
      const double *speeds = gkyl_array_cfetch(wv->geom_speeds, sidx);
      double *flux2 = gkyl_array_fetch(wv->flux2, sidx);
      double fact = 0.5 * dtdx / (0.5 * (kappal + kappar));
      for (int p = 0; p < meqn; ++p) {
        for (int m = 0; m < meqn; ++m) {
          flux2[m] -= fact * speeds[p] * parts[p * meqn + m];
        }
      }
    }
    kappal = kappar;
    is_livel = is_liver;
  }
}

// What the sweep of the slices of a direction finds, reduced over the ranks after each pass.
struct wave_prop_reduce {
  double cfla; // largest CFL number of the faces
  double is_cfl_violated; // 1 if it is above the largest one allowed, 0 otherwise
  double max_speed; // largest speed of the equation at the faces
  double num_new_flags; // number of cells the pass found outside of the invariant domain
};

// Update the cells of the 1D slice through idx along dir:
//
//   Q_j^{n+1} = Q_j^n - dt/(dx kappa_j) (A^- dQ_{j+1/2} + A^+ dQ_{j-1/2} + G_j + C_{j+1/2} - C_{j-1/2})
//
// with A^-+ dQ the fluctuations of the faces, G_j the flux of the state of the cell through its
// own two faces (zero unless the geometry of the faces varies, for an equation with a flux
// function) and C the second-order correction flux of the faces. In pass 0 every face takes the
// high-order flux; in the next ones, the faces of the cells flagged in the passes before take the
// low-order flux without second-order correction, and the other faces the flux of pass 0. Flags
// the cells that leave the invariant domain in this pass.
static void
wave_prop_update_slice(
  gkyl_wave_prop *wv, int dir, int pass, double dt, const int *idx,
  const struct gkyl_range *update_range, const struct gkyl_array *phi, const struct gkyl_array *qin,
  struct gkyl_array *qout, struct wave_prop_reduce *red
)
{
  int ndim = update_range->ndim;
  int meqn = wv->equation->num_equations;
  int mwaves = wv->force_low_order_flux ? 2 : wv->equation->num_waves;
  double cflm = 1.1 * wv->cfl;
  double dtdx = dt / wv->grid.dx[dir];

  // upper/lower bounds in direction 'dir'. These are edge indices
  int loidx = update_range->lower[dir] - 1;
  int upidx = update_range->upper[dir] + 2;
  // cell indices in 1D slice for interior cells
  int loidx_c = update_range->lower[dir];
  int upidx_c = update_range->upper[dir];

  struct gkyl_range slice_range;
  gkyl_range_init(&slice_range, 1, (int[]){loidx}, (int[]){upidx});
  // cells whose flux through their own faces is needed
  int num_geom_flux_ghost = wv->num_geom_flux_ghost;
  struct gkyl_range cell_slice;
  gkyl_range_init(
    &cell_slice, 1, (int[]){loidx_c - num_geom_flux_ghost}, (int[]){upidx_c + num_geom_flux_ghost}
  );

  int idxl[GKYL_MAX_DIM], idxr[GKYL_MAX_DIM];
  gkyl_copy_int_arr(ndim, idx, idxl);
  gkyl_copy_int_arr(ndim, idx, idxr);

  enum gkyl_wv_flux_type ftype = wv->force_low_order_flux ? GKYL_WV_LOW_ORDER_FLUX :
                                                            GKYL_WV_HIGH_ORDER_FLUX;

  // Cells of the slice beyond a physical boundary (is_physical_edge): below phys_lo or above
  // phys_up. The geometry of the grid ends at the face of the boundary: the faces beyond it, whose
  // waves are the limiter's reference for the waves that enter through the boundary, take the
  // geometry of that face, and the cells beyond it the volume factor of the edge cell.
  int phys_lo = wv->is_physical_edge[dir][0] ? 1 : INT_MIN;
  int phys_up = wv->is_physical_edge[dir][1] ? wv->grid.cells[dir] : INT_MAX;
  int idxg[GKYL_MAX_DIM]; // cell that holds the geometry of the face (its lower face)
  gkyl_copy_int_arr(ndim, idx, idxg);

  double kappal = wave_prop_slice_kappa(wv, dir, idx, loidx - 1, phys_lo, phys_up);
  for (int i = loidx; i <= upidx; ++i) {
    idxl[dir] = i - 1;
    idxr[dir] = i;
    idxg[dir] = i < phys_lo ? phys_lo : (i - 1 > phys_up ? phys_up + 1 : i);
    long sidx = gkyl_ridx(slice_range, i);
    double *s = gkyl_array_fetch(wv->speeds, sidx);

    double max_speed = wave_prop_solve_face(
      wv, dir, ftype, idxl, idxr, gkyl_wave_geom_get(wv->geom, idxg), update_range, phi, qin,
      gkyl_array_fetch(wv->waves, sidx), s, gkyl_array_fetch(wv->amdq, sidx),
      gkyl_array_fetch(wv->apdq, sidx)
    );
    red->max_speed = fmax(red->max_speed, max_speed);

    double kappar = wave_prop_slice_kappa(wv, dir, idx, i, phys_lo, phys_up);
    red->cfla = calc_cfla(mwaves, red->cfla, dtdx / kappal, dtdx / kappar, s);
    kappal = kappar;
  }

  // apply limiters to waves for all edges in update range, including edges that are on the range
  // boundary
  limit_waves(wv, mwaves, &slice_range, loidx_c, upidx_c + 1, wv->waves, wv->speeds);

  // Compute second-order correction fluxes at each interface: note that there is one extra edge
  // than cell. A face of a ghost cell of a wall (is_wall_edge) has none: the cells beyond a wall
  // are those below wall_lo or above wall_up.
  int wall_lo = wv->is_wall_edge[dir][0] ? 1 : INT_MIN;
  int wall_up = wv->is_wall_edge[dir][1] ? wv->grid.cells[dir] : INT_MAX;
  gkyl_array_clear(wv->flux2, 0.0);
  kappal = wave_prop_slice_kappa(wv, dir, idx, loidx_c - 1, phys_lo, phys_up);
  for (int i = loidx_c; i <= upidx_c + 1; ++i) {
    long sidx = gkyl_ridx(slice_range, i);

    const double *waves = gkyl_array_cfetch(wv->waves, sidx);
    const double *s = gkyl_array_cfetch(wv->speeds, sidx);
    double *flux2 = gkyl_array_fetch(wv->flux2, sidx);

    double kappar = wave_prop_slice_kappa(wv, dir, idx, i, phys_lo, phys_up);

    if (i - 1 >= wall_lo && i <= wall_up) {
      for (int mw = 0; mw < mwaves; ++mw) {
        if (wv->split_type == GKYL_WAVE_QWAVE) {
          calc_second_order_qflux(
            meqn, dtdx / (0.5 * (kappal + kappar)), s[mw], &waves[mw * meqn], flux2
          );
        } else {
          calc_second_order_fflux(
            meqn, dtdx / (0.5 * (kappal + kappar)), s[mw], &waves[mw * meqn], flux2
          );
        }
      }
    }

    kappal = kappar;
  }

  // Flux of the state of each cell through its own faces (zero in a masked cell, which holds no
  // state; the cells beyond a physical boundary have none), and the terms of the second-order
  // correction that come from the variation of the geometry across the cells.
  if (wv->has_geom_flux) {
    int geom_lo = loidx_c - num_geom_flux_ghost, geom_up = upidx_c + num_geom_flux_ghost;
    geom_lo = geom_lo > phys_lo ? geom_lo : phys_lo;
    geom_up = geom_up < phys_up ? geom_up : phys_up;
    for (int i = geom_lo; i <= geom_up; ++i) {
      idxl[dir] = i;
      idxr[dir] = i + 1; // cell that owns the upper face
      long cidx = gkyl_range_idx(update_range, idxl);
      double *geom_flux = gkyl_array_fetch(wv->geom_flux, gkyl_ridx(cell_slice, i));
      if (!(wave_prop_mask(phi, cidx) < 0.0)) {
        wave_prop_cell_geom_flux(
          wv->equation, dir, gkyl_wave_geom_get(wv->geom, idxl), gkyl_wave_geom_get(wv->geom, idxr),
          gkyl_array_cfetch(qin, cidx), geom_flux
        );
      } else {
        for (int m = 0; m < meqn; ++m) {
          geom_flux[m] = 0.0;
        }
      }
    }
  }
  if (wv->has_geom_face_corr) {
    wave_prop_geom_face_corr(wv, dir, dtdx, idx, update_range, &slice_range, &cell_slice, phi, qin);
  }

  if (pass > 0) {
    // The faces of the flagged cells take the low-order flux.
    idxl[dir] = loidx_c - 1;
    const double *flagl = gkyl_array_cfetch(wv->cell_flags, gkyl_range_idx(update_range, idxl));
    for (int i = loidx_c; i <= upidx_c + 1; ++i) {
      idxl[dir] = i - 1;
      idxr[dir] = i;
      const double *flagr = gkyl_array_cfetch(wv->cell_flags, gkyl_range_idx(update_range, idxr));
      if (flagl[0] > 0.0 || flagr[0] > 0.0) {
        long sidx = gkyl_ridx(slice_range, i);
        double *s = gkyl_array_fetch(wv->speeds, sidx);
        idxg[dir] = i < phys_lo ? phys_lo : (i - 1 > phys_up ? phys_up + 1 : i);
        double max_speed = wave_prop_solve_face(
          wv, dir, GKYL_WV_LOW_ORDER_FLUX, idxl, idxr, gkyl_wave_geom_get(wv->geom, idxg),
          update_range, phi, qin, gkyl_array_fetch(wv->waves, sidx), s,
          gkyl_array_fetch(wv->amdq, sidx), gkyl_array_fetch(wv->apdq, sidx)
        );
        red->max_speed = fmax(red->max_speed, max_speed);
        red->cfla = calc_cfla(
          mwaves, red->cfla, dtdx / wave_prop_slice_kappa(wv, dir, idx, i - 1, phys_lo, phys_up),
          dtdx / wave_prop_slice_kappa(wv, dir, idx, i, phys_lo, phys_up), s
        );
        double *flux2 = gkyl_array_fetch(wv->flux2, sidx);
        for (int m = 0; m < meqn; ++m) {
          flux2[m] = 0.0;
        }
      }
      flagl = flagr;
    }
  }

  if (red->cfla > cflm) {
    red->is_cfl_violated = 1.0;
  }
  if (red->is_cfl_violated > 0.0) {
    // The step is taken again: no update, but the slices left still give their speeds, so that the
    // time step suggested does not depend on the order of the slices nor on the decomposition.
    return;
  }

  // Compute the update in each cell. A masked cell takes what the embedded geometry sets in it,
  // and the second-order correction fluxes of its faces.
  for (int i = loidx_c; i <= upidx_c; ++i) { // loop is over cells
    idxl[dir] = i; // cell index and left-edge index
    long lidx = gkyl_range_idx(update_range, idxl);
    long sidx = gkyl_ridx(slice_range, i), sidx_up = gkyl_ridx(slice_range, i + 1);
    double *qnew = gkyl_array_fetch(qout, lidx);

    copy_wv_vec(meqn, qnew, gkyl_array_cfetch(qin, lidx));
    const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(wv->geom, idxl);
    if (wave_prop_mask(phi, lidx) < 0.0) {
      wv->equation->embed_geo->embed_func(qnew, wv->equation->embed_geo->ctx);
      calc_second_order_update(
        meqn, dtdx / cg->kappa, qnew, gkyl_array_cfetch(wv->flux2, sidx),
        gkyl_array_cfetch(wv->flux2, sidx_up)
      );
      continue;
    }

    calc_first_order_update(
      meqn, dtdx / cg->kappa, qnew, gkyl_array_cfetch(wv->amdq, sidx_up),
      gkyl_array_cfetch(wv->apdq, sidx)
    );
    if (wv->has_geom_flux) {
      const double *geom_flux = gkyl_array_cfetch(wv->geom_flux, gkyl_ridx(cell_slice, i));
      for (int m = 0; m < meqn; ++m) {
        qnew[m] -= dtdx / cg->kappa * geom_flux[m];
      }
    }
    calc_second_order_update(
      meqn, dtdx / cg->kappa, qnew, gkyl_array_cfetch(wv->flux2, sidx),
      gkyl_array_cfetch(wv->flux2, sidx_up)
    );
  }

  // Flag the cells that left the invariant domain (a masked cell holds no state).
  if (wv->check_inv_domain) {
    for (int i = loidx_c; i <= upidx_c; ++i) {
      idxl[dir] = i;
      long lidx = gkyl_range_idx(update_range, idxl);
      double *flag = gkyl_array_fetch(wv->cell_flags, lidx);
      if (!(wave_prop_mask(phi, lidx) < 0.0) && flag[0] == 0.0 &&
          !gkyl_wv_eqn_check_inv(wv->equation, gkyl_array_cfetch(qout, lidx))) {
        flag[0] = pass + 1;
        red->num_new_flags += 1.0;
      }
    }
  }

  if (wv->equation->type == GKYL_EQN_EULER_RGFM) {
    euler_rgfm_reinit_level_set(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
  if (wv->equation->type == GKYL_EQN_GR_MAXWELL) {
    gr_maxwell_impose_gauge(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
  if (wv->equation->type == GKYL_EQN_GR_MAXWELL_TETRAD) {
    gr_maxwell_tetrad_impose_gauge(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
  if (wv->equation->type == GKYL_EQN_GR_EULER) {
    gr_euler_impose_gauge(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
  if (wv->equation->type == GKYL_EQN_GR_EULER_TETRAD) {
    gr_euler_tetrad_impose_gauge(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
  if (wv->equation->type == GKYL_EQN_GR_ULTRA_REL_EULER) {
    gr_ultra_rel_euler_impose_gauge(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
  if (wv->equation->type == GKYL_EQN_GR_ULTRA_REL_EULER_TETRAD) {
    gr_ultra_rel_euler_tetrad_impose_gauge(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
  if (wv->equation->type == GKYL_EQN_GR_TWOFLUID) {
    gr_twofluid_impose_gauge(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
  if (wv->equation->type == GKYL_EQN_GR_TWOFLUID_TETRAD) {
    gr_twofluid_tetrad_impose_gauge(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
  if (wv->equation->type == GKYL_EQN_GR_MHD) {
    gr_mhd_impose_gauge(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
  if (wv->equation->type == GKYL_EQN_GR_MHD_TETRAD) {
    gr_mhd_tetrad_impose_gauge(wv, update_range, idxl, loidx_c, upidx_c, qout, dir);
  }
}

// Whether the last pass flagged a cell of the slice through idx along dir, or one next to it.
static bool
wave_prop_has_new_flags(
  const gkyl_wave_prop *wv, int dir, int pass, const int *idx, const struct gkyl_range *update_range
)
{
  int idxc[GKYL_MAX_DIM];
  gkyl_copy_int_arr(update_range->ndim, idx, idxc);
  for (int i = update_range->lower[dir] - 1; i <= update_range->upper[dir] + 1; ++i) {
    idxc[dir] = i;
    const double *flag = gkyl_array_cfetch(wv->cell_flags, gkyl_range_idx(update_range, idxc));
    if (flag[0] == pass) {
      return true;
    }
  }
  return false;
}

// advance method
struct gkyl_wave_prop_status
gkyl_wave_prop_advance(
  gkyl_wave_prop *wv, double tm, double dt, const struct gkyl_range *update_range,
  struct gkyl_array *phi, const struct gkyl_array *qin, struct gkyl_array *qout
)
{
#ifdef GKYL_HAVE_CUDA
  if (wv->use_gpu) {
    return gkyl_wave_prop_advance_cu(wv, tm, dt, update_range, phi, qin, qout);
  }
#endif
  wv->n_calls += 1;

  if (wv->num_up_dirs == 0) {
    // no direction to sweep: the solution does not change
    gkyl_array_copy_range(qout, qin, update_range);
    return (struct gkyl_wave_prop_status){.success = 1, .dt_suggested = DBL_MAX, .max_speed = 0.0};
  }

  // Flags of the cells outside the invariant domain: an array like those of the state.
  if (wv->check_inv_domain && (wv->cell_flags == 0 || wv->cell_flags->size != qin->size)) {
    if (wv->cell_flags) {
      gkyl_array_release(wv->cell_flags);
    }
    wv->cell_flags = gkyl_array_new(GKYL_DOUBLE, 1, qin->size);
  }

  // reduced over the ranks
  struct wave_prop_reduce red = {0};
  long num_bad_cells = 0;

  for (int d = 0; d < wv->num_up_dirs; ++d) {
    int dir = wv->update_dirs[d];

    struct gkyl_range perp_range;
    gkyl_range_shorten_from_above(&perp_range, update_range, dir, 1);

    if (wv->check_inv_domain) {
      gkyl_array_clear(wv->cell_flags, 0.0);
    }

    // Pass 0 updates every slice. While a pass finds cells outside of the invariant domain, on any
    // rank, the next one updates the slices around them again with their faces at low order. The
    // fluxes of the other faces do not change, so a neighbour of a flagged cell may only then leave
    // the domain: the passes end when none does (every cell is flagged at most once).
    for (int pass = 0;; ++pass) {
      red.num_new_flags = 0.0;

      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &perp_range);
      while (gkyl_range_iter_next(&iter)) {
        if (pass == 0 || wave_prop_has_new_flags(wv, dir, pass, iter.idx, update_range)) {
          wave_prop_update_slice(wv, dir, pass, dt, iter.idx, update_range, phi, qin, qout, &red);
        }
      }
      num_bad_cells += red.num_new_flags;

      double red_vars[4] = {red.cfla, red.is_cfl_violated, red.max_speed, red.num_new_flags};
      double red_vars_global[4] = {0.0, 0.0, 0.0, 0.0};
      gkyl_comm_allreduce(wv->comm, GKYL_DOUBLE, GKYL_MAX, 4, red_vars, red_vars_global);
      red = (struct wave_prop_reduce){
        .cfla = red_vars_global[0],
        .is_cfl_violated = red_vars_global[1],
        .max_speed = red_vars_global[2],
        .num_new_flags = red_vars_global[3],
      };

      if (red.is_cfl_violated > 0.0 || !(red.num_new_flags > 0.0)) {
        break;
      }

      // the faces the flagged cells share with another rank or across a periodic edge
      if (wv->is_flag_synced) {
        gkyl_comm_array_sync(wv->comm, &wv->update_range, &wv->update_range_ext, wv->cell_flags);
        if (wv->is_flag_periodic[dir]) {
          gkyl_comm_array_per_sync(
            wv->comm, &wv->update_range, &wv->update_range_ext, 1, (int[]){dir}, wv->cell_flags
          );
        }
      }
    }

    if (red.is_cfl_violated > 0.0) {
      break;
    }
  }

  wv->n_bad_cells += num_bad_cells;
  wv->n_bad_advance_calls += num_bad_cells > 0 ? 1 : 0;
  wv->n_max_bad_cells = wv->n_max_bad_cells > num_bad_cells ? wv->n_max_bad_cells : num_bad_cells;

  double dt_suggested = dt * wv->cfl / fmax(red.cfla, DBL_MIN);
  bool success = !(red.is_cfl_violated > 0.0);

  // On failure, return the smaller stable time step. On success, suggest only bigger time-step;
  // (Only way dt can reduce is if the update fails. If the code comes here the update succeeded and
  // so we should not allow dt to reduce).
  return (struct gkyl_wave_prop_status){
    .success = success,
    .dt_suggested = success ? fmax(dt_suggested, dt) : dt_suggested,
    .max_speed = red.max_speed,
  };
}

double
gkyl_wave_prop_max_dt(
  const gkyl_wave_prop *wv, const struct gkyl_range *update_range, const struct gkyl_array *qin
)
{
#ifdef GKYL_HAVE_CUDA
  if (wv->use_gpu) {
    return gkyl_wave_prop_max_dt_cu(wv, update_range, qin);
  }
#endif
  double max_dt = DBL_MAX;

  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, update_range);
  while (gkyl_range_iter_next(&iter)) {
    for (int d = 0; d < wv->num_up_dirs; ++d) {
      int dir = wv->update_dirs[d];
      double dx = wv->grid.dx[dir];

      const double *q = gkyl_array_cfetch(qin, gkyl_range_idx(update_range, iter.idx));
      double maxs = gkyl_wv_eqn_max_speed(wv->equation, q);
      max_dt = fmin(max_dt, wv->cfl * dx / maxs);
    }
  }

  return max_dt;
}

struct gkyl_wave_prop_stats
gkyl_wave_prop_stats(const gkyl_wave_prop *wv)
{
  return (struct gkyl_wave_prop_stats){
    .n_calls = wv->n_calls,
    .n_bad_advance_calls = wv->n_bad_advance_calls,
    .n_bad_cells = wv->n_bad_cells,
    .n_max_bad_cells = wv->n_max_bad_cells,
  };
}

void
gkyl_wave_prop_release(gkyl_wave_prop *up)
{
  gkyl_wv_eqn_release(up->equation);
  gkyl_array_release(up->waves);
  gkyl_array_release(up->apdq);
  gkyl_array_release(up->amdq);
  gkyl_array_release(up->speeds);
  gkyl_array_release(up->flux2);
  gkyl_array_release(up->geom_flux);
  gkyl_array_release(up->geom_waves);
  gkyl_array_release(up->geom_speeds);
  if (up->cell_flags) {
    gkyl_array_release(up->cell_flags);
  }
  gkyl_comm_release(up->comm);
  if (up->use_gpu) {
    gkyl_array_release(up->waves_scaled);
    gkyl_array_release(up->geom_waves_scaled);
    gkyl_array_release(up->cfla);
    gkyl_array_release(up->new_flags);
    gkyl_cu_free(up->cfla_ptr);
    gkyl_cu_free(up->new_flags_ptr);
  }

  gkyl_wave_geom_release(up->geom);

  gkyl_free(up);
}
