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

// The sweep kernel is a template that each device equation instantiates (see
// gkyl_wave_prop_cu_priv.h). This file drives its passes.

/**
 * Flag the cells that the last pass moved out of the invariant domain, and clear their marks.
 *
 * @param update_range Range of the cells to update.
 * @param cfla Numbers of each cell from the sweep kernel. Component 2 marks the cells to flag.
 *   On output it is 0.
 * @param cell_flags Flags of the cells. On output, the marked cells hold 1.
 */
__global__ static void
gkyl_wave_prop_flag_cells_cu_ker(
  struct gkyl_range update_range, struct gkyl_array *cfla, struct gkyl_array *cell_flags
)
{
  int idxc[GKYL_MAX_DIM];
  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < update_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&update_range, tid, idxc);
    long linc = gkyl_range_idx(&update_range, idxc);
    double *cfla_d = (double *)gkyl_array_fetch(cfla, linc);
    if (cfla_d[2] > 0.0) {
      double *flag = (double *)gkyl_array_fetch(cell_flags, linc);
      flag[0] = 1.0;
      cfla_d[2] = 0.0;
    }
  }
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
  double cfl = wv->cfl, cflm = 1.1 * cfl;
  // A device updater has one direction.
  int dir = wv->update_dirs[0];

  struct gkyl_wave_prop_sweep_cu_inp sweep = {
    .eqn = wv->equation->on_dev,
    .limiter = wv->limiter,
    .ftype = wv->force_low_order_flux ? GKYL_WV_LOW_ORDER_FLUX : GKYL_WV_HIGH_ORDER_FLUX,
    .dir = dir,
    // The Lax flux has two waves.
    .mwaves = wv->force_low_order_flux ? 2 : wv->equation->num_waves,
    .pass = 0,
    .dtdx = dt / wv->grid.dx[dir],
    .check_inv_domain = wv->check_inv_domain,
    .update_range = *update_range,
    .is_dir_fastest = dir == ndim - 1,
    .geom = wv->geom->on_dev,
    .edges =
      {
        .phys_lo = wv->is_physical_edge[dir][0] ? 1 : INT_MIN,
        .phys_up = wv->is_physical_edge[dir][1] ? wv->grid.cells[dir] : INT_MAX,
        .wall_lo = wv->is_wall_edge[dir][0] ? 1 : INT_MIN,
        .wall_up = wv->is_wall_edge[dir][1] ? wv->grid.cells[dir] : INT_MAX,
      },
    .has_geom_flux = wv->has_geom_flux,
    .has_geom_face_corr = wv->has_geom_face_corr,
    .num_geom_flux_ghost = wv->num_geom_flux_ghost,
    .face_size = wv->face_size,
    .tile_cells = wv->tile_cells,
    .tile_pencils = wv->tile_pencils,
    .num_tiles = (gkyl_range_shape(update_range, dir) + wv->tile_cells - 1) / wv->tile_cells,
    .phi = phi->on_dev,
    .qin = qin->on_dev,
    .cell_flags = wv->cell_flags->on_dev,
    .qout = qout->on_dev,
    .cfla = wv->cfla->on_dev,
  };
  int pencil_upper[GKYL_MAX_DIM];
  gkyl_copy_int_arr(ndim, update_range->upper, pencil_upper);
  pencil_upper[dir] = update_range->lower[dir];
  gkyl_range_init(&sweep.pencil_range, ndim, update_range->lower, pencil_upper);

  long num_bad_cells = 0;
  // largest CFL number, largest speed, and 1 if the pass moved a cell out of the invariant domain
  double red[3] = {0.0, 0.0, 0.0}, red_local[3];
  bool is_cfl_violated = false;
  // If a pass moves cells out of the invariant domain on any rank, we flag them, and the next
  // pass updates the cells with a face of a flagged cell again. Such a face takes the low-order
  // flux without second-order correction. The new fluxes can move a neighbour of a flagged cell
  // out of the invariant domain, so the passes repeat until one flags no cell. A cell is flagged
  // at most once, which bounds the number of passes.
  for (int pass = 0;; ++pass) {
    sweep.pass = pass;
    wv->equation->wave_prop_sweep_cu_func(&sweep);

    // If the CFL number exceeds the limit, the caller repeats the step with a smaller time step.
    gkyl_array_reduce_range(wv->cfla_ptr, wv->cfla, GKYL_MAX, update_range);
    gkyl_cu_memcpy(red_local, wv->cfla_ptr, 3 * sizeof(double), GKYL_CU_MEMCPY_D2H);
    gkyl_comm_allreduce_host(wv->comm, GKYL_DOUBLE, GKYL_MAX, 3, red_local, red);
    is_cfl_violated = red[0] > cflm;
    if (is_cfl_violated || !(red[2] > 0.0)) {
      break;
    }

    // The sum of the marks is the number of cells to flag on this rank.
    gkyl_array_reduce_range(wv->cfla_ptr, wv->cfla, GKYL_SUM, update_range);
    gkyl_cu_memcpy(red_local, wv->cfla_ptr, 3 * sizeof(double), GKYL_CU_MEMCPY_D2H);
    num_bad_cells += lround(red_local[2]);
    if (pass == 0) {
      gkyl_array_clear(wv->cell_flags, 0.0);
    }
    gkyl_wave_prop_flag_cells_cu_ker<<<update_range->nblocks, update_range->nthreads>>>(
      *update_range, wv->cfla->on_dev, wv->cell_flags->on_dev
    );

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
