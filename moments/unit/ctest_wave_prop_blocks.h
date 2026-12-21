#pragma once

// Problem of the tests of the wave-propagation updater: Euler flow on a periodic 2D grid from blocks
// of states with large jumps of density, pressure and velocity, some of them across the periodic
// edges and the corners of the grid, for which the scheme of second order leaves the states of
// positive density and pressure.

#include <math.h>
#include <string.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_comm.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wave_prop.h>
#include <gkyl_wv_euler.h>

enum { BLOCKS_NX = 24, BLOCKS_NY = 32, BLOCKS_NSWEEP = 24 };

// A part of the grid with its state, and the updaters of the two directions.
struct blocks {
  struct gkyl_rect_grid grid;
  struct gkyl_range global, range,
    range_ext; // Whole grid, cells of this rank and those with ghosts.
  struct gkyl_array *q, *qnew;
  struct gkyl_wv_eqn *euler;
  struct gkyl_wave_geom *geom;
  gkyl_wave_prop *slvr[2];
  const struct gkyl_comm *comm;
};

// State of the block of 4 x 4 cells of the cell idx (numbered from 1).
static void
blocks_state(const struct gkyl_wv_eqn *euler, const int *idx, double *q)
{
  // Pseudo-random numbers in (0, 1) that depend only on the block.
  double r[4];
  int seed = 1 + (idx[0] - 1) / 4 + (BLOCKS_NX / 4) * ((idx[1] - 1) / 4);
  for (int i = 0; i < 4; ++i) {
    double s = 1e3 * sin(12.9898 * seed + 78.233 * i);
    r[i] = s - floor(s);
  }
  double gas_gamma = gkyl_wv_euler_gas_gamma(euler);
  double rho = pow(10.0, 3.0 * r[0] - 2.0), pr = pow(10.0, 5.0 * r[1] - 4.0);
  double u = 6.0 * (r[2] - 0.5), v = 6.0 * (r[3] - 0.5);
  q[0] = rho;
  q[1] = rho * u;
  q[2] = rho * v;
  q[3] = 0.0;
  q[4] = pr / (gas_gamma - 1.0) + 0.5 * rho * (u * u + v * v);
}

static void
blocks_sync(const struct blocks *b, struct gkyl_array *q)
{
  gkyl_comm_array_sync(b->comm, &b->range, &b->range_ext, q);
  gkyl_comm_array_per_sync(b->comm, &b->range, &b->range_ext, 2, (int[]){0, 1}, q);
}

// Problem on the cells of one rank of a communicator.
static void
blocks_init(struct blocks *b, const struct gkyl_comm *comm, const struct gkyl_range *local)
{
  gkyl_rect_grid_init(
    &b->grid, 2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, (int[]){BLOCKS_NX, BLOCKS_NY}
  );
  gkyl_range_init(&b->global, 2, (int[]){1, 1}, (int[]){BLOCKS_NX, BLOCKS_NY});
  gkyl_create_ranges(local, (int[]){2, 2}, &b->range_ext, &b->range);
  b->comm = comm;
  b->q = gkyl_array_new(GKYL_DOUBLE, 5, b->range_ext.volume);
  b->qnew = gkyl_array_new(GKYL_DOUBLE, 5, b->range_ext.volume);
  b->euler = gkyl_wv_euler_new(1.4, false);
  b->geom = gkyl_wave_geom_new(&b->grid, &b->range_ext, 0, 0, false);
  for (int d = 0; d < 2; ++d) {
    b->slvr[d] = gkyl_wave_prop_new(&(struct gkyl_wave_prop_inp){
      .grid = &b->grid,
      .equation = b->euler,
      .limiter = GKYL_MONOTONIZED_CENTERED,
      .num_up_dirs = 1,
      .update_dirs = {d},
      .cfl = 0.95,
      .check_inv_domain = true,
      .update_range = &b->range,
      .update_range_ext = &b->range_ext,
      .num_periodic_dir = 2,
      .periodic_dirs = {0, 1},
      .geom = b->geom,
      .comm = comm,
    });
  }
  gkyl_array_clear(b->q, 0.0);
  gkyl_array_clear(b->qnew, 0.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &b->range);
  while (gkyl_range_iter_next(&iter)) {
    blocks_state(b->euler, iter.idx, gkyl_array_fetch(b->q, gkyl_range_idx(&b->range, iter.idx)));
  }
  blocks_sync(b, b->q);
}

// Sweeps in the order x, y, y, x with a fixed time step. Returns the number of cells whose update
// was replaced, over all sweeps, in the cells of this rank, or -1 if the time step is too long.
static long
blocks_advance(struct blocks *b, double dt)
{
  for (int n = 0; n < BLOCKS_NSWEEP; ++n) {
    int d = n % 4 == 0 || n % 4 == 3 ? 0 : 1;
    struct gkyl_wave_prop_status status =
      gkyl_wave_prop_advance(b->slvr[d], n * dt, dt, &b->range, 0, b->q, b->qnew);
    if (!status.success) {
      return -1;
    }
    gkyl_array_copy_range(b->q, b->qnew, &b->range);
    blocks_sync(b, b->q);
  }
  return gkyl_wave_prop_stats(b->slvr[0]).n_bad_cells +
         gkyl_wave_prop_stats(b->slvr[1]).n_bad_cells;
}

static void
blocks_release(struct blocks *b)
{
  for (int d = 0; d < 2; ++d) {
    gkyl_wave_prop_release(b->slvr[d]);
  }
  gkyl_wave_geom_release(b->geom);
  gkyl_wv_eqn_release(b->euler);
  gkyl_array_release(b->q);
  gkyl_array_release(b->qnew);
}
