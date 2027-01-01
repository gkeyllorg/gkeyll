// Tests of the wave-propagation updater (gkyl_wave_prop) for the Euler equations on a periodic 2D
// grid. A CUDA build adds tests that compare the device update with the host update.

#include <acutest.h>

#include <math.h>
#include <stdbool.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_comm.h>
#include <gkyl_null_comm.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wave_prop.h>
#include <gkyl_wv_euler.h>

// Test problem: the unit square with an optional map, the Euler state on it and one updater per
// direction, on the host or on the device.
struct wp_prob {
  bool use_gpu;
  struct gkyl_rect_grid grid;
  struct gkyl_range range, range_ext; // cells, and cells with ghost cells
  struct gkyl_rect_decomp *decomp;
  struct gkyl_comm *comm;
  struct gkyl_wv_eqn *euler;
  struct gkyl_wave_geom *geom, *geom_host;
  gkyl_wave_prop *slvr[2];
  struct gkyl_array *q, *qnew, *phi; // state, updated state and mask (host or device)
  struct gkyl_array *q_host; // state on the host
  int num_sync_dirs; // number of periodic directions
  int sync_dirs[2]; // periodic directions
  bool is_wall_edge; // the x edges are walls
};

// Inputs of a test problem.
struct wp_prob_inp {
  bool use_gpu;
  int cells[2];
  evalf_t mapc2p; // map (0 for a uniform grid)
  enum gkyl_wv_euler_rp rp_type;
  bool is_geom_varying; // flag passed to the updaters
  bool is_physical_edge; // the x edges are physical boundaries (default: periodic)
  bool is_wall_edge; // the x edges are walls, with the mirror image of the cells in the ghost cells
  bool check_inv_domain;
  bool no_comm; // create the updaters without ranges and without a communicator
  bool fuse_cell_update; // flag passed to the updaters
  // function that sets the state of the cell idx with center xc
  void (*state)(double gas_gamma, const int *idx, const double *xc, double *q);
};

/**
 * Map with wavy grid lines, periodic in both directions.
 *
 * @param t Time (unused).
 * @param zc Computational coordinates.
 * @param xp On output, physical coordinates.
 * @param ctx Context (unused).
 */
static void
wavy_mapc2p(double t, const double *zc, double *xp, void *ctx)
{
  double w = 0.05 * sin(2.0 * M_PI * zc[0]) * sin(2.0 * M_PI * zc[1]);
  xp[0] = zc[0] + w;
  xp[1] = zc[1] + 0.8 * w;
}

/**
 * Map of the physical-boundary tests, with a shear along y that varies with x.
 *
 * @param t Time (unused).
 * @param zc Computational coordinates.
 * @param xp On output, physical coordinates.
 * @param ctx Context (unused).
 */
static void
sheared_mapc2p(double t, const double *zc, double *xp, void *ctx)
{
  xp[0] = zc[0];
  xp[1] = zc[1] * (1.0 + 0.2 * sin(2.0 * M_PI * zc[0]));
}

/**
 * Map of the device tests with physical x edges. The faces of constant x are normal to x, and
 * the geometry is periodic in y.
 *
 * @param t Time (unused).
 * @param zc Computational coordinates.
 * @param xp On output, physical coordinates.
 * @param ctx Context (unused).
 */
static void
rippled_mapc2p(double t, const double *zc, double *xp, void *ctx)
{
  xp[0] = zc[0];
  xp[1] = zc[1] + 0.05 * sin(2.0 * M_PI * (zc[0] - 0.1)) * sin(2.0 * M_PI * zc[1]);
}

/**
 * Map that equals sheared_mapc2p on the unit square and differs from it beyond the x edges.
 *
 * @param t Time (unused).
 * @param zc Computational coordinates.
 * @param xp On output, physical coordinates.
 * @param ctx Context (unused).
 */
static void
sheared_mapc2p_beyond(double t, const double *zc, double *xp, void *ctx)
{
  double out = zc[0] < 0.0 ? zc[0] : (zc[0] > 1.0 ? zc[0] - 1.0 : 0.0);
  xp[0] = zc[0] + 2.0 * out * fabs(out);
  xp[1] = zc[1] * (1.0 + 0.2 * sin(2.0 * M_PI * zc[0]) + 3.0 * out * out);
}

/**
 * Set a smooth periodic state.
 *
 * @param gas_gamma Adiabatic index.
 * @param idx Index of the cell.
 * @param xc Center of the cell.
 * @param q On output, conserved variables of the cell.
 */
static void
smooth_state(double gas_gamma, const int *idx, const double *xc, double *q)
{
  double rho = 1.0 + 0.2 * sin(2.0 * M_PI * xc[0]) * cos(2.0 * M_PI * xc[1]);
  double pr = 1.0 + 0.1 * cos(2.0 * M_PI * xc[0]);
  double vel[3] = {
    0.3 + 0.1 * cos(2.0 * M_PI * xc[0]) + 0.05 * sin(2.0 * M_PI * xc[1]),
    0.2 * cos(2.0 * M_PI * xc[0]), 0.1
  };
  q[0] = rho;
  for (int i = 0; i < 3; ++i) {
    q[1 + i] = rho * vel[i];
  }
  q[4] = pr / (gas_gamma - 1.0) + 0.5 * rho * (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]);
}

/**
 * Set a state that is constant on blocks of 4 x 4 cells, with large jumps of density, pressure
 * and velocity between the blocks. Some jumps lie on the periodic edges and corners of the grid.
 * The second-order update moves cells out of the invariant domain.
 *
 * @param gas_gamma Adiabatic index.
 * @param idx Index of the cell.
 * @param xc Center of the cell.
 * @param q On output, conserved variables of the cell.
 */
static void
blocks_state(double gas_gamma, const int *idx, const double *xc, double *q)
{
  // pseudo-random numbers in (0, 1), one set per block
  double r[4];
  int seed = 1 + (idx[0] - 1) / 4 + 6 * ((idx[1] - 1) / 4);
  for (int i = 0; i < 4; ++i) {
    double s = 1e3 * sin(12.9898 * seed + 78.233 * i);
    r[i] = s - floor(s);
  }
  double rho = pow(10.0, 3.0 * r[0] - 2.0), pr = pow(10.0, 5.0 * r[1] - 4.0);
  double u = 6.0 * (r[2] - 0.5), v = 6.0 * (r[3] - 0.5);
  q[0] = rho;
  q[1] = rho * u;
  q[2] = rho * v;
  q[3] = 0.0;
  q[4] = pr / (gas_gamma - 1.0) + 0.5 * rho * (u * u + v * v);
}

/**
 * Allocate a zeroed array on the host or on the device.
 *
 * @param use_gpu Allocate on the device.
 * @param ncomp Number of components.
 * @param size Number of cells.
 * @return New array.
 */
static struct gkyl_array *
wp_mkarr(bool use_gpu, int ncomp, long size)
{
  struct gkyl_array *arr = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size) :
                                     gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  gkyl_array_clear(arr, 0.0);
  return arr;
}

/**
 * Fill the ghost cells of the periodic directions. The ghost cells beyond a physical boundary
 * keep their state.
 *
 * @param p Test problem.
 * @param q Array to fill.
 */
static void
wp_prob_sync(const struct wp_prob *p, struct gkyl_array *q)
{
  gkyl_comm_array_per_sync(p->comm, &p->range, &p->range_ext, p->num_sync_dirs, p->sync_dirs, q);
}

/**
 * Fill the x ghost cells of the host state with the mirror image of the cells if the x edges are
 * walls. The faces of constant x of the maps of these tests are normal to x, so the image has
 * the opposite x momentum.
 *
 * @param p Test problem.
 */
static void
wp_prob_fill_walls(struct wp_prob *p)
{
  if (!p->is_wall_edge) {
    return;
  }
  int nx = p->grid.cells[0];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &p->range_ext);
  while (gkyl_range_iter_next(&iter)) {
    int i = iter.idx[0];
    if (i < 1 || i > nx) {
      int idx_image[2] = {i < 1 ? 1 - i : 2 * nx + 1 - i, iter.idx[1]};
      double *q = gkyl_array_fetch(p->q_host, gkyl_range_idx(&p->range_ext, iter.idx));
      const double *q_image =
        gkyl_array_cfetch(p->q_host, gkyl_range_idx(&p->range_ext, idx_image));
      for (int m = 0; m < 5; ++m) {
        q[m] = m == 1 ? -q_image[m] : q_image[m];
      }
    }
  }
}

/**
 * Create a test problem.
 *
 * @param p On output, test problem.
 * @param inp Inputs of the problem.
 */
static void
wp_prob_init(struct wp_prob *p, const struct wp_prob_inp *inp)
{
  double gas_gamma = 1.4;
  p->use_gpu = inp->use_gpu;
  p->num_sync_dirs = inp->is_physical_edge ? 1 : 2;
  p->sync_dirs[0] = inp->is_physical_edge ? 1 : 0;
  p->sync_dirs[1] = 1;
  p->is_wall_edge = inp->is_wall_edge;
  gkyl_rect_grid_init(&p->grid, 2, (double[]){0.0, 0.0}, (double[]){1.0, 1.0}, inp->cells);
  gkyl_create_grid_ranges(&p->grid, (int[]){2, 2}, &p->range_ext, &p->range);
  p->decomp = gkyl_rect_decomp_new_from_cuts(2, (int[]){1, 1}, &p->range);
  p->comm =
    gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){.decomp = p->decomp, .use_gpu = p->use_gpu});

  p->euler = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = gas_gamma,
    .rp_type = inp->rp_type,
    .use_gpu = p->use_gpu,
  });

  // The geometry holds one more layer of cells than the extended range on the upper side.
  struct gkyl_range range_geom;
  gkyl_range_init(
    &range_geom, 2, p->range_ext.lower,
    (int[]){p->range_ext.upper[0] + 1, p->range_ext.upper[1] + 1}
  );
  p->geom = gkyl_wave_geom_new(&p->grid, &range_geom, inp->mapc2p, 0, p->use_gpu);
  p->geom_host = gkyl_wave_geom_new(&p->grid, &range_geom, inp->mapc2p, 0, false);

  for (int d = 0; d < 2; ++d) {
    struct gkyl_wave_prop_inp slvr_inp = {
      .grid = &p->grid,
      .equation = p->euler,
      .limiter = GKYL_MONOTONIZED_CENTERED,
      .num_up_dirs = 1,
      .update_dirs = {d},
      .cfl = 0.95,
      .check_inv_domain = inp->check_inv_domain,
      .update_range = inp->no_comm ? 0 : &p->range,
      .update_range_ext = inp->no_comm ? 0 : &p->range_ext,
      .num_periodic_dir = inp->is_physical_edge && d == 0 ? 0 : 1,
      .periodic_dirs = {d},
      .is_geom_varying = inp->is_geom_varying,
      .geom = p->geom,
      .comm = inp->no_comm ? 0 : p->comm,
      .use_gpu = p->use_gpu,
      .fuse_cell_update = inp->fuse_cell_update,
      .work_src = d > 0 ? p->slvr[0] : 0,
    };
    slvr_inp.is_physical_edge[0][0] = slvr_inp.is_physical_edge[0][1] = inp->is_physical_edge;
    slvr_inp.is_wall_edge[0][0] = slvr_inp.is_wall_edge[0][1] = inp->is_wall_edge;
    p->slvr[d] = gkyl_wave_prop_new(&slvr_inp);
  }

  p->q_host = wp_mkarr(false, 5, p->range_ext.volume);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &p->range_ext);
  while (gkyl_range_iter_next(&iter)) {
    double xc[2];
    gkyl_rect_grid_cell_center(&p->grid, iter.idx, xc);
    inp->state(
      gas_gamma, iter.idx, xc, gkyl_array_fetch(p->q_host, gkyl_range_idx(&p->range_ext, iter.idx))
    );
  }

  wp_prob_fill_walls(p);

  p->q = wp_mkarr(p->use_gpu, 5, p->range_ext.volume);
  p->qnew = wp_mkarr(p->use_gpu, 5, p->range_ext.volume);
  p->phi = wp_mkarr(p->use_gpu, 1, p->range_ext.volume);
  gkyl_array_clear(p->phi, 1.0);
  gkyl_array_copy(p->q, p->q_host);
  wp_prob_sync(p, p->q);
  gkyl_array_copy(p->q_host, p->q);
}

/**
 * Run one sweep. On success, the updated state replaces the state, with its periodic and wall
 * ghost cells filled.
 *
 * @param p Test problem.
 * @param d Direction of the sweep.
 * @param dt Time step.
 * @return Status of the updater.
 */
static struct gkyl_wave_prop_status
wp_prob_sweep(struct wp_prob *p, int d, double dt)
{
  struct gkyl_wave_prop_status status =
    gkyl_wave_prop_advance(p->slvr[d], 0.0, dt, &p->range, p->phi, p->q, p->qnew);
  if (status.success) {
    gkyl_array_copy_range(p->q, p->qnew, &p->range);
    wp_prob_sync(p, p->q);
  }
  gkyl_array_copy(p->q_host, p->q);
  if (status.success && p->is_wall_edge) {
    wp_prob_fill_walls(p);
    gkyl_array_copy(p->q, p->q_host);
  }
  return status;
}

/**
 * Run sweeps in the order x, y, y, x with a fixed time step.
 *
 * @param p Test problem.
 * @param num_sweeps Number of sweeps.
 * @param dt Time step of a sweep.
 * @return Number of cells that took the low-order update, summed over the sweeps, or -1 if a
 *   sweep rejects the time step.
 */
static long
wp_prob_advance(struct wp_prob *p, int num_sweeps, double dt)
{
  for (int n = 0; n < num_sweeps; ++n) {
    int d = n % 4 == 0 || n % 4 == 3 ? 0 : 1;
    if (!wp_prob_sweep(p, d, dt).success) {
      return -1;
    }
  }
  return gkyl_wave_prop_stats(p->slvr[0]).n_bad_cells +
         gkyl_wave_prop_stats(p->slvr[1]).n_bad_cells;
}

/**
 * Release a test problem.
 *
 * @param p Test problem.
 */
static void
wp_prob_release(struct wp_prob *p)
{
  for (int d = 0; d < 2; ++d) {
    gkyl_wave_prop_release(p->slvr[d]);
  }
  gkyl_wave_geom_release(p->geom);
  gkyl_wave_geom_release(p->geom_host);
  gkyl_wv_eqn_release(p->euler);
  gkyl_array_release(p->q);
  gkyl_array_release(p->qnew);
  gkyl_array_release(p->phi);
  gkyl_array_release(p->q_host);
  gkyl_comm_release(p->comm);
  gkyl_rect_decomp_release(p->decomp);
}

/**
 * Sum the conserved variables times the cell volumes over the cells.
 *
 * @param p Test problem.
 * @param sum On output, sums of the five components.
 * @param mag On output, sums of the magnitudes of the five components.
 */
static void
wp_prob_sums(const struct wp_prob *p, double *sum, double *mag)
{
  for (int m = 0; m < 5; ++m) {
    sum[m] = mag[m] = 0.0;
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &p->range);
  while (gkyl_range_iter_next(&iter)) {
    double kappa = gkyl_wave_geom_get(p->geom_host, iter.idx)->kappa;
    const double *q = gkyl_array_cfetch(p->q_host, gkyl_range_idx(&p->range_ext, iter.idx));
    for (int m = 0; m < 5; ++m) {
      sum[m] += kappa * q[m];
      mag[m] += kappa * fabs(q[m]);
    }
  }
}

/**
 * Count the cells whose density or pressure is not positive.
 *
 * @param p Test problem.
 * @return Number of such cells.
 */
static long
wp_prob_num_bad_states(const struct wp_prob *p)
{
  long num_bad = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &p->range);
  while (gkyl_range_iter_next(&iter)) {
    const double *q = gkyl_array_cfetch(p->q_host, gkyl_range_idx(&p->range_ext, iter.idx));
    double internal = q[4] - 0.5 * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / q[0];
    num_bad += !(q[0] > 0.0 && internal > 0.0);
  }
  return num_bad;
}

/**
 * Compare the states of two problems.
 *
 * @param p0 First problem.
 * @param p1 Second problem.
 * @param num_diff On output, number of components that differ. May be NULL.
 * @return Largest difference over the cells, divided by the largest magnitude of the state of p0.
 */
static double
wp_prob_diff(const struct wp_prob *p0, const struct wp_prob *p1, long *num_diff)
{
  double diff = 0.0, mag = 0.0;
  long ndiff = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &p0->range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&p0->range_ext, iter.idx);
    const double *q0 = gkyl_array_cfetch(p0->q_host, loc), *q1 = gkyl_array_cfetch(p1->q_host, loc);
    for (int m = 0; m < 5; ++m) {
      diff = fmax(diff, fabs(q0[m] - q1[m]));
      mag = fmax(mag, fabs(q0[m]));
      ndiff += q0[m] != q1[m];
    }
  }
  if (num_diff) {
    *num_diff = ndiff;
  }
  return diff / mag;
}

/**
 * Check conservation on a periodic grid with cells that take the low-order update, some of them
 * next to the periodic edges. Both cells of a face see the same flux, and so do both copies of
 * a face on a periodic edge, so the sums of the conserved variables stay the same. The final
 * states have positive density and pressure.
 *
 * @param use_gpu Run on the device.
 * @param mapc2p Map, or 0 for a uniform grid.
 */
static void
periodic_conservation(bool use_gpu, evalf_t mapc2p)
{
  struct wp_prob p;
  wp_prob_init(
    &p,
    &(struct wp_prob_inp){
      .use_gpu = use_gpu,
      .cells = {24, 32},
      .mapc2p = mapc2p,
      .rp_type = WV_EULER_RP_ROE,
      .is_geom_varying = mapc2p != 0,
      .check_inv_domain = true,
      .state = blocks_state,
    }
  );

  double sum0[5], sum1[5], mag[5];
  wp_prob_sums(&p, sum0, mag);
  long num_bad = wp_prob_advance(&p, 24, 1.5e-4);
  wp_prob_sums(&p, sum1, mag);
  TEST_CHECK(num_bad > 0);
  TEST_MSG("cells that took the update of low order: %ld", num_bad);
  for (int m = 0; m < 5; ++m) {
    double scale = mag[m > 0 && m < 4 ? 1 : m];
    TEST_CHECK(fabs(sum1[m] - sum0[m]) < 1e-13 * scale);
    TEST_MSG("component %d: change %g of %g", m, sum1[m] - sum0[m], scale);
  }
  TEST_CHECK(wp_prob_num_bad_states(&p) == 0);
  wp_prob_release(&p);
}

static void
test_periodic_conservation(void)
{
  periodic_conservation(false, 0);
}

static void
test_periodic_conservation_mapped(void)
{
  periodic_conservation(false, wavy_mapc2p);
}

/**
 * An updater without ranges and without a communicator cannot send its flags across a periodic
 * edge. The copy of a face on the other edge keeps the high-order flux, and the sums change.
 */
static void
test_periodic_conservation_no_comm(void)
{
  struct wp_prob p;
  wp_prob_init(
    &p,
    &(struct wp_prob_inp){
      .cells = {24, 32},
      .rp_type = WV_EULER_RP_ROE,
      .check_inv_domain = true,
      .no_comm = true,
      .state = blocks_state,
    }
  );
  double sum0[5], sum1[5], mag[5];
  wp_prob_sums(&p, sum0, mag);
  long num_bad = wp_prob_advance(&p, 24, 1.5e-4);
  wp_prob_sums(&p, sum1, mag);
  TEST_CHECK(num_bad > 0);
  TEST_CHECK(fabs(sum1[0] - sum0[0]) > 1e-10 * mag[0]);
  TEST_MSG("density: change %g of %g", sum1[0] - sum0[0], mag[0]);
  wp_prob_release(&p);
}

/**
 * A NULL mask gives the update of a mask of ones, bit for bit.
 */
static void
test_no_mask(void)
{
  struct wp_prob p[2];
  for (int i = 0; i < 2; ++i) {
    wp_prob_init(
      &p[i],
      &(struct wp_prob_inp){
        .cells = {16, 8},
        .rp_type = WV_EULER_RP_ROE,
        .check_inv_domain = true,
        .state = smooth_state,
      }
    );
  }
  for (int d = 0; d < 2; ++d) {
    wp_prob_sweep(&p[0], d, 0.01);
    struct gkyl_wave_prop_status status =
      gkyl_wave_prop_advance(p[1].slvr[d], 0.0, 0.01, &p[1].range, 0, p[1].q, p[1].qnew);
    TEST_CHECK(status.success);
    gkyl_array_copy_range(p[1].q, p[1].qnew, &p[1].range);
    wp_prob_sync(&p[1], p[1].q);
    gkyl_array_copy(p[1].q_host, p[1].q);
  }
  long num_diff = 0;
  wp_prob_diff(&p[0], &p[1], &num_diff);
  TEST_CHECK(num_diff == 0);
  wp_prob_release(&p[0]);
  wp_prob_release(&p[1]);
}

static const enum gkyl_wv_euler_rp rp_types[4] = {
  WV_EULER_RP_ROE, WV_EULER_RP_HLLC, WV_EULER_RP_HLL, WV_EULER_RP_LAX
};

/**
 * On a uniform grid the geometry terms are zero. The update with is_geom_varying equals the
 * update without it, bit for bit, for each Riemann solver.
 */
static void
test_geom_terms_uniform_geometry(void)
{
  for (int r = 0; r < 4; ++r) {
    struct wp_prob p[2];
    for (int v = 0; v < 2; ++v) {
      wp_prob_init(
        &p[v],
        &(struct wp_prob_inp){
          .cells = {16, 8},
          .rp_type = rp_types[r],
          .is_geom_varying = v == 0,
          .state = smooth_state,
        }
      );
      TEST_CHECK(wp_prob_advance(&p[v], 4, 0.01) == 0);
    }
    long num_diff = 0;
    wp_prob_diff(&p[0], &p[1], &num_diff);
    TEST_CHECK(num_diff == 0);
    TEST_MSG("solver %d: components that differ: %ld", r, num_diff);
    wp_prob_release(&p[0]);
    wp_prob_release(&p[1]);
  }
}

/**
 * On a mapped grid with is_geom_varying, the update of a cell is the difference of the fluxes of
 * its two faces. The sums of the conserved variables times the cell volumes stay the same for
 * each Riemann solver, with the geometry terms in the second-order correction. Without the flag,
 * the fluctuations alone update the cells and the sums change.
 */
static void
test_geom_terms_conservation(void)
{
  for (int r = 0; r < 4; ++r) {
    for (int v = 0; v < 2; ++v) {
      struct wp_prob p;
      wp_prob_init(
        &p,
        &(struct wp_prob_inp){
          .cells = {16, 12},
          .mapc2p = wavy_mapc2p,
          .rp_type = rp_types[r],
          .is_geom_varying = v == 0,
          .state = smooth_state,
        }
      );
      double sum0[5], sum1[5], mag[5];
      wp_prob_sums(&p, sum0, mag);
      TEST_CHECK(wp_prob_advance(&p, 4, 0.01) == 0);
      wp_prob_sums(&p, sum1, mag);
      // density and energy (the momentum has the same scale as the density here)
      for (int m = 0; m < 5; m += 4) {
        if (v == 0) {
          TEST_CHECK(fabs(sum1[m] - sum0[m]) < 1.0e-13 * mag[m]);
        } else {
          TEST_CHECK(fabs(sum1[m] - sum0[m]) > 1.0e-8 * mag[m]);
        }
        TEST_MSG(
          "solver %d component %d, flag %d: change %g of %g", r, m, v == 0, sum1[m] - sum0[m],
          mag[m]
        );
      }
      wp_prob_release(&p);
    }
  }
}

/**
 * The geometry of the grid ends at the faces of its physical boundaries. With physical
 * boundaries at the x edges, two maps that agree up to these faces and differ beyond them give
 * the same update, bit for bit, for each Riemann solver. With periodic x edges, the geometry of
 * the ghost cells enters the geometry terms and the updates differ.
 */
static void
test_geom_terms_physical_edge(void)
{
  for (int e = 0; e < 2; ++e) {
    bool is_physical_edge = e == 0;
    for (int r = 0; r < 4; ++r) {
      struct wp_prob p[2];
      for (int i = 0; i < 2; ++i) {
        wp_prob_init(
          &p[i],
          &(struct wp_prob_inp){
            .cells = {16, 8},
            .mapc2p = i == 0 ? sheared_mapc2p : sheared_mapc2p_beyond,
            .rp_type = rp_types[r],
            .is_geom_varying = true,
            .is_physical_edge = is_physical_edge,
            .state = smooth_state,
          }
        );
        struct gkyl_wave_prop_status status = gkyl_wave_prop_advance(
          p[i].slvr[0], 0.0, 0.2 * p[i].grid.dx[0], &p[i].range, p[i].phi, p[i].q, p[i].qnew
        );
        TEST_CHECK(status.success);
        gkyl_array_copy_range(p[i].q_host, p[i].qnew, &p[i].range);
      }
      long num_diff = 0;
      wp_prob_diff(&p[0], &p[1], &num_diff);
      TEST_CHECK(is_physical_edge ? num_diff == 0 : num_diff > 0);
      TEST_MSG(
        "solver %d, physical edges %d: components that differ: %ld", r, is_physical_edge, num_diff
      );
      wp_prob_release(&p[0]);
      wp_prob_release(&p[1]);
    }
  }
}

/**
 * On a mapped grid between two walls, no mass and no energy cross the walls. Their sums times
 * the cell volumes stay the same in a sweep across the walls, for each Riemann solver.
 */
static void
test_geom_terms_wall_conservation(void)
{
  for (int r = 0; r < 4; ++r) {
    struct wp_prob p;
    wp_prob_init(
      &p,
      &(struct wp_prob_inp){
        .cells = {16, 8},
        .mapc2p = sheared_mapc2p,
        .rp_type = rp_types[r],
        .is_geom_varying = true,
        .is_physical_edge = true,
        .is_wall_edge = true,
        .state = smooth_state,
      }
    );
    double sum0[5], sum1[5], mag[5];
    wp_prob_sums(&p, sum0, mag);
    struct gkyl_wave_prop_status status =
      gkyl_wave_prop_advance(p.slvr[0], 0.0, 0.2 * p.grid.dx[0], &p.range, p.phi, p.q, p.qnew);
    TEST_CHECK(status.success);
    gkyl_array_copy_range(p.q_host, p.qnew, &p.range);
    wp_prob_sums(&p, sum1, mag);
    for (int m = 0; m < 5; m += 4) {
      TEST_CHECK(fabs(sum1[m] - sum0[m]) < 1.0e-13 * mag[m]);
      TEST_MSG("solver %d component %d: change %g of %g", r, m, sum1[m] - sum0[m], mag[m]);
    }
    wp_prob_release(&p);
  }
}

/**
 * Check that the updater rejects a time step that is too long and suggests a smaller time step
 * that succeeds.
 *
 * @param use_gpu Run on the device.
 * @param mapc2p Map, or 0 for a uniform grid.
 * @param fuse_cell_update The device uses the fused cell update.
 * @param dt_suggested On output, suggested time step of each direction.
 */
static void
cfl_failure(bool use_gpu, evalf_t mapc2p, bool fuse_cell_update, double *dt_suggested)
{
  struct wp_prob p;
  wp_prob_init(
    &p,
    &(struct wp_prob_inp){
      .use_gpu = use_gpu,
      .cells = {16, 12},
      .mapc2p = mapc2p,
      .rp_type = WV_EULER_RP_ROE,
      .is_geom_varying = mapc2p != 0,
      .check_inv_domain = true,
      .fuse_cell_update = fuse_cell_update,
      .state = smooth_state,
    }
  );
  for (int d = 0; d < 2; ++d) {
    struct gkyl_wave_prop_status status = wp_prob_sweep(&p, d, 0.2);
    TEST_CHECK(!status.success);
    TEST_CHECK(status.dt_suggested < 0.2);
    dt_suggested[d] = status.dt_suggested;
    // the suggested time step succeeds
    TEST_CHECK(wp_prob_sweep(&p, d, status.dt_suggested).success);
  }
  wp_prob_release(&p);
}

static void
test_cfl_failure(void)
{
  double dt_suggested[2];
  cfl_failure(false, wavy_mapc2p, false, dt_suggested);
}

#ifdef GKYL_HAVE_CUDA

/**
 * Check that the device update matches the host update up to round-off, with the same count of
 * cells that took the low-order update. On a periodic grid and between walls the device update
 * conserves mass and energy.
 *
 * @param mapc2p Map, or 0 for a uniform grid.
 * @param rp_type Riemann solver.
 * @param is_physical_edge The x edges are physical boundaries.
 * @param is_wall_edge The x edges are walls.
 * @param state Function that sets the state of a cell.
 * @param num_sweeps Number of sweeps.
 * @param dt Time step of a sweep.
 * @param has_bad_cells Expect cells that take the low-order update.
 * @param tol Largest difference of host and device, relative to the largest component.
 * @param fuse_cell_update The device uses the fused cell update.
 */
static void
dev_matches_host_with(
  evalf_t mapc2p, enum gkyl_wv_euler_rp rp_type, bool is_physical_edge, bool is_wall_edge,
  void (*state)(double gas_gamma, const int *idx, const double *xc, double *q), int num_sweeps,
  double dt, bool has_bad_cells, double tol, bool fuse_cell_update
)
{
  struct wp_prob p[2];
  long num_bad[2];
  double sum0[5], sum1[5], mag[5];
  for (int i = 0; i < 2; ++i) {
    wp_prob_init(
      &p[i],
      &(struct wp_prob_inp){
        .use_gpu = i == 1,
        .cells = {24, 32},
        .mapc2p = mapc2p,
        .rp_type = rp_type,
        .is_geom_varying = mapc2p != 0,
        .is_physical_edge = is_physical_edge,
        .is_wall_edge = is_wall_edge,
        .check_inv_domain = true,
        .fuse_cell_update = fuse_cell_update,
        .state = state,
      }
    );
    wp_prob_sums(&p[i], sum0, mag);
    num_bad[i] = wp_prob_advance(&p[i], num_sweeps, dt);
    wp_prob_sums(&p[i], sum1, mag);
  }
  TEST_CHECK(has_bad_cells ? num_bad[0] > 0 : num_bad[0] == 0);
  TEST_CHECK(num_bad[0] == num_bad[1]);
  TEST_MSG("cells that took the update of low order: host %ld, device %ld", num_bad[0], num_bad[1]);
  double diff = wp_prob_diff(&p[0], &p[1], 0);
  TEST_CHECK(diff < tol);
  TEST_MSG("largest relative difference of host and device: %g", diff);
  // sum0 and sum1 hold the sums of the device problem
  for (int m = 0; m < (is_physical_edge && !is_wall_edge ? 0 : 5); m += 4) {
    TEST_CHECK(fabs(sum1[m] - sum0[m]) < 1e-13 * mag[m]);
    TEST_MSG("device, component %d: change %g of %g", m, sum1[m] - sum0[m], mag[m]);
  }
  wp_prob_release(&p[0]);
  wp_prob_release(&p[1]);
}

/**
 * Check the device update that stores the faces against the host update (see
 * dev_matches_host_with).
 *
 * @param mapc2p Map, or 0 for a uniform grid.
 * @param rp_type Riemann solver.
 * @param is_physical_edge The x edges are physical boundaries.
 * @param is_wall_edge The x edges are walls.
 * @param state Function that sets the state of a cell.
 * @param num_sweeps Number of sweeps.
 * @param dt Time step of a sweep.
 * @param has_bad_cells Expect cells that take the low-order update.
 * @param tol Largest difference of host and device, relative to the largest component.
 */
static void
dev_matches_host(
  evalf_t mapc2p, enum gkyl_wv_euler_rp rp_type, bool is_physical_edge, bool is_wall_edge,
  void (*state)(double gas_gamma, const int *idx, const double *xc, double *q), int num_sweeps,
  double dt, bool has_bad_cells, double tol
)
{
  dev_matches_host_with(
    mapc2p, rp_type, is_physical_edge, is_wall_edge, state, num_sweeps, dt, has_bad_cells, tol,
    false
  );
}

static void
test_dev_matches_host(void)
{
  dev_matches_host(0, WV_EULER_RP_ROE, false, false, smooth_state, 8, 0.004, false, 1e-11);
  dev_matches_host(0, WV_EULER_RP_HLLC, false, false, smooth_state, 8, 0.004, false, 1e-11);
  dev_matches_host(0, WV_EULER_RP_LAX, false, false, smooth_state, 8, 0.004, false, 1e-11);
  dev_matches_host(0, WV_EULER_RP_HLL, false, false, smooth_state, 8, 0.004, false, 1e-11);
}

static void
test_dev_matches_host_mapped(void)
{
  dev_matches_host(wavy_mapc2p, WV_EULER_RP_ROE, false, false, smooth_state, 8, 0.004, false, 1e-11);
  dev_matches_host(
    wavy_mapc2p, WV_EULER_RP_HLLC, false, false, smooth_state, 8, 0.004, false, 1e-11
  );
  dev_matches_host(wavy_mapc2p, WV_EULER_RP_LAX, false, false, smooth_state, 8, 0.004, false, 1e-11);
  dev_matches_host(wavy_mapc2p, WV_EULER_RP_HLL, false, false, smooth_state, 8, 0.004, false, 1e-11);
}

// On a mapped grid the x edges are physical boundaries, open or walls. The device update gives
// the faces and the cells beyond them the geometry of the edge, as the host update does.
// The state with blocks has cells with a pressure below 1e-5 of the energy density, which
// amplify the round-off differences of host and device. The two agree within 2e-16 after the
// first sweep.
static void
test_dev_matches_host_edges(void)
{
  dev_matches_host(
    rippled_mapc2p, WV_EULER_RP_ROE, true, false, smooth_state, 8, 0.004, false, 1e-11
  );
  dev_matches_host(
    rippled_mapc2p, WV_EULER_RP_HLLC, true, false, smooth_state, 8, 0.004, false, 1e-11
  );
  dev_matches_host(
    rippled_mapc2p, WV_EULER_RP_ROE, true, true, smooth_state, 8, 0.004, false, 1e-11
  );
  dev_matches_host(
    rippled_mapc2p, WV_EULER_RP_HLLC, true, true, smooth_state, 8, 0.004, false, 1e-11
  );
  dev_matches_host(
    rippled_mapc2p, WV_EULER_RP_ROE, true, false, blocks_state, 24, 1.5e-4, true, 1e-10
  );
  dev_matches_host(
    rippled_mapc2p, WV_EULER_RP_ROE, true, true, blocks_state, 24, 1.5e-4, true, 1e-10
  );
  dev_matches_host(
    rippled_mapc2p, WV_EULER_RP_ROE, true, false, blocks_state, 1, 1.5e-4, true, 1e-14
  );
  dev_matches_host(
    rippled_mapc2p, WV_EULER_RP_ROE, true, true, blocks_state, 1, 1.5e-4, true, 1e-14
  );
}

static void
test_dev_matches_host_low_order(void)
{
  dev_matches_host(0, WV_EULER_RP_ROE, false, false, blocks_state, 24, 1.5e-4, true, 1e-11);
  dev_matches_host(
    wavy_mapc2p, WV_EULER_RP_ROE, false, false, blocks_state, 24, 1.5e-4, true, 1e-11
  );
}

static void
test_dev_periodic_conservation(void)
{
  periodic_conservation(true, 0);
  periodic_conservation(true, wavy_mapc2p);
}

static void
test_dev_cfl_failure(void)
{
  double dt_host[2], dt_dev[2];
  cfl_failure(false, wavy_mapc2p, false, dt_host);
  cfl_failure(true, wavy_mapc2p, false, dt_dev);
  for (int d = 0; d < 2; ++d) {
    TEST_CHECK(fabs(dt_host[d] - dt_dev[d]) < 1e-12 * dt_host[d]);
    TEST_MSG(
      "direction %d: time step suggested: host %.16g, device %.16g", d, dt_host[d], dt_dev[d]
    );
  }
}

/**
 * Check that the fused cell update gives the solution of the device update that stores the
 * faces, with the same count of cells that took the low-order update.
 *
 * @param rp_type Riemann solver.
 * @param state Function that sets the state of a cell.
 * @param num_sweeps Number of sweeps.
 * @param dt Time step of a sweep.
 * @param has_bad_cells Expect cells that take the low-order update.
 * @param tol Largest difference of the two updates, relative to the largest component.
 */
static void
dev_fused_matches_stored(
  enum gkyl_wv_euler_rp rp_type,
  void (*state)(double gas_gamma, const int *idx, const double *xc, double *q), int num_sweeps,
  double dt, bool has_bad_cells, double tol
)
{
  struct wp_prob p[2];
  long num_bad[2];
  for (int i = 0; i < 2; ++i) {
    wp_prob_init(
      &p[i],
      &(struct wp_prob_inp){
        .use_gpu = true,
        .cells = {24, 32},
        .rp_type = rp_type,
        .check_inv_domain = true,
        .fuse_cell_update = i == 1,
        .state = state,
      }
    );
    num_bad[i] = wp_prob_advance(&p[i], num_sweeps, dt);
  }
  TEST_CHECK(has_bad_cells ? num_bad[0] > 0 : num_bad[0] == 0);
  TEST_CHECK(num_bad[0] == num_bad[1]);
  TEST_MSG("cells that took the update of low order: stored %ld, fused %ld", num_bad[0], num_bad[1]);
  double diff = wp_prob_diff(&p[0], &p[1], 0);
  TEST_CHECK(diff < tol);
  TEST_MSG("largest relative difference of the two device updates: %g", diff);
  wp_prob_release(&p[0]);
  wp_prob_release(&p[1]);
}

static void
test_dev_fused_cell_update(void)
{
  for (int r = 0; r < 4; ++r) {
    dev_matches_host_with(0, rp_types[r], false, false, smooth_state, 8, 0.004, false, 1e-11, true);
    dev_fused_matches_stored(rp_types[r], smooth_state, 8, 0.004, false, 1e-14);
  }
  // Cells that take the low-order update. The state with blocks amplifies the round-off
  // differences over many sweeps, so the check of one sweep has the tight tolerance.
  dev_matches_host_with(
    0, WV_EULER_RP_ROE, false, false, blocks_state, 24, 1.5e-4, true, 1e-11, true
  );
  dev_fused_matches_stored(WV_EULER_RP_ROE, blocks_state, 1, 1.5e-4, true, 1e-14);
  dev_fused_matches_stored(WV_EULER_RP_ROE, blocks_state, 24, 1.5e-4, true, 1e-11);
  // an updater with a map stores the faces
  dev_matches_host_with(
    wavy_mapc2p, WV_EULER_RP_ROE, false, false, smooth_state, 8, 0.004, false, 1e-11, true
  );

  // a rejected time step
  double dt_host[2], dt_dev[2];
  cfl_failure(false, 0, false, dt_host);
  cfl_failure(true, 0, true, dt_dev);
  for (int d = 0; d < 2; ++d) {
    TEST_CHECK(fabs(dt_host[d] - dt_dev[d]) < 1e-12 * dt_host[d]);
    TEST_MSG(
      "direction %d: time step suggested: host %.16g, device %.16g", d, dt_host[d], dt_dev[d]
    );
  }
}

#endif

TEST_LIST = {
  {"periodic_conservation", test_periodic_conservation},
  {"periodic_conservation_mapped", test_periodic_conservation_mapped},
  {"periodic_conservation_no_comm", test_periodic_conservation_no_comm},
  {"no_mask", test_no_mask},
  {"geom_terms_uniform_geometry", test_geom_terms_uniform_geometry},
  {"geom_terms_conservation", test_geom_terms_conservation},
  {"geom_terms_physical_edge", test_geom_terms_physical_edge},
  {"geom_terms_wall_conservation", test_geom_terms_wall_conservation},
  {"cfl_failure", test_cfl_failure},
#ifdef GKYL_HAVE_CUDA
  {"dev_matches_host", test_dev_matches_host},
  {"dev_matches_host_mapped", test_dev_matches_host_mapped},
  {"dev_matches_host_edges", test_dev_matches_host_edges},
  {"dev_matches_host_low_order", test_dev_matches_host_low_order},
  {"dev_periodic_conservation", test_dev_periodic_conservation},
  {"dev_cfl_failure", test_dev_cfl_failure},
  {"dev_fused_cell_update", test_dev_fused_cell_update},
#endif
  {NULL, NULL}
};
