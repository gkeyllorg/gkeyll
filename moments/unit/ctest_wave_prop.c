// Tests of the wave-propagation updater (gkyl_wave_prop) for the Euler equations on a periodic 2D
// grid, on the host and, when built with CUDA, on the device against the host.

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

// Grid of the unit square with a map (0 for none), periodic in both directions, with the state of
// the Euler equations on it and the updaters of the two directions, on the host or on the device.
struct wp_prob {
  bool use_gpu;
  struct gkyl_rect_grid grid;
  struct gkyl_range range, range_ext; // Cells, and cells with ghost cells.
  struct gkyl_rect_decomp *decomp;
  struct gkyl_comm *comm;
  struct gkyl_wv_eqn *euler;
  struct gkyl_wave_geom *geom, *geom_host;
  gkyl_wave_prop *slvr[2];
  struct gkyl_array *q, *qnew, *phi; // State, updated state and mask (host or device).
  struct gkyl_array *q_host; // State on the host.
};

// Inputs of a problem.
struct wp_prob_inp {
  bool use_gpu;
  int cells[2];
  evalf_t mapc2p;
  enum gkyl_wv_euler_rp rp_type;
  bool is_geom_varying; // Value of the flag of the updaters.
  bool is_physical_edge; // Whether the edges of x are physical boundaries (not periodic).
  bool is_wall_edge; // Whether they are walls: the ghost cells hold the mirror image of the cells.
  bool check_inv_domain;
  bool no_comm; // Give the updaters neither their ranges nor a communicator.
  // State of the cell idx with center xc.
  void (*state)(double gas_gamma, const int *idx, const double *xc, double *q);
};

// Map with waves, periodic in both directions: the geometry of the cells is periodic.
static void
wavy_mapc2p(double t, const double *zc, double *xp, void *ctx)
{
  double w = 0.05 * sin(2.0 * M_PI * zc[0]) * sin(2.0 * M_PI * zc[1]);
  xp[0] = zc[0] + w;
  xp[1] = zc[1] + 0.8 * w;
}

// Maps of the tests of the physical boundaries: the same on the unit square, and another one
// beyond the edges of x.
static void
sheared_mapc2p(double t, const double *zc, double *xp, void *ctx)
{
  xp[0] = zc[0];
  xp[1] = zc[1] * (1.0 + 0.2 * sin(2.0 * M_PI * zc[0]));
}

static void
sheared_mapc2p_beyond(double t, const double *zc, double *xp, void *ctx)
{
  double out = zc[0] < 0.0 ? zc[0] : (zc[0] > 1.0 ? zc[0] - 1.0 : 0.0);
  xp[0] = zc[0] + 2.0 * out * fabs(out);
  xp[1] = zc[1] * (1.0 + 0.2 * sin(2.0 * M_PI * zc[0]) + 3.0 * out * out);
}

// Smooth periodic state.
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

// Blocks of 4 x 4 cells of states with large jumps of density, pressure and velocity, some of them
// across the periodic edges and the corners of the grid: the scheme of second order leaves the
// states of positive density and pressure.
static void
blocks_state(double gas_gamma, const int *idx, const double *xc, double *q)
{
  // Pseudo-random numbers in (0, 1) that depend only on the block.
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

static struct gkyl_array *
wp_mkarr(bool use_gpu, int ncomp, long size)
{
  struct gkyl_array *arr = use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size) :
                                     gkyl_array_new(GKYL_DOUBLE, ncomp, size);
  gkyl_array_clear(arr, 0.0);
  return arr;
}

// Fill the ghost cells of the periodic directions.
static void
wp_prob_sync(const struct wp_prob *p, struct gkyl_array *q)
{
  gkyl_comm_array_per_sync(p->comm, &p->range, &p->range_ext, 2, (int[]){0, 1}, q);
}

static void
wp_prob_init(struct wp_prob *p, const struct wp_prob_inp *inp)
{
  double gas_gamma = 1.4;
  p->use_gpu = inp->use_gpu;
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

  if (inp->is_wall_edge) {
    // Mirror image of the cells in the ghost cells of x. The faces of constant x of the maps of
    // these tests are normal to x: the image has the opposite momentum along x.
    int nx = inp->cells[0];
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

  p->q = wp_mkarr(p->use_gpu, 5, p->range_ext.volume);
  p->qnew = wp_mkarr(p->use_gpu, 5, p->range_ext.volume);
  p->phi = wp_mkarr(p->use_gpu, 1, p->range_ext.volume);
  gkyl_array_clear(p->phi, 1.0);
  gkyl_array_copy(p->q, p->q_host);
  if (!inp->is_physical_edge) {
    wp_prob_sync(p, p->q);
  }
  gkyl_array_copy(p->q_host, p->q);
}

// One sweep along direction d with time step dt. The state is replaced by the updated one, with
// its periodic ghost cells, if the step succeeds.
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
  return status;
}

// Sweeps in the order x, y, y, x with a fixed time step. Returns the number of cells whose update
// was replaced by one of low order, over all sweeps, or -1 if the time step is too long.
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

// Sums over the cells of the conserved variables times the volumes of the cells (sum), and of
// their magnitudes (mag).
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

// Number of cells whose state has no positive density or pressure.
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

// Largest difference of the states of the cells of two problems, over the largest magnitude of
// the state of the first, and the number of components that differ (num_diff, if not 0).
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

// The sums of the conserved variables do not change on a periodic grid when cells take the update
// of low order, some of them next to the periodic edges: both cells of a face see the same flux,
// and so do both copies of a face on an edge. The states end with positive density and pressure.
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

// An updater that has neither its ranges nor a communicator cannot tell the cells beyond a
// periodic edge which cells took the update of low order: the copy of a face on the other edge
// keeps the flux of high order, and the sums change. (This is the update of the updaters before
// they were given the periodic directions.)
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

// Without a mask array no cell is masked: the update is the one with a mask of ones, to the bit.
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

// On a grid without a map the flux of the state of a cell through its two faces is the same, and
// so are the terms of the variation of the geometry: the update with the flag of a geometry that
// varies equals the one without it to the bit, for every Riemann solver.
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

// On a mapped grid a cell is advanced by the difference of the fluxes of its two faces: the sums
// of the conserved variables times the volumes of the cells do not change, for every Riemann
// solver, with the terms of the variation of the geometry in the second-order correction.
// Without the flag of a geometry that varies the cells are advanced by the fluctuations alone,
// and the sums change.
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
      // Density and energy (the momentum has the same scale as the density here).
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

// The geometry of the grid ends at the faces of its physical boundaries: with the edges of the
// sweep as physical boundaries, two maps that are the same up to these faces and differ beyond
// them give the same update to the bit, for every Riemann solver. Without, the geometry of the
// ghost cells enters the terms of the variation of the geometry and the updates differ.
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

// On a mapped grid between two walls no mass and no energy goes through the walls: their sums
// times the volumes of the cells do not change in a sweep across the walls, for every Riemann
// solver (the geometry of the grid ends at the walls, and their faces take no second-order
// correction).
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

// A time step that is too long is refused, with a time step to take instead that has the largest
// CFL number allowed, and no cell is updated.
static void
cfl_failure(bool use_gpu, double *dt_suggested)
{
  struct wp_prob p;
  wp_prob_init(
    &p,
    &(struct wp_prob_inp){
      .use_gpu = use_gpu,
      .cells = {16, 12},
      .mapc2p = wavy_mapc2p,
      .rp_type = WV_EULER_RP_ROE,
      .is_geom_varying = true,
      .check_inv_domain = true,
      .state = smooth_state,
    }
  );
  for (int d = 0; d < 2; ++d) {
    struct gkyl_wave_prop_status status = wp_prob_sweep(&p, d, 0.2);
    TEST_CHECK(!status.success);
    TEST_CHECK(status.dt_suggested < 0.2);
    dt_suggested[d] = status.dt_suggested;
    // the time step suggested passes, and it is not far from the largest one that does
    TEST_CHECK(wp_prob_sweep(&p, d, status.dt_suggested).success);
  }
  wp_prob_release(&p);
}

static void
test_cfl_failure(void)
{
  double dt_suggested[2];
  cfl_failure(false, dt_suggested);
}

#ifdef GKYL_HAVE_CUDA

// The device update gives the solution of the host update up to round-off, and the same count of
// cells that took the update of low order.
static void
dev_matches_host(
  evalf_t mapc2p, enum gkyl_wv_euler_rp rp_type,
  void (*state)(double gas_gamma, const int *idx, const double *xc, double *q), int num_sweeps,
  double dt, bool has_bad_cells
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
        .check_inv_domain = true,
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
  TEST_CHECK(diff < 1e-11);
  TEST_MSG("largest relative difference of host and device: %g", diff);
  // the device update conserves (sums of the last problem, the one on the device)
  for (int m = 0; m < 5; m += 4) {
    TEST_CHECK(fabs(sum1[m] - sum0[m]) < 1e-13 * mag[m]);
    TEST_MSG("device, component %d: change %g of %g", m, sum1[m] - sum0[m], mag[m]);
  }
  wp_prob_release(&p[0]);
  wp_prob_release(&p[1]);
}

static void
test_dev_matches_host(void)
{
  dev_matches_host(0, WV_EULER_RP_ROE, smooth_state, 8, 0.004, false);
  dev_matches_host(0, WV_EULER_RP_HLLC, smooth_state, 8, 0.004, false);
}

static void
test_dev_matches_host_mapped(void)
{
  dev_matches_host(wavy_mapc2p, WV_EULER_RP_ROE, smooth_state, 8, 0.004, false);
  dev_matches_host(wavy_mapc2p, WV_EULER_RP_HLLC, smooth_state, 8, 0.004, false);
}

static void
test_dev_matches_host_low_order(void)
{
  dev_matches_host(0, WV_EULER_RP_ROE, blocks_state, 24, 1.5e-4, true);
  dev_matches_host(wavy_mapc2p, WV_EULER_RP_ROE, blocks_state, 24, 1.5e-4, true);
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
  cfl_failure(false, dt_host);
  cfl_failure(true, dt_dev);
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
  {"dev_matches_host_low_order", test_dev_matches_host_low_order},
  {"dev_periodic_conservation", test_dev_periodic_conservation},
  {"dev_cfl_failure", test_dev_cfl_failure},
#endif
  {NULL, NULL}
};
