#include <acutest.h>
#include <math.h>
#include <stdlib.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_vlasov.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_dg_vlasov_wall.h>
#include <gkyl_dg_vlasov_wall_priv.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_vlasov_velocity_map.h>

// Kinds of phase-space basis of the tests.
enum test_basis { TEST_SER, TEST_TENSOR, TEST_SER_HYBRID, TEST_TENSOR_HYBRID };

// Speed of a particle along a direction from its position (computational configuration-space
// coordinates) and its momenta.
typedef double (*speed_t)(const double *xc, int vdim, const double *mom, int dir, void *ctx);

// Array of doubles on the host or on the device.
static struct gkyl_array *
test_mkarr(bool use_gpu, long ncomp, long size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size) :
                   gkyl_array_new(GKYL_DOUBLE, ncomp, size);
}

// Equation of the tests: the flux through a face normal to a configuration-space direction is
// the speed along that direction times the distribution function on the side the particles
// leave, at the tensor Gauss-Legendre points of the face. Only the boundary surface term is set.
struct test_eqn {
  struct gkyl_dg_eqn eqn; // Base object.
  struct gkyl_basis basis; // Phase-space basis.
  struct gkyl_rect_grid grid; // Phase-space grid.
  int cdim; // Configuration-space directions.
  const struct gkyl_vlasov_velocity_map *vel_map; // Velocity map.
  speed_t speed; // Speed of a particle.
  void *speed_ctx; // Its context.
  int num_quad; // Gauss-Legendre points per direction of the face.
};

static void
test_eqn_free(const struct gkyl_ref_count *ref)
{
}

static double
test_eqn_boundary_surf(
  const struct gkyl_dg_eqn *eqn, int dir, const double *xcEdge, const double *xcSkin,
  const double *dxEdge, const double *dxSkin, const int *idxEdge, const int *idxSkin,
  const int edge, const double *qInEdge, const double *qInSkin, double *GKYL_RESTRICT qRhsOut
)
{
  const struct test_eqn *te = container_of(eqn, struct test_eqn, eqn);
  int pdim = te->basis.ndim, cdim = te->cdim, vdim = pdim - cdim, nq = te->num_quad;
  // The face is on the side of the skin cell away from the edge argument.
  int side = -edge;
  int num_nodes = 1;
  for (int d = 0; d < pdim - 1; ++d) {
    num_nodes *= nq;
  }
  for (int n = 0; n < num_nodes; ++n) {
    double z_skin[GKYL_MAX_DIM], z_edge[GKYL_MAX_DIM], weight = 1.0;
    int rem = n;
    for (int d = 0; d < pdim; ++d) {
      if (d == dir) {
        z_skin[d] = side;
        z_edge[d] = -side;
      } else {
        z_skin[d] = z_edge[d] = gkyl_gauss_ordinates[nq][rem % nq];
        weight *= gkyl_gauss_weights[nq][rem % nq];
        rem /= nq;
      }
    }
    double xc[3], vc[3], mom[3];
    for (int d = 0; d < cdim; ++d) {
      xc[d] = xcSkin[d] + 0.5 * dxSkin[d] * z_skin[d];
    }
    for (int b = 0; b < vdim; ++b) {
      vc[b] = xcSkin[cdim + b] + 0.5 * dxSkin[cdim + b] * z_skin[cdim + b];
    }
    gkyl_vlasov_velocity_map_eval_c2p(te->vel_map, vc, mom);
    // No particle crosses a face normal to a direction whose momentum the grid does not carry.
    double speed = dir < vdim ? te->speed(xc, vdim, mom, dir, te->speed_ctx) : 0.0;
    double f = speed * side > 0.0 ? te->basis.eval_expand(z_skin, qInSkin) :
                                    te->basis.eval_expand(z_edge, qInEdge);
    double basis_vals[GKYL_DG_VLASOV_WALL_MAX_BASIS];
    te->basis.eval(z_skin, basis_vals);
    for (int k = 0; k < te->basis.num_basis; ++k) {
      qRhsOut[k] += -side * (2.0 / dxSkin[dir]) * weight * speed * f * basis_vals[k];
    }
  }
  return 0.0;
}

// One setup of the tests: grid, basis, velocity map, equation and arrays.
struct test_setup {
  int cdim, vdim, pdim;
  struct gkyl_rect_grid grid, grid_vel;
  struct gkyl_range local, local_ext, local_vel, local_vel_ext;
  struct gkyl_basis basis, basis_vel;
  struct gkyl_vlasov_velocity_map *vel_map;
  struct test_eqn eqn;
  struct gkyl_array *f, *rhs;
};

// Input of a setup.
struct test_setup_inp {
  enum test_basis kind; // Basis.
  int poly_order; // Order of the basis (the hybrid bases have order 1).
  int cdim, vdim; // Dimensions.
  int conf_cells; // Cells per configuration-space direction.
  int vel_cells[3]; // Cells per velocity direction.
  double vel_lower[3], vel_upper[3]; // Extents of the computational velocity grid.
  evalf_t vmap[3]; // Velocity map of each direction (NULL: the identity).
  speed_t speed; // Speed of a particle.
  void *speed_ctx; // Its context.
};

static struct test_setup *
test_setup_new(const struct test_setup_inp *inp)
{
  struct test_setup *ts = gkyl_malloc(sizeof(*ts));
  int cdim = ts->cdim = inp->cdim, vdim = ts->vdim = inp->vdim, pdim = ts->pdim = cdim + vdim;
  double lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
  int cells[GKYL_MAX_DIM], ghost[GKYL_MAX_DIM] = {0}, ghost_vel[3] = {0};
  for (int d = 0; d < cdim; ++d) {
    lower[d] = 1.0 + 0.5 * d;
    upper[d] = 2.5 + 0.5 * d;
    cells[d] = inp->conf_cells;
    ghost[d] = 1;
  }
  for (int b = 0; b < vdim; ++b) {
    lower[cdim + b] = inp->vel_lower[b];
    upper[cdim + b] = inp->vel_upper[b];
    cells[cdim + b] = inp->vel_cells[b];
  }
  gkyl_rect_grid_init(&ts->grid, pdim, lower, upper, cells);
  gkyl_rect_grid_init(&ts->grid_vel, vdim, lower + cdim, upper + cdim, cells + cdim);
  gkyl_create_grid_ranges(&ts->grid, ghost, &ts->local_ext, &ts->local);
  gkyl_create_grid_ranges(&ts->grid_vel, ghost_vel, &ts->local_vel_ext, &ts->local_vel);

  switch (inp->kind) {
    case TEST_SER:
      gkyl_cart_modal_serendip(&ts->basis, pdim, inp->poly_order);
      gkyl_cart_modal_serendip(&ts->basis_vel, vdim, inp->poly_order);
      break;
    case TEST_TENSOR:
      gkyl_cart_modal_tensor(&ts->basis, pdim, inp->poly_order);
      gkyl_cart_modal_tensor(&ts->basis_vel, vdim, inp->poly_order);
      break;
    case TEST_SER_HYBRID:
      gkyl_cart_modal_ser_hybrid(&ts->basis, cdim, vdim);
      gkyl_cart_modal_serendip(&ts->basis_vel, vdim, 2);
      break;
    case TEST_TENSOR_HYBRID:
      gkyl_cart_modal_tensor_hybrid(&ts->basis, cdim, vdim);
      gkyl_cart_modal_tensor(&ts->basis_vel, vdim, 2);
      break;
  }

  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  for (int b = 0; b < vdim; ++b) {
    inp_vmap[b].eval_vmap = inp->vmap[b];
  }
  ts->vel_map = gkyl_vlasov_velocity_map_new(
    &ts->grid_vel, &ts->local_vel, &ts->basis_vel, inp_vmap, true, false
  );

  ts->eqn = (struct test_eqn){
    .basis = ts->basis,
    .grid = ts->grid,
    .cdim = cdim,
    .vel_map = ts->vel_map,
    .speed = inp->speed,
    .speed_ctx = inp->speed_ctx,
    .num_quad = 5,
  };
  ts->eqn.eqn.boundary_surf_term = test_eqn_boundary_surf;
  ts->eqn.eqn.ref_count = gkyl_ref_count_init(test_eqn_free);
  ts->eqn.eqn.on_dev = &ts->eqn.eqn;

  ts->f = gkyl_array_new(GKYL_DOUBLE, ts->basis.num_basis, ts->local_ext.volume);
  ts->rhs = gkyl_array_new(GKYL_DOUBLE, ts->basis.num_basis, ts->local_ext.volume);
  gkyl_array_clear(ts->f, 0.0);
  gkyl_array_clear(ts->rhs, 0.0);
  return ts;
}

static void
test_setup_release(struct test_setup *ts)
{
  gkyl_vlasov_velocity_map_release(ts->vel_map);
  gkyl_array_release(ts->f);
  gkyl_array_release(ts->rhs);
  gkyl_free(ts);
}

// Random coefficients in every cell of the local range (the ghost cells stay empty).
static void
test_setup_random(struct test_setup *ts)
{
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ts->local);
  while (gkyl_range_iter_next(&iter)) {
    double *f = gkyl_array_fetch(ts->f, gkyl_range_idx(&ts->local, iter.idx));
    for (int k = 0; k < ts->basis.num_basis; ++k) {
      f[k] = 2.0 * rand() / (double)RAND_MAX - 1.0;
    }
  }
}

// Boundary cells of the wall on edge e of direction dir.
static void
test_setup_skin(const struct test_setup *ts, int dir, int e, struct gkyl_range *skin)
{
  if (e == 0) {
    gkyl_range_shorten_from_above(skin, &ts->local, dir, 1);
  } else {
    gkyl_range_shorten_from_below(skin, &ts->local, dir, 1);
  }
}

// Boundary surface term of one boundary cell with a state beyond the wall.
static void
test_setup_term(
  const struct test_setup *ts, int dir, int e, const int *idx, const double *f_ghost, double *term
)
{
  int side = e == 0 ? -1 : 1, idx_ghost[GKYL_MAX_DIM];
  double xc[GKYL_MAX_DIM], xc_ghost[GKYL_MAX_DIM];
  for (int d = 0; d < ts->pdim; ++d) {
    idx_ghost[d] = idx[d];
  }
  idx_ghost[dir] += side;
  gkyl_rect_grid_cell_center(&ts->grid, idx, xc);
  gkyl_rect_grid_cell_center(&ts->grid, idx_ghost, xc_ghost);
  for (int k = 0; k < ts->basis.num_basis; ++k) {
    term[k] = 0.0;
  }
  ts->eqn.eqn.boundary_surf_term(
    &ts->eqn.eqn, dir, xc_ghost, xc, ts->grid.dx, ts->grid.dx, idx_ghost, idx, -side, f_ghost,
    gkyl_array_cfetch(ts->f, gkyl_range_idx(&ts->local, idx)), term
  );
}

// Updater of the wall on edge e of direction dir alone.
static struct gkyl_dg_vlasov_wall *
test_setup_wall(
  const struct test_setup *ts, int dir, int e, bool is_rel, gkyl_dg_vlasov_wall_point_t wall_point,
  void *ctx
)
{
  struct gkyl_dg_vlasov_wall_inp inp = {
    .phase_grid = &ts->grid,
    .phase_basis = &ts->basis,
    .cdim = ts->cdim,
    .phase_range = &ts->local,
    .equation = &ts->eqn.eqn,
    .vel_map = ts->vel_map,
    .is_rel = is_rel,
    .wall_point = wall_point,
    .wall_point_ctx = ctx,
  };
  inp.is_wall[dir][e] = true;
  return gkyl_dg_vlasov_wall_inew(&inp);
}

static double
speed_newton(const double *xc, int vdim, const double *mom, int dir, void *ctx)
{
  return mom[dir];
}

static double
speed_rel(const double *xc, int vdim, const double *mom, int dir, void *ctx)
{
  double mom_sq = 0.0;
  for (int b = 0; b < vdim; ++b) {
    mom_sq += mom[b] * mom[b];
  }
  return mom[dir] / sqrt(1.0 + mom_sq);
}

// A monotonic velocity map that is not odd.
static void
vmap_stretch(double t, const double *xn, double *fout, void *ctx)
{
  fout[0] = xn[0] + 0.15 * xn[0] * xn[0] * xn[0] + 0.1 * xn[0] * xn[0] + 0.05;
}

// The image of a momentum: applied twice it gives the momentum back, and it keeps the part of the
// Hamiltonian that depends on the momentum along the line, sqrt(1 + C + q^2) - V q or
// q^2 / 2 - V q.
void
test_image(void)
{
  srand(3);
  double worst_twice = 0.0, worst_energy = 0.0;
  for (int n = 0; n < 2000; ++n) {
    struct dg_vlasov_wall_line line = {
      .sqrt_a = 0.3 + 2.0 * rand() / (double)RAND_MAX,
      .b_over_a = 2.0 * rand() / (double)RAND_MAX - 1.0,
      .c = 3.0 * rand() / (double)RAND_MAX,
      .v = 1.8 * rand() / (double)RAND_MAX - 0.9,
      .is_rel = n % 2,
    };
    double mom = 8.0 * rand() / (double)RAND_MAX - 4.0;
    double mom_image = dg_vlasov_wall_image(&line, mom);
    double mom_twice = dg_vlasov_wall_image(&line, mom_image);
    double q = line.sqrt_a * (mom + line.b_over_a), qi = line.sqrt_a * (mom_image + line.b_over_a);
    double energy = line.is_rel ? sqrt(1.0 + line.c + q * q) - line.v * q :
                                  0.5 * q * q - line.v * q;
    double energy_image = line.is_rel ? sqrt(1.0 + line.c + qi * qi) - line.v * qi :
                                        0.5 * qi * qi - line.v * qi;
    double scale = 1.0 + fabs(q) + fabs(qi);
    worst_twice = fmax(worst_twice, fabs(mom_twice - mom) / scale);
    worst_energy = fmax(worst_energy, fabs(energy_image - energy) / (scale * scale));
    // The image moves the other way with respect to the wall (the speed is dH/dq).
    double speed = line.is_rel ? q / sqrt(1.0 + line.c + q * q) - line.v : q - line.v;
    double speed_image = line.is_rel ? qi / sqrt(1.0 + line.c + qi * qi) - line.v : qi - line.v;
    TEST_CHECK(speed * speed_image <= 0.0);
  }
  TEST_CHECK(worst_twice < 1.0e-12);
  TEST_MSG("image of the image: %g", worst_twice);
  TEST_CHECK(worst_energy < 1.0e-12);
  TEST_MSG("Hamiltonian of the image: %g", worst_energy);
}

// The velocity map of a cell from its four coefficients against the evaluation of the velocity
// map object, and its inverse, on a stretched grid (tensor basis: cubic map) and on a uniform one.
void
test_vmap(void)
{
  for (int mapped = 0; mapped < 2; ++mapped) {
    struct test_setup *ts = test_setup_new(&(struct test_setup_inp){
      .kind = TEST_TENSOR,
      .poly_order = 2,
      .cdim = 1,
      .vdim = 1,
      .conf_cells = 2,
      .vel_cells = {12},
      .vel_lower = {-3.0},
      .vel_upper = {2.0},
      .vmap = {mapped ? vmap_stretch : 0},
      .speed = speed_newton,
    });
    double worst = 0.0, worst_inv = 0.0;
    for (int cell = ts->local_vel.lower[0]; cell <= ts->local_vel.upper[0]; ++cell) {
      const double *coefs =
        gkyl_array_cfetch(ts->vel_map->vmap, gkyl_range_idx(&ts->local_vel, &cell));
      double vc_center;
      gkyl_rect_grid_cell_center(&ts->grid_vel, &cell, &vc_center);
      for (int i = 0; i <= 10; ++i) {
        double xi = -0.999 + 0.1998 * i;
        double vc = vc_center + 0.5 * ts->grid_vel.dx[0] * xi, vp;
        gkyl_vlasov_velocity_map_eval_c2p(ts->vel_map, &vc, &vp);
        double mom = dg_vlasov_wall_vmap(coefs, xi);
        worst = fmax(worst, fabs(mom - vp));
        worst_inv = fmax(worst_inv, fabs(dg_vlasov_wall_vmap_inv(coefs, mom) - xi));
      }
      // A momentum beyond an end of the cell gives that end.
      TEST_CHECK(dg_vlasov_wall_vmap_inv(coefs, dg_vlasov_wall_vmap(coefs, 1.0) + 0.3) == 1.0);
      TEST_CHECK(dg_vlasov_wall_vmap_inv(coefs, dg_vlasov_wall_vmap(coefs, -1.0) - 0.3) == -1.0);
    }
    TEST_CHECK(worst < 1.0e-13);
    TEST_MSG("map %d: momentum %g", mapped, worst);
    TEST_CHECK(worst_inv < 1.0e-12);
    TEST_MSG("map %d: inverse %g", mapped, worst_inv);
    test_setup_release(ts);
  }
}

// On a uniform velocity grid symmetric about zero, with the identity Hamiltonian, the wall gives
// the right-hand side of ghost cells that hold the mirror image of the boundary cells: the
// boundary surface term with the mirror image beyond the wall equals the term with nothing
// beyond it plus the update of the wall, in every boundary cell of every wall.
static void
check_mirror(enum test_basis kind, int poly_order, int cdim, int vdim, speed_t speed)
{
  struct test_setup *ts = test_setup_new(&(struct test_setup_inp){
    .kind = kind,
    .poly_order = poly_order,
    .cdim = cdim,
    .vdim = vdim,
    .conf_cells = 2,
    .vel_cells = {6, 4, 2},
    .vel_lower = {-3.0, -2.0, -1.5},
    .vel_upper = {3.0, 2.0, 1.5},
    .speed = speed,
  });
  test_setup_random(ts);

  int num_basis = ts->basis.num_basis;
  double worst = 0.0, size = 0.0, f_empty[GKYL_DG_VLASOV_WALL_MAX_BASIS] = {0.0};
  for (int dir = 0; dir < cdim; ++dir) {
    for (int e = 0; e < 2; ++e) {
      struct gkyl_dg_vlasov_wall *wall = test_setup_wall(ts, dir, e, false, 0, 0);
      gkyl_array_clear(ts->rhs, 0.0);
      gkyl_dg_vlasov_wall_advance(wall, ts->f, ts->rhs);
      gkyl_dg_vlasov_wall_release(wall);
      struct gkyl_range skin;
      test_setup_skin(ts, dir, e, &skin);
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &skin);
      while (gkyl_range_iter_next(&iter)) {
        // The mirror image: the boundary cell of the opposite momentum along the wall, with the
        // coordinate normal to the wall and that momentum reversed.
        int idx_mirror[GKYL_MAX_DIM];
        for (int d = 0; d < ts->pdim; ++d) {
          idx_mirror[d] = iter.idx[d];
        }
        int vel = cdim + dir;
        idx_mirror[vel] = ts->local.lower[vel] + ts->local.upper[vel] - iter.idx[vel];
        const double *f_mirror = gkyl_array_cfetch(ts->f, gkyl_range_idx(&ts->local, idx_mirror));
        double f_flip[GKYL_DG_VLASOV_WALL_MAX_BASIS], f_ghost[GKYL_DG_VLASOV_WALL_MAX_BASIS];
        ts->basis.flip_odd_sign(dir, f_mirror, f_flip);
        ts->basis.flip_odd_sign(vel, f_flip, f_ghost);

        double term_mirror[GKYL_DG_VLASOV_WALL_MAX_BASIS],
          term_empty[GKYL_DG_VLASOV_WALL_MAX_BASIS];
        test_setup_term(ts, dir, e, iter.idx, f_ghost, term_mirror);
        test_setup_term(ts, dir, e, iter.idx, f_empty, term_empty);
        const double *rhs = gkyl_array_cfetch(ts->rhs, gkyl_range_idx(&ts->local, iter.idx));
        for (int k = 0; k < num_basis; ++k) {
          worst = fmax(worst, fabs(term_empty[k] + rhs[k] - term_mirror[k]));
          size = fmax(size, fabs(term_mirror[k]));
        }
      }
    }
  }
  TEST_CHECK(size > 0.0 && worst < 1.0e-12 * size);
  TEST_MSG(
    "basis %d order %d %dx%dv: wall against mirror %g of %g", kind, poly_order, cdim, vdim, worst,
    size
  );
  test_setup_release(ts);
}

void
test_mirror(void)
{
  srand(11);
  check_mirror(TEST_SER_HYBRID, 1, 1, 1, speed_newton);
  check_mirror(TEST_SER_HYBRID, 1, 1, 2, speed_newton);
  check_mirror(TEST_SER_HYBRID, 1, 2, 2, speed_newton);
  check_mirror(TEST_SER_HYBRID, 1, 1, 3, speed_rel);
  check_mirror(TEST_TENSOR_HYBRID, 1, 1, 2, speed_newton);
  check_mirror(TEST_TENSOR_HYBRID, 1, 2, 2, speed_rel);
  check_mirror(TEST_SER, 2, 1, 1, speed_newton);
  check_mirror(TEST_SER, 2, 1, 2, speed_rel);
  check_mirror(TEST_SER, 2, 2, 2, speed_newton);
  check_mirror(TEST_SER, 3, 1, 1, speed_newton);
  check_mirror(TEST_TENSOR, 2, 1, 1, speed_newton);
  check_mirror(TEST_TENSOR, 2, 1, 2, speed_newton);
  // A wall normal to a direction whose momentum the grid does not carry: no update.
  check_mirror(TEST_SER, 2, 2, 1, speed_newton);
}

// Hamiltonian at the points of the walls of the number test: a metric with mixed components and
// a shift that vary along the wall.
static void
wall_point_mixed(
  int dir, int edge, const double *xc, struct gkyl_dg_vlasov_wall_point *wall_point, void *ctx
)
{
  double fac = 1.0 + 0.2 * xc[(dir + 1) % 2];
  double metric[3][3] = {{1.3 * fac, 0.4, -0.2}, {0.4, 0.9, 0.1 * fac}, {-0.2, 0.1 * fac, 1.6}};
  const double *shift_size = ctx;
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      wall_point->mom_metric[a][b] = metric[a][b];
    }
    wall_point->shift[a] = shift_size[0] * 0.5 * (1.0 - 0.2 * a) * fac;
  }
}

// The number of particles through a wall is zero: over the boundary cells of each wall, the
// cell averages of the boundary surface term with nothing beyond the wall and of the update of
// the wall add to zero. Checked with a metric with mixed components, a shift small or large
// enough that images leave the grid, the relativistic and the other image, and a velocity grid
// that is not symmetric, uniform or stretched.
static void
check_number(
  enum test_basis kind, int poly_order, int cdim, int vdim, bool is_rel, bool mapped,
  double shift_size
)
{
  struct test_setup *ts = test_setup_new(&(struct test_setup_inp){
    .kind = kind,
    .poly_order = poly_order,
    .cdim = cdim,
    .vdim = vdim,
    .conf_cells = 2,
    .vel_cells = {9, 4, 3},
    .vel_lower = {-2.0, -1.5, -1.0},
    .vel_upper = {3.5, 2.0, 1.5},
    .vmap = {mapped ? vmap_stretch : 0, 0, mapped ? vmap_stretch : 0},
    .speed = is_rel ? speed_rel : speed_newton,
  });
  test_setup_random(ts);

  double f_empty[GKYL_DG_VLASOV_WALL_MAX_BASIS] = {0.0};
  for (int dir = 0; dir < cdim && dir < vdim; ++dir) {
    for (int e = 0; e < 2; ++e) {
      struct gkyl_dg_vlasov_wall *wall =
        test_setup_wall(ts, dir, e, is_rel, wall_point_mixed, &shift_size);
      gkyl_array_clear(ts->rhs, 0.0);
      gkyl_dg_vlasov_wall_advance(wall, ts->f, ts->rhs);
      gkyl_dg_vlasov_wall_release(wall);
      struct gkyl_range skin;
      test_setup_skin(ts, dir, e, &skin);
      double leave = 0.0, back = 0.0, size = 0.0;
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &skin);
      while (gkyl_range_iter_next(&iter)) {
        double term[GKYL_DG_VLASOV_WALL_MAX_BASIS];
        test_setup_term(ts, dir, e, iter.idx, f_empty, term);
        const double *rhs = gkyl_array_cfetch(ts->rhs, gkyl_range_idx(&ts->local, iter.idx));
        leave += term[0];
        back += rhs[0];
        size += fabs(term[0]);
      }
      TEST_CHECK(size > 0.0 && fabs(back) > 0.01 * fabs(leave));
      TEST_CHECK(fabs(leave + back) < 1.0e-12 * size);
      TEST_MSG(
        "basis %d order %d %dx%dv rel %d mapped %d shift %g, wall %d %d: number %g of %g", kind,
        poly_order, cdim, vdim, is_rel, mapped, shift_size, dir, e, leave + back, size
      );
    }
  }
  test_setup_release(ts);
}

void
test_number(void)
{
  srand(17);
  for (int is_rel = 0; is_rel < 2; ++is_rel) {
    for (int mapped = 0; mapped < 2; ++mapped) {
      // The shift stays below sqrt(Q_dd), as outside of a horizon.
      double shifts[2] = {0.2, 0.9};
      for (int s = 0; s < 2; ++s) {
        check_number(TEST_SER_HYBRID, 1, 1, 1, is_rel, mapped, shifts[s]);
        check_number(TEST_SER_HYBRID, 1, 2, 3, is_rel, mapped, shifts[s]);
        check_number(TEST_TENSOR_HYBRID, 1, 1, 2, is_rel, mapped, shifts[s]);
        check_number(TEST_SER, 2, 1, 2, is_rel, mapped, shifts[s]);
        check_number(TEST_TENSOR, 2, 1, 1, is_rel, mapped, shifts[s]);
      }
    }
  }
}

// Parameters of the stationary state of the convergence test.
struct stationary_ctx {
  double shift; // Speed of the wall, V.
  double temp; // Temperature.
};

// A function of the Hamiltonian sqrt(1 + p^2) - V p alone, the same at every position.
static void
stationary_distf(double t, const double *xn, double *fout, void *ctx)
{
  const struct stationary_ctx *sc = ctx;
  double mom = xn[1], mom_rest = sc->shift / sqrt(1.0 - sc->shift * sc->shift);
  double hamil = sqrt(1.0 + mom * mom) - sc->shift * mom;
  double hamil_rest = sqrt(1.0 + mom_rest * mom_rest) - sc->shift * mom_rest;
  fout[0] = exp(-(hamil - hamil_rest) / sc->temp);
}

static double
speed_shift(const double *xc, int vdim, const double *mom, int dir, void *ctx)
{
  const struct stationary_ctx *sc = ctx;
  return mom[0] / sqrt(1.0 + mom[0] * mom[0]) - sc->shift;
}

static void
wall_point_shift(
  int dir, int edge, const double *xc, struct gkyl_dg_vlasov_wall_point *wall_point, void *ctx
)
{
  const struct stationary_ctx *sc = ctx;
  wall_point->shift[0] = sc->shift;
}

// A function of the Hamiltonian is its own image: a wall that moves with respect to the
// observers of the momenta returns the flux of the same function beyond the wall. Over the
// boundary cells of the upper wall, with 16 and with 128 velocity cells (order 2 in velocity):
// - the cell averages of the update of the wall against those of the boundary surface term of
//   the incoming particles of that function (sum of the differences over the sum of the terms)
//   fall at third order; the largest differences are in the cell where the particles are at
//   rest with the wall, whose flux is pushed whole;
// - the energy that returns is the energy that left (the Hamiltonian against the two terms).
void
test_stationary(void)
{
  struct stationary_ctx sc = {.shift = 0.4, .temp = 0.3};
  double err[2], energy[2];
  for (int level = 0; level < 2; ++level) {
    struct test_setup *ts = test_setup_new(&(struct test_setup_inp){
      .kind = TEST_SER_HYBRID,
      .poly_order = 1,
      .cdim = 1,
      .vdim = 1,
      .conf_cells = 2,
      .vel_cells = {level == 0 ? 16 : 128},
      .vel_lower = {-6.0},
      .vel_upper = {10.0},
      .speed = speed_shift,
      .speed_ctx = &sc,
    });
    gkyl_proj_on_basis *proj =
      gkyl_proj_on_basis_new(&ts->grid, &ts->basis, 6, 1, stationary_distf, &sc);
    gkyl_proj_on_basis_advance(proj, 0.0, &ts->local, ts->f);
    gkyl_proj_on_basis_release(proj);
    struct gkyl_dg_vlasov_wall *wall = test_setup_wall(ts, 0, 1, true, wall_point_shift, &sc);
    gkyl_dg_vlasov_wall_advance(wall, ts->f, ts->rhs);

    struct gkyl_range skin;
    test_setup_skin(ts, 0, 1, &skin);
    double diff = 0.0, size = 0.0, f_empty[GKYL_DG_VLASOV_WALL_MAX_BASIS] = {0.0};
    double energy_leave = 0.0, energy_back = 0.0;
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &skin);
    while (gkyl_range_iter_next(&iter)) {
      // The same function beyond the wall: the state of the boundary cell.
      const double *f_skin = gkyl_array_cfetch(ts->f, gkyl_range_idx(&ts->local, iter.idx));
      double term_full[GKYL_DG_VLASOV_WALL_MAX_BASIS], term_empty[GKYL_DG_VLASOV_WALL_MAX_BASIS];
      test_setup_term(ts, 0, 1, iter.idx, f_skin, term_full);
      test_setup_term(ts, 0, 1, iter.idx, f_empty, term_empty);
      const double *rhs = gkyl_array_cfetch(ts->rhs, gkyl_range_idx(&ts->local, iter.idx));
      diff += fabs(rhs[0] - (term_full[0] - term_empty[0]));
      size += fabs(term_full[0] - term_empty[0]);

      double xc[GKYL_MAX_DIM];
      gkyl_rect_grid_cell_center(&ts->grid, iter.idx, xc);
      for (int g = 0; g < 8; ++g) {
        double z[2] = {0.0, gkyl_gauss_ordinates[8][g]};
        double mom = xc[1] + 0.5 * ts->grid.dx[1] * z[1];
        double hamil = sqrt(1.0 + mom * mom) - sc.shift * mom;
        energy_leave += gkyl_gauss_weights[8][g] * hamil * ts->basis.eval_expand(z, term_empty);
        energy_back += gkyl_gauss_weights[8][g] * hamil * ts->basis.eval_expand(z, rhs);
      }
    }
    err[level] = diff / size;
    energy[level] = fabs(energy_leave + energy_back) / fabs(energy_leave);
    gkyl_dg_vlasov_wall_release(wall);
    test_setup_release(ts);
  }
  // Eight times the cells: third order is a factor of 512.
  TEST_CHECK(err[0] < 2.0e-2 && err[1] < err[0] / 200.0);
  TEST_MSG("returned flux against the stationary one: %g %g", err[0], err[1]);
  TEST_CHECK(energy[0] < 1.0e-5 && energy[1] < 1.0e-8);
  TEST_MSG("energy through the wall: %g %g", energy[0], energy[1]);
}

// Hamiltonian of the mixed test: a momentum metric with mixed components and a shift, which with
// `varies` change along the wall (the second configuration-space coordinate).
struct mixed_ctx {
  int cdim, vdim; // Dimensions.
  bool is_rel; // Whether the Hamiltonian is the relativistic one.
  bool varies; // Whether the metric and the shift change along the wall.
  double temp; // Temperature of the distribution.
};

static void
mixed_point(const struct mixed_ctx *mc, const double *xc, double metric[3][3], double shift[3])
{
  double fac = mc->varies ? 1.0 + 0.4 * sin(1.3 * xc[1]) : 1.0;
  double vals[3][3] = {{1.3 * fac, 0.4, 0.0}, {0.4, 0.9, 0.0}, {0.0, 0.0, 1.0}};
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) {
      metric[a][b] = vals[a][b];
    }
  }
  shift[0] = 0.3 * fac;
  shift[1] = -0.2;
  shift[2] = 0.0;
}

// Hamiltonian of a particle and, in speed, its derivative with respect to the momentum of a
// direction.
static double
mixed_hamil(const struct mixed_ctx *mc, const double *xc, const double *mom, int dir, double *speed)
{
  double metric[3][3], shift[3], quad = 0.0, lin = 0.0, grad = 0.0;
  mixed_point(mc, xc, metric, shift);
  for (int a = 0; a < mc->vdim; ++a) {
    lin += shift[a] * mom[a];
    grad += metric[dir][a] * mom[a];
    for (int b = 0; b < mc->vdim; ++b) {
      quad += metric[a][b] * mom[a] * mom[b];
    }
  }
  *speed = mc->is_rel ? grad / sqrt(1.0 + quad) - shift[dir] : grad - shift[dir];
  return mc->is_rel ? sqrt(1.0 + quad) - lin : 0.5 * quad - lin;
}

static double
speed_mixed(const double *xc, int vdim, const double *mom, int dir, void *ctx)
{
  double speed;
  mixed_hamil(ctx, xc, mom, dir, &speed);
  return speed;
}

static void
wall_point_mixed_hamil(
  int dir, int edge, const double *xc, struct gkyl_dg_vlasov_wall_point *wall_point, void *ctx
)
{
  mixed_point(ctx, xc, wall_point->mom_metric, wall_point->shift);
}

// A function of the Hamiltonian alone at every position along the wall.
static void
mixed_distf(double t, const double *xn, double *fout, void *ctx)
{
  const struct mixed_ctx *mc = ctx;
  double speed;
  fout[0] = exp(-mixed_hamil(mc, xn, xn + mc->cdim, 0, &speed) / mc->temp);
}

// Difference between the update of the upper wall of the first direction and the boundary surface
// term of the incoming particles of the same function (the cell averages: sum of the differences
// over the sum of the terms).
static double
mixed_error(const struct mixed_ctx *mc, enum test_basis kind, int poly_order, int vel_cells)
{
  struct test_setup *ts = test_setup_new(&(struct test_setup_inp){
    .kind = kind,
    .poly_order = poly_order,
    .cdim = mc->cdim,
    .vdim = mc->vdim,
    .conf_cells = 2,
    .vel_cells = {vel_cells, vel_cells / 2},
    .vel_lower = {-5.0, -4.5},
    .vel_upper = {7.0, 4.5},
    .speed = speed_mixed,
    .speed_ctx = (void *)mc,
  });
  gkyl_proj_on_basis *proj =
    gkyl_proj_on_basis_new(&ts->grid, &ts->basis, 6, 1, mixed_distf, (void *)mc);
  gkyl_proj_on_basis_advance(proj, 0.0, &ts->local, ts->f);
  gkyl_proj_on_basis_release(proj);
  struct gkyl_dg_vlasov_wall *wall =
    test_setup_wall(ts, 0, 1, mc->is_rel, wall_point_mixed_hamil, (void *)mc);
  gkyl_dg_vlasov_wall_advance(wall, ts->f, ts->rhs);

  struct gkyl_range skin;
  test_setup_skin(ts, 0, 1, &skin);
  double diff = 0.0, size = 0.0, f_empty[GKYL_DG_VLASOV_WALL_MAX_BASIS] = {0.0};
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &skin);
  while (gkyl_range_iter_next(&iter)) {
    const double *f_skin = gkyl_array_cfetch(ts->f, gkyl_range_idx(&ts->local, iter.idx));
    double term_full[GKYL_DG_VLASOV_WALL_MAX_BASIS], term_empty[GKYL_DG_VLASOV_WALL_MAX_BASIS];
    test_setup_term(ts, 0, 1, iter.idx, f_skin, term_full);
    test_setup_term(ts, 0, 1, iter.idx, f_empty, term_empty);
    const double *rhs = gkyl_array_cfetch(ts->rhs, gkyl_range_idx(&ts->local, iter.idx));
    diff += fabs(rhs[0] - (term_full[0] - term_empty[0]));
    size += fabs(term_full[0] - term_empty[0]);
  }
  gkyl_dg_vlasov_wall_release(wall);
  test_setup_release(ts);
  return diff / size;
}

// With a momentum metric with mixed components and a shift, a function of the Hamiltonian is
// still its own image: the wall returns the flux of the same function beyond it, to an accuracy
// that improves with the velocity cells (24 and 48 cells along the wall momentum). Checked with
// the relativistic and the other Hamiltonian with two momenta (the image depends on the momentum
// along the wall), and with a metric and a shift that change along the wall (2x1v: each
// configuration-space node of the wall has its own image).
void
test_stationary_mixed(void)
{
  for (int is_rel = 0; is_rel < 2; ++is_rel) {
    struct mixed_ctx two_mom = {.cdim = 1, .vdim = 2, .is_rel = is_rel, .temp = is_rel ? 0.3 : 0.6};
    double err[2] = {
      mixed_error(&two_mom, TEST_SER_HYBRID, 1, 24), mixed_error(&two_mom, TEST_SER_HYBRID, 1, 48)
    };
    TEST_CHECK(err[0] < 1.0e-2 && err[1] < err[0] / 3.0);
    TEST_MSG("two momenta, relativistic %d: %g %g", is_rel, err[0], err[1]);

    struct mixed_ctx along = {
      .cdim = 2,
      .vdim = 1,
      .is_rel = is_rel,
      .varies = true,
      .temp = is_rel ? 0.3 : 0.6,
    };
    double err_along[2] = {
      mixed_error(&along, TEST_SER, 2, 24), mixed_error(&along, TEST_SER, 2, 48)
    };
    TEST_CHECK(err_along[0] < 1.0e-2 && err_along[1] < err_along[0] / 3.0);
    TEST_MSG("along the wall, relativistic %d: %g %g", is_rel, err_along[0], err_along[1]);
  }
}

// Increment of the walls on both edges of a 1x2v Vlasov species (Serendipity basis of order 2,
// no fields) with random coefficients, as a host array. On the host, number[0] is the sum over
// the boundary cells of the number that leaves and the number that returns, and number[1] the
// sum of the sizes of what leaves.
static struct gkyl_array *
vlasov_wall_rhs(bool use_gpu, double *number)
{
  int cdim = 1, vdim = 2, pdim = cdim + vdim, poly_order = 2;
  int cells[] = {4, 8, 6}, ghost[] = {1, 0, 0}, ghost_vel[] = {0, 0};
  double lower[] = {0.0, -2.0, -1.5}, upper[] = {1.0, 3.5, 2.0};

  struct gkyl_rect_grid conf_grid, vel_grid, phase_grid;
  struct gkyl_range conf_range, conf_range_ext, vel_range, vel_range_ext;
  struct gkyl_range phase_range, phase_range_ext;
  gkyl_rect_grid_init(&conf_grid, cdim, lower, upper, cells);
  gkyl_rect_grid_init(&vel_grid, vdim, lower + cdim, upper + cdim, cells + cdim);
  gkyl_rect_grid_init(&phase_grid, pdim, lower, upper, cells);
  gkyl_create_grid_ranges(&conf_grid, ghost, &conf_range_ext, &conf_range);
  gkyl_create_grid_ranges(&vel_grid, ghost_vel, &vel_range_ext, &vel_range);
  gkyl_create_grid_ranges(&phase_grid, ghost, &phase_range_ext, &phase_range);

  struct gkyl_basis basis, conf_basis, vel_basis;
  gkyl_cart_modal_serendip(&basis, pdim, poly_order);
  gkyl_cart_modal_serendip(&conf_basis, cdim, poly_order);
  gkyl_cart_modal_serendip(&vel_basis, vdim, poly_order);

  struct gkyl_vlasov_velocity_map_inp inp_vmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_velocity_map *vel_map =
    gkyl_vlasov_velocity_map_new(&vel_grid, &vel_range, &vel_basis, inp_vmap, false, use_gpu);
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_map = gkyl_vlasov_position_map_new(
    &conf_grid, &conf_range, &conf_range_ext, &conf_basis, inp_pmap, use_gpu
  );

  // Arrays of the equation; without fields only the Hamiltonian is read.
  int num_pt_indices[3] = {1, 6, 18};
  struct gkyl_array *hamil = test_mkarr(use_gpu, vel_basis.num_basis, vel_range.volume);
  struct gkyl_array *gamma_inv = test_mkarr(use_gpu, vel_basis.num_basis, vel_range.volume);
  struct gkyl_array *poisson_tensor_conf =
    test_mkarr(use_gpu, conf_basis.num_basis * num_pt_indices[vdim - 1], conf_range.volume);
  struct gkyl_array *qmem = test_mkarr(use_gpu, 8 * conf_basis.num_basis, conf_range_ext.volume);
  struct gkyl_array *pot_tot = test_mkarr(use_gpu, 4 * conf_basis.num_basis, conf_range_ext.volume);
  struct gkyl_array *vel_flux_surf =
    test_mkarr(use_gpu, basis.num_basis * vdim, phase_range_ext.volume);
  struct gkyl_array *f_no_jacob = test_mkarr(use_gpu, basis.num_basis, phase_range_ext.volume);
  struct gkyl_array *rad = test_mkarr(use_gpu, vdim * vel_basis.num_basis, vel_range.volume);
  gkyl_dg_vlasov_calc_hamil(
    &vel_grid, &vel_basis, &vel_range, GKYL_MODEL_DEFAULT, vel_map, hamil, gamma_inv, use_gpu
  );

  struct gkyl_dg_vlasov_inp inp_eqn = {
    .conf_basis = &conf_basis,
    .phase_basis = &basis,
    .conf_range = &conf_range,
    .hamil_range = &vel_range,
    .phase_range = &phase_range,
    .vel_map = vel_map,
    .pos_map = pos_map,
    .model_id = GKYL_MODEL_DEFAULT,
    .hamil_id = gkyl_hamil_id_from_model_id(GKYL_MODEL_DEFAULT),
    .poisson_tensor_conf = poisson_tensor_conf,
    .hamil = hamil,
    .qmem = qmem,
    .pot_tot = pot_tot,
    .vel_flux_surf = vel_flux_surf,
    .f_no_J = f_no_jacob,
    .rad = rad,
    .use_gpu = use_gpu,
  };
  struct gkyl_dg_eqn *eqn = gkyl_dg_vlasov_inew(&inp_eqn);

  struct gkyl_dg_vlasov_wall_inp inp_wall = {
    .phase_grid = &phase_grid,
    .phase_basis = &basis,
    .cdim = cdim,
    .phase_range = &phase_range,
    .equation = eqn,
    .vel_map = vel_map,
    .is_wall = {{true, true}},
    .use_gpu = use_gpu,
  };
  struct gkyl_dg_vlasov_wall *wall = gkyl_dg_vlasov_wall_inew(&inp_wall);

  // The same random coefficients on the host and on the device.
  struct gkyl_array *f_ho = test_mkarr(false, basis.num_basis, phase_range_ext.volume);
  struct gkyl_array *rhs_ho = test_mkarr(false, basis.num_basis, phase_range_ext.volume);
  struct gkyl_array *f = test_mkarr(use_gpu, basis.num_basis, phase_range_ext.volume);
  struct gkyl_array *rhs = test_mkarr(use_gpu, basis.num_basis, phase_range_ext.volume);
  gkyl_array_clear(f_ho, 0.0);
  srand(29);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &phase_range);
  while (gkyl_range_iter_next(&iter)) {
    double *f_d = gkyl_array_fetch(f_ho, gkyl_range_idx(&phase_range, iter.idx));
    for (int k = 0; k < basis.num_basis; ++k) {
      f_d[k] = 2.0 * rand() / (double)RAND_MAX - 1.0;
    }
  }
  gkyl_array_copy(f, f_ho);
  gkyl_array_clear(rhs, 0.0);
  gkyl_dg_vlasov_wall_advance(wall, f, rhs);
  gkyl_array_copy(rhs_ho, rhs);

  if (!use_gpu) {
    double f_empty[GKYL_DG_VLASOV_WALL_MAX_BASIS] = {0.0};
    number[0] = number[1] = 0.0;
    for (int e = 0; e < 2; ++e) {
      int side = e == 0 ? -1 : 1;
      struct gkyl_range skin;
      if (e == 0) {
        gkyl_range_shorten_from_above(&skin, &phase_range, 0, 1);
      } else {
        gkyl_range_shorten_from_below(&skin, &phase_range, 0, 1);
      }
      gkyl_range_iter_init(&iter, &skin);
      while (gkyl_range_iter_next(&iter)) {
        int idx_ghost[GKYL_MAX_DIM] = {iter.idx[0] + side, iter.idx[1], iter.idx[2]};
        double xc[GKYL_MAX_DIM], xc_ghost[GKYL_MAX_DIM];
        double term[GKYL_DG_VLASOV_WALL_MAX_BASIS] = {0.0};
        gkyl_rect_grid_cell_center(&phase_grid, iter.idx, xc);
        gkyl_rect_grid_cell_center(&phase_grid, idx_ghost, xc_ghost);
        long loc = gkyl_range_idx(&phase_range, iter.idx);
        eqn->boundary_surf_term(
          eqn, 0, xc_ghost, xc, phase_grid.dx, phase_grid.dx, idx_ghost, iter.idx, -side, f_empty,
          gkyl_array_cfetch(f_ho, loc), term
        );
        const double *rhs_d = gkyl_array_cfetch(rhs_ho, loc);
        number[0] += term[0] + rhs_d[0];
        number[1] += fabs(term[0]);
      }
    }
  }

  gkyl_dg_vlasov_wall_release(wall);
  gkyl_dg_eqn_release(eqn);
  gkyl_vlasov_velocity_map_release(vel_map);
  gkyl_vlasov_position_map_release(pos_map);
  gkyl_array_release(hamil);
  gkyl_array_release(gamma_inv);
  gkyl_array_release(poisson_tensor_conf);
  gkyl_array_release(qmem);
  gkyl_array_release(pot_tot);
  gkyl_array_release(vel_flux_surf);
  gkyl_array_release(f_no_jacob);
  gkyl_array_release(rad);
  gkyl_array_release(f_ho);
  gkyl_array_release(f);
  gkyl_array_release(rhs);
  return rhs_ho;
}

// The walls of a Vlasov species return the number that leaves.
void
test_vlasov_ho(void)
{
  double number[2];
  struct gkyl_array *rhs = vlasov_wall_rhs(false, number);
  TEST_CHECK(number[1] > 0.0);
  TEST_CHECK(fabs(number[0]) < 1.0e-12 * number[1]);
  TEST_MSG("number %g of %g", number[0], number[1]);
  gkyl_array_release(rhs);
}

#ifdef GKYL_HAVE_CUDA
// The device updater gives the increment of the host updater.
void
test_vlasov_dev(void)
{
  double number[2];
  struct gkyl_array *rhs_ho = vlasov_wall_rhs(false, number);
  struct gkyl_array *rhs_dev = vlasov_wall_rhs(true, number);
  double size = 0.0, diff = 0.0;
  for (long i = 0; i < rhs_ho->size; ++i) {
    const double *ho = gkyl_array_cfetch(rhs_ho, i), *dev = gkyl_array_cfetch(rhs_dev, i);
    for (int k = 0; k < rhs_ho->ncomp; ++k) {
      size = fmax(size, fabs(ho[k]));
      diff = fmax(diff, fabs(ho[k] - dev[k]));
    }
  }
  TEST_CHECK(size > 0.0);
  TEST_CHECK(diff < 1.0e-12 * size);
  TEST_MSG("largest difference %g of %g", diff, size);
  gkyl_array_release(rhs_ho);
  gkyl_array_release(rhs_dev);
}
#endif

TEST_LIST = {
  {"image", test_image},
  {"vmap", test_vmap},
  {"mirror", test_mirror},
  {"number", test_number},
  {"stationary", test_stationary},
  {"stationary_mixed", test_stationary_mixed},
  {"vlasov_ho", test_vlasov_ho},
#ifdef GKYL_HAVE_CUDA
  {"vlasov_dev", test_vlasov_dev},
#endif
  {NULL, NULL}
};
