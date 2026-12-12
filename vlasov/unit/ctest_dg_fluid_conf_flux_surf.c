// Tests of the updater that computes the numerical fluxes of the DG fluids on the faces of the
// grid (gkyl_dg_fluid_conf_flux_surf), the fluxes the surface terms of the equation objects read:
//   num_comp        : the size of the flux array for the bases of the fluid kernels.
//   euler_faces_*   : every face is visited once and stored on the lower face of its upper cell
//                     (the upper face of the last cell of a direction on the ghost cell): the
//                     stored flux is that of the interface kernel of the two cells of the face,
//                     and for a uniform state the physical flux, in 1x, 2x and 3x.
//   euler_walls_2x  : on the edges with an absorbing wall the stored flux is the wall flux of the
//                     boundary cell, whatever the ghost cells hold, and through the fluid updater
//                     the total mass changes by the integrals of the stored wall fluxes.
//   advection_*     : the stored flux is the upwind flux of the advection velocity, f of the left
//                     cell where u > 0 and of the right cell where u < 0, at the surface nodes.
//   can_pb_2x       : the stored flux of a canonical Poisson-bracket fluid is alpha_surf times the
//                     upwind state, for one and for two fluids.
#include <acutest.h>

#include <math.h>

#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_advection.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_fluid_conf_flux_surf.h>
#include <gkyl_dg_fluid_conf_flux_surf_priv.h>
#include <gkyl_dg_updater_fluid.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_advect.h>
#include <gkyl_wv_canonical_pb_fluid.h>
#include <gkyl_wv_euler.h>

// Deterministic pseudo-random number in (-1, 1).
static double
flux_rand(unsigned *seed)
{
  *seed = *seed * 1664525u + 1013904223u;
  return 2.0 * ((*seed >> 8) / 16777216.0) - 1.0;
}

// Grid and ranges of a test.
struct flux_test {
  int cdim;
  struct gkyl_basis basis;
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext;
};

static struct flux_test
flux_test_new(int cdim, int poly_order, const int *cells)
{
  struct flux_test ft = {.cdim = cdim};
  double lower[3] = {0.0, -1.0, 0.5}, upper[3] = {1.0, 1.0, 1.25};
  int nghost[3] = {1, 1, 1};
  gkyl_cart_modal_serendip(&ft.basis, cdim, poly_order);
  gkyl_rect_grid_init(&ft.grid, cdim, lower, upper, cells);
  gkyl_create_grid_ranges(&ft.grid, nghost, &ft.local_ext, &ft.local);
  return ft;
}

// Value at the reference point z of the face of a direction (z[dir] is not read) of the surface
// expansion of a flux component: the orthonormal basis of the other directions (1 in 1x).
static double
surf_eval(int cdim, int poly_order, int dir, const double *z, const double *coeffs)
{
  if (cdim == 1) {
    return coeffs[0];
  }
  struct gkyl_basis surf_basis;
  gkyl_cart_modal_serendip(&surf_basis, cdim - 1, poly_order);
  double z_surf[3];
  int n = 0;
  for (int d = 0; d < cdim; ++d) {
    if (d != dir) {
      z_surf[n++] = z[d];
    }
  }
  return surf_basis.eval_expand(z_surf, coeffs);
}

// Random Euler states with positive density and pressure in every cell (ghost cells too).
static void
euler_random_fill(
  const struct flux_test *ft, double gas_gamma, unsigned *seed, struct gkyl_array *fluid
)
{
  int nb = ft->basis.num_basis;
  double c0 = pow(sqrt(2.0), ft->cdim);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ft->local_ext);
  while (gkyl_range_iter_next(&iter)) {
    double *f = gkyl_array_fetch(fluid, gkyl_range_idx(&ft->local_ext, iter.idx));
    double rho = 1.0 + 0.3 * flux_rand(seed), pr = 0.8 + 0.2 * flux_rand(seed);
    double u[3] = {0.4 * flux_rand(seed), 0.4 * flux_rand(seed), 0.4 * flux_rand(seed)};
    double q[5] = {
      rho, rho * u[0], rho * u[1], rho * u[2],
      0.5 * rho * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) + pr / (gas_gamma - 1.0)
    };
    for (int m = 0; m < 5; ++m) {
      f[m * nb] = q[m] * c0;
      for (int k = 1; k < nb; ++k) {
        f[m * nb + k] = 0.02 * q[m] * flux_rand(seed);
      }
    }
  }
}

static void
test_num_comp()
{
  struct gkyl_basis basis;
  // faces are points in 1x: one mode per equation and direction
  for (int p = 1; p <= 3; ++p) {
    gkyl_cart_modal_serendip(&basis, 1, p);
    TEST_CHECK(gkyl_dg_fluid_conf_flux_surf_num_comp(&basis, 5) == 5);
  }
  gkyl_cart_modal_serendip(&basis, 2, 1);
  TEST_CHECK(gkyl_dg_fluid_conf_flux_surf_num_comp(&basis, 5) == 2 * 5 * 2);
  gkyl_cart_modal_serendip(&basis, 2, 2);
  TEST_CHECK(gkyl_dg_fluid_conf_flux_surf_num_comp(&basis, 1) == 2 * 3);
  gkyl_cart_modal_serendip(&basis, 3, 1);
  TEST_CHECK(gkyl_dg_fluid_conf_flux_surf_num_comp(&basis, 4) == 3 * 4 * 4);
  gkyl_cart_modal_serendip(&basis, 3, 2);
  TEST_CHECK(gkyl_dg_fluid_conf_flux_surf_num_comp(&basis, 1) == 3 * 8);
  gkyl_cart_modal_tensor(&basis, 2, 2);
  TEST_CHECK(gkyl_dg_fluid_conf_flux_surf_num_comp(&basis, 5) == 2 * 5 * 3);
  gkyl_cart_modal_tensor(&basis, 3, 2);
  TEST_CHECK(gkyl_dg_fluid_conf_flux_surf_num_comp(&basis, 1) == 3 * 9);
}

static void
test_euler_faces(int cdim)
{
  struct flux_test ft = flux_test_new(cdim, 1, (int[]){5, 4, 3});
  int nb = ft.basis.num_basis, nsurf = nb / 2, ncd = 5 * nsurf;
  double gas_gamma = 1.4;
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(&ft.grid, &ft.local_ext, NULL, NULL, false);
  struct gkyl_wv_eqn *wv = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
  });
  struct gkyl_dg_fluid_conf_flux_surf *up =
    gkyl_dg_fluid_conf_flux_surf_inew(&(struct gkyl_dg_fluid_conf_flux_surf_inp){
      .conf_basis = &ft.basis,
      .conf_range = &ft.local,
      .wv_eqn = wv,
      .geom = geom,
    });
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 5 * nb, ft.local_ext.volume);
  struct gkyl_array *flux = gkyl_array_new(
    GKYL_DOUBLE, gkyl_dg_fluid_conf_flux_surf_num_comp(&ft.basis, 5), ft.local_ext.volume
  );
  const gkyl_dg_fluid_flux_surf_euler_kern_list *kernels[3] = {
    euler_flux_surf_x_kernels, euler_flux_surf_y_kernels, euler_flux_surf_z_kernels
  };
  const gkyl_euler_inp par = {.rp_type = WV_EULER_RP_HLLC, .gas_gamma = gas_gamma};

  // Random states: the flux stored on the lower face of each cell, and on the ghost cell beyond
  // the last cell of each direction, is that of the two cells of the face.
  unsigned seed = 11u + cdim;
  euler_random_fill(&ft, gas_gamma, &seed, fluid);
  gkyl_array_clear(flux, -77.0);
  gkyl_dg_fluid_conf_flux_surf_advance(up, &ft.local, fluid, flux);
  long num_faces = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ft.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&ft.local, iter.idx);
    for (int dir = 0; dir < cdim; ++dir) {
      int idx_l[3], idx_r[3];
      gkyl_copy_int_arr(cdim, iter.idx, idx_l);
      gkyl_copy_int_arr(cdim, iter.idx, idx_r);
      idx_l[dir] -= 1;
      idx_r[dir] += 1;
      long loc_l = gkyl_range_idx(&ft.local, idx_l), loc_r = gkyl_range_idx(&ft.local, idx_r);
      double ref[20];
      kernels[dir][cdim - 1].kernels[1](
        &par, gkyl_wave_geom_get(geom, iter.idx), gkyl_array_cfetch(fluid, loc_l),
        gkyl_array_cfetch(fluid, loc), ref
      );
      const double *fc = gkyl_array_cfetch(flux, loc);
      for (int k = 0; k < ncd; ++k) {
        TEST_CHECK(fc[dir * ncd + k] == ref[k]);
      }
      num_faces += 1;
      if (iter.idx[dir] == ft.local.upper[dir]) {
        kernels[dir][cdim - 1].kernels[1](
          &par, gkyl_wave_geom_get(geom, idx_r), gkyl_array_cfetch(fluid, loc),
          gkyl_array_cfetch(fluid, loc_r), ref
        );
        const double *fr = gkyl_array_cfetch(flux, loc_r);
        for (int k = 0; k < ncd; ++k) {
          TEST_CHECK(fr[dir * ncd + k] == ref[k]);
        }
        num_faces += 1;
      }
    }
  }
  // every face of the grid once: cells + 1 faces along each direction
  long expected_faces = 0;
  for (int dir = 0; dir < cdim; ++dir) {
    long n = 1;
    for (int d = 0; d < cdim; ++d) {
      n *= ft.grid.cells[d] + (d == dir ? 1 : 0);
    }
    expected_faces += n;
  }
  TEST_CHECK(num_faces == expected_faces);

  // A uniform state: every face holds the physical flux along its direction (mode 0 of the
  // orthonormal surface basis is 2^((cdim-1)/2) times the value, the other modes vanish).
  double q[5] = {1.2, 0.36, -0.24, 0.12, 2.1}, c0 = pow(sqrt(2.0), cdim);
  gkyl_array_clear(fluid, 0.0);
  for (int m = 0; m < 5; ++m) {
    gkyl_array_shiftc(fluid, q[m] * c0, m * nb);
  }
  gkyl_dg_fluid_conf_flux_surf_advance(up, &ft.local, fluid, flux);
  double pr = (gas_gamma - 1.0) * (q[4] - 0.5 * (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) / q[0]);
  gkyl_range_iter_init(&iter, &ft.local);
  while (gkyl_range_iter_next(&iter)) {
    const double *fc = gkyl_array_cfetch(flux, gkyl_range_idx(&ft.local, iter.idx));
    for (int dir = 0; dir < cdim; ++dir) {
      double un = q[1 + dir] / q[0];
      double fphys[5] = {q[1 + dir], q[1] * un, q[2] * un, q[3] * un, (q[4] + pr) * un};
      fphys[1 + dir] += pr;
      for (int m = 0; m < 5; ++m) {
        TEST_CHECK(
          gkyl_compare(fc[dir * ncd + m * nsurf], fphys[m] * pow(sqrt(2.0), cdim - 1), 1e-13)
        );
        for (int k = 1; k < nsurf; ++k) {
          TEST_CHECK(fabs(fc[dir * ncd + m * nsurf + k]) < 1e-13);
        }
      }
    }
  }

  gkyl_array_release(fluid);
  gkyl_array_release(flux);
  gkyl_dg_fluid_conf_flux_surf_release(up);
  gkyl_wv_eqn_release(wv);
  gkyl_wave_geom_release(geom);
}

static void
test_euler_faces_1x()
{
  test_euler_faces(1);
}

static void
test_euler_faces_2x()
{
  test_euler_faces(2);
}

static void
test_euler_faces_3x()
{
  test_euler_faces(3);
}

static void
test_euler_walls_2x()
{
  // Absorbing walls on both edges of x, periodic in y.
  int cdim = 2;
  struct flux_test ft = flux_test_new(cdim, 1, (int[]){6, 5});
  int nb = ft.basis.num_basis, nsurf = 2, ncd = 5 * nsurf;
  double gas_gamma = 5.0 / 3.0;
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(&ft.grid, &ft.local_ext, NULL, NULL, false);
  struct gkyl_wv_eqn *wv = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = gas_gamma,
    .rp_type = WV_EULER_RP_HLLC,
  });
  struct gkyl_vlasov_position_map_inp inp_pmap[GKYL_MAX_CDIM] = {0};
  struct gkyl_vlasov_position_map *pos_map =
    gkyl_vlasov_position_map_new(&ft.grid, &ft.local, &ft.local_ext, &ft.basis, inp_pmap, false);
  struct gkyl_array *fluid = gkyl_array_new(GKYL_DOUBLE, 5 * nb, ft.local_ext.volume);
  struct gkyl_array *rhs = gkyl_array_new(GKYL_DOUBLE, 5 * nb, ft.local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, ft.local_ext.volume);
  struct gkyl_array *u = gkyl_array_new(GKYL_DOUBLE, 3 * nb, ft.local_ext.volume);
  struct gkyl_array *p = gkyl_array_new(GKYL_DOUBLE, nb, ft.local_ext.volume);
  struct gkyl_array *flux = gkyl_array_new(
    GKYL_DOUBLE, gkyl_dg_fluid_conf_flux_surf_num_comp(&ft.basis, 5), ft.local_ext.volume
  );
  struct gkyl_array *flux_int = gkyl_array_new(GKYL_DOUBLE, 5, ft.local_ext.volume);
  gkyl_array_clear(u, 0.0);
  gkyl_array_clear(p, 0.0);

  struct gkyl_dg_euler_auxfields aux = {.u = u, .p = p};
  struct gkyl_dg_updater_fluid_inp up_inp = {
    .grid = &ft.grid,
    .cbasis = &ft.basis,
    .conf_range = &ft.local,
    .wv_eqn = wv,
    .geom = geom,
    .pos_map = pos_map,
    .aux_inp = &aux,
    .conf_flux_surf = flux,
  };
  up_inp.bc[0] = up_inp.bc[cdim] = GKYL_DG_FLUID_FLUX_BC_ABSORB;
  struct gkyl_dg_updater_fluid *up = gkyl_dg_updater_fluid_inew(&up_inp);
  struct gkyl_dg_eqn *eqn = gkyl_dg_updater_fluid_acquire_eqn(up);

  unsigned seed = 5u;
  euler_random_fill(&ft, gas_gamma, &seed, fluid);
  struct gkyl_range skin_lo[2], skin_up[2], ghost_lo[2], ghost_up[2];
  for (int d = 0; d < cdim; ++d) {
    gkyl_skin_ghost_ranges(
      &skin_lo[d], &ghost_lo[d], d, GKYL_LOWER_EDGE, &ft.local_ext, (int[]){1, 1}
    );
    gkyl_skin_ghost_ranges(
      &skin_up[d], &ghost_up[d], d, GKYL_UPPER_EDGE, &ft.local_ext, (int[]){1, 1}
    );
  }
  // periodic in y
  gkyl_array_copy_range_to_range(fluid, fluid, &ghost_lo[1], &skin_up[1]);
  gkyl_array_copy_range_to_range(fluid, fluid, &ghost_up[1], &skin_lo[1]);

  gkyl_array_clear(rhs, 0.0);
  gkyl_array_clear(cflrate, 0.0);
  gkyl_dg_updater_fluid_advance(up, &ft.local, fluid, cflrate, rhs);

  // The wall faces hold the wall flux of their boundary cell (the ghost cells in x, random
  // states here, are not read): the lower wall on the boundary cell, the upper on the ghost cell.
  const gkyl_dg_fluid_flux_surf_wall_kern_list *wall_kernels = euler_wall_flux_x_kernels;
  struct gkyl_range_iter iter;
  for (int e = 0; e < 2; ++e) {
    gkyl_range_iter_init(&iter, e == 0 ? &skin_lo[0] : &skin_up[0]);
    while (gkyl_range_iter_next(&iter)) {
      int idx_face[2] = {iter.idx[0] + e, iter.idx[1]};
      double ref[10];
      wall_kernels[cdim - 1].kernels[1](
        gkyl_wv_euler_gas_gamma(wv), gkyl_wave_geom_get(geom, idx_face), e == 0 ? -1 : 1,
        gkyl_array_cfetch(fluid, gkyl_range_idx(&ft.local, iter.idx)), ref
      );
      const double *fw = gkyl_array_cfetch(flux, gkyl_range_idx(&ft.local, idx_face));
      for (int k = 0; k < ncd; ++k) {
        TEST_CHECK(fw[k] == ref[k]);
      }
    }
  }

  // Total rate of each conserved quantity: the cell averages of the right-hand side times the cell
  // volume, against the stored wall fluxes integrated over the walls (in through the lower wall,
  // out through the upper one; the interior and periodic faces cancel).
  double total[5] = {0.0}, wall[5] = {0.0}, scale = 0.0;
  double vol = ft.grid.dx[0] * ft.grid.dx[1];
  gkyl_range_iter_init(&iter, &ft.local);
  while (gkyl_range_iter_next(&iter)) {
    const double *r = gkyl_array_cfetch(rhs, gkyl_range_idx(&ft.local, iter.idx));
    for (int m = 0; m < 5; ++m) {
      total[m] += r[m * nb] / 2.0 * vol;
    }
  }
  for (int e = 0; e < 2; ++e) {
    const struct gkyl_range *skin = e == 0 ? &skin_lo[0] : &skin_up[0];
    gkyl_dg_euler_wall_flux(eqn, &ft.grid, 0, e == 0 ? -1 : 1, skin, flux_int);
    gkyl_range_iter_init(&iter, skin);
    while (gkyl_range_iter_next(&iter)) {
      const double *fi = gkyl_array_cfetch(flux_int, gkyl_range_idx(skin, iter.idx));
      for (int m = 0; m < 5; ++m) {
        wall[m] += e == 0 ? fi[m] : -fi[m];
        scale = fmax(scale, fabs(fi[m]));
      }
    }
  }
  TEST_CHECK(scale > 0.01);
  // particles leave through both walls
  TEST_CHECK(wall[0] < 0.0);
  for (int m = 0; m < 5; ++m) {
    TEST_CHECK(fabs(total[m] - wall[m]) < 1e-12 * scale);
    TEST_MSG("component %d: total rate %g, wall fluxes %g", m, total[m], wall[m]);
  }

  gkyl_dg_eqn_release(eqn);
  gkyl_dg_updater_fluid_release(up);
  gkyl_array_release(fluid);
  gkyl_array_release(rhs);
  gkyl_array_release(cflrate);
  gkyl_array_release(u);
  gkyl_array_release(p);
  gkyl_array_release(flux);
  gkyl_array_release(flux_int);
  gkyl_vlasov_position_map_release(pos_map);
  gkyl_wv_eqn_release(wv);
  gkyl_wave_geom_release(geom);
}

static void
test_advection(int cdim, int poly_order)
{
  struct flux_test ft = flux_test_new(cdim, poly_order, (int[]){5, 4, 3});
  int nb = ft.basis.num_basis;
  int nsurf = gkyl_dg_fluid_conf_flux_surf_num_comp(&ft.basis, 1) / cdim;
  double c0 = pow(sqrt(2.0), cdim);
  struct gkyl_wv_eqn *wv = gkyl_wv_advect_new(1.0, false);
  struct gkyl_array *u_i = gkyl_array_new(GKYL_DOUBLE, cdim * nb, ft.local_ext.volume);
  struct gkyl_array *f = gkyl_array_new(GKYL_DOUBLE, nb, ft.local_ext.volume);
  struct gkyl_array *flux = gkyl_array_new(GKYL_DOUBLE, cdim * nsurf, ft.local_ext.volume);
  struct gkyl_dg_fluid_conf_flux_surf *up =
    gkyl_dg_fluid_conf_flux_surf_inew(&(struct gkyl_dg_fluid_conf_flux_surf_inp){
      .conf_basis = &ft.basis,
      .conf_range = &ft.local,
      .wv_eqn = wv,
      .u_i = u_i,
    });

  // Random f; a uniform velocity, positive along x and negative along the other directions.
  double uvel[3] = {0.7, -0.4, -1.3};
  unsigned seed = 3u + 10 * cdim + poly_order;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ft.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&ft.local_ext, iter.idx);
    double *fd = gkyl_array_fetch(f, loc), *ud = gkyl_array_fetch(u_i, loc);
    for (int k = 0; k < nb; ++k) {
      fd[k] = flux_rand(&seed);
    }
    for (int k = 0; k < cdim * nb; ++k) {
      ud[k] = 0.0;
    }
    for (int d = 0; d < cdim; ++d) {
      ud[d * nb] = uvel[d] * c0;
    }
  }
  gkyl_dg_fluid_conf_flux_surf_advance(up, &ft.local, f, flux);

  // At points of every face of the grid: u times f of the upwind cell (the flux of a uniform
  // velocity is a polynomial of the surface basis: the nodal-to-modal transform is exact).
  double worst = 0.0;
  gkyl_range_iter_init(&iter, &ft.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&ft.local, iter.idx);
    for (int dir = 0; dir < cdim; ++dir) {
      int idx_l[3];
      gkyl_copy_int_arr(cdim, iter.idx, idx_l);
      idx_l[dir] -= 1;
      const double *f_up = uvel[dir] > 0.0 ?
                             gkyl_array_cfetch(f, gkyl_range_idx(&ft.local, idx_l)) :
                             gkyl_array_cfetch(f, loc);
      const double *fc = gkyl_array_cfetch(flux, loc);
      for (int n = 0; n < 4; ++n) {
        double z[3] = {0.3 - 0.4 * n, -0.7 + 0.5 * n, 0.2 * n - 0.1};
        z[dir] = uvel[dir] > 0.0 ? 1.0 : -1.0; // the face seen from the upwind cell
        double ref = uvel[dir] * ft.basis.eval_expand(z, f_up);
        worst = fmax(worst, fabs(surf_eval(cdim, poly_order, dir, z, &fc[dir * nsurf]) - ref));
      }
    }
  }
  TEST_CHECK(worst < 1e-13);
  TEST_MSG("cdim=%d p=%d: upwind flux error %g", cdim, poly_order, worst);

  gkyl_dg_fluid_conf_flux_surf_release(up);
  gkyl_array_release(u_i);
  gkyl_array_release(f);
  gkyl_array_release(flux);
  gkyl_wv_eqn_release(wv);
}

static void
test_advection_1x()
{
  for (int p = 1; p <= 3; ++p) {
    test_advection(1, p);
  }
}

static void
test_advection_2x()
{
  for (int p = 1; p <= 3; ++p) {
    test_advection(2, p);
  }
}

static void
test_advection_3x()
{
  for (int p = 1; p <= 2; ++p) {
    test_advection(3, p);
  }
}

static void
test_can_pb_2x(int num_fluids)
{
  int cdim = 2, poly_order = 1;
  struct flux_test ft = flux_test_new(cdim, poly_order, (int[]){5, 4});
  int nb = ft.basis.num_basis, nsurf = 2;
  struct gkyl_wv_eqn *wv = num_fluids == 1 ? gkyl_wv_can_pb_incompress_euler_new() :
                                             gkyl_wv_can_pb_hasegawa_wakatani_new(0.5, false);
  TEST_CHECK(wv->num_equations == num_fluids);
  struct gkyl_array *alpha_surf = gkyl_array_new(GKYL_DOUBLE, cdim * nsurf, ft.local_ext.volume);
  struct gkyl_array *sgn_alpha_surf =
    gkyl_array_new(GKYL_DOUBLE, cdim * nsurf, ft.local_ext.volume);
  struct gkyl_array *const_sgn_alpha = gkyl_array_new(GKYL_INT, cdim, ft.local_ext.volume);
  struct gkyl_array *f = gkyl_array_new(GKYL_DOUBLE, num_fluids * nb, ft.local_ext.volume);
  struct gkyl_array *flux = gkyl_array_new(
    GKYL_DOUBLE, gkyl_dg_fluid_conf_flux_surf_num_comp(&ft.basis, num_fluids), ft.local_ext.volume
  );
  struct gkyl_dg_fluid_conf_flux_surf *up =
    gkyl_dg_fluid_conf_flux_surf_inew(&(struct gkyl_dg_fluid_conf_flux_surf_inp){
      .conf_basis = &ft.basis,
      .conf_range = &ft.local,
      .wv_eqn = wv,
      .alpha_surf = alpha_surf,
      .sgn_alpha_surf = sgn_alpha_surf,
      .const_sgn_alpha = const_sgn_alpha,
    });

  // Random states; characteristics uniform on each face with a sign that varies from cell to cell.
  unsigned seed = 21u + num_fluids;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &ft.local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&ft.local_ext, iter.idx);
    double *fd = gkyl_array_fetch(f, loc), *ad = gkyl_array_fetch(alpha_surf, loc);
    double *sd = gkyl_array_fetch(sgn_alpha_surf, loc);
    int *cd = gkyl_array_fetch(const_sgn_alpha, loc);
    for (int k = 0; k < num_fluids * nb; ++k) {
      fd[k] = flux_rand(&seed);
    }
    for (int d = 0; d < cdim; ++d) {
      double a = 0.2 + flux_rand(&seed);
      ad[d * nsurf] = a * sqrt(2.0);
      ad[d * nsurf + 1] = 0.0;
      sd[d * nsurf] = sd[d * nsurf + 1] = a > 0.0 ? 1.0 : -1.0;
      cd[d] = 1;
    }
  }
  gkyl_dg_fluid_conf_flux_surf_advance(up, &ft.local, f, flux);

  double worst = 0.0;
  gkyl_range_iter_init(&iter, &ft.local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&ft.local, iter.idx);
    const double *ad = gkyl_array_cfetch(alpha_surf, loc), *fc = gkyl_array_cfetch(flux, loc);
    for (int dir = 0; dir < cdim; ++dir) {
      int idx_l[2] = {iter.idx[0], iter.idx[1]};
      idx_l[dir] -= 1;
      double a = ad[dir * nsurf] / sqrt(2.0);
      const double *f_up = a > 0.0 ? gkyl_array_cfetch(f, gkyl_range_idx(&ft.local, idx_l)) :
                                     gkyl_array_cfetch(f, loc);
      for (int m = 0; m < num_fluids; ++m) {
        for (int n = 0; n < 3; ++n) {
          double z[2] = {0.6 - 0.5 * n, -0.3 + 0.4 * n};
          z[dir] = a > 0.0 ? 1.0 : -1.0;
          double ref = a * ft.basis.eval_expand(z, &f_up[m * nb]);
          const double *fm = &fc[dir * num_fluids * nsurf + m * nsurf];
          worst = fmax(worst, fabs(surf_eval(cdim, poly_order, dir, z, fm) - ref));
        }
      }
    }
  }
  TEST_CHECK(worst < 1e-13);
  TEST_MSG("%d fluids: upwind flux error %g", num_fluids, worst);

  gkyl_dg_fluid_conf_flux_surf_release(up);
  gkyl_array_release(alpha_surf);
  gkyl_array_release(sgn_alpha_surf);
  gkyl_array_release(const_sgn_alpha);
  gkyl_array_release(f);
  gkyl_array_release(flux);
  gkyl_wv_eqn_release(wv);
}

static void
test_can_pb_one_fluid_2x()
{
  test_can_pb_2x(1);
}

static void
test_can_pb_two_fluid_2x()
{
  test_can_pb_2x(2);
}

// At polynomial order 1 the Serendipity and tensor bases coincide: the kernel selection of the
// face-flux updater gives the same interface and wall kernels for both (Euler and isothermal
// Euler, 1x to 3x).
static void
test_p1_tensor_kernels(void)
{
  enum gkyl_eqn_type eqn_types[2] = {GKYL_EQN_EULER, GKYL_EQN_ISO_EULER};
  for (int cdim = 1; cdim <= 3; ++cdim) {
    for (int e = 0; e < 2; ++e) {
      struct gkyl_dg_fluid_conf_flux_surf ser = {0}, ten = {0};
      ser.cdim = ten.cdim = cdim;
      fluid_conf_flux_surf_set_kernels(&ser, eqn_types[e], GKYL_BASIS_MODAL_SERENDIPITY, 1);
      fluid_conf_flux_surf_set_kernels(&ten, eqn_types[e], GKYL_BASIS_MODAL_TENSOR, 1);
      TEST_CHECK(ser.face_flux && ser.face_flux == ten.face_flux);
      TEST_CHECK(ser.wall_face_flux && ser.wall_face_flux == ten.wall_face_flux);
      for (int d = 0; d < cdim; ++d) {
        if (eqn_types[e] == GKYL_EQN_EULER) {
          TEST_CHECK(ser.flux_euler[d] && ser.flux_euler[d] == ten.flux_euler[d]);
        } else {
          TEST_CHECK(ser.flux_iso_euler[d] && ser.flux_iso_euler[d] == ten.flux_iso_euler[d]);
        }
        TEST_CHECK(ser.flux_wall[d] && ser.flux_wall[d] == ten.flux_wall[d]);
      }
    }
  }
}

TEST_LIST = {
  {"p1_tensor_kernels", test_p1_tensor_kernels},
  {"num_comp", test_num_comp},
  {"euler_faces_1x", test_euler_faces_1x},
  {"euler_faces_2x", test_euler_faces_2x},
  {"euler_faces_3x", test_euler_faces_3x},
  {"euler_walls_2x", test_euler_walls_2x},
  {"advection_1x", test_advection_1x},
  {"advection_2x", test_advection_2x},
  {"advection_3x", test_advection_3x},
  {"can_pb_one_fluid_2x", test_can_pb_one_fluid_2x},
  {"can_pb_two_fluid_2x", test_can_pb_two_fluid_2x},
  {NULL, NULL}
};
