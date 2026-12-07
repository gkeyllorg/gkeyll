// Tests of the face fluxes of Maxwell's equations (gkyl_dg_maxwell_conf_flux_surf), 1x, 2x and 3x,
// Serendipity p = 1 and p = 2, every face of the grid. At points of each face the stored surface
// expansion is
//   Fhat = (F(Q_l) + F(Q_r))/2 - tau s (Q_r - Q_l)/2,
// with F the flux along the normal of the face, s the speed of each component (c for the
// tangential fields, c e_fact for (E_n, phi), c b_fact for (B_n, psi)) and Q_l, Q_r the traces of
// the fields of the cells left and right of the face divided by the position-map Jacobian of that
// direction:
//   * interior faces and faces with the ghost cells, with a different Jacobian in every cell and
//     direction;
//   * flux boundary conditions (tau = 1 on the faces of the edges): a zero exterior on the
//     absorbing lower edges, and on the open upper edges an exterior with the tangential E and B
//     of the held field in the ghost cell, the normal E, phi and normal B of the boundary cell and
//     no psi. The ghost cells of the fields hold large values that must not enter;
//   * the relaxation of the held field on the GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX edges: by a
//     fraction towards the mirror image of the boundary cells, nothing else changed, and fully
//     relaxed a zero-gradient flux of the tangential fields;
//   * the updater on the device passes the same checks.
#include <math.h>

#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_dg_maxwell_conf_flux_surf.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wv_maxwell.h>

// A different, non-symmetric value in every coefficient of every cell.
static void
fill_array(struct gkyl_array *arr, double phase)
{
  for (long i = 0; i < arr->size; ++i) {
    double *arr_d = gkyl_array_fetch(arr, i);
    for (int k = 0; k < arr->ncomp; ++k) {
      arr_d[k] = sin(phase + 0.7 * i + 1.3 * k);
    }
  }
}

// Flux of Maxwell's equations along the direction dir, written out with (dir, a, b) cyclic.
static void
maxwell_flux_ref(int dir, double c, double e_fact, double b_fact, const double *q, double *flux)
{
  int a = (dir + 1) % 3, b = (dir + 2) % 3;
  double c2 = c * c;
  flux[dir] = e_fact * c2 * q[6];
  flux[a] = c2 * q[3 + b];
  flux[b] = -c2 * q[3 + a];
  flux[3 + dir] = b_fact * q[7];
  flux[3 + a] = -q[b];
  flux[3 + b] = q[a];
  flux[6] = e_fact * q[dir];
  flux[7] = b_fact * c2 * q[3 + dir];
}

static void
test_flux(int cdim, int poly_order, bool use_flux_bc, double tau, bool use_gpu)
{
  double lower[] = {-2.0, -1.0, 0.5}, upper[] = {2.0, 2.0, 1.75};
  int cells[] = {4, 3, 2}, ghost[] = {1, 1, 1};
  double light_speed = 1.7, e_fact = 0.6, b_fact = 1.3;

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis, surf_basis;
  gkyl_cart_modal_serendip(&basis, cdim, poly_order);
  if (cdim > 1) {
    gkyl_cart_modal_serendip(&surf_basis, cdim - 1, poly_order);
  }
  int nb = basis.num_basis, ns = cdim > 1 ? surf_basis.num_basis : 1, np = poly_order + 1;

  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *held = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, cdim * np, local_ext.volume);
  int num_comp = gkyl_dg_maxwell_conf_flux_surf_num_comp(&basis);
  TEST_CHECK(num_comp == cdim * 8 * ns);
  struct gkyl_array *flux = gkyl_array_new(GKYL_DOUBLE, num_comp, local_ext.volume);

  fill_array(em, 1.0);
  fill_array(held, 2.5);
  gkyl_array_clear(jacob, 1.0);
  if (use_flux_bc) {
    // Large values in the ghost cells of the fields: the flux boundary conditions do not read them.
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      if (!gkyl_range_contains_idx(&local, iter.idx)) {
        double *em_d = gkyl_array_fetch(em, gkyl_range_idx(&local_ext, iter.idx));
        for (int k = 0; k < em->ncomp; ++k) {
          em_d[k] = 1.0e3;
        }
      }
    }
  } else {
    // A different Jacobian in every cell and direction.
    for (long i = 0; i < jacob->size; ++i) {
      double *jacob_d = gkyl_array_fetch(jacob, i);
      for (int d = 0; d < cdim; ++d) {
        for (int k = 0; k < np; ++k) {
          jacob_d[d * np + k] = 1.0 + 0.4 * sin(0.9 * i + 1.7 * d);
        }
      }
    }
  }

  struct gkyl_wv_eqn *maxwell = gkyl_wv_maxwell_new(light_speed, e_fact, b_fact, use_gpu);
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, use_gpu);

  struct gkyl_array *em_run = em, *held_run = held, *jacob_run = jacob, *flux_run = flux;
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    em_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, em->ncomp, em->size);
    held_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, held->ncomp, held->size);
    jacob_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, jacob->ncomp, jacob->size);
    flux_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, flux->ncomp, flux->size);
    gkyl_array_copy(em_run, em);
    gkyl_array_copy(held_run, held);
    gkyl_array_copy(jacob_run, jacob);
  }
#endif

  struct gkyl_dg_maxwell_conf_flux_surf_inp inp = {
    .conf_basis = &basis,
    .conf_range = &local,
    .wv_eqn = maxwell,
    .geom = geom,
    .jacob_pos = jacob_run,
    .tau = tau,
    .held = use_flux_bc ? held_run : 0,
    .use_gpu = use_gpu,
  };
  for (int d = 0; d < cdim; ++d) {
    inp.bc[d] = use_flux_bc ? GKYL_DG_MAXWELL_FLUX_BC_ABSORB : GKYL_DG_MAXWELL_FLUX_BC_NONE;
    inp.bc[d + cdim] = use_flux_bc ? GKYL_DG_MAXWELL_FLUX_BC_OPEN : GKYL_DG_MAXWELL_FLUX_BC_NONE;
  }
  struct gkyl_dg_maxwell_conf_flux_surf *up = gkyl_dg_maxwell_conf_flux_surf_inew(&inp);
  gkyl_array_clear(flux_run, 0.0);
  gkyl_dg_maxwell_conf_flux_surf_advance(up, &local, em_run, flux_run);
  gkyl_array_copy(flux, flux_run);

  // Two points of each face away from every symmetry line.
  double eta_pts[2][2] = {{0.3, -0.45}, {-0.7, 0.55}};
  double max_err = 0.0, max_flux = 0.0;
  int num_faces = 0;
  for (int dir = 0; dir < cdim; ++dir) {
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      // Faces of direction dir, each stored on the cell to its right.
      bool is_face = iter.idx[dir] >= local.lower[dir] && iter.idx[dir] <= local.upper[dir] + 1;
      for (int d = 0; d < cdim; ++d) {
        if (d != dir) {
          is_face = is_face && iter.idx[d] >= local.lower[d] && iter.idx[d] <= local.upper[d];
        }
      }
      if (!is_face) {
        continue;
      }
      num_faces += 1;
      bool is_lower_edge = iter.idx[dir] == local.lower[dir];
      bool is_upper_edge = iter.idx[dir] == local.upper[dir] + 1;
      int idx_l[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_l);
      idx_l[dir] -= 1;
      long loc_l = gkyl_range_idx(&local_ext, idx_l), loc_r = gkyl_range_idx(&local_ext, iter.idx);
      const double *em_l = gkyl_array_cfetch(em, loc_l), *em_r = gkyl_array_cfetch(em, loc_r);
      const double *held_r = gkyl_array_cfetch(held, loc_r);
      double rjac_l = 1.0 / ((const double *)gkyl_array_cfetch(jacob, loc_l))[dir * np];
      double rjac_r = 1.0 / ((const double *)gkyl_array_cfetch(jacob, loc_r))[dir * np];
      const double *flux_d = gkyl_array_cfetch(flux, loc_r);

      for (int pt = 0; pt < 2; ++pt) {
        double xi_l[3], xi_r[3], eta[2];
        int t = 0;
        for (int d = 0; d < cdim; ++d) {
          if (d == dir) {
            xi_l[d] = 1.0;
            xi_r[d] = -1.0;
          } else {
            xi_l[d] = xi_r[d] = eta[t] = eta_pts[pt][t];
            t += 1;
          }
        }
        double q_l[8], q_r[8], h_r[8];
        for (int c = 0; c < 8; ++c) {
          q_l[c] = rjac_l * basis.eval_expand(xi_l, &em_l[c * nb]);
          q_r[c] = rjac_r * basis.eval_expand(xi_r, &em_r[c * nb]);
          h_r[c] = basis.eval_expand(xi_r, &held_r[c * nb]);
        }
        double tau_face = tau;
        if (use_flux_bc && is_lower_edge) {
          // absorbing: zero exterior
          tau_face = 1.0;
          for (int c = 0; c < 8; ++c) {
            q_l[c] = 0.0;
          }
        }
        if (use_flux_bc && is_upper_edge) {
          // open: held tangential fields, the normal fields of the boundary cell, no psi
          tau_face = 1.0;
          for (int c = 0; c < 8; ++c) {
            q_r[c] = h_r[c];
          }
          q_r[dir] = q_l[dir];
          q_r[6] = q_l[6];
          q_r[3 + dir] = q_l[3 + dir];
          q_r[7] = 0.0;
        }
        double speed[8];
        for (int c = 0; c < 3; ++c) {
          speed[c] = speed[3 + c] = light_speed;
        }
        speed[dir] = speed[6] = light_speed * e_fact;
        speed[3 + dir] = speed[7] = light_speed * b_fact;

        double flux_l[8], flux_r[8];
        maxwell_flux_ref(dir, light_speed, e_fact, b_fact, q_l, flux_l);
        maxwell_flux_ref(dir, light_speed, e_fact, b_fact, q_r, flux_r);
        for (int c = 0; c < 8; ++c) {
          double fhat =
            0.5 * (flux_l[c] + flux_r[c]) - 0.5 * tau_face * speed[c] * (q_r[c] - q_l[c]);
          const double *flux_c = &flux_d[dir * 8 * ns + c * ns];
          double stored = cdim > 1 ? surf_basis.eval_expand(eta, flux_c) : flux_c[0];
          max_err = fmax(max_err, fabs(stored - fhat));
          max_flux = fmax(max_flux, fabs(fhat));
        }
      }
    }
  }
  TEST_CHECK(num_faces > 0);
  TEST_CHECK(max_err < 1.0e-13 * max_flux);
  TEST_MSG(
    "%dx p%d, %s, tau = %g: largest error %.3e of fluxes up to %.3e", cdim, poly_order,
    use_flux_bc ? "flux BCs" : "ghost cells", tau, max_err, max_flux
  );

  gkyl_dg_maxwell_conf_flux_surf_release(up);
  // the updater released the references it held
  TEST_CHECK(held_run->ref_count.count == 1);
  TEST_CHECK(jacob_run->ref_count.count == 1);

  gkyl_wv_eqn_release(maxwell);
  gkyl_wave_geom_release(geom);
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    gkyl_array_release(em_run);
    gkyl_array_release(held_run);
    gkyl_array_release(jacob_run);
    gkyl_array_release(flux_run);
  }
#endif
  gkyl_array_release(em);
  gkyl_array_release(held);
  gkyl_array_release(jacob);
  gkyl_array_release(flux);
}

// Relaxation of the held field (gkyl_dg_maxwell_conf_flux_surf_relax_held). Every edge relaxes
// except the upper edge of the last direction, which is open. With the fraction 0.3 the held field
// of each ghost cell beyond a boundary cell of a relaxing edge moves by that fraction to the mirror
// image of the boundary cell, and the held field of every other cell is unchanged; after the
// fraction 1 the tangential components of the flux on the faces of a relaxing edge are the fluxes
// of the trace of the boundary cell (a zero-gradient boundary for the tangential fields).
static void
test_relax(int cdim, int poly_order, bool use_gpu)
{
  double lower[] = {-2.0, -1.0, 0.5}, upper[] = {2.0, 2.0, 1.75};
  int cells[] = {4, 3, 2}, ghost[] = {1, 1, 1};
  double light_speed = 1.7, e_fact = 0.6, b_fact = 1.3, frac = 0.3;

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis, surf_basis;
  gkyl_cart_modal_serendip(&basis, cdim, poly_order);
  if (cdim > 1) {
    gkyl_cart_modal_serendip(&surf_basis, cdim - 1, poly_order);
  }
  int nb = basis.num_basis, ns = cdim > 1 ? surf_basis.num_basis : 1, np = poly_order + 1;

  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *held = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *held_old = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, cdim * np, local_ext.volume);
  struct gkyl_array *flux =
    gkyl_array_new(GKYL_DOUBLE, gkyl_dg_maxwell_conf_flux_surf_num_comp(&basis), local_ext.volume);
  fill_array(em, 1.0);
  fill_array(held, 2.5);
  gkyl_array_copy(held_old, held);
  gkyl_array_clear(jacob, 1.0);

  struct gkyl_wv_eqn *maxwell = gkyl_wv_maxwell_new(light_speed, e_fact, b_fact, use_gpu);
  struct gkyl_wave_geom *geom = gkyl_wave_geom_new(&grid, &local_ext, 0, 0, use_gpu);

  struct gkyl_array *em_run = em, *held_run = held, *jacob_run = jacob, *flux_run = flux;
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    em_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, em->ncomp, em->size);
    held_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, held->ncomp, held->size);
    jacob_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, jacob->ncomp, jacob->size);
    flux_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, flux->ncomp, flux->size);
    gkyl_array_copy(em_run, em);
    gkyl_array_copy(held_run, held);
    gkyl_array_copy(jacob_run, jacob);
  }
#endif

  struct gkyl_dg_maxwell_conf_flux_surf_inp inp = {
    .conf_basis = &basis,
    .conf_range = &local,
    .wv_eqn = maxwell,
    .geom = geom,
    .jacob_pos = jacob_run,
    .tau = 0.0,
    .held = held_run,
    .use_gpu = use_gpu,
  };
  bool relaxes[2 * GKYL_MAX_CDIM];
  for (int e = 0; e < 2 * cdim; ++e) {
    relaxes[e] = e != 2 * cdim - 1;
    inp.bc[e] = relaxes[e] ? GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX : GKYL_DG_MAXWELL_FLUX_BC_OPEN;
  }
  struct gkyl_dg_maxwell_conf_flux_surf *up = gkyl_dg_maxwell_conf_flux_surf_inew(&inp);

  gkyl_dg_maxwell_conf_flux_surf_relax_held(up, frac, em_run);
  gkyl_array_copy(held, held_run);

  double max_relax = 0.0, max_other = 0.0;
  int num_relaxed = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    const double *new_d = gkyl_array_cfetch(held, loc), *old_d = gkyl_array_cfetch(held_old, loc);
    // A ghost cell beyond a boundary cell lies outside of the local range in one direction only.
    int num_out = 0, dir = 0, edge = 0;
    for (int d = 0; d < cdim; ++d) {
      if (iter.idx[d] < local.lower[d] || iter.idx[d] > local.upper[d]) {
        num_out += 1;
        dir = d;
        edge = iter.idx[d] < local.lower[d] ? d : d + cdim;
      }
    }
    if (num_out == 1 && relaxes[edge]) {
      num_relaxed += 1;
      int idx_skin[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_skin);
      idx_skin[dir] += edge < cdim ? 1 : -1;
      const double *skin_d = gkyl_array_cfetch(em, gkyl_range_idx(&local_ext, idx_skin));
      for (int c = 0; c < 8; ++c) {
        double mirror[64];
        basis.flip_odd_sign(dir, &skin_d[c * nb], mirror);
        for (int k = 0; k < nb; ++k) {
          double expect = old_d[c * nb + k] + frac * (mirror[k] - old_d[c * nb + k]);
          max_relax = fmax(max_relax, fabs(new_d[c * nb + k] - expect));
        }
      }
    } else {
      for (int k = 0; k < held->ncomp; ++k) {
        max_other = fmax(max_other, fabs(new_d[k] - old_d[k]));
      }
    }
  }
  TEST_CHECK(num_relaxed > 0);
  TEST_CHECK(max_relax < 1.0e-14);
  TEST_MSG("%dx p%d: relaxed held field off by %.3e", cdim, poly_order, max_relax);
  TEST_CHECK(max_other == 0.0);
  TEST_MSG(
    "%dx p%d: held field changed by %.3e off the relaxing edges", cdim, poly_order, max_other
  );

  // Fully relaxed: zero-gradient tangential fields on the faces of the relaxing edges.
  gkyl_dg_maxwell_conf_flux_surf_relax_held(up, 1.0, em_run);
  gkyl_array_clear(flux_run, 0.0);
  gkyl_dg_maxwell_conf_flux_surf_advance(up, &local, em_run, flux_run);
  gkyl_array_copy(flux, flux_run);

  double eta_pts[2][2] = {{0.3, -0.45}, {-0.7, 0.55}};
  double max_err = 0.0, max_flux = 0.0;
  for (int e = 0; e < 2 * cdim; ++e) {
    if (!relaxes[e]) {
      continue;
    }
    int dir = e % cdim, a = (dir + 1) % 3, b = (dir + 2) % 3;
    bool is_lower = e < cdim;
    struct gkyl_range skin_range;
    if (is_lower) {
      gkyl_range_shorten_from_above(&skin_range, &local, dir, 1);
    } else {
      gkyl_range_shorten_from_below(&skin_range, &local, dir, 1);
    }
    gkyl_range_iter_init(&iter, &skin_range);
    while (gkyl_range_iter_next(&iter)) {
      const double *skin_d = gkyl_array_cfetch(em, gkyl_range_idx(&local_ext, iter.idx));
      // The face is stored on the cell to its right: the boundary cell on a lower edge, the ghost
      // cell on an upper edge.
      int idx_face[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_face);
      idx_face[dir] += is_lower ? 0 : 1;
      const double *flux_d = gkyl_array_cfetch(flux, gkyl_range_idx(&local_ext, idx_face));
      for (int pt = 0; pt < 2; ++pt) {
        double xi[3], eta[2];
        int t = 0;
        for (int d = 0; d < cdim; ++d) {
          if (d == dir) {
            xi[d] = is_lower ? -1.0 : 1.0;
          } else {
            xi[d] = eta[t] = eta_pts[pt][t];
            t += 1;
          }
        }
        double q_skin[8], flux_skin[8];
        for (int c = 0; c < 8; ++c) {
          q_skin[c] = basis.eval_expand(xi, &skin_d[c * nb]);
        }
        maxwell_flux_ref(dir, light_speed, e_fact, b_fact, q_skin, flux_skin);
        int tang[4] = {a, b, 3 + a, 3 + b};
        for (int i = 0; i < 4; ++i) {
          const double *flux_c = &flux_d[dir * 8 * ns + tang[i] * ns];
          double stored = cdim > 1 ? surf_basis.eval_expand(eta, flux_c) : flux_c[0];
          max_err = fmax(max_err, fabs(stored - flux_skin[tang[i]]));
          max_flux = fmax(max_flux, fabs(flux_skin[tang[i]]));
        }
      }
    }
  }
  TEST_CHECK(max_err < 1.0e-13 * max_flux);
  TEST_MSG(
    "%dx p%d: tangential fluxes of the fully relaxed edges off by %.3e of fluxes up to %.3e", cdim,
    poly_order, max_err, max_flux
  );

  gkyl_dg_maxwell_conf_flux_surf_release(up);
  TEST_CHECK(held_run->ref_count.count == 1);

  gkyl_wv_eqn_release(maxwell);
  gkyl_wave_geom_release(geom);
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    gkyl_array_release(em_run);
    gkyl_array_release(held_run);
    gkyl_array_release(jacob_run);
    gkyl_array_release(flux_run);
  }
#endif
  gkyl_array_release(em);
  gkyl_array_release(held);
  gkyl_array_release(held_old);
  gkyl_array_release(jacob);
  gkyl_array_release(flux);
}

static void
test_flux_all(int cdim, bool use_gpu)
{
  for (int poly_order = 1; poly_order <= 2; ++poly_order) {
    test_flux(cdim, poly_order, false, 0.0, use_gpu);
    test_flux(cdim, poly_order, false, 0.6, use_gpu);
    test_flux(cdim, poly_order, false, 1.0, use_gpu);
    test_flux(cdim, poly_order, true, 0.0, use_gpu);
    test_flux(cdim, poly_order, true, 0.6, use_gpu);
    test_relax(cdim, poly_order, use_gpu);
  }
}

static void
test_flux_1x(void)
{
  test_flux_all(1, false);
}

static void
test_flux_2x(void)
{
  test_flux_all(2, false);
}

static void
test_flux_3x(void)
{
  test_flux_all(3, false);
}

#ifdef GKYL_HAVE_CUDA
static void
test_flux_device_2x(void)
{
  test_flux_all(2, true);
}

static void
test_flux_device_3x(void)
{
  test_flux_all(3, true);
}
#endif

TEST_LIST = {
  {"flux_1x", test_flux_1x},
  {"flux_2x", test_flux_2x},
  {"flux_3x", test_flux_3x},
#ifdef GKYL_HAVE_CUDA
  {"flux_device_2x", test_flux_device_2x},
  {"flux_device_3x", test_flux_device_3x},
#endif
  {NULL, NULL}
};
