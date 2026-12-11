// Tests of the face fluxes of Maxwell's equations (gkyl_dg_maxwell_conf_flux_surf), 1x, 2x and 3x,
// Serendipity p = 1 and p = 2, every face of the grid. At points of each face the stored surface
// expansion is
//   Fhat = (F(Q_l) + F(Q_r))/2 - tau s (Q_r - Q_l)/2
// for the Roe flux, with F the flux along the normal of the face, s the speed of each component
// (c for the tangential fields, c e_fact for (E_n, phi), c b_fact for (B_n, psi)) and Q_l, Q_r the
// traces of the fields of the cells left and right of the face divided by the position-map
// Jacobian of that direction, and the same with tau s = c max(1, e_fact, b_fact) for every
// component for the Lax flux. The rate of each face is (2p+1) c max(1, e_fact, b_fact)
// max(1/J_l, 1/J_r)/dx, and a cell adds the larger of the rates of its two faces in each direction
// to its CFL rate. The faces are checked for:
//   * interior faces and faces with the ghost cells, with a different Jacobian in every cell and
//     direction;
//   * flux boundary conditions (tau = 1 on the faces of the edges): a zero exterior on the
//     absorbing lower edges, and on the open upper edges an exterior with the tangential E and B
//     of the held field in the ghost cell, the normal E, phi and normal B of the boundary cell and
//     no psi. The ghost cells of the fields hold large values that must not enter;
//   * the relaxation of the held field on the GKYL_DG_MAXWELL_FLUX_BC_OPEN_RELAX edges: by a
//     fraction towards the mirror image of the boundary cells, nothing else changed, and fully
//     relaxed a zero-gradient flux of the tangential fields;
//   * the updater on the device passes the same checks;
//   * on a grid without a map the wall fluxes are the interface fluxes with the mirror images of
//     the boundary cells in the ghost cells (gkyl_bc_basic).
// With GR fields (the records of a metric at the nodes, c = 1):
//   * the Lax flux in the frame of each face is the Lax flux of the coordinate fluxes and speeds
//     at the nodes, with the same rate, for random states, metrics and Jacobians (Serendipity and
//     Tensor, p = 1 and p = 2);
//   * in a conformally flat metric with a shift along the normal, the upwind flux at a node is the
//     Lax flux plus (smax - |A|)/2 times the jump, |A| from the characteristic speeds;
//   * the CFL rate of a cell takes the larger rate of its two faces in each direction;
//   * the theta-pole faces take the Lax flux of the coordinate fluxes of the boundary cell and its
//     reflection, with the geometry of each face (on the host and on the device).
#include <math.h>
#include <stdlib.h>

#include <acutest.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_basis.h>
#include <gkyl_bc_basic.h>
#include <gkyl_dg_gr_maxwell_divide_Jc.h>
#include <gkyl_dg_maxwell_conf_flux_surf.h>
#include <gkyl_dg_maxwell_conf_flux_surf_priv.h>
#include <gkyl_dg_metric_records.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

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
test_flux(
  int cdim, int poly_order, bool use_flux_bc, enum gkyl_maxwell_frame_rp rp_type, double tau,
  bool use_gpu
)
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
  struct gkyl_array *rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);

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

  struct gkyl_dg_metric_records *records =
    gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
      .grid = &grid,
      .conf_basis = &basis,
      .range = &local_ext,
      .use_gpu = use_gpu,
    });

  struct gkyl_array *em_run = em, *held_run = held, *jacob_run = jacob, *flux_run = flux;
  struct gkyl_array *rate_surf_run = rate_surf, *cflrate_run = cflrate;
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    em_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, em->ncomp, em->size);
    held_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, held->ncomp, held->size);
    jacob_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, jacob->ncomp, jacob->size);
    flux_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, flux->ncomp, flux->size);
    rate_surf_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, rate_surf->ncomp, rate_surf->size);
    cflrate_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, cflrate->ncomp, cflrate->size);
    gkyl_array_copy(em_run, em);
    gkyl_array_copy(held_run, held);
    gkyl_array_copy(jacob_run, jacob);
  }
#endif

  struct gkyl_dg_maxwell_conf_flux_surf_inp inp = {
    .conf_grid = &grid,
    .conf_basis = &basis,
    .conf_range = &local,
    .records = records,
    .jacob_pos = jacob_run,
    .rp_type = rp_type,
    .tau = tau,
    .c = light_speed,
    .chi = e_fact,
    .gamma = b_fact,
    .held = use_flux_bc ? held_run : 0,
    .use_gpu = use_gpu,
  };
  for (int d = 0; d < cdim; ++d) {
    inp.bc[d] = use_flux_bc ? GKYL_DG_MAXWELL_FLUX_BC_ABSORB : GKYL_DG_MAXWELL_FLUX_BC_NONE;
    inp.bc[d + cdim] = use_flux_bc ? GKYL_DG_MAXWELL_FLUX_BC_OPEN : GKYL_DG_MAXWELL_FLUX_BC_NONE;
  }
  struct gkyl_dg_maxwell_conf_flux_surf *up = gkyl_dg_maxwell_conf_flux_surf_inew(&inp);
  gkyl_array_clear(flux_run, 0.0);
  gkyl_array_clear(rate_surf_run, 0.0);
  gkyl_array_clear(cflrate_run, 0.0);
  gkyl_dg_maxwell_conf_flux_surf_advance(up, &local, em_run, rate_surf_run, cflrate_run, flux_run);
  gkyl_array_copy(flux, flux_run);
  gkyl_array_copy(rate_surf, rate_surf_run);
  gkyl_array_copy(cflrate, cflrate_run);
  bool is_lax = rp_type == GKYL_MAXWELL_FRAME_RP_LAX;
  double smax = light_speed * fmax(1.0, fmax(e_fact, b_fact));

  // Two points of each face away from every symmetry line.
  double eta_pts[2][2] = {{0.3, -0.45}, {-0.7, 0.55}};
  double max_err = 0.0, max_flux = 0.0, max_rate_err = 0.0;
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

      // A boundary face of a flux boundary condition has the Jacobian of the boundary cell on both
      // sides.
      double rjac_max = fmax(rjac_l, rjac_r);
      if (use_flux_bc && (is_lower_edge || is_upper_edge)) {
        rjac_max = is_lower_edge ? rjac_r : rjac_l;
      }
      double rate_ref = (2 * poly_order + 1) * smax * rjac_max / grid.dx[dir];
      const double *rate_d = gkyl_array_cfetch(rate_surf, loc_r);
      max_rate_err = fmax(max_rate_err, fabs(rate_d[dir] - rate_ref) / rate_ref);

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
        bool lax_face = is_lax;
        if (use_flux_bc && is_lower_edge) {
          // absorbing: zero exterior
          tau_face = 1.0;
          lax_face = false;
          for (int c = 0; c < 8; ++c) {
            q_l[c] = 0.0;
          }
        }
        if (use_flux_bc && is_upper_edge) {
          // open: held tangential fields, the normal fields of the boundary cell, no psi
          tau_face = 1.0;
          lax_face = false;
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
          double diss = lax_face ? smax : tau_face * speed[c];
          double fhat = 0.5 * (flux_l[c] + flux_r[c]) - 0.5 * diss * (q_r[c] - q_l[c]);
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
    "%dx p%d, %s, %s, tau = %g: largest error %.3e of fluxes up to %.3e", cdim, poly_order,
    use_flux_bc ? "flux BCs" : "ghost cells", is_lax ? "Lax" : "Roe", tau, max_err, max_flux
  );
  TEST_CHECK(max_rate_err < 1.0e-15);
  TEST_MSG("%dx p%d: largest relative error of the face rates %.3e", cdim, poly_order, max_rate_err);

  // CFL rate of each cell: the larger of the rates of its two faces in each direction, summed.
  double max_cfl_err = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local, iter.idx);
    const double *rate_lo = gkyl_array_cfetch(rate_surf, loc);
    double cfl_ref = 0.0;
    for (int dir = 0; dir < cdim; ++dir) {
      int idx_r[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_r);
      idx_r[dir] += 1;
      const double *rate_up = gkyl_array_cfetch(rate_surf, gkyl_range_idx(&local, idx_r));
      cfl_ref += fmax(rate_lo[dir], rate_up[dir]);
    }
    const double *cfl_d = gkyl_array_cfetch(cflrate, loc);
    max_cfl_err = fmax(max_cfl_err, fabs(cfl_d[0] - cfl_ref));
  }
  TEST_CHECK(max_cfl_err == 0.0);

  gkyl_dg_maxwell_conf_flux_surf_release(up);
  // the updater released the references it held
  TEST_CHECK(held_run->ref_count.count == 1);
  TEST_CHECK(jacob_run->ref_count.count == 1);

  gkyl_dg_metric_records_release(records);
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    gkyl_array_release(em_run);
    gkyl_array_release(held_run);
    gkyl_array_release(jacob_run);
    gkyl_array_release(flux_run);
    gkyl_array_release(rate_surf_run);
    gkyl_array_release(cflrate_run);
  }
#endif
  gkyl_array_release(em);
  gkyl_array_release(held);
  gkyl_array_release(jacob);
  gkyl_array_release(flux);
  gkyl_array_release(rate_surf);
  gkyl_array_release(cflrate);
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

  struct gkyl_dg_metric_records *records =
    gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
      .grid = &grid,
      .conf_basis = &basis,
      .range = &local_ext,
      .use_gpu = use_gpu,
    });
  struct gkyl_array *rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);

  struct gkyl_array *em_run = em, *held_run = held, *jacob_run = jacob, *flux_run = flux;
  struct gkyl_array *rate_surf_run = rate_surf, *cflrate_run = cflrate;
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    em_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, em->ncomp, em->size);
    held_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, held->ncomp, held->size);
    jacob_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, jacob->ncomp, jacob->size);
    flux_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, flux->ncomp, flux->size);
    rate_surf_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, rate_surf->ncomp, rate_surf->size);
    cflrate_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, cflrate->ncomp, cflrate->size);
    gkyl_array_copy(em_run, em);
    gkyl_array_copy(held_run, held);
    gkyl_array_copy(jacob_run, jacob);
  }
#endif

  struct gkyl_dg_maxwell_conf_flux_surf_inp inp = {
    .conf_grid = &grid,
    .conf_basis = &basis,
    .conf_range = &local,
    .records = records,
    .jacob_pos = jacob_run,
    .rp_type = GKYL_MAXWELL_FRAME_RP_DEFAULT,
    .tau = 0.0,
    .c = light_speed,
    .chi = e_fact,
    .gamma = b_fact,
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
  gkyl_array_clear(cflrate_run, 0.0);
  gkyl_dg_maxwell_conf_flux_surf_advance(up, &local, em_run, rate_surf_run, cflrate_run, flux_run);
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

  gkyl_dg_metric_records_release(records);
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    gkyl_array_release(em_run);
    gkyl_array_release(held_run);
    gkyl_array_release(jacob_run);
    gkyl_array_release(flux_run);
    gkyl_array_release(rate_surf_run);
    gkyl_array_release(cflrate_run);
  }
#endif
  gkyl_array_release(rate_surf);
  gkyl_array_release(cflrate);
  gkyl_array_release(em);
  gkyl_array_release(held);
  gkyl_array_release(held_old);
  gkyl_array_release(jacob);
  gkyl_array_release(flux);
}

static void
test_flux_all(int cdim, bool use_gpu)
{
  const enum gkyl_maxwell_frame_rp roe = GKYL_MAXWELL_FRAME_RP_ROE;
  for (int poly_order = 1; poly_order <= 2; ++poly_order) {
    test_flux(cdim, poly_order, false, GKYL_MAXWELL_FRAME_RP_DEFAULT, 0.0, use_gpu);
    test_flux(cdim, poly_order, false, roe, 0.6, use_gpu);
    test_flux(cdim, poly_order, false, roe, 1.0, use_gpu);
    test_flux(cdim, poly_order, false, GKYL_MAXWELL_FRAME_RP_LAX, 0.0, use_gpu);
    test_flux(cdim, poly_order, true, roe, 0.0, use_gpu);
    test_flux(cdim, poly_order, true, roe, 0.6, use_gpu);
    test_flux(cdim, poly_order, true, GKYL_MAXWELL_FRAME_RP_LAX, 0.0, use_gpu);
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

// GR fields: the geometry of a metric at the nodes (the records and, at the theta poles, the node
// arrays), with c = 1.
#define GR_MAX_NODES MAXWELL_POLE_MAX_SURF_NODES
#define GR_MAX_COEFF (8 * MAXWELL_FLUX_MAX_CONF_BASIS)

// Kernel tables by direction and basis (0: Serendipity, 1: Tensor).
static const gkyl_dg_maxwell_flux_surf_kern_list *gr_face_tbl[3][2] = {
  {ser_maxwell_flux_surf_x_kernels, tensor_maxwell_flux_surf_x_kernels},
  {ser_maxwell_flux_surf_y_kernels, tensor_maxwell_flux_surf_y_kernels},
  {ser_maxwell_flux_surf_z_kernels, tensor_maxwell_flux_surf_z_kernels}
};
static const gkyl_dg_maxwell_pole_alpha_quad_kern_list *gr_alpha_tbl[3][2] = {
  {ser_maxwell_pole_alpha_quad_x_kernels, tensor_maxwell_pole_alpha_quad_x_kernels},
  {ser_maxwell_pole_alpha_quad_y_kernels, tensor_maxwell_pole_alpha_quad_y_kernels},
  {ser_maxwell_pole_alpha_quad_z_kernels, tensor_maxwell_pole_alpha_quad_z_kernels}
};
static const gkyl_dg_maxwell_pole_flux_kern_list *gr_pole_tbl[3][2] = {
  {ser_maxwell_pole_flux_x_kernels, tensor_maxwell_pole_flux_x_kernels},
  {ser_maxwell_pole_flux_y_kernels, tensor_maxwell_pole_flux_y_kernels},
  {ser_maxwell_pole_flux_z_kernels, tensor_maxwell_pole_flux_z_kernels}
};

static double
rand_range(double lo, double hi)
{
  return lo + (hi - lo) * rand() / (double)RAND_MAX;
}

static void
make_basis(struct gkyl_basis *basis, int bidx, int cdim, int poly_order)
{
  if (bidx == 0) {
    gkyl_cart_modal_serendip(basis, cdim, poly_order);
  } else {
    gkyl_cart_modal_tensor(basis, cdim, poly_order);
  }
}

// Geometry at the nodes of a face or a cell, in the layout of the node arrays: lapse, shift
// [x, y, z], metric and inverse metric [xx, xy, xz, yy, yz, zz], and sqrt(det(gamma)).
struct gr_node_geom {
  double lapse[GR_MAX_NODES];
  double shift[3 * GR_MAX_NODES];
  double h_ij[6 * GR_MAX_NODES];
  double h_ij_inv[6 * GR_MAX_NODES];
  double det_h[GR_MAX_NODES];
};

// Set the metric at node n from a symmetric matrix, with its inverse and sqrt(det).
static void
gr_set_metric(struct gr_node_geom *geo, int num_nodes, int n, const double g[3][3])
{
  const int comp[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  double c00 = g[1][1] * g[2][2] - g[1][2] * g[2][1];
  double c01 = g[1][2] * g[2][0] - g[1][0] * g[2][2];
  double c02 = g[1][0] * g[2][1] - g[1][1] * g[2][0];
  double det = g[0][0] * c00 + g[0][1] * c01 + g[0][2] * c02;
  double inv[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      // Cofactor of g[j][i] over the determinant.
      int i1 = (j + 1) % 3, i2 = (j + 2) % 3, j1 = (i + 1) % 3, j2 = (i + 2) % 3;
      inv[i][j] = (g[i1][j1] * g[i2][j2] - g[i1][j2] * g[i2][j1]) / det;
    }
  }
  for (int c = 0; c < 6; ++c) {
    geo->h_ij[c * num_nodes + n] = g[comp[c][0]][comp[c][1]];
    geo->h_ij_inv[c * num_nodes + n] = inv[comp[c][0]][comp[c][1]];
  }
  geo->det_h[n] = sqrt(det);
}

// Random metric at every node: diagonal in [0.5, 2] and off-diagonal in [-0.2, 0.2] (positive
// definite by diagonal dominance), lapse in [0.5, 1.5], shift components in [-0.3, 0.3].
static void
gr_random_geom(struct gr_node_geom *geo, int num_nodes)
{
  for (int n = 0; n < num_nodes; ++n) {
    double g[3][3];
    for (int i = 0; i < 3; ++i) {
      g[i][i] = rand_range(0.5, 2.0);
      for (int j = i + 1; j < 3; ++j) {
        g[i][j] = g[j][i] = rand_range(-0.2, 0.2);
      }
    }
    gr_set_metric(geo, num_nodes, n, g);
    geo->lapse[n] = rand_range(0.5, 1.5);
    for (int i = 0; i < 3; ++i) {
      geo->shift[i * num_nodes + n] = rand_range(-0.3, 0.3);
    }
  }
}

// Copy the geometry of num_nodes nodes into the node arrays geo[0..4] (lapse, shift, metric,
// inverse metric, sqrt(det)) at loc.
static void
gr_store_geom(struct gkyl_array *const *geo, long loc, int num_nodes, const struct gr_node_geom *g)
{
  const int ncomp[5] = {1, 3, 6, 6, 1};
  const double *vals[5] = {g->lapse, g->shift, g->h_ij, g->h_ij_inv, g->det_h};
  for (int k = 0; k < 5; ++k) {
    double *d = gkyl_array_fetch(geo[k], loc);
    for (int i = 0; i < ncomp[k] * num_nodes; ++i) {
      d[i] = vals[k][i];
    }
  }
}

// Frames of the faces of direction dir at their nodes, from the geometry of the nodes, with the
// records (one cell; the same geometry on the faces of every direction).
static void
gr_face_frames(
  int cdim, int poly_order, int bidx, int dir, int num_nodes, const struct gr_node_geom *geo,
  struct gkyl_gr_face_frame *frames
)
{
  double lower[3] = {0.0}, upper[3] = {1.0, 1.0, 1.0};
  int cells[3] = {1, 1, 1}, idx_lo[3] = {0}, idx_up[3] = {0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range range;
  gkyl_range_init(&range, cdim, idx_lo, idx_up);
  struct gkyl_basis basis;
  make_basis(&basis, bidx, cdim, poly_order);
  int num_vol_nodes = num_nodes * (poly_order + 1);

  const int ncomp[5] = {1, 3, 6, 6, 1};
  struct gkyl_array *surf[5], *vol[5];
  struct gkyl_surf_and_vol_node_arrays nodes[5];
  for (int k = 0; k < 5; ++k) {
    surf[k] = gkyl_array_new(GKYL_DOUBLE, ncomp[k] * num_nodes, 1);
    vol[k] = gkyl_array_new(GKYL_DOUBLE, ncomp[k] * num_vol_nodes, 1);
    gkyl_array_clear(vol[k], 0.0);
    nodes[k] = (struct gkyl_surf_and_vol_node_arrays){0};
    nodes[k].nodal_arr_surf_x_host = nodes[k].nodal_arr_surf_y_host =
      nodes[k].nodal_arr_surf_z_host = surf[k];
    nodes[k].nodal_arr_vol_host = vol[k];
  }
  gr_store_geom(surf, 0, num_nodes, geo);
  struct gkyl_dg_metric_records *records =
    gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
      .grid = &grid,
      .conf_basis = &basis,
      .range = &range,
      .lapse = &nodes[0],
      .shift = &nodes[1],
      .h_ij = &nodes[2],
      .h_ij_inv = &nodes[3],
      .det_h = &nodes[4],
      .use_gpu = false,
    });
  TEST_CHECK(records->stride == 1);
  const struct gkyl_gr_face_frame *all = gkyl_array_cfetch(records->face, 0);
  for (int n = 0; n < num_nodes; ++n) {
    frames[n] = all[dir * records->num_face_rec + n];
  }
  gkyl_dg_metric_records_release(records);
  for (int k = 0; k < 5; ++k) {
    gkyl_array_release(vol[k]);
    gkyl_array_release(surf[k]);
  }
}

// The Lax flux in the frame of each face (the face kernels of the updater with the records of a
// metric) is the Lax flux of the coordinate fluxes and speeds at the nodes (the coordinate kernels
// of the theta poles off a pole: dg_gr_maxwell_alpha_quad with theta_pole = 0, and
// gr_maxwell_pole_flux, which then takes the fields themselves in place of the fields without the
// square root of the determinant), with the same CFL rate, for random states, metrics and
// position-map Jacobians.
static void
test_gr_lax_equals_coord(void)
{
  srand(11);
  gkyl_maxwell_inp meq = {
    .rp_type = GKYL_MAXWELL_FRAME_RP_LAX,
    .tau = 1.0,
    .c = 1.0,
    .chi = 1.3,
    .gamma = 0.7,
  };
  gkyl_dg_gr_maxwell_inp meq_coord = {
    .chi = meq.chi,
    .gamma = meq.gamma,
    .K_phi = 0.0,
    .K_psi = 0.0,
  };
  for (int bidx = 0; bidx < 2; ++bidx) {
    for (int cdim = 1; cdim <= 3; ++cdim) {
      for (int poly_order = 1; poly_order <= 2; ++poly_order) {
        struct gkyl_basis basis;
        make_basis(&basis, bidx, cdim, poly_order);
        int num_nodes = (int)pow(poly_order + 1, cdim - 1);
        int num_out = gkyl_dg_maxwell_conf_flux_surf_num_comp(&basis) / cdim;
        double dxv[3] = {0.3, 0.2, 0.5};
        for (int dir = 0; dir < cdim; ++dir) {
          for (int trial = 0; trial < 4; ++trial) {
            double field_l[GR_MAX_COEFF], field_r[GR_MAX_COEFF];
            for (int k = 0; k < 8 * basis.num_basis; ++k) {
              field_l[k] = rand_range(-1.0, 1.0);
              field_r[k] = rand_range(-1.0, 1.0);
            }
            double jacob_pos_l[9], jacob_pos_r[9];
            for (int k = 0; k < 9; ++k) {
              jacob_pos_l[k] = jacob_pos_r[k] = 1.0;
            }
            double jl = rand_range(0.5, 2.0), jr = rand_range(0.5, 2.0);
            for (int k = 0; k < poly_order + 1; ++k) {
              jacob_pos_l[(poly_order + 1) * dir + k] = jl;
              jacob_pos_r[(poly_order + 1) * dir + k] = jr;
            }
            struct gr_node_geom geo;
            gr_random_geom(&geo, num_nodes);
            struct gkyl_gr_face_frame frames[GR_MAX_NODES];
            gr_face_frames(cdim, poly_order, bidx, dir, num_nodes, &geo, frames);

            double flux_l[8 * GR_MAX_NODES] = {0.0}, flux_r[8 * GR_MAX_NODES] = {0.0};
            double alpha_quad[GR_MAX_NODES] = {0.0};
            gr_alpha_tbl[dir][bidx][cdim - 1].kernels[poly_order](
              &meq_coord, 0, jacob_pos_l, jacob_pos_r, geo.lapse, geo.shift, geo.h_ij, geo.h_ij_inv,
              geo.det_h, field_l, field_r, field_l, field_r, flux_l, flux_r, alpha_quad
            );
            double out_coord[8 * GR_MAX_NODES] = {0.0}, out_frame[8 * GR_MAX_NODES] = {0.0};
            double cfl_coord = gr_pole_tbl[dir][bidx][cdim - 1].kernels[poly_order](
              dxv, jacob_pos_l, jacob_pos_r, flux_l, flux_r, alpha_quad, field_l, field_r, out_coord
            );
            struct gkyl_maxwell_frame_face faces[GR_MAX_NODES];
            for (int n = 0; n < num_nodes; ++n) {
              gkyl_maxwell_frame_face_init(
                meq.chi, meq.gamma, 1.0, frames[n].norm, frames[n].tau1, frames[n].tau2,
                frames[n].lenr, frames[n].shift, &faces[n]
              );
            }
            const struct gkyl_dg_map_face map = {.rjac = {1.0, 1.0}, .area = 1.0};
            double cfl_frame = gr_face_tbl[dir][bidx][cdim - 1].kernels[poly_order](
              &meq, dxv, jacob_pos_l, jacob_pos_r, faces, 1, &map, 0, field_l, field_r, out_frame
            );
            TEST_CHECK(fabs(cfl_frame - cfl_coord) < 1.0e-13 * cfl_coord);
            TEST_MSG(
              "cfl %d %dx p%d dir %d: %.16e %.16e", bidx, cdim, poly_order, dir, cfl_frame,
              cfl_coord
            );
            for (int i = 0; i < num_out; ++i) {
              double tol = 1.0e-13 * fmax(1.0, fabs(out_coord[i]));
              TEST_CHECK(fabs(out_frame[i] - out_coord[i]) < tol);
              TEST_MSG(
                "flux %d %dx p%d dir %d i %d: %.16e %.16e", bidx, cdim, poly_order, dir, i,
                out_frame[i], out_coord[i]
              );
            }
          }
        }
      }
    }
  }
}

// Face flux of gkyl_maxwell_frame_face_flux through a face of the frame given, prepared with the
// correction speeds e_fact and b_fact.
static double
frame_face_flux(
  enum gkyl_maxwell_frame_rp rp_type, double tau, double c, double e_fact, double b_fact,
  const struct gkyl_gr_face_frame *frame, const double *ql, const double *qr, double *flux
)
{
  struct gkyl_maxwell_frame_face face;
  gkyl_maxwell_frame_face_init(
    e_fact, b_fact, 1.0, frame->norm, frame->tau1, frame->tau2, frame->lenr, frame->shift, &face
  );
  return gkyl_maxwell_frame_face_flux(rp_type, tau, c, &face, ql, qr, flux);
}

// Upwind flux at a node of a face in a conformally flat metric gamma_ij = s^2 delta_ij with lapse
// alpha and a shift b along the normal (s, alpha, b differ from node to node). The coordinate
// equations then split: D^n with phi and B^n with psi travel at -+chi/s and -+gamma/s, and the
// tangential pairs at -b +- alpha/s, with characteristics D^t1 +- B^t2 and D^t2 -+ B^t1 (t1, t2 the
// tangential directions following the normal cyclically), as in flat space. |A| of each pair gives
// the upwind dissipation, and the upwind flux is the Lax flux plus (smax - |A|)/2 times the jump,
// smax the largest speed. With equal states the two fluxes agree.
static void
test_gr_roe_conformal(void)
{
  srand(23);
  double chi = 1.3, gam = 0.7;
  int poly_order = 2;
  for (int cdim = 1; cdim <= 3; ++cdim) {
    int num_nodes = (int)pow(poly_order + 1, cdim - 1);
    for (int dir = 0; dir < cdim; ++dir) {
      int t1 = (dir + 1) % 3, t2 = (dir + 2) % 3;
      struct gr_node_geom geo;
      double s[GR_MAX_NODES], b[GR_MAX_NODES];
      for (int n = 0; n < num_nodes; ++n) {
        s[n] = rand_range(0.6, 1.8);
        b[n] = rand_range(-0.8, 0.8);
        double g[3][3] = {{0.0}};
        for (int i = 0; i < 3; ++i) {
          g[i][i] = s[n] * s[n];
        }
        gr_set_metric(&geo, num_nodes, n, g);
        geo.lapse[n] = rand_range(0.5, 1.5);
        for (int i = 0; i < 3; ++i) {
          geo.shift[i * num_nodes + n] = i == dir ? b[n] : 0.0;
        }
      }
      struct gkyl_gr_face_frame frames[GR_MAX_NODES];
      gr_face_frames(cdim, poly_order, 0, dir, num_nodes, &geo, frames);

      for (int n = 0; n < num_nodes; ++n) {
        double ql[8], qr[8], dq[8];
        for (int c = 0; c < 8; ++c) {
          ql[c] = rand_range(-1.0, 1.0);
          qr[c] = rand_range(-1.0, 1.0);
          dq[c] = qr[c] - ql[c];
        }
        double flux_lax[8], flux_up[8];
        double smax_lax = frame_face_flux(
          GKYL_MAXWELL_FRAME_RP_LAX, 1.0, 1.0, chi, gam, &frames[n], ql, qr, flux_lax
        );
        double smax_up = frame_face_flux(
          GKYL_MAXWELL_FRAME_RP_ROE, 1.0, 1.0, chi, gam, &frames[n], ql, qr, flux_up
        );
        double a = geo.lapse[n] / s[n];
        double c_phi = chi / s[n], c_psi = gam / s[n];
        double smax = fmax(fmax(c_phi, c_psi), a + fabs(b[n]));
        TEST_CHECK(smax_up == smax_lax);
        TEST_CHECK(fabs(smax_lax - smax) < 1.0e-14 * smax);
        TEST_MSG("speed %dx dir %d node %d: %.16e %.16e", cdim, dir, n, smax_lax, smax);

        double diss[8];
        diss[dir] = c_phi * dq[dir];
        diss[6] = c_phi * dq[6];
        diss[3 + dir] = c_psi * dq[3 + dir];
        diss[7] = c_psi * dq[7];
        double mu_p = fabs(a - b[n]), mu_m = fabs(-a - b[n]);
        double wp = mu_p * (dq[t1] + dq[3 + t2]), wm = mu_m * (dq[t1] - dq[3 + t2]);
        double vp = mu_p * (dq[t2] - dq[3 + t1]), vm = mu_m * (dq[t2] + dq[3 + t1]);
        diss[t1] = 0.5 * (wp + wm);
        diss[3 + t2] = 0.5 * (wp - wm);
        diss[t2] = 0.5 * (vp + vm);
        diss[3 + t1] = 0.5 * (vm - vp);
        for (int c = 0; c < 8; ++c) {
          double ref = flux_lax[c] + 0.5 * (smax * dq[c] - diss[c]);
          TEST_CHECK(fabs(flux_up[c] - ref) < 1.0e-13 * fmax(1.0, fabs(ref)));
          TEST_MSG(
            "upwind %dx dir %d node %d comp %d: %.16e %.16e", cdim, dir, n, c, flux_up[c], ref
          );
        }

        // Equal states.
        frame_face_flux(GKYL_MAXWELL_FRAME_RP_LAX, 1.0, 1.0, chi, gam, &frames[n], ql, ql, flux_lax);
        frame_face_flux(GKYL_MAXWELL_FRAME_RP_ROE, 1.0, 1.0, chi, gam, &frames[n], ql, ql, flux_up);
        for (int c = 0; c < 8; ++c) {
          TEST_CHECK(fabs(flux_up[c] - flux_lax[c]) < 1.0e-14 * fmax(1.0, fabs(flux_lax[c])));
        }
      }
    }
  }
}

// Lapse at node n of the face that the cell idx owns (its lower face) in either direction. Its
// irregular pattern puts the larger lapse of a cell on its lower face in some cells and on its
// upper face in others, in the last cells of each direction too.
static double
gr_cfl_lapse(const int *idx, int n)
{
  return 1.0 + 0.5 * ((7 * idx[0] * idx[0] + 3 * idx[1] + idx[0] * idx[1]) % 5) + 0.1 * n;
}

// The CFL rate of a cell is the sum over the directions of the larger of the rates of its two
// faces. With a flat metric, zero shift and a lapse above chi and gamma, the rate of a face is
// (2p+1) max(lapse) / dx.
static void
test_gr_cfl_face_max(void)
{
  int cdim = 2, poly_order = 1, num_nodes = poly_order + 1;
  int cells[] = {3, 4}, nghost[] = {1, 1};
  double lower[] = {0.0, 0.0}, upper[] = {1.0, 2.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);
  struct gkyl_basis basis;
  gkyl_cart_modal_serendip(&basis, cdim, poly_order);

  // Lapse, shift, metric, inverse metric and sqrt(det) at the surface nodes of each direction
  // (geo[dir]) and at the volume nodes (geo[cdim]).
  const int ncomp[5] = {1, 3, 6, 6, 1};
  int num_vol_nodes = num_nodes * num_nodes;
  struct gkyl_array *geo[3][5];
  struct gkyl_surf_and_vol_node_arrays nodes[5] = {{0}};
  for (int k = 0; k < 5; ++k) {
    for (int dir = 0; dir < cdim + 1; ++dir) {
      int nn = dir < cdim ? num_nodes : num_vol_nodes;
      geo[dir][k] = gkyl_array_new(GKYL_DOUBLE, ncomp[k] * nn, local_ext.volume);
      gkyl_array_clear(geo[dir][k], 0.0);
    }
    nodes[k].nodal_arr_surf_x = nodes[k].nodal_arr_surf_x_host = geo[0][k];
    nodes[k].nodal_arr_surf_y = nodes[k].nodal_arr_surf_y_host = geo[1][k];
    nodes[k].nodal_arr_vol = nodes[k].nodal_arr_vol_host = geo[cdim][k];
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    for (int dir = 0; dir < cdim + 1; ++dir) {
      int nn = dir < cdim ? num_nodes : num_vol_nodes;
      double *lapse = gkyl_array_fetch(geo[dir][0], loc);
      double *h_ij = gkyl_array_fetch(geo[dir][2], loc);
      double *h_ij_inv = gkyl_array_fetch(geo[dir][3], loc);
      double *det_h = gkyl_array_fetch(geo[dir][4], loc);
      for (int n = 0; n < nn; ++n) {
        lapse[n] = dir < cdim ? gr_cfl_lapse(iter.idx, n) : 1.0;
        // Components xx, yy, zz of the layout [xx, xy, xz, yy, yz, zz].
        const int diag[3] = {0, 3, 5};
        for (int d = 0; d < 3; ++d) {
          h_ij[diag[d] * nn + n] = h_ij_inv[diag[d] * nn + n] = 1.0;
        }
        det_h[n] = 1.0;
      }
    }
  }
  struct gkyl_dg_metric_records *records =
    gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
      .grid = &grid,
      .conf_basis = &basis,
      .range = &local_ext,
      .lapse = &nodes[0],
      .shift = &nodes[1],
      .h_ij = &nodes[2],
      .h_ij_inv = &nodes[3],
      .det_h = &nodes[4],
    });

  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * basis.num_basis, local_ext.volume);
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, cdim * num_nodes, local_ext.volume);
  struct gkyl_array *rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  struct gkyl_array *flux =
    gkyl_array_new(GKYL_DOUBLE, gkyl_dg_maxwell_conf_flux_surf_num_comp(&basis), local_ext.volume);
  gkyl_array_clear(em, 0.0);
  gkyl_array_clear(jacob, 1.0);
  gkyl_array_clear(rate_surf, 0.0);

  const enum gkyl_maxwell_frame_rp rp_types[2] = {
    GKYL_MAXWELL_FRAME_RP_LAX, GKYL_MAXWELL_FRAME_RP_ROE
  };
  for (int r = 0; r < 2; ++r) {
    struct gkyl_dg_maxwell_conf_flux_surf_inp inp = {
      .conf_grid = &grid,
      .conf_basis = &basis,
      .conf_range = &local,
      .records = records,
      .jacob_pos = jacob,
      .rp_type = rp_types[r],
      .tau = 1.0,
      .c = 1.0,
      .chi = 0.5,
      .gamma = 0.5,
      .use_gpu = false,
    };
    struct gkyl_dg_maxwell_conf_flux_surf *up = gkyl_dg_maxwell_conf_flux_surf_inew(&inp);
    gkyl_array_clear(cflrate, 0.0);
    gkyl_dg_maxwell_conf_flux_surf_advance(up, &local, em, rate_surf, cflrate, flux);

    // Last cells of a direction whose larger rate is on the lower or on the upper face.
    int last_lower = 0, last_upper = 0;
    gkyl_range_iter_init(&iter, &local);
    while (gkyl_range_iter_next(&iter)) {
      double expected = 0.0;
      for (int dir = 0; dir < cdim; ++dir) {
        int face_up[2] = {iter.idx[0], iter.idx[1]};
        face_up[dir] += 1;
        double lapse_lo = gr_cfl_lapse(iter.idx, num_nodes - 1);
        double lapse_up = gr_cfl_lapse(face_up, num_nodes - 1);
        expected += (2 * poly_order + 1) * fmax(lapse_lo, lapse_up) / grid.dx[dir];
        if (iter.idx[dir] == local.upper[dir]) {
          last_lower += lapse_lo > lapse_up;
          last_upper += lapse_up > lapse_lo;
        }
      }
      const double *rate = gkyl_array_cfetch(cflrate, gkyl_range_idx(&local, iter.idx));
      TEST_CHECK(fabs(rate[0] - expected) < 1.0e-14 * expected);
      TEST_MSG("rp %d cell (%d, %d): %.16e %.16e", r, iter.idx[0], iter.idx[1], rate[0], expected);
    }
    TEST_CHECK(last_lower > 0 && last_upper > 0);
    gkyl_dg_maxwell_conf_flux_surf_release(up);
  }

  gkyl_array_release(flux);
  gkyl_array_release(cflrate);
  gkyl_array_release(rate_surf);
  gkyl_array_release(jacob);
  gkyl_array_release(em);
  gkyl_dg_metric_records_release(records);
  for (int k = 0; k < 5; ++k) {
    for (int dir = 0; dir < cdim + 1; ++dir) {
      gkyl_array_release(geo[dir][k]);
    }
  }
}

// A theta-pole face (both edges of the theta direction, the second one) takes the Lax flux of the
// coordinate fluxes of the boundary cell and of its reflection (the theta components of D and B
// odd, the others even), computed from the fields of the boundary cell without the square root of
// the determinant of the metric of its nodes, with the geometry of that face (stored on the cell
// that owns it: the boundary cell on the lower edge, the ghost cell beyond it on the upper edge)
// and the position-map Jacobian of the boundary cell on both sides. Every cell has its own
// geometry and Jacobian, and the ghost cells of the fields hold large values that must not enter.
static void
test_gr_theta_pole(int bidx, int poly_order, bool use_gpu)
{
  srand(31);
  int cdim = 2, pole_dir = 1, np = poly_order + 1;
  int cells[] = {3, 4}, nghost[] = {1, 1};
  double lower[] = {1.0, 0.0}, upper[] = {2.0, 3.0};
  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, nghost, &local_ext, &local);
  struct gkyl_basis basis;
  make_basis(&basis, bidx, cdim, poly_order);
  int nb = basis.num_basis, num_nodes = np, num_vol_nodes = np * np;
  int num_comp = gkyl_dg_maxwell_conf_flux_surf_num_comp(&basis), num_comp_dir = num_comp / cdim;

  // Random geometry at the surface nodes of each direction (geo[dir]) and at the volume nodes
  // (geo[cdim]) of every cell.
  const int ncomp[5] = {1, 3, 6, 6, 1};
  struct gkyl_array *geo[3][5];
  struct gkyl_surf_and_vol_node_arrays nodes[5] = {{0}}, nodes_run[5];
  for (int k = 0; k < 5; ++k) {
    for (int g = 0; g < cdim + 1; ++g) {
      int nn = g < cdim ? num_nodes : num_vol_nodes;
      geo[g][k] = gkyl_array_new(GKYL_DOUBLE, ncomp[k] * nn, local_ext.volume);
    }
    nodes[k].nodal_arr_surf_x = nodes[k].nodal_arr_surf_x_host = geo[0][k];
    nodes[k].nodal_arr_surf_y = nodes[k].nodal_arr_surf_y_host = geo[1][k];
    nodes[k].nodal_arr_vol = nodes[k].nodal_arr_vol_host = geo[cdim][k];
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    for (int g = 0; g < cdim + 1; ++g) {
      int nn = g < cdim ? num_nodes : num_vol_nodes;
      struct gr_node_geom gg;
      gr_random_geom(&gg, nn);
      struct gkyl_array *arrs[5] = {geo[g][0], geo[g][1], geo[g][2], geo[g][3], geo[g][4]};
      gr_store_geom(arrs, loc, nn, &gg);
    }
  }
  struct gkyl_dg_metric_records *records =
    gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
      .grid = &grid,
      .conf_basis = &basis,
      .range = &local_ext,
      .lapse = &nodes[0],
      .shift = &nodes[1],
      .h_ij = &nodes[2],
      .h_ij_inv = &nodes[3],
      .det_h = &nodes[4],
      .use_gpu = use_gpu,
    });

  struct gkyl_array *em = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, cdim * np, local_ext.volume);
  struct gkyl_array *flux = gkyl_array_new(GKYL_DOUBLE, num_comp, local_ext.volume);
  struct gkyl_array *rate_surf = gkyl_array_new(GKYL_DOUBLE, cdim, local_ext.volume);
  struct gkyl_array *cflrate = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  fill_array(em, 0.4);
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    double *em_d = gkyl_array_fetch(em, loc);
    if (!gkyl_range_contains_idx(&local, iter.idx)) {
      for (int k = 0; k < em->ncomp; ++k) {
        em_d[k] = 1.0e3;
      }
    }
    double *jacob_d = gkyl_array_fetch(jacob, loc);
    for (int d = 0; d < cdim; ++d) {
      double j = rand_range(0.5, 2.0);
      for (int k = 0; k < np; ++k) {
        jacob_d[d * np + k] = j;
      }
    }
  }

  struct gkyl_array *em_run = em, *jacob_run = jacob, *flux_run = flux;
  struct gkyl_array *rate_surf_run = rate_surf, *cflrate_run = cflrate;
  struct gkyl_array *geo_run[3][5];
  for (int k = 0; k < 5; ++k) {
    nodes_run[k] = nodes[k];
    for (int g = 0; g < cdim + 1; ++g) {
      geo_run[g][k] = geo[g][k];
    }
  }
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    em_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, em->ncomp, em->size);
    jacob_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, jacob->ncomp, jacob->size);
    flux_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, flux->ncomp, flux->size);
    rate_surf_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, rate_surf->ncomp, rate_surf->size);
    cflrate_run = gkyl_array_cu_dev_new(GKYL_DOUBLE, cflrate->ncomp, cflrate->size);
    gkyl_array_copy(em_run, em);
    gkyl_array_copy(jacob_run, jacob);
    for (int k = 0; k < 5; ++k) {
      for (int g = 0; g < cdim + 1; ++g) {
        geo_run[g][k] = gkyl_array_cu_dev_new(GKYL_DOUBLE, geo[g][k]->ncomp, geo[g][k]->size);
        gkyl_array_copy(geo_run[g][k], geo[g][k]);
      }
      nodes_run[k].nodal_arr_surf_x = geo_run[0][k];
      nodes_run[k].nodal_arr_surf_y = geo_run[1][k];
      nodes_run[k].nodal_arr_vol = geo_run[cdim][k];
    }
  }
#endif

  struct gkyl_dg_maxwell_conf_flux_surf_inp inp = {
    .conf_grid = &grid,
    .conf_basis = &basis,
    .conf_range = &local,
    .records = records,
    .jacob_pos = jacob_run,
    .rp_type = GKYL_MAXWELL_FRAME_RP_LAX,
    .tau = 1.0,
    .c = 1.0,
    .chi = 1.3,
    .gamma = 0.7,
    .lapse = &nodes_run[0],
    .shift = &nodes_run[1],
    .h_ij = &nodes_run[2],
    .h_ij_inv = &nodes_run[3],
    .det_h = &nodes_run[4],
    .use_gpu = use_gpu,
  };
  inp.bc[pole_dir] = inp.bc[pole_dir + cdim] = GKYL_DG_MAXWELL_FLUX_BC_THETA_POLE;
  struct gkyl_dg_maxwell_conf_flux_surf *up = gkyl_dg_maxwell_conf_flux_surf_inew(&inp);
  gkyl_array_clear(flux_run, 0.0);
  gkyl_array_clear(rate_surf_run, 0.0);
  gkyl_array_clear(cflrate_run, 0.0);
  gkyl_dg_maxwell_conf_flux_surf_advance(up, &local, em_run, rate_surf_run, cflrate_run, flux_run);
  gkyl_array_copy(flux, flux_run);
  gkyl_array_copy(rate_surf, rate_surf_run);

  // The fields without the square root of the determinant, and the reflection signs of the basis
  // functions and of the components.
  struct gkyl_array *em_no_J = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  gkyl_dg_gr_maxwell_divide_Jc(&basis, &local, &nodes[4], em, em_no_J, false);
  double ones[MAXWELL_FLUX_MAX_CONF_BASIS], sign[MAXWELL_FLUX_MAX_CONF_BASIS];
  for (int k = 0; k < nb; ++k) {
    ones[k] = 1.0;
  }
  basis.flip_odd_sign(pole_dir, ones, sign);
  const double parity[8] = {1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0};
  gkyl_dg_gr_maxwell_inp meq_coord = {.chi = 1.3, .gamma = 0.7, .K_phi = 0.0, .K_psi = 0.0};

  int num_faces = 0;
  double max_err = 0.0, max_flux = 0.0, max_rate_err = 0.0;
  gkyl_range_iter_init(&iter, &local);
  while (gkyl_range_iter_next(&iter)) {
    for (int e = 0; e < 2; ++e) {
      int edge_idx = e == 0 ? local.lower[pole_dir] : local.upper[pole_dir];
      if (iter.idx[pole_dir] != edge_idx) {
        continue;
      }
      num_faces += 1;
      long loc_skin = gkyl_range_idx(&local_ext, iter.idx);
      int idx_face[GKYL_MAX_DIM];
      gkyl_copy_int_arr(cdim, iter.idx, idx_face);
      idx_face[pole_dir] += e;
      long loc_face = gkyl_range_idx(&local_ext, idx_face);

      const double *em_s = gkyl_array_cfetch(em, loc_skin);
      const double *em_no_J_s = gkyl_array_cfetch(em_no_J, loc_skin);
      double em_m[GR_MAX_COEFF], em_no_J_m[GR_MAX_COEFF];
      for (int c = 0; c < 8; ++c) {
        for (int k = 0; k < nb; ++k) {
          em_m[c * nb + k] = parity[c] * sign[k] * em_s[c * nb + k];
          em_no_J_m[c * nb + k] = parity[c] * sign[k] * em_no_J_s[c * nb + k];
        }
      }
      const double *em_l = e == 0 ? em_m : em_s, *em_r = e == 0 ? em_s : em_m;
      const double *nj_l = e == 0 ? em_no_J_m : em_no_J_s, *nj_r = e == 0 ? em_no_J_s : em_no_J_m;
      const double *jacob_s = gkyl_array_cfetch(jacob, loc_skin);

      double flux_l[8 * GR_MAX_NODES] = {0.0}, flux_r[8 * GR_MAX_NODES] = {0.0};
      double alpha_quad[GR_MAX_NODES] = {0.0};
      gr_alpha_tbl[pole_dir][bidx][cdim - 1].kernels[poly_order](
        &meq_coord, 1, jacob_s, jacob_s, gkyl_array_cfetch(geo[pole_dir][0], loc_face),
        gkyl_array_cfetch(geo[pole_dir][1], loc_face),
        gkyl_array_cfetch(geo[pole_dir][2], loc_face),
        gkyl_array_cfetch(geo[pole_dir][3], loc_face),
        gkyl_array_cfetch(geo[pole_dir][4], loc_face), em_l, em_r, nj_l, nj_r, flux_l, flux_r,
        alpha_quad
      );
      double ref[8 * GR_MAX_NODES];
      double rate_ref = gr_pole_tbl[pole_dir][bidx][cdim - 1].kernels[poly_order](
        grid.dx, jacob_s, jacob_s, flux_l, flux_r, alpha_quad, nj_l, nj_r, ref
      );

      const double *flux_d = gkyl_array_cfetch(flux, loc_face);
      for (int i = 0; i < num_comp_dir; ++i) {
        max_err = fmax(max_err, fabs(flux_d[pole_dir * num_comp_dir + i] - ref[i]));
        max_flux = fmax(max_flux, fabs(ref[i]));
      }
      const double *rate_d = gkyl_array_cfetch(rate_surf, loc_face);
      max_rate_err = fmax(max_rate_err, fabs(rate_d[pole_dir] - rate_ref) / rate_ref);
    }
  }
  TEST_CHECK(num_faces == 2 * cells[0]);
  TEST_CHECK(max_flux > 1.0e-2);
  TEST_CHECK(max_err < 1.0e-14 * max_flux);
  TEST_MSG("b%d p%d gpu %d: flux error %.3e of %.3e", bidx, poly_order, use_gpu, max_err, max_flux);
  TEST_CHECK(max_rate_err < 1.0e-15);
  TEST_MSG("b%d p%d gpu %d: rate error %.3e", bidx, poly_order, use_gpu, max_rate_err);

  gkyl_dg_maxwell_conf_flux_surf_release(up);
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    gkyl_array_release(em_run);
    gkyl_array_release(jacob_run);
    gkyl_array_release(flux_run);
    gkyl_array_release(rate_surf_run);
    gkyl_array_release(cflrate_run);
    for (int k = 0; k < 5; ++k) {
      for (int g = 0; g < cdim + 1; ++g) {
        gkyl_array_release(geo_run[g][k]);
      }
    }
  }
#endif
  gkyl_array_release(em_no_J);
  gkyl_array_release(cflrate);
  gkyl_array_release(rate_surf);
  gkyl_array_release(flux);
  gkyl_array_release(jacob);
  gkyl_array_release(em);
  gkyl_dg_metric_records_release(records);
  for (int k = 0; k < 5; ++k) {
    for (int g = 0; g < cdim + 1; ++g) {
      gkyl_array_release(geo[g][k]);
    }
  }
}

static void
test_gr_theta_pole_all(void)
{
  test_gr_theta_pole(0, 1, false);
  test_gr_theta_pole(0, 2, false);
  test_gr_theta_pole(1, 2, false);
}

// On a grid without a map the wall fluxes (GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL and _SYM_WALL) of the
// faces of the edges are the interface fluxes with ghost cells that hold the mirror image of the
// boundary cells (gkyl_bc_basic, GKYL_BC_MAXWELL_PEC and GKYL_BC_MAXWELL_SYM), with the same
// rates, to round-off: the Roe flux at tau = 0, 0.4 and 1 and the Lax flux. The position-map
// Jacobian differs in every interior cell; a ghost cell takes that of its boundary cell.
static void
test_wall_vs_ghost(int cdim, int poly_order, bool use_tensor, bool is_pec)
{
  double lower[] = {-2.0, -1.0, 0.5}, upper[] = {2.0, 2.0, 1.75};
  int cells[] = {4, 3, 2}, ghost[] = {1, 1, 1};
  double light_speed = 1.7, e_fact = 0.6, b_fact = 1.3;

  struct gkyl_rect_grid grid;
  gkyl_rect_grid_init(&grid, cdim, lower, upper, cells);
  struct gkyl_basis basis;
  if (use_tensor) {
    gkyl_cart_modal_tensor(&basis, cdim, poly_order);
  } else {
    gkyl_cart_modal_serendip(&basis, cdim, poly_order);
  }
  int nb = basis.num_basis, np = poly_order + 1;
  struct gkyl_range local, local_ext;
  gkyl_create_grid_ranges(&grid, ghost, &local_ext, &local);

  int num_comp = gkyl_dg_maxwell_conf_flux_surf_num_comp(&basis);
  struct gkyl_array *em_wall = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *em_ghost = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *jacob = gkyl_array_new(GKYL_DOUBLE, cdim * np, local_ext.volume);
  struct gkyl_array *buff = gkyl_array_new(GKYL_DOUBLE, 8 * nb, local_ext.volume);
  struct gkyl_array *flux[2], *rate_surf[2], *cflrate[2];
  for (int w = 0; w < 2; ++w) {
    flux[w] = gkyl_array_new(GKYL_DOUBLE, num_comp, local_ext.volume);
    rate_surf[w] = gkyl_array_new(GKYL_DOUBLE, cdim, local_ext.volume);
    cflrate[w] = gkyl_array_new(GKYL_DOUBLE, 1, local_ext.volume);
  }

  // Large values in the ghost cells of the fields: the wall fluxes do not read them. Each cell
  // takes the Jacobian of the interior cell nearest to it.
  fill_array(em_wall, 1.0);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &local_ext);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&local_ext, iter.idx);
    if (!gkyl_range_contains_idx(&local, iter.idx)) {
      double *em_d = gkyl_array_fetch(em_wall, loc);
      for (int k = 0; k < em_wall->ncomp; ++k) {
        em_d[k] = 1.0e3;
      }
    }
    int idx_in[GKYL_MAX_CDIM];
    for (int d = 0; d < cdim; ++d) {
      idx_in[d] = iter.idx[d] < local.lower[d] ?
                    local.lower[d] :
                    (iter.idx[d] > local.upper[d] ? local.upper[d] : iter.idx[d]);
    }
    long loc_in = gkyl_range_idx(&local, idx_in);
    double *jacob_d = gkyl_array_fetch(jacob, loc);
    for (int d = 0; d < cdim; ++d) {
      for (int k = 0; k < np; ++k) {
        jacob_d[d * np + k] = 1.0 + 0.4 * sin(0.9 * loc_in + 1.7 * d);
      }
    }
  }

  // The mirror images of the boundary cells in the ghost cells.
  gkyl_array_copy(em_ghost, em_wall);
  for (int d = 0; d < cdim; ++d) {
    for (int e = 0; e < 2; ++e) {
      enum gkyl_edge_loc edge = e == 0 ? GKYL_LOWER_EDGE : GKYL_UPPER_EDGE;
      struct gkyl_range skin_r, ghost_r;
      gkyl_skin_ghost_ranges(&skin_r, &ghost_r, d, edge, &local_ext, ghost);
      struct gkyl_bc_basic *bc = gkyl_bc_basic_new(
        d, edge, is_pec ? GKYL_BC_MAXWELL_PEC : GKYL_BC_MAXWELL_SYM, &basis, &skin_r, &ghost_r,
        8 * nb, cdim, false
      );
      gkyl_bc_basic_advance(bc, buff, em_ghost);
      gkyl_bc_basic_release(bc);
    }
  }

  struct gkyl_dg_metric_records *records =
    gkyl_dg_metric_records_new(&(struct gkyl_dg_metric_records_inp){
      .grid = &grid,
      .conf_basis = &basis,
      .range = &local_ext,
    });

  enum gkyl_maxwell_frame_rp rps[4] = {
    GKYL_MAXWELL_FRAME_RP_ROE, GKYL_MAXWELL_FRAME_RP_ROE, GKYL_MAXWELL_FRAME_RP_ROE,
    GKYL_MAXWELL_FRAME_RP_LAX
  };
  double taus[4] = {0.0, 0.4, 1.0, 0.0};
  for (int c = 0; c < 4; ++c) {
    // w = 0: the wall fluxes; w = 1: the interface fluxes with the ghost cells.
    for (int w = 0; w < 2; ++w) {
      struct gkyl_dg_maxwell_conf_flux_surf_inp inp = {
        .conf_grid = &grid,
        .conf_basis = &basis,
        .conf_range = &local,
        .records = records,
        .jacob_pos = jacob,
        .rp_type = rps[c],
        .tau = taus[c],
        .c = light_speed,
        .chi = e_fact,
        .gamma = b_fact,
        .use_gpu = false,
      };
      for (int e = 0; e < 2 * cdim; ++e) {
        inp.bc[e] =
          w == 1 ? GKYL_DG_MAXWELL_FLUX_BC_NONE :
                   (is_pec ? GKYL_DG_MAXWELL_FLUX_BC_PEC_WALL : GKYL_DG_MAXWELL_FLUX_BC_SYM_WALL);
      }
      struct gkyl_dg_maxwell_conf_flux_surf *up = gkyl_dg_maxwell_conf_flux_surf_inew(&inp);
      gkyl_array_clear(flux[w], 0.0);
      gkyl_array_clear(rate_surf[w], 0.0);
      gkyl_array_clear(cflrate[w], 0.0);
      gkyl_dg_maxwell_conf_flux_surf_advance(
        up, &local, w == 0 ? em_wall : em_ghost, rate_surf[w], cflrate[w], flux[w]
      );
      gkyl_dg_maxwell_conf_flux_surf_release(up);
    }

    double max_flux = 0.0, max_err = 0.0, max_rate = 0.0, max_rate_err = 0.0;
    gkyl_range_iter_init(&iter, &local_ext);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&local_ext, iter.idx);
      const double *f_wall = gkyl_array_cfetch(flux[0], loc);
      const double *f_ghost = gkyl_array_cfetch(flux[1], loc);
      for (int k = 0; k < num_comp; ++k) {
        max_flux = fmax(max_flux, fabs(f_ghost[k]));
        max_err = fmax(max_err, fabs(f_wall[k] - f_ghost[k]));
      }
      const double *r_wall = gkyl_array_cfetch(rate_surf[0], loc);
      const double *r_ghost = gkyl_array_cfetch(rate_surf[1], loc);
      for (int d = 0; d < cdim; ++d) {
        max_rate = fmax(max_rate, fabs(r_ghost[d]));
        max_rate_err = fmax(max_rate_err, fabs(r_wall[d] - r_ghost[d]));
      }
      const double *c_wall = gkyl_array_cfetch(cflrate[0], loc);
      const double *c_ghost = gkyl_array_cfetch(cflrate[1], loc);
      max_rate_err = fmax(max_rate_err, fabs(c_wall[0] - c_ghost[0]));
    }
    TEST_CHECK(max_flux > 0.0 && max_err < 1.0e-14 * max_flux);
    TEST_MSG(
      "%dx p%d %s %s rp %d tau %g: largest flux difference %.3e of %.3e", cdim, poly_order,
      use_tensor ? "tensor" : "ser", is_pec ? "PEC" : "SYM", rps[c], taus[c], max_err, max_flux
    );
    TEST_CHECK(max_rate > 0.0 && max_rate_err < 1.0e-14 * max_rate);
    TEST_MSG("largest rate difference %.3e of %.3e", max_rate_err, max_rate);
  }

  gkyl_dg_metric_records_release(records);
  for (int w = 0; w < 2; ++w) {
    gkyl_array_release(flux[w]);
    gkyl_array_release(rate_surf[w]);
    gkyl_array_release(cflrate[w]);
  }
  gkyl_array_release(buff);
  gkyl_array_release(jacob);
  gkyl_array_release(em_ghost);
  gkyl_array_release(em_wall);
}

static void
test_wall_vs_ghost_all(void)
{
  for (int pec = 0; pec < 2; ++pec) {
    for (int p = 1; p <= 3; ++p) {
      test_wall_vs_ghost(1, p, false, pec);
      test_wall_vs_ghost(2, p, false, pec);
    }
    test_wall_vs_ghost(2, 2, true, pec);
    test_wall_vs_ghost(2, 3, true, pec);
    test_wall_vs_ghost(3, 1, false, pec);
    test_wall_vs_ghost(3, 2, false, pec);
    test_wall_vs_ghost(3, 2, true, pec);
  }
}

#ifdef GKYL_HAVE_CUDA
static void
test_gr_theta_pole_device(void)
{
  test_gr_theta_pole(0, 1, true);
  test_gr_theta_pole(1, 2, true);
}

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

// At polynomial order 1 the Serendipity and tensor bases coincide: the kernel selection of the
// face-flux updater gives the same interface, theta-pole and Jacobian kernels for both, in 1x to
// 3x.
static void
test_p1_tensor_kernels(void)
{
  for (int cdim = 1; cdim <= 3; ++cdim) {
    struct gkyl_dg_maxwell_conf_flux_surf ser = {0}, ten = {0};
    ser.cdim = ten.cdim = cdim;
    ser.has_pole = ten.has_pole = true;
    maxwell_conf_flux_surf_set_kernels(&ser, GKYL_BASIS_MODAL_SERENDIPITY, 1);
    maxwell_conf_flux_surf_set_kernels(&ten, GKYL_BASIS_MODAL_TENSOR, 1);
    for (int d = 0; d < cdim; ++d) {
      TEST_CHECK(ser.flux_surf[d] && ser.flux_surf[d] == ten.flux_surf[d]);
      TEST_CHECK(ser.pole_alpha_quad[d] && ser.pole_alpha_quad[d] == ten.pole_alpha_quad[d]);
      TEST_CHECK(ser.pole_flux[d] && ser.pole_flux[d] == ten.pole_flux[d]);
    }
    TEST_CHECK(ser.divide_Jc && ser.divide_Jc == ten.divide_Jc);
  }
}

TEST_LIST = {
  {"p1_tensor_kernels", test_p1_tensor_kernels},
  {"flux_1x", test_flux_1x},
  {"flux_2x", test_flux_2x},
  {"flux_3x", test_flux_3x},
  {"gr_lax_equals_coord", test_gr_lax_equals_coord},
  {"gr_roe_conformal", test_gr_roe_conformal},
  {"gr_cfl_face_max", test_gr_cfl_face_max},
  {"gr_theta_pole", test_gr_theta_pole_all},
  {"wall_vs_ghost", test_wall_vs_ghost_all},
#ifdef GKYL_HAVE_CUDA
  {"flux_device_2x", test_flux_device_2x},
  {"flux_device_3x", test_flux_device_3x},
  {"gr_theta_pole_device", test_gr_theta_pole_device},
#endif
  {NULL, NULL}
};
