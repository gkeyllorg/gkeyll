#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_bin_ops_priv.h>
#include <gkyl_dg_calc_pkpm_vars.h>
#include <gkyl_dg_calc_pkpm_vars_priv.h>
#include <gkyl_util.h>

gkyl_dg_calc_pkpm_vars *
gkyl_dg_calc_pkpm_vars_inew(const struct gkyl_dg_calc_pkpm_vars_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_calc_pkpm_vars_cu_dev_inew(inp);
  }
#endif
  gkyl_dg_calc_pkpm_vars *up = gkyl_malloc(sizeof(gkyl_dg_calc_pkpm_vars));

  up->conf_grid = *inp->conf_grid;
  int cdim = inp->conf_basis->ndim;
  int poly_order = inp->conf_basis->poly_order;
  enum gkyl_basis_type b_type = inp->conf_basis->b_type;
  up->cdim = cdim;
  up->poly_order = poly_order;
  dg_calc_pkpm_vars_set_geom(up, inp);
  dg_calc_pkpm_vars_set_edges(up, inp);
  up->faces.to_modal = dg_pkpm_map_grad_choose_face_to_modal(up->cdim);

  for (int d = 0; d < cdim; ++d) {
    up->pkpm_in_cell_grad[d] = choose_pkpm_in_cell_grad_kern(b_type, cdim, poly_order, d);
  }
  up->pkpm_closure = choose_pkpm_closure_kern(b_type, cdim, poly_order);
  up->pkpm_prim = choose_pkpm_prim_kern(b_type, cdim, poly_order);
  up->pkpm_int = choose_pkpm_int_kern(b_type, cdim, poly_order);
  up->pkpm_grad_ln_n = choose_pkpm_grad_ln_n_kern(b_type, cdim, poly_order);
  up->pkpm_normalize = choose_pkpm_normalize_kern(b_type, cdim, poly_order);
  up->pkpm_transverse = choose_pkpm_transverse_kern(b_type, cdim, poly_order);
  up->pkpm_source = choose_pkpm_source_kern(b_type, cdim, poly_order);
  up->pkpm_diag = choose_pkpm_diag_kern(b_type, cdim, poly_order);
  // every kernel exists for the basis (p=1 serendipity)
  for (int d = 0; d < cdim; ++d) {
    assert(up->pkpm_in_cell_grad[d]);
  }
  assert(up->pkpm_closure && up->pkpm_prim && up->pkpm_int && up->pkpm_grad_ln_n);
  assert(up->pkpm_normalize && up->pkpm_transverse);
  assert(up->pkpm_source && up->pkpm_diag);
  up->num_null_rho_dev = 0;
  up->closure_cond_min = 1.0;
  up->closure_cond_min_dev = 0;

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host

  return up;
}

int
gkyl_dg_calc_pkpm_vars_closure(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_vlasov_velocity_map *vel_map,
  const struct gkyl_array *norm_moms, const struct gkyl_array *rhs_moms,
  const struct gkyl_array *bvar, const struct gkyl_array *wnode, const struct gkyl_array *theta,
  const struct gkyl_array *fin, struct gkyl_array *c_0, struct gkyl_array *alpha_0,
  struct gkyl_array *c_h, struct gkyl_array *a_perp, struct gkyl_array *vel_flux_surf,
  struct gkyl_array *cflrate
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(alpha_0)) {
    return gkyl_dg_calc_pkpm_vars_closure_cu(
      up, conf_range, phase_range, vel_map, norm_moms, rhs_moms, bvar, wnode, theta, fin, c_0,
      alpha_0, c_h, a_perp, vel_flux_surf, cflrate
    );
  }
#endif
  int cdim = conf_range->ndim;
  // the physical ends of the velocity grid, and the w-face nodes of a configuration cell
  double w_lo, w_up;
  pkpm_vel_map_bounds(vel_map, &w_lo, &w_up);
  struct pkpm_vel_map vm = pkpm_vel_map_borrow(vel_map);
  int v_lo = phase_range->lower[cdim], v_up = phase_range->upper[cdim];
  int num_nodes = 1;
  for (int d = 0; d < cdim; ++d) {
    num_nodes *= 5;
  }
  int idx[GKYL_MAX_DIM];
  double rate_coef[PKPM_CLOSURE_RATE_COEF], cond[1];
  int num_null = 0;
  double cond_min = 1.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    gkyl_copy_int_arr(cdim, iter.idx, idx);
    idx[cdim] = phase_range->lower[cdim];
    long plo = gkyl_range_idx(phase_range, idx);
    idx[cdim] = phase_range->upper[cdim];
    long pup = gkyl_range_idx(phase_range, idx);
    idx[cdim] =
      phase_range->upper[cdim] + 1; // velocity ghost cell: its slot is the upper edge face
    long pgh = gkyl_range_idx(phase_range, idx);
    // an edge trace is divided by the Jacobian of its own velocity cell
    num_null += up->pkpm_closure(
      w_lo, w_up, pkpm_vel_map_jacob(&vm, v_lo), pkpm_vel_map_jacob(&vm, v_up),
      gkyl_array_cfetch(norm_moms, loc), gkyl_array_cfetch(rhs_moms, loc),
      gkyl_array_cfetch(bvar, loc), gkyl_array_cfetch(wnode, loc), gkyl_array_cfetch(theta, loc),
      gkyl_array_cfetch(alpha_0, loc), gkyl_array_cfetch(c_h, loc), gkyl_array_cfetch(fin, plo),
      gkyl_array_cfetch(fin, pup), gkyl_array_fetch(c_0, loc), gkyl_array_fetch(alpha_0, loc),
      gkyl_array_fetch(c_h, loc), gkyl_array_fetch(a_perp, loc),
      gkyl_array_fetch(vel_flux_surf, plo), gkyl_array_fetch(vel_flux_surf, pgh), rate_coef, cond
    );
    cond_min = fmin(cond_min, cond[0]);
    // the rate of the velocity-space terms in every cell of the column, at its own width
    for (int v = v_lo; v <= v_up; ++v) {
      idx[cdim] = v;
      double *c = gkyl_array_fetch(cflrate, gkyl_range_idx(phase_range, idx));
      c[0] += pkpm_closure_cell_rate(rate_coef, num_nodes, pkpm_vel_map_vmap(&vm, v));
    }
  }
  up->closure_cond_min = cond_min;
  return num_null;
}

void
gkyl_dg_calc_pkpm_vars_contra(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *vec, struct gkyl_array *vec_contra
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(vec_contra)) {
    return gkyl_dg_calc_pkpm_vars_contra_cu(up, conf_range, vec, vec_contra);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    dg_calc_pkpm_vars_contra_cell(
      up, gkyl_array_cfetch(up->vol_map, up->map_stride * loc), gkyl_array_cfetch(vec, loc),
      gkyl_array_fetch(vec_contra, loc)
    );
  }
}

void
gkyl_dg_calc_pkpm_vars_dual(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *dual
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(dual)) {
    return gkyl_dg_calc_pkpm_vars_dual_cu(up, conf_range, dual);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    dg_calc_pkpm_vars_dual_cell(
      up, gkyl_array_cfetch(up->vol_map, up->map_stride * loc), gkyl_array_fetch(dual, loc)
    );
  }
}

int
gkyl_dg_calc_pkpm_vars_prim(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *u, struct gkyl_array *xi
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(xi)) {
    return gkyl_dg_calc_pkpm_vars_prim_cu(up, conf_range, fluid, u, xi);
  }
#endif
  int num_null = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    num_null += up->pkpm_prim(
      gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(u, loc), gkyl_array_fetch(xi, loc)
    );
  }
  return num_null;
}

void
gkyl_dg_calc_pkpm_vars_int(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *vlasov_pkpm_moms,
  const struct gkyl_array *u, struct gkyl_array *int_pkpm_vars
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(int_pkpm_vars)) {
    return gkyl_dg_calc_pkpm_vars_int_cu(up, conf_range, fluid, vlasov_pkpm_moms, u, int_pkpm_vars);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    up->pkpm_int(
      gkyl_array_cfetch(fluid, loc), gkyl_array_cfetch(vlasov_pkpm_moms, loc),
      gkyl_array_cfetch(u, loc), gkyl_array_fetch(int_pkpm_vars, loc)
    );
  }
}

void
gkyl_dg_calc_pkpm_vars_scale_jacobvel(
  const struct gkyl_range *phase_range, const struct gkyl_vlasov_velocity_map *vel_map, bool divide,
  const struct gkyl_array *fin, struct gkyl_array *fout
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fout)) {
    return gkyl_dg_calc_pkpm_vars_scale_jacobvel_cu(phase_range, vel_map, divide, fin, fout);
  }
#endif
  int cdim = phase_range->ndim - 1;
  struct pkpm_vel_map vm = pkpm_vel_map_borrow(vel_map);
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, phase_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(phase_range, iter.idx);
    pkpm_vars_scale_jacobvel_cell(
      fin->ncomp, pkpm_vel_map_jacob(&vm, iter.idx[cdim])[0], divide, gkyl_array_cfetch(fin, loc),
      gkyl_array_fetch(fout, loc)
    );
  }
}

// The six constraints of the normalized distributions [M0(F), M1(F), (M2(F) + 2 M0(G))/3,
// int M0_perp dw (x, y, z)] from the raw moments [M0, M2, M0_G, M1, int M0_perp dw (x, y, z),
// ...]; they are [1, 0, 1, 0, 0, 0] in every mode of every cell when the closures hold.
void
gkyl_dg_calc_pkpm_vars_constraints(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range, int num_basis,
  const struct gkyl_array *norm_moms, struct gkyl_array *constraints
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(constraints)) {
    return gkyl_dg_calc_pkpm_vars_constraints_cu(up, conf_range, num_basis, norm_moms, constraints);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    pkpm_vars_constraints_cell(
      num_basis, gkyl_array_cfetch(norm_moms, loc), gkyl_array_fetch(constraints, loc)
    );
  }
}

double
gkyl_dg_calc_pkpm_vars_closure_cond_min(const struct gkyl_dg_calc_pkpm_vars *up)
{
  return up->closure_cond_min;
}

int
gkyl_dg_calc_pkpm_vars_grad_ln_n(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *rho, const struct gkyl_array *grad_rho, struct gkyl_array *grad_ln_n
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(grad_ln_n)) {
    return gkyl_dg_calc_pkpm_vars_grad_ln_n_cu(up, conf_range, rho, grad_rho, grad_ln_n);
  }
#endif
  int num_null = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    num_null += up->pkpm_grad_ln_n(
      gkyl_array_cfetch(rho, loc), gkyl_array_cfetch(grad_rho, loc),
      gkyl_array_fetch(grad_ln_n, loc)
    );
  }
  return num_null;
}

void
gkyl_dg_calc_pkpm_vars_transverse(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *bvar, struct gkyl_array *f
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(f)) {
    gkyl_dg_calc_pkpm_vars_transverse_cu(up, conf_range, phase_range, bvar, f);
    return;
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, phase_range);
  while (gkyl_range_iter_next(&iter)) {
    long cidx = gkyl_range_idx(conf_range, iter.idx);
    long pidx = gkyl_range_idx(phase_range, iter.idx);
    up->pkpm_transverse(gkyl_array_cfetch(bvar, cidx), gkyl_array_fetch(f, pidx));
  }
}

int
gkyl_dg_calc_pkpm_vars_normalize_dist(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *norm_moms,
  const struct gkyl_array *f, struct gkyl_array *fbar
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(fbar)) {
    return gkyl_dg_calc_pkpm_vars_normalize_dist_cu(up, conf_range, phase_range, norm_moms, f, fbar);
  }
#endif
  int num_null = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, phase_range);
  while (gkyl_range_iter_next(&iter)) {
    long cidx = gkyl_range_idx(conf_range, iter.idx);
    long pidx = gkyl_range_idx(phase_range, iter.idx);
    num_null += up->pkpm_normalize(
      gkyl_array_cfetch(norm_moms, cidx), gkyl_array_cfetch(f, pidx), gkyl_array_fetch(fbar, pidx)
    );
  }
  return num_null;
}

void
gkyl_dg_calc_pkpm_vars_diag(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *vlasov_pkpm_moms, const struct gkyl_array *bvar,
  const struct gkyl_array *grad_b, const struct gkyl_array *u, const struct gkyl_array *grad_u,
  const struct gkyl_array *theta, const struct gkyl_array *alpha_0, const struct gkyl_array *xi,
  const struct gkyl_array *c_h, struct gkyl_array *pkpm_prim_io, struct gkyl_array *pkpm_vars_io
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(pkpm_prim_io)) {
    return gkyl_dg_calc_pkpm_vars_diag_cu(
      up, conf_range, vlasov_pkpm_moms, bvar, grad_b, u, grad_u, theta, alpha_0, xi, c_h,
      pkpm_prim_io, pkpm_vars_io
    );
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    up->pkpm_diag(
      gkyl_array_cfetch(vlasov_pkpm_moms, loc), gkyl_array_cfetch(bvar, loc),
      gkyl_array_cfetch(grad_b, loc), gkyl_array_cfetch(u, loc), gkyl_array_cfetch(grad_u, loc),
      gkyl_array_cfetch(theta, loc), gkyl_array_cfetch(alpha_0, loc), gkyl_array_cfetch(xi, loc),
      gkyl_array_cfetch(c_h, loc), gkyl_array_fetch(pkpm_prim_io, loc),
      gkyl_array_fetch(pkpm_vars_io, loc)
    );
  }
}

void
gkyl_dg_calc_pkpm_vars_in_cell_grad(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *blend, const struct gkyl_array *q, bool is_vector,
  struct gkyl_array *grad
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(grad)) {
    return gkyl_dg_calc_pkpm_vars_in_cell_grad_cu(up, conf_range, blend, q, is_vector, grad);
  }
#endif
  int cdim = up->cdim;
  int idx_side[2][GKYL_MAX_DIM];
  // Gradients along the directions of the grid: [direction][component][mode].
  double grad_grid[3 * 3 * PKPM_MAX_CONF_BASIS];
  // The side beyond an edge with a flux boundary condition, [lower, upper].
  double q_ext[2][3 * PKPM_MAX_CONF_BASIS];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    const double *q_c = gkyl_array_cfetch(q, loc);
    const double *blend_c = gkyl_array_cfetch(blend, loc);
    for (int d = 0; d < cdim; ++d) {
      const double *q_side[2];
      long loc_side[2];
      for (int s = 0; s < 2; ++s) {
        gkyl_copy_int_arr(cdim, iter.idx, idx_side[s]);
        idx_side[s][d] = idx_side[s][d] + 2 * s - 1;
        loc_side[s] = gkyl_range_idx(conf_range, idx_side[s]);
        q_side[s] = gkyl_array_cfetch(q, loc_side[s]);
        int e = d + s * cdim;
        int idx_edge = s == 0 ? conf_range->lower[d] : conf_range->upper[d];
        if (iter.idx[d] == idx_edge && up->edge_has_bc[e]) {
          // The face is the lower face of the upper one of the two cells.
          long loc_face = s == 0 ? loc : loc_side[s];
          dg_calc_pkpm_vars_edge_ext(
            up, d, s, is_vector ? up->edge_image[e] : 0.0, q_c,
            gkyl_dg_node_geom_face_frames(
              up->face_frames, up->frame_stride, up->faces.num_nodes, d, loc_face
            ),
            q_ext[s]
          );
          q_side[s] = q_ext[s];
        }
      }
      const double *blend_r = gkyl_array_cfetch(blend, loc_side[1]);
      up->pkpm_in_cell_grad[d](
        up->conf_grid.dx, blend_c[d], blend_r[d], q_side[0], q_c, q_side[1], grad_grid
      );
    }
    dg_pkpm_map_grad_cell(
      cdim, up->num_nodes, up->conf_to_nodal, up->conf_to_modal,
      gkyl_array_cfetch(up->vol_map, up->map_stride * loc), grad_grid, gkyl_array_fetch(grad, loc)
    );
  }
}

void
gkyl_dg_calc_pkpm_vars_source(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *omega_p_sq,
  const struct gkyl_array *fluid, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(rhs)) {
    return gkyl_dg_calc_pkpm_vars_source_cu(up, conf_range, qmem, omega_p_sq, fluid, cflrate, rhs);
  }
#endif
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_range, iter.idx);
    double *cflrate_d = gkyl_array_fetch(cflrate, loc);
    // The step resolves the faster of the hyperbolic terms and the source.
    double rate = up->pkpm_source(
      gkyl_array_cfetch(qmem, loc), gkyl_array_cfetch(omega_p_sq, loc),
      gkyl_array_cfetch(fluid, loc), gkyl_array_fetch(rhs, loc)
    );
    cflrate_d[0] = fmax(cflrate_d[0], rate);
  }
}

void
gkyl_dg_calc_pkpm_vars_release(gkyl_dg_calc_pkpm_vars *up)
{
  gkyl_dg_node_geom_release(up->node_geom);

  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->num_null_rho_dev);
    gkyl_cu_free(up->closure_cond_min_dev);
    gkyl_cu_free(up->on_dev);
  }
  gkyl_free(up);
}
