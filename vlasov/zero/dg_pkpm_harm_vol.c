#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_pkpm_harm_vol.h>
#include <gkyl_dg_pkpm_harm_vol_priv.h>

void
gkyl_dg_pkpm_harm_vol_setup(
  struct gkyl_dg_pkpm_harm_vol *up, const struct gkyl_dg_pkpm_harm_vol_inp *inp
)
{
  int cdim = inp->conf_basis->ndim;
  assert(
    inp->conf_basis->poly_order == 1 && (inp->conf_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
                                         inp->conf_basis->b_type == GKYL_BASIS_MODAL_TENSOR)
  );
  up->phase_grid = *inp->phase_grid;
  up->cdim = cdim;
  up->qbym = inp->qbym;
  up->use_gpu = inp->use_gpu;
  up->nop = PKPM_HO_NOP(cdim);
  // the largest |value| over the cell of the degree <= 2 modes k = k0 + 3 k1 + 9 k2, products of
  // the orthonormal Legendre polynomials, whose largest values are at the cell edges:
  // |Phat_0| = 1/sqrt 2, |Phat_1(1)| = sqrt(3/2), |Phat_2(1)| = sqrt(5/2)
  const double m1[3] = {0.7071067811865475, 1.224744871391589, 1.5811388300841898};
  up->n2 = 1;
  for (int d = 0; d < cdim; ++d) {
    up->n2 *= 3;
  }
  for (int k = 0; k < up->n2; ++k) {
    up->bmax[k] = 1.0;
    for (int d = 0, kk = k; d < cdim; ++d, kk /= 3) {
      up->bmax[k] *= m1[kk % 3];
    }
  }
  double w_lower, w_upper;
  pkpm_vel_map_bounds(inp->vel_map, &w_lower, &w_upper);
  up->wmax = fmax(fabs(w_lower), fabs(w_upper));
  // the source pairs of the rate estimate
  up->nsrc = 0;
  for (int e = 0; e < PKPM_HO_NENT; ++e) {
    if (pkpm_ho_ent[e][2] != 0) {
      continue;
    }
    int ent_o = pkpm_ho_ent[e][0], ent_i = pkpm_ho_ent[e][1];
    int p = 0;
    while (p < up->nsrc && !(up->src_o[p] == ent_o && up->src_i[p] == ent_i)) {
      ++p;
    }
    if (p == up->nsrc) {
      assert(up->nsrc < PKPM_HM_MAXSRC);
      up->src_o[p] = ent_o;
      up->src_i[p] = ent_i;
      up->src_ent[p][0] = up->src_ent[p][1] = up->src_ent[p][2] = -1;
      up->nsrc += 1;
    }
    up->src_ent[p][pkpm_ho_ent[e][3]] = e;
  }
  // the projection of the node values of the distinct coefficients
  up->num_nodes = 1;
  for (int d = 0; d < cdim; ++d) {
    up->num_nodes *= PKPM_HM_NQ;
  }
  up->nu = ser_pkpm_harm_node_tables[cdim - 1](up->ent_uidx, &up->wq[0][0]);
  assert(up->nu <= PKPM_HM_NU_MAX);
  if (inp->use_gpu) {
    // a block of the device kernel: a thread per node of its cells, at least a warp of them, and
    // the coefficients in chunks whose buffers fit the shared memory
    up->cells_per_block = GKYL_MAX2(1, 32 / up->num_nodes);
    int per_coef = (int)sizeof(double) * up->cells_per_block * pkpm_hm_stage_len(up);
    up->chunk = GKYL_MIN2(up->nu, PKPM_HM_STAGE_BYTES / per_coef);
  } else {
    up->cells_per_block = 1;
    up->chunk = up->nu;
  }
  up->buffer = 0;
}

struct gkyl_dg_pkpm_harm_vol *
gkyl_dg_pkpm_harm_vol_inew(const struct gkyl_dg_pkpm_harm_vol_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_pkpm_harm_vol_cu_dev_inew(inp);
  }
#endif
  struct gkyl_dg_pkpm_harm_vol *up = gkyl_malloc(sizeof(*up));
  gkyl_dg_pkpm_harm_vol_setup(up, inp);
  up->node_kern = ser_pkpm_harm_node_kernels[up->cdim - 1];
  up->buffer = gkyl_malloc(sizeof(double) * up->nu * pkpm_hm_stage_len(up));
  up->mat_kern = ser_pkpm_harm_mat_kernels[up->cdim - 1];
  up->vol_kern = ser_pkpm_harm_vol_kernels[up->cdim - 1];
  up->vel_map = pkpm_vel_map_host(inp->vel_range, inp->vel_map);
  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host
  return up;
}

int
gkyl_dg_pkpm_harm_vol_num_coef(const struct gkyl_dg_pkpm_harm_vol *up)
{
  return PKPM_HM_RATE(up) + 1;
}

int
gkyl_dg_pkpm_harm_vol_num_wnode(const struct gkyl_dg_pkpm_harm_vol *up)
{
  int nn = 1;
  for (int d = 0; d < up->cdim; ++d) {
    nn *= 5;
  }
  return PKPM_HS_W_END * nn;
}

void
gkyl_dg_pkpm_harm_vol_coef(
  const struct gkyl_dg_pkpm_harm_vol *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *dual, const struct gkyl_array *bvar, const struct gkyl_array *b_contra,
  const struct gkyl_array *grad_b, const struct gkyl_array *u, const struct gkyl_array *grad_u,
  const struct gkyl_array *xi, const struct gkyl_array *grad_xi, const struct gkyl_array *grad_ln_n,
  const struct gkyl_array *theta, const struct gkyl_array *dtB_over_magB,
  const struct gkyl_array *em, struct gkyl_array *coef, struct gkyl_array *wnode
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(coef)) {
    gkyl_dg_pkpm_harm_vol_coef_cu(
      up, conf_range, dual, bvar, b_contra, grad_b, u, grad_u, xi, grad_xi, grad_ln_n, theta,
      dtB_over_magB, em, coef, wnode
    );
    return;
  }
#endif
  // per cell: the distinct coefficients at every node, their projections and the entries
  int num_nodes = up->num_nodes, nu = up->nu;
  double *nodal = up->buffer, *buffer = nodal + nu * num_nodes;
  double c[PKPM_HM_NU_MAX];
  struct gkyl_range_iter citer;
  gkyl_range_iter_init(&citer, conf_range);
  while (gkyl_range_iter_next(&citer)) {
    long cidx = gkyl_range_idx(conf_range, citer.idx);
    const double *dual_c = gkyl_array_cfetch(dual, cidx);
    const double *bvar_c = gkyl_array_cfetch(bvar, cidx),
                 *b_contra_c = gkyl_array_cfetch(b_contra, cidx),
                 *grad_b_c = gkyl_array_cfetch(grad_b, cidx);
    const double *u_c = gkyl_array_cfetch(u, cidx), *grad_u_c = gkyl_array_cfetch(grad_u, cidx);
    const double *xi_c = gkyl_array_cfetch(xi, cidx), *grad_xi_c = gkyl_array_cfetch(grad_xi, cidx);
    const double *grad_ln_n_c = gkyl_array_cfetch(grad_ln_n, cidx);
    const double *theta_c = gkyl_array_cfetch(theta, cidx);
    const double *dtb_c = gkyl_array_cfetch(dtB_over_magB, cidx),
                 *em_c = gkyl_array_cfetch(em, cidx);
    double *ho = gkyl_array_fetch(coef, cidx), *wn = gkyl_array_fetch(wnode, cidx);
    for (int node = 0; node < num_nodes; ++node) {
      up->node_kern(
        up->qbym, dual_c, bvar_c, b_contra_c, grad_b_c, u_c, grad_u_c, xi_c, grad_xi_c, grad_ln_n_c,
        theta_c, dtb_c, em_c, node, c, wn
      );
      for (int k = 0; k < nu; ++k) {
        nodal[k * num_nodes + node] = c[k];
      }
    }
    const double *proj = pkpm_hm_project(up, 0, 1, nu, nodal, buffer);
    pkpm_hm_copy_entries(up, 0, 1, 0, nu, nu, proj, ho);
    ho[PKPM_HM_RATE(up)] = pkpm_hm_src_bound(up, ho);
  }
}

void
gkyl_dg_pkpm_harm_vol_advance(
  const struct gkyl_dg_pkpm_harm_vol *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *coef, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(rhs)) {
    gkyl_dg_pkpm_harm_vol_advance_cu(up, conf_range, phase_range, coef, fin, cflrate, rhs);
    return;
  }
#endif
  int cdim = up->cdim;
  int idx[GKYL_MAX_DIM];
  double mat[PKPM_HM_MAT];
  struct gkyl_range_iter citer;
  gkyl_range_iter_init(&citer, conf_range);
  while (gkyl_range_iter_next(&citer)) {
    long cidx = gkyl_range_idx(conf_range, citer.idx);
    // the matrices of the stored operator of the configuration cell and the source rate of its column
    const double *ho = gkyl_array_cfetch(coef, cidx);
    for (int e = 0; e < up->nop; ++e) {
      up->mat_kern(e, up->phase_grid.dx, ho, mat);
    }
    double rate = ho[PKPM_HM_RATE(up)];
    gkyl_copy_int_arr(cdim, citer.idx, idx);
    for (int v = phase_range->lower[cdim]; v <= phase_range->upper[cdim]; ++v) {
      idx[cdim] = v;
      long pidx = gkyl_range_idx(phase_range, idx);
      double xc[GKYL_MAX_DIM];
      gkyl_rect_grid_cell_center(&up->phase_grid, idx, xc);
      up->vol_kern(
        xc, up->phase_grid.dx, pkpm_vel_map_vmap(&up->vel_map, v), mat,
        gkyl_array_cfetch(fin, pidx), gkyl_array_fetch(rhs, pidx)
      );
      double *cfl = gkyl_array_fetch(cflrate, pidx);
      cfl[0] += rate;
    }
  }
}

void
gkyl_dg_pkpm_harm_vol_release(struct gkyl_dg_pkpm_harm_vol *up)
{
  pkpm_vel_map_release(&up->vel_map);
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }
  if (up->buffer) {
    gkyl_free(up->buffer);
  }
  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_pkpm_harm_vol *
gkyl_dg_pkpm_harm_vol_cu_dev_inew(const struct gkyl_dg_pkpm_harm_vol_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_dg_pkpm_harm_vol_coef_cu(
  const struct gkyl_dg_pkpm_harm_vol *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *dual, const struct gkyl_array *bvar, const struct gkyl_array *b_contra,
  const struct gkyl_array *grad_b, const struct gkyl_array *u, const struct gkyl_array *grad_u,
  const struct gkyl_array *xi, const struct gkyl_array *grad_xi, const struct gkyl_array *grad_ln_n,
  const struct gkyl_array *theta, const struct gkyl_array *dtB_over_magB,
  const struct gkyl_array *em, struct gkyl_array *coef, struct gkyl_array *wnode
)
{
  assert(false);
}

void
gkyl_dg_pkpm_harm_vol_advance_cu(
  const struct gkyl_dg_pkpm_harm_vol *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *coef, const struct gkyl_array *fin,
  struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  assert(false);
}

#endif
