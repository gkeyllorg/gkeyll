#include <math.h>

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_calc_canonical_pb_vars.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_mom_type.h>
#include <gkyl_mom_vlasov.h>
#include <gkyl_vlasov_lte_moments.h>
#include <gkyl_vlasov_lte_moments_priv.h>

#include <assert.h>

// LTE moments at the configuration-space Gauss-Legendre nodes of every cell: every model at
// polynomial order 1 (where the nodal and weak operations agree), and the relativistic models
// (whose inversion is nonlinear) at every order.
static void
vlasov_lte_moments_node(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  struct gkyl_array *moms_out
)
{
  if (up->use_gpu) {
    vlasov_lte_moments_node_cu(up, conf_local, moms_out);
    return;
  }
  const double *w = up->conf_quad_w->data, *b = up->conf_basis_at_ords->data;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_local, iter.idx);
    vlasov_lte_moments_node_cell(
      up->node_kind, up->num_conf_basis, up->vdim, up->num_conf_quad, w, b, &up->eos,
      gkyl_array_cfetch(up->five_moms, loc),
      up->h_ij_inv ? gkyl_array_cfetch(up->h_ij_inv, loc) : 0,
      up->background_flows ? gkyl_array_cfetch(up->background_flows, loc) : 0,
      up->effective_potential ? gkyl_array_cfetch(up->effective_potential, loc) : 0,
      gkyl_array_fetch(moms_out, loc)
    );
  }
}

// Weak reduction (polynomial order > 1), common part: the density, momentum and energy of the five
// moments, and the drift velocity V_drift = M1i/M0 (for canonical-PB, the covariant components).
static void
vlasov_lte_moments_weak_split(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local
)
{
  int nc = up->num_conf_basis, vdim = up->vdim;
  gkyl_array_set_offset_range(up->M0, 1.0, up->five_moms, 0, conf_local);
  gkyl_array_set_offset_range(up->M1i, 1.0, up->five_moms, nc, conf_local);
  gkyl_array_set_offset_range(up->energy, 1.0, up->five_moms, (vdim + 1) * nc, conf_local);
  for (int d = 0; d < vdim; ++d) {
    gkyl_dg_div_op_range(
      up->mem, &up->conf_basis, d, up->V_drift, d, up->M1i, 0, up->M0, conf_local
    );
  }
}

// Weak reduction, common end: T/m = P/(m n), and the output (n, V_drift, T/m).
static void
vlasov_lte_moments_weak_finish(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  struct gkyl_array *moms_out
)
{
  int nc = up->num_conf_basis, vdim = up->vdim;
  gkyl_dg_div_op_range(
    up->mem, &up->conf_basis, 0, up->temperature, 0, up->pressure, 0, up->M0, conf_local
  );
  gkyl_array_set_offset_range(moms_out, 1.0, up->M0, 0, conf_local);
  gkyl_array_set_offset_range(moms_out, 1.0, up->V_drift, nc, conf_local);
  gkyl_array_set_offset_range(moms_out, 1.0, up->temperature, (vdim + 1) * nc, conf_local);
}

// Weak reduction, non-relativistic: vdim P = 2 E - V_drift . M1i.
static void
vlasov_lte_moments_weak_nr(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  struct gkyl_array *moms_out
)
{
  vlasov_lte_moments_weak_split(up, conf_local);
  gkyl_array_set_range(up->pressure, 1.0, up->energy, conf_local);
  gkyl_array_clear(up->V_drift_dot_M1i, 0.0);
  gkyl_dg_dot_product_op_range(
    &up->conf_basis, up->V_drift_dot_M1i, up->V_drift, up->M1i, conf_local
  );
  gkyl_array_accumulate_range(up->pressure, -0.5, up->V_drift_dot_M1i, conf_local);
  gkyl_array_scale(up->pressure, 2.0 / up->vdim);
  vlasov_lte_moments_weak_finish(up, conf_local, moms_out);
}

// Weak reduction, canonical-PB: the momentum is the canonical (covariant) one; with an extended
// Hamiltonian the drift V_j and momentum density M1_j are taken relative to the background flow A_j
// (V_j - A_j and M1_j - n A_j), and vdim P = 2 E - h^{ij} M1_i V_j - 2 n Phi (Phi the effective
// potential).
static void
vlasov_lte_moments_weak_can_pb(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  struct gkyl_array *moms_out
)
{
  vlasov_lte_moments_weak_split(up, conf_local);
  if (up->use_extended_hamil_def) {
    for (int d = 0; d < up->vdim; ++d) {
      gkyl_dg_mul_op_range(
        &up->conf_basis, d, up->M0_A, 0, up->M0, d, up->background_flows, conf_local
      );
    }
    gkyl_array_accumulate_range(up->M1i, -1.0, up->M0_A, conf_local);
    gkyl_array_accumulate_range(up->V_drift, -1.0, up->background_flows, conf_local);
  }
  gkyl_canonical_pb_pressure(
    up->can_pb_vars, conf_local, up->h_ij_inv, up->energy, up->V_drift, up->M1i, up->pressure
  );
  if (up->use_extended_hamil_def) {
    gkyl_dg_mul_op_range(
      &up->conf_basis, 0, up->M0_V, 0, up->M0, 0, up->effective_potential, conf_local
    );
    gkyl_array_accumulate_range(up->pressure, -2.0, up->M0_V, conf_local);
  }
  gkyl_array_scale(up->pressure, 1.0 / up->vdim);
  vlasov_lte_moments_weak_finish(up, conf_local, moms_out);
}

// No temperature moment is defined for the GR canonical-PB model.
static void
vlasov_lte_moments_unsupported(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  struct gkyl_array *moms_out
)
{
  assert(false);
}

// Density of the LTE moments: the density moment (non-relativistic and canonical-PB).
static void
vlasov_lte_density_m0(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *phase_local,
  const struct gkyl_range *conf_local, const struct gkyl_array *fin, struct gkyl_array *density
)
{
  gkyl_mom_calc_advance(up->M0_calc, phase_local, conf_local, fin, density);
}

// Density of the LTE moments: the rest-frame density of the Maxwell-Juttner distribution with the
// lab-frame density, momentum and energy of fin (relativistic).
static void
vlasov_lte_density_landau(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *phase_local,
  const struct gkyl_range *conf_local, const struct gkyl_array *fin, struct gkyl_array *density
)
{
  gkyl_vlasov_lte_moments_advance(up, phase_local, conf_local, fin, up->moms_lte);
  gkyl_array_set_offset_range(density, 1.0, up->moms_lte, 0, conf_local);
}

// Density ratio by weak division (polynomial order > 1).
static void
vlasov_lte_density_ratio_weak(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  const struct gkyl_array *moms_target, struct gkyl_array *ratio
)
{
  gkyl_dg_div_op_range(up->mem, &up->conf_basis, 0, ratio, 0, moms_target, 0, ratio, conf_local);
}

// Density ratio at the configuration-space Gauss-Legendre nodes (polynomial order 1).
static void
vlasov_lte_density_ratio_node(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  const struct gkyl_array *moms_target, struct gkyl_array *ratio
)
{
  if (up->use_gpu) {
    vlasov_lte_density_ratio_node_cu(up, conf_local, moms_target, ratio);
    return;
  }
  const double *w = up->conf_quad_w->data, *b = up->conf_basis_at_ords->data;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, conf_local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(conf_local, iter.idx);
    vlasov_lte_density_ratio_node_cell(
      up->num_conf_basis, up->num_conf_quad, w, b, gkyl_array_cfetch(moms_target, loc),
      gkyl_array_fetch(ratio, loc)
    );
  }
}

// Tensor Gauss-Legendre nodes of a configuration-space cell (poly_order + 1 per direction), their
// weights and the basis functions there.
static void
vlasov_lte_moments_nodes_init(struct gkyl_vlasov_lte_moments *up)
{
  int nc = up->num_conf_basis, cdim = up->conf_basis.ndim, nq1 = up->conf_basis.poly_order + 1;
  assert(nq1 <= gkyl_gauss_max);
  int nq = 1;
  for (int d = 0; d < cdim; ++d) {
    nq *= nq1;
  }
  assert(nq <= VLASOV_LTE_MOMENTS_MAX_CONF_QUAD);
  up->num_conf_quad = nq;
  struct gkyl_array *w_ho = gkyl_array_new(GKYL_DOUBLE, 1, nq);
  struct gkyl_array *b_ho = gkyl_array_new(GKYL_DOUBLE, nc, nq);
  for (int n = 0; n < nq; ++n) {
    double z[GKYL_MAX_CDIM], w = 1.0;
    int r = n;
    for (int d = 0; d < cdim; ++d) {
      z[d] = gkyl_gauss_ordinates[nq1][r % nq1];
      w *= gkyl_gauss_weights[nq1][r % nq1];
      r /= nq1;
    }
    double *wn = gkyl_array_fetch(w_ho, n);
    wn[0] = w;
    up->conf_basis.eval(z, gkyl_array_fetch(b_ho, n));
  }
  if (up->use_gpu) {
    up->conf_quad_w = gkyl_array_cu_dev_new(GKYL_DOUBLE, 1, nq);
    up->conf_basis_at_ords = gkyl_array_cu_dev_new(GKYL_DOUBLE, nc, nq);
    gkyl_array_copy(up->conf_quad_w, w_ho);
    gkyl_array_copy(up->conf_basis_at_ords, b_ho);
    gkyl_array_release(w_ho);
    gkyl_array_release(b_ho);
  } else {
    up->conf_quad_w = w_ho;
    up->conf_basis_at_ords = b_ho;
  }
}

// Equation of state of the Maxwell-Juttner (Synge) gas of the velocity dimension; with use_gpu,
// copies of its tables on the device for the device inversion.
static void
vlasov_lte_moments_eos_init(struct gkyl_vlasov_lte_moments *up)
{
  up->eos = sr_euler_eos_init(WV_SR_EULER_EOS_SYNGE, 0.0, up->vdim);
  if (up->use_gpu && up->eos.synge_g) {
    const double *src[5] = {
      &up->eos.synge_g[0][0], &up->eos.synge_dh[0][0], &up->eos.synge_inv[0][0],
      up->eos.synge_alpha, up->eos.synge_beta
    };
    size_t sz[5] = {
      sizeof(double[SR_EULER_SYNGE_NPIECE][SR_EULER_SYNGE_NCOEFF]),
      sizeof(double[SR_EULER_SYNGE_NPIECE][SR_EULER_SYNGE_NCOEFF]),
      sizeof(double[SR_EULER_SYNGE_NPIECE][SR_EULER_SYNGE_INV_NCOEFF]),
      sizeof(double[SR_EULER_SYNGE_NPIECE]), sizeof(double[SR_EULER_SYNGE_NPIECE])
    };
    for (int t = 0; t < 5; ++t) {
      up->eos_tables_dev[t] = gkyl_cu_malloc(sz[t]);
      gkyl_cu_memcpy(up->eos_tables_dev[t], src[t], sz[t], GKYL_CU_MEMCPY_H2D);
    }
    up->eos.synge_g = (const double(*)[SR_EULER_SYNGE_NCOEFF])up->eos_tables_dev[0];
    up->eos.synge_dh = (const double(*)[SR_EULER_SYNGE_NCOEFF])up->eos_tables_dev[1];
    up->eos.synge_inv = (const double(*)[SR_EULER_SYNGE_INV_NCOEFF])up->eos_tables_dev[2];
    up->eos.synge_alpha = up->eos_tables_dev[3];
    up->eos.synge_beta = up->eos_tables_dev[4];
  }
}

// Configuration-space array on the device or on the host.
static struct gkyl_array *
mk_conf_arr(bool use_gpu, int ncomp, long size)
{
  return use_gpu ? gkyl_array_cu_dev_new(GKYL_DOUBLE, ncomp, size) :
                   gkyl_array_new(GKYL_DOUBLE, ncomp, size);
}

struct gkyl_vlasov_lte_moments *
gkyl_vlasov_lte_moments_inew(const struct gkyl_vlasov_lte_moments_inp *inp)
{
  gkyl_vlasov_lte_moments *up = gkyl_malloc(sizeof(*up));

  up->conf_basis = *inp->conf_basis;
  up->phase_basis = *inp->phase_basis;
  up->num_conf_basis = inp->conf_basis->num_basis;
  up->vdim = up->phase_basis.ndim - up->conf_basis.ndim;
  up->model_id = inp->model_id;
  up->use_extended_hamil_def = inp->use_extended_hamil_def;
  up->use_gpu = inp->use_gpu;

  int nc = up->num_conf_basis, vdim = up->vdim;
  long ncells_ext = inp->conf_range_ext->volume;

  // The five moments {int f, int p f, int H f} and the density moment.
  struct gkyl_mom_vlasov_inp inp_mom = {
    .conf_basis = inp->conf_basis,
    .phase_basis = inp->phase_basis,
    .vel_range = inp->vel_range,
    .vel_map = inp->vel_map,
    .hamil_range = inp->hamil_range,
    .hamil = inp->hamil,
    .model_id = inp->model_id,
    .hamil_id = inp->hamil_id,
    .use_gpu = inp->use_gpu,
  };
  inp_mom.mom_type = GKYL_F_MOMENT_M0M1M2;
  struct gkyl_mom_type *five_type = gkyl_mom_vlasov_inew(&inp_mom);
  up->five_moms_calc = gkyl_mom_calc_new(inp->phase_grid, five_type, inp->use_gpu);
  gkyl_mom_type_release(five_type);
  inp_mom.mom_type = GKYL_F_MOMENT_M0;
  struct gkyl_mom_type *M0_type = gkyl_mom_vlasov_inew(&inp_mom);
  up->M0_calc = gkyl_mom_calc_new(inp->phase_grid, M0_type, inp->use_gpu);
  gkyl_mom_type_release(M0_type);
  up->five_moms = mk_conf_arr(inp->use_gpu, (vdim + 2) * nc, ncells_ext);

  vlasov_lte_moments_nodes_init(up);

  up->M0 = mk_conf_arr(inp->use_gpu, nc, ncells_ext);
  up->M1i = mk_conf_arr(inp->use_gpu, vdim * nc, ncells_ext);
  up->energy = mk_conf_arr(inp->use_gpu, nc, ncells_ext);
  up->V_drift = mk_conf_arr(inp->use_gpu, vdim * nc, ncells_ext);
  up->V_drift_dot_M1i = mk_conf_arr(inp->use_gpu, nc, ncells_ext);
  up->pressure = mk_conf_arr(inp->use_gpu, nc, ncells_ext);
  up->temperature = mk_conf_arr(inp->use_gpu, nc, ncells_ext);
  up->M0_V = mk_conf_arr(inp->use_gpu, nc, ncells_ext);
  up->M0_A = mk_conf_arr(inp->use_gpu, vdim * nc, ncells_ext);
  up->density_ratio = mk_conf_arr(inp->use_gpu, nc, ncells_ext);
  up->moms_lte = mk_conf_arr(inp->use_gpu, (vdim + 2) * nc, ncells_ext);
  up->mem = inp->use_gpu ? gkyl_dg_bin_op_mem_cu_dev_new(inp->conf_range->volume, nc) :
                           gkyl_dg_bin_op_mem_new(inp->conf_range->volume, nc);

  // The density correction is per configuration-space node at polynomial order 1, and by weak
  // division at higher orders.
  bool p1 = up->conf_basis.poly_order == 1;
  up->density_ratio_func = p1 ? vlasov_lte_density_ratio_node : vlasov_lte_density_ratio_weak;

  up->h_ij_inv = 0;
  up->background_flows = 0;
  up->effective_potential = 0;
  up->can_pb_vars = 0;
  up->eos = (struct sr_euler_eos){0};
  for (int t = 0; t < 5; ++t) {
    up->eos_tables_dev[t] = 0;
  }
  up->density = vlasov_lte_density_m0;
  if (up->model_id == GKYL_MODEL_SR || up->model_id == GKYL_MODEL_TRIAD_GR) {
    // The triad GR moments are those of the local orthonormal frame (the moment Hamiltonian is
    // gamma of the triad momentum): the same inputs as special relativity.
    up->node_kind = VLASOV_LTE_NODE_SR;
    up->moms_from_five = vlasov_lte_moments_node;
    up->density = vlasov_lte_density_landau;
    vlasov_lte_moments_eos_init(up);
  } else if (up->model_id == GKYL_MODEL_CANONICAL_PB) {
    up->node_kind = VLASOV_LTE_NODE_CANONICAL_PB;
    up->moms_from_five = p1 ? vlasov_lte_moments_node : vlasov_lte_moments_weak_can_pb;
    up->h_ij_inv = gkyl_array_acquire(inp->h_ij_inv);
    if (up->use_extended_hamil_def) {
      up->background_flows = gkyl_array_acquire(inp->background_flows);
      up->effective_potential = gkyl_array_acquire(inp->effective_potential);
    }
    up->can_pb_vars = gkyl_dg_calc_canonical_pb_vars_new(
      inp->phase_grid, inp->conf_basis, inp->phase_basis, inp->use_gpu
    );
  } else if (up->model_id == GKYL_MODEL_CANONICAL_PB_GR) {
    up->node_kind = VLASOV_LTE_NODE_CANONICAL_PB;
    up->moms_from_five = vlasov_lte_moments_unsupported;
  } else {
    up->node_kind = VLASOV_LTE_NODE_NR;
    up->moms_from_five = p1 ? vlasov_lte_moments_node : vlasov_lte_moments_weak_nr;
  }
  return up;
}

void
gkyl_vlasov_lte_correct_density(
  struct gkyl_vlasov_lte_moments *lte_moms, const struct gkyl_range *phase_local,
  const struct gkyl_range *conf_local, const struct gkyl_array *moms_target, struct gkyl_array *f
)
{
  lte_moms->density(lte_moms, phase_local, conf_local, f, lte_moms->density_ratio);
  lte_moms->density_ratio_func(lte_moms, conf_local, moms_target, lte_moms->density_ratio);
  gkyl_dg_mul_conf_phase_op_range(
    &lte_moms->conf_basis, &lte_moms->phase_basis, f, lte_moms->density_ratio, f, conf_local,
    phase_local
  );
}

void
gkyl_vlasov_lte_moments_advance(
  struct gkyl_vlasov_lte_moments *lte_moms, const struct gkyl_range *phase_local,
  const struct gkyl_range *conf_local, const struct gkyl_array *fin, struct gkyl_array *moms_out
)
{
  gkyl_mom_calc_advance(lte_moms->five_moms_calc, phase_local, conf_local, fin, lte_moms->five_moms);
  lte_moms->moms_from_five(lte_moms, conf_local, moms_out);
}

void
gkyl_vlasov_lte_moments_release(gkyl_vlasov_lte_moments *lte_moms)
{
  gkyl_mom_calc_release(lte_moms->five_moms_calc);
  gkyl_mom_calc_release(lte_moms->M0_calc);
  gkyl_array_release(lte_moms->five_moms);
  gkyl_array_release(lte_moms->conf_quad_w);
  gkyl_array_release(lte_moms->conf_basis_at_ords);
  gkyl_array_release(lte_moms->M0);
  gkyl_array_release(lte_moms->M1i);
  gkyl_array_release(lte_moms->energy);
  gkyl_array_release(lte_moms->V_drift);
  gkyl_array_release(lte_moms->V_drift_dot_M1i);
  gkyl_array_release(lte_moms->pressure);
  gkyl_array_release(lte_moms->temperature);
  gkyl_array_release(lte_moms->M0_V);
  gkyl_array_release(lte_moms->M0_A);
  gkyl_array_release(lte_moms->density_ratio);
  gkyl_array_release(lte_moms->moms_lte);
  gkyl_dg_bin_op_mem_release(lte_moms->mem);
  for (int t = 0; t < 5; ++t) {
    if (lte_moms->eos_tables_dev[t]) {
      gkyl_cu_free(lte_moms->eos_tables_dev[t]);
    }
  }
  if (lte_moms->h_ij_inv) {
    gkyl_array_release(lte_moms->h_ij_inv);
  }
  if (lte_moms->background_flows) {
    gkyl_array_release(lte_moms->background_flows);
  }
  if (lte_moms->effective_potential) {
    gkyl_array_release(lte_moms->effective_potential);
  }
  if (lte_moms->can_pb_vars) {
    gkyl_dg_calc_canonical_pb_vars_release(lte_moms->can_pb_vars);
  }
  gkyl_free(lte_moms);
}

#ifndef GKYL_HAVE_CUDA

void
vlasov_lte_moments_node_cu(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  struct gkyl_array *moms_out
)
{
  assert(false);
}

void
vlasov_lte_density_ratio_node_cu(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  const struct gkyl_array *moms_target, struct gkyl_array *ratio
)
{
  assert(false);
}

#endif
