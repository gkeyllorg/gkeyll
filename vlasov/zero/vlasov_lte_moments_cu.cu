/* -*- c++ -*- */

extern "C" {
#include <gkyl_range.h>
#include <gkyl_vlasov_lte_moments.h>
#include <gkyl_vlasov_lte_moments_priv.h>
}

// One thread per configuration-space cell: the LTE moments at the nodes of the cell.
__global__ static void
vlasov_lte_moments_node_cu_ker(
  struct gkyl_range conf_range, enum vlasov_lte_node_kind kind, int nc, int vdim, int nq,
  const struct gkyl_array *conf_quad_w, const struct gkyl_array *conf_basis_at_ords,
  struct sr_euler_eos eos, const struct gkyl_array *five_moms, const struct gkyl_array *h_ij_inv,
  const struct gkyl_array *background_flows, const struct gkyl_array *effective_potential,
  struct gkyl_array *moms_out
)
{
  const double *w = (const double *)conf_quad_w->data;
  const double *b = (const double *)conf_basis_at_ords->data;
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);

    vlasov_lte_moments_node_cell(
      kind, nc, vdim, nq, w, b, &eos, (const double *)gkyl_array_cfetch(five_moms, loc),
      h_ij_inv ? (const double *)gkyl_array_cfetch(h_ij_inv, loc) : 0,
      background_flows ? (const double *)gkyl_array_cfetch(background_flows, loc) : 0,
      effective_potential ? (const double *)gkyl_array_cfetch(effective_potential, loc) : 0,
      (double *)gkyl_array_fetch(moms_out, loc)
    );
  }
}

void
vlasov_lte_moments_node_cu(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  struct gkyl_array *moms_out
)
{
  vlasov_lte_moments_node_cu_ker<<<conf_local->nblocks, conf_local->nthreads>>>(
    *conf_local, up->node_kind, up->num_conf_basis, up->vdim, up->num_conf_quad,
    up->conf_quad_w->on_dev, up->conf_basis_at_ords->on_dev, up->eos, up->five_moms->on_dev,
    up->h_ij_inv ? up->h_ij_inv->on_dev : 0,
    up->background_flows ? up->background_flows->on_dev : 0,
    up->effective_potential ? up->effective_potential->on_dev : 0, moms_out->on_dev
  );
}

// One thread per configuration-space cell: the density ratio at the nodes of the cell.
__global__ static void
vlasov_lte_density_ratio_node_cu_ker(
  struct gkyl_range conf_range, int nc, int nq, const struct gkyl_array *conf_quad_w,
  const struct gkyl_array *conf_basis_at_ords, const struct gkyl_array *moms_target,
  struct gkyl_array *ratio
)
{
  const double *w = (const double *)conf_quad_w->data;
  const double *b = (const double *)conf_basis_at_ords->data;
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);

    vlasov_lte_density_ratio_node_cell(
      nc, nq, w, b, (const double *)gkyl_array_cfetch(moms_target, loc),
      (double *)gkyl_array_fetch(ratio, loc)
    );
  }
}

void
vlasov_lte_density_ratio_node_cu(
  struct gkyl_vlasov_lte_moments *up, const struct gkyl_range *conf_local,
  const struct gkyl_array *moms_target, struct gkyl_array *ratio
)
{
  vlasov_lte_density_ratio_node_cu_ker<<<conf_local->nblocks, conf_local->nthreads>>>(
    *conf_local, up->num_conf_basis, up->num_conf_quad, up->conf_quad_w->on_dev,
    up->conf_basis_at_ords->on_dev, moms_target->on_dev, ratio->on_dev
  );
}
