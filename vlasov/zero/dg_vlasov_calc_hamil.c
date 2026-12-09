#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_dg_vlasov_calc_hamil_priv.h>
#include <gkyl_util.h>

void
gkyl_dg_vlasov_calc_hamil(
  const struct gkyl_rect_grid *vel_grid, const struct gkyl_basis *vel_basis,
  const struct gkyl_range *vel_range, enum gkyl_model_id model_id,
  const struct gkyl_vlasov_velocity_map *vel_map, struct gkyl_array *hamil,
  struct gkyl_array *hamil_inv, bool use_gpu
)
{
  // The velocity map is required: the kernels always evaluate the velocity
  // coordinate from the stored map (identity map for uniform grids).
  assert(vel_map);

  const struct gkyl_array *vmap = vel_map->vmap;
  struct gkyl_array *hamil_dst = hamil;
  struct gkyl_array *hamil_inv_dst = hamil_inv;
  bool host_init_for_gpu = false;

#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    if (vel_range->volume <= 0) {
      return;
    }
    if (!vel_map->vmap_host) {
      gkyl_dg_vlasov_calc_hamil_cu(
        vel_grid, vel_basis, vel_range, model_id, vel_map, hamil, hamil_inv
      );
      return;
    }
    // Compute the velocity-grid Hamiltonian on host (mirroring gkyl_vlasov_velocity_map_new)
    // and copy to device. This avoids launching the RDC indirect-call GPU kernel at app_new,
    // keeping CU_LIMIT_STACK_SIZE at the 1024 B CUDA default (-0.16 GiB H100 / -0.15 GiB A100).
    host_init_for_gpu = true;
    vmap = vel_map->vmap_host;
    hamil_dst = gkyl_array_new(hamil->type, hamil->ncomp, hamil->size);
    hamil_inv_dst = gkyl_array_new(hamil_inv->type, hamil_inv->ncomp, hamil_inv->size);
    if ((size_t)vel_range->volume < hamil->size) {
      gkyl_array_copy(hamil_dst, hamil);
    }
    if ((size_t)vel_range->volume < hamil_inv->size) {
      gkyl_array_copy(hamil_inv_dst, hamil_inv);
    }
  }
#else
  (void)use_gpu;
#endif

  int vdim = vel_basis->ndim;
  int poly_order = vel_basis->poly_order;
  calc_hamil_t calc_hamil;
  switch (vel_basis->b_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      calc_hamil = choose_ser_hamil_kern(model_id, vdim, poly_order);
      break;
    case GKYL_BASIS_MODAL_TENSOR:
      calc_hamil = choose_tensor_hamil_kern(model_id, vdim, poly_order);
      break;

    default:
      assert(false);
      break;
  }
  // Fail here if there is no kernel for this velocity dimension and polynomial order.
  assert(calc_hamil);

  double xc[GKYL_MAX_DIM];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, vel_range);

  while (gkyl_range_iter_next(&iter)) {
    gkyl_rect_grid_cell_center(vel_grid, iter.idx, xc);
    long vidx = gkyl_range_idx(vel_range, iter.idx);

    double *hamil_d = gkyl_array_fetch(hamil_dst, vidx);
    double *hamil_inv_d = gkyl_array_fetch(hamil_inv_dst, vidx);
    calc_hamil(xc, vel_grid->dx, vmap ? gkyl_array_cfetch(vmap, vidx) : 0, hamil_d, hamil_inv_d);
  }

  if (host_init_for_gpu) {
    gkyl_array_copy(hamil, hamil_dst);
    gkyl_array_copy(hamil_inv, hamil_inv_dst);
    gkyl_array_release(hamil_dst);
    gkyl_array_release(hamil_inv_dst);
  }
}