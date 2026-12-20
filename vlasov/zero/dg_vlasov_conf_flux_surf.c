#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_vlasov_conf_flux_surf.h>
#include <gkyl_dg_vlasov_conf_flux_surf_priv.h>
#include <gkyl_util.h>

gkyl_dg_vlasov_conf_flux_surf *
gkyl_dg_vlasov_conf_flux_surf_inew(const struct gkyl_dg_vlasov_conf_flux_surf_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_vlasov_conf_flux_surf_cu_dev_inew(inp);
  }
#endif
  struct gkyl_dg_vlasov_conf_flux_surf *up = gkyl_malloc(sizeof(*up));

  int cdim = inp->conf_basis->ndim, pdim = inp->phase_basis->ndim, vdim = pdim - cdim;
  int poly_order = inp->conf_basis->poly_order;

  up->phase_grid = *inp->phase_grid;
  up->cdim = cdim;
  up->pdim = pdim;
  up->use_gpu = inp->use_gpu;

  // Are we skipping cells with small phase space density?
  if (inp->skip_cell_thresh > 0.0) {
    up->skip_cell_thresh = inp->skip_cell_thresh * pow(sqrt(2.0), pdim);
  } else {
    up->skip_cell_thresh = -1.0;
  }

  // Determine Hamiltonian dimensionality and index offset for indexing Hamiltonian
  // from an input phase space index.
  up->hamil_range = *inp->hamil_range;
  if (inp->model_id == GKYL_MODEL_TRIAD) {
    up->hamil_dim = vdim;
    up->hamil_offset = cdim;
  } else if (inp->model_id == GKYL_MODEL_TRIAD_GR || inp->model_id == GKYL_MODEL_CANONICAL_PB ||
             inp->model_id == GKYL_MODEL_CANONICAL_PB_GR) {
    // Full phase-space Hamiltonian.
    up->hamil_dim = pdim;
    up->hamil_offset = 0;
  } else {
    assert(false); // Should not be here for other models
  }
  up->vel_range = *inp->vel_range;
  // Mesh maps: acquired for lifetime safety; kernel arrays borrowed.
  assert(inp->vel_map);
  up->vel_map = gkyl_vlasov_velocity_map_acquire(inp->vel_map);
  up->vmap = inp->vel_map->vmap;
  up->jacob_vel_surf = inp->vel_map->jacob_vel_surf;
  assert(inp->pos_map);
  up->pos_map = gkyl_vlasov_position_map_acquire(inp->pos_map);
  up->jacob_pos = inp->pos_map->jacob_pos;

  // Sparse (separable) vs. dense velocity-space Hamiltonian kernel selection.
  bool hamil_sparse = (inp->hamil_id == GKYL_HAMIL_VEL_SPARSE);
  // By default, no configuration-space force (no terms).
  for (int d = 0; d < cdim; ++d) {
    up->hamil_alpha_shared[d] = no_hamil_alpha_shared;
  }

  int kernel_index = cv_index[cdim].vdim[vdim];
  switch (gkyl_basis_phase_kernel_type(inp->conf_basis, inp->phase_basis)) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      if (inp->use_lo) {
        up->lax_g[0] = ser_lax_flux_nodal_x_g_kernels[kernel_index].kernels[poly_order];
        up->lax_prj[0] = ser_lax_flux_nodal_x_prj_kernels[kernel_index].kernels[poly_order];
        up->lax_flux_nodal[0] = ser_lax_flux_nodal_x_kernels[kernel_index].kernels[poly_order];
        up->lax_cfl[0] = ser_lax_flux_nodal_x_cfl_kernels[kernel_index].kernels[poly_order];
        up->lax_g[1] = ser_lax_flux_nodal_y_g_kernels[kernel_index].kernels[poly_order];
        up->lax_prj[1] = ser_lax_flux_nodal_y_prj_kernels[kernel_index].kernels[poly_order];
        up->lax_flux_nodal[1] = ser_lax_flux_nodal_y_kernels[kernel_index].kernels[poly_order];
        up->lax_cfl[1] = ser_lax_flux_nodal_y_cfl_kernels[kernel_index].kernels[poly_order];
        up->lax_g[2] = ser_lax_flux_nodal_z_g_kernels[kernel_index].kernels[poly_order];
        up->lax_prj[2] = ser_lax_flux_nodal_z_prj_kernels[kernel_index].kernels[poly_order];
        up->lax_flux_nodal[2] = ser_lax_flux_nodal_z_kernels[kernel_index].kernels[poly_order];
        up->lax_cfl[2] = ser_lax_flux_nodal_z_cfl_kernels[kernel_index].kernels[poly_order];
      } else {
        up->lax_g[0] = ser_ho_lax_flux_nodal_x_g_kernels[kernel_index].kernels[poly_order];
        up->lax_prj[0] = ser_ho_lax_flux_nodal_x_prj_kernels[kernel_index].kernels[poly_order];
        up->lax_flux_nodal[0] = ser_ho_lax_flux_nodal_x_kernels[kernel_index].kernels[poly_order];
        up->lax_cfl[0] = ser_ho_lax_flux_nodal_x_cfl_kernels[kernel_index].kernels[poly_order];
        up->lax_g[1] = ser_ho_lax_flux_nodal_y_g_kernels[kernel_index].kernels[poly_order];
        up->lax_prj[1] = ser_ho_lax_flux_nodal_y_prj_kernels[kernel_index].kernels[poly_order];
        up->lax_flux_nodal[1] = ser_ho_lax_flux_nodal_y_kernels[kernel_index].kernels[poly_order];
        up->lax_cfl[1] = ser_ho_lax_flux_nodal_y_cfl_kernels[kernel_index].kernels[poly_order];
        up->lax_g[2] = ser_ho_lax_flux_nodal_z_g_kernels[kernel_index].kernels[poly_order];
        up->lax_prj[2] = ser_ho_lax_flux_nodal_z_prj_kernels[kernel_index].kernels[poly_order];
        up->lax_flux_nodal[2] = ser_ho_lax_flux_nodal_z_kernels[kernel_index].kernels[poly_order];
        up->lax_cfl[2] = ser_ho_lax_flux_nodal_z_cfl_kernels[kernel_index].kernels[poly_order];
      }

      // Only have Hamiltonian forces in general geometry.
      if (inp->model_id == GKYL_MODEL_TRIAD) {
        if (inp->use_lo) {
          up->hamil_alpha_shared[0] =
            hamil_sparse ?
              ser_hamil_vel_sparse_alpha_quad_x_kernels[kernel_index].kernels[poly_order] :
              ser_hamil_vel_dense_alpha_quad_x_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[1] =
            hamil_sparse ?
              ser_hamil_vel_sparse_alpha_quad_y_kernels[kernel_index].kernels[poly_order] :
              ser_hamil_vel_dense_alpha_quad_y_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[2] =
            hamil_sparse ?
              ser_hamil_vel_sparse_alpha_quad_z_kernels[kernel_index].kernels[poly_order] :
              ser_hamil_vel_dense_alpha_quad_z_kernels[kernel_index].kernels[poly_order];
        } else {
          up->hamil_alpha_shared[0] =
            hamil_sparse ?
              ser_hamil_vel_sparse_ho_alpha_quad_x_kernels[kernel_index].kernels[poly_order] :
              ser_hamil_vel_dense_ho_alpha_quad_x_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[1] =
            hamil_sparse ?
              ser_hamil_vel_sparse_ho_alpha_quad_y_kernels[kernel_index].kernels[poly_order] :
              ser_hamil_vel_dense_ho_alpha_quad_y_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[2] =
            hamil_sparse ?
              ser_hamil_vel_sparse_ho_alpha_quad_z_kernels[kernel_index].kernels[poly_order] :
              ser_hamil_vel_dense_ho_alpha_quad_z_kernels[kernel_index].kernels[poly_order];
        }
      } else if (inp->model_id == GKYL_MODEL_TRIAD_GR) {
        // GR triads: phase-space Hamiltonian, alpha_dir = P . grad_v H at the surface
        // nodes, with the nodal Poisson tensor at p=1 (Serendipity hybrid) and the
        // modal one at p=2.
        if (inp->use_lo) {
          up->hamil_alpha_shared[0] =
            ser_triad_hamil_phase_alpha_quad_x_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[1] =
            ser_triad_hamil_phase_alpha_quad_y_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[2] =
            ser_triad_hamil_phase_alpha_quad_z_kernels[kernel_index].kernels[poly_order];
        } else {
          up->hamil_alpha_shared[0] =
            ser_triad_hamil_phase_ho_alpha_quad_x_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[1] =
            ser_triad_hamil_phase_ho_alpha_quad_y_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[2] =
            ser_triad_hamil_phase_ho_alpha_quad_z_kernels[kernel_index].kernels[poly_order];
        }
      } else if (inp->model_id == GKYL_MODEL_CANONICAL_PB ||
                 inp->model_id == GKYL_MODEL_CANONICAL_PB_GR) {
        // Canonical-PB models: full phase-space Hamiltonian with the identity Poisson
        // tensor, alpha_dir = dH/dv_dir at the surface nodes.
        if (inp->use_lo) {
          up->hamil_alpha_shared[0] =
            ser_hamil_phase_alpha_quad_x_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[1] =
            ser_hamil_phase_alpha_quad_y_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[2] =
            ser_hamil_phase_alpha_quad_z_kernels[kernel_index].kernels[poly_order];
        } else {
          up->hamil_alpha_shared[0] =
            ser_hamil_phase_ho_alpha_quad_x_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[1] =
            ser_hamil_phase_ho_alpha_quad_y_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[2] =
            ser_hamil_phase_ho_alpha_quad_z_kernels[kernel_index].kernels[poly_order];
        }
      }

      break;

    case GKYL_BASIS_MODAL_TENSOR:
      if (inp->use_lo) {
        up->lax_g[0] = tensor_lax_flux_nodal_x_g_kernels[kernel_index].kernels[poly_order];
        up->lax_prj[0] = tensor_lax_flux_nodal_x_prj_kernels[kernel_index].kernels[poly_order];
        up->lax_flux_nodal[0] = tensor_lax_flux_nodal_x_kernels[kernel_index].kernels[poly_order];
        up->lax_cfl[0] = tensor_lax_flux_nodal_x_cfl_kernels[kernel_index].kernels[poly_order];
        up->lax_g[1] = tensor_lax_flux_nodal_y_g_kernels[kernel_index].kernels[poly_order];
        up->lax_prj[1] = tensor_lax_flux_nodal_y_prj_kernels[kernel_index].kernels[poly_order];
        up->lax_flux_nodal[1] = tensor_lax_flux_nodal_y_kernels[kernel_index].kernels[poly_order];
        up->lax_cfl[1] = tensor_lax_flux_nodal_y_cfl_kernels[kernel_index].kernels[poly_order];
        up->lax_g[2] = tensor_lax_flux_nodal_z_g_kernels[kernel_index].kernels[poly_order];
        up->lax_prj[2] = tensor_lax_flux_nodal_z_prj_kernels[kernel_index].kernels[poly_order];
        up->lax_flux_nodal[2] = tensor_lax_flux_nodal_z_kernels[kernel_index].kernels[poly_order];
        up->lax_cfl[2] = tensor_lax_flux_nodal_z_cfl_kernels[kernel_index].kernels[poly_order];
      } else {
        up->lax_g[0] = tensor_ho_lax_flux_nodal_x_g_kernels[kernel_index].kernels[poly_order];
        up->lax_prj[0] = tensor_ho_lax_flux_nodal_x_prj_kernels[kernel_index].kernels[poly_order];
        up->lax_flux_nodal[0] =
          tensor_ho_lax_flux_nodal_x_kernels[kernel_index].kernels[poly_order];
        up->lax_cfl[0] = tensor_ho_lax_flux_nodal_x_cfl_kernels[kernel_index].kernels[poly_order];
        up->lax_g[1] = tensor_ho_lax_flux_nodal_y_g_kernels[kernel_index].kernels[poly_order];
        up->lax_prj[1] = tensor_ho_lax_flux_nodal_y_prj_kernels[kernel_index].kernels[poly_order];
        up->lax_flux_nodal[1] =
          tensor_ho_lax_flux_nodal_y_kernels[kernel_index].kernels[poly_order];
        up->lax_cfl[1] = tensor_ho_lax_flux_nodal_y_cfl_kernels[kernel_index].kernels[poly_order];
        up->lax_g[2] = tensor_ho_lax_flux_nodal_z_g_kernels[kernel_index].kernels[poly_order];
        up->lax_prj[2] = tensor_ho_lax_flux_nodal_z_prj_kernels[kernel_index].kernels[poly_order];
        up->lax_flux_nodal[2] =
          tensor_ho_lax_flux_nodal_z_kernels[kernel_index].kernels[poly_order];
        up->lax_cfl[2] = tensor_ho_lax_flux_nodal_z_cfl_kernels[kernel_index].kernels[poly_order];
      }

      if (inp->model_id == GKYL_MODEL_CANONICAL_PB || inp->model_id == GKYL_MODEL_CANONICAL_PB_GR) {
        // Canonical-PB models: full phase-space Hamiltonian with the identity
        // Poisson tensor (modal storage), alpha_dir = dH/dv_dir at the surface
        // nodes. Only the p=1 tensor hybrid has a phase-space Hamiltonian
        // representation.
        if (inp->use_lo) {
          up->hamil_alpha_shared[0] =
            tensor_hamil_phase_alpha_quad_x_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[1] =
            tensor_hamil_phase_alpha_quad_y_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[2] =
            tensor_hamil_phase_alpha_quad_z_kernels[kernel_index].kernels[poly_order];
        } else {
          up->hamil_alpha_shared[0] =
            tensor_hamil_phase_ho_alpha_quad_x_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[1] =
            tensor_hamil_phase_ho_alpha_quad_y_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[2] =
            tensor_hamil_phase_ho_alpha_quad_z_kernels[kernel_index].kernels[poly_order];
        }
      } else if (inp->model_id == GKYL_MODEL_TRIAD_GR) {
        // GR triads: phase-space Hamiltonian with the Poisson tensor stored at the
        // face Gauss-Legendre nodes.
        if (inp->use_lo) {
          up->hamil_alpha_shared[0] =
            tensor_triad_hamil_phase_alpha_quad_x_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[1] =
            tensor_triad_hamil_phase_alpha_quad_y_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[2] =
            tensor_triad_hamil_phase_alpha_quad_z_kernels[kernel_index].kernels[poly_order];
        } else {
          up->hamil_alpha_shared[0] =
            tensor_triad_hamil_phase_ho_alpha_quad_x_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[1] =
            tensor_triad_hamil_phase_ho_alpha_quad_y_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[2] =
            tensor_triad_hamil_phase_ho_alpha_quad_z_kernels[kernel_index].kernels[poly_order];
        }
      } else if (inp->model_id == GKYL_MODEL_TRIAD) {
        // Triad bracket on the tensor p=1 hybrid (sparse or dense velocity-space
        // Hamiltonian): per-node inverse velocity-map Jacobians of the C^1 cubic map.
        if (inp->use_lo) {
          up->hamil_alpha_shared[0] =
            hamil_sparse ?
              tensor_hamil_vel_sparse_alpha_quad_x_kernels[kernel_index].kernels[poly_order] :
              tensor_hamil_vel_dense_alpha_quad_x_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[1] =
            hamil_sparse ?
              tensor_hamil_vel_sparse_alpha_quad_y_kernels[kernel_index].kernels[poly_order] :
              tensor_hamil_vel_dense_alpha_quad_y_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[2] =
            hamil_sparse ?
              tensor_hamil_vel_sparse_alpha_quad_z_kernels[kernel_index].kernels[poly_order] :
              tensor_hamil_vel_dense_alpha_quad_z_kernels[kernel_index].kernels[poly_order];
        } else {
          up->hamil_alpha_shared[0] =
            hamil_sparse ?
              tensor_hamil_vel_sparse_ho_alpha_quad_x_kernels[kernel_index].kernels[poly_order] :
              tensor_hamil_vel_dense_ho_alpha_quad_x_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[1] =
            hamil_sparse ?
              tensor_hamil_vel_sparse_ho_alpha_quad_y_kernels[kernel_index].kernels[poly_order] :
              tensor_hamil_vel_dense_ho_alpha_quad_y_kernels[kernel_index].kernels[poly_order];
          up->hamil_alpha_shared[2] =
            hamil_sparse ?
              tensor_hamil_vel_sparse_ho_alpha_quad_z_kernels[kernel_index].kernels[poly_order] :
              tensor_hamil_vel_dense_ho_alpha_quad_z_kernels[kernel_index].kernels[poly_order];
        }
      }

      break;

    default:
      assert(false);
      break;
  }
  // Set assembly functions for computing fluxes.
  up->conf_flux_surf = conf_flux_surf_arrays;

  // Surface node counts and modal size of the stored flux.
  conf_flux_surf_num_nodes(
    gkyl_basis_phase_kernel_type(inp->conf_basis, inp->phase_basis), cdim, vdim, poly_order,
    inp->use_lo, &up->num_nodes_conf, &up->num_nodes_vel
  );
  up->num_surf_basis = conf_flux_surf_num_surf_basis(
    gkyl_basis_phase_kernel_type(inp->conf_basis, inp->phase_basis), cdim, vdim, poly_order
  );
  // A basis without kernels for this model and these dimensions leaves its entries of the kernel
  // tables empty (the tensor bases above polynomial order 1 with a velocity-space Hamiltonian).
  for (int i = 0; i < cdim; ++i) {
    if (!up->lax_g[i] || !up->lax_prj[i] || !up->lax_flux_nodal[i] || !up->hamil_alpha_shared[i]) {
      gkyl_exit("gkyl_dg_vlasov_conf_flux_surf: the phase-space basis of the species has no "
                "kernels for its model in these dimensions at this polynomial order.");
    }
  }
  // Size of the force-factor buffers: the largest term count over the directions.
  up->alpha_nterms_max = 0;
  for (int d = 0; d < cdim; ++d) {
    up->alpha_nterms_max = GKYL_MAX2(up->alpha_nterms_max, conf_flux_surf_alpha_nterms(up, d));
  }
  assert(
    up->alpha_nterms_max * (up->num_nodes_conf + up->num_nodes_vel) <=
    GKYL_VLASOV_CONF_FLUX_SURF_MAX_ALPHA_FACTORS
  );
  assert(up->num_nodes_conf * up->num_nodes_vel <= GKYL_VLASOV_FLUX_SURF_MAX_NODES);

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host

  return up;
}

void
gkyl_dg_vlasov_conf_flux_surf_advance(
  struct gkyl_dg_vlasov_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_range *phase_range_ext,
  const struct gkyl_array *poisson_tensor_conf, const struct gkyl_array *hamil,
  const struct gkyl_array *fin, struct gkyl_array *rate_surf, struct gkyl_array *cflrate,
  struct gkyl_array *conf_flux_surf
)
{
#ifdef GKYL_HAVE_CUDA
  if (gkyl_array_is_cu_dev(conf_flux_surf)) {
    return gkyl_dg_vlasov_conf_flux_surf_advance_cu(
      up, conf_range, phase_range, phase_range_ext, poisson_tensor_conf, hamil, fin, rate_surf,
      cflrate, conf_flux_surf
    );
  }
#endif
  int pdim = up->pdim;
  int cdim = up->cdim;
  int vdim = pdim - cdim;
  int idx[GKYL_MAX_DIM], idx_l[GKYL_MAX_DIM], idx_r[GKYL_MAX_DIM], idx_vel[GKYL_MAX_DIM];
  int idx_hamil[GKYL_MAX_DIM];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, phase_range);

  while (gkyl_range_iter_next(&iter)) {
    gkyl_copy_int_arr(pdim, iter.idx, idx);
    long cidx = gkyl_range_idx(conf_range, idx);
    long pidx = gkyl_range_idx(phase_range, idx);

    for (int i = 0; i < vdim; ++i) {
      idx_vel[i] = idx[cdim + i];
    }
    long vidx = gkyl_range_idx(&up->vel_range, idx_vel);

    for (int i = 0; i < up->hamil_dim; ++i) {
      idx_hamil[i] = idx[up->hamil_offset + i];
    }
    long hidx = gkyl_range_idx(&up->hamil_range, idx_hamil);

    // Grab the cell center location for NC bracket calculation
    double xcC[GKYL_MAX_DIM], xcR[GKYL_MAX_DIM];
    gkyl_rect_grid_cell_center(&up->phase_grid, idx, xcC);

    const double *f_c = gkyl_array_cfetch(fin, pidx);
    double *rate_surf_d = gkyl_array_fetch(rate_surf, pidx);
    const double *hamil_d = gkyl_array_cfetch(hamil, hidx);
    const double *poisson_tensor_conf_d = gkyl_array_cfetch(poisson_tensor_conf, cidx);
    const double *vmap_d = gkyl_array_cfetch(up->vmap, vidx);
    const double *jacob_vel_surf_d = gkyl_array_cfetch(up->jacob_vel_surf, vidx);
    const double *jacob_pos_c = gkyl_array_cfetch(up->jacob_pos, cidx);
    double *flux = gkyl_array_fetch(conf_flux_surf, pidx);

    // Each cell owns *lower* fluxes in each configuration-space direction.
    // So we need the distribution function in our current cell, and the cell
    // one index lower in each direction. If we are at the lower configuration-space
    // edge, we call ghost cells
    for (int dir = 0; dir < cdim; ++dir) {
      // Create an index for the left cell (which may be a ghost cell)
      gkyl_copy_int_arr(pdim, iter.idx, idx_l);
      idx_l[dir] = idx_l[dir] - 1;
      long pidx_l = gkyl_range_idx(phase_range, idx_l);
      const double *f_l = gkyl_array_cfetch(fin, pidx_l);
      // Position-map Jacobian of the lower neighbor in this (configuration)
      // direction: the interface-jumping cell constant used to un-weight the
      // l-side stored f (jacob_pos lives on the extended conf range, so ghost
      // indices resolve through the same indexer).
      long cidx_l = gkyl_range_idx(conf_range, idx_l);
      const double *jacob_pos_l = gkyl_array_cfetch(up->jacob_pos, cidx_l);

      // Which face to evalute the hamiltonian / pt on
      int hamil_pt_edge = -1;

      rate_surf_d[dir] = up->conf_flux_surf(
        up, dir, xcC, up->phase_grid.dx, hamil_pt_edge, vmap_d, jacob_pos_l, jacob_pos_c,
        jacob_vel_surf_d, poisson_tensor_conf_d, hamil_d, f_l, f_c, flux
      );

      // If at the right boundary compute flux owned by the point in the ghost cell
      if (idx[dir] == phase_range->upper[dir]) {
        // Index the right cell (ghost cell)
        gkyl_copy_int_arr(pdim, iter.idx, idx_r);
        idx_r[dir] = idx_r[dir] + 1;
        long pidx_r = gkyl_range_idx(phase_range_ext, idx_r);

        const double *f_r = gkyl_array_cfetch(fin, pidx_r);
        double *flux_r = gkyl_array_fetch(conf_flux_surf, pidx_r);
        double *rate_surf_r = gkyl_array_fetch(rate_surf, pidx_r);

        /* As a concequence of not having ghost cells for PT/Hamil, they are shifted here
          and evaluated in the kernels at the upper boundary +1. This is allowed by continuity of hamil/pt */
        hamil_pt_edge = 1;

        gkyl_rect_grid_cell_center(&up->phase_grid, idx_r, xcR);
        // Ghost-cell flux: the current cell is the l side, the ghost the c
        // side (ghost jacob_pos = skin value by the ghost-copies-skin
        // convention of the extended-range map arrays).
        long cidx_r = gkyl_range_idx(conf_range, idx_r);
        const double *jacob_pos_r = gkyl_array_cfetch(up->jacob_pos, cidx_r);
        rate_surf_r[dir] = up->conf_flux_surf(
          up, dir, xcR, up->phase_grid.dx, hamil_pt_edge, vmap_d, jacob_pos_c, jacob_pos_r,
          jacob_vel_surf_d, poisson_tensor_conf_d, hamil_d, f_c, f_r, flux_r
        );
      }
    }
  }

  // A cell takes, in each direction, the larger of the rates of its two faces (its own lower
  // face and that of its upper neighbor); the rates of the directions add.
  gkyl_range_iter_init(&iter, phase_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(phase_range_ext, iter.idx);
    const double *rate_lo = gkyl_array_cfetch(rate_surf, loc);
    double *cflrate_d = gkyl_array_fetch(cflrate, loc);
    for (int dir = 0; dir < cdim; ++dir) {
      gkyl_copy_int_arr(pdim, iter.idx, idx_r);
      idx_r[dir] = idx_r[dir] + 1;
      const double *rate_up = gkyl_array_cfetch(rate_surf, gkyl_range_idx(phase_range_ext, idx_r));
      cflrate_d[0] += fmax(rate_lo[dir], rate_up[dir]);
    }
  }
}

int
gkyl_dg_vlasov_conf_flux_surf_num_surf_basis(const struct gkyl_dg_vlasov_conf_flux_surf *up)
{
  return up->num_surf_basis;
}

void
gkyl_dg_vlasov_conf_flux_surf_release(struct gkyl_dg_vlasov_conf_flux_surf *up)
{
  // Release memory associated with this updater.
  gkyl_vlasov_velocity_map_release(up->vel_map);
  gkyl_vlasov_position_map_release(up->pos_map);
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    gkyl_cu_free(up->on_dev);
  }
#endif
  gkyl_free(up);
}
