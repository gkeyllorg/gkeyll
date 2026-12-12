/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_fluid_conf_flux_surf.h>
#include <gkyl_dg_fluid_conf_flux_surf_priv.h>
#include <gkyl_util.h>
}

#include <cassert>

__global__ static void
gkyl_dg_fluid_conf_flux_surf_advance_cu_kernel(
  const struct gkyl_dg_fluid_conf_flux_surf *up, const struct gkyl_range conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *conf_flux_surf
)
{
  int cdim = up->cdim;
  int num_comp_dir = up->num_equations * up->num_surf_basis;
  int idx[GKYL_MAX_DIM], idx_l[GKYL_MAX_DIM], idx_r[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    long loc = gkyl_range_idx(&conf_range, idx);
    const double *fluid_c = (const double *)gkyl_array_cfetch(fluid, loc);
    double *flux_c = (double *)gkyl_array_fetch(conf_flux_surf, loc);

    for (int dir = 0; dir < cdim; ++dir) {
      // Each cell owns the flux of its lower face in each direction: the interface flux with the
      // cell one index lower (a ghost cell on the lower edge), or the flux of a flux boundary
      // condition, which is a function of this cell alone.
      if (up->bc_flux[dir] && idx[dir] == conf_range.lower[dir]) {
        up->wall_face_flux(up, dir, -1, idx, fluid_c, &flux_c[dir * num_comp_dir]);
      } else {
        for (int d = 0; d < cdim; ++d) {
          idx_l[d] = idx[d];
        }
        idx_l[dir] = idx_l[dir] - 1;
        const double *fluid_l =
          (const double *)gkyl_array_cfetch(fluid, gkyl_range_idx(&conf_range, idx_l));
        up->face_flux(up, dir, idx_l, idx, fluid_l, fluid_c, &flux_c[dir * num_comp_dir]);
      }

      // The flux of the upper face of the last cell of a direction is owned by the ghost cell
      // beyond it.
      if (idx[dir] == conf_range.upper[dir]) {
        for (int d = 0; d < cdim; ++d) {
          idx_r[d] = idx[d];
        }
        idx_r[dir] = idx_r[dir] + 1;
        long loc_r = gkyl_range_idx(&conf_range, idx_r);
        double *flux_r = (double *)gkyl_array_fetch(conf_flux_surf, loc_r);
        if (up->bc_flux[dir + cdim]) {
          up->wall_face_flux(up, dir, 1, idx_r, fluid_c, &flux_r[dir * num_comp_dir]);
        } else {
          const double *fluid_r = (const double *)gkyl_array_cfetch(fluid, loc_r);
          up->face_flux(up, dir, idx, idx_r, fluid_c, fluid_r, &flux_r[dir * num_comp_dir]);
        }
      }
    }
  }
}

// Host-side wrapper for computing the numerical fluxes on device
void
gkyl_dg_fluid_conf_flux_surf_advance_cu(
  struct gkyl_dg_fluid_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *conf_flux_surf
)
{
  int nblocks = conf_range->nblocks, nthreads = conf_range->nthreads;
  gkyl_dg_fluid_conf_flux_surf_advance_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, conf_flux_surf->on_dev
  );
}

// CUDA kernel to set the device pointers of the face-flux methods and their kernels.
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_fluid_conf_flux_surf_set_cu_dev_ptrs(
  struct gkyl_dg_fluid_conf_flux_surf *up, enum gkyl_eqn_type eqn_type, enum gkyl_basis_type b_type,
  int poly_order
)
{
  fluid_conf_flux_surf_set_kernels(up, eqn_type, b_type, poly_order);
}

gkyl_dg_fluid_conf_flux_surf *
gkyl_dg_fluid_conf_flux_surf_cu_dev_inew(const struct gkyl_dg_fluid_conf_flux_surf_inp *inp)
{
  struct gkyl_dg_fluid_conf_flux_surf *up =
    (struct gkyl_dg_fluid_conf_flux_surf *)gkyl_malloc(sizeof(*up));

  enum gkyl_eqn_type eqn_type = inp->wv_eqn->type;
  // The equations with the Riemann solver of the wave equation object (the wall flux is that of
  // the Euler equations only).
  bool is_riemann = eqn_type == GKYL_EQN_EULER || eqn_type == GKYL_EQN_ISO_EULER ||
                    eqn_type == GKYL_EQN_SR_EULER || eqn_type == GKYL_EQN_SR_ULTRA_REL_EULER;
  bool is_euler = eqn_type == GKYL_EQN_EULER || eqn_type == GKYL_EQN_ISO_EULER;
  bool is_gr = eqn_type == GKYL_EQN_GR_EULER || eqn_type == GKYL_EQN_GR_ULTRA_REL_EULER;
  bool is_advection = eqn_type == GKYL_EQN_ADVECTION;

  up->cdim = inp->conf_basis->ndim;
  up->num_equations = inp->wv_eqn->num_equations;
  up->num_surf_basis = gkyl_dg_fluid_conf_flux_surf_num_comp(inp->conf_basis, up->num_equations) /
                       (up->cdim * up->num_equations);
  up->conf_range = *inp->conf_range;
  up->use_gpu = true;

  // Objects and arrays of the flux of the equation (acquired; device pointers in the device
  // struct).
  struct gkyl_wv_eqn *wv_eqn_ho = gkyl_wv_eqn_acquire(inp->wv_eqn);
  struct gkyl_wave_geom *geom_ho = 0;
  struct gkyl_array *face_frame_ho = 0;
  struct gkyl_array *u_i_ho = 0, *alpha_surf_ho = 0, *sgn_alpha_surf_ho = 0;
  struct gkyl_array *const_sgn_alpha_ho = 0;
  up->wv_eqn = wv_eqn_ho->on_dev;
  up->geom = 0;
  up->face_frame = 0;
  fluid_conf_flux_surf_set_params(up, inp->wv_eqn, inp->conf_basis, true);
  up->u_i = 0;
  up->alpha_surf = 0;
  up->sgn_alpha_surf = 0;
  up->const_sgn_alpha = 0;
  if (is_riemann) {
    assert(inp->geom);
    geom_ho = gkyl_wave_geom_acquire(inp->geom);
    up->geom = geom_ho->on_dev;
  } else if (is_gr) {
    assert(inp->records->stride == 1);
    face_frame_ho = gkyl_array_acquire(inp->records->face);
    up->face_frame = face_frame_ho->on_dev;
  } else if (is_advection) {
    assert(inp->u_i);
    u_i_ho = gkyl_array_acquire(inp->u_i);
    up->u_i = u_i_ho->on_dev;
  } else {
    assert(inp->alpha_surf && inp->sgn_alpha_surf && inp->const_sgn_alpha);
    alpha_surf_ho = gkyl_array_acquire(inp->alpha_surf);
    sgn_alpha_surf_ho = gkyl_array_acquire(inp->sgn_alpha_surf);
    const_sgn_alpha_ho = gkyl_array_acquire(inp->const_sgn_alpha);
    up->alpha_surf = alpha_surf_ho->on_dev;
    up->sgn_alpha_surf = sgn_alpha_surf_ho->on_dev;
    up->const_sgn_alpha = const_sgn_alpha_ho->on_dev;
  }

  // Only the equations with a wall flux take the flux boundary condition.
  for (int e = 0; e < 2 * up->cdim; ++e) {
    up->bc_flux[e] = inp->bc[e] == GKYL_DG_FLUID_FLUX_BC_ABSORB;
    assert(is_euler || !up->bc_flux[e]);
  }

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // copy the host struct to device struct
  struct gkyl_dg_fluid_conf_flux_surf *up_cu =
    (struct gkyl_dg_fluid_conf_flux_surf *)gkyl_cu_malloc(sizeof(*up));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up), GKYL_CU_MEMCPY_H2D);
  dg_fluid_conf_flux_surf_set_cu_dev_ptrs<<<1, 1>>>(
    up_cu, eqn_type, inp->conf_basis->b_type, inp->conf_basis->poly_order
  );

  // set parent on_dev pointer
  up->on_dev = up_cu;

  // updater should store host pointers
  up->wv_eqn = wv_eqn_ho;
  up->geom = geom_ho;
  up->face_frame = face_frame_ho;
  up->u_i = u_i_ho;
  up->alpha_surf = alpha_surf_ho;
  up->sgn_alpha_surf = sgn_alpha_surf_ho;
  up->const_sgn_alpha = const_sgn_alpha_ho;

  return up;
}
