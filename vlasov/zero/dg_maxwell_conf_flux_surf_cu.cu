/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_maxwell_conf_flux_surf.h>
#include <gkyl_dg_maxwell_conf_flux_surf_priv.h>
#include <gkyl_util.h>
}

#include <cassert>

__global__ static void
gkyl_dg_maxwell_conf_flux_surf_advance_cu_kernel(
  const struct gkyl_dg_maxwell_conf_flux_surf *up, const struct gkyl_range conf_range,
  const struct gkyl_array *em, struct gkyl_array *conf_flux_surf
)
{
  int cdim = up->cdim;
  int num_comp_dir = 8 * up->num_surf_basis;
  int idx[GKYL_MAX_DIM], idx_l[GKYL_MAX_DIM], idx_r[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    long loc = gkyl_range_idx(&conf_range, idx);
    const double *em_c = (const double *)gkyl_array_cfetch(em, loc);
    const double *jacob_c = (const double *)gkyl_array_cfetch(up->jacob_pos, loc);
    double *flux_c = (double *)gkyl_array_fetch(conf_flux_surf, loc);

    for (int dir = 0; dir < cdim; ++dir) {
      // Each cell owns the flux of its lower face in each direction: the interface flux with the
      // cell one index lower (a ghost cell on the lower edge), or the flux of a flux boundary
      // condition.
      for (int d = 0; d < cdim; ++d) {
        idx_l[d] = idx[d];
      }
      idx_l[dir] = idx_l[dir] - 1;
      if (up->bc_flux[dir] && idx[dir] == conf_range.lower[dir]) {
        maxwell_conf_flux_surf_boundary_face(
          up, dir, dir, -1, idx, idx_l, em_c, &flux_c[dir * num_comp_dir]
        );
      } else {
        long loc_l = gkyl_range_idx(&conf_range, idx_l);
        up->flux_surf[dir](
          up->wv_eqn, gkyl_wave_geom_get(up->geom, idx), up->tau,
          (const double *)gkyl_array_cfetch(up->jacob_pos, loc_l), jacob_c,
          (const double *)gkyl_array_cfetch(em, loc_l), em_c, &flux_c[dir * num_comp_dir]
        );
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
          maxwell_conf_flux_surf_boundary_face(
            up, dir, dir + cdim, 1, idx, idx_r, em_c, &flux_r[dir * num_comp_dir]
          );
        } else {
          up->flux_surf[dir](
            up->wv_eqn, gkyl_wave_geom_get(up->geom, idx_r), up->tau, jacob_c,
            (const double *)gkyl_array_cfetch(up->jacob_pos, loc_r), em_c,
            (const double *)gkyl_array_cfetch(em, loc_r), &flux_r[dir * num_comp_dir]
          );
        }
      }
    }
  }
}

// Host-side wrapper for computing the numerical fluxes on device
void
gkyl_dg_maxwell_conf_flux_surf_advance_cu(
  struct gkyl_dg_maxwell_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, struct gkyl_array *conf_flux_surf
)
{
  int nblocks = conf_range->nblocks, nthreads = conf_range->nthreads;
  gkyl_dg_maxwell_conf_flux_surf_advance_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, *conf_range, em->on_dev, conf_flux_surf->on_dev
  );
}

// Relax the held field of the relaxing edge r: one thread per boundary cell of the edge.
__global__ static void
gkyl_dg_maxwell_conf_flux_surf_relax_held_cu_kernel(
  const struct gkyl_dg_maxwell_conf_flux_surf *up, int r, double frac, const struct gkyl_array *em
)
{
  int dir = up->relax_dir[r];
  const struct gkyl_range *skin_range = &up->relax_skin[r];
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < skin_range->volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(skin_range, linc1, idx);
    long loc_skin = gkyl_range_idx(skin_range, idx);
    // the ghost cell beyond the boundary cell
    idx[dir] += up->relax_sign[r];
    long loc_ghost = gkyl_range_idx(skin_range, idx);
    maxwell_conf_flux_surf_relax_cell(
      up, dir, frac, (const double *)gkyl_array_cfetch(em, loc_skin),
      (double *)gkyl_array_fetch(up->held, loc_ghost)
    );
  }
}

// Host-side wrapper for relaxing the held field on device
void
gkyl_dg_maxwell_conf_flux_surf_relax_held_cu(
  const struct gkyl_dg_maxwell_conf_flux_surf *up, double frac, const struct gkyl_array *em
)
{
  for (int r = 0; r < up->num_relax; ++r) {
    const struct gkyl_range *skin_range = &up->relax_skin[r];
    gkyl_dg_maxwell_conf_flux_surf_relax_held_cu_kernel<<<skin_range->nblocks, skin_range->nthreads>>>(
      up->on_dev, r, frac, em->on_dev
    );
  }
}

// CUDA kernel to set the device pointers of the flux kernels.
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_maxwell_conf_flux_surf_set_cu_dev_ptrs(
  struct gkyl_dg_maxwell_conf_flux_surf *up, enum gkyl_basis_type b_type, int poly_order
)
{
  maxwell_conf_flux_surf_set_kernels(up, b_type, poly_order);
}

gkyl_dg_maxwell_conf_flux_surf *
gkyl_dg_maxwell_conf_flux_surf_cu_dev_inew(const struct gkyl_dg_maxwell_conf_flux_surf_inp *inp)
{
  struct gkyl_dg_maxwell_conf_flux_surf *up =
    (struct gkyl_dg_maxwell_conf_flux_surf *)gkyl_malloc(sizeof(*up));

  // Sizes, exterior weights and reflection signs (host function: uses the basis functions).
  maxwell_conf_flux_surf_setup(up, inp);
  up->use_gpu = true;

  // Acquired objects and arrays (device pointers in the device struct).
  struct gkyl_wv_eqn *wv_eqn_ho = gkyl_wv_eqn_acquire(inp->wv_eqn);
  struct gkyl_wave_geom *geom_ho = gkyl_wave_geom_acquire(inp->geom);
  struct gkyl_array *jacob_pos_ho = gkyl_array_acquire(inp->jacob_pos);
  struct gkyl_array *held_ho = inp->held ? gkyl_array_acquire(inp->held) : 0;
  up->wv_eqn = wv_eqn_ho->on_dev;
  up->geom = geom_ho->on_dev;
  up->jacob_pos = jacob_pos_ho->on_dev;
  up->held = held_ho ? held_ho->on_dev : 0;

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  // copy the host struct to device struct
  struct gkyl_dg_maxwell_conf_flux_surf *up_cu =
    (struct gkyl_dg_maxwell_conf_flux_surf *)gkyl_cu_malloc(sizeof(*up));
  gkyl_cu_memcpy(up_cu, up, sizeof(*up), GKYL_CU_MEMCPY_H2D);
  dg_maxwell_conf_flux_surf_set_cu_dev_ptrs<<<1, 1>>>(
    up_cu, inp->conf_basis->b_type, inp->conf_basis->poly_order
  );

  // set parent on_dev pointer
  up->on_dev = up_cu;

  // updater should store host pointers
  up->wv_eqn = wv_eqn_ho;
  up->geom = geom_ho;
  up->jacob_pos = jacob_pos_ho;
  up->held = held_ho;

  return up;
}
