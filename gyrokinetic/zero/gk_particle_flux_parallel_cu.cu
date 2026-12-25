extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_gk_particle_flux_parallel_priv.h>
}

__global__ static void
particle_flux_parallel_init_cu_ker(struct gkyl_gk_particle_flux_parallel *up)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    up->integral = particle_flux_parallel_integral_kernels[up->cdim - 1][up->vdim - 1];
    up->kernel = up->edge == GKYL_LOWER_EDGE ?
                   choose_gk_collisionless_flux_surf_conf_kern(
                     up->cdim - 1, up->cdim, up->vdim, 1, GKYL_BC_GK_SPECIES_ABSORB
                   ) :
                   choose_gk_collisionless_flux_edge_surf_conf_kern(
                     up->cdim - 1, up->cdim, up->vdim, 1, GKYL_BC_GK_SPECIES_ABSORB
                   );
  }
  for (long i = threadIdx.x + blockIdx.x * blockDim.x; i < up->compact.volume;
       i += blockDim.x * gridDim.x) {
    particle_flux_parallel_init_geometry(up, i);
  }
}

void
particle_flux_parallel_cu_init(struct gkyl_gk_particle_flux_parallel *up)
{
  struct gkyl_gk_particle_flux_parallel device = *up;
  device.gk_geom = up->gk_geom->on_dev;
  device.dg_geom = up->dg_geom->on_dev;
  device.gk_dg_geom = up->gk_dg_geom->on_dev;
  device.vel_map = up->vel_map->on_dev;
  device.surf_geo_fields = up->surf_geo_fields->on_dev;
  device.area = up->area->on_dev;
  up->on_dev = (struct gkyl_gk_particle_flux_parallel *)gkyl_cu_malloc(sizeof(*up));
  device.on_dev = up->on_dev;
  gkyl_cu_memcpy(up->on_dev, &device, sizeof(device), GKYL_CU_MEMCPY_H2D);
  particle_flux_parallel_init_cu_ker<<<up->compact.nblocks, up->compact.nthreads>>>(up->on_dev);
}

#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
#include <cub/block/block_reduce.cuh>

enum { PARTICLE_FLUX_BLOCK_SIZE = 128 };

/**
 * Integrate the velocity cells of one configuration skin cell per block. Each
 * thread sums a fixed stride of velocity cells, then a fixed tree combines
 * those sums independently at each configuration-face node.
 *
 * @param up Device updater.
 * @param fin Skin distribution on the device.
 * @param flux Output particle flux at the configuration-face nodes.
 * @param num_vel Number of velocity cells in each configuration skin cell.
 */
__global__ static void
particle_flux_parallel_advance_deterministic_cu_ker(
  const struct gkyl_gk_particle_flux_parallel *up, const struct gkyl_array *fin,
  struct gkyl_array *flux, long num_vel
)
{
  typedef cub::BlockReduce<double, PARTICLE_FLUX_BLOCK_SIZE, cub::BLOCK_REDUCE_RAKING> BlockReduce;
  __shared__ BlockReduce::TempStorage buffer;
  long first = blockIdx.x * num_vel;
  int pidx[GKYL_MAX_DIM];
  double local[4] = {0.0};
  for (long v = threadIdx.x; v < num_vel; v += PARTICLE_FLUX_BLOCK_SIZE) {
    gkyl_sub_range_inv_idx(&up->phase_skin, first + v, pidx);
    double val[4];
    particle_flux_parallel_cell(up, pidx, fin, val);
    for (int q = 0; q < up->nq; ++q) {
      local[q] += val[q];
    }
  }

  for (int q = 0; q < up->nq; ++q) {
    double sum = BlockReduce(buffer).Sum(local[q]);
    if (threadIdx.x == 0) {
      double *out = (double *)gkyl_array_fetch(flux, gkyl_range_idx(&up->compact, pidx));
      out[q] = sum;
    }
    __syncthreads(); // All threads must finish before reusing the reduction storage.
  }
}
#else
__global__ static void
particle_flux_parallel_advance_cu_ker(
  const struct gkyl_gk_particle_flux_parallel *up, const struct gkyl_array *fin,
  struct gkyl_array *flux
)
{
  int pidx[GKYL_MAX_DIM];
  for (long i = threadIdx.x + blockIdx.x * blockDim.x; i < up->phase_skin.volume;
       i += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&up->phase_skin, i, pidx);
    double val[4];
    particle_flux_parallel_cell(up, pidx, fin, val);
    double *out = (double *)gkyl_array_fetch(flux, gkyl_range_idx(&up->compact, pidx));
    for (int q = 0; q < up->nq; ++q) {
      atomicAdd(out + q, val[q]);
    }
  }
}
#endif

void
particle_flux_parallel_advance_cu(
  struct gkyl_gk_particle_flux_parallel *up, const struct gkyl_array *fin, struct gkyl_array *flux
)
{
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  if (up->phase_skin.volume == 0) {
    return;
  }
  long num_vel = 1;
  for (int d = up->cdim; d < up->phase_skin.ndim; ++d) {
    num_vel *= gkyl_range_shape(&up->phase_skin, d);
  }
  particle_flux_parallel_advance_deterministic_cu_ker<<<
    up->phase_skin.volume / num_vel, PARTICLE_FLUX_BLOCK_SIZE>>>(
    up->on_dev, fin->on_dev, flux->on_dev, num_vel
  );
#else
  particle_flux_parallel_advance_cu_ker<<<up->phase_skin.nblocks, up->phase_skin.nthreads>>>(
    up->on_dev, fin->on_dev, flux->on_dev
  );
#endif
}
