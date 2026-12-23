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

#include <gkyl_segmented_reduce_cu_priv.h>

// Largest number of conf-space quadrature nodes per face (3x).
enum { PARTICLE_FLUX_PARALLEL_MAX_NQ = 4 };

// Flux through the boundary face of each skin cell (segment), summed over its velocity cells.
struct particle_flux_parallel_op {
  const struct gkyl_gk_particle_flux_parallel *up; // Device copy.
  const struct gkyl_array *fin;
  struct gkyl_array *flux;

  struct seg_ctx {
    int cidx[GKYL_MAX_CDIM]; // Conf-space index.
    long cell; // Linear index in the compact range.
  };

  __device__ seg_ctx segment(long seg) const
  {
    seg_ctx ctx;
    gkyl_range_inv_idx(&up->compact, seg, ctx.cidx);
    ctx.cell = gkyl_range_idx(&up->compact, ctx.cidx);
    return ctx;
  }

  __device__ void accumulate(const seg_ctx &ctx, long vel, double *acc) const
  {
    int pidx[GKYL_MAX_DIM];
    seg_reduce_phase_idx(&up->phase_skin, up->cdim, ctx.cidx, vel, pidx);
    double val[PARTICLE_FLUX_PARALLEL_MAX_NQ];
    particle_flux_parallel_cell(up, pidx, fin, val);
    for (int q = 0; q < up->nq; ++q) {
      acc[q] += val[q];
    }
  }

  __device__ void write(const seg_ctx &ctx, int comp, double value) const
  {
    ((double *)gkyl_array_fetch(flux, ctx.cell))[comp] = value;
  }
};

void
particle_flux_parallel_advance_cu(
  struct gkyl_gk_particle_flux_parallel *up, const struct gkyl_array *fin, struct gkyl_array *flux
)
{
  struct particle_flux_parallel_op op = {up->on_dev, fin->on_dev, flux->on_dev};
  long num_vel = seg_reduce_num_vel(&up->phase_skin, up->cdim);
  seg_reduce_sum<PARTICLE_FLUX_PARALLEL_MAX_NQ>(up->red, op, up->compact.volume, num_vel, up->nq);
}
