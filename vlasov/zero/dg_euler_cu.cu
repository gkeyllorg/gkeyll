/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_euler_priv.h>
#include <gkyl_util.h>
}

__global__ void static dg_euler_set_cu_dev_ptrs(struct dg_euler *euler)
{
  dg_euler_set_kernels(euler);
}

struct gkyl_dg_eqn *
gkyl_dg_euler_cu_dev_inew(const struct gkyl_dg_euler_inp *inp)
{
  struct dg_euler *euler = (struct dg_euler *)gkyl_malloc(sizeof(struct dg_euler));
  dg_euler_setup(euler, inp);

  euler->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(euler->eqn.flags);

  // The device struct holds the device pointers of the stored fluxes and of the arrays of the
  // node geometry.
  struct dg_euler euler_dev = *euler;
  euler_dev.node_geom = 0;
  euler_dev.conf_flux_surf = euler->conf_flux_surf->on_dev;
  euler_dev.face_frame = euler->face_frame->on_dev;
  euler_dev.face_map = euler->face_map->on_dev;
  euler_dev.metric_vol = euler->metric_vol->on_dev;
  euler_dev.vol_map = euler->vol_map->on_dev;
  euler_dev.chart_src = euler->chart_src ? euler->chart_src->on_dev : 0;

  // copy the host struct to device struct
  struct dg_euler *euler_cu = (struct dg_euler *)gkyl_cu_malloc(sizeof(struct dg_euler));
  gkyl_cu_memcpy(euler_cu, &euler_dev, sizeof(struct dg_euler), GKYL_CU_MEMCPY_H2D);
  dg_euler_set_cu_dev_ptrs<<<1, 1>>>(euler_cu);

  // set parent on_dev pointer
  euler->eqn.on_dev = &euler_cu->eqn;

  return &euler->eqn;
}

__global__ static void
gkyl_dg_euler_wall_flux_cu_kernel(
  const struct gkyl_dg_eqn *eqn, struct gkyl_rect_grid grid, int dir, int edge,
  struct gkyl_range skin_range, struct gkyl_array *flux_int
)
{
  const struct dg_euler *euler = container_of(eqn, struct dg_euler, eqn);
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < skin_range.volume;
       linc += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&skin_range, linc, idx);
    long loc = gkyl_range_idx(&skin_range, idx);
    dg_euler_wall_flux_cell(
      euler, dir, edge, idx, grid.dx, (double *)gkyl_array_fetch(flux_int, loc)
    );
  }
}

void
gkyl_dg_euler_wall_flux_cu(
  const struct gkyl_dg_eqn *eqn, const struct gkyl_rect_grid *grid, int dir, int edge,
  const struct gkyl_range *skin_range, struct gkyl_array *flux_int
)
{
  int nblocks = skin_range->nblocks, nthreads = skin_range->nthreads;
  gkyl_dg_euler_wall_flux_cu_kernel<<<nblocks, nthreads>>>(
    eqn->on_dev, *grid, dir, edge, *skin_range, flux_int->on_dev
  );
}
