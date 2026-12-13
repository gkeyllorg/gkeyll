/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_euler_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_eqn.h>
}

#include <cassert>

__global__ void static dg_euler_set_cu_dev_ptrs(struct dg_euler *euler)
{
  dg_euler_set_kernels(euler);
}

struct gkyl_dg_eqn *
gkyl_dg_euler_cu_dev_inew(const struct gkyl_dg_euler_inp *inp)
{
  struct dg_euler *euler = (struct dg_euler *)gkyl_malloc(sizeof(struct dg_euler));

  const struct gkyl_wv_eqn *wv_eqn = inp->wv_eqn;
  int cdim = inp->cbasis->ndim, poly_order = inp->cbasis->poly_order;
  assert(poly_order == 1);
  assert(
    inp->cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY ||
    inp->cbasis->b_type == GKYL_BASIS_MODAL_TENSOR
  );

  euler->eqn_type = wv_eqn->type;
  euler->eqn.num_equations = wv_eqn->num_equations;
  euler->cdim = cdim;
  euler->num_surf = cdim == 1 ? 1 : inp->cbasis->num_basis / (poly_order + 1);

  // Arrays (acquired; device pointers in the device struct). The flow velocity and the pressure
  // are read by the volume term of a grid without the map mapc2p.
  assert(inp->conf_flux_surf && inp->pos_map);
  struct gkyl_array *u_ho = 0, *p_ho = 0;
  if (!inp->records) {
    assert(inp->u && inp->p);
    u_ho = gkyl_array_acquire(inp->u);
    p_ho = gkyl_array_acquire(inp->p);
  }
  struct gkyl_array *conf_flux_surf_ho = gkyl_array_acquire(inp->conf_flux_surf);
  euler->u = u_ho ? u_ho->on_dev : 0;
  euler->p = p_ho ? p_ho->on_dev : 0;
  euler->conf_flux_surf = conf_flux_surf_ho->on_dev;
  euler->pos_map = 0; // Host pointer set after the device memcpy below.
  euler->jacob_pos = inp->pos_map->jacob_pos->on_dev;
  euler->jacob_stride = poly_order + 1;

  euler->conf_range = *inp->conf_range;

  // The parameters of the face fluxes and the geometry (acquired; device pointers in the device
  // struct): the wave geometry, or the arrays of the records of a grid mapped by mapc2p.
  dg_euler_face_flux_setup(euler, inp);
  const struct gkyl_wave_geom *geom_ho = euler->geom;
  const struct gkyl_dg_metric_records *records_ho = euler->records;
  euler->geom = geom_ho ? geom_ho->on_dev : 0;
  euler->records = 0;
  if (records_ho) {
    euler->face_frame = records_ho->face->on_dev;
    euler->face_map = records_ho->face_map->on_dev;
    euler->metric_vol = records_ho->vol->on_dev;
    euler->vol_map = records_ho->vol_map->on_dev;
    euler->chart_src = records_ho->chart_src ? records_ho->chart_src->on_dev : 0;
  }

  euler->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(euler->eqn.flags);
  euler->eqn.ref_count = gkyl_ref_count_init(gkyl_dg_euler_free);

  // copy the host struct to device struct
  struct dg_euler *euler_cu = (struct dg_euler *)gkyl_cu_malloc(sizeof(struct dg_euler));
  gkyl_cu_memcpy(euler_cu, euler, sizeof(struct dg_euler), GKYL_CU_MEMCPY_H2D);
  dg_euler_set_cu_dev_ptrs<<<1, 1>>>(euler_cu);

  // set parent on_dev pointer
  euler->eqn.on_dev = &euler_cu->eqn;

  // updater should store host pointers
  euler->u = u_ho;
  euler->p = p_ho;
  euler->conf_flux_surf = conf_flux_surf_ho;
  euler->pos_map = gkyl_vlasov_position_map_acquire(inp->pos_map);
  euler->jacob_pos = inp->pos_map->jacob_pos;
  euler->geom = geom_ho;
  euler->records = records_ho;
  if (records_ho) {
    euler->face_frame = records_ho->face;
    euler->face_map = records_ho->face_map;
    euler->metric_vol = records_ho->vol;
    euler->vol_map = records_ho->vol_map;
    euler->chart_src = records_ho->chart_src;
  }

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
