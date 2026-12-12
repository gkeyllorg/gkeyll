/* -*- c++ -*- */

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_dg_maxwell.h>
#include <gkyl_dg_maxwell_priv.h>
}

#include <cassert>

// CUDA kernel to set the device pointers of the volume and surface kernels, of the kernels of the
// face fluxes and of the face-flux terms.
__global__ void static dg_maxwell_set_cu_dev_ptrs(
  struct dg_maxwell *maxwell, enum gkyl_basis_type b_type, int cdim, int poly_order, bool is_mapped
)
{
  dg_maxwell_set_kernels(maxwell, b_type, cdim, poly_order, is_mapped);
}

// Prepare the faces of the Maxwell solve: one thread per record.
__global__ static void
dg_maxwell_prepare_faces_cu_kernel(
  double e_fact, double b_fact, int num_rec, const struct gkyl_array *frames,
  const struct gkyl_array *face_map, int num_face_rec, int map_stride, int num_face_map_rec,
  struct gkyl_array *faces
)
{
  unsigned long num = frames->size * num_rec;
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < num;
       linc += gridDim.x * blockDim.x) {
    dg_maxwell_prepare_face(
      e_fact, b_fact, frames, face_map, num_face_rec, map_stride, num_face_map_rec, faces,
      (long)(linc / num_rec), (int)(linc % num_rec)
    );
  }
}

void
dg_maxwell_prepare_faces_cu(
  double e_fact, double b_fact, const struct gkyl_dg_metric_records *records,
  struct gkyl_array *faces
)
{
  const struct gkyl_array *frames = records->face;
  int num_rec = records->cdim * records->num_face_rec;
  int nthreads = GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_int_div_up(frames->size * num_rec, nthreads);
  dg_maxwell_prepare_faces_cu_kernel<<<nblocks, nthreads>>>(
    e_fact, b_fact, num_rec, frames->on_dev, records->face_map->on_dev, records->num_face_rec,
    records->map_stride, records->num_face_map_rec, faces->on_dev
  );
}

struct gkyl_dg_eqn *
gkyl_dg_maxwell_cu_dev_inew(const struct gkyl_dg_maxwell_inp *inp)
{
  struct dg_maxwell *maxwell = (struct dg_maxwell *)gkyl_malloc(sizeof(struct dg_maxwell));

  // Sizes, parameters, flux boundary conditions and the acquired records, held field and geometry
  // of the theta-pole faces (host function: uses the basis functions).
  dg_maxwell_setup(maxwell, inp);

  maxwell->eqn.flags = 0;
  GKYL_SET_CU_ALLOC(maxwell->eqn.flags);

  // The position-map Jacobian (borrowed; device array) is required: callers without a nonuniform
  // position map pass an identity position map's Jacobian (J = 1 at every quadrature point), which
  // keeps the kernels bit-identical to the uniform-grid case.
  assert(inp->jacob_pos);
  maxwell->jacob_pos = inp->jacob_pos->on_dev;
  struct gkyl_array *conf_flux_surf_ho = gkyl_array_acquire(inp->conf_flux_surf);
  maxwell->conf_flux_surf = conf_flux_surf_ho->on_dev;

  // Records of the geometry (device arrays): the metric and the terms of the map at the volume
  // nodes, the terms of the map at the nodes of the faces, and the prepared faces.
  struct gkyl_array *face_ho = dg_maxwell_faces_new(inp);
  maxwell->metric_vol = inp->records->vol->on_dev;
  maxwell->vol_map = inp->records->vol_map->on_dev;
  maxwell->face_map = inp->records->face_map->on_dev;
  maxwell->face = face_ho->on_dev;

  // The held field and the geometry of the theta-pole faces (acquired by the setup).
  struct gkyl_array *held_ho = maxwell->held;
  maxwell->held = held_ho ? held_ho->on_dev : 0;
  const struct gkyl_array *pole_surf_ho[GKYL_MAX_CDIM][5];
  const struct gkyl_array *pole_det_h_vol_ho = maxwell->pole_det_h_vol;
  for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
    for (int g = 0; g < 5; ++g) {
      pole_surf_ho[d][g] = maxwell->pole_surf[d][g];
      maxwell->pole_surf[d][g] = pole_surf_ho[d][g] ? pole_surf_ho[d][g]->on_dev : 0;
    }
  }
  maxwell->pole_det_h_vol = pole_det_h_vol_ho ? pole_det_h_vol_ho->on_dev : 0;

  // copy the host struct to device struct
  struct dg_maxwell *maxwell_cu = (struct dg_maxwell *)gkyl_cu_malloc(sizeof(struct dg_maxwell));
  gkyl_cu_memcpy(maxwell_cu, maxwell, sizeof(struct dg_maxwell), GKYL_CU_MEMCPY_H2D);
  dg_maxwell_set_cu_dev_ptrs<<<1, 1>>>(
    maxwell_cu, inp->cbasis->b_type, inp->cbasis->ndim, inp->cbasis->poly_order,
    inp->records->is_mapped
  );

  // set parent on_dev pointer
  maxwell->eqn.on_dev = &maxwell_cu->eqn;

  // Host-side equation object should store host pointers.
  maxwell->jacob_pos = inp->jacob_pos;
  maxwell->conf_flux_surf = conf_flux_surf_ho;
  maxwell->metric_vol = inp->records->vol;
  maxwell->vol_map = inp->records->vol_map;
  maxwell->face_map = inp->records->face_map;
  maxwell->face = face_ho;
  maxwell->held = held_ho;
  for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
    for (int g = 0; g < 5; ++g) {
      maxwell->pole_surf[d][g] = pole_surf_ho[d][g];
    }
  }
  maxwell->pole_det_h_vol = pole_det_h_vol_ho;

  return &maxwell->eqn;
}

// Relax the held field of the relaxing edge r: one thread per boundary cell of the edge.
__global__ static void
gkyl_dg_maxwell_relax_held_cu_kernel(
  const struct gkyl_dg_eqn *eqn, int r, double frac, const struct gkyl_array *em
)
{
  const struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  int dir = maxwell->relax_dir[r];
  const struct gkyl_range *skin_range = &maxwell->relax_skin[r];
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < skin_range->volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(skin_range, linc1, idx);
    long loc_skin = gkyl_range_idx(skin_range, idx);
    // the ghost cell beyond the boundary cell
    idx[dir] += maxwell->relax_sign[r];
    long loc_ghost = gkyl_range_idx(skin_range, idx);
    dg_maxwell_relax_cell(
      maxwell, dir, frac, (const double *)gkyl_array_cfetch(em, loc_skin),
      (double *)gkyl_array_fetch(maxwell->held, loc_ghost)
    );
  }
}

// Host-side wrapper for relaxing the held field on device
void
gkyl_dg_maxwell_relax_held_cu(
  const struct gkyl_dg_eqn *eqn, double frac, const struct gkyl_array *em
)
{
  const struct dg_maxwell *maxwell = container_of(eqn, struct dg_maxwell, eqn);
  for (int r = 0; r < maxwell->num_relax; ++r) {
    const struct gkyl_range *skin_range = &maxwell->relax_skin[r];
    gkyl_dg_maxwell_relax_held_cu_kernel<<<skin_range->nblocks, skin_range->nthreads>>>(
      eqn->on_dev, r, frac, em->on_dev
    );
  }
}
