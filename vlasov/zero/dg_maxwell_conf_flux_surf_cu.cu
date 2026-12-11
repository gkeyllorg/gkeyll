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
#include <math.h>

__global__ static void
gkyl_dg_maxwell_conf_flux_surf_advance_cu_kernel(
  const struct gkyl_dg_maxwell_conf_flux_surf *up, const struct gkyl_range conf_range,
  const struct gkyl_array *em, struct gkyl_array *rate_surf, struct gkyl_array *conf_flux_surf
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
    double *rate_c = (double *)gkyl_array_fetch(rate_surf, loc);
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
        rate_c[dir] = maxwell_conf_flux_surf_boundary_face(
          up, dir, dir, -1, idx, idx_l, em_c, &flux_c[dir * num_comp_dir]
        );
      } else {
        long loc_l = gkyl_range_idx(&conf_range, idx_l);
        rate_c[dir] = up->flux_surf[dir](
          &up->params, up->dx, (const double *)gkyl_array_cfetch(up->jacob_pos, loc_l), jacob_c,
          maxwell_conf_flux_surf_faces(up, dir, loc), up->stride,
          maxwell_conf_flux_surf_face_map(up, dir, loc), up->map_stride,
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
        double *rate_r = (double *)gkyl_array_fetch(rate_surf, loc_r);
        double *flux_r = (double *)gkyl_array_fetch(conf_flux_surf, loc_r);
        if (up->bc_flux[dir + cdim]) {
          rate_r[dir] = maxwell_conf_flux_surf_boundary_face(
            up, dir, dir + cdim, 1, idx, idx_r, em_c, &flux_r[dir * num_comp_dir]
          );
        } else {
          rate_r[dir] = up->flux_surf[dir](
            &up->params, up->dx, jacob_c, (const double *)gkyl_array_cfetch(up->jacob_pos, loc_r),
            maxwell_conf_flux_surf_faces(up, dir, loc_r), up->stride,
            maxwell_conf_flux_surf_face_map(up, dir, loc_r), up->map_stride, em_c,
            (const double *)gkyl_array_cfetch(em, loc_r), &flux_r[dir * num_comp_dir]
          );
        }
      }
    }
  }
}

// A cell takes, in each direction, the larger of the rates of its two faces (its own lower face
// and that of its upper neighbor); the rates of the directions add. One thread per cell.
__global__ static void
gkyl_dg_maxwell_conf_flux_surf_rate_cu_kernel(
  int cdim, const struct gkyl_range conf_range, const struct gkyl_array *rate_surf,
  struct gkyl_array *cflrate
)
{
  int idx[GKYL_MAX_DIM], idx_r[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *rate_lo = (const double *)gkyl_array_cfetch(rate_surf, loc);
    double *cflrate_c = (double *)gkyl_array_fetch(cflrate, loc);
    for (int dir = 0; dir < cdim; ++dir) {
      for (int d = 0; d < cdim; ++d) {
        idx_r[d] = idx[d];
      }
      idx_r[dir] = idx_r[dir] + 1;
      const double *rate_up =
        (const double *)gkyl_array_cfetch(rate_surf, gkyl_range_idx(&conf_range, idx_r));
      cflrate_c[0] += fmax(rate_lo[dir], rate_up[dir]);
    }
  }
}

// Host-side wrapper for computing the numerical fluxes and the CFL rates on device
void
gkyl_dg_maxwell_conf_flux_surf_advance_cu(
  struct gkyl_dg_maxwell_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *em, struct gkyl_array *rate_surf, struct gkyl_array *cflrate,
  struct gkyl_array *conf_flux_surf
)
{
  int nblocks = conf_range->nblocks, nthreads = conf_range->nthreads;
  gkyl_dg_maxwell_conf_flux_surf_advance_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, *conf_range, em->on_dev, rate_surf->on_dev, conf_flux_surf->on_dev
  );
  gkyl_dg_maxwell_conf_flux_surf_rate_cu_kernel<<<nblocks, nthreads>>>(
    up->cdim, *conf_range, rate_surf->on_dev, cflrate->on_dev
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

// Prepare the faces of the Maxwell solve: one thread per record.
__global__ static void
maxwell_conf_flux_surf_prepare_faces_cu_kernel(
  double e_fact, double b_fact, int num_rec, const struct gkyl_array *frames,
  const struct gkyl_array *face_map, int num_face_rec, int map_stride, int num_face_map_rec,
  struct gkyl_array *faces
)
{
  unsigned long num = frames->size * num_rec;
  for (unsigned long linc = threadIdx.x + blockIdx.x * blockDim.x; linc < num;
       linc += gridDim.x * blockDim.x) {
    maxwell_conf_flux_surf_prepare_face(
      e_fact, b_fact, frames, face_map, num_face_rec, map_stride, num_face_map_rec, faces,
      (long)(linc / num_rec), (int)(linc % num_rec)
    );
  }
}

void
maxwell_conf_flux_surf_prepare_faces_cu(
  double e_fact, double b_fact, const struct gkyl_dg_metric_records *records,
  struct gkyl_array *faces
)
{
  const struct gkyl_array *frames = records->face;
  int num_rec = records->cdim * records->num_face_rec;
  int nthreads = GKYL_DEFAULT_NUM_THREADS;
  int nblocks = gkyl_int_div_up(frames->size * num_rec, nthreads);
  maxwell_conf_flux_surf_prepare_faces_cu_kernel<<<nblocks, nthreads>>>(
    e_fact, b_fact, num_rec, frames->on_dev, records->face_map->on_dev, records->num_face_rec,
    records->map_stride, records->num_face_map_rec, faces->on_dev
  );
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
  struct gkyl_array *face_ho = maxwell_conf_flux_surf_faces_new(inp);
  struct gkyl_array *face_map_ho = gkyl_array_acquire(inp->records->face_map);
  struct gkyl_array *jacob_pos_ho = gkyl_array_acquire(inp->jacob_pos);
  struct gkyl_array *held_ho = inp->held ? gkyl_array_acquire(inp->held) : 0;
  up->face = face_ho->on_dev;
  up->face_map = face_map_ho->on_dev;
  up->jacob_pos = jacob_pos_ho->on_dev;
  up->held = held_ho ? held_ho->on_dev : 0;
  // The geometry of the theta-pole faces (acquired by the setup).
  const struct gkyl_array *pole_surf_ho[GKYL_MAX_CDIM][5];
  const struct gkyl_array *pole_det_h_vol_ho = up->pole_det_h_vol;
  for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
    for (int g = 0; g < 5; ++g) {
      pole_surf_ho[d][g] = up->pole_surf[d][g];
      up->pole_surf[d][g] = pole_surf_ho[d][g] ? pole_surf_ho[d][g]->on_dev : 0;
    }
  }
  up->pole_det_h_vol = pole_det_h_vol_ho ? pole_det_h_vol_ho->on_dev : 0;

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
  up->face = face_ho;
  up->face_map = face_map_ho;
  up->jacob_pos = jacob_pos_ho;
  up->held = held_ho;
  for (int d = 0; d < GKYL_MAX_CDIM; ++d) {
    for (int g = 0; g < 5; ++g) {
      up->pole_surf[d][g] = pole_surf_ho[d][g];
    }
  }
  up->pole_det_h_vol = pole_det_h_vol_ho;

  return up;
}
