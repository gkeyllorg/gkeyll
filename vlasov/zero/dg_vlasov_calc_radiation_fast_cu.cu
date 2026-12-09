/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) Vlasov radiation fast path.
//
// The stock device kernel selects calc_radiation through a device function
// pointer (calc_radiation_t), so ptxas reserves a frame for every compatible
// radiation kernel (STACK=5848 B for gkyl_dg_vlasov_calc_radiation_cu_kernel).
// Here the canonical generated bodies are inlined in a private namespace and
// selected with a compile-time dispatch on (basis type, vdim, order, model).
// No experiment-visible code is duplicated: every body comes from
// vlasov/ker/vlasov/rad_*.c.

#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_vlasov_calc_radiation.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_kernels.h>
#include <gkyl_vlasov_velocity_map.h>
}

namespace rad_fast_ker
{

// All generated curvature radiation kernels call pow(p, 3.0). Specializing the
// constant exponent 3.0 to x * x * x eliminates libdevice __nv_pow calls,
// keeping every radiation kernel at 0 B stack and 0 B spill on sm_80 and sm_120.
__device__ __forceinline__ double
pow(double x, double y)
{
  return (y == 3.0) ? (x * x * x) : ::pow(x, y);
}

#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__

#include "../ker/vlasov/rad_compton_1v_ser_p1.c"
#include "../ker/vlasov/rad_compton_1v_ser_p2.c"
#include "../ker/vlasov/rad_compton_1v_ser_p3.c"
#include "../ker/vlasov/rad_compton_2v_ser_p1.c"
#include "../ker/vlasov/rad_compton_2v_ser_p2.c"
#include "../ker/vlasov/rad_compton_3v_ser_p1.c"
#include "../ker/vlasov/rad_compton_3v_ser_p2.c"

#include "../ker/vlasov/rad_curvature_1v_ser_p1.c"
#include "../ker/vlasov/rad_curvature_1v_ser_p2.c"
#include "../ker/vlasov/rad_curvature_1v_ser_p3.c"
#include "../ker/vlasov/rad_curvature_2v_ser_p1.c"
#include "../ker/vlasov/rad_curvature_2v_ser_p2.c"
#include "../ker/vlasov/rad_curvature_3v_ser_p1.c"
#include "../ker/vlasov/rad_curvature_3v_ser_p2.c"

#include "../ker/vlasov/rad_compton_1v_tensor_p1.c"
#include "../ker/vlasov/rad_compton_1v_tensor_p2.c"
#include "../ker/vlasov/rad_compton_1v_tensor_p3.c"
#include "../ker/vlasov/rad_compton_2v_tensor_p1.c"
#include "../ker/vlasov/rad_compton_2v_tensor_p2.c"
#include "../ker/vlasov/rad_compton_3v_tensor_p1.c"
#include "../ker/vlasov/rad_compton_3v_tensor_p2.c"

#include "../ker/vlasov/rad_curvature_1v_tensor_p1.c"
#include "../ker/vlasov/rad_curvature_1v_tensor_p2.c"
#include "../ker/vlasov/rad_curvature_1v_tensor_p3.c"
#include "../ker/vlasov/rad_curvature_2v_tensor_p1.c"
#include "../ker/vlasov/rad_curvature_2v_tensor_p2.c"
#include "../ker/vlasov/rad_curvature_3v_tensor_p1.c"
#include "../ker/vlasov/rad_curvature_3v_tensor_p2.c"

#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__

} // namespace rad_fast_ker

namespace
{

constexpr int RAD_FAST_THREADS = 128;

template <int BT, int VDIM, int ORDER, int RAD>
__device__ __forceinline__ void
rad_call(
  const double *w, const double *dv, const double *vmap, double t_cool, double p0, double *rad
)
{
  if constexpr (BT == GKYL_BASIS_MODAL_SERENDIPITY) {
    if constexpr (RAD == GKYL_VM_COMPTON_RADIATION) {
      if constexpr (VDIM == 1 && ORDER == 1) {
        rad_fast_ker::rad_compton_1v_ser_p1(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 1 && ORDER == 2) {
        rad_fast_ker::rad_compton_1v_ser_p2(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 1 && ORDER == 3) {
        rad_fast_ker::rad_compton_1v_ser_p3(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 2 && ORDER == 1) {
        rad_fast_ker::rad_compton_2v_ser_p1(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 2 && ORDER == 2) {
        rad_fast_ker::rad_compton_2v_ser_p2(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 3 && ORDER == 1) {
        rad_fast_ker::rad_compton_3v_ser_p1(w, dv, vmap, t_cool, p0, rad);
      } else {
        rad_fast_ker::rad_compton_3v_ser_p2(w, dv, vmap, t_cool, p0, rad);
      }
    } else {
      if constexpr (VDIM == 1 && ORDER == 1) {
        rad_fast_ker::rad_curvature_1v_ser_p1(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 1 && ORDER == 2) {
        rad_fast_ker::rad_curvature_1v_ser_p2(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 1 && ORDER == 3) {
        rad_fast_ker::rad_curvature_1v_ser_p3(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 2 && ORDER == 1) {
        rad_fast_ker::rad_curvature_2v_ser_p1(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 2 && ORDER == 2) {
        rad_fast_ker::rad_curvature_2v_ser_p2(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 3 && ORDER == 1) {
        rad_fast_ker::rad_curvature_3v_ser_p1(w, dv, vmap, t_cool, p0, rad);
      } else {
        rad_fast_ker::rad_curvature_3v_ser_p2(w, dv, vmap, t_cool, p0, rad);
      }
    }
  } else {
    if constexpr (RAD == GKYL_VM_COMPTON_RADIATION) {
      if constexpr (VDIM == 1 && ORDER == 1) {
        rad_fast_ker::rad_compton_1v_tensor_p1(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 1 && ORDER == 2) {
        rad_fast_ker::rad_compton_1v_tensor_p2(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 1 && ORDER == 3) {
        rad_fast_ker::rad_compton_1v_tensor_p3(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 2 && ORDER == 1) {
        rad_fast_ker::rad_compton_2v_tensor_p1(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 2 && ORDER == 2) {
        rad_fast_ker::rad_compton_2v_tensor_p2(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 3 && ORDER == 1) {
        rad_fast_ker::rad_compton_3v_tensor_p1(w, dv, vmap, t_cool, p0, rad);
      } else {
        rad_fast_ker::rad_compton_3v_tensor_p2(w, dv, vmap, t_cool, p0, rad);
      }
    } else {
      if constexpr (VDIM == 1 && ORDER == 1) {
        rad_fast_ker::rad_curvature_1v_tensor_p1(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 1 && ORDER == 2) {
        rad_fast_ker::rad_curvature_1v_tensor_p2(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 1 && ORDER == 3) {
        rad_fast_ker::rad_curvature_1v_tensor_p3(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 2 && ORDER == 1) {
        rad_fast_ker::rad_curvature_2v_tensor_p1(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 2 && ORDER == 2) {
        rad_fast_ker::rad_curvature_2v_tensor_p2(w, dv, vmap, t_cool, p0, rad);
      } else if constexpr (VDIM == 3 && ORDER == 1) {
        rad_fast_ker::rad_curvature_3v_tensor_p1(w, dv, vmap, t_cool, p0, rad);
      } else {
        rad_fast_ker::rad_curvature_3v_tensor_p2(w, dv, vmap, t_cool, p0, rad);
      }
    }
  }
}

template <int BT, int VDIM, int ORDER, int RAD>
__global__ static void
rad_ker(
  struct gkyl_rect_grid vel_grid, struct gkyl_range vel_range, const struct gkyl_array *vmap,
  double t_cool, double p0, struct gkyl_array *rad
)
{
  int idx[GKYL_MAX_DIM];
  double xc[GKYL_MAX_DIM];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < (unsigned long)vel_range.volume;
       linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {
    gkyl_sub_range_inv_idx(&vel_range, (long)linc1, idx);
    gkyl_rect_grid_cell_center(&vel_grid, idx, xc);
    long loc = gkyl_range_idx(&vel_range, idx);
    const double *vmap_d = vmap ? (const double *)gkyl_array_cfetch(vmap, loc) : 0;
    rad_call<BT, VDIM, ORDER, RAD>(
      xc, vel_grid.dx, vmap_d, t_cool, p0, (double *)gkyl_array_fetch(rad, loc)
    );
  }
}

static bool
rad_fast_supported(int b_type, int vdim, int poly_order, int radiation_id)
{
  if (vdim < 1 || vdim > 3) {
    return false;
  }
  if (b_type != GKYL_BASIS_MODAL_SERENDIPITY && b_type != GKYL_BASIS_MODAL_TENSOR) {
    return false;
  }
  if (radiation_id != GKYL_VM_COMPTON_RADIATION && radiation_id != GKYL_VM_CURVATURE_RADIATION) {
    return false;
  }
  if (vdim == 1) {
    return poly_order >= 1 && poly_order <= 3;
  }
  return poly_order == 1 || poly_order == 2;
}

template <int BT, int VDIM, int ORDER, int RAD>
static void
rad_launch(
  const struct gkyl_rect_grid *vel_grid, const struct gkyl_range *vel_range,
  const struct gkyl_array *vmap, double t_cool, double p0, struct gkyl_array *rad
)
{
  int nthreads = RAD_FAST_THREADS;
  int nblocks = gkyl_cu_nblocks_capped(vel_range->volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }
  rad_ker<BT, VDIM, ORDER, RAD><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    *vel_grid, *vel_range, vmap ? vmap->on_dev : nullptr, t_cool, p0, rad->on_dev
  );
}

template <int BT, int VDIM, int ORDER>
static bool
rad_launch_models(
  int radiation_id, const struct gkyl_rect_grid *vel_grid, const struct gkyl_range *vel_range,
  const struct gkyl_array *vmap, double t_cool, double p0, struct gkyl_array *rad
)
{
  if (radiation_id == GKYL_VM_COMPTON_RADIATION) {
    rad_launch<BT, VDIM, ORDER, GKYL_VM_COMPTON_RADIATION>(
      vel_grid, vel_range, vmap, t_cool, p0, rad
    );
  } else {
    rad_launch<BT, VDIM, ORDER, GKYL_VM_CURVATURE_RADIATION>(
      vel_grid, vel_range, vmap, t_cool, p0, rad
    );
  }
  return true;
}

template <int BT, int VDIM>
static bool
rad_launch_order(
  int poly_order, int radiation_id, const struct gkyl_rect_grid *vel_grid,
  const struct gkyl_range *vel_range, const struct gkyl_array *vmap, double t_cool, double p0,
  struct gkyl_array *rad
)
{
  if (poly_order == 1) {
    return rad_launch_models<BT, VDIM, 1>(radiation_id, vel_grid, vel_range, vmap, t_cool, p0, rad);
  } else if (poly_order == 2) {
    return rad_launch_models<BT, VDIM, 2>(radiation_id, vel_grid, vel_range, vmap, t_cool, p0, rad);
  }
  if constexpr (VDIM == 1) {
    if (poly_order == 3) {
      return rad_launch_models<BT, 1, 3>(radiation_id, vel_grid, vel_range, vmap, t_cool, p0, rad);
    }
  }
  return false;
}

template <int BT>
static bool
rad_launch_dim(
  int vdim, int poly_order, int radiation_id, const struct gkyl_rect_grid *vel_grid,
  const struct gkyl_range *vel_range, const struct gkyl_array *vmap, double t_cool, double p0,
  struct gkyl_array *rad
)
{
  if (vdim == 1) {
    return rad_launch_order<BT, 1>(
      poly_order, radiation_id, vel_grid, vel_range, vmap, t_cool, p0, rad
    );
  } else if (vdim == 2) {
    return rad_launch_order<BT, 2>(
      poly_order, radiation_id, vel_grid, vel_range, vmap, t_cool, p0, rad
    );
  }
  return rad_launch_order<BT, 3>(
    poly_order, radiation_id, vel_grid, vel_range, vmap, t_cool, p0, rad
  );
}

} // namespace

extern "C" bool
gkyl_dg_vlasov_calc_radiation_has_fast_cu(
  enum gkyl_basis_type b_type, int vdim, int poly_order, enum gkyl_vlasov_radiation_id radiation_id
)
{
  return rad_fast_supported((int)b_type, vdim, poly_order, (int)radiation_id);
}

extern "C" bool
gkyl_dg_vlasov_calc_radiation_fast_cu(
  const struct gkyl_rect_grid *vel_grid, const struct gkyl_basis *vel_basis,
  const struct gkyl_range *vel_range, enum gkyl_vlasov_radiation_id radiation_id,
  const struct gkyl_vlasov_velocity_map *vel_map, double t_cool, double p0, struct gkyl_array *rad
)
{
  if (vel_grid == nullptr || vel_basis == nullptr || vel_range == nullptr || rad == nullptr) {
    return false;
  }
  int vdim = vel_basis->ndim;
  int poly_order = vel_basis->poly_order;
  if (!rad_fast_supported((int)vel_basis->b_type, vdim, poly_order, (int)radiation_id)) {
    return false;
  }
  if (vel_range->volume <= 0) {
    return true;
  }

  const struct gkyl_array *vmap = vel_map ? vel_map->vmap : nullptr;
  if (vel_basis->b_type == GKYL_BASIS_MODAL_SERENDIPITY) {
    return rad_launch_dim<GKYL_BASIS_MODAL_SERENDIPITY>(
      vdim, poly_order, (int)radiation_id, vel_grid, vel_range, vmap, t_cool, p0, rad
    );
  }
  return rad_launch_dim<GKYL_BASIS_MODAL_TENSOR>(
    vdim, poly_order, (int)radiation_id, vel_grid, vel_range, vmap, t_cool, p0, rad
  );
}
