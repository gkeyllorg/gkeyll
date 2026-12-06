/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) hyper_dg fast path for the Vlasov
// equation. Supported configurations:
//   1. 2x3v tensor p=1 hybrid (p=1 conf x p=2 vel), GKYL_MODEL_TRIAD with
//      GKYL_HAMIL_VEL_SPARSE, GKYL_FIELD_NULL, use_lo=false (kinetic neutrals
//      in rt_gk_sheath_cx_2x2v_p1).
//   2. 1x3v serendipity p=2, GKYL_MODEL_DEFAULT with GKYL_HAMIL_VEL_SPARSE,
//      no EM/phi/rad forces, use_lo=false (rt_vlasov_bgk_cross_relax_1x3v).
//
// Canonical generated volume and surface kernels are embedded verbatim under
// private names alongside TU-static copies of the nod2mod projection tables,
// avoiding indirect device calls and the 32 KB RDC ABI stack floor. Every
// other equation falls back to the stock RDC path.

#include <math.h>
#include <stddef.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_vlasov_struct_priv.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_kernels.h>
#include <gkyl_vlasov_triad_nodal_kernels.h>
}

// Include the header-static nod2mod projection tables directly so -rdc=false
// sees initialized TU-local device tables with zero cross-TU linkage.
#include <gkyl_vlasov_surf_nod2mod_tables_2x3v_tensor_p1.h>
#include <gkyl_vlasov_surf_nod2mod_tables_1x3v_ser_p2.h>

#define vlasov_boundary_ho_surfvx_2x3v_tensor_p1 \
  vlasov_hyper_fast_vlasov_boundary_ho_surfvx_2x3v_tensor_p1
#define vlasov_boundary_ho_surfvy_2x3v_tensor_p1 \
  vlasov_hyper_fast_vlasov_boundary_ho_surfvy_2x3v_tensor_p1
#define vlasov_boundary_ho_surfvz_2x3v_tensor_p1 \
  vlasov_hyper_fast_vlasov_boundary_ho_surfvz_2x3v_tensor_p1
#define vlasov_boundary_ho_surfx_2x3v_tensor_p1 \
  vlasov_hyper_fast_vlasov_boundary_ho_surfx_2x3v_tensor_p1
#define vlasov_boundary_ho_surfy_2x3v_tensor_p1 \
  vlasov_hyper_fast_vlasov_boundary_ho_surfy_2x3v_tensor_p1
#define vlasov_ho_surfvx_2x3v_tensor_p1 vlasov_hyper_fast_vlasov_ho_surfvx_2x3v_tensor_p1
#define vlasov_ho_surfvy_2x3v_tensor_p1 vlasov_hyper_fast_vlasov_ho_surfvy_2x3v_tensor_p1
#define vlasov_ho_surfvz_2x3v_tensor_p1 vlasov_hyper_fast_vlasov_ho_surfvz_2x3v_tensor_p1
#define vlasov_ho_surfx_2x3v_tensor_p1 vlasov_hyper_fast_vlasov_ho_surfx_2x3v_tensor_p1
#define vlasov_ho_surfy_2x3v_tensor_p1 vlasov_hyper_fast_vlasov_ho_surfy_2x3v_tensor_p1
#define vlasov_triad_nodal_vel_sparse_vol_2x3v_tensor_p1 \
  vlasov_hyper_fast_vlasov_triad_nodal_vel_sparse_vol_2x3v_tensor_p1

#define vlasov_hamil_vel_sparse_vol_1x3v_ser_p2 \
  vlasov_hyper_fast_vlasov_hamil_vel_sparse_vol_1x3v_ser_p2
#define vlasov_hamil_vel_sparse_surfx_1x3v_ser_p2 \
  vlasov_hyper_fast_vlasov_hamil_vel_sparse_surfx_1x3v_ser_p2
#define vlasov_hamil_vel_sparse_boundary_surfx_1x3v_ser_p2 \
  vlasov_hyper_fast_vlasov_hamil_vel_sparse_boundary_surfx_1x3v_ser_p2
#define vlasov_ho_surfvx_1x3v_ser_p2 vlasov_hyper_fast_vlasov_ho_surfvx_1x3v_ser_p2
#define vlasov_ho_surfvy_1x3v_ser_p2 vlasov_hyper_fast_vlasov_ho_surfvy_1x3v_ser_p2
#define vlasov_ho_surfvz_1x3v_ser_p2 vlasov_hyper_fast_vlasov_ho_surfvz_1x3v_ser_p2
#define vlasov_boundary_ho_surfvx_1x3v_ser_p2 \
  vlasov_hyper_fast_vlasov_boundary_ho_surfvx_1x3v_ser_p2
#define vlasov_boundary_ho_surfvy_1x3v_ser_p2 \
  vlasov_hyper_fast_vlasov_boundary_ho_surfvy_1x3v_ser_p2
#define vlasov_boundary_ho_surfvz_1x3v_ser_p2 \
  vlasov_hyper_fast_vlasov_boundary_ho_surfvz_1x3v_ser_p2

#undef GKYL_CU_DH
#define GKYL_CU_DH static __device__ __forceinline__
#include "vlasov/vlasov_triad_nodal_vel_sparse_vol_2x3v_tensor_p1.c"
#include "vlasov/vlasov_ho_surfx_2x3v_tensor_p1.c"
#include "vlasov/vlasov_ho_surfy_2x3v_tensor_p1.c"
#include "vlasov/vlasov_boundary_ho_surfx_2x3v_tensor_p1.c"
#include "vlasov/vlasov_boundary_ho_surfy_2x3v_tensor_p1.c"
#include "vlasov/vlasov_ho_surfvx_2x3v_tensor_p1.c"
#include "vlasov/vlasov_ho_surfvy_2x3v_tensor_p1.c"
#include "vlasov/vlasov_ho_surfvz_2x3v_tensor_p1.c"
#include "vlasov/vlasov_boundary_ho_surfvx_2x3v_tensor_p1.c"
#include "vlasov/vlasov_boundary_ho_surfvy_2x3v_tensor_p1.c"
#include "vlasov/vlasov_boundary_ho_surfvz_2x3v_tensor_p1.c"

#include "vlasov/vlasov_hamil_vel_sparse_vol_1x3v_ser_p2.c"
#include "vlasov/vlasov_hamil_vel_sparse_surfx_1x3v_ser_p2.c"
#include "vlasov/vlasov_hamil_vel_sparse_boundary_surfx_1x3v_ser_p2.c"
#include "vlasov/vlasov_ho_surfvx_1x3v_ser_p2.c"
#include "vlasov/vlasov_ho_surfvy_1x3v_ser_p2.c"
#include "vlasov/vlasov_ho_surfvz_1x3v_ser_p2.c"
#include "vlasov/vlasov_boundary_ho_surfvx_1x3v_ser_p2.c"
#include "vlasov/vlasov_boundary_ho_surfvy_1x3v_ser_p2.c"
#include "vlasov/vlasov_boundary_ho_surfvz_1x3v_ser_p2.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__

#undef vlasov_boundary_ho_surfvx_2x3v_tensor_p1
#undef vlasov_boundary_ho_surfvy_2x3v_tensor_p1
#undef vlasov_boundary_ho_surfvz_2x3v_tensor_p1
#undef vlasov_boundary_ho_surfx_2x3v_tensor_p1
#undef vlasov_boundary_ho_surfy_2x3v_tensor_p1
#undef vlasov_ho_surfvx_2x3v_tensor_p1
#undef vlasov_ho_surfvy_2x3v_tensor_p1
#undef vlasov_ho_surfvz_2x3v_tensor_p1
#undef vlasov_ho_surfx_2x3v_tensor_p1
#undef vlasov_ho_surfy_2x3v_tensor_p1
#undef vlasov_triad_nodal_vel_sparse_vol_2x3v_tensor_p1
#undef vlasov_hamil_vel_sparse_vol_1x3v_ser_p2
#undef vlasov_hamil_vel_sparse_surfx_1x3v_ser_p2
#undef vlasov_hamil_vel_sparse_boundary_surfx_1x3v_ser_p2
#undef vlasov_ho_surfvx_1x3v_ser_p2
#undef vlasov_ho_surfvy_1x3v_ser_p2
#undef vlasov_ho_surfvz_1x3v_ser_p2
#undef vlasov_boundary_ho_surfvx_1x3v_ser_p2
#undef vlasov_boundary_ho_surfvy_1x3v_ser_p2
#undef vlasov_boundary_ho_surfvz_1x3v_ser_p2

extern "C" void gkyl_vlasov_free(const struct gkyl_ref_count *ref);

namespace
{

constexpr int VLASOV_HYPER_FAST_THREADS = 128;

enum vlasov_hyper_fast_kind {
  VLASOV_HYPER_FAST_NONE = 0,
  VLASOV_HYPER_FAST_2X3V_TRIAD_TENSOR_P1,
  VLASOV_HYPER_FAST_1X3V_DEFAULT_SER_P2
};

vlasov_hyper_fast_kind
vlasov_hyper_fast_classify(const struct gkyl_hyper_dg *up)
{
  if (up == nullptr || up->equation == nullptr || up->equation->on_dev == nullptr ||
      up->equation->ref_count.free != gkyl_vlasov_free) {
    return VLASOV_HYPER_FAST_NONE;
  }
  const struct dg_vlasov *v = container_of(up->equation, struct dg_vlasov, eqn);
  if (up->ndim != v->pdim || v->use_lo || v->has_E || v->has_phi || v->has_B || v->has_rad ||
      v->hamil_id != GKYL_HAMIL_VEL_SPARSE || v->vel_flux_surf == nullptr) {
    return VLASOV_HYPER_FAST_NONE;
  }
  for (int d = 0; d < up->num_up_dirs; ++d) {
    if (up->update_dirs[d] < 0 || up->update_dirs[d] >= v->pdim) {
      return VLASOV_HYPER_FAST_NONE;
    }
  }
  if (v->b_type == GKYL_BASIS_MODAL_TENSOR && v->poly_order == 1 && v->cdim == 2 && v->pdim == 5 &&
      v->model_id == GKYL_MODEL_TRIAD && v->use_conf_flux_surf && v->conf_flux_surf != nullptr) {
    return VLASOV_HYPER_FAST_2X3V_TRIAD_TENSOR_P1;
  }
  if (v->b_type == GKYL_BASIS_MODAL_SERENDIPITY && v->poly_order == 2 && v->cdim == 1 &&
      v->pdim == 4 && v->model_id == GKYL_MODEL_DEFAULT && !v->use_conf_flux_surf) {
    return VLASOV_HYPER_FAST_1X3V_DEFAULT_SER_P2;
  }
  return VLASOV_HYPER_FAST_NONE;
}

// ---------------------------------------------------------------------------
// 2x3v tensor p=1 TRIAD neutral kernels
// ---------------------------------------------------------------------------
__device__ __forceinline__ double
vlasov_hyper_fast_vol_2x3v(
  const struct dg_vlasov *v, const double *xc, const double *dx, const int *idx, const double *qIn,
  double *out
)
{
  if (fabs(qIn[0]) < v->skip_cell_thresh) {
    return 0.0;
  }
  int idx_vel[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    idx_vel[i] = idx[2 + i];
  }
  long cidx = gkyl_range_idx(&v->conf_range, idx);
  long vidx = gkyl_range_idx(&v->vel_range, idx_vel);
  long hidx = gkyl_range_idx(&v->hamil_range, idx_vel);
  const double *f_no_J =
    v->f_no_J ? (const double *)gkyl_array_cfetch(v->f_no_J, gkyl_range_idx(&v->phase_range, idx)) :
                qIn;
  vlasov_hyper_fast_vlasov_triad_nodal_vel_sparse_vol_2x3v_tensor_p1(
    xc, dx, v->vmap ? (const double *)gkyl_array_cfetch(v->vmap, vidx) : 0,
    v->jacob_pos ? (const double *)gkyl_array_cfetch(v->jacob_pos, cidx) : 0,
    v->jacob_vel ? (const double *)gkyl_array_cfetch(v->jacob_vel, vidx) : 0,
    (const double *)gkyl_array_cfetch(v->poisson_tensor_conf, cidx),
    (const double *)gkyl_array_cfetch(v->hamil, hidx), qIn, f_no_J, out
  );
  return 0.0;
}

__global__ static void
vlasov_hyper_fast_vol_2x3v_ker(
  struct gkyl_hyper_dg up, const struct dg_vlasov *v, struct gkyl_range update_range,
  const struct gkyl_array *GKYL_RESTRICT fIn, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
)
{
  int idxc[6];
  double xcc[6];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < update_range.volume; linc1 += (unsigned long)blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&update_range, linc1, idxc);
    gkyl_rect_grid_cell_center(&up.grid, idxc, xcc);
    long linc = gkyl_range_idx(&update_range, idxc);
    double cflr = vlasov_hyper_fast_vol_2x3v(
      v, xcc, up.grid.dx, idxc, (const double *)gkyl_array_cfetch(fIn, linc),
      (double *)gkyl_array_fetch(rhs, linc)
    );
    double *cfl = (double *)gkyl_array_fetch(cflrate, linc);
    cfl[0] += cflr;
  }
}

template <int DIR>
__global__ static void
vlasov_hyper_fast_dir_2x3v_ker(
  struct gkyl_hyper_dg up, const struct dg_vlasov *v, struct gkyl_range update_range,
  const struct gkyl_array *GKYL_RESTRICT fIn, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
)
{
  constexpr int PDIM = 5;
  int idxc[6], idxl[6], idxr[6];
  double xcc[6];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < update_range.volume; linc1 += (unsigned long)blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&update_range, linc1, idxc);
    gkyl_rect_grid_cell_center(&up.grid, idxc, xcc);
    long linc = gkyl_range_idx(&update_range, idxc);
    const double *qInC = (const double *)gkyl_array_cfetch(fIn, linc);
    double *out = (double *)gkyl_array_fetch(rhs, linc);
    double cfls = 0.0;
#pragma unroll
    for (int k = 0; k < PDIM; ++k) {
      idxl[k] = idxc[k];
      idxr[k] = idxc[k];
    }
    const bool is_lo = up.zero_flux_flags[DIR] && idxc[DIR] == update_range.lower[DIR];
    const bool is_up = up.zero_flux_flags[DIR + PDIM] && idxc[DIR] == update_range.upper[DIR];
    if (is_lo && is_up) {
      // Singleton dimension with zero-flux on both faces: no active face in DIR.
      continue;
    } else if (is_lo || is_up) {
      int edge = is_lo ? -1 : 1;
      // Match hyper_dg_cu.cu: idxl is idxEdge = idxc - edge, idxc is idxSkin.
      idxl[DIR] -= edge;
      long line = gkyl_range_idx(&update_range, idxl);
      const double *qInEdge = (const double *)gkyl_array_cfetch(fIn, line);
      if (!(fabs(qInEdge[0]) < v->skip_cell_thresh && fabs(qInC[0]) < v->skip_cell_thresh)) {
        // Lower-owned fluxes: edge == -1 reads idxEdge (idxl), edge == +1 reads idxSkin (idxc).
        const int *idx_flux = (edge == -1) ? idxl : idxc;
        long pflux = gkyl_range_idx(&v->phase_range, idx_flux);
        if constexpr (DIR == 0) {
          const double *f = (const double *)gkyl_array_cfetch(v->conf_flux_surf, pflux);
          cfls = vlasov_hyper_fast_vlasov_boundary_ho_surfx_2x3v_tensor_p1(
            xcc, up.grid.dx, edge, f, out
          );
        } else if constexpr (DIR == 1) {
          const double *f = (const double *)gkyl_array_cfetch(v->conf_flux_surf, pflux);
          cfls = vlasov_hyper_fast_vlasov_boundary_ho_surfy_2x3v_tensor_p1(
            xcc, up.grid.dx, edge, f, out
          );
        } else if constexpr (DIR == 2) {
          const double *f = (const double *)gkyl_array_cfetch(v->vel_flux_surf, pflux);
          cfls = vlasov_hyper_fast_vlasov_boundary_ho_surfvx_2x3v_tensor_p1(
            xcc, up.grid.dx, edge, f, out
          );
        } else if constexpr (DIR == 3) {
          const double *f = (const double *)gkyl_array_cfetch(v->vel_flux_surf, pflux);
          cfls = vlasov_hyper_fast_vlasov_boundary_ho_surfvy_2x3v_tensor_p1(
            xcc, up.grid.dx, edge, f, out
          );
        } else {
          const double *f = (const double *)gkyl_array_cfetch(v->vel_flux_surf, pflux);
          cfls = vlasov_hyper_fast_vlasov_boundary_ho_surfvz_2x3v_tensor_p1(
            xcc, up.grid.dx, edge, f, out
          );
        }
      }
    } else {
      idxl[DIR] -= 1;
      idxr[DIR] += 1;
      long linl = gkyl_range_idx(&update_range, idxl);
      long linr = gkyl_range_idx(&update_range, idxr);
      const double *qInL = (const double *)gkyl_array_cfetch(fIn, linl);
      const double *qInR = (const double *)gkyl_array_cfetch(fIn, linr);
      if (!(fabs(qInL[0]) < v->skip_cell_thresh && fabs(qInC[0]) < v->skip_cell_thresh &&
            fabs(qInR[0]) < v->skip_cell_thresh)) {
        long pC = gkyl_range_idx(&v->phase_range, idxc);
        long pR = gkyl_range_idx(&v->phase_range, idxr);
        if constexpr (DIR == 0) {
          const double *fl = (const double *)gkyl_array_cfetch(v->conf_flux_surf, pC);
          const double *fr = (const double *)gkyl_array_cfetch(v->conf_flux_surf, pR);
          cfls = vlasov_hyper_fast_vlasov_ho_surfx_2x3v_tensor_p1(xcc, up.grid.dx, fl, fr, out);
        } else if constexpr (DIR == 1) {
          const double *fl = (const double *)gkyl_array_cfetch(v->conf_flux_surf, pC);
          const double *fr = (const double *)gkyl_array_cfetch(v->conf_flux_surf, pR);
          cfls = vlasov_hyper_fast_vlasov_ho_surfy_2x3v_tensor_p1(xcc, up.grid.dx, fl, fr, out);
        } else if constexpr (DIR == 2) {
          const double *fl = (const double *)gkyl_array_cfetch(v->vel_flux_surf, pC);
          const double *fr = (const double *)gkyl_array_cfetch(v->vel_flux_surf, pR);
          cfls = vlasov_hyper_fast_vlasov_ho_surfvx_2x3v_tensor_p1(xcc, up.grid.dx, fl, fr, out);
        } else if constexpr (DIR == 3) {
          const double *fl = (const double *)gkyl_array_cfetch(v->vel_flux_surf, pC);
          const double *fr = (const double *)gkyl_array_cfetch(v->vel_flux_surf, pR);
          cfls = vlasov_hyper_fast_vlasov_ho_surfvy_2x3v_tensor_p1(xcc, up.grid.dx, fl, fr, out);
        } else {
          const double *fl = (const double *)gkyl_array_cfetch(v->vel_flux_surf, pC);
          const double *fr = (const double *)gkyl_array_cfetch(v->vel_flux_surf, pR);
          cfls = vlasov_hyper_fast_vlasov_ho_surfvz_2x3v_tensor_p1(xcc, up.grid.dx, fl, fr, out);
        }
      }
    }
    double *cfl = (double *)gkyl_array_fetch(cflrate, linc);
    cfl[0] += cfls;
  }
}

// ---------------------------------------------------------------------------
// 1x3v serendipity p=2 DEFAULT streaming + velocity-flux surface kernels
// ---------------------------------------------------------------------------
__global__ static void
vlasov_hyper_fast_vol_1x3v_p2_ker(
  struct gkyl_hyper_dg up, const struct dg_vlasov *v, struct gkyl_range update_range,
  const struct gkyl_array *GKYL_RESTRICT fIn, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
)
{
  int idxc[4];
  double xcc[4];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < update_range.volume; linc1 += (unsigned long)blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&update_range, linc1, idxc);
    gkyl_rect_grid_cell_center(&up.grid, idxc, xcc);
    long linc = gkyl_range_idx(&update_range, idxc);
    const double *qIn = (const double *)gkyl_array_cfetch(fIn, linc);
    if (fabs(qIn[0]) >= v->skip_cell_thresh) {
      int idx_vel[3] = {idxc[1], idxc[2], idxc[3]};
      long cidx = gkyl_range_idx(&v->conf_range, idxc);
      long vidx = gkyl_range_idx(&v->vel_range, idx_vel);
      long hidx = gkyl_range_idx(&v->hamil_range, idx_vel);
      const double *f_no_J =
        v->f_no_J ?
          (const double *)gkyl_array_cfetch(v->f_no_J, gkyl_range_idx(&v->phase_range, idxc)) :
          qIn;
      vlasov_hyper_fast_vlasov_hamil_vel_sparse_vol_1x3v_ser_p2(
        xcc, up.grid.dx, v->vmap ? (const double *)gkyl_array_cfetch(v->vmap, vidx) : 0,
        v->jacob_pos ? (const double *)gkyl_array_cfetch(v->jacob_pos, cidx) : 0,
        v->jacob_vel ? (const double *)gkyl_array_cfetch(v->jacob_vel, vidx) : 0,
        v->poisson_tensor_conf ? (const double *)gkyl_array_cfetch(v->poisson_tensor_conf, cidx) :
                                 0,
        (const double *)gkyl_array_cfetch(v->hamil, hidx), qIn, f_no_J,
        (double *)gkyl_array_fetch(rhs, linc)
      );
    }
    double *cfl = (double *)gkyl_array_fetch(cflrate, linc);
    cfl[0] += 0.0;
  }
}

template <int DIR>
__global__ static void
vlasov_hyper_fast_dir_1x3v_p2_ker(
  struct gkyl_hyper_dg up, const struct dg_vlasov *v, struct gkyl_range update_range,
  const struct gkyl_array *GKYL_RESTRICT fIn, struct gkyl_array *GKYL_RESTRICT cflrate,
  struct gkyl_array *GKYL_RESTRICT rhs
)
{
  constexpr int PDIM = 4;
  int idxc[4], idxl[4], idxr[4];
  double xcc[4];
  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < update_range.volume; linc1 += (unsigned long)blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&update_range, linc1, idxc);
    gkyl_rect_grid_cell_center(&up.grid, idxc, xcc);
    long linc = gkyl_range_idx(&update_range, idxc);
    const double *qInC = (const double *)gkyl_array_cfetch(fIn, linc);
    double *out = (double *)gkyl_array_fetch(rhs, linc);
    double cfls = 0.0;
#pragma unroll
    for (int k = 0; k < PDIM; ++k) {
      idxl[k] = idxc[k];
      idxr[k] = idxc[k];
    }
    const bool is_lo = up.zero_flux_flags[DIR] && idxc[DIR] == update_range.lower[DIR];
    const bool is_up = up.zero_flux_flags[DIR + PDIM] && idxc[DIR] == update_range.upper[DIR];
    if (is_lo && is_up) {
      // Singleton dimension with zero-flux on both faces: no active face in DIR.
      continue;
    } else if (is_lo || is_up) {
      int edge = is_lo ? -1 : 1;
      idxl[DIR] -= edge;
      long line = gkyl_range_idx(&update_range, idxl);
      const double *qInEdge = (const double *)gkyl_array_cfetch(fIn, line);
      if (!(fabs(qInEdge[0]) < v->skip_cell_thresh && fabs(qInC[0]) < v->skip_cell_thresh)) {
        if constexpr (DIR == 0) {
          int idx_vel[3] = {idxc[1], idxc[2], idxc[3]};
          long cidx = gkyl_range_idx(&v->conf_range, idxc);
          long cidx_edge = gkyl_range_idx(&v->conf_range, idxl);
          long vidx = gkyl_range_idx(&v->vel_range, idx_vel);
          long hidx = gkyl_range_idx(&v->hamil_range, idx_vel);
          cfls = vlasov_hyper_fast_vlasov_hamil_vel_sparse_boundary_surfx_1x3v_ser_p2(
            xcc, up.grid.dx,
            v->jacob_pos ? (const double *)gkyl_array_cfetch(v->jacob_pos, cidx_edge) : 0,
            v->jacob_pos ? (const double *)gkyl_array_cfetch(v->jacob_pos, cidx) : 0,
            v->jacob_vel ? (const double *)gkyl_array_cfetch(v->jacob_vel, vidx) : 0,
            v->poisson_tensor_conf ?
              (const double *)gkyl_array_cfetch(v->poisson_tensor_conf, cidx) :
              0,
            (const double *)gkyl_array_cfetch(v->hamil, hidx), edge, qInEdge, qInC, out
          );
        } else {
          const int *idx_flux = (edge == -1) ? idxl : idxc;
          long pflux = gkyl_range_idx(&v->phase_range, idx_flux);
          const double *f = (const double *)gkyl_array_cfetch(v->vel_flux_surf, pflux);
          if constexpr (DIR == 1) {
            cfls = vlasov_hyper_fast_vlasov_boundary_ho_surfvx_1x3v_ser_p2(
              xcc, up.grid.dx, edge, f, out
            );
          } else if constexpr (DIR == 2) {
            cfls = vlasov_hyper_fast_vlasov_boundary_ho_surfvy_1x3v_ser_p2(
              xcc, up.grid.dx, edge, f, out
            );
          } else {
            cfls = vlasov_hyper_fast_vlasov_boundary_ho_surfvz_1x3v_ser_p2(
              xcc, up.grid.dx, edge, f, out
            );
          }
        }
      }
    } else {
      idxl[DIR] -= 1;
      idxr[DIR] += 1;
      long linl = gkyl_range_idx(&update_range, idxl);
      long linr = gkyl_range_idx(&update_range, idxr);
      const double *qInL = (const double *)gkyl_array_cfetch(fIn, linl);
      const double *qInR = (const double *)gkyl_array_cfetch(fIn, linr);
      if (!(fabs(qInL[0]) < v->skip_cell_thresh && fabs(qInC[0]) < v->skip_cell_thresh &&
            fabs(qInR[0]) < v->skip_cell_thresh)) {
        if constexpr (DIR == 0) {
          int idx_vel[3] = {idxc[1], idxc[2], idxc[3]};
          long cidx = gkyl_range_idx(&v->conf_range, idxc);
          long cidxL = gkyl_range_idx(&v->conf_range, idxl);
          long cidxR = gkyl_range_idx(&v->conf_range, idxr);
          long vidx = gkyl_range_idx(&v->vel_range, idx_vel);
          long hidx = gkyl_range_idx(&v->hamil_range, idx_vel);
          cfls = vlasov_hyper_fast_vlasov_hamil_vel_sparse_surfx_1x3v_ser_p2(
            xcc, up.grid.dx,
            v->jacob_pos ? (const double *)gkyl_array_cfetch(v->jacob_pos, cidxL) : 0,
            v->jacob_pos ? (const double *)gkyl_array_cfetch(v->jacob_pos, cidx) : 0,
            v->jacob_pos ? (const double *)gkyl_array_cfetch(v->jacob_pos, cidxR) : 0,
            v->jacob_vel ? (const double *)gkyl_array_cfetch(v->jacob_vel, vidx) : 0,
            v->poisson_tensor_conf ?
              (const double *)gkyl_array_cfetch(v->poisson_tensor_conf, cidx) :
              0,
            (const double *)gkyl_array_cfetch(v->hamil, hidx), qInL, qInC, qInR, out
          );
        } else {
          long pC = gkyl_range_idx(&v->phase_range, idxc);
          long pR = gkyl_range_idx(&v->phase_range, idxr);
          const double *fl = (const double *)gkyl_array_cfetch(v->vel_flux_surf, pC);
          const double *fr = (const double *)gkyl_array_cfetch(v->vel_flux_surf, pR);
          if constexpr (DIR == 1) {
            cfls = vlasov_hyper_fast_vlasov_ho_surfvx_1x3v_ser_p2(xcc, up.grid.dx, fl, fr, out);
          } else if constexpr (DIR == 2) {
            cfls = vlasov_hyper_fast_vlasov_ho_surfvy_1x3v_ser_p2(xcc, up.grid.dx, fl, fr, out);
          } else {
            cfls = vlasov_hyper_fast_vlasov_ho_surfvz_1x3v_ser_p2(xcc, up.grid.dx, fl, fr, out);
          }
        }
      }
    }
    double *cfl = (double *)gkyl_array_fetch(cflrate, linc);
    cfl[0] += cfls;
  }
}

} // namespace

extern "C" bool
gkyl_dg_vlasov_is_fast_hyper_cu(const struct gkyl_hyper_dg *up)
{
  return vlasov_hyper_fast_classify(up) != VLASOV_HYPER_FAST_NONE;
}

extern "C" bool
gkyl_dg_vlasov_try_fast_hyper_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  vlasov_hyper_fast_kind kind = vlasov_hyper_fast_classify(up);
  if (kind == VLASOV_HYPER_FAST_NONE) {
    return false;
  }
  if (update_range->volume <= 0) {
    return true;
  }
  const struct dg_vlasov *vd = container_of(up->equation->on_dev, struct dg_vlasov, eqn);
  long nblk = (update_range->volume + VLASOV_HYPER_FAST_THREADS - 1) / VLASOV_HYPER_FAST_THREADS;
  int nblocks = nblk > 65535 ? 65535 : (int)nblk;

  if (kind == VLASOV_HYPER_FAST_2X3V_TRIAD_TENSOR_P1) {
    if (up->update_vol_term) {
      vlasov_hyper_fast_vol_2x3v_ker<<<
        nblocks, VLASOV_HYPER_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
        *up, vd, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
      );
    }
    for (int d = 0; d < up->num_up_dirs; ++d) {
      switch (up->update_dirs[d]) {
        case 0:
          vlasov_hyper_fast_dir_2x3v_ker<0>
            <<<nblocks, VLASOV_HYPER_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
              *up, vd, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
            );
          break;
        case 1:
          vlasov_hyper_fast_dir_2x3v_ker<1>
            <<<nblocks, VLASOV_HYPER_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
              *up, vd, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
            );
          break;
        case 2:
          vlasov_hyper_fast_dir_2x3v_ker<2>
            <<<nblocks, VLASOV_HYPER_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
              *up, vd, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
            );
          break;
        case 3:
          vlasov_hyper_fast_dir_2x3v_ker<3>
            <<<nblocks, VLASOV_HYPER_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
              *up, vd, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
            );
          break;
        default:
          vlasov_hyper_fast_dir_2x3v_ker<4>
            <<<nblocks, VLASOV_HYPER_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
              *up, vd, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
            );
          break;
      }
    }
    return true;
  }

  // VLASOV_HYPER_FAST_1X3V_DEFAULT_SER_P2
  if (up->update_vol_term) {
    vlasov_hyper_fast_vol_1x3v_p2_ker<<<
      nblocks, VLASOV_HYPER_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
      *up, vd, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
    );
  }
  for (int d = 0; d < up->num_up_dirs; ++d) {
    switch (up->update_dirs[d]) {
      case 0:
        vlasov_hyper_fast_dir_1x3v_p2_ker<0>
          <<<nblocks, VLASOV_HYPER_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
            *up, vd, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
          );
        break;
      case 1:
        vlasov_hyper_fast_dir_1x3v_p2_ker<1>
          <<<nblocks, VLASOV_HYPER_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
            *up, vd, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
          );
        break;
      case 2:
        vlasov_hyper_fast_dir_1x3v_p2_ker<2>
          <<<nblocks, VLASOV_HYPER_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
            *up, vd, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
          );
        break;
      default:
        vlasov_hyper_fast_dir_1x3v_p2_ker<3>
          <<<nblocks, VLASOV_HYPER_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
            *up, vd, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
          );
        break;
    }
  }
  return true;
}
