/* -*- c++ -*- */

// Self-contained non-RDC CUDA fast paths for the GR-Maxwell field and geometry updaters: local
// Lorentz-force fields, current deposition, geometric source, configuration-space flux surface
// terms, and the configuration-space Jacobian divide/rescale.
//
// The generic implementations reach the generated kernels through device function pointers
// (up->lorentz_conf, up->current_deposition, up->geom_source, up->conf_flux_surf with
// up->lax_flux/up->dg_gr_maxwell_alpha_quad, and choose_*_Jc_kern). nvcc reserves a stack frame
// for every kernel reachable through those pointers, which produced large per-thread local stack frames across GR Maxwell kernels.
//
// This translation unit is compiled with -rdc=false (NVCC_NORDC_FLAGS in vlasov/Makefile-vlasov).
// The canonical generated kernels are embedded below inside a private namespace, so every call is
// a direct, inlinable __device__ call: no relocatable device code, no device function pointers,
// and no local-memory index arrays. ptxas measures 0 B stack for every fast kernel except the two
// largest surface-flux kernels (3x serendipity p2: 3,936 B on sm_80 / 3,824 B on sm_120; 3x
// serendipity p1: 928 B / 800 B), all below the 4,096 B budget.
//
// Supported configurations (everything else keeps the generic device path):
//   lorentz_conf: serendipity p=1,2 for 1x1v, 1x2v, 1x3v, 2x2v, 2x3v and 3x3v p=1; tensor p=1
//                 (the tensor p1 kernels are byte-identical to the serendipity p1 kernels, only
//                 the symbol differs). 3x3v p2 stays on the generic path: its canonical kernel
//                 alone needs a ~4.5 KiB frame on sm_80, so no wrapper can meet the 4,096 B
//                 budget.
//   current_deposition: serendipity p=1,2 for 1x1v, 1x2v, 1x3v, 2x2v, 2x3v, 3x3v; tensor p=1.
//   geom_source / conf_flux_surf / divide_Jc / rescale_Jc: serendipity p=1,2 for 1x, 2x, 3x;
//                                      tensor p=1 (same equivalence as above).
//
// Cell indexing: the super-range cell offset (with ghost cells) and the per-dimension cell index
// are decoded from the sub-range linear index with compile-time-unrolled loops, exactly matching
// gkyl_sub_range_inv_idx + gkyl_range_idx of the generic kernels, so ghost-cell indexing agrees
// cell by cell with the CPU path.

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_dg_gr_maxwell_conf_flux_surf.h>
#include <gkyl_dg_gr_maxwell_current_deposition.h>
#include <gkyl_dg_gr_maxwell_divide_Jc.h>
#include <gkyl_dg_gr_maxwell_geom_source.h>
#include <gkyl_dg_gr_maxwell_lorentz_conf.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

// Keep the host-side kernel-selection tables out of this -rdc=false TU: their device copies are
// initialized function-pointer arrays, which relocatable device code requires and which are
// unused here (every call below goes straight to the canonical kernel).
#define GKYL_DG_GR_MAXWELL_LORENTZ_CONF_NO_KERN_TABLES
#define GKYL_DG_GR_MAXWELL_CURRENT_DEPOSITION_NO_KERN_TABLES
#define GKYL_DG_GR_MAXWELL_GEOM_SOURCE_NO_KERN_TABLES
#define GKYL_DG_GR_MAXWELL_CONF_FLUX_SURF_NO_KERN_TABLES
#define GKYL_DG_GR_MAXWELL_DIVIDE_JC_NO_KERN_TABLES

#include <gkyl_dg_gr_maxwell_conf_flux_surf_priv.h>
#include <gkyl_dg_gr_maxwell_current_deposition_priv.h>
#include <gkyl_dg_gr_maxwell_divide_Jc_priv.h>
#include <gkyl_dg_gr_maxwell_geom_source_priv.h>
#include <gkyl_dg_gr_maxwell_lorentz_conf_priv.h>
}

namespace gr_maxwell_fast
{

// The generated kernels include only gkyl_dg_gr_maxwell_kernels.h (which has an include guard and
// is already visible at global scope), so every canonical kernel can live in this one namespace
// without helper-header collisions. The function names are unique per configuration.
#undef GKYL_CU_DH
#define GKYL_CU_DH static __device__ __forceinline__

// Configuration-space Jacobian divide/rescale.
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_divide_Jc_1x_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_divide_Jc_1x_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_divide_Jc_2x_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_divide_Jc_2x_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_divide_Jc_3x_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_divide_Jc_3x_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_rescale_Jc_1x_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_rescale_Jc_1x_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_rescale_Jc_2x_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_rescale_Jc_2x_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_rescale_Jc_3x_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_rescale_Jc_3x_ser_p2.c"

// Geometric source.
#include "../ker/dg_gr_maxwell/gr_maxwell_geom_source_1x_ser_p1.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_geom_source_1x_ser_p2.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_geom_source_2x_ser_p1.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_geom_source_2x_ser_p2.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_geom_source_3x_ser_p1.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_geom_source_3x_ser_p2.c"

// Maximum eigenvalue at quadrature points.
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_alpha_quad_x_1x_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_alpha_quad_x_1x_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_alpha_quad_x_2x_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_alpha_quad_x_2x_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_alpha_quad_x_3x_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_alpha_quad_x_3x_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_alpha_quad_y_2x_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_alpha_quad_y_2x_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_alpha_quad_y_3x_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_alpha_quad_y_3x_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_alpha_quad_z_3x_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_alpha_quad_z_3x_ser_p2.c"

// Nodal Lax-Friedrichs flux.
#include "../ker/dg_gr_maxwell/lax_flux_x_1x_ser_p1.c"
#include "../ker/dg_gr_maxwell/lax_flux_x_1x_ser_p2.c"
#include "../ker/dg_gr_maxwell/lax_flux_x_2x_ser_p1.c"
#include "../ker/dg_gr_maxwell/lax_flux_x_2x_ser_p2.c"
#include "../ker/dg_gr_maxwell/lax_flux_x_3x_ser_p1.c"
#include "../ker/dg_gr_maxwell/lax_flux_x_3x_ser_p2.c"
#include "../ker/dg_gr_maxwell/lax_flux_y_2x_ser_p1.c"
#include "../ker/dg_gr_maxwell/lax_flux_y_2x_ser_p2.c"
#include "../ker/dg_gr_maxwell/lax_flux_y_3x_ser_p1.c"
#include "../ker/dg_gr_maxwell/lax_flux_y_3x_ser_p2.c"
#include "../ker/dg_gr_maxwell/lax_flux_z_3x_ser_p1.c"
#include "../ker/dg_gr_maxwell/lax_flux_z_3x_ser_p2.c"

// Local Lorentz-force fields.
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_lorentz_conf_1x_1v_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_lorentz_conf_1x_1v_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_lorentz_conf_1x_2v_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_lorentz_conf_1x_2v_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_lorentz_conf_1x_3v_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_lorentz_conf_1x_3v_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_lorentz_conf_2x_2v_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_lorentz_conf_2x_2v_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_lorentz_conf_2x_3v_ser_p1.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_lorentz_conf_2x_3v_ser_p2.c"
#include "../ker/dg_gr_maxwell/dg_gr_maxwell_lorentz_conf_3x_3v_ser_p1.c"

// Current deposition.
#include "../ker/dg_gr_maxwell/gr_maxwell_current_dep_1x_1v_ser_p1.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_current_dep_1x_1v_ser_p2.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_current_dep_1x_2v_ser_p1.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_current_dep_1x_2v_ser_p2.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_current_dep_1x_3v_ser_p1.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_current_dep_1x_3v_ser_p2.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_current_dep_2x_2v_ser_p1.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_current_dep_2x_2v_ser_p2.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_current_dep_2x_3v_ser_p1.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_current_dep_2x_3v_ser_p2.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_current_dep_3x_3v_ser_p1.c"
#include "../ker/dg_gr_maxwell/gr_maxwell_current_dep_3x_3v_ser_p2.c"

#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__

} // namespace gr_maxwell_fast

namespace
{

// Decode the linear sub-range index of a configuration cell. NDIM is a compile-time constant, so
// the loop unrolls into scalar arithmetic: no index array and no local memory. The returned
// super-range offset is exactly gkyl_range_idx(conf_range, idx) with idx from
// gkyl_sub_range_inv_idx(conf_range, linc).
template <int NDIM>
__device__ __forceinline__ long
gr_fast_decode(const struct gkyl_range &conf_range, unsigned long linc, long *idxs)
{
  long n = (long)linc;
  long loc = conf_range.ac[0];
#pragma unroll
  for (int i = 0; i < NDIM; ++i) {
    const long quot = n / conf_range.iac[i + 1];
    n -= quot * conf_range.iac[i + 1];
    idxs[i] = quot + conf_range.lower[i];
    loc += idxs[i] * conf_range.ac[i + 1];
  }
  return loc;
}

// Super-range cell offset of linc when the per-dimension index vector is not needed.
template <int NDIM>
__device__ __forceinline__ long
gr_fast_cell_loc(const struct gkyl_range &conf_range, unsigned long linc)
{
  long n = (long)linc;
  long loc = conf_range.ac[0];
#pragma unroll
  for (int i = 0; i < NDIM; ++i) {
    const long quot = n / conf_range.iac[i + 1];
    n -= quot * conf_range.iac[i + 1];
    loc += (quot + conf_range.lower[i]) * conf_range.ac[i + 1];
  }
  return loc;
}

// Value of idxs[dir] without a dynamic index into the register-resident index vector.
template <int NDIM>
__device__ __forceinline__ long
gr_fast_idx_at(const long *idxs, int dir)
{
  long val = 0;
#pragma unroll
  for (int i = 0; i < NDIM; ++i) {
    if (i == dir) {
      val = idxs[i];
    }
  }
  return val;
}

// Linear index of the cell idxs + e_dir in RNG (the extended range for the right ghost cell).
template <int NDIM>
__device__ __forceinline__ long
gr_fast_shifted_loc(const struct gkyl_range &rng, const long *idxs, int dir)
{
  long loc = rng.ac[0];
#pragma unroll
  for (int i = 0; i < NDIM; ++i) {
    loc += (idxs[i] + (i == dir ? 1L : 0L)) * rng.ac[i + 1];
  }
  return loc;
}

// Cell-center coordinate (`w` passed to the generated kernels) without a dynamic index.
template <int NDIM>
__device__ __forceinline__ void
gr_fast_cell_center(const struct gkyl_rect_grid &grid, const long *idxs, int dir, double *xc)
{
#pragma unroll
  for (int i = 0; i < NDIM; ++i) {
    const long ci = idxs[i] + (i == dir ? 1L : 0L);
    xc[i] = grid.lower[i] + ((double)ci - 0.5) * grid.dx[i];
  }
}

// Surface-node geometry for one direction and cell.
struct gr_fast_surf_geom {
  const double *lapse;
  const double *shift;
  const double *h_ij;
  const double *h_ij_inv;
  const double *det_h;
};

__device__ __forceinline__ gr_fast_surf_geom
gr_fast_surf_geom_at(
  const struct gkyl_surf_and_vol_node_arrays *lapse,
  const struct gkyl_surf_and_vol_node_arrays *shift,
  const struct gkyl_surf_and_vol_node_arrays *h_ij,
  const struct gkyl_surf_and_vol_node_arrays *h_ij_inv,
  const struct gkyl_surf_and_vol_node_arrays *det_h, int dir, long cid
)
{
  struct gr_fast_surf_geom geom;
  if (dir == 0) {
    geom.lapse = (const double *)gkyl_array_cfetch(lapse->nodal_arr_surf_x, cid);
    geom.shift = (const double *)gkyl_array_cfetch(shift->nodal_arr_surf_x, cid);
    geom.h_ij = (const double *)gkyl_array_cfetch(h_ij->nodal_arr_surf_x, cid);
    geom.h_ij_inv = (const double *)gkyl_array_cfetch(h_ij_inv->nodal_arr_surf_x, cid);
    geom.det_h = (const double *)gkyl_array_cfetch(det_h->nodal_arr_surf_x, cid);
  } else if (dir == 1) {
    geom.lapse = (const double *)gkyl_array_cfetch(lapse->nodal_arr_surf_y, cid);
    geom.shift = (const double *)gkyl_array_cfetch(shift->nodal_arr_surf_y, cid);
    geom.h_ij = (const double *)gkyl_array_cfetch(h_ij->nodal_arr_surf_y, cid);
    geom.h_ij_inv = (const double *)gkyl_array_cfetch(h_ij_inv->nodal_arr_surf_y, cid);
    geom.det_h = (const double *)gkyl_array_cfetch(det_h->nodal_arr_surf_y, cid);
  } else {
    geom.lapse = (const double *)gkyl_array_cfetch(lapse->nodal_arr_surf_z, cid);
    geom.shift = (const double *)gkyl_array_cfetch(shift->nodal_arr_surf_z, cid);
    geom.h_ij = (const double *)gkyl_array_cfetch(h_ij->nodal_arr_surf_z, cid);
    geom.h_ij_inv = (const double *)gkyl_array_cfetch(h_ij_inv->nodal_arr_surf_z, cid);
    geom.det_h = (const double *)gkyl_array_cfetch(det_h->nodal_arr_surf_z, cid);
  }
  return geom;
}

// Configuration-space flux at one cell face, inlined from the canonical alpha-quad + Lax-flux
// kernels. NQ is the number of quadrature nodes on the face and NF = 8*NQ the flux length.
#define GR_FLUX_1D(TAG, AQ, LF)                                                                    \
  __device__ __forceinline__ double gr_maxwell_fast_flux_##TAG(                                    \
    const gkyl_dg_gr_maxwell_inp *meq, int dir, const double *w, const double *dxv, int geom_edge, \
    const double *jacob_pos_l, const double *jacob_pos_r, const double *lapse,                     \
    const double *shift, const double *h_ij, const double *h_ij_inv, const double *det_h,          \
    const double *field_con_l, const double *field_con_r, const double *field_no_J_con_l,          \
    const double *field_no_J_con_r, double *GKYL_RESTRICT conf_flux_surf                           \
  )                                                                                                \
  {                                                                                                \
    (void)dir;                                                                                     \
    double alpha_quad[1] = {0.0};                                                                  \
    double flux_l[8] = {0.0};                                                                      \
    double flux_r[8] = {0.0};                                                                      \
    gr_maxwell_fast::AQ(                                                                           \
      meq, w, dxv, geom_edge, jacob_pos_l, jacob_pos_r, lapse, shift, h_ij, h_ij_inv, det_h,       \
      field_con_l, field_con_r, field_no_J_con_l, field_no_J_con_r, flux_l, flux_r, alpha_quad     \
    );                                                                                             \
    return gr_maxwell_fast::LF(                                                                    \
      dxv, geom_edge, jacob_pos_l, jacob_pos_r, det_h, flux_l, flux_r, alpha_quad, field_con_l,    \
      field_con_r, field_no_J_con_l, field_no_J_con_r, conf_flux_surf                              \
    );                                                                                             \
  }

#define GR_FLUX_2D(TAG, NQ, NF, AQX, AQY, LFX, LFY)                                                \
  __device__ __forceinline__ double gr_maxwell_fast_flux_##TAG(                                    \
    const gkyl_dg_gr_maxwell_inp *meq, int dir, const double *w, const double *dxv, int geom_edge, \
    const double *jacob_pos_l, const double *jacob_pos_r, const double *lapse,                     \
    const double *shift, const double *h_ij, const double *h_ij_inv, const double *det_h,          \
    const double *field_con_l, const double *field_con_r, const double *field_no_J_con_l,          \
    const double *field_no_J_con_r, double *GKYL_RESTRICT conf_flux_surf                           \
  )                                                                                                \
  {                                                                                                \
    double alpha_quad[NQ] = {0.0};                                                                 \
    double flux_l[NF] = {0.0};                                                                     \
    double flux_r[NF] = {0.0};                                                                     \
    if (dir == 0) {                                                                                \
      gr_maxwell_fast::AQX(                                                                        \
        meq, w, dxv, geom_edge, jacob_pos_l, jacob_pos_r, lapse, shift, h_ij, h_ij_inv, det_h,     \
        field_con_l, field_con_r, field_no_J_con_l, field_no_J_con_r, flux_l, flux_r, alpha_quad   \
      );                                                                                           \
      return gr_maxwell_fast::LFX(                                                                 \
        dxv, geom_edge, jacob_pos_l, jacob_pos_r, det_h, flux_l, flux_r, alpha_quad, field_con_l,  \
        field_con_r, field_no_J_con_l, field_no_J_con_r, conf_flux_surf                            \
      );                                                                                           \
    } else {                                                                                       \
      gr_maxwell_fast::AQY(                                                                        \
        meq, w, dxv, geom_edge, jacob_pos_l, jacob_pos_r, lapse, shift, h_ij, h_ij_inv, det_h,     \
        field_con_l, field_con_r, field_no_J_con_l, field_no_J_con_r, flux_l, flux_r, alpha_quad   \
      );                                                                                           \
      return gr_maxwell_fast::LFY(                                                                 \
        dxv, geom_edge, jacob_pos_l, jacob_pos_r, det_h, flux_l, flux_r, alpha_quad, field_con_l,  \
        field_con_r, field_no_J_con_l, field_no_J_con_r, conf_flux_surf                            \
      );                                                                                           \
    }                                                                                              \
  }

#define GR_FLUX_3D(TAG, NQ, NF, AQX, AQY, AQZ, LFX, LFY, LFZ)                                      \
  __device__ __forceinline__ double gr_maxwell_fast_flux_##TAG(                                    \
    const gkyl_dg_gr_maxwell_inp *meq, int dir, const double *w, const double *dxv, int geom_edge, \
    const double *jacob_pos_l, const double *jacob_pos_r, const double *lapse,                     \
    const double *shift, const double *h_ij, const double *h_ij_inv, const double *det_h,          \
    const double *field_con_l, const double *field_con_r, const double *field_no_J_con_l,          \
    const double *field_no_J_con_r, double *GKYL_RESTRICT conf_flux_surf                           \
  )                                                                                                \
  {                                                                                                \
    double alpha_quad[NQ] = {0.0};                                                                 \
    double flux_l[NF] = {0.0};                                                                     \
    double flux_r[NF] = {0.0};                                                                     \
    if (dir == 0) {                                                                                \
      gr_maxwell_fast::AQX(                                                                        \
        meq, w, dxv, geom_edge, jacob_pos_l, jacob_pos_r, lapse, shift, h_ij, h_ij_inv, det_h,     \
        field_con_l, field_con_r, field_no_J_con_l, field_no_J_con_r, flux_l, flux_r, alpha_quad   \
      );                                                                                           \
      return gr_maxwell_fast::LFX(                                                                 \
        dxv, geom_edge, jacob_pos_l, jacob_pos_r, det_h, flux_l, flux_r, alpha_quad, field_con_l,  \
        field_con_r, field_no_J_con_l, field_no_J_con_r, conf_flux_surf                            \
      );                                                                                           \
    } else if (dir == 1) {                                                                         \
      gr_maxwell_fast::AQY(                                                                        \
        meq, w, dxv, geom_edge, jacob_pos_l, jacob_pos_r, lapse, shift, h_ij, h_ij_inv, det_h,     \
        field_con_l, field_con_r, field_no_J_con_l, field_no_J_con_r, flux_l, flux_r, alpha_quad   \
      );                                                                                           \
      return gr_maxwell_fast::LFY(                                                                 \
        dxv, geom_edge, jacob_pos_l, jacob_pos_r, det_h, flux_l, flux_r, alpha_quad, field_con_l,  \
        field_con_r, field_no_J_con_l, field_no_J_con_r, conf_flux_surf                            \
      );                                                                                           \
    } else {                                                                                       \
      gr_maxwell_fast::AQZ(                                                                        \
        meq, w, dxv, geom_edge, jacob_pos_l, jacob_pos_r, lapse, shift, h_ij, h_ij_inv, det_h,     \
        field_con_l, field_con_r, field_no_J_con_l, field_no_J_con_r, flux_l, flux_r, alpha_quad   \
      );                                                                                           \
      return gr_maxwell_fast::LFZ(                                                                 \
        dxv, geom_edge, jacob_pos_l, jacob_pos_r, det_h, flux_l, flux_r, alpha_quad, field_con_l,  \
        field_con_r, field_no_J_con_l, field_no_J_con_r, conf_flux_surf                            \
      );                                                                                           \
    }                                                                                              \
  }

GR_FLUX_1D(1x_ser_p1, dg_gr_maxwell_alpha_quad_x_1x_ser_p1, lax_flux_x_1x_ser_p1)
GR_FLUX_1D(1x_ser_p2, dg_gr_maxwell_alpha_quad_x_1x_ser_p2, lax_flux_x_1x_ser_p2)
GR_FLUX_2D(
  2x_ser_p1, 2, 16, dg_gr_maxwell_alpha_quad_x_2x_ser_p1, dg_gr_maxwell_alpha_quad_y_2x_ser_p1,
  lax_flux_x_2x_ser_p1, lax_flux_y_2x_ser_p1
)
GR_FLUX_2D(
  2x_ser_p2, 3, 24, dg_gr_maxwell_alpha_quad_x_2x_ser_p2, dg_gr_maxwell_alpha_quad_y_2x_ser_p2,
  lax_flux_x_2x_ser_p2, lax_flux_y_2x_ser_p2
)
GR_FLUX_3D(
  3x_ser_p1, 4, 32, dg_gr_maxwell_alpha_quad_x_3x_ser_p1, dg_gr_maxwell_alpha_quad_y_3x_ser_p1,
  dg_gr_maxwell_alpha_quad_z_3x_ser_p1, lax_flux_x_3x_ser_p1, lax_flux_y_3x_ser_p1,
  lax_flux_z_3x_ser_p1
)
GR_FLUX_3D(
  3x_ser_p2, 9, 72, dg_gr_maxwell_alpha_quad_x_3x_ser_p2, dg_gr_maxwell_alpha_quad_y_3x_ser_p2,
  dg_gr_maxwell_alpha_quad_z_3x_ser_p2, lax_flux_x_3x_ser_p2, lax_flux_y_3x_ser_p2,
  lax_flux_z_3x_ser_p2
)

#undef GR_FLUX_1D
#undef GR_FLUX_2D
#undef GR_FLUX_3D

int
gr_fast_nthreads(const struct gkyl_range *range)
{
  return (range->nthreads > 0 && range->nthreads <= 1024) ? range->nthreads :
                                                            GKYL_DEFAULT_NUM_THREADS;
}

// Fast-path configurations. GR_CV_* cover (cdim, vdim) configurations; GR_CONF_* cover the
// configuration-space-only updaters. GR_NONE means the generic device path is used.
enum gr_cv_sel {
  GR_CV_NONE = 0,
  GR_CV_1X1V_P1,
  GR_CV_1X1V_P2,
  GR_CV_1X2V_P1,
  GR_CV_1X2V_P2,
  GR_CV_1X3V_P1,
  GR_CV_1X3V_P2,
  GR_CV_2X2V_P1,
  GR_CV_2X2V_P2,
  GR_CV_2X3V_P1,
  GR_CV_2X3V_P2,
  GR_CV_3X3V_P1,
  GR_CV_3X3V_P2
};

enum gr_conf_sel {
  GR_CONF_NONE = 0,
  GR_CONF_1X_P1,
  GR_CONF_1X_P2,
  GR_CONF_2X_P1,
  GR_CONF_2X_P2,
  GR_CONF_3X_P1,
  GR_CONF_3X_P2
};

// Tensor p=2 is not covered by this TU; tensor p=1 shares the serendipity p=1 kernels.
bool
gr_order_supported(enum gkyl_basis_type b_type, int poly_order)
{
  if (b_type == GKYL_BASIS_MODAL_SERENDIPITY) {
    return poly_order == 1 || poly_order == 2;
  }
  if (b_type == GKYL_BASIS_MODAL_TENSOR) {
    return poly_order == 1;
  }
  return false;
}

bool
gr_cv_shape_supported(int cdim, int vdim)
{
  return (cdim == 1 && vdim >= 1 && vdim <= 3) || (cdim == 2 && vdim >= 2 && vdim <= 3) ||
         (cdim == 3 && vdim == 3);
}

enum gr_cv_sel
gr_cv_select(enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order)
{
  if (!gr_order_supported(b_type, poly_order) || !gr_cv_shape_supported(cdim, vdim)) {
    return GR_CV_NONE;
  }
  const bool p1 = poly_order == 1;
  if (cdim == 1 && vdim == 1) {
    return p1 ? GR_CV_1X1V_P1 : GR_CV_1X1V_P2;
  }
  if (cdim == 1 && vdim == 2) {
    return p1 ? GR_CV_1X2V_P1 : GR_CV_1X2V_P2;
  }
  if (cdim == 1 && vdim == 3) {
    return p1 ? GR_CV_1X3V_P1 : GR_CV_1X3V_P2;
  }
  if (cdim == 2 && vdim == 2) {
    return p1 ? GR_CV_2X2V_P1 : GR_CV_2X2V_P2;
  }
  if (cdim == 2 && vdim == 3) {
    return p1 ? GR_CV_2X3V_P1 : GR_CV_2X3V_P2;
  }
  return p1 ? GR_CV_3X3V_P1 : GR_CV_3X3V_P2;
}

// The Lorentz-force updater excludes 3x3v p2: the canonical serendipity p2 3x3v kernel needs a
// ~4.5 KiB stack frame on sm_80 by itself, so the fast path cannot meet the 4096 B budget there.
enum gr_cv_sel
gr_lorentz_select(enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order)
{
  if (cdim == 3 && vdim == 3 && poly_order == 2) {
    return GR_CV_NONE;
  }
  return gr_cv_select(b_type, cdim, vdim, poly_order);
}

enum gr_conf_sel
gr_conf_select(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  if (!gr_order_supported(b_type, poly_order) || cdim < 1 || cdim > 3) {
    return GR_CONF_NONE;
  }
  const bool p1 = poly_order == 1;
  if (cdim == 1) {
    return p1 ? GR_CONF_1X_P1 : GR_CONF_1X_P2;
  }
  if (cdim == 2) {
    return p1 ? GR_CONF_2X_P1 : GR_CONF_2X_P2;
  }
  return p1 ? GR_CONF_3X_P1 : GR_CONF_3X_P2;
}

} // namespace

// Local Lorentz-force fields: qmem += q/m*(E_conf_for_force, B_conf_for_force).
#define GR_LORENTZ_KERNEL(TAG, CDIM, NB, CV)                                                   \
  __global__ void gr_maxwell_fast_lorentz_##TAG(                                               \
    struct gkyl_dg_gr_maxwell_lorentz_conf *up, const struct gkyl_range conf_range,            \
    const struct gkyl_array *jacob_pos, const struct gkyl_surf_and_vol_node_arrays *lapse,     \
    const struct gkyl_surf_and_vol_node_arrays *shift,                                         \
    const struct gkyl_surf_and_vol_node_arrays *h_ij,                                          \
    const struct gkyl_surf_and_vol_node_arrays *h_ij_inv,                                      \
    const struct gkyl_surf_and_vol_node_arrays *det_h,                                         \
    const struct gkyl_surf_and_vol_node_arrays *vierb_cov,                                     \
    const struct gkyl_surf_and_vol_node_arrays *vierb_con, const struct gkyl_array *field_con, \
    struct gkyl_array *qmem                                                                    \
  )                                                                                            \
  {                                                                                            \
    for (unsigned long linc1 =                                                                 \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x; \
         linc1 < (unsigned long)conf_range.volume;                                             \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                      \
      const long cidx = gr_fast_cell_loc<CDIM>(conf_range, linc1);                             \
      double E_conf_for_force[3 * NB] = {0.0};                                                 \
      double B_conf_for_force[3 * NB] = {0.0};                                                 \
      gr_maxwell_fast::CV(                                                                     \
        &up->gr_maxwell_data, up->conf_grid.dx,                                                \
        (const double *)gkyl_array_cfetch(jacob_pos, cidx),                                    \
        (const double *)gkyl_array_cfetch(lapse->nodal_arr_vol, cidx),                         \
        (const double *)gkyl_array_cfetch(shift->nodal_arr_vol, cidx),                         \
        (const double *)gkyl_array_cfetch(h_ij->nodal_arr_vol, cidx),                          \
        (const double *)gkyl_array_cfetch(h_ij_inv->nodal_arr_vol, cidx),                      \
        (const double *)gkyl_array_cfetch(det_h->nodal_arr_vol, cidx),                         \
        (const double *)gkyl_array_cfetch(field_con, cidx),                                    \
        (const double *)gkyl_array_cfetch(vierb_cov->nodal_arr_vol, cidx),                     \
        (const double *)gkyl_array_cfetch(vierb_con->nodal_arr_vol, cidx), E_conf_for_force,   \
        B_conf_for_force                                                                       \
      );                                                                                       \
      double *qmem_d = (double *)gkyl_array_fetch(qmem, cidx);                                 \
      const double qbym = up->qbym;                                                            \
      _Pragma("unroll") for (int k = 0; k < NB; ++k)                                           \
      {                                                                                        \
        qmem_d[0 * NB + k] += qbym * E_conf_for_force[0 * NB + k];                             \
        qmem_d[1 * NB + k] += qbym * E_conf_for_force[1 * NB + k];                             \
        qmem_d[2 * NB + k] += qbym * E_conf_for_force[2 * NB + k];                             \
        qmem_d[3 * NB + k] += qbym * B_conf_for_force[0 * NB + k];                             \
        qmem_d[4 * NB + k] += qbym * B_conf_for_force[1 * NB + k];                             \
        qmem_d[5 * NB + k] += qbym * B_conf_for_force[2 * NB + k];                             \
      }                                                                                        \
    }                                                                                          \
  }

GR_LORENTZ_KERNEL(1x1v_p1, 1, 2, dg_gr_maxwell_lorentz_conf_1x1v_ser_p1)
GR_LORENTZ_KERNEL(1x1v_p2, 1, 3, dg_gr_maxwell_lorentz_conf_1x1v_ser_p2)
GR_LORENTZ_KERNEL(1x2v_p1, 1, 2, dg_gr_maxwell_lorentz_conf_1x2v_ser_p1)
GR_LORENTZ_KERNEL(1x2v_p2, 1, 3, dg_gr_maxwell_lorentz_conf_1x2v_ser_p2)
GR_LORENTZ_KERNEL(1x3v_p1, 1, 2, dg_gr_maxwell_lorentz_conf_1x3v_ser_p1)
GR_LORENTZ_KERNEL(1x3v_p2, 1, 3, dg_gr_maxwell_lorentz_conf_1x3v_ser_p2)
GR_LORENTZ_KERNEL(2x2v_p1, 2, 4, dg_gr_maxwell_lorentz_conf_2x2v_ser_p1)
GR_LORENTZ_KERNEL(2x2v_p2, 2, 8, dg_gr_maxwell_lorentz_conf_2x2v_ser_p2)
GR_LORENTZ_KERNEL(2x3v_p1, 2, 4, dg_gr_maxwell_lorentz_conf_2x3v_ser_p1)
GR_LORENTZ_KERNEL(2x3v_p2, 2, 8, dg_gr_maxwell_lorentz_conf_2x3v_ser_p2)
GR_LORENTZ_KERNEL(3x3v_p1, 3, 8, dg_gr_maxwell_lorentz_conf_3x3v_ser_p1)

#undef GR_LORENTZ_KERNEL

// Current deposition: accumulate the GR-Maxwell current into rhs.
#define GR_CURRENT_DEP_KERNEL(TAG, CDIM, CV)                                                       \
  __global__ void gr_maxwell_fast_current_dep_##TAG(                                               \
    struct gkyl_dg_gr_maxwell_current_deposition *up, const struct gkyl_range conf_range,          \
    double q_over_eps0, const struct gkyl_surf_and_vol_node_arrays *lapse,                         \
    const struct gkyl_surf_and_vol_node_arrays *shift,                                             \
    const struct gkyl_surf_and_vol_node_arrays *vierb_con, const struct gkyl_array *m0,            \
    const struct gkyl_array *m1i, struct gkyl_array *rhs                                           \
  )                                                                                                \
  {                                                                                                \
    (void)up;                                                                                      \
    for (unsigned long linc1 =                                                                     \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;     \
         linc1 < (unsigned long)conf_range.volume;                                                 \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                          \
      const long cidx = gr_fast_cell_loc<CDIM>(conf_range, linc1);                                 \
      gr_maxwell_fast::CV(                                                                         \
        q_over_eps0, (const double *)gkyl_array_cfetch(lapse->nodal_arr_vol, cidx),                \
        (const double *)gkyl_array_cfetch(shift->nodal_arr_vol, cidx),                             \
        (const double *)gkyl_array_cfetch(vierb_con->nodal_arr_vol, cidx),                         \
        (const double *)gkyl_array_cfetch(m0, cidx), (const double *)gkyl_array_cfetch(m1i, cidx), \
        (double *)gkyl_array_fetch(rhs, cidx)                                                      \
      );                                                                                           \
    }                                                                                              \
  }

GR_CURRENT_DEP_KERNEL(1x1v_p1, 1, gr_maxwell_current_dep_1x_1v_ser_p1)
GR_CURRENT_DEP_KERNEL(1x1v_p2, 1, gr_maxwell_current_dep_1x_1v_ser_p2)
GR_CURRENT_DEP_KERNEL(1x2v_p1, 1, gr_maxwell_current_dep_1x_2v_ser_p1)
GR_CURRENT_DEP_KERNEL(1x2v_p2, 1, gr_maxwell_current_dep_1x_2v_ser_p2)
GR_CURRENT_DEP_KERNEL(1x3v_p1, 1, gr_maxwell_current_dep_1x_3v_ser_p1)
GR_CURRENT_DEP_KERNEL(1x3v_p2, 1, gr_maxwell_current_dep_1x_3v_ser_p2)
GR_CURRENT_DEP_KERNEL(2x2v_p1, 2, gr_maxwell_current_dep_2x_2v_ser_p1)
GR_CURRENT_DEP_KERNEL(2x2v_p2, 2, gr_maxwell_current_dep_2x_2v_ser_p2)
GR_CURRENT_DEP_KERNEL(2x3v_p1, 2, gr_maxwell_current_dep_2x_3v_ser_p1)
GR_CURRENT_DEP_KERNEL(2x3v_p2, 2, gr_maxwell_current_dep_2x_3v_ser_p2)
GR_CURRENT_DEP_KERNEL(3x3v_p1, 3, gr_maxwell_current_dep_3x_3v_ser_p1)
GR_CURRENT_DEP_KERNEL(3x3v_p2, 3, gr_maxwell_current_dep_3x_3v_ser_p2)

#undef GR_CURRENT_DEP_KERNEL

// Geometric source: rhs += geometric source contribution.
#define GR_GEOM_SOURCE_KERNEL(TAG, CDIM, CV)                                                      \
  __global__ void gr_maxwell_fast_geom_source_##TAG(                                              \
    struct gkyl_dg_gr_maxwell_geom_source *up, const struct gkyl_range conf_range,                \
    const struct gkyl_surf_and_vol_node_arrays *geom_factor_con,                                  \
    const struct gkyl_array *field_con, struct gkyl_array *rhs                                    \
  )                                                                                               \
  {                                                                                               \
    for (unsigned long linc1 =                                                                    \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;    \
         linc1 < (unsigned long)conf_range.volume;                                                \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                         \
      long idxs[CDIM];                                                                            \
      double xc[CDIM];                                                                            \
      const long cidx = gr_fast_decode<CDIM>(conf_range, linc1, idxs);                            \
      gr_fast_cell_center<CDIM>(up->conf_grid, idxs, -1, xc);                                     \
      gr_maxwell_fast::CV(                                                                        \
        &up->gr_maxwell_data, xc, up->conf_grid.dx,                                               \
        (const double *)gkyl_array_cfetch(geom_factor_con->nodal_arr_vol, cidx),                  \
        (const double *)gkyl_array_cfetch(field_con, cidx), (double *)gkyl_array_fetch(rhs, cidx) \
      );                                                                                          \
    }                                                                                             \
  }

GR_GEOM_SOURCE_KERNEL(1x_p1, 1, gr_maxwell_geom_source_1x_ser_p1)
GR_GEOM_SOURCE_KERNEL(1x_p2, 1, gr_maxwell_geom_source_1x_ser_p2)
GR_GEOM_SOURCE_KERNEL(2x_p1, 2, gr_maxwell_geom_source_2x_ser_p1)
GR_GEOM_SOURCE_KERNEL(2x_p2, 2, gr_maxwell_geom_source_2x_ser_p2)
GR_GEOM_SOURCE_KERNEL(3x_p1, 3, gr_maxwell_geom_source_3x_ser_p1)
GR_GEOM_SOURCE_KERNEL(3x_p2, 3, gr_maxwell_geom_source_3x_ser_p2)

#undef GR_GEOM_SOURCE_KERNEL

// Configuration-space flux surface terms.
#define GR_FLUX_KERNEL(TAG, CDIM, FLUXFN)                                                        \
  __global__ void gr_maxwell_fast_flux_##TAG(                                                    \
    struct gkyl_dg_gr_maxwell_conf_flux_surf *up, const struct gkyl_range conf_range,            \
    const struct gkyl_range conf_range_ext, const struct gkyl_array *jacob_pos,                  \
    const struct gkyl_surf_and_vol_node_arrays *lapse,                                           \
    const struct gkyl_surf_and_vol_node_arrays *shift,                                           \
    const struct gkyl_surf_and_vol_node_arrays *h_ij,                                            \
    const struct gkyl_surf_and_vol_node_arrays *h_ij_inv,                                        \
    const struct gkyl_surf_and_vol_node_arrays *det_h, const struct gkyl_array *field_con,       \
    const struct gkyl_array *field_no_J_con, struct gkyl_array *cflrate,                         \
    struct gkyl_array *conf_flux_surf                                                            \
  )                                                                                              \
  {                                                                                              \
    const gkyl_dg_gr_maxwell_inp *meq = &up->gr_maxwell_data;                                    \
    for (unsigned long linc1 =                                                                   \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;   \
         linc1 < (unsigned long)conf_range.volume;                                               \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                        \
      long idxs[CDIM];                                                                           \
      double xcC[CDIM];                                                                          \
      const long cidx = gr_fast_decode<CDIM>(conf_range, linc1, idxs);                           \
      gr_fast_cell_center<CDIM>(up->conf_grid, idxs, -1, xcC);                                   \
      const double *field_no_J_con_c = (const double *)gkyl_array_cfetch(field_no_J_con, cidx);  \
      const double *field_con_c = (const double *)gkyl_array_cfetch(field_con, cidx);            \
      const double *jacob_pos_c = (const double *)gkyl_array_cfetch(jacob_pos, cidx);            \
      double *cflrate_d = (double *)gkyl_array_fetch(cflrate, cidx);                             \
      double *flux = (double *)gkyl_array_fetch(conf_flux_surf, cidx);                           \
      for (int dir = 0; dir < CDIM; ++dir) {                                                     \
        const struct gr_fast_surf_geom geom =                                                    \
          gr_fast_surf_geom_at(lapse, shift, h_ij, h_ij_inv, det_h, dir, cidx);                  \
        const long cidx_l = cidx - conf_range.ac[dir + 1];                                       \
        const double *field_no_J_con_l =                                                         \
          (const double *)gkyl_array_cfetch(field_no_J_con, cidx_l);                             \
        const double *field_con_l = (const double *)gkyl_array_cfetch(field_con, cidx_l);        \
        const double *jacob_pos_l = (const double *)gkyl_array_cfetch(jacob_pos, cidx_l);        \
        const int theta_pole = gr_fast_idx_at<CDIM>(idxs, dir) == conf_range.lower[dir] &&       \
                               up->theta_pole_lo[dir];                                           \
        cflrate_d[0] += gr_maxwell_fast_flux_##FLUXFN(                                           \
          meq, dir, xcC, up->conf_grid.dx, theta_pole, jacob_pos_l, jacob_pos_c, geom.lapse,     \
          geom.shift, geom.h_ij, geom.h_ij_inv, geom.det_h, field_con_l, field_con_c,            \
          field_no_J_con_l, field_no_J_con_c, flux                                               \
        );                                                                                       \
        if (gr_fast_idx_at<CDIM>(idxs, dir) == conf_range.upper[dir]) {                          \
          const long cidx_r = gr_fast_shifted_loc<CDIM>(conf_range_ext, idxs, dir);              \
          const struct gr_fast_surf_geom geom_r =                                                \
            gr_fast_surf_geom_at(lapse, shift, h_ij, h_ij_inv, det_h, dir, cidx_r);              \
          double xcR[CDIM];                                                                      \
          gr_fast_cell_center<CDIM>(up->conf_grid, idxs, dir, xcR);                              \
          const double *field_no_J_con_r =                                                       \
            (const double *)gkyl_array_cfetch(field_no_J_con, cidx_r);                           \
          const double *field_con_r = (const double *)gkyl_array_cfetch(field_con, cidx_r);      \
          const double *jacob_pos_r = (const double *)gkyl_array_cfetch(jacob_pos, cidx_r);      \
          double *flux_r = (double *)gkyl_array_fetch(conf_flux_surf, cidx_r);                   \
          double *cflrate_d_r = (double *)gkyl_array_fetch(cflrate, cidx_r);                     \
          cflrate_d_r[0] += gr_maxwell_fast_flux_##FLUXFN(                                       \
            meq, dir, xcR, up->conf_grid.dx, up->theta_pole_up[dir], jacob_pos_c, jacob_pos_r,   \
            geom_r.lapse, geom_r.shift, geom_r.h_ij, geom_r.h_ij_inv, geom_r.det_h, field_con_c, \
            field_con_r, field_no_J_con_c, field_no_J_con_r, flux_r                              \
          );                                                                                     \
        }                                                                                        \
      }                                                                                          \
    }                                                                                            \
  }

GR_FLUX_KERNEL(1x_p1, 1, 1x_ser_p1)
GR_FLUX_KERNEL(1x_p2, 1, 1x_ser_p2)
GR_FLUX_KERNEL(2x_p1, 2, 2x_ser_p1)
GR_FLUX_KERNEL(2x_p2, 2, 2x_ser_p2)
GR_FLUX_KERNEL(3x_p1, 3, 3x_ser_p1)
GR_FLUX_KERNEL(3x_p2, 3, 3x_ser_p2)

#undef GR_FLUX_KERNEL

// Configuration-space Jacobian divide/rescale.
#define GR_DIVIDE_JC_KERNEL(TAG, CDIM, CV)                                                        \
  __global__ void gr_maxwell_fast_divide_Jc_##TAG(                                                \
    const struct gkyl_basis conf_basis, const struct gkyl_range conf_range,                       \
    const struct gkyl_surf_and_vol_node_arrays *det_h, const struct gkyl_array *field_with_J_con, \
    struct gkyl_array *field_no_J_con                                                             \
  )                                                                                               \
  {                                                                                               \
    (void)conf_basis;                                                                             \
    for (unsigned long linc1 =                                                                    \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;    \
         linc1 < (unsigned long)conf_range.volume;                                                \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                         \
      const long cidx = gr_fast_cell_loc<CDIM>(conf_range, linc1);                                \
      gr_maxwell_fast::CV(                                                                        \
        det_h ? (const double *)gkyl_array_cfetch(det_h->nodal_arr_vol, cidx) : 0,                \
        (const double *)gkyl_array_cfetch(field_with_J_con, cidx),                                \
        (double *)gkyl_array_fetch(field_no_J_con, cidx)                                          \
      );                                                                                          \
    }                                                                                             \
  }

GR_DIVIDE_JC_KERNEL(1x_p1, 1, dg_gr_maxwell_divide_Jc_1x_ser_p1)
GR_DIVIDE_JC_KERNEL(1x_p2, 1, dg_gr_maxwell_divide_Jc_1x_ser_p2)
GR_DIVIDE_JC_KERNEL(2x_p1, 2, dg_gr_maxwell_divide_Jc_2x_ser_p1)
GR_DIVIDE_JC_KERNEL(2x_p2, 2, dg_gr_maxwell_divide_Jc_2x_ser_p2)
GR_DIVIDE_JC_KERNEL(3x_p1, 3, dg_gr_maxwell_divide_Jc_3x_ser_p1)
GR_DIVIDE_JC_KERNEL(3x_p2, 3, dg_gr_maxwell_divide_Jc_3x_ser_p2)

#undef GR_DIVIDE_JC_KERNEL

#define GR_RESCALE_JC_KERNEL(TAG, CDIM, CV)                                                     \
  __global__ void gr_maxwell_fast_rescale_Jc_##TAG(                                             \
    const struct gkyl_basis conf_basis, const struct gkyl_range conf_range,                     \
    const struct gkyl_surf_and_vol_node_arrays *det_h, const struct gkyl_array *field_no_J_con, \
    struct gkyl_array *field_with_J_con                                                         \
  )                                                                                             \
  {                                                                                             \
    (void)conf_basis;                                                                           \
    for (unsigned long linc1 =                                                                  \
           (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;  \
         linc1 < (unsigned long)conf_range.volume;                                              \
         linc1 += (unsigned long)gridDim.x * (unsigned long)blockDim.x) {                       \
      const long cidx = gr_fast_cell_loc<CDIM>(conf_range, linc1);                              \
      gr_maxwell_fast::CV(                                                                      \
        det_h ? (const double *)gkyl_array_cfetch(det_h->nodal_arr_vol, cidx) : 0,              \
        (const double *)gkyl_array_cfetch(field_no_J_con, cidx),                                \
        (double *)gkyl_array_fetch(field_with_J_con, cidx)                                      \
      );                                                                                        \
    }                                                                                           \
  }

GR_RESCALE_JC_KERNEL(1x_p1, 1, dg_gr_maxwell_rescale_Jc_1x_ser_p1)
GR_RESCALE_JC_KERNEL(1x_p2, 1, dg_gr_maxwell_rescale_Jc_1x_ser_p2)
GR_RESCALE_JC_KERNEL(2x_p1, 2, dg_gr_maxwell_rescale_Jc_2x_ser_p1)
GR_RESCALE_JC_KERNEL(2x_p2, 2, dg_gr_maxwell_rescale_Jc_2x_ser_p2)
GR_RESCALE_JC_KERNEL(3x_p1, 3, dg_gr_maxwell_rescale_Jc_3x_ser_p1)
GR_RESCALE_JC_KERNEL(3x_p2, 3, dg_gr_maxwell_rescale_Jc_3x_ser_p2)

#undef GR_RESCALE_JC_KERNEL

extern "C" {

bool
gkyl_dg_gr_maxwell_lorentz_conf_has_fast_cu(
  enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order
)
{
  return gr_lorentz_select(b_type, cdim, vdim, poly_order) != GR_CV_NONE;
}

bool
gkyl_dg_gr_maxwell_current_deposition_has_fast_cu(
  enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order
)
{
  return gr_cv_select(b_type, cdim, vdim, poly_order) != GR_CV_NONE;
}

bool
gkyl_dg_gr_maxwell_geom_source_has_fast_cu(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  return gr_conf_select(b_type, cdim, poly_order) != GR_CONF_NONE;
}

bool
gkyl_dg_gr_maxwell_conf_flux_surf_has_fast_cu(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  return gr_conf_select(b_type, cdim, poly_order) != GR_CONF_NONE;
}

bool
gkyl_dg_gr_maxwell_divide_Jc_has_fast_cu(enum gkyl_basis_type b_type, int cdim, int poly_order)
{
  return gr_conf_select(b_type, cdim, poly_order) != GR_CONF_NONE;
}

// Family-level predicate: true only when every GR-Maxwell updater in this TU covers the
// configuration (the (cdim, vdim) updaters are the binding constraint).
bool
gkyl_dg_gr_maxwell_has_fast_cu(enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order)
{
  return gkyl_dg_gr_maxwell_lorentz_conf_has_fast_cu(b_type, cdim, vdim, poly_order) &&
         gkyl_dg_gr_maxwell_geom_source_has_fast_cu(b_type, cdim, poly_order);
}

void
gkyl_dg_gr_maxwell_lorentz_conf_advance_fast_cu(
  struct gkyl_dg_gr_maxwell_lorentz_conf *up, const struct gkyl_range *conf_range,
  const struct gkyl_surf_and_vol_node_arrays *lapse,
  const struct gkyl_surf_and_vol_node_arrays *shift,
  const struct gkyl_surf_and_vol_node_arrays *h_ij,
  const struct gkyl_surf_and_vol_node_arrays *h_ij_inv,
  const struct gkyl_surf_and_vol_node_arrays *det_h,
  const struct gkyl_surf_and_vol_node_arrays *vierb_cov,
  const struct gkyl_surf_and_vol_node_arrays *vierb_con, const struct gkyl_array *field_con,
  struct gkyl_array *qmem
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return; // empty range: nothing to compute
  }
  const enum gr_cv_sel sel = gr_lorentz_select(up->b_type, up->cdim, up->vdim, up->poly_order);
  const int nthreads = gr_fast_nthreads(conf_range);
  const int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);

#define GR_LAUNCH_LORENTZ(TAG)                                                                  \
  gr_maxwell_fast_lorentz_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(             \
    up->on_dev, *conf_range, up->jacob_pos->on_dev, lapse->on_dev, shift->on_dev, h_ij->on_dev, \
    h_ij_inv->on_dev, det_h->on_dev, vierb_cov->on_dev, vierb_con->on_dev, field_con->on_dev,   \
    qmem->on_dev                                                                                \
  )
  switch (sel) {
    case GR_CV_1X1V_P1:
      GR_LAUNCH_LORENTZ(1x1v_p1);
      break;
    case GR_CV_1X1V_P2:
      GR_LAUNCH_LORENTZ(1x1v_p2);
      break;
    case GR_CV_1X2V_P1:
      GR_LAUNCH_LORENTZ(1x2v_p1);
      break;
    case GR_CV_1X2V_P2:
      GR_LAUNCH_LORENTZ(1x2v_p2);
      break;
    case GR_CV_1X3V_P1:
      GR_LAUNCH_LORENTZ(1x3v_p1);
      break;
    case GR_CV_1X3V_P2:
      GR_LAUNCH_LORENTZ(1x3v_p2);
      break;
    case GR_CV_2X2V_P1:
      GR_LAUNCH_LORENTZ(2x2v_p1);
      break;
    case GR_CV_2X2V_P2:
      GR_LAUNCH_LORENTZ(2x2v_p2);
      break;
    case GR_CV_2X3V_P1:
      GR_LAUNCH_LORENTZ(2x3v_p1);
      break;
    case GR_CV_2X3V_P2:
      GR_LAUNCH_LORENTZ(2x3v_p2);
      break;
    case GR_CV_3X3V_P1:
      GR_LAUNCH_LORENTZ(3x3v_p1);
      break;
    case GR_CV_NONE:
    default:
      break;
  }
#undef GR_LAUNCH_LORENTZ
}

void
gkyl_dg_gr_maxwell_current_deposition_advance_fast_cu(
  struct gkyl_dg_gr_maxwell_current_deposition *up, const struct gkyl_range *conf_range,
  double q_over_eps0, const struct gkyl_surf_and_vol_node_arrays *lapse,
  const struct gkyl_surf_and_vol_node_arrays *shift,
  const struct gkyl_surf_and_vol_node_arrays *vierb_con, const struct gkyl_array *m0,
  const struct gkyl_array *m1i, struct gkyl_array *rhs
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return; // empty range: nothing to compute
  }
  const enum gr_cv_sel sel = gr_cv_select(up->b_type, up->cdim, up->vdim, up->poly_order);
  const int nthreads = gr_fast_nthreads(conf_range);
  const int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);

#define GR_LAUNCH_CURRENT_DEP(TAG)                                                         \
  gr_maxwell_fast_current_dep_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(    \
    up->on_dev, *conf_range, q_over_eps0, lapse->on_dev, shift->on_dev, vierb_con->on_dev, \
    m0->on_dev, m1i->on_dev, rhs->on_dev                                                   \
  )
  switch (sel) {
    case GR_CV_1X1V_P1:
      GR_LAUNCH_CURRENT_DEP(1x1v_p1);
      break;
    case GR_CV_1X1V_P2:
      GR_LAUNCH_CURRENT_DEP(1x1v_p2);
      break;
    case GR_CV_1X2V_P1:
      GR_LAUNCH_CURRENT_DEP(1x2v_p1);
      break;
    case GR_CV_1X2V_P2:
      GR_LAUNCH_CURRENT_DEP(1x2v_p2);
      break;
    case GR_CV_1X3V_P1:
      GR_LAUNCH_CURRENT_DEP(1x3v_p1);
      break;
    case GR_CV_1X3V_P2:
      GR_LAUNCH_CURRENT_DEP(1x3v_p2);
      break;
    case GR_CV_2X2V_P1:
      GR_LAUNCH_CURRENT_DEP(2x2v_p1);
      break;
    case GR_CV_2X2V_P2:
      GR_LAUNCH_CURRENT_DEP(2x2v_p2);
      break;
    case GR_CV_2X3V_P1:
      GR_LAUNCH_CURRENT_DEP(2x3v_p1);
      break;
    case GR_CV_2X3V_P2:
      GR_LAUNCH_CURRENT_DEP(2x3v_p2);
      break;
    case GR_CV_3X3V_P1:
      GR_LAUNCH_CURRENT_DEP(3x3v_p1);
      break;
    case GR_CV_3X3V_P2:
      GR_LAUNCH_CURRENT_DEP(3x3v_p2);
      break;
    case GR_CV_NONE:
    default:
      break;
  }
#undef GR_LAUNCH_CURRENT_DEP
}

void
gkyl_dg_gr_maxwell_geom_source_advance_fast_cu(
  struct gkyl_dg_gr_maxwell_geom_source *up, const struct gkyl_range *conf_range,
  const struct gkyl_surf_and_vol_node_arrays *geom_factor_con, const struct gkyl_array *field_con,
  struct gkyl_array *rhs
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return; // empty range: nothing to compute
  }
  const enum gr_conf_sel sel = gr_conf_select(up->b_type, up->cdim, up->poly_order);
  const int nthreads = gr_fast_nthreads(conf_range);
  const int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);

#define GR_LAUNCH_GEOM(TAG)                                                             \
  gr_maxwell_fast_geom_source_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>( \
    up->on_dev, *conf_range, geom_factor_con->on_dev, field_con->on_dev, rhs->on_dev    \
  )
  switch (sel) {
    case GR_CONF_1X_P1:
      GR_LAUNCH_GEOM(1x_p1);
      break;
    case GR_CONF_1X_P2:
      GR_LAUNCH_GEOM(1x_p2);
      break;
    case GR_CONF_2X_P1:
      GR_LAUNCH_GEOM(2x_p1);
      break;
    case GR_CONF_2X_P2:
      GR_LAUNCH_GEOM(2x_p2);
      break;
    case GR_CONF_3X_P1:
      GR_LAUNCH_GEOM(3x_p1);
      break;
    case GR_CONF_3X_P2:
      GR_LAUNCH_GEOM(3x_p2);
      break;
    case GR_CONF_NONE:
    default:
      break;
  }
#undef GR_LAUNCH_GEOM
}

void
gkyl_dg_gr_maxwell_conf_flux_surf_advance_fast_cu(
  struct gkyl_dg_gr_maxwell_conf_flux_surf *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *conf_range_ext, const struct gkyl_surf_and_vol_node_arrays *lapse,
  const struct gkyl_surf_and_vol_node_arrays *shift,
  const struct gkyl_surf_and_vol_node_arrays *h_ij,
  const struct gkyl_surf_and_vol_node_arrays *h_ij_inv,
  const struct gkyl_surf_and_vol_node_arrays *det_h, const struct gkyl_array *field_con,
  const struct gkyl_array *field_no_J_con, struct gkyl_array *cflrate,
  struct gkyl_array *conf_flux_surf
)
{
  if (!up || !conf_range || conf_range->volume <= 0 || !conf_range_ext ||
      conf_range_ext->volume <= 0) {
    return; // empty range: nothing to compute
  }
  const enum gr_conf_sel sel = gr_conf_select(up->b_type, up->cdim, up->poly_order);
  const int nthreads = gr_fast_nthreads(conf_range);
  const int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);

#define GR_LAUNCH_FLUX(TAG)                                                                        \
  gr_maxwell_fast_flux_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(                   \
    up->on_dev, *conf_range, *conf_range_ext, up->jacob_pos->on_dev, lapse->on_dev, shift->on_dev, \
    h_ij->on_dev, h_ij_inv->on_dev, det_h->on_dev, field_con->on_dev, field_no_J_con->on_dev,      \
    cflrate->on_dev, conf_flux_surf->on_dev                                                        \
  )
  switch (sel) {
    case GR_CONF_1X_P1:
      GR_LAUNCH_FLUX(1x_p1);
      break;
    case GR_CONF_1X_P2:
      GR_LAUNCH_FLUX(1x_p2);
      break;
    case GR_CONF_2X_P1:
      GR_LAUNCH_FLUX(2x_p1);
      break;
    case GR_CONF_2X_P2:
      GR_LAUNCH_FLUX(2x_p2);
      break;
    case GR_CONF_3X_P1:
      GR_LAUNCH_FLUX(3x_p1);
      break;
    case GR_CONF_3X_P2:
      GR_LAUNCH_FLUX(3x_p2);
      break;
    case GR_CONF_NONE:
    default:
      break;
  }
#undef GR_LAUNCH_FLUX
}

void
gkyl_dg_gr_maxwell_divide_Jc_fast_cu(
  const struct gkyl_basis *conf_basis, const struct gkyl_range *conf_range,
  const struct gkyl_surf_and_vol_node_arrays *det_h, const struct gkyl_array *field_with_J_con,
  struct gkyl_array *field_no_J_con
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return; // empty range: nothing to compute
  }
  const enum gr_conf_sel sel =
    gr_conf_select(conf_basis->b_type, conf_basis->ndim, conf_basis->poly_order);
  const int nthreads = gr_fast_nthreads(conf_range);
  const int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);

#define GR_LAUNCH_DIVIDE(TAG)                                                         \
  gr_maxwell_fast_divide_Jc_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>( \
    *conf_basis, *conf_range, det_h ? det_h->on_dev : 0, field_with_J_con->on_dev,    \
    field_no_J_con->on_dev                                                            \
  )
  switch (sel) {
    case GR_CONF_1X_P1:
      GR_LAUNCH_DIVIDE(1x_p1);
      break;
    case GR_CONF_1X_P2:
      GR_LAUNCH_DIVIDE(1x_p2);
      break;
    case GR_CONF_2X_P1:
      GR_LAUNCH_DIVIDE(2x_p1);
      break;
    case GR_CONF_2X_P2:
      GR_LAUNCH_DIVIDE(2x_p2);
      break;
    case GR_CONF_3X_P1:
      GR_LAUNCH_DIVIDE(3x_p1);
      break;
    case GR_CONF_3X_P2:
      GR_LAUNCH_DIVIDE(3x_p2);
      break;
    case GR_CONF_NONE:
    default:
      break;
  }
#undef GR_LAUNCH_DIVIDE
}

void
gkyl_dg_gr_maxwell_rescale_Jc_fast_cu(
  const struct gkyl_basis *conf_basis, const struct gkyl_range *conf_range,
  const struct gkyl_surf_and_vol_node_arrays *det_h, const struct gkyl_array *field_no_J_con,
  struct gkyl_array *field_with_J_con
)
{
  if (!conf_range || conf_range->volume <= 0) {
    return; // empty range: nothing to compute
  }
  const enum gr_conf_sel sel =
    gr_conf_select(conf_basis->b_type, conf_basis->ndim, conf_basis->poly_order);
  const int nthreads = gr_fast_nthreads(conf_range);
  const int nblocks = gkyl_cu_nblocks_capped(conf_range->volume, nthreads, 65535);

#define GR_LAUNCH_RESCALE(TAG)                                                         \
  gr_maxwell_fast_rescale_Jc_##TAG<<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>( \
    *conf_basis, *conf_range, det_h ? det_h->on_dev : 0, field_no_J_con->on_dev,       \
    field_with_J_con->on_dev                                                           \
  )
  switch (sel) {
    case GR_CONF_1X_P1:
      GR_LAUNCH_RESCALE(1x_p1);
      break;
    case GR_CONF_1X_P2:
      GR_LAUNCH_RESCALE(1x_p2);
      break;
    case GR_CONF_2X_P1:
      GR_LAUNCH_RESCALE(2x_p1);
      break;
    case GR_CONF_2X_P2:
      GR_LAUNCH_RESCALE(2x_p2);
      break;
    case GR_CONF_3X_P1:
      GR_LAUNCH_RESCALE(3x_p1);
      break;
    case GR_CONF_3X_P2:
      GR_LAUNCH_RESCALE(3x_p2);
      break;
    case GR_CONF_NONE:
    default:
      break;
  }
#undef GR_LAUNCH_RESCALE
}

} // extern "C"
