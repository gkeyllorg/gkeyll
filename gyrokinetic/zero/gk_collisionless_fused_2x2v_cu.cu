/* -*- c++ -*- */

// Fused 2x2v p1 (serendipity conf, gkhybrid phase) electrostatic gyrokinetic collisionless
// RHS + CFL + on-the-fly boundary-flux GPU kernels (-rdc=false, STACK:0, LOCAL:0, zero flux_surf).
//
// The generated Maxima kernels are inlined (GKYL_CU_DH -> __device__ __forceinline__) so this
// translation unit has no cross-TU device calls and links cleanly without relocatable device code.

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_cu_capture_check_priv.h>
#include <gkyl_gk_collisionless_fused_2x2v_priv.h>
}

#pragma nv_diag_suppress 177, 550

#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__

namespace
{
namespace gk_cless_2x2v_inl
{

namespace ns_v
{
#include "../ker/dg_gyrokinetic/dg_gyrokinetic_vol_2x2v_ser_p1.c"
}
namespace ns_v_noby
{
#include "../ker/dg_gyrokinetic/dg_gyrokinetic_no_by_vol_2x2v_ser_p1.c"
}
// Separate sub-namespaces avoid redefinition of gkyl_basis_gkhyb_2x2v_p1_upwind_quad_to_modal.h
// (which has no include guard and already declares its helpers `static inline`).
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
namespace ns_sx
{
#include "../ker/dg_gyrokinetic/dg_gyrokinetic_surfx_2x2v_ser_p1.c"
}
namespace ns_bsx
{
#include "../ker/dg_gyrokinetic/dg_gyrokinetic_boundary_surfx_2x2v_ser_p1.c"
}
namespace ns_sy
{
#include "../ker/dg_gyrokinetic/dg_gyrokinetic_surfy_2x2v_ser_p1.c"
}
namespace ns_bsy
{
#include "../ker/dg_gyrokinetic/dg_gyrokinetic_boundary_surfy_2x2v_ser_p1.c"
}
namespace ns_svp
{
#include "../ker/dg_gyrokinetic/dg_gyrokinetic_surfvpar_2x2v_ser_p1.c"
}
namespace ns_bsvp
{
#include "../ker/dg_gyrokinetic/dg_gyrokinetic_boundary_surfvpar_2x2v_ser_p1.c"
}
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
namespace ns_fx
{
#include "../ker/gk_collisionless_flux/gk_collisionless_flux_surfx_2x2v_ser_p1.c"
}
namespace ns_fex
{
#include "../ker/gk_collisionless_flux/gk_collisionless_flux_edge_surfx_2x2v_ser_p1.c"
}
namespace ns_fy
{
#include "../ker/gk_collisionless_flux/gk_collisionless_flux_surfy_2x2v_ser_p1.c"
}
namespace ns_fey
{
#include "../ker/gk_collisionless_flux/gk_collisionless_flux_edge_surfy_2x2v_ser_p1.c"
}
namespace ns_fvp
{
#include "../ker/gk_collisionless_flux/gk_collisionless_flux_surfvpar_2x2v_ser_p1.c"
}
namespace ns_fx_noby
{
#include "../ker/gk_collisionless_flux/gk_collisionless_flux_no_by_surfx_2x2v_ser_p1.c"
}
namespace ns_fex_noby
{
#include "../ker/gk_collisionless_flux/gk_collisionless_flux_no_by_edge_surfx_2x2v_ser_p1.c"
}
namespace ns_fy_noby
{
#include "../ker/gk_collisionless_flux/gk_collisionless_flux_no_by_surfy_2x2v_ser_p1.c"
}
namespace ns_fey_noby
{
#include "../ker/gk_collisionless_flux/gk_collisionless_flux_no_by_edge_surfy_2x2v_ser_p1.c"
}
namespace ns_fvp_noby
{
#include "../ker/gk_collisionless_flux/gk_collisionless_flux_no_by_surfvpar_2x2v_ser_p1.c"
}

static constexpr int GK_CLESS_2X2V_NC = 24;
static constexpr int GK_CLESS_2X2V_NFX = 12;
static constexpr int GK_CLESS_2X2V_NFVP = 8;
// GK_CLESS_2X2V_THREADS (64) is defined in gkyl_gk_collisionless_fused_2x2v_priv.h (SSOT).

// Flat linear-index descriptors copied by value in kernel arguments.
struct gk_ridx2_desc {
  long ac[3];
};

struct gk_ridx4_desc {
  long ac[5];
};

__device__ __forceinline__ long
eval_ridx2(const gk_ridx2_desc &r, int i, int j)
{
  return r.ac[0] + (long)i * r.ac[1] + (long)j * r.ac[2];
}

__device__ __forceinline__ long
eval_ridx4(const gk_ridx4_desc &r, int ix, int iy, int ivp, int imu)
{
  return r.ac[0] + (long)ix * r.ac[1] + (long)iy * r.ac[2] + (long)ivp * r.ac[3] +
         (long)imu * r.ac[4];
}

static inline gk_ridx2_desc
pack_ridx2(const struct gkyl_range &r)
{
  gk_ridx2_desc d;
  for (int i = 0; i < 3; ++i) {
    d.ac[i] = r.ac[i];
  }
  return d;
}

static inline gk_ridx4_desc
pack_ridx4(const struct gkyl_range &r)
{
  gk_ridx4_desc d;
  for (int i = 0; i < 5; ++i) {
    d.ac[i] = r.ac[i];
  }
  return d;
}

struct gk_cless_2x2v_dev_args {
  const double *phi;
  const double *bmag;
  const double *dcbB;
  const double *B3B;
  const double *biJB;
  const struct gkyl_dg_surf_geom *dgs_x;
  const struct gkyl_dg_surf_geom *dgs_y;
  const struct gkyl_gk_dg_surf_geom *gkdgs_x;
  const struct gkyl_gk_dg_surf_geom *gkdgs_y;
  const struct gkyl_dg_vol_geom *dgv;
  const struct gkyl_gk_dg_vol_geom *gkdgv;
  int dgs_ncomp;
  int gkdgs_ncomp;
  int dgv_ncomp;
  int gkdgv_ncomp;

  const double *vmap;
  const double *vmap_sq;
  const double *vmap_prime;
  int vmap_ncomp;
  int vmap_sq_ncomp;
  int vmap_prime_ncomp;

  gk_ridx2_desc conf_r;
  gk_ridx2_desc dgg_r;
  gk_ridx2_desc gkdgg_r;
  gk_ridx2_desc vel_r;
  gk_ridx4_desc phase_r;

  int lo[4];
  int up[4];
  double dx[4];
  double q;
  double m;
  double scale_fac;
  uint8_t zero_flux_lo;
  uint8_t zero_flux_up;
  uint8_t phys_upper;
};

// Per-conf-cell cached geometry and field values (2 surface quad pts per 1D face, 4 vol quad pts per 2D cell).
struct gk_cless_2x2v_conf_cache {
  double phi_c[4];
  double bmag_c[4];
  double phi_x[4];
  double bmag_x[4];
  double phi_y[4];
  double bmag_y[4];
  double dcbB_c[12];
  double B3B_c[4];
  double biJB_c[12];

  struct gkyl_dg_surf_geom dgs_x_lo[2];
  struct gkyl_dg_surf_geom dgs_x_hi[2];
  struct gkyl_dg_surf_geom dgs_y_lo[2];
  struct gkyl_dg_surf_geom dgs_y_hi[2];
  struct gkyl_gk_dg_surf_geom gkdgs_x_lo[2];
  struct gkyl_gk_dg_surf_geom gkdgs_x_hi[2];
  struct gkyl_gk_dg_surf_geom gkdgs_y_lo[2];
  struct gkyl_gk_dg_surf_geom gkdgs_y_hi[2];

  struct gkyl_dg_vol_geom dgv_c[4];
  struct gkyl_gk_dg_vol_geom gkdgv_c[4];
};

__device__ __forceinline__ static void
load_conf_cache(const gk_cless_2x2v_dev_args &C, int ix, int iy, gk_cless_2x2v_conf_cache &sc)
{
  const long cid_c = eval_ridx2(C.conf_r, ix, iy);
  const long cid_x = (ix < C.up[0]) ? eval_ridx2(C.conf_r, ix + 1, iy) : cid_c;
  const long cid_y = (iy < C.up[1]) ? eval_ridx2(C.conf_r, ix, iy + 1) : cid_c;

#pragma unroll
  for (int k = 0; k < 4; ++k) {
    sc.phi_c[k] = C.phi[cid_c * 4L + k];
    sc.bmag_c[k] = C.bmag[cid_c * 4L + k];
    sc.phi_x[k] = C.phi[cid_x * 4L + k];
    sc.bmag_x[k] = C.bmag[cid_x * 4L + k];
    sc.phi_y[k] = C.phi[cid_y * 4L + k];
    sc.bmag_y[k] = C.bmag[cid_y * 4L + k];
    sc.B3B_c[k] = C.B3B[cid_c * 4L + k];
  }

#pragma unroll
  for (int k = 0; k < 12; ++k) {
    sc.dcbB_c[k] = C.dcbB[cid_c * 12L + k];
    sc.biJB_c[k] = C.biJB[cid_c * 12L + k];
  }

  const long dgg_c = eval_ridx2(C.dgg_r, ix, iy);
  const long dgg_x = eval_ridx2(C.dgg_r, ix + 1, iy);
  const long dgg_y = eval_ridx2(C.dgg_r, ix, iy + 1);
  const long gkdgg_c = eval_ridx2(C.gkdgg_r, ix, iy);
  const long gkdgg_x = eval_ridx2(C.gkdgg_r, ix + 1, iy);
  const long gkdgg_y = eval_ridx2(C.gkdgg_r, ix, iy + 1);

#pragma unroll
  for (int q = 0; q < 2; ++q) {
    sc.dgs_x_lo[q] = C.dgs_x[dgg_c * (long)C.dgs_ncomp + q];
    sc.dgs_x_hi[q] = C.dgs_x[dgg_x * (long)C.dgs_ncomp + q];
    sc.dgs_y_lo[q] = C.dgs_y[dgg_c * (long)C.dgs_ncomp + q];
    sc.dgs_y_hi[q] = C.dgs_y[dgg_y * (long)C.dgs_ncomp + q];
    sc.gkdgs_x_lo[q] = C.gkdgs_x[gkdgg_c * (long)C.gkdgs_ncomp + q];
    sc.gkdgs_x_hi[q] = C.gkdgs_x[gkdgg_x * (long)C.gkdgs_ncomp + q];
    sc.gkdgs_y_lo[q] = C.gkdgs_y[gkdgg_c * (long)C.gkdgs_ncomp + q];
    sc.gkdgs_y_hi[q] = C.gkdgs_y[gkdgg_y * (long)C.gkdgs_ncomp + q];
  }

#pragma unroll
  for (int q = 0; q < 4; ++q) {
    sc.dgv_c[q] = C.dgv[dgg_c * (long)C.dgv_ncomp + q];
    sc.gkdgv_c[q] = C.gkdgv[gkdgg_c * (long)C.gkdgv_ncomp + q];
  }
}

struct gk_cless_fused_2x2v_args {
  gk_cless_2x2v_dev_args c;
  const double *fin;
  double *cflrate;
  double *cfl_acc_buf;
  double *rhs;
  int nvpar;
  int nmu;
  uint8_t overwrite_rhs;
  uint8_t overwrite_cflrate;
};

// Pass 1: configuration-space x surface terms (writes or accumulates into rhs and cfl_acc_buf).
template <bool NO_BY>
__global__ static void
gk_cless_fused_2x2v_x_ker(gk_cless_fused_2x2v_args A)
{
  __shared__ gk_cless_2x2v_conf_cache sc;
  // Odd stride (13) eliminates 8-way shared-memory bank conflicts on 64-bit loads/stores.
  __shared__ double s_flux_lo[GK_CLESS_2X2V_THREADS][13];
  __shared__ double s_flux_up[GK_CLESS_2X2V_THREADS][13];

  const int ix = A.c.lo[0] + (int)blockIdx.x;
  const int iy = A.c.lo[1] + (int)blockIdx.y;
  if (threadIdx.x == 0) {
    load_conf_cache(A.c, ix, iy, sc);
  }
  __syncthreads();

  const int nvel = A.nvpar * A.nmu;
  const int iv = (int)blockIdx.z * GK_CLESS_2X2V_THREADS + (int)threadIdx.x;
  if (iv >= nvel) {
    return;
  }

  const int ivp_off = iv / A.nmu;
  const int imu_off = iv - ivp_off * A.nmu;
  const int ivp = A.c.lo[2] + ivp_off;
  const int imu = A.c.lo[3] + imu_off;

  const long sx = A.c.phase_r.ac[1];
  const long pid_c = eval_ridx4(A.c.phase_r, ix, iy, ivp, imu);
  const long vid_c = eval_ridx2(A.c.vel_r, ivp, imu);

  const double *fC = A.fin + pid_c * (long)GK_CLESS_2X2V_NC;
  const double *vm_c = A.c.vmap + vid_c * (long)A.c.vmap_ncomp;
  const double *vmsq_c = A.c.vmap_sq + vid_c * (long)A.c.vmap_sq_ncomp;

  double *flux_lo = s_flux_lo[threadIdx.x];
  double *flux_up = s_flux_up[threadIdx.x];
#pragma unroll
  for (int k = 0; k < 12; ++k) {
    flux_lo[k] = 0.0;
    flux_up[k] = 0.0;
  }

  double out[GK_CLESS_2X2V_NC] = {0.0};
  const double cfl_init = (A.overwrite_cflrate || A.cfl_acc_buf != A.cflrate) ? 0.0 :
                                                                                A.cflrate[pid_c];
  double cfl = cfl_init;

  // ---- x direction (offset [0..11]) ----
  const double *fXL = A.fin + (pid_c - sx) * (long)GK_CLESS_2X2V_NC;
  const double *fXR = A.fin + (pid_c + sx) * (long)GK_CLESS_2X2V_NC;

  cfl += NO_BY ? ns_fx_noby::gk_collisionless_flux_no_by_surfx_2x2v_ser_p1(
                   nullptr, A.c.dx, vm_c, vmsq_c, A.c.q, A.c.m, sc.dgs_x_lo, sc.gkdgs_x_lo,
                   sc.bmag_c, nullptr, nullptr, sc.phi_c, fXL, fC, flux_lo
                 ) :
                 ns_fx::gk_collisionless_flux_surfx_2x2v_ser_p1(
                   nullptr, A.c.dx, vm_c, vmsq_c, A.c.q, A.c.m, sc.dgs_x_lo, sc.gkdgs_x_lo,
                   sc.bmag_c, nullptr, nullptr, sc.phi_c, fXL, fC, flux_lo
                 );
  if (ix == A.c.up[0]) {
    double cfl_edge = NO_BY ?
                        ns_fex_noby::gk_collisionless_flux_no_by_edge_surfx_2x2v_ser_p1(
                          nullptr, A.c.dx, vm_c, vmsq_c, A.c.q, A.c.m, sc.dgs_x_hi, sc.gkdgs_x_hi,
                          sc.bmag_c, nullptr, nullptr, sc.phi_c, fC, fXR, flux_up
                        ) :
                        ns_fex::gk_collisionless_flux_edge_surfx_2x2v_ser_p1(
                          nullptr, A.c.dx, vm_c, vmsq_c, A.c.q, A.c.m, sc.dgs_x_hi, sc.gkdgs_x_hi,
                          sc.bmag_c, nullptr, nullptr, sc.phi_c, fC, fXR, flux_up
                        );
    if (A.c.phys_upper & 1u) {
      cfl = GKYL_MAX2(cfl, cfl_edge);
    }
  } else {
    (void)(NO_BY ? ns_fx_noby::gk_collisionless_flux_no_by_surfx_2x2v_ser_p1(
                     nullptr, A.c.dx, vm_c, vmsq_c, A.c.q, A.c.m, sc.dgs_x_hi, sc.gkdgs_x_hi,
                     sc.bmag_x, nullptr, nullptr, sc.phi_x, fC, fXR, flux_up
                   ) :
                   ns_fx::gk_collisionless_flux_surfx_2x2v_ser_p1(
                     nullptr, A.c.dx, vm_c, vmsq_c, A.c.q, A.c.m, sc.dgs_x_hi, sc.gkdgs_x_hi,
                     sc.bmag_x, nullptr, nullptr, sc.phi_x, fC, fXR, flux_up
                   ));
  }
  if (ix == A.c.lo[0] && (A.c.zero_flux_lo & 1u)) {
    (void)ns_bsx::dg_gyrokinetic_boundary_surfx_2x2v_ser_p1(
      nullptr, A.c.dx, nullptr, nullptr, flux_up, flux_lo, -1, out
    );
  } else if (ix == A.c.up[0] && (A.c.zero_flux_up & 1u)) {
    (void)ns_bsx::dg_gyrokinetic_boundary_surfx_2x2v_ser_p1(
      nullptr, A.c.dx, nullptr, nullptr, flux_up, flux_lo, 1, out
    );
  } else {
    (void)ns_sx::dg_gyrokinetic_surfx_2x2v_ser_p1(
      nullptr, A.c.dx, nullptr, nullptr, nullptr, flux_lo, flux_up, out
    );
  }

  if (A.c.scale_fac != 1.0) {
#pragma unroll
    for (int k = 0; k < GK_CLESS_2X2V_NC; ++k) {
      out[k] *= A.c.scale_fac;
    }
  }

  // Defer scale_fac on CFL until all directional reductions (x, y, vpar) complete.
  A.cfl_acc_buf[pid_c] = cfl;

  double *rhs_c = A.rhs + pid_c * (long)GK_CLESS_2X2V_NC;
  if (A.overwrite_rhs) {
#pragma unroll
    for (int k = 0; k < GK_CLESS_2X2V_NC; ++k) {
      rhs_c[k] = out[k];
    }
  } else {
#pragma unroll
    for (int k = 0; k < GK_CLESS_2X2V_NC; ++k) {
      rhs_c[k] += out[k];
    }
  }
}

// Pass 2: configuration-space y surface terms (accumulates unscaled CFL from Pass 1).
template <bool NO_BY>
__global__ static void
gk_cless_fused_2x2v_y_ker(gk_cless_fused_2x2v_args A)
{
  __shared__ gk_cless_2x2v_conf_cache sc;
  // Odd stride (25) eliminates bank conflicts while keeping indices [12..23] UB-free.
  __shared__ double s_flux_lo[GK_CLESS_2X2V_THREADS][25];
  __shared__ double s_flux_up[GK_CLESS_2X2V_THREADS][25];

  const int ix = A.c.lo[0] + (int)blockIdx.x;
  const int iy = A.c.lo[1] + (int)blockIdx.y;
  if (threadIdx.x == 0) {
    load_conf_cache(A.c, ix, iy, sc);
  }
  __syncthreads();

  const int nvel = A.nvpar * A.nmu;
  const int iv = (int)blockIdx.z * GK_CLESS_2X2V_THREADS + (int)threadIdx.x;
  if (iv >= nvel) {
    return;
  }

  const int ivp_off = iv / A.nmu;
  const int imu_off = iv - ivp_off * A.nmu;
  const int ivp = A.c.lo[2] + ivp_off;
  const int imu = A.c.lo[3] + imu_off;

  const long sy = A.c.phase_r.ac[2];
  const long pid_c = eval_ridx4(A.c.phase_r, ix, iy, ivp, imu);
  const long vid_c = eval_ridx2(A.c.vel_r, ivp, imu);

  const double *fC = A.fin + pid_c * (long)GK_CLESS_2X2V_NC;
  const double *vm_c = A.c.vmap + vid_c * (long)A.c.vmap_ncomp;
  const double *vmsq_c = A.c.vmap_sq + vid_c * (long)A.c.vmap_sq_ncomp;

  double *flux_lo = s_flux_lo[threadIdx.x];
  double *flux_up = s_flux_up[threadIdx.x];
#pragma unroll
  for (int k = 12; k < 24; ++k) {
    flux_lo[k] = 0.0;
    flux_up[k] = 0.0;
  }

  double out[GK_CLESS_2X2V_NC] = {0.0};
  double cfl = A.cfl_acc_buf[pid_c];

  // ---- y direction (offset [12..23]) ----
  const double *fYL = A.fin + (pid_c - sy) * (long)GK_CLESS_2X2V_NC;
  const double *fYR = A.fin + (pid_c + sy) * (long)GK_CLESS_2X2V_NC;

  cfl += NO_BY ? ns_fy_noby::gk_collisionless_flux_no_by_surfy_2x2v_ser_p1(
                   nullptr, A.c.dx, vm_c, vmsq_c, A.c.q, A.c.m, sc.dgs_y_lo, sc.gkdgs_y_lo,
                   sc.bmag_c, nullptr, nullptr, sc.phi_c, fYL, fC, flux_lo
                 ) :
                 ns_fy::gk_collisionless_flux_surfy_2x2v_ser_p1(
                   nullptr, A.c.dx, vm_c, vmsq_c, A.c.q, A.c.m, sc.dgs_y_lo, sc.gkdgs_y_lo,
                   sc.bmag_c, nullptr, nullptr, sc.phi_c, fYL, fC, flux_lo
                 );
  if (iy == A.c.up[1]) {
    double cfl_edge = NO_BY ?
                        ns_fey_noby::gk_collisionless_flux_no_by_edge_surfy_2x2v_ser_p1(
                          nullptr, A.c.dx, vm_c, vmsq_c, A.c.q, A.c.m, sc.dgs_y_hi, sc.gkdgs_y_hi,
                          sc.bmag_c, nullptr, nullptr, sc.phi_c, fC, fYR, flux_up
                        ) :
                        ns_fey::gk_collisionless_flux_edge_surfy_2x2v_ser_p1(
                          nullptr, A.c.dx, vm_c, vmsq_c, A.c.q, A.c.m, sc.dgs_y_hi, sc.gkdgs_y_hi,
                          sc.bmag_c, nullptr, nullptr, sc.phi_c, fC, fYR, flux_up
                        );
    if (A.c.phys_upper & 2u) {
      cfl = GKYL_MAX2(cfl, cfl_edge);
    }
  } else {
    (void)(NO_BY ? ns_fy_noby::gk_collisionless_flux_no_by_surfy_2x2v_ser_p1(
                     nullptr, A.c.dx, vm_c, vmsq_c, A.c.q, A.c.m, sc.dgs_y_hi, sc.gkdgs_y_hi,
                     sc.bmag_y, nullptr, nullptr, sc.phi_y, fC, fYR, flux_up
                   ) :
                   ns_fy::gk_collisionless_flux_surfy_2x2v_ser_p1(
                     nullptr, A.c.dx, vm_c, vmsq_c, A.c.q, A.c.m, sc.dgs_y_hi, sc.gkdgs_y_hi,
                     sc.bmag_y, nullptr, nullptr, sc.phi_y, fC, fYR, flux_up
                   ));
  }
  if (iy == A.c.lo[1] && (A.c.zero_flux_lo & 2u)) {
    (void)ns_bsy::dg_gyrokinetic_boundary_surfy_2x2v_ser_p1(
      nullptr, A.c.dx, nullptr, nullptr, flux_up, flux_lo, -1, out
    );
  } else if (iy == A.c.up[1] && (A.c.zero_flux_up & 2u)) {
    (void)ns_bsy::dg_gyrokinetic_boundary_surfy_2x2v_ser_p1(
      nullptr, A.c.dx, nullptr, nullptr, flux_up, flux_lo, 1, out
    );
  } else {
    (void)ns_sy::dg_gyrokinetic_surfy_2x2v_ser_p1(
      nullptr, A.c.dx, nullptr, nullptr, nullptr, flux_lo, flux_up, out
    );
  }

  if (A.c.scale_fac != 1.0) {
#pragma unroll
    for (int k = 0; k < GK_CLESS_2X2V_NC; ++k) {
      out[k] *= A.c.scale_fac;
    }
  }

  A.cfl_acc_buf[pid_c] = cfl;

  double *rhs_c = A.rhs + pid_c * (long)GK_CLESS_2X2V_NC;
#pragma unroll
  for (int k = 0; k < GK_CLESS_2X2V_NC; ++k) {
    rhs_c[k] += out[k];
  }
}

// Pass 3: vpar surface + volume terms (finalizes scaled CFL after all directional reductions).
template <bool NO_BY>
__global__ static void
gk_cless_fused_2x2v_vp_vol_ker(gk_cless_fused_2x2v_args A)
{
  __shared__ gk_cless_2x2v_conf_cache sc;
  // Odd stride (33) eliminates 16-way bank conflicts while keeping indices [24..31] UB-free.
  __shared__ double s_flux_lo[GK_CLESS_2X2V_THREADS][33];
  __shared__ double s_flux_up[GK_CLESS_2X2V_THREADS][33];

  const int ix = A.c.lo[0] + (int)blockIdx.x;
  const int iy = A.c.lo[1] + (int)blockIdx.y;
  if (threadIdx.x == 0) {
    load_conf_cache(A.c, ix, iy, sc);
  }
  __syncthreads();

  const int nvel = A.nvpar * A.nmu;
  const int iv = (int)blockIdx.z * GK_CLESS_2X2V_THREADS + (int)threadIdx.x;
  if (iv >= nvel) {
    return;
  }

  const int ivp_off = iv / A.nmu;
  const int imu_off = iv - ivp_off * A.nmu;
  const int ivp = A.c.lo[2] + ivp_off;
  const int imu = A.c.lo[3] + imu_off;

  const long svp = A.c.phase_r.ac[3];
  const long pid_c = eval_ridx4(A.c.phase_r, ix, iy, ivp, imu);
  const long vid_c = eval_ridx2(A.c.vel_r, ivp, imu);

  const double *fC = A.fin + pid_c * (long)GK_CLESS_2X2V_NC;
  const double *vm_c = A.c.vmap + vid_c * (long)A.c.vmap_ncomp;
  const double *vmsq_c = A.c.vmap_sq + vid_c * (long)A.c.vmap_sq_ncomp;
  const double *vp_c = A.c.vmap_prime + vid_c * (long)A.c.vmap_prime_ncomp;

  double *flux_lo = s_flux_lo[threadIdx.x];
  double *flux_up = s_flux_up[threadIdx.x];
#pragma unroll
  for (int k = 24; k < 32; ++k) {
    flux_lo[k] = 0.0;
    flux_up[k] = 0.0;
  }

  double out[GK_CLESS_2X2V_NC] = {0.0};
  double cfl_vp = 0.0;

  // ---- vpar direction (offset [24..31]) ----
  if (ivp > A.c.lo[2]) {
    const double *fVL = A.fin + (pid_c - svp) * (long)GK_CLESS_2X2V_NC;
    const double *vp_l = A.c.vmap_prime + (vid_c - A.c.vel_r.ac[1]) * (long)A.c.vmap_prime_ncomp;
    cfl_vp += NO_BY ? ns_fvp_noby::gk_collisionless_flux_no_by_surfvpar_2x2v_ser_p1(
                        nullptr, A.c.dx, vp_l, vp_c, vm_c, vmsq_c, A.c.q, A.c.m, sc.dgv_c,
                        sc.gkdgv_c, sc.bmag_c, sc.phi_c, fVL, fC, flux_lo
                      ) :
                      ns_fvp::gk_collisionless_flux_surfvpar_2x2v_ser_p1(
                        nullptr, A.c.dx, vp_l, vp_c, vm_c, vmsq_c, A.c.q, A.c.m, sc.dgv_c,
                        sc.gkdgv_c, sc.bmag_c, sc.phi_c, fVL, fC, flux_lo
                      );
  }
  if (ivp < A.c.up[2]) {
    const double *fVR = A.fin + (pid_c + svp) * (long)GK_CLESS_2X2V_NC;
    const long vid_r = vid_c + A.c.vel_r.ac[1];
    const double *vm_r = A.c.vmap + vid_r * (long)A.c.vmap_ncomp;
    const double *vmsq_r = A.c.vmap_sq + vid_r * (long)A.c.vmap_sq_ncomp;
    const double *vp_r = A.c.vmap_prime + vid_r * (long)A.c.vmap_prime_ncomp;
    (void)(NO_BY ? ns_fvp_noby::gk_collisionless_flux_no_by_surfvpar_2x2v_ser_p1(
                     nullptr, A.c.dx, vp_c, vp_r, vm_r, vmsq_r, A.c.q, A.c.m, sc.dgv_c, sc.gkdgv_c,
                     sc.bmag_c, sc.phi_c, fC, fVR, flux_up
                   ) :
                   ns_fvp::gk_collisionless_flux_surfvpar_2x2v_ser_p1(
                     nullptr, A.c.dx, vp_c, vp_r, vm_r, vmsq_r, A.c.q, A.c.m, sc.dgv_c, sc.gkdgv_c,
                     sc.bmag_c, sc.phi_c, fC, fVR, flux_up
                   ));
  }
  if (ivp == A.c.lo[2]) {
    (void)ns_bsvp::dg_gyrokinetic_boundary_surfvpar_2x2v_ser_p1(
      nullptr, A.c.dx, nullptr, nullptr, flux_up, flux_lo, -1, out
    );
  } else if (ivp == A.c.up[2]) {
    (void)ns_bsvp::dg_gyrokinetic_boundary_surfvpar_2x2v_ser_p1(
      nullptr, A.c.dx, nullptr, nullptr, flux_up, flux_lo, 1, out
    );
  } else {
    (void)ns_svp::dg_gyrokinetic_surfvpar_2x2v_ser_p1(
      nullptr, A.c.dx, nullptr, nullptr, nullptr, flux_lo, flux_up, out
    );
  }

  // ---- volume term ----
  (void)(NO_BY ? ns_v_noby::dg_gyrokinetic_no_by_vol_2x2v_ser_p1(
                   nullptr, A.c.dx, vm_c, vmsq_c, A.c.q, A.c.m, sc.bmag_c, sc.phi_c, sc.dcbB_c,
                   sc.B3B_c, sc.biJB_c, fC, out
                 ) :
                 ns_v::dg_gyrokinetic_vol_2x2v_ser_p1(
                   nullptr, A.c.dx, vm_c, vmsq_c, A.c.q, A.c.m, sc.bmag_c, sc.phi_c, sc.dcbB_c,
                   sc.B3B_c, sc.biJB_c, fC, out
                 ));

  if (A.c.scale_fac != 1.0) {
#pragma unroll
    for (int k = 0; k < GK_CLESS_2X2V_NC; ++k) {
      out[k] *= A.c.scale_fac;
    }
  }

  const double cfl_tot = A.cfl_acc_buf[pid_c] + cfl_vp;
  if (A.cfl_acc_buf != A.cflrate) {
    A.cflrate[pid_c] += cfl_tot * A.c.scale_fac;
  } else if (A.overwrite_cflrate && A.c.scale_fac != 1.0) {
    A.cflrate[pid_c] = cfl_tot * A.c.scale_fac;
  } else {
    A.cflrate[pid_c] = cfl_tot;
  }

  double *rhs_c = A.rhs + pid_c * (long)GK_CLESS_2X2V_NC;
#pragma unroll
  for (int k = 0; k < GK_CLESS_2X2V_NC; ++k) {
    rhs_c[k] += out[k];
  }
}

struct gk_cless_fused_2x2v_bflux_args {
  const double *phi;
  const double *bmag;
  const struct gkyl_dg_surf_geom *dgs;
  const struct gkyl_gk_dg_surf_geom *gkdgs;
  int dgs_ncomp;
  int gkdgs_ncomp;

  const double *vmap;
  const double *vmap_sq;
  int vmap_ncomp;
  int vmap_sq_ncomp;

  const double *fin_skin;
  const double *fin_ghost;
  double *rhs_out;
  double *flux_copy_out;

  gk_ridx2_desc conf_r;
  gk_ridx2_desc dgg_r;
  gk_ridx2_desc gkdgg_r;
  gk_ridx2_desc vel_r;
  gk_ridx4_desc phase_ext_r;
  gk_ridx4_desc ghost_nosub_r;

  int ix_skin;
  int iy_skin;
  int ix_ghost;
  int iy_ghost;
  int vp_lo;
  int mu_lo;
  int nvpar;
  int nmu;

  double dx[4];
  double q;
  double m;
  uint8_t dir;
  uint8_t upper_edge;
  uint8_t overwrite_rhs;
  uint8_t fin_ghost_uses_nosub;
};

template <bool NO_BY>
__global__ static void
gk_cless_fused_2x2v_bflux_ker(gk_cless_fused_2x2v_bflux_args B)
{
  __shared__ double s_phi[4];
  __shared__ double s_bmag[4];
  __shared__ struct gkyl_dg_surf_geom s_dgs[2];
  __shared__ struct gkyl_gk_dg_surf_geom s_gkdgs[2];

  const int ix = B.ix_skin + (int)blockIdx.x;
  const int iy = B.iy_skin + (int)blockIdx.y;
  const int ix_g = B.ix_ghost + (int)blockIdx.x;
  const int iy_g = B.iy_ghost + (int)blockIdx.y;

  if (threadIdx.x == 0) {
    const long cid_s = eval_ridx2(B.conf_r, ix, iy);
    s_phi[0] = B.phi[cid_s * 4L + 0];
    s_phi[1] = B.phi[cid_s * 4L + 1];
    s_phi[2] = B.phi[cid_s * 4L + 2];
    s_phi[3] = B.phi[cid_s * 4L + 3];
    s_bmag[0] = B.bmag[cid_s * 4L + 0];
    s_bmag[1] = B.bmag[cid_s * 4L + 1];
    s_bmag[2] = B.bmag[cid_s * 4L + 2];
    s_bmag[3] = B.bmag[cid_s * 4L + 3];

    // The face belongs to the skin cell on its upper side and to the ghost cell on its lower side.
    const int ix_face = B.upper_edge ? ix_g : ix;
    const int iy_face = B.upper_edge ? iy_g : iy;
    const long dgg_f = eval_ridx2(B.dgg_r, ix_face, iy_face);
    const long gkdgg_f = eval_ridx2(B.gkdgg_r, ix_face, iy_face);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      s_dgs[q] = B.dgs[dgg_f * (long)B.dgs_ncomp + q];
      s_gkdgs[q] = B.gkdgs[gkdgg_f * (long)B.gkdgs_ncomp + q];
    }
  }
  __syncthreads();

  const int nvel = B.nvpar * B.nmu;
  const int iv = (int)blockIdx.z * GK_CLESS_2X2V_THREADS + (int)threadIdx.x;
  if (iv >= nvel) {
    return;
  }

  const int ivp_off = iv / B.nmu;
  const int imu_off = iv - ivp_off * B.nmu;
  const int ivp = B.vp_lo + ivp_off;
  const int imu = B.mu_lo + imu_off;

  const long loc_s = eval_ridx4(B.phase_ext_r, ix, iy, ivp, imu);
  const long loc_g = eval_ridx4(B.phase_ext_r, ix_g, iy_g, ivp, imu);
  const long loc_ns = eval_ridx4(B.ghost_nosub_r, ix_g, iy_g, ivp, imu);
  const long vid = eval_ridx2(B.vel_r, ivp, imu);

  // Load BOTH fin_skin and fin_ghost into registers BEFORE any write (alias-safe for fin==rhs).
  const double *fs_ptr = B.fin_skin + loc_s * (long)GK_CLESS_2X2V_NC;
  const double *fg_ptr =
    B.fin_ghost + (B.fin_ghost_uses_nosub ? loc_ns : loc_g) * (long)GK_CLESS_2X2V_NC;
  double f_skin[GK_CLESS_2X2V_NC];
  double f_ghost[GK_CLESS_2X2V_NC];
#pragma unroll
  for (int k = 0; k < GK_CLESS_2X2V_NC; ++k) {
    f_skin[k] = fs_ptr[k];
    f_ghost[k] = fg_ptr[k];
  }

  const double *vm = B.vmap + vid * (long)B.vmap_ncomp;
  const double *vmsq = B.vmap_sq + vid * (long)B.vmap_sq_ncomp;

  double flux_nodal[32] = {0.0};
  double flux_zero[32] = {0.0};
  double out[GK_CLESS_2X2V_NC] = {0.0};

  if (B.dir == 0) {
    if (!B.upper_edge) {
      // Lower x boundary evaluates phi/bmag at xi=-1 (matching stock flux_surf_edge_lo).
      (void)(NO_BY ? ns_fx_noby::gk_collisionless_flux_no_by_surfx_2x2v_ser_p1(
                       nullptr, B.dx, vm, vmsq, B.q, B.m, s_dgs, s_gkdgs, s_bmag, nullptr, nullptr,
                       s_phi, f_ghost, f_skin, flux_nodal
                     ) :
                     ns_fx::gk_collisionless_flux_surfx_2x2v_ser_p1(
                       nullptr, B.dx, vm, vmsq, B.q, B.m, s_dgs, s_gkdgs, s_bmag, nullptr, nullptr,
                       s_phi, f_ghost, f_skin, flux_nodal
                     ));
      (void)ns_bsx::dg_gyrokinetic_boundary_surfx_2x2v_ser_p1(
        nullptr, B.dx, nullptr, nullptr, flux_nodal, flux_zero, -1, out
      );
    } else {
      // Upper x boundary evaluates phi/bmag at xi=+1 (matching stock flux_surf_edge_up).
      (void)(NO_BY ? ns_fex_noby::gk_collisionless_flux_no_by_edge_surfx_2x2v_ser_p1(
                       nullptr, B.dx, vm, vmsq, B.q, B.m, s_dgs, s_gkdgs, s_bmag, nullptr, nullptr,
                       s_phi, f_skin, f_ghost, flux_nodal
                     ) :
                     ns_fex::gk_collisionless_flux_edge_surfx_2x2v_ser_p1(
                       nullptr, B.dx, vm, vmsq, B.q, B.m, s_dgs, s_gkdgs, s_bmag, nullptr, nullptr,
                       s_phi, f_skin, f_ghost, flux_nodal
                     ));
      (void)ns_bsx::dg_gyrokinetic_boundary_surfx_2x2v_ser_p1(
        nullptr, B.dx, nullptr, nullptr, flux_zero, flux_nodal, 1, out
      );
    }
  } else {
    if (!B.upper_edge) {
      // Lower y boundary evaluates phi/bmag at eta=-1 (matching stock flux_surf_edge_lo).
      (void)(NO_BY ? ns_fy_noby::gk_collisionless_flux_no_by_surfy_2x2v_ser_p1(
                       nullptr, B.dx, vm, vmsq, B.q, B.m, s_dgs, s_gkdgs, s_bmag, nullptr, nullptr,
                       s_phi, f_ghost, f_skin, flux_nodal
                     ) :
                     ns_fy::gk_collisionless_flux_surfy_2x2v_ser_p1(
                       nullptr, B.dx, vm, vmsq, B.q, B.m, s_dgs, s_gkdgs, s_bmag, nullptr, nullptr,
                       s_phi, f_ghost, f_skin, flux_nodal
                     ));
      (void)ns_bsy::dg_gyrokinetic_boundary_surfy_2x2v_ser_p1(
        nullptr, B.dx, nullptr, nullptr, flux_nodal, flux_zero, -1, out
      );
    } else {
      // Upper y boundary evaluates phi/bmag at eta=+1 (matching stock flux_surf_edge_up).
      (void)(NO_BY ? ns_fey_noby::gk_collisionless_flux_no_by_edge_surfy_2x2v_ser_p1(
                       nullptr, B.dx, vm, vmsq, B.q, B.m, s_dgs, s_gkdgs, s_bmag, nullptr, nullptr,
                       s_phi, f_skin, f_ghost, flux_nodal
                     ) :
                     ns_fey::gk_collisionless_flux_edge_surfy_2x2v_ser_p1(
                       nullptr, B.dx, vm, vmsq, B.q, B.m, s_dgs, s_gkdgs, s_bmag, nullptr, nullptr,
                       s_phi, f_skin, f_ghost, flux_nodal
                     ));
      (void)ns_bsy::dg_gyrokinetic_boundary_surfy_2x2v_ser_p1(
        nullptr, B.dx, nullptr, nullptr, flux_zero, flux_nodal, 1, out
      );
    }
  }

  double *rhs_g = B.rhs_out + loc_g * (long)GK_CLESS_2X2V_NC;
  double *cpy_ns = B.flux_copy_out ? (B.flux_copy_out + loc_ns * (long)GK_CLESS_2X2V_NC) : nullptr;
#pragma unroll
  for (int k = 0; k < GK_CLESS_2X2V_NC; ++k) {
    double val = B.overwrite_rhs ? out[k] : (rhs_g[k] + out[k]);
    rhs_g[k] = val;
    if (cpy_ns != nullptr) {
      cpy_ns[k] = val;
    }
  }
}

} // namespace gk_cless_2x2v_inl
} // namespace

extern "C" void
gkyl_gk_collisionless_fused_2x2v_advance_cu(
  const struct gkyl_gk_collisionless_fused_2x2v_inp *inp, const struct gkyl_array *phi,
  const struct gkyl_array *fin, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (inp->phase_range.volume <= 0) {
    return;
  }

  using namespace gk_cless_2x2v_inl;

  gk_cless_fused_2x2v_args A = {};
  A.c.phi = (const double *)phi->data;
  A.c.bmag = (const double *)inp->gk_geom->geo_corn.bmag->data;
  A.c.dcbB = (const double *)inp->gk_geom->geo_int.dualcurlbhatoverB->data;
  A.c.B3B = (const double *)inp->gk_geom->geo_int.B3overB->data;
  A.c.biJB = (const double *)inp->gk_geom->geo_int.bioverJB->data;
  A.c.dgs_x = (const struct gkyl_dg_surf_geom *)inp->dg_geom->surf_geom[0]->data;
  A.c.dgs_y = (const struct gkyl_dg_surf_geom *)inp->dg_geom->surf_geom[1]->data;
  A.c.gkdgs_x = (const struct gkyl_gk_dg_surf_geom *)inp->gk_dg_geom->surf_geom[0]->data;
  A.c.gkdgs_y = (const struct gkyl_gk_dg_surf_geom *)inp->gk_dg_geom->surf_geom[1]->data;
  A.c.dgv = (const struct gkyl_dg_vol_geom *)inp->dg_geom->vol_geom->data;
  A.c.gkdgv = (const struct gkyl_gk_dg_vol_geom *)inp->gk_dg_geom->vol_geom->data;
  A.c.dgs_ncomp = (int)(inp->dg_geom->surf_geom[0]->esznc / sizeof(struct gkyl_dg_surf_geom));
  A.c.gkdgs_ncomp =
    (int)(inp->gk_dg_geom->surf_geom[0]->esznc / sizeof(struct gkyl_gk_dg_surf_geom));
  A.c.dgv_ncomp = (int)(inp->dg_geom->vol_geom->esznc / sizeof(struct gkyl_dg_vol_geom));
  A.c.gkdgv_ncomp = (int)(inp->gk_dg_geom->vol_geom->esznc / sizeof(struct gkyl_gk_dg_vol_geom));

  A.c.vmap = (const double *)inp->vel_map->vmap->data;
  A.c.vmap_sq = (const double *)inp->vel_map->vmap_sq->data;
  A.c.vmap_prime = (const double *)inp->vel_map->vmap_prime->data;
  A.c.vmap_ncomp = (int)inp->vel_map->vmap->ncomp;
  A.c.vmap_sq_ncomp = (int)inp->vel_map->vmap_sq->ncomp;
  A.c.vmap_prime_ncomp = (int)inp->vel_map->vmap_prime->ncomp;

  A.c.conf_r = pack_ridx2(inp->conf_range);
  A.c.dgg_r = pack_ridx2(inp->dg_geom->range);
  A.c.gkdgg_r = pack_ridx2(inp->gk_dg_geom->range);
  A.c.vel_r = pack_ridx2(inp->vel_map->local_vel);
  A.c.phase_r = pack_ridx4(inp->phase_range);

  for (int d = 0; d < 4; ++d) {
    A.c.lo[d] = inp->phase_range.lower[d];
    A.c.up[d] = inp->phase_range.upper[d];
    A.c.dx[d] = inp->phase_grid.dx[d];
  }
  A.c.q = inp->charge;
  A.c.m = inp->mass;
  A.c.scale_fac = inp->scale_fac;
  A.c.zero_flux_lo = 0;
  A.c.zero_flux_up = 0;
  A.c.phys_upper = 0;
  for (int d = 0; d < 2; ++d) {
    if (inp->zero_flux_lo[d]) {
      A.c.zero_flux_lo |= (uint8_t)(1u << d);
    }
    if (inp->zero_flux_up[d]) {
      A.c.zero_flux_up |= (uint8_t)(1u << d);
    }
    if (inp->phase_range.upper[d] == inp->phase_grid.cells[d]) {
      A.c.phys_upper |= (uint8_t)(1u << d);
    }
  }

  // When accumulating into an existing cflrate with non-unit scale_fac, keep
  // the unscaled directional reduction in the caller-supplied workspace so
  // x/y/vpar maxima are never mixed with already-scaled or pre-existing CFL entries.
  double *cfl_acc_buf = (double *)cflrate->data;
  if (!inp->overwrite_cflrate && inp->scale_fac != 1.0) {
    assert(
      inp->cfl_buf != nullptr && inp->cfl_buf->data != nullptr &&
      inp->cfl_buf->size >= cflrate->size
    );
    cfl_acc_buf = (double *)inp->cfl_buf->data;
  }

  A.fin = (const double *)fin->data;
  A.cflrate = (double *)cflrate->data;
  A.cfl_acc_buf = cfl_acc_buf;
  A.rhs = (double *)rhs->data;
  A.nvpar = A.c.up[2] - A.c.lo[2] + 1;
  A.nmu = A.c.up[3] - A.c.lo[3] + 1;
  A.overwrite_rhs = inp->overwrite_rhs ? 1u : 0u;
  A.overwrite_cflrate = inp->overwrite_cflrate ? 1u : 0u;

  const long nx = (long)A.c.up[0] - (long)A.c.lo[0] + 1;
  const long ny = (long)A.c.up[1] - (long)A.c.lo[1] + 1;
  const long nvel = (long)A.nvpar * (long)A.nmu;
  const long nvel_tiles = (nvel + GK_CLESS_2X2V_THREADS - 1) / GK_CLESS_2X2V_THREADS;
  assert(
    nx > 0 && nx <= 2147483647L && ny > 0 && ny <= 65535L && nvel_tiles > 0 && nvel_tiles <= 65535L
  );

  dim3 grid((unsigned int)nx, (unsigned int)ny, (unsigned int)nvel_tiles);
  dim3 block(GK_CLESS_2X2V_THREADS);
  assert(
    inp->collless_type == GKYL_GK_COLLISIONLESS_ES ||
    inp->collless_type == GKYL_GK_COLLISIONLESS_ES_NO_BY
  );
  if (inp->collless_type == GKYL_GK_COLLISIONLESS_ES_NO_BY) {
    gk_cless_fused_2x2v_x_ker<true><<<grid, block, 0, gkyl_cu_active_stream()>>>(A);
    gk_cless_fused_2x2v_y_ker<true><<<grid, block, 0, gkyl_cu_active_stream()>>>(A);
    gk_cless_fused_2x2v_vp_vol_ker<true><<<grid, block, 0, gkyl_cu_active_stream()>>>(A);
  } else {
    gk_cless_fused_2x2v_x_ker<false><<<grid, block, 0, gkyl_cu_active_stream()>>>(A);
    gk_cless_fused_2x2v_y_ker<false><<<grid, block, 0, gkyl_cu_active_stream()>>>(A);
    gk_cless_fused_2x2v_vp_vol_ker<false><<<grid, block, 0, gkyl_cu_active_stream()>>>(A);
  }
  gkyl_cu_check_capture(cudaGetLastError());
}

extern "C" void
gkyl_gk_collisionless_fused_2x2v_bflux_cu(
  const struct gkyl_gk_collisionless_fused_2x2v_bflux_inp *inp, const struct gkyl_array *phi,
  const struct gkyl_array *fin_skin, const struct gkyl_array *fin_ghost, struct gkyl_array *rhs_out,
  struct gkyl_array *flux_copy_out
)
{
  if (inp->ghost_r.volume <= 0 || inp->skin_r.volume <= 0) {
    return;
  }
  assert(inp->dir == 0 || inp->dir == 1);

  using namespace gk_cless_2x2v_inl;

  gk_cless_fused_2x2v_bflux_args B = {};
  B.phi = (const double *)phi->data;
  B.bmag = (const double *)inp->gk_geom->geo_corn.bmag->data;
  B.dgs = (const struct gkyl_dg_surf_geom *)inp->dg_geom->surf_geom[inp->dir]->data;
  B.gkdgs = (const struct gkyl_gk_dg_surf_geom *)inp->gk_dg_geom->surf_geom[inp->dir]->data;
  B.dgs_ncomp = (int)(inp->dg_geom->surf_geom[inp->dir]->esznc / sizeof(struct gkyl_dg_surf_geom));
  B.gkdgs_ncomp =
    (int)(inp->gk_dg_geom->surf_geom[inp->dir]->esznc / sizeof(struct gkyl_gk_dg_surf_geom));

  B.vmap = (const double *)inp->vel_map->vmap->data;
  B.vmap_sq = (const double *)inp->vel_map->vmap_sq->data;
  B.vmap_ncomp = (int)inp->vel_map->vmap->ncomp;
  B.vmap_sq_ncomp = (int)inp->vel_map->vmap_sq->ncomp;

  B.fin_skin = (const double *)fin_skin->data;
  B.fin_ghost = (const double *)fin_ghost->data;
  B.rhs_out = (double *)rhs_out->data;
  B.flux_copy_out = flux_copy_out ? (double *)flux_copy_out->data : nullptr;

  B.conf_r = pack_ridx2(inp->conf_range);
  B.dgg_r = pack_ridx2(inp->dg_geom->range);
  B.gkdgg_r = pack_ridx2(inp->gk_dg_geom->range);
  B.vel_r = pack_ridx2(inp->vel_map->local_vel);
  B.phase_ext_r = pack_ridx4(inp->phase_ext_range);
  B.ghost_nosub_r = pack_ridx4(inp->ghost_nosub_r);

  B.ix_skin = inp->skin_r.lower[0];
  B.iy_skin = inp->skin_r.lower[1];
  B.ix_ghost = inp->ghost_r.lower[0];
  B.iy_ghost = inp->ghost_r.lower[1];
  B.vp_lo = inp->skin_r.lower[2];
  B.mu_lo = inp->skin_r.lower[3];
  B.nvpar = inp->skin_r.upper[2] - inp->skin_r.lower[2] + 1;
  B.nmu = inp->skin_r.upper[3] - inp->skin_r.lower[3] + 1;

  for (int d = 0; d < 4; ++d) {
    B.dx[d] = inp->phase_grid.dx[d];
  }
  B.q = inp->charge;
  B.m = inp->mass;
  B.dir = (uint8_t)inp->dir;
  B.upper_edge = (inp->edge == GKYL_UPPER_EDGE) ? 1u : 0u;
  B.overwrite_rhs = inp->overwrite_rhs ? 1u : 0u;
  B.fin_ghost_uses_nosub = inp->fin_ghost_uses_nosub ? 1u : 0u;

  const long nxs = (long)inp->skin_r.upper[0] - (long)inp->skin_r.lower[0] + 1;
  const long nys = (long)inp->skin_r.upper[1] - (long)inp->skin_r.lower[1] + 1;
  const long nvel = (long)B.nvpar * (long)B.nmu;
  const long nvel_tiles = (nvel + GK_CLESS_2X2V_THREADS - 1) / GK_CLESS_2X2V_THREADS;
  assert(
    nxs > 0 && nxs <= 2147483647L && nys > 0 && nys <= 65535L && nvel_tiles > 0 &&
    nvel_tiles <= 65535L
  );

  dim3 grid((unsigned int)nxs, (unsigned int)nys, (unsigned int)nvel_tiles);
  assert(
    inp->collless_type == GKYL_GK_COLLISIONLESS_ES ||
    inp->collless_type == GKYL_GK_COLLISIONLESS_ES_NO_BY
  );
  if (inp->collless_type == GKYL_GK_COLLISIONLESS_ES_NO_BY) {
    gk_cless_fused_2x2v_bflux_ker<true>
      <<<grid, GK_CLESS_2X2V_THREADS, 0, gkyl_cu_active_stream()>>>(B);
  } else {
    gk_cless_fused_2x2v_bflux_ker<false>
      <<<grid, GK_CLESS_2X2V_THREADS, 0, gkyl_cu_active_stream()>>>(B);
  }
  gkyl_cu_check_capture(cudaGetLastError());
}
