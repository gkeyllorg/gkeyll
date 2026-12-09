#pragma once

// CUDA-only (-rdc=false) inlined 1x2v p1 collisionless cell evaluator shared by
// gk_collisionless_fused_1x2v_cu.cu and dg_updater_lbo_gyrokinetic_1x2v_cu.cu.
// Inlines the exact generated 1x2v_ser_p1 Maxima kernels so discrete DG math and
// USE_STRICT_FP=1 rounding match stock CPU/GPU identically with STACK:0, LOCAL:0.

#ifdef __CUDACC__

#include <math.h>
#include <stdint.h>

extern "C" {
#include <gkyl_dg_geom.h>
#include <gkyl_dg_gyrokinetic_kernels.h>
#include <gkyl_gk_collisionless_flux_kernels.h>
#include <gkyl_gk_dg_geom.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

#pragma nv_diag_suppress 177, 550
namespace
{
namespace gk_cless_1x2v_inl
{

#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__

#include "../ker/dg_gyrokinetic/dg_gyrokinetic_vol_1x2v_ser_p1.c"
#include "../ker/gk_collisionless_flux/gk_collisionless_flux_surfx_1x2v_ser_p1.c"
#include "../ker/gk_collisionless_flux/gk_collisionless_flux_edge_surfx_1x2v_ser_p1.c"
#include "../ker/gk_collisionless_flux/gk_collisionless_flux_surfvpar_1x2v_ser_p1.c"

// Separate sub-namespaces avoid redefinition of gkyl_basis_gkhyb_1x2v_p1_upwind_quad_to_modal.h
// (which has no include guard and already declares its helpers `static inline`).
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__
namespace ns_sx
{
#include "../ker/dg_gyrokinetic/dg_gyrokinetic_surfx_1x2v_ser_p1.c"
}
namespace ns_bsx
{
#include "../ker/dg_gyrokinetic/dg_gyrokinetic_boundary_surfx_1x2v_ser_p1.c"
}
namespace ns_svp
{
#include "../ker/dg_gyrokinetic/dg_gyrokinetic_surfvpar_1x2v_ser_p1.c"
}
namespace ns_bsvp
{
#include "../ker/dg_gyrokinetic/dg_gyrokinetic_boundary_surfvpar_1x2v_ser_p1.c"
}

#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__

// Flat 1D, 2D, and 3D linear-index descriptors copied by value in kernel arguments.
struct gk_ridx1_desc {
  long ac[2];
};

struct gk_ridx2_desc {
  long ac[3];
};

struct gk_ridx3_desc {
  long ac[4];
};

__device__ __forceinline__ static long
eval_ridx1(const gk_ridx1_desc &r, int iz)
{
  return r.ac[0] + (long)iz * r.ac[1];
}

__device__ __forceinline__ static long
eval_ridx2(const gk_ridx2_desc &r, int ivp, int imu)
{
  return r.ac[0] + (long)ivp * r.ac[1] + (long)imu * r.ac[2];
}

__device__ __forceinline__ static long
eval_ridx3(const gk_ridx3_desc &r, int iz, int ivp, int imu)
{
  return r.ac[0] + (long)iz * r.ac[1] + (long)ivp * r.ac[2] + (long)imu * r.ac[3];
}

static inline gk_ridx1_desc
pack_ridx1(const struct gkyl_range &r)
{
  gk_ridx1_desc d;
  d.ac[0] = r.ac[0];
  d.ac[1] = r.ac[1];
  return d;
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

static inline gk_ridx3_desc
pack_ridx3(const struct gkyl_range &r)
{
  gk_ridx3_desc d;
  for (int i = 0; i < 4; ++i) {
    d.ac[i] = r.ac[i];
  }
  return d;
}

// Per-conf-cell cached geometry and field values for 1x2v collisionless evaluation.
struct gk_cless_1x2v_conf_cache {
  double phi_c[2];
  double phi_r[2];
  double bmag_c[2];
  double bmag_r[2];
  double dcbB_c[6];
  double B3B_c[2];
  double biJB_c[6];
  struct gkyl_dg_surf_geom dgs_lo;
  struct gkyl_dg_surf_geom dgs_hi;
  struct gkyl_gk_dg_surf_geom gkdgs_lo;
  struct gkyl_gk_dg_surf_geom gkdgs_hi;
  struct gkyl_dg_vol_geom dgv_c[2];
  struct gkyl_gk_dg_vol_geom gkdgv_c[2];
};

// Flat argument subset for 1x2v collisionless evaluation.
struct gk_cless_1x2v_dev_args {
  const double *phi;
  const double *bmag;
  const double *dcbB;
  const double *B3B;
  const double *biJB;
  const struct gkyl_dg_surf_geom *dgs;
  const struct gkyl_gk_dg_surf_geom *gkdgs;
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

  gk_ridx1_desc conf_r;
  gk_ridx1_desc dgg_r;
  gk_ridx1_desc gkdgg_r;
  gk_ridx2_desc vel_r;
  gk_ridx3_desc phase_r;

  int lo[3];
  int up[3];
  double dx[3];
  double q;
  double m;
  double scale_fac;
  uint8_t zero_flux_lo;
  uint8_t zero_flux_up;
  uint8_t phys_upper_z;
};

__device__ __forceinline__ static void
load_conf_cache(const gk_cless_1x2v_dev_args &C, int iz, gk_cless_1x2v_conf_cache &sc)
{
  const long cid_c = eval_ridx1(C.conf_r, iz);
  const long cid_r = (iz < C.up[0]) ? eval_ridx1(C.conf_r, iz + 1) : cid_c;

  sc.phi_c[0] = C.phi[cid_c * 2L + 0];
  sc.phi_c[1] = C.phi[cid_c * 2L + 1];
  sc.phi_r[0] = C.phi[cid_r * 2L + 0];
  sc.phi_r[1] = C.phi[cid_r * 2L + 1];

  sc.bmag_c[0] = C.bmag[cid_c * 2L + 0];
  sc.bmag_c[1] = C.bmag[cid_c * 2L + 1];
  sc.bmag_r[0] = C.bmag[cid_r * 2L + 0];
  sc.bmag_r[1] = C.bmag[cid_r * 2L + 1];

#pragma unroll
  for (int k = 0; k < 6; ++k) {
    sc.dcbB_c[k] = C.dcbB[cid_c * 6L + k];
    sc.biJB_c[k] = C.biJB[cid_c * 6L + k];
  }
  sc.B3B_c[0] = C.B3B[cid_c * 2L + 0];
  sc.B3B_c[1] = C.B3B[cid_c * 2L + 1];

  const long dgg_c = eval_ridx1(C.dgg_r, iz);
  const long dgg_r = eval_ridx1(C.dgg_r, iz + 1);
  const long gkdgg_c = eval_ridx1(C.gkdgg_r, iz);
  const long gkdgg_r = eval_ridx1(C.gkdgg_r, iz + 1);

  sc.dgs_lo = C.dgs[dgg_c * (long)C.dgs_ncomp];
  sc.dgs_hi = C.dgs[dgg_r * (long)C.dgs_ncomp];
  sc.gkdgs_lo = C.gkdgs[gkdgg_c * (long)C.gkdgs_ncomp];
  sc.gkdgs_hi = C.gkdgs[gkdgg_r * (long)C.gkdgs_ncomp];

  sc.dgv_c[0] = C.dgv[dgg_c * (long)C.dgv_ncomp + 0];
  sc.dgv_c[1] = C.dgv[dgg_c * (long)C.dgv_ncomp + 1];
  sc.gkdgv_c[0] = C.gkdgv[gkdgg_c * (long)C.gkdgv_ncomp + 0];
  sc.gkdgv_c[1] = C.gkdgv[gkdgg_c * (long)C.gkdgv_ncomp + 1];
}

// Evaluates exact 1x2v p1 collisionless RHS increment into `out[12]` (caller zero-initializes)
// and returns the updated CFL rate starting from `cfl_init`.
__device__ __forceinline__ static double
eval_cell(
  const gk_cless_1x2v_dev_args &C, const gk_cless_1x2v_conf_cache &sc, const double *fin_d, int iz,
  int ivp, int imu, double cfl_init, double out[12]
)
{
  const long pid_c = eval_ridx3(C.phase_r, iz, ivp, imu);
  const long pid_zl = pid_c - C.phase_r.ac[1];
  const long pid_zr = pid_c + C.phase_r.ac[1];
  const long vid_c = eval_ridx2(C.vel_r, ivp, imu);

  const double *fC = fin_d + pid_c * 12L;
  const double *fZL = fin_d + pid_zl * 12L;
  const double *fZR = fin_d + pid_zr * 12L;

  const double *vm_c = C.vmap + vid_c * (long)C.vmap_ncomp;
  const double *vmsq_c = C.vmap_sq + vid_c * (long)C.vmap_sq_ncomp;
  const double *vp_c = C.vmap_prime + vid_c * (long)C.vmap_prime_ncomp;

  double flux_lo[10] = {0.0};
  double flux_up[10] = {0.0};
  double cfl = cfl_init;

  // 1. Conf lower face (iz-1 | iz) — always evaluated for CFL, matching stock flux_surf_conf.
  cfl += gk_cless_1x2v_inl::gk_collisionless_flux_surfx_1x2v_ser_p1(
    nullptr, C.dx, vm_c, vmsq_c, C.q, C.m, &sc.dgs_lo, &sc.gkdgs_lo, sc.bmag_c, nullptr, nullptr,
    sc.phi_c, fZL, fC, flux_lo
  );

  // 2. Conf upper face (iz | iz+1).
  if (iz == C.up[0]) {
    double cfl_edge = gk_cless_1x2v_inl::gk_collisionless_flux_edge_surfx_1x2v_ser_p1(
      nullptr, C.dx, vm_c, vmsq_c, C.q, C.m, &sc.dgs_hi, &sc.gkdgs_hi, sc.bmag_c, nullptr, nullptr,
      sc.phi_c, fC, fZR, flux_up
    );
    if (C.phys_upper_z) {
      cfl = fmax(cfl, cfl_edge);
    }
  } else {
    (void)gk_cless_1x2v_inl::gk_collisionless_flux_surfx_1x2v_ser_p1(
      nullptr, C.dx, vm_c, vmsq_c, C.q, C.m, &sc.dgs_hi, &sc.gkdgs_hi, sc.bmag_r, nullptr, nullptr,
      sc.phi_r, fC, fZR, flux_up
    );
  }

  // 3. Vpar lower face (ivp-1 | ivp) when interior (ivp > lo[1]).
  if (ivp > C.lo[1]) {
    const double *fVL = fin_d + (pid_c - C.phase_r.ac[2]) * 12L;
    const double *vp_l = C.vmap_prime + (vid_c - C.vel_r.ac[1]) * (long)C.vmap_prime_ncomp;
    cfl += gk_cless_1x2v_inl::gk_collisionless_flux_surfvpar_1x2v_ser_p1(
      nullptr, C.dx, vp_l, vp_c, vm_c, vmsq_c, C.q, C.m, sc.dgv_c, sc.gkdgv_c, sc.bmag_c, sc.phi_c,
      fVL, fC, flux_lo
    );
  }

  // 4. Vpar upper face (ivp | ivp+1) when interior (ivp < up[1]).
  // Note: matches stock flux_surf_vpar which evaluates cell (ivp+1)'s lower face using vmap(ivp+1).
  if (ivp < C.up[1]) {
    const double *fVR = fin_d + (pid_c + C.phase_r.ac[2]) * 12L;
    const long vid_r = vid_c + C.vel_r.ac[1];
    const double *vm_r = C.vmap + vid_r * (long)C.vmap_ncomp;
    const double *vmsq_r = C.vmap_sq + vid_r * (long)C.vmap_sq_ncomp;
    const double *vp_r = C.vmap_prime + vid_r * (long)C.vmap_prime_ncomp;
    (void)gk_cless_1x2v_inl::gk_collisionless_flux_surfvpar_1x2v_ser_p1(
      nullptr, C.dx, vp_c, vp_r, vm_r, vmsq_r, C.q, C.m, sc.dgv_c, sc.gkdgv_c, sc.bmag_c, sc.phi_c,
      fC, fVR, flux_up
    );
  }

  // 5. Volume term.
  (void)gk_cless_1x2v_inl::dg_gyrokinetic_vol_1x2v_ser_p1(
    nullptr, C.dx, vm_c, vmsq_c, C.q, C.m, sc.bmag_c, sc.phi_c, sc.dcbB_c, sc.B3B_c, sc.biJB_c, fC,
    out
  );

  // 6. Conf surface update (honoring zero-flux boundaries).
  if (iz == C.lo[0] && C.zero_flux_lo) {
    (void)ns_bsx::dg_gyrokinetic_boundary_surfx_1x2v_ser_p1(
      nullptr, C.dx, nullptr, nullptr, flux_up, flux_lo, -1, out
    );
  } else if (iz == C.up[0] && C.zero_flux_up) {
    (void)ns_bsx::dg_gyrokinetic_boundary_surfx_1x2v_ser_p1(
      nullptr, C.dx, nullptr, nullptr, flux_up, flux_lo, 1, out
    );
  } else {
    (void)ns_sx::dg_gyrokinetic_surfx_1x2v_ser_p1(
      nullptr, C.dx, nullptr, nullptr, nullptr, flux_lo, flux_up, out
    );
  }

  // 7. Vpar surface update (always zero-flux at velocity boundaries, nvpar >= 2).
  if (ivp == C.lo[1]) {
    (void)ns_bsvp::dg_gyrokinetic_boundary_surfvpar_1x2v_ser_p1(
      nullptr, C.dx, nullptr, nullptr, flux_up, flux_lo, -1, out
    );
  } else if (ivp == C.up[1]) {
    (void)ns_bsvp::dg_gyrokinetic_boundary_surfvpar_1x2v_ser_p1(
      nullptr, C.dx, nullptr, nullptr, flux_up, flux_lo, 1, out
    );
  } else {
    (void)ns_svp::dg_gyrokinetic_surfvpar_1x2v_ser_p1(
      nullptr, C.dx, nullptr, nullptr, nullptr, flux_lo, flux_up, out
    );
  }

  return cfl;
}

__device__ __forceinline__ static void
atomic_max_double(double *addr, double val)
{
  if (!(val > 0.0)) {
    return;
  }
  unsigned long long *addr_ull = reinterpret_cast<unsigned long long *>(addr);
  unsigned long long old_ull = *addr_ull;
  while (__longlong_as_double((long long)old_ull) < val) {
    unsigned long long assumed = old_ull;
    old_ull = atomicCAS(addr_ull, assumed, (unsigned long long)__double_as_longlong(val));
    if (assumed == old_ull) {
      break;
    }
  }
}

} // namespace gk_cless_1x2v_inl
} // namespace

#endif // __CUDACC__
