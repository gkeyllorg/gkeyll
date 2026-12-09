/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) hyper_dg fast path for the gyrokinetic anomalous-diffusion
// equation in 2x2v serendipity p1. The stock hyper_dg kernel reaches vol_term/surf_term/
// boundary_surf_term through function pointers; nvlink bounds that indirect call's stack by every
// compatible address-taken function of the library. Here the canonical generated kernels are
// embedded in a private namespace and called directly, so the kernel stack is bounded only by
// them (STACK:0 LOCAL:0 on sm_80 and sm_120).
//
// This mirrors hyper_dg_cu.cu exactly: volume term (additive cflrate), interior surface term in
// the (+1,0) direction, and the zero-flux/local boundary surface at the domain edges.

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_gk_anomalous_diffusion.h>
#include <gkyl_gk_anomalous_diffusion_kernels.h>
#include <gkyl_gk_anomalous_diffusion_struct_priv.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
}

// Identity of an anomalous-diffusion equation object (declared in gkyl_gk_anomalous_diffusion_priv.h).
extern "C" void gkyl_gk_anomalous_diffusion_free(const struct gkyl_ref_count *ref);

// The generated kernels are included verbatim in a private namespace. Their own include of the
// kernels header is skipped by the pragma-once guard (it was included above in extern "C"), so
// their definitions stay namespace-scoped and do not collide with the library copies at link time.
#define gk_anomalous_diffusion_vol_2x2v_ser_p1 gkad_gkad_vol_2x2v_ser_p1
#define gk_anomalous_diffusion_surfx_2x2v_ser_p1 gkad_gkad_surfx_2x2v_ser_p1
#define gk_anomalous_diffusion_boundary_surfx_lower_zero_flux_2x2v_ser_p1 \
  gkad_gkad_bflux_lower_zero_2x2v_ser_p1
#define gk_anomalous_diffusion_boundary_surfx_lower_bound_local_2x2v_ser_p1 \
  gkad_gkad_bflux_lower_local_2x2v_ser_p1
#define gk_anomalous_diffusion_boundary_surfx_upper_zero_flux_2x2v_ser_p1 \
  gkad_gkad_bflux_upper_zero_2x2v_ser_p1
#define gk_anomalous_diffusion_boundary_surfx_upper_bound_local_2x2v_ser_p1 \
  gkad_gkad_bflux_upper_local_2x2v_ser_p1

#pragma nv_diag_suppress 177
namespace gk_anom_diff_fast_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/gk_anomalous_diffusion/gk_anomalous_diffusion_vol_2x2v_ser_p1.c"
#include "../ker/gk_anomalous_diffusion/gk_anomalous_diffusion_surfx_2x2v_ser_p1.c"
#include "../ker/gk_anomalous_diffusion/gk_anomalous_diffusion_boundary_surfx_2x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gk_anom_diff_fast_inl

#undef gk_anomalous_diffusion_vol_2x2v_ser_p1
#undef gk_anomalous_diffusion_surfx_2x2v_ser_p1
#undef gk_anomalous_diffusion_boundary_surfx_lower_zero_flux_2x2v_ser_p1
#undef gk_anomalous_diffusion_boundary_surfx_lower_bound_local_2x2v_ser_p1
#undef gk_anomalous_diffusion_boundary_surfx_upper_zero_flux_2x2v_ser_p1
#undef gk_anomalous_diffusion_boundary_surfx_upper_bound_local_2x2v_ser_p1

namespace
{

constexpr int GKAD_ND = 4;
constexpr int GKAD_CDIM = 2;
constexpr int GKAD_PDIM = 4;
constexpr int GKAD_NB = 24;
constexpr int GKAD_THREADS = 128;

__device__ __forceinline__ void
gkad_inv_idx(const struct gkyl_range *r, unsigned long loc, int *idx)
{
  unsigned long n = loc;
#pragma unroll
  for (int i = 1; i <= GKAD_ND; i++) {
    const unsigned long iac = (unsigned long)r->iac[i];
    const unsigned long quot = n / iac;
    n = n % iac;
    idx[i - 1] = (int)quot + r->lower[i - 1];
  }
}

__device__ __forceinline__ long
gkad_range_idx(const struct gkyl_range *r, const int *idx)
{
  long lin = r->ac[0];
#pragma unroll
  for (int d = 0; d < GKAD_ND; d++) {
    lin += r->ac[d + 1] * (long)idx[d];
  }
  return lin;
}

__device__ __forceinline__ long
gkad_conf_idx(const struct gkyl_range *r, int i0, int i1)
{
  return r->ac[0] + r->ac[1] * (long)i0 + r->ac[2] * (long)i1;
}

__device__ __forceinline__ void
gkad_center(const struct gkyl_rect_grid *grid, const int *idx, double *xc)
{
#pragma unroll
  for (int d = 0; d < GKAD_ND; d++) {
    xc[d] = grid->lower[d] + ((double)idx[d] - 0.5) * grid->dx[d];
  }
}

// True iff the constructor would have selected the zero-flux/recovery flavour of the boundary
// kernel for this boundary condition (gk_anomalous_diffusion.c).
__host__ __device__ __forceinline__ bool
gkad_zeroflux_kind(enum gkyl_gyrokinetic_bc_type bc)
{
  return bc == GKYL_BC_GK_SKIP || bc == GKYL_BC_GK_SPECIES_PERIODIC ||
         bc == GKYL_BC_GK_SPECIES_ZERO_FLUX || bc == GKYL_BC_GK_SPECIES_ABSORB ||
         bc == GKYL_BC_GK_SPECIES_FIXED_FUNC;
}

__global__ static void
gkad_negate_rhs_ker(const struct gkyl_range update_range, struct gkyl_array *rhs)
{
  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < (unsigned long)update_range.volume;
       tid += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    int idxc[GKAD_ND];
    gkad_inv_idx(&update_range, tid, idxc);
    const long linc = gkad_range_idx(&update_range, idxc);
    double *out = (double *)gkyl_array_fetch(rhs, linc);
#pragma unroll
    for (int k = 0; k < GKAD_NB; ++k) {
      out[k] = -out[k];
    }
  }
}

__global__ static void
gkad_fast_cu_ker(
  const struct gk_anomalous_diffusion *gkad, const struct gkyl_rect_grid grid,
  const struct gkyl_range update_range, const struct gkyl_array *fIn, struct gkyl_array *cflrate,
  struct gkyl_array *rhs, bool update_vol, bool run_surf, bool zf_lower, bool zf_upper,
  bool lower_zero_flux_bc, bool upper_zero_flux_bc, int x_step
)
{
  namespace inl = gk_anom_diff_fast_inl;
  const struct gkyl_range *cr = &gkad->conf_range;
  const double *dx = grid.dx;

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < (unsigned long)update_range.volume;
       tid += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    int idxc[GKAD_ND];
    gkad_inv_idx(&update_range, tid, idxc);
    double xcc[GKAD_ND];
    gkad_center(&grid, idxc, xcc);
    const long linc = gkad_range_idx(&update_range, idxc);
    const long cidx_c = gkad_conf_idx(cr, idxc[0], idxc[1]);

    if (update_vol) {
      const double *nu_c = (const double *)gkyl_array_cfetch(gkad->auxfields.nu, cidx_c);
      const double *jinv_c =
        (const double *)gkyl_array_cfetch(gkad->auxfields.jacobgeo_inv, cidx_c);
      const double cflr = inl::gkad_gkad_vol_2x2v_ser_p1(
        xcc, dx, nu_c, jinv_c, (const double *)gkyl_array_cfetch(fIn, linc),
        (double *)gkyl_array_fetch(rhs, linc)
      );
      double *cflrate_d = (double *)gkyl_array_fetch(cflrate, linc);
      cflrate_d[0] += cflr;
    }

    if (!run_surf) {
      continue;
    }

    // dg_updater_gk_anomalous_diffusion registers exactly one update direction: x.
    // Match hyper_dg_cu.cu: zero_flux_flags[0] / [ND] gate boundary_surf vs interior surf,
    // while bc_x_lower / bc_x_upper select zero_flux vs bound_local inside boundary_surf.
    const bool is_lo = zf_lower && idxc[0] == update_range.lower[0];
    const bool is_up = zf_upper && idxc[0] == update_range.upper[0];

    if (is_lo || is_up) {
      const int edge = is_lo ? -1 : 1;
      // Match hyper_dg_cu.cu: idxc is idxSkin, idxe = idxc - edge * x_step is idxEdge.
      int idxe[GKAD_ND];
#pragma unroll
      for (int d = 0; d < GKAD_ND; d++) {
        idxe[d] = idxc[d];
      }
      idxe[0] = idxc[0] - edge * x_step;
      const long line = gkad_range_idx(&update_range, idxe);
      const long cidx_e = gkad_conf_idx(cr, idxe[0], idxe[1]);

      const double *nu_e = (const double *)gkyl_array_cfetch(gkad->auxfields.nu, cidx_e);
      const double *nu_s = (const double *)gkyl_array_cfetch(gkad->auxfields.nu, cidx_c);
      const double *jinv_e =
        (const double *)gkyl_array_cfetch(gkad->auxfields.jacobgeo_inv, cidx_e);
      const double *jinv_s =
        (const double *)gkyl_array_cfetch(gkad->auxfields.jacobgeo_inv, cidx_c);
      const double *Jf_e = (const double *)gkyl_array_cfetch(fIn, line);
      const double *Jf_s = (const double *)gkyl_array_cfetch(fIn, linc);
      double *out = (double *)gkyl_array_fetch(rhs, linc);

      if (edge == -1) {
        if (lower_zero_flux_bc) {
          inl::gkad_gkad_bflux_lower_zero_2x2v_ser_p1(
            xcc, dx, nu_e, nu_s, jinv_e, jinv_s, edge, Jf_e, Jf_s, out
          );
        } else {
          inl::gkad_gkad_bflux_lower_local_2x2v_ser_p1(
            xcc, dx, nu_e, nu_s, jinv_e, jinv_s, edge, Jf_e, Jf_s, out
          );
        }
      } else {
        if (upper_zero_flux_bc) {
          inl::gkad_gkad_bflux_upper_zero_2x2v_ser_p1(
            xcc, dx, nu_e, nu_s, jinv_e, jinv_s, edge, Jf_e, Jf_s, out
          );
        } else {
          inl::gkad_gkad_bflux_upper_local_2x2v_ser_p1(
            xcc, dx, nu_e, nu_s, jinv_e, jinv_s, edge, Jf_e, Jf_s, out
          );
        }
      }
      double *cflrate_d = (double *)gkyl_array_fetch(cflrate, linc);
      cflrate_d[0] += 0.0; // The boundary surface kernels contribute no CFL rate.
    } else {
      int idxl[GKAD_ND], idxr[GKAD_ND];
#pragma unroll
      for (int d = 0; d < GKAD_ND; d++) {
        idxl[d] = idxc[d];
        idxr[d] = idxc[d];
      }
      idxl[0] -= x_step;
      idxr[0] += x_step;
      double xcl[GKAD_ND], xcr[GKAD_ND];
      gkad_center(&grid, idxl, xcl);
      gkad_center(&grid, idxr, xcr);
      const long linl = gkad_range_idx(&update_range, idxl);
      const long linr = gkad_range_idx(&update_range, idxr);
      const long cidx_l = gkad_conf_idx(cr, idxl[0], idxl[1]);
      const long cidx_r = gkad_conf_idx(cr, idxr[0], idxr[1]);

      const double *nu_l = (const double *)gkyl_array_cfetch(gkad->auxfields.nu, cidx_l);
      const double *nu_c = (const double *)gkyl_array_cfetch(gkad->auxfields.nu, cidx_c);
      const double *nu_r = (const double *)gkyl_array_cfetch(gkad->auxfields.nu, cidx_r);
      const double *jinv_l =
        (const double *)gkyl_array_cfetch(gkad->auxfields.jacobgeo_inv, cidx_l);
      const double *jinv_c =
        (const double *)gkyl_array_cfetch(gkad->auxfields.jacobgeo_inv, cidx_c);
      const double *jinv_r =
        (const double *)gkyl_array_cfetch(gkad->auxfields.jacobgeo_inv, cidx_r);
      const double *Jf_l = (const double *)gkyl_array_cfetch(fIn, linl);
      const double *Jf_c = (const double *)gkyl_array_cfetch(fIn, linc);
      const double *Jf_r = (const double *)gkyl_array_cfetch(fIn, linr);
      double *out = (double *)gkyl_array_fetch(rhs, linc);

      // The stock surf wrapper passes the center-cell coordinate as wc.
      inl::gkad_gkad_surfx_2x2v_ser_p1(
        xcc, dx, nu_l, nu_c, nu_r, jinv_l, jinv_c, jinv_r, Jf_l, Jf_c, Jf_r, out
      );
      double *cflrate_d = (double *)gkyl_array_fetch(cflrate, linc);
      cflrate_d[0] += 0.0; // The surface kernels contribute no CFL rate.
    }
  }
}

bool
gkad_eqn_supported(const struct gkyl_dg_eqn *eqn)
{
  if (eqn == nullptr || eqn->ref_count.free != gkyl_gk_anomalous_diffusion_free ||
      !GKYL_IS_CU_ALLOC(eqn->flags)) {
    return false;
  }
  const struct gk_anomalous_diffusion *gkad = container_of(eqn, struct gk_anomalous_diffusion, eqn);
  return gkad->cbasis_type == GKYL_BASIS_MODAL_SERENDIPITY && gkad->poly_order == 1 &&
         gkad->cdim == GKAD_CDIM && gkad->pdim == GKAD_PDIM && gkad->num_basis == GKAD_NB &&
         gkad->auxfields.nu != nullptr && gkad->auxfields.jacobgeo_inv != nullptr;
}

} // namespace

extern "C" bool
gkyl_gk_anomalous_diffusion_is_fast_cu(const struct gkyl_dg_eqn *eqn)
{
  return gkad_eqn_supported(eqn);
}

extern "C" bool
gkyl_gk_anomalous_diffusion_try_fast_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (up == nullptr || update_range == nullptr || fIn == nullptr || cflrate == nullptr ||
      rhs == nullptr) {
    return false;
  }
  if (up->num_up_dirs != 1 || up->update_dirs[0] != 0 || !gkad_eqn_supported(up->equation)) {
    return false;
  }
  if (update_range->volume <= 0) {
    return true; // Empty range: clean no-op.
  }
  const long nblk = (update_range->volume + GKAD_THREADS - 1) / GKAD_THREADS;
  const int nblocks = nblk > 65535 ? 65535 : (int)nblk;
  if (nblocks <= 0 || GKAD_THREADS <= 0) {
    return true;
  }

  const struct gk_anomalous_diffusion *gkad =
    container_of(up->equation, struct gk_anomalous_diffusion, eqn);
  const struct gk_anomalous_diffusion *gkad_dev =
    (const struct gk_anomalous_diffusion *)up->equation->on_dev;
  const bool zf_lower = up->zero_flux_flags[0] != 0;
  const bool zf_upper = up->zero_flux_flags[GKAD_ND] != 0;
  const bool lower_zero_flux_bc = gkad_zeroflux_kind(gkad->bc_x_lower);
  const bool upper_zero_flux_bc = gkad_zeroflux_kind(gkad->bc_x_upper);

  const bool both_singleton = zf_lower && zf_upper &&
                              (update_range->lower[0] == update_range->upper[0]);
  if (!both_singleton) {
    gkad_fast_cu_ker<<<nblocks, GKAD_THREADS, 0, gkyl_cu_active_stream()>>>(
      gkad_dev, up->grid, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev,
      up->update_vol_term != 0, true, zf_lower, zf_upper, lower_zero_flux_bc, upper_zero_flux_bc, 1
    );
  } else if (lower_zero_flux_bc && upper_zero_flux_bc) {
    // Both sides are physical zero-flux: B(-1,skin,skin) + B(+1,skin,skin) - S(skin,skin,skin) = 0.
    if (up->update_vol_term != 0) {
      gkad_fast_cu_ker<<<nblocks, GKAD_THREADS, 0, gkyl_cu_active_stream()>>>(
        gkad_dev, up->grid, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev, true, false,
        false, false, true, true, 0
      );
    }
  } else {
    // At least one side uses bound_local (e.g. COPY): run volume update, then exact canonical
    // inclusion-exclusion B(-1,skin,skin) + B(+1,skin,skin) - S(skin,skin,skin) with x_step = 0.
    if (up->update_vol_term != 0) {
      gkad_fast_cu_ker<<<nblocks, GKAD_THREADS, 0, gkyl_cu_active_stream()>>>(
        gkad_dev, up->grid, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev, true, false,
        false, false, lower_zero_flux_bc, upper_zero_flux_bc, 0
      );
    }
    gkad_negate_rhs_ker<<<nblocks, GKAD_THREADS, 0, gkyl_cu_active_stream()>>>(
      *update_range, rhs->on_dev
    );
    gkad_fast_cu_ker<<<nblocks, GKAD_THREADS, 0, gkyl_cu_active_stream()>>>(
      gkad_dev, up->grid, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev, false, true,
      false, false, lower_zero_flux_bc, upper_zero_flux_bc, 0
    );
    gkad_negate_rhs_ker<<<nblocks, GKAD_THREADS, 0, gkyl_cu_active_stream()>>>(
      *update_range, rhs->on_dev
    );
    gkad_fast_cu_ker<<<nblocks, GKAD_THREADS, 0, gkyl_cu_active_stream()>>>(
      gkad_dev, up->grid, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev, false, true,
      true, false, lower_zero_flux_bc, upper_zero_flux_bc, 0
    );
    gkad_fast_cu_ker<<<nblocks, GKAD_THREADS, 0, gkyl_cu_active_stream()>>>(
      gkad_dev, up->grid, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev, false, true,
      false, true, lower_zero_flux_bc, upper_zero_flux_bc, 0
    );
  }
  return true;
}
