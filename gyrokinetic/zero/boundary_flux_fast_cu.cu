/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) boundary-flux fast path for the gyrokinetic equation.
//
// The stock boundary-flux kernel (boundary_flux_cu.cu and the specialized
// dg_gyrokinetic_cu.cu launcher) reaches the per-equation boundary_diag_term through a function
// pointer. nvlink bounds the stack of that indirect call by every address-taken function of the
// library with compatible parameter widths, which is what inflates the launched stack of the
// sheath runs. Here the concrete generated boundary-surface kernel is called directly, so the
// stack is bounded only by what that kernel touches (STACK:0 LOCAL:0 on sm_80 and sm_120).
//
// The generated kernels below are the canonical dg_gyrokinetic boundary-surface kernels. They are
// included with their symbols renamed so that this translation unit carries its own private copy
// (self-contained, no cross-TU device calls) and does not collide at link time with the copies in
// gyrokinetic/ker/dg_gyrokinetic/.

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_boundary_flux.h>
#include <gkyl_boundary_flux_priv.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_gyrokinetic.h>
#include <gkyl_dg_gyrokinetic_kernels.h>
#include <gkyl_dg_gyrokinetic_struct_priv.h>
#include <gkyl_dg_vlasov.h>
#include <gkyl_dg_vlasov_struct_priv.h>
#include <gkyl_gk_anomalous_diffusion.h>
#include <gkyl_gk_anomalous_diffusion_kernels.h>
#include <gkyl_gk_anomalous_diffusion_struct_priv.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
#include <gkyl_velocity_map.h>
#include <gkyl_vlasov_kernels.h>
}

// Identity of a gyrokinetic equation object (declared in gkyl_dg_gyrokinetic_priv.h).
extern "C" void gkyl_gyrokinetic_free(const struct gkyl_ref_count *ref);
// Identity of an anomalous-diffusion equation object.
extern "C" void gkyl_gk_anomalous_diffusion_free(const struct gkyl_ref_count *ref);
// Identity of a Vlasov equation object (neutral species in GK sheath+CX).
extern "C" void gkyl_vlasov_free(const struct gkyl_ref_count *ref);

#define dg_gyrokinetic_boundary_surfx_1x2v_ser_p1 gkbf_bflux_surfx_1x2v_ser_p1
#define dg_gyrokinetic_boundary_surfx_2x2v_ser_p1 gkbf_bflux_surfx_2x2v_ser_p1
#define dg_gyrokinetic_boundary_surfy_2x2v_ser_p1 gkbf_bflux_surfy_2x2v_ser_p1
#define dg_gyrokinetic_boundary_surfx_3x2v_ser_p1 gkbf_bflux_surfx_3x2v_ser_p1
#define dg_gyrokinetic_boundary_surfy_3x2v_ser_p1 gkbf_bflux_surfy_3x2v_ser_p1
#define dg_gyrokinetic_boundary_surfz_3x2v_ser_p1 gkbf_bflux_surfz_3x2v_ser_p1

// The generated kernels include private, guard-less gkhyb upwind-quad-to-modal helper headers.
// Give each kernel inclusion its own copies of those helpers so that a TU can embed several
// kernels of the same basis without redefinition.
#define gkhyb_1x2v_p1_xdir_upwind_quad_to_modal gkbf_h1x2v_x_a
#define gkhyb_1x2v_p1_vpardir_upwind_quad_to_modal gkbf_h1x2v_vp_a
#define gkhyb_1x2v_p1_mudir_upwind_quad_to_modal gkbf_h1x2v_mu_a
#include "dg_gyrokinetic/dg_gyrokinetic_boundary_surfx_1x2v_ser_p1.c"
#undef gkhyb_1x2v_p1_xdir_upwind_quad_to_modal
#undef gkhyb_1x2v_p1_vpardir_upwind_quad_to_modal
#undef gkhyb_1x2v_p1_mudir_upwind_quad_to_modal

#define gkhyb_2x2v_p1_xdir_upwind_quad_to_modal gkbf_h2x2v_x_a
#define gkhyb_2x2v_p1_vpardir_upwind_quad_to_modal gkbf_h2x2v_vp_a
#define gkhyb_2x2v_p1_mudir_upwind_quad_to_modal gkbf_h2x2v_mu_a
#include "dg_gyrokinetic/dg_gyrokinetic_boundary_surfx_2x2v_ser_p1.c"
#undef gkhyb_2x2v_p1_xdir_upwind_quad_to_modal
#undef gkhyb_2x2v_p1_vpardir_upwind_quad_to_modal
#undef gkhyb_2x2v_p1_mudir_upwind_quad_to_modal

#define gkhyb_2x2v_p1_xdir_upwind_quad_to_modal gkbf_h2x2v_x_b
#define gkhyb_2x2v_p1_vpardir_upwind_quad_to_modal gkbf_h2x2v_vp_b
#define gkhyb_2x2v_p1_mudir_upwind_quad_to_modal gkbf_h2x2v_mu_b
#include "dg_gyrokinetic/dg_gyrokinetic_boundary_surfy_2x2v_ser_p1.c"
#undef gkhyb_2x2v_p1_xdir_upwind_quad_to_modal
#undef gkhyb_2x2v_p1_vpardir_upwind_quad_to_modal
#undef gkhyb_2x2v_p1_mudir_upwind_quad_to_modal

#define gkhyb_3x2v_p1_xdir_upwind_quad_to_modal gkbf_h3x2v_x_a
#define gkhyb_3x2v_p1_vpardir_upwind_quad_to_modal gkbf_h3x2v_vp_a
#define gkhyb_3x2v_p1_mudir_upwind_quad_to_modal gkbf_h3x2v_mu_a
#include "dg_gyrokinetic/dg_gyrokinetic_boundary_surfx_3x2v_ser_p1.c"
#undef gkhyb_3x2v_p1_xdir_upwind_quad_to_modal
#undef gkhyb_3x2v_p1_vpardir_upwind_quad_to_modal
#undef gkhyb_3x2v_p1_mudir_upwind_quad_to_modal

#define gkhyb_3x2v_p1_xdir_upwind_quad_to_modal gkbf_h3x2v_x_b
#define gkhyb_3x2v_p1_vpardir_upwind_quad_to_modal gkbf_h3x2v_vp_b
#define gkhyb_3x2v_p1_mudir_upwind_quad_to_modal gkbf_h3x2v_mu_b
#include "dg_gyrokinetic/dg_gyrokinetic_boundary_surfy_3x2v_ser_p1.c"
#undef gkhyb_3x2v_p1_xdir_upwind_quad_to_modal
#undef gkhyb_3x2v_p1_vpardir_upwind_quad_to_modal
#undef gkhyb_3x2v_p1_mudir_upwind_quad_to_modal

#define gkhyb_3x2v_p1_xdir_upwind_quad_to_modal gkbf_h3x2v_x_c
#define gkhyb_3x2v_p1_vpardir_upwind_quad_to_modal gkbf_h3x2v_vp_c
#define gkhyb_3x2v_p1_mudir_upwind_quad_to_modal gkbf_h3x2v_mu_c
#include "dg_gyrokinetic/dg_gyrokinetic_boundary_surfz_3x2v_ser_p1.c"
#undef gkhyb_3x2v_p1_xdir_upwind_quad_to_modal
#undef gkhyb_3x2v_p1_vpardir_upwind_quad_to_modal
#undef gkhyb_3x2v_p1_mudir_upwind_quad_to_modal

#undef dg_gyrokinetic_boundary_surfx_1x2v_ser_p1
#undef dg_gyrokinetic_boundary_surfx_2x2v_ser_p1
#undef dg_gyrokinetic_boundary_surfy_2x2v_ser_p1
#undef dg_gyrokinetic_boundary_surfx_3x2v_ser_p1
#undef dg_gyrokinetic_boundary_surfy_3x2v_ser_p1
#undef dg_gyrokinetic_boundary_surfz_3x2v_ser_p1

// Canonical anomalous-diffusion boundary diagnostic kernels, embedded in a private namespace
// exactly as the generated source (the header was already included above in extern "C").
namespace gk_bflux_anom_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "gk_anomalous_diffusion/gk_anomalous_diffusion_boundary_diagx_2x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gk_bflux_anom_inl

// Header-static device copy of 2x3v tensor p=1 Vlasov nod2mod tables + boundary_ho_surf{x,y}
// kernels for neutral species boundary flux in GK sheath+CX runs.
#include <gkyl_vlasov_surf_nod2mod_tables_2x3v_tensor_p1.h>

#define vlasov_boundary_ho_surfx_2x3v_tensor_p1 gkbf_bf_vlasov_boundary_ho_surfx_2x3v_tensor_p1
#define vlasov_boundary_ho_surfy_2x3v_tensor_p1 gkbf_bf_vlasov_boundary_ho_surfy_2x3v_tensor_p1
#undef GKYL_CU_DH
#define GKYL_CU_DH static __device__ __forceinline__
#include "../../vlasov/ker/vlasov/vlasov_boundary_ho_surfx_2x3v_tensor_p1.c"
#include "../../vlasov/ker/vlasov/vlasov_boundary_ho_surfy_2x3v_tensor_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
#undef vlasov_boundary_ho_surfx_2x3v_tensor_p1
#undef vlasov_boundary_ho_surfy_2x3v_tensor_p1

namespace
{

// Replicates the body of the stock gyrokinetic boundary_surf wrapper
// (gkyl_dg_gyrokinetic_priv.h) but calls the concrete surface kernel directly. The generated
// boundary-surface kernels do not read w, so no cell-center buffer is needed (which keeps the
// kernel free of local arrays and its stack at zero).
template <int CDIM, int DIR>
__device__ __forceinline__ void
gk_bflux_call(
  const struct dg_gyrokinetic *dgg, const double *dxv, int edge, long pidx_edge, long pidx_skin,
  long vidx, double *flux_out
)
{
  const double *vmap_edge = (const double *)gkyl_array_cfetch(dgg->vel_map->vmap_prime, vidx);
  const double *vmap_skin = vmap_edge;
  const double *flux_edge = (const double *)gkyl_array_cfetch(dgg->auxfields.flux_surf, pidx_edge);
  const double *flux_skin = (const double *)gkyl_array_cfetch(dgg->auxfields.flux_surf, pidx_skin);

  if constexpr (CDIM == 1 && DIR == 0) {
    gkbf_bflux_surfx_1x2v_ser_p1(
      nullptr, dxv, vmap_edge, vmap_skin, flux_edge, flux_skin, edge, flux_out
    );
  } else if constexpr (CDIM == 2 && DIR == 0) {
    gkbf_bflux_surfx_2x2v_ser_p1(
      nullptr, dxv, vmap_edge, vmap_skin, flux_edge, flux_skin, edge, flux_out
    );
  } else if constexpr (CDIM == 2 && DIR == 1) {
    gkbf_bflux_surfy_2x2v_ser_p1(
      nullptr, dxv, vmap_edge, vmap_skin, flux_edge, flux_skin, edge, flux_out
    );
  } else if constexpr (CDIM == 3 && DIR == 0) {
    gkbf_bflux_surfx_3x2v_ser_p1(
      nullptr, dxv, vmap_edge, vmap_skin, flux_edge, flux_skin, edge, flux_out
    );
  } else if constexpr (CDIM == 3 && DIR == 1) {
    gkbf_bflux_surfy_3x2v_ser_p1(
      nullptr, dxv, vmap_edge, vmap_skin, flux_edge, flux_skin, edge, flux_out
    );
  } else {
    gkbf_bflux_surfz_3x2v_ser_p1(
      nullptr, dxv, vmap_edge, vmap_skin, flux_edge, flux_skin, edge, flux_out
    );
  }
}

template <int CDIM, int DIR>
__global__ static void
gkyl_bflux_fast_cu_ker(
  const struct gkyl_boundary_flux *up, int eqn_idx, const struct gkyl_array *fIn,
  struct gkyl_array *fluxOut
)
{
  constexpr int ND = CDIM + 2;
  const struct dg_gyrokinetic *dgg = container_of(up->eqns[eqn_idx], struct dg_gyrokinetic, eqn);
  const struct gkyl_range *gr = &up->ghost_r;
  const struct gkyl_range *pr = &dgg->phase_range;
  const struct gkyl_range *vr = &dgg->vel_map->local_vel;
  const double *dxv = up->grid.dx;
  const int delta = up->edge == GKYL_LOWER_EDGE ? 1 : -1;
  const int edge = -delta;

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < (unsigned long)gr->volume;
       tid += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    // Decode the compact ghost-range linear index into an index array held as scalars.
    long n = (long)tid;
    int idxg[ND];
#pragma unroll
    for (int i = 1; i <= ND; i++) {
      const long quot = n / gr->iac[i];
      n = n % gr->iac[i];
      idxg[i - 1] = (int)(quot + gr->lower[i - 1]);
    }

    long lin_g = gr->ac[0];
    long pidx_g = pr->ac[0];
    long pidx_s = pr->ac[0];
#pragma unroll
    for (int i = 0; i < ND; i++) {
      lin_g += gr->ac[i + 1] * (long)idxg[i];
      pidx_g += pr->ac[i + 1] * (long)idxg[i];
      pidx_s += pr->ac[i + 1] * (long)(i == DIR ? idxg[i] + delta : idxg[i]);
    }
    const long vidx = vr->ac[0] + vr->ac[1] * (long)idxg[CDIM] + vr->ac[2] * (long)idxg[CDIM + 1];

    double *fluxOut_g = (double *)gkyl_array_fetch(fluxOut, lin_g);
    gk_bflux_call<CDIM, DIR>(dgg, dxv, edge, pidx_s, pidx_g, vidx, fluxOut_g);
  }
}

enum gk_bflux_kind {
  GK_BFLUX_NONE = 0,
  GK_BFLUX_GK,
  GK_BFLUX_ANOM_DIFF,
  GK_BFLUX_VLASOV_2X3V_TRIAD
};

// Classify the equation object eqn for the boundary orientation dir.
gk_bflux_kind
gk_bflux_eqn_kind(const struct gkyl_dg_eqn *eqn, int dir)
{
  if (eqn == nullptr) {
    return GK_BFLUX_NONE;
  }
  if (eqn->ref_count.free == gkyl_gyrokinetic_free) {
    const struct dg_gyrokinetic *dgg = container_of(eqn, struct dg_gyrokinetic, eqn);
    const int cdim = dgg->cdim;
    if (cdim < 1 || cdim > 3 || dgg->pdim != cdim + 2 || dir < 0 || dir >= cdim) {
      return GK_BFLUX_NONE;
    }
    return dgg->cbasis_type == GKYL_BASIS_MODAL_SERENDIPITY && dgg->poly_order == 1 ? GK_BFLUX_GK :
                                                                                      GK_BFLUX_NONE;
  }
  if (eqn->ref_count.free == gkyl_gk_anomalous_diffusion_free) {
    const struct gk_anomalous_diffusion *gkad =
      container_of(eqn, struct gk_anomalous_diffusion, eqn);
    if (gkad->cbasis_type != GKYL_BASIS_MODAL_SERENDIPITY || gkad->poly_order != 1 ||
        gkad->cdim != 2 || gkad->pdim != 4 || gkad->num_basis != 24 || dir < 0 ||
        dir >= gkad->cdim || gkad->auxfields.nu == nullptr ||
        gkad->auxfields.jacobgeo_inv == nullptr) {
      return GK_BFLUX_NONE;
    }
    return GK_BFLUX_ANOM_DIFF;
  }
  if (eqn->ref_count.free == gkyl_vlasov_free) {
    const struct dg_vlasov *v = container_of(eqn, struct dg_vlasov, eqn);
    if (v->b_type == GKYL_BASIS_MODAL_TENSOR && v->poly_order == 1 && v->cdim == 2 &&
        v->pdim == 5 && v->model_id == GKYL_MODEL_TRIAD && !v->use_lo && v->use_conf_flux_surf &&
        v->conf_flux_surf != nullptr && dir >= 0 && dir < 2) {
      return GK_BFLUX_VLASOV_2X3V_TRIAD;
    }
  }
  return GK_BFLUX_NONE;
}

bool
gk_bflux_eqn_supported(const struct gkyl_dg_eqn *eqn, int dir)
{
  return gk_bflux_eqn_kind(eqn, dir) != GK_BFLUX_NONE;
}

template <int CDIM, int DIR>
void
gk_bflux_launch(
  const struct gkyl_boundary_flux *up, int eqn_idx, const struct gkyl_array *fIn,
  struct gkyl_array *fluxOut
)
{
  if (up->ghost_r.volume <= 0) {
    return;
  }
  const int nthreads = up->ghost_r.nthreads > 0 ? up->ghost_r.nthreads : 128;
  const long nblk = ((long)up->ghost_r.volume + (long)nthreads - 1) / (long)nthreads;
  const int nblocks = nblk > 65535L ? 65535 : (int)nblk;
  if (nblocks <= 0) {
    return;
  }
  gkyl_bflux_fast_cu_ker<CDIM, DIR><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    up->on_dev, eqn_idx, fIn->on_dev, fluxOut->on_dev
  );
}

constexpr int GK_BFLUX_ANOM_ND = 4;

__device__ __forceinline__ long
gk_bflux_anom_ridx4(const struct gkyl_range *r, int i0, int i1, int i2, int i3)
{
  return r->ac[0] + r->ac[1] * (long)i0 + r->ac[2] * (long)i1 + r->ac[3] * (long)i2 +
         r->ac[4] * (long)i3;
}

// Configuration-space ranges are 2D even though the phase-space update range is 4D.
__device__ __forceinline__ long
gk_bflux_anom_cidx(const struct gkyl_range *r, int i0, int i1)
{
  return r->ac[0] + r->ac[1] * (long)i0 + r->ac[2] * (long)i1;
}

// Boundary diagnostic fast kernel for the 2x2v p1 anomalous-diffusion equation. It mirrors the
// stock boundary_flux_cell_set + boundary_diag wrapper for dir == 0; the launcher does not run it
// for dir != 0 (the wrapper is an exact no-op there). The skin cell's center is kept in a
// per-thread shared slot so that passing a double[4] to the generated kernel costs no local stack.
__global__ static void
gkyl_bflux_anom_fast_cu_ker(
  const struct gk_anomalous_diffusion *gkad, const struct gkyl_rect_grid grid,
  const struct gkyl_range ghost_r, const struct gkyl_range skin_r, int edge,
  const struct gkyl_array *fIn, struct gkyl_array *fluxOut, bool recovery_lower, bool recovery_upper
)
{
  namespace inl = gk_bflux_anom_inl;
  __shared__ double s_xc[128 * GK_BFLUX_ANOM_ND];
  double *xc_s = &s_xc[threadIdx.x * GK_BFLUX_ANOM_ND];
  const int delta = edge == -1 ? 1 : -1;

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < (unsigned long)ghost_r.volume;
       tid += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    unsigned long n = tid;
    unsigned long iac = (unsigned long)ghost_r.iac[1];
    unsigned long q = n / iac;
    n -= q * iac;
    const int i0g = (int)q + ghost_r.lower[0];
    iac = (unsigned long)ghost_r.iac[2];
    q = n / iac;
    n -= q * iac;
    const int i1g = (int)q + ghost_r.lower[1];
    iac = (unsigned long)ghost_r.iac[3];
    q = n / iac;
    n -= q * iac;
    const int i2g = (int)q + ghost_r.lower[2];
    const int i3g = (int)n + ghost_r.lower[3];
    const int i0s = i0g + delta;

    const long lin_g = gk_bflux_anom_ridx4(&ghost_r, i0g, i1g, i2g, i3g);
    const long lin_s = gk_bflux_anom_ridx4(&skin_r, i0s, i1g, i2g, i3g);
    const long cidx_g = gk_bflux_anom_cidx(&gkad->conf_range, i0g, i1g);
    const long cidx_s = gk_bflux_anom_cidx(&gkad->conf_range, i0s, i1g);

    xc_s[0] = grid.lower[0] + ((double)i0s - 0.5) * grid.dx[0];
    xc_s[1] = grid.lower[1] + ((double)i1g - 0.5) * grid.dx[1];
    xc_s[2] = grid.lower[2] + ((double)i2g - 0.5) * grid.dx[2];
    xc_s[3] = grid.lower[3] + ((double)i3g - 0.5) * grid.dx[3];

    const double *fs = (const double *)gkyl_array_cfetch(fIn, lin_s);
    const double *fg = (const double *)gkyl_array_cfetch(fIn, lin_g);
    double *out = (double *)gkyl_array_fetch(fluxOut, lin_g);

    const double *nu_s = (const double *)gkyl_array_cfetch(gkad->auxfields.nu, cidx_s);
    const double *nu_g = (const double *)gkyl_array_cfetch(gkad->auxfields.nu, cidx_g);
    const double *jinv_s = (const double *)gkyl_array_cfetch(gkad->auxfields.jacobgeo_inv, cidx_s);
    const double *jinv_g = (const double *)gkyl_array_cfetch(gkad->auxfields.jacobgeo_inv, cidx_g);
    if (edge == -1) {
      if (recovery_lower) {
        inl::gk_anomalous_diffusion_boundary_diagx_lower_bound_recovery_2x2v_ser_p1(
          xc_s, grid.dx, nu_s, nu_g, jinv_s, jinv_g, edge, fs, fg, out
        );
      } else {
        inl::gk_anomalous_diffusion_boundary_diagx_lower_bound_local_2x2v_ser_p1(
          xc_s, grid.dx, nu_s, nu_g, jinv_s, jinv_g, edge, fs, fg, out
        );
      }
    } else {
      if (recovery_upper) {
        inl::gk_anomalous_diffusion_boundary_diagx_upper_bound_recovery_2x2v_ser_p1(
          xc_s, grid.dx, nu_s, nu_g, jinv_s, jinv_g, edge, fs, fg, out
        );
      } else {
        inl::gk_anomalous_diffusion_boundary_diagx_upper_bound_local_2x2v_ser_p1(
          xc_s, grid.dx, nu_s, nu_g, jinv_s, jinv_g, edge, fs, fg, out
        );
      }
    }
  }
}

// The constructor selects the bound-recovery diagnostic kernel for these boundary conditions
// (gk_anomalous_diffusion.c), the bound-local one otherwise.
bool
gk_bflux_anom_recovery_kind(enum gkyl_gyrokinetic_bc_type bc)
{
  return bc == GKYL_BC_GK_SKIP || bc == GKYL_BC_GK_SPECIES_PERIODIC ||
         bc == GKYL_BC_GK_SPECIES_ZERO_FLUX || bc == GKYL_BC_GK_SPECIES_ABSORB ||
         bc == GKYL_BC_GK_SPECIES_FIXED_FUNC;
}

void
gk_bflux_anom_launch(
  const struct gkyl_boundary_flux *up, int eqn_idx, const struct gkyl_array *fIn,
  struct gkyl_array *fluxOut
)
{
  const struct gk_anomalous_diffusion *gkad =
    container_of(up->eqns_ho[eqn_idx], struct gk_anomalous_diffusion, eqn);
  // dir != 0 has no boundary-surface kernel: the stock wrapper writes nothing.
  if (up->dir != 0 || up->ghost_r.volume <= 0) {
    return;
  }
  const long nblk = (up->ghost_r.volume + 127) / 128;
  const int nblocks = nblk > 65535 ? 65535 : (int)nblk;
  if (nblocks <= 0) {
    return;
  }
  const int edge = up->edge == GKYL_LOWER_EDGE ? -1 : 1;
  gkyl_bflux_anom_fast_cu_ker<<<nblocks, 128, 0, gkyl_cu_active_stream()>>>(
    (const struct gk_anomalous_diffusion *)up->eqns_ho[eqn_idx]->on_dev, up->grid, up->ghost_r,
    up->skin_r, edge, fIn->on_dev, fluxOut->on_dev, gk_bflux_anom_recovery_kind(gkad->bc_x_lower),
    gk_bflux_anom_recovery_kind(gkad->bc_x_upper)
  );
}

__device__ __forceinline__ long
gk_bflux_vlasov_ridx5(const struct gkyl_range *r, const int *idx)
{
  return r->ac[0] + r->ac[1] * (long)idx[0] + r->ac[2] * (long)idx[1] + r->ac[3] * (long)idx[2] +
         r->ac[4] * (long)idx[3] + r->ac[5] * (long)idx[4];
}

template <int DIR>
__global__ static void
gkyl_bflux_vlasov_2x3v_fast_cu_ker(
  const struct dg_vlasov *v, const struct gkyl_rect_grid grid, const struct gkyl_range ghost_r,
  const struct gkyl_range skin_r, int edge, const struct gkyl_array *fIn, struct gkyl_array *fluxOut
)
{
  __shared__ double s_xc[128 * 5];
  double *xc_g = &s_xc[threadIdx.x * 5];
  const int delta = edge == -1 ? 1 : -1;

  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < (unsigned long)ghost_r.volume;
       tid += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    unsigned long n = tid;
    int idx_g[5], idx_s[5];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      unsigned long iac = (unsigned long)ghost_r.iac[d + 1];
      unsigned long q = n / iac;
      n -= q * iac;
      idx_g[d] = (int)q + ghost_r.lower[d];
      idx_s[d] = idx_g[d];
    }
    idx_g[4] = (int)n + ghost_r.lower[4];
    idx_s[4] = idx_g[4];
    idx_s[DIR] += delta;

    const long lin_g = gk_bflux_vlasov_ridx5(&ghost_r, idx_g);
    const long lin_s = gk_bflux_vlasov_ridx5(&skin_r, idx_s);
    const double *fs = (const double *)gkyl_array_cfetch(fIn, lin_s);
    const double *fg = (const double *)gkyl_array_cfetch(fIn, lin_g);
    if (fabs(fs[0]) < v->skip_cell_thresh && fabs(fg[0]) < v->skip_cell_thresh) {
      continue;
    }
#pragma unroll
    for (int d = 0; d < 5; ++d) {
      xc_g[d] = grid.lower[d] + ((double)idx_g[d] - 0.5) * grid.dx[d];
    }
    // Match boundary_diag -> boundary_surf: edge == -1 indexes idxEdge (= idx_s),
    // edge == +1 indexes idxSkin (= idx_g).
    const int *idx_flux = (edge == -1) ? idx_s : idx_g;
    const long pflux = gk_bflux_vlasov_ridx5(&v->phase_range, idx_flux);
    const double *cf = (const double *)gkyl_array_cfetch(v->conf_flux_surf, pflux);
    double *out = (double *)gkyl_array_fetch(fluxOut, lin_g);
    if constexpr (DIR == 0) {
      gkbf_bf_vlasov_boundary_ho_surfx_2x3v_tensor_p1(xc_g, grid.dx, edge, cf, out);
    } else {
      gkbf_bf_vlasov_boundary_ho_surfy_2x3v_tensor_p1(xc_g, grid.dx, edge, cf, out);
    }
  }
}

void
gk_bflux_vlasov_2x3v_launch(
  const struct gkyl_boundary_flux *up, int eqn_idx, const struct gkyl_array *fIn,
  struct gkyl_array *fluxOut
)
{
  if (up->ghost_r.volume <= 0) {
    return;
  }
  const long nblk = (up->ghost_r.volume + 127) / 128;
  const int nblocks = nblk > 65535 ? 65535 : (int)nblk;
  if (nblocks <= 0) {
    return;
  }
  const int edge = up->edge == GKYL_LOWER_EDGE ? -1 : 1;
  const struct dg_vlasov *vdev = container_of(up->eqns_ho[eqn_idx]->on_dev, struct dg_vlasov, eqn);
  if (up->dir == 0) {
    gkyl_bflux_vlasov_2x3v_fast_cu_ker<0><<<nblocks, 128, 0, gkyl_cu_active_stream()>>>(
      vdev, up->grid, up->ghost_r, up->skin_r, edge, fIn->on_dev, fluxOut->on_dev
    );
  } else {
    gkyl_bflux_vlasov_2x3v_fast_cu_ker<1><<<nblocks, 128, 0, gkyl_cu_active_stream()>>>(
      vdev, up->grid, up->ghost_r, up->skin_r, edge, fIn->on_dev, fluxOut->on_dev
    );
  }
}

} // namespace

extern "C" bool
gkyl_boundary_flux_try_eqn_fast_cu(
  const struct gkyl_boundary_flux *up, int eqn_idx, const struct gkyl_array *fIn,
  struct gkyl_array *fluxOut
)
{
  if (up == nullptr || eqn_idx < 0 || eqn_idx >= up->num_eqns) {
    return false;
  }
  const gk_bflux_kind kind = gk_bflux_eqn_kind(up->eqns_ho[eqn_idx], up->dir);
  if (kind == GK_BFLUX_NONE) {
    return false;
  }
  if (kind == GK_BFLUX_ANOM_DIFF) {
    gk_bflux_anom_launch(up, eqn_idx, fIn, fluxOut);
    return true;
  }
  if (kind == GK_BFLUX_VLASOV_2X3V_TRIAD) {
    gk_bflux_vlasov_2x3v_launch(up, eqn_idx, fIn, fluxOut);
    return true;
  }

  const struct dg_gyrokinetic *dgg = container_of(up->eqns_ho[eqn_idx], struct dg_gyrokinetic, eqn);
  switch (dgg->cdim) {
    case 1:
      gk_bflux_launch<1, 0>(up, eqn_idx, fIn, fluxOut);
      break;
    case 2:
      if (up->dir == 0) {
        gk_bflux_launch<2, 0>(up, eqn_idx, fIn, fluxOut);
      } else {
        gk_bflux_launch<2, 1>(up, eqn_idx, fIn, fluxOut);
      }
      break;
    default:
      if (up->dir == 0) {
        gk_bflux_launch<3, 0>(up, eqn_idx, fIn, fluxOut);
      } else if (up->dir == 1) {
        gk_bflux_launch<3, 1>(up, eqn_idx, fIn, fluxOut);
      } else {
        gk_bflux_launch<3, 2>(up, eqn_idx, fIn, fluxOut);
      }
      break;
  }
  return true;
}

extern "C" bool
gkyl_boundary_flux_is_fast_cu(const struct gkyl_boundary_flux *up)
{
  if (up == nullptr || up->num_eqns <= 0) {
    return false;
  }
  for (int i = 0; i < up->num_eqns; i++) {
    if (!gk_bflux_eqn_supported(up->eqns_ho[i], up->dir)) {
      return false;
    }
  }
  return true;
}
