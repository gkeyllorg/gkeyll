/* -*- c++ -*- */

#include <assert.h>
#include <math.h>
#include <string.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_calc_pkpm_vars.h>
#include <gkyl_dg_calc_pkpm_vars_priv.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_util.h>
}

// The stages of the closure kernel pkpm_vars_closure_<c>x_ser_p1 (gkyl_pkpm_vars_kernels.h) and the
// sizes of a configuration cell: modes nc, Gauss-Legendre closure nodes nn, w-face nodes nf. The
// stages are called directly: through a table indexed by cdim, the device linker would size the
// stack of every call for the largest candidate.
static constexpr int
pkpm_closure_pow(int b, int e)
{
  return e == 0 ? 1 : b * pkpm_closure_pow(b, e - 1);
}

#define PKPM_CLOSURE_STAGES(c)                                                               \
  struct pkpm_closure_stages_##c##x {                                                        \
    static constexpr int cdim = c, nc = pkpm_closure_pow(2, c), nn = pkpm_closure_pow(2, c), \
                         nf = pkpm_closure_pow(5, c);                                        \
    __device__ static void nodes(const double *f, double *fn)                                \
    {                                                                                        \
      pkpm_vars_closure_##c##x_ser_p1_nodes(f, fn);                                          \
    }                                                                                        \
    __device__ static void proj(const double *v, double *out)                                \
    {                                                                                        \
      pkpm_vars_closure_##c##x_ser_p1_proj(v, out);                                          \
    }                                                                                        \
    __device__ static void trace_nodes(int e, const double *fblk, double *un)                \
    {                                                                                        \
      pkpm_vars_closure_##c##x_ser_p1_trace_nodes(e, fblk, un);                              \
    }                                                                                        \
    __device__ static void wnode(                                                            \
      int n, double w_lo, double w_up, double jlo_inv, double jup_inv, double s_cell,        \
      const double *wn, const double *un, const double *fld, double *Kn, double *gn,         \
      double *kw_rest                                                                        \
    )                                                                                        \
    {                                                                                        \
      pkpm_vars_closure_##c##x_ser_p1_wnode(                                                 \
        n, w_lo, w_up, jlo_inv, jup_inv, s_cell, wn, un, fld, Kn, gn, kw_rest                \
      );                                                                                     \
    }                                                                                        \
    __device__ static void gauss(const double *h, double *hq)                                \
    {                                                                                        \
      pkpm_vars_closure_##c##x_ser_p1_gauss(h, hq);                                          \
    }                                                                                        \
    __device__ static int solve_node(                                                        \
      int n, double w_lo, double w_up, const double *q, double *sol, double *cond            \
    )                                                                                        \
    {                                                                                        \
      return pkpm_vars_closure_##c##x_ser_p1_solve_node(n, w_lo, w_up, q, sol, cond);        \
    }                                                                                        \
    __device__ static void modal_closures(                                                   \
      const double *sol, double *c_0, double *alpha_0, double *c_h                           \
    )                                                                                        \
    {                                                                                        \
      pkpm_vars_closure_##c##x_ser_p1_modal_closures(sol, c_0, alpha_0, c_h);                \
    }                                                                                        \
    __device__ static void modal_perp(const double *ap_s, double *a_perp)                    \
    {                                                                                        \
      pkpm_vars_closure_##c##x_ser_p1_modal_perp(ap_s, a_perp);                              \
    }                                                                                        \
    __device__ static void modal_flux(const double *fl_s, double *flux)                      \
    {                                                                                        \
      pkpm_vars_closure_##c##x_ser_p1_modal_flux(fl_s, flux);                                \
    }                                                                                        \
    __device__ static double src(const double *c_0, const double *c_h)                       \
    {                                                                                        \
      return pkpm_vars_closure_##c##x_ser_p1_src(c_0, c_h);                                  \
    }                                                                                        \
  }

PKPM_CLOSURE_STAGES(1);
PKPM_CLOSURE_STAGES(2);
PKPM_CLOSURE_STAGES(3);

// Threads of a closure block: one per w-face node, rounded up to whole warps.
template <class S>
static constexpr int
pkpm_closure_threads()
{
  return 32 * ((S::nf + 31) / 32);
}

// Dynamic shared memory of a closure block, in doubles: the projections of the edge fluxes' parts
// [K, g][e][block][mode] (32 nc), then a work area used by the w-face stages, [traces, then K_e]
// [e][block][node] (16 nf), g_e (16 nf) and the fields of the w flux (6 nf), and afterwards by the
// closure-node stages, q (49 nn), sol (22 nn), the p=1 closures (3 nc), alpha_0 and c_h at the
// w-face nodes (2 nf), the rate coefficients (3 nf + 1) and the undefined flags and conditioning
// of the closure nodes (2 nn).
template <class S>
static constexpr int
pkpm_closure_shared_doubles()
{
  return 32 * S::nc + (38 * S::nf > 71 * S::nn + 3 * S::nc + 5 * S::nf + 1 + 2 * S::nn ?
                         38 * S::nf :
                         71 * S::nn + 3 * S::nc + 5 * S::nf + 1 + 2 * S::nn);
}

// One block per configuration cell: the stages of the closure kernel spread over the threads (one
// per edge trace, per w-face node, per projection, per closure node, ...), with shared memory in
// between. Each value comes from the same expressions as in the closure kernel (the compiler may
// still contract them into FMAs differently, a last-bit difference).
template <class S>
__global__ static void
gkyl_dg_calc_pkpm_vars_closure_cu_kernel(
  struct gkyl_range conf_range, struct gkyl_range phase_range, double w_lo, double w_up,
  struct pkpm_vel_map vm, const struct gkyl_array *norm_moms, const struct gkyl_array *rhs_moms,
  const struct gkyl_array *bvar, const struct gkyl_array *wnode, const struct gkyl_array *theta,
  const struct gkyl_array *fin, struct gkyl_array *c_0, struct gkyl_array *alpha_0,
  struct gkyl_array *c_h, struct gkyl_array *a_perp, struct gkyl_array *vel_flux_surf,
  struct gkyl_array *cflrate, int *num_null, unsigned long long *cond_min
)
{
  const int cdim = S::cdim, nc = S::nc, nn = S::nn, nf = S::nf;
  extern __shared__ double pkpm_closure_shared[];
  double *KG = pkpm_closure_shared;
  // w-face stages
  double *un = &KG[32 * nc], *gn = &un[16 * nf], *fld = &gn[16 * nf];
  // closure-node stages
  double *q = &KG[32 * nc], *sol = &q[49 * nn], *clo = &sol[22 * nn], *a0f = &clo[3 * nc];
  double *cf = &a0f[nf], *rate = &cf[nf], *cnd = &rate[3 * nf + 1];
  int *nul = (int *)&cnd[nn];

  const int tid = threadIdx.x, nt = blockDim.x;
  const int np = fin->ncomp / PKPM_DIST_NUM_BLOCKS;
  const int v_lo = phase_range.lower[cdim], v_up = phase_range.upper[cdim];
  // an edge trace is divided by the Jacobian of its own velocity cell
  const double jlo_inv = 1.0 / pkpm_vel_map_jacob(&vm, v_lo)[0];
  const double jup_inv = 1.0 / pkpm_vel_map_jacob(&vm, v_up)[0];
  const double w_max = fmax(fabs(w_lo), fabs(w_up));
  int idx[GKYL_MAX_DIM];
  double kw_rest[4];
  for (long linc = blockIdx.x; linc < conf_range.volume; linc += gridDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    idx[cdim] = v_lo;
    long plo = gkyl_range_idx(&phase_range, idx);
    idx[cdim] = v_up;
    long pup = gkyl_range_idx(&phase_range, idx);
    idx[cdim] = v_up + 1; // velocity ghost cell: its slot is the upper edge face
    long pgh = gkyl_range_idx(&phase_range, idx);
    const double *f_lo = (const double *)gkyl_array_cfetch(fin, plo);
    const double *f_up = (const double *)gkyl_array_cfetch(fin, pup);
    const double *nm = (const double *)gkyl_array_cfetch(norm_moms, loc);
    const double *rm = (const double *)gkyl_array_cfetch(rhs_moms, loc);
    const double *bv = (const double *)gkyl_array_cfetch(bvar, loc);
    const double *wn = (const double *)gkyl_array_cfetch(wnode, loc);
    // the closures of the previous stage (the edge speeds), overwritten below
    const double *a0_prev = (const double *)gkyl_array_cfetch(alpha_0, loc);
    const double *ch_prev = (const double *)gkyl_array_cfetch(c_h, loc);

    // the edge traces [e][block] and the fields [theta, b, alpha_0_prev, c_h_prev] of the w flux
    // at the w-face nodes
    for (int j = tid; j < 22; j += nt) {
      if (j < 16) {
        S::trace_nodes(j / 8, &(j < 8 ? f_lo : f_up)[(j % 8) * np], &un[j * nf]);
      } else {
        const double *src = j == 16 ? (const double *)gkyl_array_cfetch(theta, loc) :
                            j < 20  ? &bv[(j - 17) * nc] :
                            j == 20 ? a0_prev :
                                      ch_prev;
        S::nodes(src, &fld[(j - 16) * nf]);
      }
    }
    __syncthreads();
    // the edge fluxes' parts at the w-face nodes (K_e replaces the traces), with the scale of the
    // speeds of the new closures for the margin of the edge fans
    if (tid < nf) {
      const double s_cell = pkpm_vars_closure_speed_scale(nc, w_max, nm, rm);
      S::wnode(tid, w_lo, w_up, jlo_inv, jup_inv, s_cell, wn, un, fld, un, gn, kw_rest);
    }
    __syncthreads();
    // their p=1 projections [K, g][e][block]
    for (int j = tid; j < 32; j += nt) {
      S::proj(&un[j * nf], &KG[j * nc]);
    }
    __syncthreads();
    // the fields at the closure nodes: [norm_moms, rhs_moms, bvar, K_e, g_e]
    for (int j = tid; j < 49; j += nt) {
      const double *h = j < 7  ? &nm[j * nc] :
                        j < 14 ? &rm[(j - 7) * nc] :
                        j < 17 ? &bv[(j - 14) * nc] :
                                 &KG[(j - 17) * nc];
      S::gauss(h, &q[j * nn]);
    }
    __syncthreads();
    // the closures and the edge fluxes at the closure nodes
    if (tid < nn) {
      nul[tid] = S::solve_node(tid, w_lo, w_up, q, sol, &cnd[tid]);
    }
    __syncthreads();
    int null = 0;
    for (int n = 0; n < nn; ++n) {
      null += nul[n];
    }

    // p=1 closures, a_perp and edge fluxes in the stored face format; a node where the closures
    // are undefined zeroes everything in the cell
    double *a_perp_c = (double *)gkyl_array_fetch(a_perp, loc);
    double *flux_lo = (double *)gkyl_array_fetch(vel_flux_surf, plo);
    double *flux_up = (double *)gkyl_array_fetch(vel_flux_surf, pgh);
    if (null == 0) {
      for (int j = tid; j < 20; j += nt) {
        if (j == 0) {
          S::modal_closures(sol, &clo[0], &clo[nc], &clo[2 * nc]);
        } else if (j < 4) {
          S::modal_perp(&sol[(2 + j) * nn], &a_perp_c[(j - 1) * nc]);
        } else {
          S::modal_flux(
            &sol[(2 + j) * nn], j < 12 ? &flux_lo[(j - 4) * nc] : &flux_up[(j - 12) * nc]
          );
        }
      }
    } else {
      for (int k = tid; k < 3 * nc; k += nt) {
        clo[k] = 0.0;
        a_perp_c[k] = 0.0;
      }
      for (int k = tid; k < 8 * nc; k += nt) {
        flux_lo[k] = 0.0;
        flux_up[k] = 0.0;
      }
    }
    __syncthreads();
    double *c_0_c = (double *)gkyl_array_fetch(c_0, loc);
    double *alpha_0_c = (double *)gkyl_array_fetch(alpha_0, loc);
    double *c_h_c = (double *)gkyl_array_fetch(c_h, loc);
    for (int k = tid; k < nc; k += nt) {
      c_0_c[k] = clo[k];
      alpha_0_c[k] = clo[nc + k];
      c_h_c[k] = clo[2 * nc + k];
    }
    // the bound of the w-flux speed at the w-face nodes and the source rate, with the new closures
    // (those of the known w fluxes where the closures are undefined)
    if (null == 0) {
      if (tid == 0) {
        S::nodes(&clo[nc], a0f);
      } else if (tid == 1) {
        S::nodes(&clo[2 * nc], cf);
      } else if (tid == 2) {
        rate[3 * nf] = S::src(&clo[0], &clo[2 * nc]);
      }
    } else if (tid == 0) {
      rate[3 * nf] = 0.0;
    }
    __syncthreads();
    if (tid < nf) {
      pkpm_vars_closure_node_rate(
        kw_rest, null == 0 ? a0f[tid] : 0.0, null == 0 ? cf[tid] : 0.0, &rate[3 * tid]
      );
    }
    __syncthreads();
    // the rate of the velocity-space terms in every cell of the column, at its own width
    for (int v = v_lo + tid; v <= v_up; v += nt) {
      idx[cdim] = v;
      double *c = (double *)gkyl_array_fetch(cflrate, gkyl_range_idx(&phase_range, idx));
      c[0] += pkpm_closure_cell_rate(rate, nf, pkpm_vel_map_vmap(&vm, v));
    }
    if (tid == 0) {
      if (null > 0) {
        atomicAdd(num_null, null);
      }
      // minimum of the conditioning: for non-negative doubles the bit pattern orders like the
      // value; a negative ratio (a nulled node) is recorded as 0
      double cmin = 1.0;
      for (int n = 0; n < nn; ++n) {
        cmin = fmin(cmin, cnd[n]);
      }
      double cpos = cmin > 0.0 ? cmin : 0.0;
      atomicMin(cond_min, (unsigned long long)__double_as_longlong(cpos));
    }
    // the next cell reuses the shared memory
    __syncthreads();
  }
}

typedef void (*pkpm_vars_closure_cu_kernel_t)(
  struct gkyl_range conf_range, struct gkyl_range phase_range, double w_lo, double w_up,
  struct pkpm_vel_map vm, const struct gkyl_array *norm_moms, const struct gkyl_array *rhs_moms,
  const struct gkyl_array *bvar, const struct gkyl_array *wnode, const struct gkyl_array *theta,
  const struct gkyl_array *fin, struct gkyl_array *c_0, struct gkyl_array *alpha_0,
  struct gkyl_array *c_h, struct gkyl_array *a_perp, struct gkyl_array *vel_flux_surf,
  struct gkyl_array *cflrate, int *num_null, unsigned long long *cond_min
);

// The closure kernels of each configuration-space dimension (p=1 serendipity and tensor, which
// coincide; indexed by cdim-1), with their threads and dynamic shared memory per block.
static const struct {
  pkpm_vars_closure_cu_kernel_t kern;
  int nthreads;
  size_t shared_bytes;
} pkpm_vars_closure_cu_launch[] = {
  {gkyl_dg_calc_pkpm_vars_closure_cu_kernel<pkpm_closure_stages_1x>,
   pkpm_closure_threads<pkpm_closure_stages_1x>(),
   sizeof(double) * pkpm_closure_shared_doubles<pkpm_closure_stages_1x>()},
  {gkyl_dg_calc_pkpm_vars_closure_cu_kernel<pkpm_closure_stages_2x>,
   pkpm_closure_threads<pkpm_closure_stages_2x>(),
   sizeof(double) * pkpm_closure_shared_doubles<pkpm_closure_stages_2x>()},
  {gkyl_dg_calc_pkpm_vars_closure_cu_kernel<pkpm_closure_stages_3x>,
   pkpm_closure_threads<pkpm_closure_stages_3x>(),
   sizeof(double) * pkpm_closure_shared_doubles<pkpm_closure_stages_3x>()}
};

// Host-side wrapper for the closures
int
gkyl_dg_calc_pkpm_vars_closure_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_vlasov_velocity_map *vel_map,
  const struct gkyl_array *norm_moms, const struct gkyl_array *rhs_moms,
  const struct gkyl_array *bvar, const struct gkyl_array *wnode, const struct gkyl_array *theta,
  const struct gkyl_array *fin, struct gkyl_array *c_0, struct gkyl_array *alpha_0,
  struct gkyl_array *c_h, struct gkyl_array *a_perp, struct gkyl_array *vel_flux_surf,
  struct gkyl_array *cflrate
)
{
  double w_lo, w_up;
  pkpm_vel_map_bounds(vel_map, &w_lo, &w_up);
  gkyl_cu_memset(up->num_null_rho_dev, 0, sizeof(int));
  unsigned long long one = 0x3FF0000000000000ULL; // bit pattern of 1.0
  gkyl_cu_memcpy(up->closure_cond_min_dev, &one, sizeof(unsigned long long), GKYL_CU_MEMCPY_H2D);
  if (conf_range->volume > 0) {
    const auto &launch = pkpm_vars_closure_cu_launch[up->cdim - 1];
    launch.kern<<<conf_range->volume, launch.nthreads, launch.shared_bytes>>>(
      *conf_range, *phase_range, w_lo, w_up, pkpm_vel_map_dev(&vel_map->local_vel, vel_map),
      norm_moms->on_dev, rhs_moms->on_dev, bvar->on_dev, wnode->on_dev, theta->on_dev, fin->on_dev,
      c_0->on_dev, alpha_0->on_dev, c_h->on_dev, a_perp->on_dev, vel_flux_surf->on_dev,
      cflrate->on_dev, up->num_null_rho_dev, up->closure_cond_min_dev
    );
  }
  int num_null = 0;
  gkyl_cu_memcpy(&num_null, up->num_null_rho_dev, sizeof(int), GKYL_CU_MEMCPY_D2H);
  unsigned long long cmin = 0;
  gkyl_cu_memcpy(&cmin, up->closure_cond_min_dev, sizeof(unsigned long long), GKYL_CU_MEMCPY_D2H);
  double cmin_d;
  memcpy(&cmin_d, &cmin, sizeof(double));
  up->closure_cond_min = cmin_d;
  return num_null;
}

__global__ void
gkyl_dg_calc_pkpm_vars_prim_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range, const struct gkyl_array *fluid,
  struct gkyl_array *u, struct gkyl_array *xi, int *num_null
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    int null = up->pkpm_prim(
      (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(u, loc),
      (double *)gkyl_array_fetch(xi, loc)
    );
    if (null > 0) {
      atomicAdd(num_null, null);
    }
  }
}

// Host-side wrapper for the nodal primitive variables
int
gkyl_dg_calc_pkpm_vars_prim_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, struct gkyl_array *u, struct gkyl_array *xi
)
{
  gkyl_cu_memset(up->num_null_rho_dev, 0, sizeof(int));
  gkyl_dg_calc_pkpm_vars_prim_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, u->on_dev, xi->on_dev, up->num_null_rho_dev
  );
  int num_null = 0;
  gkyl_cu_memcpy(&num_null, up->num_null_rho_dev, sizeof(int), GKYL_CU_MEMCPY_D2H);
  return num_null;
}

__global__ void
gkyl_dg_calc_pkpm_vars_contra_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range, const struct gkyl_array *vec,
  struct gkyl_array *vec_contra
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    dg_calc_pkpm_vars_contra_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      (const double *)gkyl_array_cfetch(vec, loc), (double *)gkyl_array_fetch(vec_contra, loc)
    );
  }
}

// Host-side wrapper for the components of a vector along the dual vectors of the grid
void
gkyl_dg_calc_pkpm_vars_contra_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *vec, struct gkyl_array *vec_contra
)
{
  gkyl_dg_calc_pkpm_vars_contra_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, vec->on_dev, vec_contra->on_dev
  );
}

__global__ void
gkyl_dg_calc_pkpm_vars_dual_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range, struct gkyl_array *dual
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    dg_calc_pkpm_vars_dual_cell(
      up, (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      (double *)gkyl_array_fetch(dual, loc)
    );
  }
}

// Host-side wrapper for the dual vectors of the grid
void
gkyl_dg_calc_pkpm_vars_dual_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range, struct gkyl_array *dual
)
{
  gkyl_dg_calc_pkpm_vars_dual_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, dual->on_dev
  );
}

__global__ void
gkyl_dg_calc_pkpm_vars_int_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range, const struct gkyl_array *fluid,
  const struct gkyl_array *vlasov_pkpm_moms, const struct gkyl_array *u,
  struct gkyl_array *int_pkpm_vars
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    up->pkpm_int(
      (const double *)gkyl_array_cfetch(fluid, loc),
      (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, loc),
      (const double *)gkyl_array_cfetch(u, loc), (double *)gkyl_array_fetch(int_pkpm_vars, loc)
    );
  }
}

// Host-side wrapper for the integrated diagnostics
void
gkyl_dg_calc_pkpm_vars_int_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *fluid, const struct gkyl_array *vlasov_pkpm_moms,
  const struct gkyl_array *u, struct gkyl_array *int_pkpm_vars
)
{
  gkyl_dg_calc_pkpm_vars_int_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, fluid->on_dev, vlasov_pkpm_moms->on_dev, u->on_dev,
    int_pkpm_vars->on_dev
  );
}

// One thread per coefficient of a phase cell: consecutive threads access consecutive
// coefficients.
__global__ static void
gkyl_dg_calc_pkpm_vars_scale_jacobvel_cu_kernel(
  struct gkyl_range phase_range, struct pkpm_vel_map vm, bool divide, const struct gkyl_array *fin,
  struct gkyl_array *fout
)
{
  int cdim = phase_range.ndim - 1, ncomp = fin->ncomp;
  int idx[GKYL_MAX_DIM];
  // 64-bit thread indices: the number of coefficients can exceed 2^32
  unsigned long num_items = phase_range.volume * ncomp;
  for (unsigned long linc = threadIdx.x + (unsigned long)blockIdx.x * blockDim.x; linc < num_items;
       linc += (unsigned long)gridDim.x * blockDim.x) {
    int k = linc % ncomp;
    gkyl_sub_range_inv_idx(&phase_range, linc / ncomp, idx);
    long loc = gkyl_range_idx(&phase_range, idx);
    pkpm_vars_scale_jacobvel_cell(
      1, pkpm_vel_map_jacob(&vm, idx[cdim])[0], divide,
      &((const double *)gkyl_array_cfetch(fin, loc))[k], &((double *)gkyl_array_fetch(fout, loc))[k]
    );
  }
}

// Host-side wrapper for the scaling by the velocity-space Jacobian
void
gkyl_dg_calc_pkpm_vars_scale_jacobvel_cu(
  const struct gkyl_range *phase_range, const struct gkyl_vlasov_velocity_map *vel_map, bool divide,
  const struct gkyl_array *fin, struct gkyl_array *fout
)
{
  int nthreads = phase_range->nthreads;
  long nblocks = (phase_range->volume * fin->ncomp + nthreads - 1) / nthreads;
  gkyl_dg_calc_pkpm_vars_scale_jacobvel_cu_kernel<<<nblocks, nthreads>>>(
    *phase_range, pkpm_vel_map_dev(&vel_map->local_vel, vel_map), divide, fin->on_dev, fout->on_dev
  );
}

__global__ void
gkyl_dg_calc_pkpm_vars_constraints_cu_kernel(
  struct gkyl_range conf_range, int num_basis, const struct gkyl_array *norm_moms,
  struct gkyl_array *constraints
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    pkpm_vars_constraints_cell(
      num_basis, (const double *)gkyl_array_cfetch(norm_moms, loc),
      (double *)gkyl_array_fetch(constraints, loc)
    );
  }
}

// Host-side wrapper for the constraints of the normalized distributions
void
gkyl_dg_calc_pkpm_vars_constraints_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range, int num_basis,
  const struct gkyl_array *norm_moms, struct gkyl_array *constraints
)
{
  gkyl_dg_calc_pkpm_vars_constraints_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    *conf_range, num_basis, norm_moms->on_dev, constraints->on_dev
  );
}

__global__ void
gkyl_dg_calc_pkpm_vars_grad_ln_n_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range, const struct gkyl_array *rho,
  const struct gkyl_array *grad_rho, struct gkyl_array *grad_ln_n, int *num_null
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);

    int null = up->pkpm_grad_ln_n(
      (const double *)gkyl_array_cfetch(rho, loc), (const double *)gkyl_array_cfetch(grad_rho, loc),
      (double *)gkyl_array_fetch(grad_ln_n, loc)
    );
    if (null > 0) {
      atomicAdd(num_null, null);
    }
  }
}

// Host-side wrapper for grad(ln n)
int
gkyl_dg_calc_pkpm_vars_grad_ln_n_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *rho, const struct gkyl_array *grad_rho, struct gkyl_array *grad_ln_n
)
{
  gkyl_cu_memset(up->num_null_rho_dev, 0, sizeof(int));
  gkyl_dg_calc_pkpm_vars_grad_ln_n_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, rho->on_dev, grad_rho->on_dev, grad_ln_n->on_dev, up->num_null_rho_dev
  );
  int num_null = 0;
  gkyl_cu_memcpy(&num_null, up->num_null_rho_dev, sizeof(int), GKYL_CU_MEMCPY_D2H);
  return num_null;
}

__global__ void
gkyl_dg_calc_pkpm_vars_transverse_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range, struct gkyl_range phase_range,
  const struct gkyl_array *bvar, struct gkyl_array *f
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < phase_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, linc1, idx);
    long cidx = gkyl_range_idx(&conf_range, idx);
    long pidx = gkyl_range_idx(&phase_range, idx);
    up->pkpm_transverse(
      (const double *)gkyl_array_cfetch(bvar, cidx), (double *)gkyl_array_fetch(f, pidx)
    );
  }
}

// Host-side wrapper for the transversality projection of the first-harmonic blocks
void
gkyl_dg_calc_pkpm_vars_transverse_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *bvar, struct gkyl_array *f
)
{
  gkyl_dg_calc_pkpm_vars_transverse_cu_kernel<<<phase_range->nblocks, phase_range->nthreads>>>(
    up->on_dev, *conf_range, *phase_range, bvar->on_dev, f->on_dev
  );
}

__global__ void
gkyl_dg_calc_pkpm_vars_normalize_dist_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range, struct gkyl_range phase_range,
  const struct gkyl_array *norm_moms, const struct gkyl_array *f, struct gkyl_array *fbar,
  int *num_null
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < phase_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&phase_range, linc1, idx);
    long cidx = gkyl_range_idx(&conf_range, idx);
    long pidx = gkyl_range_idx(&phase_range, idx);

    int null = up->pkpm_normalize(
      (const double *)gkyl_array_cfetch(norm_moms, cidx),
      (const double *)gkyl_array_cfetch(f, pidx), (double *)gkyl_array_fetch(fbar, pidx)
    );
    if (null > 0) {
      atomicAdd(num_null, null);
    }
  }
}

// Host-side wrapper for the rescaling of the distributions to the constraints
int
gkyl_dg_calc_pkpm_vars_normalize_dist_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_range *phase_range, const struct gkyl_array *norm_moms,
  const struct gkyl_array *f, struct gkyl_array *fbar
)
{
  gkyl_cu_memset(up->num_null_rho_dev, 0, sizeof(int));
  gkyl_dg_calc_pkpm_vars_normalize_dist_cu_kernel<<<phase_range->nblocks, phase_range->nthreads>>>(
    up->on_dev, *conf_range, *phase_range, norm_moms->on_dev, f->on_dev, fbar->on_dev,
    up->num_null_rho_dev
  );
  int num_null = 0;
  gkyl_cu_memcpy(&num_null, up->num_null_rho_dev, sizeof(int), GKYL_CU_MEMCPY_D2H);
  return num_null;
}

// One thread per configuration cell. The diagnostic kernel of the basis is a template argument (a
// direct call): an indirect call would size this kernel's stack for any address-taken function of
// the same parameter shape (one of them has 33 KB of local arrays).
template <pkpm_diag_t diag>
__global__ static void
gkyl_dg_calc_pkpm_vars_diag_cu_kernel(
  struct gkyl_range conf_range, const struct gkyl_array *vlasov_pkpm_moms,
  const struct gkyl_array *bvar, const struct gkyl_array *grad_b, const struct gkyl_array *u,
  const struct gkyl_array *grad_u, const struct gkyl_array *theta, const struct gkyl_array *alpha_0,
  const struct gkyl_array *xi, const struct gkyl_array *c_h, struct gkyl_array *pkpm_prim_io,
  struct gkyl_array *pkpm_vars_io
)
{
  int idx[GKYL_MAX_DIM];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    diag(
      (const double *)gkyl_array_cfetch(vlasov_pkpm_moms, loc),
      (const double *)gkyl_array_cfetch(bvar, loc), (const double *)gkyl_array_cfetch(grad_b, loc),
      (const double *)gkyl_array_cfetch(u, loc), (const double *)gkyl_array_cfetch(grad_u, loc),
      (const double *)gkyl_array_cfetch(theta, loc),
      (const double *)gkyl_array_cfetch(alpha_0, loc), (const double *)gkyl_array_cfetch(xi, loc),
      (const double *)gkyl_array_cfetch(c_h, loc), (double *)gkyl_array_fetch(pkpm_prim_io, loc),
      (double *)gkyl_array_fetch(pkpm_vars_io, loc)
    );
  }
}

typedef void (*pkpm_vars_diag_cu_kernel_t)(
  struct gkyl_range conf_range, const struct gkyl_array *vlasov_pkpm_moms,
  const struct gkyl_array *bvar, const struct gkyl_array *grad_b, const struct gkyl_array *u,
  const struct gkyl_array *grad_u, const struct gkyl_array *theta, const struct gkyl_array *alpha_0,
  const struct gkyl_array *xi, const struct gkyl_array *c_h, struct gkyl_array *pkpm_prim_io,
  struct gkyl_array *pkpm_vars_io
);

// The diagnostic kernels of each configuration-space dimension (p=1 serendipity and tensor, which
// coincide; indexed by cdim-1).
static const pkpm_vars_diag_cu_kernel_t pkpm_vars_diag_cu_kernels[] =
  {gkyl_dg_calc_pkpm_vars_diag_cu_kernel<pkpm_vars_diag_1x_ser_p1>,
   gkyl_dg_calc_pkpm_vars_diag_cu_kernel<pkpm_vars_diag_2x_ser_p1>,
   gkyl_dg_calc_pkpm_vars_diag_cu_kernel<pkpm_vars_diag_3x_ser_p1>};

void
gkyl_dg_calc_pkpm_vars_diag_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *vlasov_pkpm_moms, const struct gkyl_array *bvar,
  const struct gkyl_array *grad_b, const struct gkyl_array *u, const struct gkyl_array *grad_u,
  const struct gkyl_array *theta, const struct gkyl_array *alpha_0, const struct gkyl_array *xi,
  const struct gkyl_array *c_h, struct gkyl_array *pkpm_prim_io, struct gkyl_array *pkpm_vars_io
)
{
  pkpm_vars_diag_cu_kernels[up->cdim - 1]<<<conf_range->nblocks, conf_range->nthreads>>>(
    *conf_range, vlasov_pkpm_moms->on_dev, bvar->on_dev, grad_b->on_dev, u->on_dev, grad_u->on_dev,
    theta->on_dev, alpha_0->on_dev, xi->on_dev, c_h->on_dev, pkpm_prim_io->on_dev,
    pkpm_vars_io->on_dev
  );
}

// One thread per interior cell: the gradient of the field along every direction of the grid from
// the cell and its two neighbors, then along the Cartesian directions with the dual vectors of
// the grid.
__global__ void
gkyl_dg_calc_pkpm_vars_in_cell_grad_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range, const struct gkyl_array *blend,
  const struct gkyl_array *q, bool is_vector, struct gkyl_array *grad
)
{
  int cdim = up->cdim;
  int idx[GKYL_MAX_DIM], idx_side[2][GKYL_MAX_DIM];
  // Gradients along the directions of the grid: [direction][component][mode].
  double grad_grid[3 * 3 * PKPM_MAX_CONF_BASIS];
  // The side beyond an edge with a flux boundary condition, [lower, upper].
  double q_ext[2][3 * PKPM_MAX_CONF_BASIS];
  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);
    long loc = gkyl_range_idx(&conf_range, idx);
    const double *q_c = (const double *)gkyl_array_cfetch(q, loc);
    const double *blend_c = (const double *)gkyl_array_cfetch(blend, loc);
    for (int d = 0; d < cdim; ++d) {
      const double *q_side[2];
      long loc_side[2];
      for (int s = 0; s < 2; ++s) {
        gkyl_copy_int_arr(cdim, idx, idx_side[s]);
        idx_side[s][d] = idx_side[s][d] + 2 * s - 1;
        loc_side[s] = gkyl_range_idx(&conf_range, idx_side[s]);
        q_side[s] = (const double *)gkyl_array_cfetch(q, loc_side[s]);
        int e = d + s * cdim;
        int idx_edge = s == 0 ? conf_range.lower[d] : conf_range.upper[d];
        if (idx[d] == idx_edge && up->edge_has_bc[e]) {
          // The face is the lower face of the upper one of the two cells.
          long loc_face = s == 0 ? loc : loc_side[s];
          dg_calc_pkpm_vars_edge_ext(
            up, d, s, is_vector ? up->edge_image[e] : 0.0, q_c,
            gkyl_dg_node_geom_face_frames(
              up->face_frames, up->frame_stride, up->faces.num_nodes, d, loc_face
            ),
            q_ext[s]
          );
          q_side[s] = q_ext[s];
        }
      }
      const double *blend_r = (const double *)gkyl_array_cfetch(blend, loc_side[1]);
      up->pkpm_in_cell_grad[d](
        up->conf_grid.dx, blend_c[d], blend_r[d], q_side[0], q_c, q_side[1], grad_grid
      );
    }
    dg_pkpm_map_grad_cell(
      cdim, up->num_nodes, up->conf_to_nodal, up->conf_to_modal,
      (const struct gkyl_dg_map_vol *)gkyl_array_cfetch(up->vol_map, up->map_stride * loc),
      grad_grid, (double *)gkyl_array_fetch(grad, loc)
    );
  }
}

void
gkyl_dg_calc_pkpm_vars_in_cell_grad_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *blend, const struct gkyl_array *q, bool is_vector,
  struct gkyl_array *grad
)
{
  gkyl_dg_calc_pkpm_vars_in_cell_grad_cu_kernel<<<conf_range->nblocks, conf_range->nthreads>>>(
    up->on_dev, *conf_range, blend->on_dev, q->on_dev, is_vector, grad->on_dev
  );
}

__global__ void
gkyl_dg_calc_pkpm_vars_source_cu_kernel(
  struct gkyl_dg_calc_pkpm_vars *up, struct gkyl_range conf_range, const struct gkyl_array *qmem,
  const struct gkyl_array *omega_p_sq, const struct gkyl_array *fluid, struct gkyl_array *cflrate,
  struct gkyl_array *rhs
)
{
  int idx[GKYL_MAX_DIM];

  for (unsigned long linc1 = threadIdx.x + blockIdx.x * blockDim.x; linc1 < conf_range.volume;
       linc1 += gridDim.x * blockDim.x) {
    // inverse index from linc1 to idx
    // must use gkyl_sub_range_inv_idx so that linc1=0 maps to idx={1,1,...}
    // since update_range is a subrange
    gkyl_sub_range_inv_idx(&conf_range, linc1, idx);

    // convert back to a linear index on the super-range (with ghost cells)
    // linc will have jumps in it to jump over ghost cells
    long loc = gkyl_range_idx(&conf_range, idx);

    double *cflrate_d = (double *)gkyl_array_fetch(cflrate, loc);
    // The step resolves the faster of the hyperbolic terms and the source.
    double rate = up->pkpm_source(
      (const double *)gkyl_array_cfetch(qmem, loc),
      (const double *)gkyl_array_cfetch(omega_p_sq, loc),
      (const double *)gkyl_array_cfetch(fluid, loc), (double *)gkyl_array_fetch(rhs, loc)
    );
    cflrate_d[0] = fmax(cflrate_d[0], rate);
  }
}

// Host-side wrapper for pkpm source term calculations
void
gkyl_dg_calc_pkpm_vars_source_cu(
  struct gkyl_dg_calc_pkpm_vars *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *qmem, const struct gkyl_array *omega_p_sq,
  const struct gkyl_array *fluid, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  int nblocks = conf_range->nblocks;
  int nthreads = conf_range->nthreads;
  gkyl_dg_calc_pkpm_vars_source_cu_kernel<<<nblocks, nthreads>>>(
    up->on_dev, *conf_range, qmem->on_dev, omega_p_sq->on_dev, fluid->on_dev, cflrate->on_dev,
    rhs->on_dev
  );
}

// CUDA kernel to set device pointers to pkpm vars kernel functions
// Doing function pointer stuff in here avoids troublesome cudaMemcpyFromSymbol
__global__ static void
dg_calc_pkpm_vars_set_cu_dev_ptrs(
  struct gkyl_dg_calc_pkpm_vars *up, enum gkyl_basis_type b_type, int cdim, int poly_order
)
{
  for (int d = 0; d < cdim; ++d) {
    up->pkpm_in_cell_grad[d] = choose_pkpm_in_cell_grad_kern(b_type, cdim, poly_order, d);
  }
  up->pkpm_prim = choose_pkpm_prim_kern(b_type, cdim, poly_order);
  up->pkpm_int = choose_pkpm_int_kern(b_type, cdim, poly_order);
  up->pkpm_grad_ln_n = choose_pkpm_grad_ln_n_kern(b_type, cdim, poly_order);
  up->pkpm_normalize = choose_pkpm_normalize_kern(b_type, cdim, poly_order);
  up->pkpm_transverse = choose_pkpm_transverse_kern(b_type, cdim, poly_order);
  up->pkpm_source = choose_pkpm_source_kern(b_type, cdim, poly_order);
  up->conf_to_nodal = dg_conf_nodal_conf_to_nodal_kernels.kernels[cdim - 1];
  up->conf_to_modal = dg_conf_nodal_conf_to_modal_kernels.kernels[cdim - 1];
  up->faces.to_modal = dg_pkpm_map_grad_choose_face_to_modal(cdim);
}

gkyl_dg_calc_pkpm_vars *
gkyl_dg_calc_pkpm_vars_cu_dev_inew(const struct gkyl_dg_calc_pkpm_vars_inp *inp)
{
  struct gkyl_dg_calc_pkpm_vars *up =
    (struct gkyl_dg_calc_pkpm_vars *)gkyl_malloc(sizeof(gkyl_dg_calc_pkpm_vars));

  up->conf_grid = *inp->conf_grid;
  int cdim = inp->conf_basis->ndim;
  int poly_order = inp->conf_basis->poly_order;
  enum gkyl_basis_type b_type = inp->conf_basis->b_type;
  up->cdim = cdim;
  up->poly_order = poly_order;
  // The device copy takes the device array of the terms of the map and no node geometry.
  dg_calc_pkpm_vars_set_geom(up, inp);
  dg_calc_pkpm_vars_set_edges(up, inp);
  const struct gkyl_dg_node_geom *node_geom = up->node_geom;
  up->node_geom = 0;
  up->vol_map = inp->node_geom->vol_map->on_dev;
  up->face_frames = inp->node_geom->face->on_dev;

  up->num_null_rho_dev = (int *)gkyl_cu_malloc(sizeof(int));
  up->closure_cond_min = 1.0;
  up->closure_cond_min_dev = (unsigned long long *)gkyl_cu_malloc(sizeof(unsigned long long));
  // the device kernel calls the closure kernel of the basis directly
  // (pkpm_vars_closure_cu_kernels)
  assert(choose_pkpm_closure_kern(b_type, cdim, poly_order));
  up->pkpm_closure = 0;
  // likewise the diagnostic kernel (pkpm_vars_diag_cu_kernels)
  assert(choose_pkpm_diag_kern(b_type, cdim, poly_order));
  up->pkpm_diag = 0;

  up->flags = 0;
  GKYL_SET_CU_ALLOC(up->flags);

  struct gkyl_dg_calc_pkpm_vars *up_cu =
    (struct gkyl_dg_calc_pkpm_vars *)gkyl_cu_malloc(sizeof(gkyl_dg_calc_pkpm_vars));
  gkyl_cu_memcpy(up_cu, up, sizeof(gkyl_dg_calc_pkpm_vars), GKYL_CU_MEMCPY_H2D);

  dg_calc_pkpm_vars_set_cu_dev_ptrs<<<1, 1>>>(up_cu, b_type, cdim, poly_order);

  // set parent on_dev pointer
  up->on_dev = up_cu;
  up->node_geom = node_geom;
  up->vol_map = inp->node_geom->vol_map;
  up->face_frames = inp->node_geom->face;

  return up;
}
