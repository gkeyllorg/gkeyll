/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) 2x2v p1 GK hybrid Maxwellian & Bi-Maxwellian projection
// with density correction in one kernel launch (STACK:0, LOCAL:0). This mirrors the verified
// 1x2v p1 kernel (gk_maxwellian_proj_on_basis_1x2v_cu.cu) with the 2D serendipity p1
// configuration basis (4 modes / 4 configuration quadrature nodes) and the 2x2v GK hybrid phase
// basis (24 modes / 24 phase quadrature nodes). Supports both GKYL_GAUSS_QUAD and
// GKYL_POSITIVITY_QUAD, Maxwellian and Bi-Maxwellian, use_jacobtot false/true and
// divide_jacobgeo false/true.

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis_ser_kernels.h>
#include <gkyl_binop_cross_mul_gkhyb.h>
#include <gkyl_binop_div_ser.h>
#include <gkyl_const.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_maxwellian_proj_on_basis.h>
#include <gkyl_gk_maxwellian_proj_on_basis_priv.h>
#include <gkyl_mat.h>
#include <gkyl_mom_gyrokinetic_kernels.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_velocity_map.h>
}

#include <gkyl_mat_warp_lu_priv.h>
#include <gkyl_warp_reduce_priv.h>

#pragma nv_diag_suppress 177
namespace gk_max_proj_2x2v_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/basis/basis_eval_ser.c"
#include "../../core/ker/bin_op/binop_cross_mul_2x2v_gkhyb_p1.c"
#include "../../core/ker/bin_op/binop_div_set_2d_ser_p1.c"
#include "../ker/mom_gyrokinetic/mom_gyrokinetic_2x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gk_max_proj_2x2v_inl

enum {
  GK_MAX_PROJ_2X2V_CDIM = 2,
  GK_MAX_PROJ_2X2V_PDIM = 4,
  GK_MAX_PROJ_2X2V_NCB = 4,
  GK_MAX_PROJ_2X2V_NCQ = 4,
  GK_MAX_PROJ_2X2V_NB = 24,
  GK_MAX_PROJ_2X2V_NQ = 24,
  GK_MAX_PROJ_2X2V_NQ_VPAR = 3,
  GK_MAX_PROJ_2X2V_NQ_MU = 2
};

static constexpr int GK_MAX_PROJ_2X2V_NTHREADS = 128;
static constexpr int GK_MAX_PROJ_2X2V_ROW = GK_MAX_PROJ_2X2V_NB + 1;
static constexpr double GK_MAX_PROJ_2X2V_F_FLOOR = 1.0e-40;

struct gk_max_proj_2x2v_cu_inp {
  double nodal_to_modal[GK_MAX_PROJ_2X2V_NB * GK_MAX_PROJ_2X2V_NQ];
  double conf_basis_at_ords[GK_MAX_PROJ_2X2V_NCQ * GK_MAX_PROJ_2X2V_NCB];
  double ord_vpar[GK_MAX_PROJ_2X2V_NQ_VPAR];
  double ord_mu[GK_MAX_PROJ_2X2V_NQ_MU];
  double dx[GKYL_MAX_DIM];
  double mass;
  int vdim_phys;
  const struct gkyl_array *vmap;
  const struct gkyl_array *jacobvel;
  const struct gkyl_array *bmag_corn;
  const struct gkyl_array *jacobgeo;
  struct gkyl_range vel_range;
};

struct gk_max_proj_2x2v {
  struct gk_max_proj_2x2v_cu_inp inp;
  bool bimaxwellian;
  bool divide_jacobgeo;
  struct gkyl_velocity_map *vel_map;
  struct gk_geometry *gk_geom;
};

// Weak division out = f/g on 2d_ser_p1, the generated set kernel into a zeroed warp tile followed
// by the single-warp LU solve (the steps of dg_bin_ops_div_cell).
__device__ __forceinline__ static void
gk_max_proj_2x2v_div(const double *f, const double *g, double *out, double *tile)
{
  constexpr int N = GK_MAX_PROJ_2X2V_NCB;
  constexpr int ld = mat_warp_lu_ld(N), tile_size = mat_warp_lu_tile_size(N);
  const int lane = mat_warp_lu_lane();
  for (int t = lane; t < tile_size; t += 32) {
    tile[t] = 0.0;
  }
  __syncwarp();
  if (lane == 0) {
    struct gkyl_mat lhs = {ld, N, tile}, rhs = {N, 1, tile + ld * N};
    gk_max_proj_2x2v_inl::binop_div_set_2d_ser_p1(&lhs, &rhs, f, g);
  }
  __syncwarp();
  double sol;
  const int info = mat_warp_lu_solve<N, ld>(tile, tile + ld * N, &sol);
  if (lane < N) {
    out[lane] = info == 0 ? sol : NAN;
  }
  __syncwarp();
}

template <bool BiMaxwellian>
__device__ __forceinline__ static void
gk_max_proj_2x2v_cell(
  const struct gk_max_proj_2x2v_cu_inp *inp, const double *nodal_to_modal, const double *node_upar,
  const double *node_tpar, const double *node_tperp, const double *node_bmag,
  const double *node_expamp, const double *vmap, double jacobvel, double *row
)
{
  namespace inl = gk_max_proj_2x2v_inl;
  constexpr int NQ_VPAR = GK_MAX_PROJ_2X2V_NQ_VPAR, NQ_MU = GK_MAX_PROJ_2X2V_NQ_MU;

  double vpar[NQ_VPAR], mu[NQ_MU];
#pragma unroll
  for (int i = 0; i < NQ_VPAR; ++i) {
    vpar[i] = inl::eval_expand_1d_ser_p1(&inp->ord_vpar[i], vmap);
  }
#pragma unroll
  for (int i = 0; i < NQ_MU; ++i) {
    mu[i] = inl::eval_expand_1d_ser_p1(&inp->ord_mu[i], vmap + 2);
  }

  double fq[GK_MAX_PROJ_2X2V_NQ];
#pragma unroll
  for (int cq = 0; cq < GK_MAX_PROJ_2X2V_NCQ; ++cq) {
    const double tpar = node_tpar[cq];
    const double tperp = BiMaxwellian ? node_tperp[cq] : tpar;
#pragma unroll
    for (int iv = 0; iv < NQ_VPAR; ++iv) {
      const double efact_vpar = pow(vpar[iv] - node_upar[cq], 2) / (2.0 * tpar);
#pragma unroll
      for (int im = 0; im < NQ_MU; ++im) {
        double efact = 0.0;
        efact += efact_vpar;
        efact += mu[im] * node_bmag[cq] / (inp->mass * tperp);
        fq[(cq * NQ_VPAR + iv) * NQ_MU + im] =
          tpar > 0.0 ? GK_MAX_PROJ_2X2V_F_FLOOR + jacobvel * node_expamp[cq] * exp(-efact) :
                       GK_MAX_PROJ_2X2V_F_FLOOR;
      }
    }
  }

#pragma unroll
  for (int k = 0; k < GK_MAX_PROJ_2X2V_NB; ++k) {
    double fk = 0.0;
#pragma unroll
    for (int n = 0; n < GK_MAX_PROJ_2X2V_NQ; ++n) {
      fk += nodal_to_modal[k * GK_MAX_PROJ_2X2V_NQ + n] * fq[n];
    }
    row[k] = fk;
  }
}

template <bool TO_GLOBAL>
__device__ __forceinline__ static void
gk_max_proj_2x2v_copy_rows(double *rows, const long *loc, int nrows, struct gkyl_array *f)
{
  constexpr int NB = GK_MAX_PROJ_2X2V_NB;
  for (int i = threadIdx.x; i < nrows * NB; i += GK_MAX_PROJ_2X2V_NTHREADS) {
    const int r = i / NB, k = i - r * NB;
    double *fk = (double *)gkyl_array_fetch(f, loc[r]) + k;
    if (TO_GLOBAL) {
      *fk = rows[r * GK_MAX_PROJ_2X2V_ROW + k];
    } else {
      rows[r * GK_MAX_PROJ_2X2V_ROW + k] = *fk;
    }
  }
}

template <int PDIM>
__device__ __forceinline__ void
gk_max_proj_2x2v_inv_idx(const struct gkyl_range *range, long loc, int *idx)
{
  long n = loc;
#pragma unroll
  for (int d = 0; d < PDIM; ++d) {
    const long stride = range->iac[d + 1];
    const long q = n / stride;
    n -= q * stride;
    idx[d] = (int)(q + range->lower[d]);
  }
}

template <int CDIM, int PDIM>
__device__ __forceinline__ void
gk_max_proj_2x2v_inv_idx_trailing(const struct gkyl_range *range, long loc, int *idx)
{
  long n = loc;
#pragma unroll
  for (int d = CDIM; d < PDIM; ++d) {
    const long stride = range->iac[d + 1];
    const long q = n / stride;
    n -= q * stride;
    idx[d] = (int)(q + range->lower[d]);
  }
}

template <bool BiMaxwellian, bool DivideJacobgeo>
__global__ static void
__launch_bounds__(GK_MAX_PROJ_2X2V_NTHREADS) gk_max_proj_2x2v_cu_ker(
  const __grid_constant__ struct gk_max_proj_2x2v_cu_inp inp, const struct gkyl_range phase_range,
  const struct gkyl_range conf_range, long nconf,
  const struct gkyl_array *GKYL_RESTRICT moms_maxwellian,
  const struct gkyl_array *GKYL_RESTRICT bmag_quad,
  const struct gkyl_array *GKYL_RESTRICT expamp_fac_quad,
  struct gkyl_array *GKYL_RESTRICT f_maxwellian
)
{
  namespace inl = gk_max_proj_2x2v_inl;
  constexpr int CDIM = GK_MAX_PROJ_2X2V_CDIM, PDIM = GK_MAX_PROJ_2X2V_PDIM;
  constexpr int NCB = GK_MAX_PROJ_2X2V_NCB, NCQ = GK_MAX_PROJ_2X2V_NCQ;
  constexpr int NTHREADS = GK_MAX_PROJ_2X2V_NTHREADS, ROW = GK_MAX_PROJ_2X2V_ROW;

  __shared__ double rows[NTHREADS * ROW];
  __shared__ double nodal_to_modal[GK_MAX_PROJ_2X2V_NB * GK_MAX_PROJ_2X2V_NQ];
  __shared__ double node_upar[NCQ], node_tpar[NCQ], node_tperp[NCQ];
  __shared__ double node_bmag[NCQ], node_expamp[NCQ];
  __shared__ double partial[(NTHREADS / 32) * NCB], density[NCB], den_eff[NCB], num_ratio[NCB];
  __shared__ double s_moms[NCB], s_jgeo[NCB], div_tile[mat_warp_lu_tile_size(NCB)];
  __shared__ const double *s_bmag_corn;
  __shared__ long row_loc[NTHREADS];

  static_assert(NCQ == NCB, "2x2v p1 requires NCQ == NCB");

  for (int i = threadIdx.x; i < GK_MAX_PROJ_2X2V_NB * GK_MAX_PROJ_2X2V_NQ; i += NTHREADS) {
    nodal_to_modal[i] = inp.nodal_to_modal[i];
  }

  int pidx[PDIM];
  const long vel_volume = phase_range.iac[CDIM];
  for (long conf_idx = (long)blockIdx.x; conf_idx < nconf; conf_idx += (long)gridDim.x) {
    gk_max_proj_2x2v_inv_idx<PDIM>(&phase_range, conf_idx * vel_volume, pidx);

    if (threadIdx.x < NCQ) {
      const int n = threadIdx.x;
      const long cloc = gkyl_range_idx(&conf_range, pidx);
      const double *moms = (const double *)gkyl_array_cfetch(moms_maxwellian, cloc);
      const double *b_ord = &inp.conf_basis_at_ords[n * NCB];
      double n_quad = 0.0, upar_quad = 0.0, tpar_quad = 0.0, tperp_quad = 0.0;
      for (int k = 0; k < NCB; ++k) {
        n_quad += moms[k] * b_ord[k];
        upar_quad += moms[NCB + k] * b_ord[k];
        tpar_quad += moms[2 * NCB + k] * b_ord[k];
        if (BiMaxwellian) {
          tperp_quad += moms[3 * NCB + k] * b_ord[k];
        }
      }
      double expamp = 0.0;
      if ((n_quad > 0.0) && (tpar_quad > 0.0)) {
        if (BiMaxwellian) {
          expamp = n_quad / (sqrt(pow(2.0 * GKYL_PI, 3.0) * tpar_quad) * tperp_quad);
        } else {
          expamp = n_quad / (sqrt(pow(2.0 * GKYL_PI * tpar_quad, inp.vdim_phys)));
        }
      }
      expamp *= ((const double *)gkyl_array_cfetch(expamp_fac_quad, cloc))[n];
      node_upar[n] = upar_quad;
      node_tpar[n] = tpar_quad;
      node_tperp[n] = BiMaxwellian ? tperp_quad : tpar_quad;
      node_bmag[n] = ((const double *)gkyl_array_cfetch(bmag_quad, cloc))[n];
      node_expamp[n] = expamp;
      s_moms[n] = moms[n];
      if (DivideJacobgeo) {
        s_jgeo[n] = ((const double *)gkyl_array_cfetch(inp.jacobgeo, cloc))[n];
      }
      if (n == 0) {
        s_bmag_corn = (const double *)gkyl_array_cfetch(inp.bmag_corn, cloc);
      }
    }
    __syncthreads();

    double *row = &rows[threadIdx.x * ROW];
    const double *bmag_corn = s_bmag_corn;
    const long npass = (vel_volume + NTHREADS - 1) / NTHREADS;
    double m0[NCB] = {0.0, 0.0, 0.0, 0.0};
    int nrows = 0;

    for (long pass = 0; pass < npass; ++pass) {
      const long vlin = pass * (long)NTHREADS + (long)threadIdx.x;
      const long rem = vel_volume - pass * (long)NTHREADS;
      nrows = (rem < NTHREADS) ? (int)rem : NTHREADS;
      if (vlin < vel_volume) {
        gk_max_proj_2x2v_inv_idx_trailing<CDIM, PDIM>(&phase_range, vlin, pidx);
        const long ploc = gkyl_range_idx(&phase_range, pidx);
        const double *vmap =
          (const double *)gkyl_array_cfetch(inp.vmap, gkyl_range_idx(&inp.vel_range, pidx + CDIM));
        const double jacobvel = *(const double *)gkyl_array_cfetch(inp.jacobvel, ploc);
        gk_max_proj_2x2v_cell<BiMaxwellian>(
          &inp, nodal_to_modal, node_upar, node_tpar, node_tperp, node_bmag, node_expamp, vmap,
          jacobvel, row
        );
        inl::mom_gyrokinetic_M0_2x2v_ser_p1(inp.dx, vmap, inp.mass, 0.0, bmag_corn, 0, row, m0);
        row_loc[threadIdx.x] = ploc;
      }
      if (pass < npass - 1) {
        __syncthreads();
        gk_max_proj_2x2v_copy_rows<true>(rows, row_loc, nrows, f_maxwellian);
        __syncthreads();
      }
    }
    warp_reduce_cta_sum<NTHREADS, NCB, false>(m0, partial, density);

    if (threadIdx.x < 32) {
      if (DivideJacobgeo) {
        gk_max_proj_2x2v_div(density, s_jgeo, den_eff, div_tile);
        gk_max_proj_2x2v_div(s_moms, den_eff, num_ratio, div_tile);
      } else {
        gk_max_proj_2x2v_div(s_moms, density, num_ratio, div_tile);
      }
    }
    __syncthreads();

    for (long pass = npass - 1; pass >= 0; --pass) {
      if (pass < npass - 1) {
        nrows = NTHREADS;
        const long vlin = pass * (long)NTHREADS + (long)threadIdx.x;
        gk_max_proj_2x2v_inv_idx_trailing<CDIM, PDIM>(&phase_range, vlin, pidx);
        row_loc[threadIdx.x] = gkyl_range_idx(&phase_range, pidx);
        __syncthreads();
        gk_max_proj_2x2v_copy_rows<false>(rows, row_loc, nrows, f_maxwellian);
        __syncthreads();
      }
      if (threadIdx.x < nrows) {
        inl::binop_cross_mul_2x2v_gkhyb_p1(num_ratio, row, row);
      }
      __syncthreads();
      gk_max_proj_2x2v_copy_rows<true>(rows, row_loc, nrows, f_maxwellian);
      __syncthreads();
    }
  } // conf_idx
}

extern "C" struct gk_max_proj_2x2v *
gk_max_proj_2x2v_cu_dev_new(
  const struct gkyl_gk_maxwellian_proj_on_basis_inp *inp, const struct gkyl_array *ordinates_ho,
  const struct gkyl_array *conf_ordinates_ho, const struct gkyl_array *conf_basis_at_ords_ho,
  const struct gkyl_mat *nodal_to_modal_ho
)
{
  constexpr int NQ = GK_MAX_PROJ_2X2V_NQ, NB = GK_MAX_PROJ_2X2V_NB;
  constexpr int NCQ = GK_MAX_PROJ_2X2V_NCQ, NCB = GK_MAX_PROJ_2X2V_NCB;
  constexpr int NQ_VPAR = GK_MAX_PROJ_2X2V_NQ_VPAR, NQ_MU = GK_MAX_PROJ_2X2V_NQ_MU;
  const struct gkyl_basis *cbasis = inp->conf_basis, *pbasis = inp->phase_basis;

  if (cbasis->ndim != GK_MAX_PROJ_2X2V_CDIM || pbasis->ndim != GK_MAX_PROJ_2X2V_PDIM ||
      cbasis->b_type != GKYL_BASIS_MODAL_SERENDIPITY || cbasis->poly_order != 1 ||
      pbasis->b_type != GKYL_BASIS_MODAL_GKHYBRID || pbasis->num_basis != NB ||
      (inp->quad_type != GKYL_GAUSS_QUAD && inp->quad_type != GKYL_POSITIVITY_QUAD) ||
      ordinates_ho->size != NQ || conf_ordinates_ho->size != NCQ) {
    return 0;
  }

  double ord_vpar[NQ_VPAR], ord_mu[NQ_MU];
  for (int iv = 0; iv < NQ_VPAR; ++iv) {
    ord_vpar[iv] = ((const double *)gkyl_array_cfetch(ordinates_ho, iv * NQ_MU))[2];
  }
  for (int im = 0; im < NQ_MU; ++im) {
    ord_mu[im] = ((const double *)gkyl_array_cfetch(ordinates_ho, im))[3];
  }
  for (int n = 0; n < NQ; ++n) {
    const double *ord = (const double *)gkyl_array_cfetch(ordinates_ho, n);
    const double *conf_ord = (const double *)gkyl_array_cfetch(conf_ordinates_ho, n / (NQ / NCQ));
    if (ord[0] != conf_ord[0] || ord[1] != conf_ord[1] ||
        ord[2] != ord_vpar[(n / NQ_MU) % NQ_VPAR] || ord[3] != ord_mu[n % NQ_MU]) {
      return 0;
    }
  }

  struct gk_max_proj_2x2v *proj = (struct gk_max_proj_2x2v *)gkyl_malloc(sizeof(*proj));
  proj->bimaxwellian = inp->bimaxwellian;
  proj->divide_jacobgeo = inp->divide_jacobgeo;

  struct gk_max_proj_2x2v_cu_inp *kin = &proj->inp;
  for (int iv = 0; iv < NQ_VPAR; ++iv) {
    kin->ord_vpar[iv] = ord_vpar[iv];
  }
  for (int im = 0; im < NQ_MU; ++im) {
    kin->ord_mu[im] = ord_mu[im];
  }
  for (int n = 0; n < NQ; ++n) {
    for (int k = 0; k < NB; ++k) {
      kin->nodal_to_modal[k * NQ + n] = gkyl_mat_get(nodal_to_modal_ho, k, n);
    }
  }
  for (int n = 0; n < NCQ; ++n) {
    const double *b_ord = (const double *)gkyl_array_cfetch(conf_basis_at_ords_ho, n);
    for (int k = 0; k < NCB; ++k) {
      kin->conf_basis_at_ords[n * NCB + k] = b_ord[k];
    }
  }
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    kin->dx[d] = inp->phase_grid->dx[d];
  }
  kin->mass = inp->mass;
  kin->vdim_phys = 3;

  proj->vel_map = gkyl_velocity_map_acquire(inp->vel_map);
  proj->gk_geom = gkyl_gk_geometry_acquire(inp->gk_geom);
  kin->vmap = proj->vel_map->vmap->on_dev;
  kin->jacobvel = proj->vel_map->jacobvel->on_dev;
  kin->vel_range = proj->vel_map->local_ext_vel;
  kin->bmag_corn = proj->gk_geom->geo_corn.bmag->on_dev;
  kin->jacobgeo = proj->gk_geom->geo_int.jacobgeo->on_dev;

  return proj;
}

extern "C" void
gk_max_proj_2x2v_advance_cu(
  const struct gkyl_gk_maxwellian_proj_on_basis *up, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *moms_maxwellian, bool use_jacobtot,
  struct gkyl_array *f_maxwellian
)
{
  if (phase_range->volume <= 0 || phase_range->iac[GK_MAX_PROJ_2X2V_CDIM] <= 0) {
    return;
  }
  const long nconf = phase_range->volume / phase_range->iac[GK_MAX_PROJ_2X2V_CDIM];
  if (nconf <= 0) {
    return;
  }
  const struct gkyl_array *expamp_fac_quad = use_jacobtot ? up->jacobtot_quad : up->bmag_quad;
  const struct gk_max_proj_2x2v *proj = up->proj_2x2v;
  const unsigned int nblocks = (unsigned int)(nconf > 65535L ? 65535L : nconf);

  if (proj->bimaxwellian) {
    if (proj->divide_jacobgeo) {
      gk_max_proj_2x2v_cu_ker<true, true>
        <<<nblocks, GK_MAX_PROJ_2X2V_NTHREADS, 0, gkyl_cu_active_stream()>>>(
          proj->inp, *phase_range, *conf_range, nconf, moms_maxwellian->on_dev,
          up->bmag_quad->on_dev, expamp_fac_quad->on_dev, f_maxwellian->on_dev
        );
    } else {
      gk_max_proj_2x2v_cu_ker<true, false>
        <<<nblocks, GK_MAX_PROJ_2X2V_NTHREADS, 0, gkyl_cu_active_stream()>>>(
          proj->inp, *phase_range, *conf_range, nconf, moms_maxwellian->on_dev,
          up->bmag_quad->on_dev, expamp_fac_quad->on_dev, f_maxwellian->on_dev
        );
    }
  } else {
    if (proj->divide_jacobgeo) {
      gk_max_proj_2x2v_cu_ker<false, true>
        <<<nblocks, GK_MAX_PROJ_2X2V_NTHREADS, 0, gkyl_cu_active_stream()>>>(
          proj->inp, *phase_range, *conf_range, nconf, moms_maxwellian->on_dev,
          up->bmag_quad->on_dev, expamp_fac_quad->on_dev, f_maxwellian->on_dev
        );
    } else {
      gk_max_proj_2x2v_cu_ker<false, false>
        <<<nblocks, GK_MAX_PROJ_2X2V_NTHREADS, 0, gkyl_cu_active_stream()>>>(
          proj->inp, *phase_range, *conf_range, nconf, moms_maxwellian->on_dev,
          up->bmag_quad->on_dev, expamp_fac_quad->on_dev, f_maxwellian->on_dev
        );
    }
  }
}

extern "C" void
gk_max_proj_2x2v_release(struct gk_max_proj_2x2v *proj)
{
  gkyl_velocity_map_release(proj->vel_map);
  gkyl_gk_geometry_release(proj->gk_geom);
  gkyl_free(proj);
}
