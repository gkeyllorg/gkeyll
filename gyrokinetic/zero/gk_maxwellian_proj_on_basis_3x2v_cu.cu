/* -*- c++ -*- */

// Projection of a gyrokinetic Maxwellian on the 3x2v p1 GK hybrid basis on the GPU, with its
// density correction, in one kernel. CTA c handles configuration cell c of the phase range: it
// evaluates the Maxwellian at the 48 quadrature nodes of each of its velocity cells, maps the nodal
// values to the 48 modal coefficients, sums the cells' density moment, divides the target density
// by it (weak division) and rescales the coefficients with the ratio (weak conf*phase product).
// These are the steps of the generic path (gk_maxwellian_proj_on_basis_cu.cu: quadrature-moment
// and f_quad kernels, cuBLAS nodal-to-modal product, M0 moment, weak division, conf*phase
// multiplication) with the same expressions and generated kernels, the nodal-to-modal sums in
// node order; the coefficients stay in shared memory until the rescaled ones are written once.

#include <cublas_v2.h>
#include <cuda_runtime.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_cu_capture_check_priv.h>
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

#include <assert.h>

#include <gkyl_gpu_arch_priv.h>
#include <gkyl_mat_warp_lu_priv.h>
#include <gkyl_gk_3x2v_cu_priv.h>

// The generated basis kernels declare variables some of them never use (diagnostic 177).
#pragma nv_diag_suppress 177
namespace gk_max_proj_3x2v_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../../core/ker/basis/basis_eval_ser.c"
#include "../../core/ker/bin_op/binop_cross_mul_3x2v_gkhyb_p1.c"
#include "../../core/ker/bin_op/binop_div_set_3d_ser_p1.c"
#include "../ker/mom_gyrokinetic/mom_gyrokinetic_3x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace gk_max_proj_3x2v_inl

// Dimensions, basis sizes and quadrature nodes of the 3x2v p1 GK hybrid projection: 2 Gauss nodes per
// configuration direction and in mu, 3 in vpar (p2 in vpar). Node n of a phase cell is
// (configuration node n / 6, vpar node (n / 2) % 3, mu node n % 2), as get_qrange and
// init_quad_values number them (row-major, last index fastest).
enum {
  GK_MAX_PROJ_3X2V_CDIM = 3,
  GK_MAX_PROJ_3X2V_PDIM = 5,
  GK_MAX_PROJ_3X2V_NCB = 8, // configuration basis functions
  GK_MAX_PROJ_3X2V_NCQ = 8, // configuration-space nodes
  GK_MAX_PROJ_3X2V_NB = 48, // phase basis functions
  GK_MAX_PROJ_3X2V_NQ = 48, // phase-space nodes
  GK_MAX_PROJ_3X2V_NQ_VPAR = 3,
  GK_MAX_PROJ_3X2V_NQ_MU = 2
};

// Threads per CTA (one velocity cell each, 16 x 8 velocity cells in one pass), and the stride in
// doubles of a cell's coefficients in the CTA's shared copy: odd, so that the threads of a warp
// reading one coefficient of consecutive cells read distinct banks.
static constexpr int GK_MAX_PROJ_3X2V_NTHREADS = 128;
static constexpr int GK_MAX_PROJ_3X2V_ROW = GK_MAX_PROJ_3X2V_NB + 1;

// What the generic path adds to the Maxwellian at every node (its value where T/m <= 0).
static constexpr double GK_MAX_PROJ_3X2V_F_FLOOR = 1.0e-40;

// What the kernel reads besides the moments, the geometry at the quadrature nodes and f: constant
// tables and device arrays. The kernel receives it as a __grid_constant__ parameter (no per-thread
// copy); each CTA copies the nodal-to-modal matrix into shared memory, because as constant-bank
// operands its 18 KB miss the immediate-constant cache.
struct gk_max_proj_3x2v_cu_inp {
  double nodal_to_modal[GK_MAX_PROJ_3X2V_NB * GK_MAX_PROJ_3X2V_NQ]; // w_n b_k(x_n) at [k NQ + n].
  double conf_basis_at_ords[GK_MAX_PROJ_3X2V_NCQ * GK_MAX_PROJ_3X2V_NCB]; // b_k(x_n) at [n NCB + k].
  double ord_vpar[GK_MAX_PROJ_3X2V_NQ_VPAR], ord_mu[GK_MAX_PROJ_3X2V_NQ_MU]; // Velocity ordinates.
  double dx[GKYL_MAX_DIM]; // Phase-space cell lengths (the M0 kernel's dxv).
  double mass; // Of the species.
  int vdim_phys; // 3: the power of 2 pi T/m in the Maxwellian's amplitude.
  const struct gkyl_array *vmap; // Velocity mapping, on vel_range (device array).
  const struct gkyl_array *jacobvel; // Velocity-space Jacobian, phase space (device array).
  const struct gkyl_array *bmag_corn; // bmag at the corners, an argument of the M0 kernel (device).
  struct gkyl_range vel_range; // Range of vmap.
};

struct gk_max_proj_3x2v {
  struct gk_max_proj_3x2v_cu_inp inp; // Kernel inputs (device pointers).
  struct gkyl_velocity_map *vel_map; // References held for inp's device arrays.
  struct gk_geometry *gk_geom;
};

// The 48 modal coefficients of the Maxwellian in one velocity cell, before the density correction:
// the f_quad kernel's nodal values (node_* hold the cell's configuration-node quantities) multiplied
// by the nodal-to-modal matrix (shared copy), each coefficient summed over the nodes in order.
__device__ __forceinline__ static void
gk_max_proj_3x2v_cell(
  const struct gk_max_proj_3x2v_cu_inp *inp, const double *nodal_to_modal, const double *node_upar,
  const double *node_tm, const double *node_bmag, const double *node_expamp, const double *vmap,
  double jacobvel, double *row
)
{
  namespace inl = gk_max_proj_3x2v_inl;
  constexpr int NQ_VPAR = GK_MAX_PROJ_3X2V_NQ_VPAR, NQ_MU = GK_MAX_PROJ_3X2V_NQ_MU;
  // Physical vpar and mu at the cell's ordinates (vmap holds the two 1D p1 maps in turn).
  double vpar[NQ_VPAR], mu[NQ_MU];
#pragma unroll
  for (int i = 0; i < NQ_VPAR; ++i) {
    vpar[i] = inl::eval_expand_1d_ser_p1(&inp->ord_vpar[i], vmap);
  }
#pragma unroll
  for (int i = 0; i < NQ_MU; ++i) {
    mu[i] = inl::eval_expand_1d_ser_p1(&inp->ord_mu[i], vmap + 2);
  }

  double fq[GK_MAX_PROJ_3X2V_NQ];
#pragma unroll
  for (int cq = 0; cq < GK_MAX_PROJ_3X2V_NCQ; ++cq) {
    const double tm = node_tm[cq];
#pragma unroll
    for (int iv = 0; iv < NQ_VPAR; ++iv) {
      const double efact_vpar = pow(vpar[iv] - node_upar[cq], 2) / (2.0 * tm);
#pragma unroll
      for (int im = 0; im < NQ_MU; ++im) {
        double efact = 0.0;
        efact += efact_vpar;
        efact += mu[im] * node_bmag[cq] / (inp->mass * tm);
        fq[(cq * NQ_VPAR + iv) * NQ_MU + im] =
          tm > 0.0 ? GK_MAX_PROJ_3X2V_F_FLOOR + jacobvel * node_expamp[cq] * exp(-efact) :
                     GK_MAX_PROJ_3X2V_F_FLOOR;
      }
    }
  }

#pragma unroll
  for (int k = 0; k < GK_MAX_PROJ_3X2V_NB; ++k) {
    double fk = 0.0;
#pragma unroll
    for (int n = 0; n < GK_MAX_PROJ_3X2V_NQ; ++n) {
      fk += nodal_to_modal[k * GK_MAX_PROJ_3X2V_NQ + n] * fq[n];
    }
    row[k] = fk;
  }
}

// out = lop / rop, the weak division of two configuration-space fields in one cell by the calling
// warp: the generated set kernel fills the warp's shared tile, the warp solves it with partial
// pivoting (the steps of dg_bin_ops_div_cell in dg_bin_ops_cu.cu); lanes 0-7 store the solution.
__device__ static void
gk_max_proj_3x2v_div(double *tile, const double *lop, const double *rop, double *out)
{
  constexpr int N = GK_MAX_PROJ_3X2V_NCB;
  constexpr int ld = mat_warp_lu_ld(N), tile_size = mat_warp_lu_tile_size(N);
  const int lane = mat_warp_lu_lane();
  for (int t = lane; t < tile_size; t += 32) {
    tile[t] = 0.0;
  }
  __syncwarp();
  if (lane == 0) {
    struct gkyl_mat lhs = {ld, N, tile}, rhs = {N, 1, tile + ld * N};
    gk_max_proj_3x2v_inl::binop_div_set_3d_ser_p1(&lhs, &rhs, lop, rop);
  }
  __syncwarp();
  double sol;
  const int info = mat_warp_lu_solve<N, ld>(tile, tile + ld * N, &sol);
  assert(info == 0);
  if (lane < N) {
    out[lane] = info == 0 ? sol : NAN;
  }
  __syncwarp();
}

// Copy the nrows cells' coefficients between the CTA's shared copy (stride ROW) and f (rows at array
// indices loc[r]), consecutive threads on consecutive coefficients. Called by every thread.
template <bool TO_GLOBAL>
__device__ __forceinline__ static void
gk_max_proj_3x2v_copy_rows(double *rows, const long *loc, int nrows, struct gkyl_array *f)
{
  constexpr int NB = GK_MAX_PROJ_3X2V_NB;
  for (int i = threadIdx.x; i < nrows * NB; i += GK_MAX_PROJ_3X2V_NTHREADS) {
    const int r = i / NB, k = i - r * NB;
    double *fk = (double *)gkyl_array_fetch(f, loc[r]) + k;
    if (TO_GLOBAL) {
      *fk = rows[r * GK_MAX_PROJ_3X2V_ROW + k];
    } else {
      rows[r * GK_MAX_PROJ_3X2V_ROW + k] = *fk;
    }
  }
}

template <int PDIM>
__device__ __forceinline__ static void
gk_max_proj_3x2v_inv_idx(const struct gkyl_range *range, long loc, int *idx)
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
__device__ __forceinline__ static void
gk_max_proj_3x2v_inv_idx_trailing(const struct gkyl_range *range, long loc, int *idx)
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

// The density-corrected Maxwellian of configuration cells assigned to this CTA via a grid-stride
// loop over conf_idx in [0, nconf), stored in f_maxwellian. moms_maxwellian holds (n, upar, T/m)
// on conf_range; bmag_quad and expamp_fac_quad (bmag or the total Jacobian) hold the geometry at
// the configuration nodes. The velocity cells are taken NTHREADS at a time; when there are more,
// each pass stores its uncorrected coefficients and the correction reloads them, the last pass's
// still in shared memory. The dynamic shared memory holds the NTHREADS cells' coefficients
// (stride ROW), then the nodal-to-modal matrix.
__global__ static void
__launch_bounds__(GK_MAX_PROJ_3X2V_NTHREADS) gk_max_proj_3x2v_cu_ker(
  const __grid_constant__ struct gk_max_proj_3x2v_cu_inp inp, const struct gkyl_range phase_range,
  const struct gkyl_range conf_range, long nconf,
  const struct gkyl_array *GKYL_RESTRICT moms_maxwellian,
  const struct gkyl_array *GKYL_RESTRICT bmag_quad,
  const struct gkyl_array *GKYL_RESTRICT expamp_fac_quad,
  struct gkyl_array *GKYL_RESTRICT f_maxwellian
)
{
  namespace inl = gk_max_proj_3x2v_inl;
  constexpr int CDIM = GK_MAX_PROJ_3X2V_CDIM, PDIM = GK_MAX_PROJ_3X2V_PDIM;
  constexpr int NCB = GK_MAX_PROJ_3X2V_NCB, NCQ = GK_MAX_PROJ_3X2V_NCQ;
  constexpr int NTHREADS = GK_MAX_PROJ_3X2V_NTHREADS, ROW = GK_MAX_PROJ_3X2V_ROW;
  extern __shared__ double gk_max_proj_3x2v_rows[];
  double *nodal_to_modal = &gk_max_proj_3x2v_rows[NTHREADS * ROW];
  for (int i = threadIdx.x; i < GK_MAX_PROJ_3X2V_NB * GK_MAX_PROJ_3X2V_NQ; i += NTHREADS) {
    nodal_to_modal[i] = inp.nodal_to_modal[i];
  }
  __shared__ double node_upar[NCQ], node_tm[NCQ], node_bmag[NCQ], node_expamp[NCQ];
  __shared__ double partial[NTHREADS / 32 * NCB], density[NCB], num_ratio[NCB];
  __shared__ double tile[mat_warp_lu_tile_size(NCB)];
  __shared__ long row_loc[NTHREADS];
  int pidx[PDIM];

  const long vel_volume = phase_range.iac[CDIM];
  for (long conf_idx = (long)blockIdx.x; conf_idx < nconf; conf_idx += (long)gridDim.x) {
    gk_max_proj_3x2v_inv_idx<PDIM>(&phase_range, conf_idx * vel_volume, pidx);
    const long cloc = gkyl_range_idx(&conf_range, pidx);
    const double *moms = (const double *)gkyl_array_cfetch(moms_maxwellian, cloc);

    // n, upar, T/m and the exponential's amplitude at the configuration nodes (moms_quad kernel).
    if (threadIdx.x < NCQ) {
      const int n = threadIdx.x;
      const double *b_ord = &inp.conf_basis_at_ords[n * NCB];
      double n_quad = 0.0, upar_quad = 0.0, tm_quad = 0.0;
      for (int k = 0; k < NCB; ++k) {
        n_quad += moms[k] * b_ord[k];
        upar_quad += moms[NCB + k] * b_ord[k];
        tm_quad += moms[2 * NCB + k] * b_ord[k];
      }
      double expamp = 0.0;
      if ((n_quad > 0.0) && (tm_quad > 0.0)) {
        expamp = n_quad / (sqrt(pow(2.0 * GKYL_PI * tm_quad, inp.vdim_phys)));
      }
      expamp *= ((const double *)gkyl_array_cfetch(expamp_fac_quad, cloc))[n];
      node_upar[n] = upar_quad;
      node_tm[n] = tm_quad;
      node_bmag[n] = ((const double *)gkyl_array_cfetch(bmag_quad, cloc))[n];
      node_expamp[n] = expamp;
    }
    __syncthreads();

    // Uncorrected coefficients, and the density moment of the CTA's cells (thread t adds the cells
    // t, t + NTHREADS, ... as mom_calc_gk_3x2v_cu_ker does).
    double *row = &gk_max_proj_3x2v_rows[threadIdx.x * ROW];
    const double *bmag_corn = (const double *)gkyl_array_cfetch(inp.bmag_corn, cloc);
    const long npass = (vel_volume + (long)NTHREADS - 1L) / (long)NTHREADS;
    double m0[NCB];
#pragma unroll
    for (int k = 0; k < NCB; ++k) {
      m0[k] = 0.0;
    }
    int nrows = 0;
    for (long pass = 0; pass < npass; ++pass) {
      const long vlin = pass * (long)NTHREADS + (long)threadIdx.x;
      const long rem = vel_volume - pass * (long)NTHREADS;
      nrows = (rem < NTHREADS) ? (int)rem : NTHREADS;
      if (vlin < vel_volume) {
        gk_max_proj_3x2v_inv_idx_trailing<CDIM, PDIM>(&phase_range, vlin, pidx);
        const long ploc = gkyl_range_idx(&phase_range, pidx);
        const double *vmap =
          (const double *)gkyl_array_cfetch(inp.vmap, gkyl_range_idx(&inp.vel_range, pidx + CDIM));
        const double jacobvel = *(const double *)gkyl_array_cfetch(inp.jacobvel, ploc);
        gk_max_proj_3x2v_cell(
          &inp, nodal_to_modal, node_upar, node_tm, node_bmag, node_expamp, vmap, jacobvel, row
        );
        inl::mom_gyrokinetic_M0_3x2v_ser_p1(inp.dx, vmap, inp.mass, 0.0, bmag_corn, 0, row, m0);
        row_loc[threadIdx.x] = ploc;
      }
      if (pass < npass - 1) {
        __syncthreads();
        gk_max_proj_3x2v_copy_rows<true>(gk_max_proj_3x2v_rows, row_loc, nrows, f_maxwellian);
        __syncthreads();
      }
    }
    gk_3x2v_cu_cta_sum<NTHREADS, NCB, false>(m0, partial, density);

    // num_ratio = n / M0 (the density moment needs no Jacobian division on this path).
    if (threadIdx.x < 32) {
      gk_max_proj_3x2v_div(tile, moms, density, num_ratio);
    }
    __syncthreads();

    // Rescale: the last pass's cells from shared memory, then the earlier passes' reloaded.
    for (long pass = npass - 1; pass >= 0; --pass) {
      if (pass < npass - 1) {
        nrows = NTHREADS;
        const long vlin = pass * (long)NTHREADS + (long)threadIdx.x;
        gk_max_proj_3x2v_inv_idx_trailing<CDIM, PDIM>(&phase_range, vlin, pidx);
        row_loc[threadIdx.x] = gkyl_range_idx(&phase_range, pidx);
        __syncthreads();
        gk_max_proj_3x2v_copy_rows<false>(gk_max_proj_3x2v_rows, row_loc, nrows, f_maxwellian);
        __syncthreads();
      }
      if (threadIdx.x < nrows) {
        inl::binop_cross_mul_3x2v_gkhyb_p1(num_ratio, row, row);
      }
      __syncthreads();
      gk_max_proj_3x2v_copy_rows<true>(gk_max_proj_3x2v_rows, row_loc, nrows, f_maxwellian);
      __syncthreads();
    }
  } // conf_idx
}

// Dynamic shared memory of a CTA: the NTHREADS cells' coefficients and the nodal-to-modal matrix.
static constexpr size_t GK_MAX_PROJ_3X2V_SMEM_BYTES =
  sizeof(double) *
  (GK_MAX_PROJ_3X2V_NTHREADS * GK_MAX_PROJ_3X2V_ROW + GK_MAX_PROJ_3X2V_NB * GK_MAX_PROJ_3X2V_NQ);

struct gk_max_proj_3x2v *
gk_max_proj_3x2v_cu_dev_new(
  const struct gkyl_gk_maxwellian_proj_on_basis_inp *inp, const struct gkyl_array *ordinates_ho,
  const struct gkyl_array *conf_ordinates_ho, const struct gkyl_array *conf_basis_at_ords_ho,
  const struct gkyl_mat *nodal_to_modal_ho
)
{
  constexpr int NQ = GK_MAX_PROJ_3X2V_NQ, NB = GK_MAX_PROJ_3X2V_NB;
  constexpr int NCQ = GK_MAX_PROJ_3X2V_NCQ, NCB = GK_MAX_PROJ_3X2V_NCB;
  constexpr int NQ_VPAR = GK_MAX_PROJ_3X2V_NQ_VPAR, NQ_MU = GK_MAX_PROJ_3X2V_NQ_MU;
  const struct gkyl_basis *cbasis = inp->conf_basis, *pbasis = inp->phase_basis;
  if (cbasis->ndim != GK_MAX_PROJ_3X2V_CDIM || pbasis->ndim != GK_MAX_PROJ_3X2V_PDIM ||
      cbasis->b_type != GKYL_BASIS_MODAL_SERENDIPITY || cbasis->poly_order != 1 ||
      pbasis->b_type != GKYL_BASIS_MODAL_GKHYBRID || pbasis->num_basis != NB ||
      inp->quad_type != GKYL_GAUSS_QUAD || inp->bimaxwellian || inp->divide_jacobgeo ||
      ordinates_ho->size != NQ || conf_ordinates_ho->size != NCQ) {
    return 0;
  }
  // The velocity ordinates, read off the nodes of configuration node 0, and the node numbering
  // the kernel assumes, checked on every node.
  double ord_vpar[NQ_VPAR], ord_mu[NQ_MU];
  for (int iv = 0; iv < NQ_VPAR; ++iv) {
    ord_vpar[iv] = ((const double *)gkyl_array_cfetch(ordinates_ho, iv * NQ_MU))[3];
  }
  for (int im = 0; im < NQ_MU; ++im) {
    ord_mu[im] = ((const double *)gkyl_array_cfetch(ordinates_ho, im))[4];
  }
  for (int n = 0; n < NQ; ++n) {
    const double *ord = (const double *)gkyl_array_cfetch(ordinates_ho, n);
    const double *conf_ord = (const double *)gkyl_array_cfetch(conf_ordinates_ho, n / (NQ / NCQ));
    bool numbered = ord[3] == ord_vpar[(n / NQ_MU) % NQ_VPAR] && ord[4] == ord_mu[n % NQ_MU];
    for (int d = 0; d < GK_MAX_PROJ_3X2V_CDIM; ++d) {
      numbered = numbered && ord[d] == conf_ord[d];
    }
    if (!numbered) {
      return 0;
    }
  }

  // The kernel needs more dynamic shared memory than the default launch limit; a device whose
  // opt-in limit is smaller keeps the generic path. Nothing is allocated yet.
  const cudaError_t admit =
    gpu_arch_admit_dynamic_smem(gk_max_proj_3x2v_cu_ker, GK_MAX_PROJ_3X2V_SMEM_BYTES);
  if (admit == cudaErrorInvalidValue) {
    return 0;
  }
  gkyl_cu_check_capture(admit);

  struct gk_max_proj_3x2v *proj = (struct gk_max_proj_3x2v *)gkyl_malloc(sizeof(*proj));
  struct gk_max_proj_3x2v_cu_inp *kin = &proj->inp;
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

  return proj;
}

void
gk_max_proj_3x2v_advance_cu(
  const struct gkyl_gk_maxwellian_proj_on_basis *up, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *moms_maxwellian, bool use_jacobtot,
  struct gkyl_array *f_maxwellian
)
{
  if (phase_range->volume <= 0 || phase_range->iac[GK_MAX_PROJ_3X2V_CDIM] <= 0) {
    return;
  }
  const long nconf = phase_range->volume / phase_range->iac[GK_MAX_PROJ_3X2V_CDIM];
  if (nconf <= 0) {
    return;
  }
  const unsigned int nblocks = (unsigned int)(nconf > 65535L ? 65535L : nconf);
  const struct gkyl_array *expamp_fac_quad = use_jacobtot ? up->jacobtot_quad : up->bmag_quad;
  gk_max_proj_3x2v_cu_ker<<<
    nblocks, GK_MAX_PROJ_3X2V_NTHREADS, GK_MAX_PROJ_3X2V_SMEM_BYTES, gkyl_cu_active_stream()>>>(
    up->proj_3x2v->inp, *phase_range, *conf_range, nconf, moms_maxwellian->on_dev,
    up->bmag_quad->on_dev, expamp_fac_quad->on_dev, f_maxwellian->on_dev
  );
}

void
gk_max_proj_3x2v_release(struct gk_max_proj_3x2v *proj)
{
  gkyl_velocity_map_release(proj->vel_map);
  gkyl_gk_geometry_release(proj->gk_geom);
  gkyl_free(proj);
}
