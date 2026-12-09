/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) 1x_ser_p1 parallel FEM projection kernels
// and Thomas / Sherman-Morrison direct tridiagonal solver.
// Compiled with -rdc=false in Makefile-gyrokinetic for STACK:0, LOCAL:0.

#include <math.h>
#include <stdlib.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_fem_parproj_1x_priv.h>
#include <gkyl_mat_triples.h>
#include <gkyl_range.h>
}

static constexpr int FEM_1X_SMEM_MAX_CELLS = 1024;
static constexpr double FEM_INV_SQRT2 = 0.7071067811865476;
static constexpr double FEM_INV_SQRT6 = 0.408248290463863;
static constexpr double FEM_SQRT3_OVER_2 = 1.2247448713915892;
static constexpr double FEM_INV_SQRT12 = 0.28867513459481287;

// Evaluate cell (c_lo, c_hi) nodal RHS contributions matching
// fem_parproj_src_stencil_{noweight,weighted}_1x_ser_p1_*.
template <bool HasWeightRhs>
__device__ static inline void
fem_parproj_1x_p1_cell_rhs_eval(
  const double *GKYL_RESTRICT w, const double *GKYL_RESTRICT rho, double &c_lo, double &c_hi
)
{
  if (HasWeightRhs) {
    double r0 = rho[0], r1 = rho[1];
    double w0 = w[0], w1 = w[1];
    c_lo = 0.5 * r1 * w1 - FEM_INV_SQRT12 * r0 * w1 - FEM_INV_SQRT12 * w0 * r1 + 0.5 * r0 * w0;
    c_hi = 0.5 * r1 * w1 + FEM_INV_SQRT12 * r0 * w1 + FEM_INV_SQRT12 * w0 * r1 + 0.5 * r0 * w0;
  } else {
    double r0 = rho[0], r1 = rho[1];
    c_lo = FEM_INV_SQRT2 * r0 - FEM_INV_SQRT6 * r1;
    c_hi = FEM_INV_SQRT6 * r1 + FEM_INV_SQRT2 * r0;
  }
}

template <int BcDiri>
__device__ static inline double
fem_parproj_1x_p1_diri_lower(const double *GKYL_RESTRICT phibc_p)
{
  if (BcDiri == 1) {
    // Lower ghost right face (+1): sqrt(3/2)*phi[1] + 1/sqrt(2)*phi[0]
    return FEM_SQRT3_OVER_2 * phibc_p[1] + FEM_INV_SQRT2 * phibc_p[0];
  } else {
    // Lower skin left face (-1): 1/sqrt(2)*phi[0] - sqrt(3/2)*phi[1]
    return FEM_INV_SQRT2 * phibc_p[0] - FEM_SQRT3_OVER_2 * phibc_p[1];
  }
}

template <int BcDiri>
__device__ static inline double
fem_parproj_1x_p1_diri_upper(const double *GKYL_RESTRICT phibc_p)
{
  if (BcDiri == 1) {
    // Upper ghost left face (-1): 1/sqrt(2)*phi[0] - sqrt(3/2)*phi[1]
    return FEM_INV_SQRT2 * phibc_p[0] - FEM_SQRT3_OVER_2 * phibc_p[1];
  } else {
    // Upper skin right face (+1): sqrt(3/2)*phi[1] + 1/sqrt(2)*phi[0]
    return FEM_SQRT3_OVER_2 * phibc_p[1] + FEM_INV_SQRT2 * phibc_p[0];
  }
}

template <bool IsPeriodic, int BcDiri, bool HasWeightRhs>
__global__ static void
gkyl_fem_parproj_set_rhs_1x_ser_p1_ker(
  double *GKYL_RESTRICT rhs_global, const struct gkyl_array *GKYL_RESTRICT rhsin,
  const struct gkyl_array *GKYL_RESTRICT weight, const struct gkyl_array *GKYL_RESTRICT phibc,
  struct gkyl_range range
)
{
  int lo = range.lower[0];
  long parnum_cells = (long)range.upper[0] - (long)lo + 1L;
  long n_nodes = IsPeriodic ? parnum_cells : (parnum_cells + 1L);

  // One thread per global node computes its exact sum with zero atomics.
  for (long k = (long)threadIdx.x + (long)blockIdx.x * (long)blockDim.x; k < n_nodes;
       k += (long)gridDim.x * (long)blockDim.x) {
    if (!IsPeriodic && BcDiri != 0 && k == 0) {
      int idx_bc[1];
      idx_bc[0] = (BcDiri == 1) ? (lo - 1) : lo;
      const double *phibc_p =
        (const double *)gkyl_array_cfetch(phibc, gkyl_range_idx(&range, idx_bc));
      rhs_global[0] = fem_parproj_1x_p1_diri_lower<BcDiri>(phibc_p);
      continue;
    }
    if (!IsPeriodic && BcDiri != 0 && k == parnum_cells) {
      int idx_bc[1];
      idx_bc[0] = (BcDiri == 1) ? (int)((long)lo + parnum_cells) :
                                  (int)((long)lo + parnum_cells - 1L);
      const double *phibc_p =
        (const double *)gkyl_array_cfetch(phibc, gkyl_range_idx(&range, idx_bc));
      rhs_global[k] = fem_parproj_1x_p1_diri_upper<BcDiri>(phibc_p);
      continue;
    }

    double sum = 0.0;
    // Left-adjacent cell contributing its right node (c_hi) to node k.
    bool has_prev = IsPeriodic || (k > 0);
    if (has_prev) {
      long c_prev = (k == 0) ? (parnum_cells - 1L) : (k - 1L);
      int idx_p[1] = {(int)((long)lo + c_prev)};
      long lin_p = gkyl_range_idx(&range, idx_p);
      const double *rho_p = (const double *)gkyl_array_cfetch(rhsin, lin_p);
      const double *w_p = HasWeightRhs ? (const double *)gkyl_array_cfetch(weight, lin_p) : NULL;
      double c_lo, c_hi;
      fem_parproj_1x_p1_cell_rhs_eval<HasWeightRhs>(w_p, rho_p, c_lo, c_hi);
      sum += c_hi;
    }
    // Right-adjacent cell contributing its left node (c_lo) to node k.
    bool has_curr = IsPeriodic || (k < parnum_cells);
    if (has_curr) {
      int idx_c[1] = {(int)((long)lo + k)};
      long lin_c = gkyl_range_idx(&range, idx_c);
      const double *rho_c = (const double *)gkyl_array_cfetch(rhsin, lin_c);
      const double *w_c = HasWeightRhs ? (const double *)gkyl_array_cfetch(weight, lin_c) : NULL;
      double c_lo, c_hi;
      fem_parproj_1x_p1_cell_rhs_eval<HasWeightRhs>(w_c, rho_c, c_lo, c_hi);
      sum += c_lo;
    }
    rhs_global[k] = sum;
  }
}

template <bool IsPeriodic>
__global__ static void
gkyl_fem_parproj_get_sol_1x_ser_p1_ker(
  struct gkyl_array *GKYL_RESTRICT phiout, const double *GKYL_RESTRICT x_global,
  struct gkyl_range range
)
{
  int lo = range.lower[0];
  long parnum_cells = (long)range.upper[0] - (long)lo + 1L;

  for (long c = (long)threadIdx.x + (long)blockIdx.x * (long)blockDim.x; c < parnum_cells;
       c += (long)gridDim.x * (long)blockDim.x) {
    int idx[1] = {(int)((long)lo + c)};
    long linidx = gkyl_range_idx(&range, idx);
    double *phi_p = (double *)gkyl_array_fetch(phiout, linidx);

    double x_lo = x_global[c];
    double x_hi = IsPeriodic ? x_global[(c + 1 == parnum_cells) ? 0 : (c + 1)] : x_global[c + 1];

    phi_p[0] = FEM_INV_SQRT2 * x_hi + FEM_INV_SQRT2 * x_lo;
    phi_p[1] = FEM_INV_SQRT6 * x_hi - FEM_INV_SQRT6 * x_lo;
  }
}

template <bool IsCyclic>
__device__ static inline void
fem_parproj_thomas_1x_solve_inplace(
  double *GKYL_RESTRICT vec, const double *GKYL_RESTRICT factors, long n, double sm_vlast,
  double sm_inv_denom
)
{
  const double *mult = factors;
  const double *inv_piv = factors + n;
  const double *sup = factors + 2 * n;

  // Forward substitution: y[i] = b[i] - mult[i] * y[i-1]
  for (long i = 1; i < n; ++i) {
    vec[i] = vec[i] - mult[i] * vec[i - 1];
  }

  // Backward substitution: x[i] = (y[i] - sup[i] * x[i+1]) * inv_piv[i]
  vec[n - 1] = vec[n - 1] * inv_piv[n - 1];
  for (long i = n - 2; i >= 0; --i) {
    vec[i] = (vec[i] - sup[i] * vec[i + 1]) * inv_piv[i];
  }

  // Sherman-Morrison cyclic rank-1 update: x = y - alpha * z
  if (IsCyclic) {
    const double *z = factors + 3 * n;
    double alpha = (vec[0] + sm_vlast * vec[n - 1]) * sm_inv_denom;
    for (long i = 0; i < n; ++i) {
      vec[i] -= alpha * z[i];
    }
  }
}

template <bool IsPeriodic, bool IsCyclic>
__global__ static void
gkyl_fem_parproj_thomas_1x_solve_small_ker(
  double *GKYL_RESTRICT rhs_global, const double *GKYL_RESTRICT factors, long n, double sm_vlast,
  double sm_inv_denom, struct gkyl_range range, struct gkyl_array *GKYL_RESTRICT phiout
)
{
  __shared__ double s_vec[FEM_1X_SMEM_MAX_CELLS + 1];
  int lo = range.lower[0];
  int parnum_cells = range.upper[0] - lo + 1;

  for (int i = threadIdx.x; i < (int)n; i += blockDim.x) {
    s_vec[i] = rhs_global[i];
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    fem_parproj_thomas_1x_solve_inplace<IsCyclic>(s_vec, factors, n, sm_vlast, sm_inv_denom);
  }
  __syncthreads();

  for (int c = threadIdx.x; c < parnum_cells; c += blockDim.x) {
    int idx[1] = {lo + c};
    long linidx = gkyl_range_idx(&range, idx);
    double *phi_p = (double *)gkyl_array_fetch(phiout, linidx);

    double x_lo = s_vec[c];
    double x_hi = IsPeriodic ? s_vec[(c + 1 == parnum_cells) ? 0 : (c + 1)] : s_vec[c + 1];

    phi_p[0] = FEM_INV_SQRT2 * x_hi + FEM_INV_SQRT2 * x_lo;
    phi_p[1] = FEM_INV_SQRT6 * x_hi - FEM_INV_SQRT6 * x_lo;
  }
}

template <bool IsCyclic>
__global__ static void
gkyl_fem_parproj_thomas_1x_solve_large_ker(
  double *GKYL_RESTRICT rhs_global, const double *GKYL_RESTRICT factors, long n, double sm_vlast,
  double sm_inv_denom
)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    fem_parproj_thomas_1x_solve_inplace<IsCyclic>(rhs_global, factors, n, sm_vlast, sm_inv_denom);
  }
}

// Single-launch alias-safe (rhsin == phiout allowed) fused set_rhs + Thomas + get_sol.
template <bool IsPeriodic, bool IsCyclic, int BcDiri, bool HasWeightRhs>
__global__ static void
gkyl_fem_parproj_thomas_1x_advance_small_ker(
  const struct gkyl_array *GKYL_RESTRICT rhsin, const struct gkyl_array *GKYL_RESTRICT weight,
  const struct gkyl_array *GKYL_RESTRICT phibc, const double *GKYL_RESTRICT factors, long n,
  double sm_vlast, double sm_inv_denom, struct gkyl_range range,
  struct gkyl_array *GKYL_RESTRICT phiout
)
{
  __shared__ double s_lo[FEM_1X_SMEM_MAX_CELLS];
  __shared__ double s_hi[FEM_1X_SMEM_MAX_CELLS];
  __shared__ double s_vec[FEM_1X_SMEM_MAX_CELLS + 1];

  int lo = range.lower[0];
  int parnum_cells = range.upper[0] - lo + 1;

  // Phase 1: read all cell rhsin/weight/phibc before touching phiout (alias-safe!).
  for (int c = threadIdx.x; c < parnum_cells; c += blockDim.x) {
    int idx[1] = {lo + c};
    long linidx = gkyl_range_idx(&range, idx);
    const double *rho_p = (const double *)gkyl_array_cfetch(rhsin, linidx);
    const double *w_p = HasWeightRhs ? (const double *)gkyl_array_cfetch(weight, linidx) : NULL;

    double c_lo, c_hi;
    fem_parproj_1x_p1_cell_rhs_eval<HasWeightRhs>(w_p, rho_p, c_lo, c_hi);

    if (!IsPeriodic && BcDiri != 0 && c == 0) {
      int idx_bc[1] = {(BcDiri == 1) ? (lo - 1) : lo};
      const double *phibc_p =
        (const double *)gkyl_array_cfetch(phibc, gkyl_range_idx(&range, idx_bc));
      c_lo = fem_parproj_1x_p1_diri_lower<BcDiri>(phibc_p);
    }
    if (!IsPeriodic && BcDiri != 0 && c == parnum_cells - 1) {
      int idx_bc[1] = {(BcDiri == 1) ? (lo + parnum_cells) : (lo + parnum_cells - 1)};
      const double *phibc_p =
        (const double *)gkyl_array_cfetch(phibc, gkyl_range_idx(&range, idx_bc));
      c_hi = fem_parproj_1x_p1_diri_upper<BcDiri>(phibc_p);
    }

    s_lo[c] = c_lo;
    s_hi[c] = c_hi;
  }
  __syncthreads();

  // Phase 2: deterministic global RHS assembly without atomics.
  for (int k = threadIdx.x; k < (int)n; k += blockDim.x) {
    if (IsPeriodic) {
      int prev = (k == 0) ? (parnum_cells - 1) : (k - 1);
      s_vec[k] = s_hi[prev] + s_lo[k];
    } else if (k == 0) {
      s_vec[0] = s_lo[0];
    } else if (k == parnum_cells) {
      s_vec[parnum_cells] = s_hi[parnum_cells - 1];
    } else {
      s_vec[k] = s_hi[k - 1] + s_lo[k];
    }
  }
  __syncthreads();

  // Phase 3: Thomas / Sherman-Morrison solve in SMEM.
  if (threadIdx.x == 0) {
    fem_parproj_thomas_1x_solve_inplace<IsCyclic>(s_vec, factors, n, sm_vlast, sm_inv_denom);
  }
  __syncthreads();

  // Phase 4: nodal-to-modal writeback to phiout.
  for (int c = threadIdx.x; c < parnum_cells; c += blockDim.x) {
    int idx[1] = {lo + c};
    long linidx = gkyl_range_idx(&range, idx);
    double *phi_p = (double *)gkyl_array_fetch(phiout, linidx);

    double x_lo = s_vec[c];
    double x_hi = IsPeriodic ? s_vec[(c + 1 == parnum_cells) ? 0 : (c + 1)] : s_vec[c + 1];

    phi_p[0] = FEM_INV_SQRT2 * x_hi + FEM_INV_SQRT2 * x_lo;
    phi_p[1] = FEM_INV_SQRT6 * x_hi - FEM_INV_SQRT6 * x_lo;
  }
}

extern "C" bool
gkyl_fem_parproj_thomas_1x_try_init_cu(
  struct gkyl_fem_parproj_thomas_1x *t, const struct gkyl_mat_triples *tri0, long n, bool isperiodic
)
{
  memset(t, 0, sizeof(*t));
  if (n < 3) {
    return false;
  }

  double *sub = (double *)gkyl_calloc((size_t)n, sizeof(double));
  double *diag = (double *)gkyl_calloc((size_t)n, sizeof(double));
  double *sup = (double *)gkyl_calloc((size_t)n, sizeof(double));
  double *row_max = (double *)gkyl_calloc((size_t)n, sizeof(double)); // max_j |A[i, j]|
  double c_top = 0.0; // A[0, n-1]
  double c_bot = 0.0; // A[n-1, 0]
  double max_abs = 0.0;
  bool is_tridiag = true;

  struct gkyl_mat_triples_iter *iter = gkyl_mat_triples_iter_new(tri0);
  while (gkyl_mat_triples_iter_next(iter)) {
    struct gkyl_mtriple mt = gkyl_mat_triples_iter_at(iter);
    long r = (long)mt.row;
    long c = (long)mt.col;
    double val = mt.val;
    double aval = fabs(val);
    if (aval > max_abs) {
      max_abs = aval;
    }
    if (r >= 0 && r < n && aval > row_max[r]) {
      row_max[r] = aval;
    }
    if (r == c) {
      diag[r] += val;
    } else if (r == c + 1) {
      sub[r] += val;
    } else if (c == r + 1) {
      sup[r] += val;
    } else if (isperiodic && r == 0 && c == n - 1) {
      c_top += val;
    } else if (isperiodic && r == n - 1 && c == 0) {
      c_bot += val;
    } else if (val != 0.0) {
      is_tridiag = false;
      break;
    }
  }
  gkyl_mat_triples_iter_release(iter);

  if (!is_tridiag || !(max_abs > 0.0) || !isfinite(max_abs)) {
    gkyl_free(sub);
    gkyl_free(diag);
    gkyl_free(sup);
    gkyl_free(row_max);
    return false;
  }

  bool is_cyclic = isperiodic && (c_top != 0.0 || c_bot != 0.0);
  // Thomas pivot guard: fall back to cuDSS when |piv_i| <= 1e-12 * max_j |A[i, j]|.
  double pivot_tol = 1e-12 * max_abs; // Scale of the Sherman-Morrison shift gamma only.
  double gamma = 0.0;
  double sm_vlast = 0.0;
  double sm_inv_denom = 0.0;

  if (is_cyclic) {
    gamma = (fabs(diag[0]) > pivot_tol) ? -diag[0] : max_abs;
    sm_vlast = c_top / gamma;
    diag[0] -= gamma;
    diag[n - 1] -= c_bot * sm_vlast;
  }

  double *mult = (double *)gkyl_calloc((size_t)n, sizeof(double));
  double *inv_piv = (double *)gkyl_calloc((size_t)n, sizeof(double));
  bool ok = true;

  double piv = diag[0];
  if (!(fabs(piv) > 1e-12 * row_max[0]) || !isfinite(piv)) {
    ok = false;
  } else {
    inv_piv[0] = 1.0 / piv;
  }

  for (long i = 1; ok && i < n; ++i) {
    mult[i] = sub[i] * inv_piv[i - 1];
    piv = diag[i] - mult[i] * sup[i - 1];
    if (!(fabs(piv) > 1e-12 * row_max[i]) || !isfinite(piv)) {
      ok = false;
      break;
    }
    inv_piv[i] = 1.0 / piv;
  }

  double *z_vec = NULL;
  if (ok && is_cyclic) {
    z_vec = (double *)gkyl_calloc((size_t)n, sizeof(double));
    z_vec[0] = gamma;
    z_vec[n - 1] = c_bot;
    for (long i = 1; i < n; ++i) {
      z_vec[i] = z_vec[i] - mult[i] * z_vec[i - 1];
    }
    z_vec[n - 1] *= inv_piv[n - 1];
    for (long i = n - 2; i >= 0; --i) {
      z_vec[i] = (z_vec[i] - sup[i] * z_vec[i + 1]) * inv_piv[i];
    }
    double sm_denom = 1.0 + z_vec[0] + sm_vlast * z_vec[n - 1];
    if (!(fabs(sm_denom) > 1e-12) || !isfinite(sm_denom)) {
      ok = false;
    } else {
      sm_inv_denom = 1.0 / sm_denom;
    }
  }

  if (ok) {
    size_t n_arrays = is_cyclic ? 4 : 3;
    size_t fac_bytes = n_arrays * (size_t)n * sizeof(double);
    double *fac_ho = (double *)gkyl_malloc(fac_bytes);
    memcpy(fac_ho, mult, (size_t)n * sizeof(double));
    memcpy(fac_ho + n, inv_piv, (size_t)n * sizeof(double));
    memcpy(fac_ho + 2 * n, sup, (size_t)n * sizeof(double));
    if (is_cyclic) {
      memcpy(fac_ho + 3 * n, z_vec, (size_t)n * sizeof(double));
    }

    t->active = true;
    t->is_cyclic = is_cyclic;
    t->n = n;
    t->sm_vlast = sm_vlast;
    t->sm_inv_denom = sm_inv_denom;
    t->factors_cu = (double *)gkyl_cu_malloc(fac_bytes);
    gkyl_cu_memcpy(t->factors_cu, fac_ho, fac_bytes, GKYL_CU_MEMCPY_H2D);
    t->rhs_cu = (double *)gkyl_cu_malloc((size_t)n * sizeof(double));
    gkyl_free(fac_ho);
  }

  if (z_vec) {
    gkyl_free(z_vec);
  }
  gkyl_free(mult);
  gkyl_free(inv_piv);
  gkyl_free(sub);
  gkyl_free(diag);
  gkyl_free(sup);
  gkyl_free(row_max);
  return ok;
}

extern "C" void
gkyl_fem_parproj_thomas_1x_release_cu(struct gkyl_fem_parproj_thomas_1x *t)
{
  if (t->factors_cu) {
    gkyl_cu_free(t->factors_cu);
    t->factors_cu = NULL;
  }
  if (t->rhs_cu) {
    gkyl_cu_free(t->rhs_cu);
    t->rhs_cu = NULL;
  }
  t->active = false;
}

template <bool IsPeriodic, int BcDiri, bool HasWeightRhs>
static void
launch_set_rhs_1x_ser_p1(
  double *rhs_cu, const struct gkyl_array *rhsin, const struct gkyl_array *weight_rhs,
  const struct gkyl_array *phibc, const struct gkyl_range *solve_range
)
{
  long parnum_cells = (long)solve_range->upper[0] - (long)solve_range->lower[0] + 1L;
  if (parnum_cells <= 0) {
    return;
  }
  long n_nodes = IsPeriodic ? parnum_cells : (parnum_cells + 1L);
  int nthreads = 128;
  int nblocks = gkyl_cu_nblocks_capped(n_nodes, nthreads, 65535);
  const struct gkyl_array *w_cu = HasWeightRhs ? weight_rhs->on_dev : NULL;
  const struct gkyl_array *bc_cu = phibc ? phibc->on_dev : NULL;

  gkyl_fem_parproj_set_rhs_1x_ser_p1_ker<IsPeriodic, BcDiri, HasWeightRhs>
    <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
      rhs_cu, rhsin->on_dev, w_cu, bc_cu, *solve_range
    );
}

extern "C" void
gkyl_fem_parproj_set_rhs_1x_ser_p1_cu(
  double *rhs_cu, const struct gkyl_array *rhsin, const struct gkyl_array *weight_rhs,
  const struct gkyl_array *phibc, const struct gkyl_range *solve_range,
  enum gkyl_fem_parproj_bc_type bctype, bool has_weight_rhs
)
{
  if (bctype == GKYL_FEM_PARPROJ_PERIODIC) {
    if (has_weight_rhs) {
      launch_set_rhs_1x_ser_p1<true, 0, true>(rhs_cu, rhsin, weight_rhs, phibc, solve_range);
    } else {
      launch_set_rhs_1x_ser_p1<true, 0, false>(rhs_cu, rhsin, weight_rhs, phibc, solve_range);
    }
  } else if (bctype == GKYL_FEM_PARPROJ_DIRICHLET_GHOST) {
    if (has_weight_rhs) {
      launch_set_rhs_1x_ser_p1<false, 1, true>(rhs_cu, rhsin, weight_rhs, phibc, solve_range);
    } else {
      launch_set_rhs_1x_ser_p1<false, 1, false>(rhs_cu, rhsin, weight_rhs, phibc, solve_range);
    }
  } else if (bctype == GKYL_FEM_PARPROJ_DIRICHLET_SKIN) {
    if (has_weight_rhs) {
      launch_set_rhs_1x_ser_p1<false, 2, true>(rhs_cu, rhsin, weight_rhs, phibc, solve_range);
    } else {
      launch_set_rhs_1x_ser_p1<false, 2, false>(rhs_cu, rhsin, weight_rhs, phibc, solve_range);
    }
  } else {
    if (has_weight_rhs) {
      launch_set_rhs_1x_ser_p1<false, 0, true>(rhs_cu, rhsin, weight_rhs, phibc, solve_range);
    } else {
      launch_set_rhs_1x_ser_p1<false, 0, false>(rhs_cu, rhsin, weight_rhs, phibc, solve_range);
    }
  }
}

extern "C" void
gkyl_fem_parproj_get_sol_1x_ser_p1_cu(
  struct gkyl_array *phiout, const double *x_cu, const struct gkyl_range *solve_range,
  bool isperiodic
)
{
  long parnum_cells = (long)solve_range->upper[0] - (long)solve_range->lower[0] + 1L;
  if (parnum_cells <= 0) {
    return;
  }
  int nthreads = 128;
  int nblocks = gkyl_cu_nblocks_capped(parnum_cells, nthreads, 65535);
  if (isperiodic) {
    gkyl_fem_parproj_get_sol_1x_ser_p1_ker<true>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(phiout->on_dev, x_cu, *solve_range);
  } else {
    gkyl_fem_parproj_get_sol_1x_ser_p1_ker<false>
      <<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(phiout->on_dev, x_cu, *solve_range);
  }
}

extern "C" void
gkyl_fem_parproj_thomas_1x_solve_cu(
  const struct gkyl_fem_parproj_thomas_1x *t, const struct gkyl_range *solve_range, bool isperiodic,
  struct gkyl_array *phiout
)
{
  long parnum_cells = (long)solve_range->upper[0] - (long)solve_range->lower[0] + 1L;
  if (parnum_cells <= 0) {
    return;
  }
  if (parnum_cells <= FEM_1X_SMEM_MAX_CELLS) {
    int nthreads = (int)(((parnum_cells + 31L) / 32L) * 32L);
    if (nthreads < 32) {
      nthreads = 32;
    }
    if (nthreads > 256) {
      nthreads = 256;
    }
    if (isperiodic) {
      if (t->is_cyclic) {
        gkyl_fem_parproj_thomas_1x_solve_small_ker<true, true>
          <<<1, nthreads, 0, gkyl_cu_active_stream()>>>(
            t->rhs_cu, t->factors_cu, t->n, t->sm_vlast, t->sm_inv_denom, *solve_range,
            phiout->on_dev
          );
      } else {
        gkyl_fem_parproj_thomas_1x_solve_small_ker<true, false>
          <<<1, nthreads, 0, gkyl_cu_active_stream()>>>(
            t->rhs_cu, t->factors_cu, t->n, t->sm_vlast, t->sm_inv_denom, *solve_range,
            phiout->on_dev
          );
      }
    } else {
      gkyl_fem_parproj_thomas_1x_solve_small_ker<false, false>
        <<<1, nthreads, 0, gkyl_cu_active_stream()>>>(
          t->rhs_cu, t->factors_cu, t->n, t->sm_vlast, t->sm_inv_denom, *solve_range, phiout->on_dev
        );
    }
  } else {
    if (t->is_cyclic) {
      gkyl_fem_parproj_thomas_1x_solve_large_ker<true><<<1, 1, 0, gkyl_cu_active_stream()>>>(
        t->rhs_cu, t->factors_cu, t->n, t->sm_vlast, t->sm_inv_denom
      );
    } else {
      gkyl_fem_parproj_thomas_1x_solve_large_ker<false><<<1, 1, 0, gkyl_cu_active_stream()>>>(
        t->rhs_cu, t->factors_cu, t->n, t->sm_vlast, t->sm_inv_denom
      );
    }
    gkyl_fem_parproj_get_sol_1x_ser_p1_cu(phiout, t->rhs_cu, solve_range, isperiodic);
  }
}

template <bool IsPeriodic, bool IsCyclic, int BcDiri, bool HasWeightRhs>
static void
launch_advance_small_1x_p1(
  const struct gkyl_fem_parproj_thomas_1x *t, const struct gkyl_array *rhsin,
  const struct gkyl_array *weight_rhs, const struct gkyl_array *phibc,
  const struct gkyl_range *solve_range, struct gkyl_array *phiout
)
{
  int parnum_cells = solve_range->upper[0] - solve_range->lower[0] + 1;
  int nthreads = ((parnum_cells + 31) / 32) * 32;
  if (nthreads < 32) {
    nthreads = 32;
  }
  if (nthreads > 256) {
    nthreads = 256;
  }
  const struct gkyl_array *w_cu = HasWeightRhs ? weight_rhs->on_dev : NULL;
  const struct gkyl_array *bc_cu = phibc ? phibc->on_dev : NULL;

  gkyl_fem_parproj_thomas_1x_advance_small_ker<IsPeriodic, IsCyclic, BcDiri, HasWeightRhs>
    <<<1, nthreads, 0, gkyl_cu_active_stream()>>>(
      rhsin->on_dev, w_cu, bc_cu, t->factors_cu, t->n, t->sm_vlast, t->sm_inv_denom, *solve_range,
      phiout->on_dev
    );
}

extern "C" void
gkyl_fem_parproj_thomas_1x_advance_cu(
  const struct gkyl_fem_parproj_thomas_1x *t, const struct gkyl_array *rhsin,
  const struct gkyl_array *weight_rhs, const struct gkyl_array *phibc,
  const struct gkyl_range *solve_range, enum gkyl_fem_parproj_bc_type bctype, bool has_weight_rhs,
  struct gkyl_array *phiout
)
{
  long parnum_cells = (long)solve_range->upper[0] - (long)solve_range->lower[0] + 1L;
  if (parnum_cells <= 0) {
    return;
  }
  bool isperiodic = (bctype == GKYL_FEM_PARPROJ_PERIODIC);

  if (parnum_cells > FEM_1X_SMEM_MAX_CELLS) {
    // Large-N fallback: still zero cuDSS and alias-safe via t->rhs_cu.
    gkyl_fem_parproj_set_rhs_1x_ser_p1_cu(
      t->rhs_cu, rhsin, weight_rhs, phibc, solve_range, bctype, has_weight_rhs
    );
    gkyl_fem_parproj_thomas_1x_solve_cu(t, solve_range, isperiodic, phiout);
    return;
  }

  if (isperiodic) {
    if (t->is_cyclic) {
      if (has_weight_rhs) {
        launch_advance_small_1x_p1<true, true, 0, true>(
          t, rhsin, weight_rhs, phibc, solve_range, phiout
        );
      } else {
        launch_advance_small_1x_p1<true, true, 0, false>(
          t, rhsin, weight_rhs, phibc, solve_range, phiout
        );
      }
    } else {
      if (has_weight_rhs) {
        launch_advance_small_1x_p1<true, false, 0, true>(
          t, rhsin, weight_rhs, phibc, solve_range, phiout
        );
      } else {
        launch_advance_small_1x_p1<true, false, 0, false>(
          t, rhsin, weight_rhs, phibc, solve_range, phiout
        );
      }
    }
  } else if (bctype == GKYL_FEM_PARPROJ_DIRICHLET_GHOST) {
    if (has_weight_rhs) {
      launch_advance_small_1x_p1<false, false, 1, true>(
        t, rhsin, weight_rhs, phibc, solve_range, phiout
      );
    } else {
      launch_advance_small_1x_p1<false, false, 1, false>(
        t, rhsin, weight_rhs, phibc, solve_range, phiout
      );
    }
  } else if (bctype == GKYL_FEM_PARPROJ_DIRICHLET_SKIN) {
    if (has_weight_rhs) {
      launch_advance_small_1x_p1<false, false, 2, true>(
        t, rhsin, weight_rhs, phibc, solve_range, phiout
      );
    } else {
      launch_advance_small_1x_p1<false, false, 2, false>(
        t, rhsin, weight_rhs, phibc, solve_range, phiout
      );
    }
  } else {
    if (has_weight_rhs) {
      launch_advance_small_1x_p1<false, false, 0, true>(
        t, rhsin, weight_rhs, phibc, solve_range, phiout
      );
    } else {
      launch_advance_small_1x_p1<false, false, 0, false>(
        t, rhsin, weight_rhs, phibc, solve_range, phiout
      );
    }
  }
}
