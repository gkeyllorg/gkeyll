// Fused projection of the non-relativistic LTE (Maxwellian) distribution in 2x3v: each block
// evaluates the distribution at the phase-space quadrature nodes of one cell into shared
// memory and turns them into modal coefficients, so no array of distribution values at the
// quadrature nodes (larger than f itself) is needed. The dimensions are compile-time
// constants so that every index lives in registers (no local memory, no stack); the file is
// compiled with -rdc=false and calls no device function of another translation unit.
#include <cuda_runtime.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>

#include <assert.h>
}

enum { LTE2X3V_CDIM = 2, LTE2X3V_VDIM = 3, LTE2X3V_PDIM = 5 };

// Exact inline equivalent of eval_expand_1d_ser_p3 (the velocity map is a 1D p=3 tensor
// expansion), as in vlasov_lte_proj_on_basis_cu.cu.
__device__ __forceinline__ static double
lte2x3v_vmap_eval_p3(double z0, const double *f)
{
  return 2.3717082451262845e+00 * f[2] * (z0 * z0) + -7.9056941504209488e-01 * f[2] +
         7.0710678118654757e-01 * f[0] + 4.6770717334674270e+00 * f[3] * (z0 * z0 * z0) +
         1.2247448713915889e+00 * f[1] * z0 + -2.8062430400804561e+00 * f[3] * z0;
}

__global__ static void
gkyl_vlasov_lte_proj_on_basis_2x3v_ker(
  struct gkyl_rect_grid phase_grid, struct gkyl_range phase_range, struct gkyl_range vel_range,
  struct gkyl_range conf_range, int tot_conf_quad, int tot_quad, int num_basis,
  const double *GKYL_RESTRICT ordinates, const double *GKYL_RESTRICT n2m,
  const struct gkyl_array *moms_lte_quad, const struct gkyl_array *expamp_quad,
  const int *GKYL_RESTRICT p2c_qidx, const int *GKYL_RESTRICT p2v_qidx, bool use_vmap,
  const struct gkyl_array *vmap, const struct gkyl_array *jacob_vel_gauss, struct gkyl_array *f_lte
)
{
  extern __shared__ double fq_s[]; // distribution at the quadrature nodes of the cell
  const double f_floor = 1.0e-40;

  for (long cell = blockIdx.x; cell < phase_range.volume; cell += gridDim.x) {
    // Phase-space index of the cell (gkyl_sub_range_inv_idx in 5D).
    long n = cell;
    int i0 = n / phase_range.iac[1] + phase_range.lower[0];
    n = n % phase_range.iac[1];
    int i1 = n / phase_range.iac[2] + phase_range.lower[1];
    n = n % phase_range.iac[2];
    int i2 = n / phase_range.iac[3] + phase_range.lower[2];
    n = n % phase_range.iac[3];
    int i3 = n / phase_range.iac[4] + phase_range.lower[3];
    n = n % phase_range.iac[4];
    int i4 = n + phase_range.lower[4];

    long lincC = gkyl_ridx2(conf_range, i0, i1);
    long lidx = gkyl_ridx5(phase_range, i0, i1, i2, i3, i4);

    const double *moms_q = (const double *)gkyl_array_cfetch(moms_lte_quad, lincC);
    const double *V_drift_q = &moms_q[tot_conf_quad];
    const double *T_over_m_q = &moms_q[tot_conf_quad * (LTE2X3V_VDIM + 1)];
    const double *expamp_q = (const double *)gkyl_array_cfetch(expamp_quad, lincC);

    // Cell center in velocity space (as gkyl_rect_grid_cell_center).
    double vc0 = phase_grid.lower[2] + (i2 - 0.5) * phase_grid.dx[2];
    double vc1 = phase_grid.lower[3] + (i3 - 0.5) * phase_grid.dx[3];
    double vc2 = phase_grid.lower[4] + (i4 - 0.5) * phase_grid.dx[4];

    const double *vmap_d = 0, *jacob_vel_d = 0;
    if (use_vmap) {
      long loc_vel = gkyl_ridx3(vel_range, i2, i3, i4);
      vmap_d = (const double *)gkyl_array_cfetch(vmap, loc_vel);
      jacob_vel_d = (const double *)gkyl_array_cfetch(jacob_vel_gauss, loc_vel);
    }

    // Distribution at each node: the expression (and its evaluation order) of
    // gkyl_vlasov_lte_proj_on_basis_f_lte_quad_ker for the non-relativistic model.
    for (int q = threadIdx.x; q < tot_quad; q += blockDim.x) {
      const double *eta = &ordinates[q * LTE2X3V_PDIM];
      int cqidx = p2c_qidx[q];
      double v0, v1, v2, jacob_vel_qidx;
      if (use_vmap) {
        v0 = lte2x3v_vmap_eval_p3(eta[2], vmap_d);
        v1 = lte2x3v_vmap_eval_p3(eta[3], vmap_d + 4);
        v2 = lte2x3v_vmap_eval_p3(eta[4], vmap_d + 8);
        jacob_vel_qidx = jacob_vel_d[p2v_qidx[q]];
      } else {
        v0 = 0.5 * phase_grid.dx[2] * eta[2] + vc0;
        v1 = 0.5 * phase_grid.dx[3] * eta[3] + vc1;
        v2 = 0.5 * phase_grid.dx[4] * eta[4] + vc2;
        jacob_vel_qidx = 1.0;
      }
      double fq = f_floor;
      if (T_over_m_q[cqidx] > 0.0) {
        double efact = 0.0;
        efact += (v0 - V_drift_q[cqidx]) * (v0 - V_drift_q[cqidx]);
        efact += (v1 - V_drift_q[tot_conf_quad + cqidx]) * (v1 - V_drift_q[tot_conf_quad + cqidx]);
        efact +=
          (v2 - V_drift_q[2 * tot_conf_quad + cqidx]) * (v2 - V_drift_q[2 * tot_conf_quad + cqidx]);
        fq += jacob_vel_qidx * expamp_q[cqidx] * exp(-efact / (2.0 * T_over_m_q[cqidx]));
      }
      fq_s[q] = fq;
    }
    __syncthreads();

    // Nodal to modal: f_k = sum_q n2m[k, q] f(q), n2m column-major num_basis x tot_quad.
    double *f_d = (double *)gkyl_array_fetch(f_lte, lidx);
    for (int k = threadIdx.x; k < num_basis; k += blockDim.x) {
      double fk = 0.0;
      for (int q = 0; q < tot_quad; ++q) {
        fk += n2m[k + num_basis * q] * fq_s[q];
      }
      f_d[k] = fk;
    }
    __syncthreads();
  }
}

// Host wrapper, see gkyl_vlasov_lte_proj_on_basis_priv.h.
extern "C" void
gkyl_vlasov_lte_proj_on_basis_2x3v_advance_cu(
  struct gkyl_rect_grid phase_grid, const struct gkyl_range *phase_range,
  const struct gkyl_range *vel_range, const struct gkyl_range *conf_range, int tot_conf_quad,
  int tot_quad, int num_basis, const double *ordinates, const double *n2m,
  const struct gkyl_array *moms_lte_quad, const struct gkyl_array *expamp_quad, const int *p2c_qidx,
  const int *p2v_qidx, bool use_vmap, const struct gkyl_array *vmap,
  const struct gkyl_array *jacob_vel_gauss, struct gkyl_array *f_lte
)
{
  assert(phase_range->ndim == LTE2X3V_PDIM && conf_range->ndim == LTE2X3V_CDIM);
  assert(tot_quad > 0 && sizeof(double) * (size_t)tot_quad <= 48U * 1024U);
  int nthreads = 32 * gkyl_int_div_up(GKYL_MAX2(tot_quad, num_basis), 32);
  assert(nthreads <= 1024);
  long nblocks = GKYL_MIN2(phase_range->volume, 1L << 30);
  if (nblocks == 0) {
    return;
  }
  gkyl_vlasov_lte_proj_on_basis_2x3v_ker<<<
    nblocks, nthreads, sizeof(double) * tot_quad, gkyl_cu_active_stream()>>>(
    phase_grid, *phase_range, *vel_range, *conf_range, tot_conf_quad, tot_quad, num_basis,
    ordinates, n2m, moms_lte_quad->on_dev, expamp_quad->on_dev, p2c_qidx, p2v_qidx, use_vmap,
    use_vmap ? vmap->on_dev : 0, use_vmap ? jacob_vel_gauss->on_dev : 0, f_lte->on_dev
  );
}
