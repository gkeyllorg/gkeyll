#include <assert.h>

#include <gkyl_bgk_collisions.h>
#include <gkyl_bgk_collisions_priv.h>
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_range.h>
#include <gkyl_array_ops_priv.h>

gkyl_bgk_collisions *
gkyl_bgk_collisions_new(
  const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis, bool use_gpu
)
{
  gkyl_bgk_collisions *up = gkyl_malloc(sizeof(gkyl_bgk_collisions));

  up->cdim = cbasis->ndim;
  up->vdim = pbasis->ndim - up->cdim;
  up->cnum_basis = cbasis->num_basis;
  up->pnum_basis = pbasis->num_basis;
  up->poly_order = cbasis->poly_order;
  up->use_gpu = use_gpu;
  assert(up->pnum_basis > up->cnum_basis);
  assert(
    up->pnum_basis <= 216
  ); // Sized to the largest supported phase basis (3x3v p=1 tensor hybrid).

  int poly_order = cbasis->poly_order;
  up->pb_type = pbasis->b_type;
  if (!up->use_gpu) {
    up->mul_op = gkyl_bgk_collisions_mul_op(up->pb_type, up->cdim, up->vdim, poly_order);
  }

  up->cellav_fac = 1. / sqrt(pow(2, up->cdim));

  return up;
}

void
gkyl_bgk_collisions_correct_nu(
  const gkyl_bgk_collisions *up, const struct gkyl_range *crange, const struct gkyl_array *marr,
  const struct gkyl_array *nu_input, struct gkyl_array *actual_nu
)
{
  // Set nu to zero for all points where n or T are negative/zero
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    return gkyl_bgk_collisions_correct_nu_cu(up, crange, marr, nu_input, actual_nu);
  }
#endif

  int vdim = up->vdim;
  int nc = up->cnum_basis;
  int num_comp = vdim + 2; // (n, V_drift, T/m)
  int T_idx = num_comp - 1; // T/m is always the last component

  struct gkyl_range_iter citer;
  gkyl_range_iter_init(&citer, crange);
  while (gkyl_range_iter_next(&citer)) {
    long cloc = gkyl_range_idx(crange, citer.idx);
    const double *marr_d = gkyl_array_cfetch(marr, cloc);
    const double m0_d = marr_d[0 * nc];
    const double mT_d = marr_d[T_idx * nc];
    const double *nu_input_d = gkyl_array_cfetch(nu_input, cloc);
    double *actual_nu_d = gkyl_array_fetch(actual_nu, cloc);

    // Either set nu to zero or copy input nu to actual_nu
    for (int i = 0; i < nc; ++i) {
      if (m0_d <= 0.0 || mT_d <= 0.0) {
        actual_nu_d[i] = 0.0;
      } else {
        actual_nu_d[i] = nu_input_d[i];
      }
    }
  }
}

// Host update: compute nu*f_M - nu*f, and its contribution to the CFL rate. Also the fallback
// for GPU configurations without a non-RDC device fast path (see gkyl_bgk_collisions_advance).
static void
bgk_advance_host(
  const gkyl_bgk_collisions *up, const struct gkyl_range *crange, const struct gkyl_range *prange,
  const struct gkyl_array *nu, const struct gkyl_array *nufM, const struct gkyl_array *fin,
  bool implicit_step, double dt, struct gkyl_array *out, struct gkyl_array *cflfreq
)
{
  struct gkyl_range_iter piter;
  gkyl_range_iter_init(&piter, prange);

  if (implicit_step) {
    const double cellav_fac_dt = up->cellav_fac * dt;

    while (gkyl_range_iter_next(&piter)) {
      long ploc = gkyl_range_idx(prange, piter.idx);
      long cloc = gkyl_range_idx(crange, piter.idx);

      const double *nu_d = gkyl_array_cfetch(nu, cloc);
      const double *nufM_d = gkyl_array_cfetch(nufM, ploc);
      const double *fin_d = gkyl_array_cfetch(fin, ploc);
      double *out_d = gkyl_array_fetch(out, ploc);

      // Compute nu*f BEFORE mutating out so out == fin and out == nufM are alias-safe.
      double incr[216];
      up->mul_op(nu_d, fin_d, incr);
      double fac = 1.0 / (1.0 + nu_d[0] * cellav_fac_dt);
      for (int k = 0; k < up->pnum_basis; ++k) {
        double m_k = nufM_d[k];
        out_d[k] += fac * m_k;
        out_d[k] += (-fac) * incr[k];
      }

      // No CFL contribution in the implicit case.
    }

  } else {
    while (gkyl_range_iter_next(&piter)) {
      long ploc = gkyl_range_idx(prange, piter.idx);
      long cloc = gkyl_range_idx(crange, piter.idx);

      const double *nu_d = gkyl_array_cfetch(nu, cloc);
      const double *nufM_d = gkyl_array_cfetch(nufM, ploc);
      const double *fin_d = gkyl_array_cfetch(fin, ploc);
      double *out_d = gkyl_array_fetch(out, ploc);

      // Compute nu*f BEFORE mutating out so out == fin and out == nufM are alias-safe.
      double incr[216];
      up->mul_op(nu_d, fin_d, incr);
      for (int k = 0; k < up->pnum_basis; ++k) {
        double m_k = nufM_d[k];
        out_d[k] += m_k;
        out_d[k] -= incr[k];
      }

      // Add contribution to CFL frequency.
      double *cflfreq_d = gkyl_array_fetch(cflfreq, ploc);
      cflfreq_d[0] += nu_d[0] * up->cellav_fac;
    }
  }
}

void
gkyl_bgk_collisions_advance(
  const gkyl_bgk_collisions *up, const struct gkyl_range *crange, const struct gkyl_range *prange,
  const struct gkyl_array *nu, const struct gkyl_array *nufM, const struct gkyl_array *fin,
  bool implicit_step, double dt, struct gkyl_array *out, struct gkyl_array *cflfreq
)
{
#ifdef GKYL_HAVE_CUDA
  if (up->use_gpu) {
    // Everything stays on the device: the non-aliased hybrid p=1 fast path kernels write the
    // output in place using packed basis strides, so they require exact component counts and
    // non-aliased outputs; aliased, padded, or unsupported configs use the generic -rdc=true
    // kernel from bgk_collisions_cu.cu.
    if (!crange || !prange || crange->volume <= 0 || prange->volume <= 0) {
      return;
    }
    bool aliased = out->data == fin->data || out->data == nufM->data;
    bool exact_stride =
      nu->ncomp == (size_t)up->cnum_basis && fin->ncomp == (size_t)up->pnum_basis &&
      nufM->ncomp == (size_t)up->pnum_basis && out->ncomp == (size_t)up->pnum_basis &&
      (implicit_step || (cflfreq != 0 && cflfreq->ncomp == 1));
    if (!aliased && exact_stride &&
        gkyl_bgk_collisions_fast_supported(up->pb_type, up->cdim, up->vdim, up->poly_order)) {
      return gkyl_bgk_collisions_advance_fast_cu(
        up->pb_type, up->cdim, up->vdim, up->cellav_fac, crange, prange, nu, nufM, fin,
        implicit_step, dt, out, cflfreq
      );
    }
    return gkyl_bgk_collisions_advance_cu(
      up, crange, prange, nu, nufM, fin, implicit_step, dt, out, cflfreq
    );
  }
#endif

  bgk_advance_host(up, crange, prange, nu, nufM, fin, implicit_step, dt, out, cflfreq);
}

void
gkyl_bgk_collisions_release(gkyl_bgk_collisions *up)
{
  gkyl_free(up);
}
