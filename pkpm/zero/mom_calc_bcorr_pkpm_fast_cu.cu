/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) GPU fast path for PKPM LBO boundary
// correction moments (mom_bcorr_lbo_pkpm). Eliminates the RDC indirect call
// through vlasov/zero/mom_calc_bcorr_cu.cu (35,520 B runtime stack floor on A100).

#include <assert.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_mom_bcorr_lbo_pkpm_kernels.h>
#include <gkyl_mom_calc_bcorr_priv.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

#define mom_bcorr_lbo_pkpm_1x1v_ser_p1 pkpm_bcorr_fast_1x1v_ser_p1
#define mom_bcorr_lbo_pkpm_1x1v_ser_p2 pkpm_bcorr_fast_1x1v_ser_p2
#define mom_bcorr_lbo_pkpm_1x1v_tensor_p2 pkpm_bcorr_fast_1x1v_tensor_p2
#define mom_bcorr_lbo_pkpm_2x1v_ser_p1 pkpm_bcorr_fast_2x1v_ser_p1
#define mom_bcorr_lbo_pkpm_2x1v_tensor_p2 pkpm_bcorr_fast_2x1v_tensor_p2
#define mom_bcorr_lbo_pkpm_3x1v_ser_p1 pkpm_bcorr_fast_3x1v_ser_p1

#include "pkpm/mom_bcorr_lbo_pkpm_1x1v_ser_p1.c"
#include "pkpm/mom_bcorr_lbo_pkpm_1x1v_ser_p2.c"
#include "pkpm/mom_bcorr_lbo_pkpm_1x1v_tensor_p2.c"
#include "pkpm/mom_bcorr_lbo_pkpm_2x1v_ser_p1.c"
#include "pkpm/mom_bcorr_lbo_pkpm_2x1v_tensor_p2.c"
#include "pkpm/mom_bcorr_lbo_pkpm_3x1v_ser_p1.c"

#undef mom_bcorr_lbo_pkpm_1x1v_ser_p1
#undef mom_bcorr_lbo_pkpm_1x1v_ser_p2
#undef mom_bcorr_lbo_pkpm_1x1v_tensor_p2
#undef mom_bcorr_lbo_pkpm_2x1v_ser_p1
#undef mom_bcorr_lbo_pkpm_2x1v_tensor_p2
#undef mom_bcorr_lbo_pkpm_3x1v_ser_p1

namespace
{

// Must match struct mom_type_bcorr_lbo_pkpm in gkyl_mom_bcorr_lbo_pkpm_priv.h.
struct pkpm_bcorr_params {
  double vBoundary[2];
  double mass;
};

using pkpm_bcorr_fn_t =
  void (*)(const int *, enum gkyl_vel_edge, const double *, const double *, double, const double *, double *);

template <int CDIM, int NC_OUT, pkpm_bcorr_fn_t KERN>
__global__ static void
mom_bcorr_pkpm_edge_cu_ker(
  const struct gkyl_range conf_rng, const struct gkyl_range vel_rng, enum gkyl_vel_edge edge,
  const struct pkpm_bcorr_params params, const struct gkyl_array *fin, struct gkyl_array *out
)
{
  constexpr int PDIM = CDIM + 1;
  for (unsigned long tid =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       tid < vel_rng.volume; tid += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    long n = (long)tid;
    int pidx[PDIM];
#pragma unroll
    for (int i = 1; i <= PDIM; ++i) {
      long q = n / vel_rng.iac[i];
      n = n % vel_rng.iac[i];
      pidx[i - 1] = (int)(q + vel_rng.lower[i - 1]);
    }
    long lincP = vel_rng.ac[0];
#pragma unroll
    for (int i = 0; i < PDIM; ++i) {
      lincP += vel_rng.ac[i + 1] * (long)pidx[i];
    }
    long lincC = conf_rng.ac[0];
#pragma unroll
    for (int i = 0; i < CDIM; ++i) {
      lincC += conf_rng.ac[i + 1] * (long)pidx[i];
    }

    const double *fptr = (const double *)gkyl_array_cfetch(fin, lincP);
    double momLocal[NC_OUT];
#pragma unroll
    for (int k = 0; k < NC_OUT; ++k) {
      momLocal[k] = 0.0;
    }

    KERN(nullptr, edge, params.vBoundary, nullptr, params.mass, fptr, momLocal);

    double *mptr = (double *)gkyl_array_fetch(out, lincC);
#pragma unroll
    for (int k = 0; k < NC_OUT; ++k) {
      atomicAdd(&mptr[k], momLocal[k]);
    }
  }
}

struct mom_type_bcorr_lbo_pkpm_view {
  struct gkyl_mom_type momt;
  double vBoundary[2];
  double mass;
};

template <int CDIM, int NC_OUT, pkpm_bcorr_fn_t KERN>
static void
pkpm_bcorr_edge_advance(
  const struct gkyl_mom_calc_bcorr *bcorr, enum gkyl_vel_edge edge,
  const struct gkyl_range *conf_rng, const struct gkyl_range *vel_rng, const struct gkyl_array *fin,
  struct gkyl_array *out
)
{
  if (!bcorr || !bcorr->momt || !conf_rng || !vel_rng || !fin || !out || vel_rng->volume <= 0) {
    return;
  }
  assert(conf_rng->ndim == CDIM && vel_rng->ndim == CDIM + 1);
  const struct mom_type_bcorr_lbo_pkpm_view *mt =
    container_of(bcorr->momt, struct mom_type_bcorr_lbo_pkpm_view, momt);
  struct pkpm_bcorr_params params;
  params.vBoundary[0] = mt->vBoundary[0];
  params.vBoundary[1] = mt->vBoundary[1];
  params.mass = mt->mass;

  const int nthreads = (vel_rng->nthreads > 0 && vel_rng->nthreads <= 1024) ? vel_rng->nthreads :
                                                                              128;
  int nblocks = gkyl_cu_nblocks_capped(vel_rng->volume, nthreads, 65535);
  if (nblocks <= 0) {
    return;
  }
  mom_bcorr_pkpm_edge_cu_ker<CDIM, NC_OUT, KERN><<<nblocks, nthreads, 0, gkyl_cu_active_stream()>>>(
    *conf_rng, *vel_rng, edge, params, fin->on_dev, out->on_dev
  );
}

} // namespace

extern "C" void
gkyl_mom_calc_bcorr_lbo_pkpm_select_fast_cu(
  struct gkyl_mom_calc_bcorr *calc, const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis
)
{
#ifdef GKYL_DETERMINISTIC_REDUCTIONS_GPU
  (void)calc;
  (void)cbasis;
  (void)pbasis;
  return;
#else
  if (calc == nullptr || cbasis == nullptr || pbasis == nullptr) {
    return;
  }
  int cdim = cbasis->ndim;
  int pdim = pbasis->ndim;
  int poly_order = cbasis->poly_order;
  if (pdim != cdim + 1 || pbasis->poly_order != poly_order) {
    return;
  }
  if (cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY) {
    if (cdim == 1 && poly_order == 1) {
      calc->edge_advance_cu = pkpm_bcorr_edge_advance<1, 4, pkpm_bcorr_fast_1x1v_ser_p1>;
    } else if (cdim == 1 && poly_order == 2) {
      calc->edge_advance_cu = pkpm_bcorr_edge_advance<1, 6, pkpm_bcorr_fast_1x1v_ser_p2>;
    } else if (cdim == 2 && poly_order == 1) {
      calc->edge_advance_cu = pkpm_bcorr_edge_advance<2, 8, pkpm_bcorr_fast_2x1v_ser_p1>;
    } else if (cdim == 3 && poly_order == 1) {
      calc->edge_advance_cu = pkpm_bcorr_edge_advance<3, 16, pkpm_bcorr_fast_3x1v_ser_p1>;
    }
  } else if (cbasis->b_type == GKYL_BASIS_MODAL_TENSOR) {
    if (cdim == 1 && poly_order == 1) {
      calc->edge_advance_cu = pkpm_bcorr_edge_advance<1, 4, pkpm_bcorr_fast_1x1v_ser_p1>;
    } else if (cdim == 1 && poly_order == 2) {
      calc->edge_advance_cu = pkpm_bcorr_edge_advance<1, 6, pkpm_bcorr_fast_1x1v_tensor_p2>;
    } else if (cdim == 2 && poly_order == 1) {
      calc->edge_advance_cu = pkpm_bcorr_edge_advance<2, 8, pkpm_bcorr_fast_2x1v_ser_p1>;
    } else if (cdim == 2 && poly_order == 2) {
      calc->edge_advance_cu = pkpm_bcorr_edge_advance<2, 18, pkpm_bcorr_fast_2x1v_tensor_p2>;
    } else if (cdim == 3 && poly_order == 1) {
      calc->edge_advance_cu = pkpm_bcorr_edge_advance<3, 16, pkpm_bcorr_fast_3x1v_ser_p1>;
    }
  }
#endif
}
