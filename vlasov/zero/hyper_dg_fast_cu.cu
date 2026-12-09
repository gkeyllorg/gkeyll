/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) hyper_dg fast path for the serendipity p=1/p=2 Maxwell
// equation in 1x/2x/3x. The stock hyper_dg kernel (hyper_dg_cu.cu) reaches the equation's vol_term,
// surf_term and boundary_surf_term through function pointers, and nvlink bounds the stack of those
// indirect calls by every address-taken function of the library with compatible parameter widths.
// This TU embeds its own private copies of the canonical Maxwell volume and surface kernels
// (renamed so they do not collide with gyrokinetic/ker copies) and calls them directly, so the
// kernel stack is bounded only by the Maxwell kernels themselves (STACK:0 LOCAL:0).
//
// Maxwell's boundary_surf_term returns 0 and writes nothing, so the zero-flux branches of the
// hyper_dg update are exact no-ops here.

#include <stddef.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_maxwell.h>
#include <gkyl_dg_maxwell_struct_priv.h>
#include <gkyl_dg_vlasov_struct_priv.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_hyper_dg_priv.h>
#include <gkyl_maxwell_kernels.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>
#include <gkyl_util.h>
}

#define maxwell_vol_1x_ser_p1 hdg_fast_maxwell_vol_1x_ser_p1
#define maxwell_vol_1x_ser_p2 hdg_fast_maxwell_vol_1x_ser_p2
#define maxwell_vol_2x_ser_p1 hdg_fast_maxwell_vol_2x_ser_p1
#define maxwell_vol_2x_ser_p2 hdg_fast_maxwell_vol_2x_ser_p2
#define maxwell_vol_3x_ser_p1 hdg_fast_maxwell_vol_3x_ser_p1
#define maxwell_vol_3x_ser_p2 hdg_fast_maxwell_vol_3x_ser_p2
#define maxwell_surfx_1x_ser_p1 hdg_fast_maxwell_surfx_1x_ser_p1
#define maxwell_surfx_1x_ser_p2 hdg_fast_maxwell_surfx_1x_ser_p2
#define maxwell_surfx_2x_ser_p1 hdg_fast_maxwell_surfx_2x_ser_p1
#define maxwell_surfx_2x_ser_p2 hdg_fast_maxwell_surfx_2x_ser_p2
#define maxwell_surfx_3x_ser_p1 hdg_fast_maxwell_surfx_3x_ser_p1
#define maxwell_surfx_3x_ser_p2 hdg_fast_maxwell_surfx_3x_ser_p2
#define maxwell_surfy_2x_ser_p1 hdg_fast_maxwell_surfy_2x_ser_p1
#define maxwell_surfy_2x_ser_p2 hdg_fast_maxwell_surfy_2x_ser_p2
#define maxwell_surfy_3x_ser_p1 hdg_fast_maxwell_surfy_3x_ser_p1
#define maxwell_surfy_3x_ser_p2 hdg_fast_maxwell_surfy_3x_ser_p2
#define maxwell_surfz_3x_ser_p1 hdg_fast_maxwell_surfz_3x_ser_p1
#define maxwell_surfz_3x_ser_p2 hdg_fast_maxwell_surfz_3x_ser_p2

#include "maxwell/maxwell_vol_1x_ser_p1.c"
#include "maxwell/maxwell_vol_1x_ser_p2.c"
#include "maxwell/maxwell_vol_2x_ser_p1.c"
#include "maxwell/maxwell_vol_2x_ser_p2.c"
#include "maxwell/maxwell_vol_3x_ser_p1.c"
#include "maxwell/maxwell_vol_3x_ser_p2.c"
#include "maxwell/maxwell_surfx_1x_ser_p1.c"
#include "maxwell/maxwell_surfx_1x_ser_p2.c"
#include "maxwell/maxwell_surfx_2x_ser_p1.c"
#include "maxwell/maxwell_surfx_2x_ser_p2.c"
#include "maxwell/maxwell_surfx_3x_ser_p1.c"
#include "maxwell/maxwell_surfx_3x_ser_p2.c"
#include "maxwell/maxwell_surfy_2x_ser_p1.c"
#include "maxwell/maxwell_surfy_2x_ser_p2.c"
#include "maxwell/maxwell_surfy_3x_ser_p1.c"
#include "maxwell/maxwell_surfy_3x_ser_p2.c"
#include "maxwell/maxwell_surfz_3x_ser_p1.c"
#include "maxwell/maxwell_surfz_3x_ser_p2.c"

#undef maxwell_vol_1x_ser_p1
#undef maxwell_vol_1x_ser_p2
#undef maxwell_vol_2x_ser_p1
#undef maxwell_vol_2x_ser_p2
#undef maxwell_vol_3x_ser_p1
#undef maxwell_vol_3x_ser_p2
#undef maxwell_surfx_1x_ser_p1
#undef maxwell_surfx_1x_ser_p2
#undef maxwell_surfx_2x_ser_p1
#undef maxwell_surfx_2x_ser_p2
#undef maxwell_surfx_3x_ser_p1
#undef maxwell_surfx_3x_ser_p2
#undef maxwell_surfy_2x_ser_p1
#undef maxwell_surfy_2x_ser_p2
#undef maxwell_surfy_3x_ser_p1
#undef maxwell_surfy_3x_ser_p2
#undef maxwell_surfz_3x_ser_p1
#undef maxwell_surfz_3x_ser_p2

extern "C" void gkyl_maxwell_free(const struct gkyl_ref_count *ref);

namespace
{

constexpr int HDG_FAST_THREADS = 128;

// xc = grid lower + (idx + 1/2) * dx, computed into per-thread shared buffer so that the pointers
// handed to the kernels never force a local-memory array.
template <int ND>
__device__ __forceinline__ void
hdg_fast_fill_center(const struct gkyl_rect_grid *grid, const int *idx, double *xc)
{
#pragma unroll
  for (int d = 0; d < ND; d++) {
    xc[d] = grid->lower[d] + ((double)idx[d] - 0.5) * grid->dx[d];
  }
}

template <int ND>
__device__ __forceinline__ long
hdg_fast_range_idx(const struct gkyl_range *r, const int *idx)
{
  long lin = r->ac[0];
#pragma unroll
  for (int d = 0; d < ND; d++) {
    lin += r->ac[d + 1] * (long)idx[d];
  }
  return lin;
}

template <int ND>
__device__ __forceinline__ void
hdg_fast_copy_idx(const int *src, int *dst)
{
#pragma unroll
  for (int d = 0; d < ND; d++) {
    dst[d] = src[d];
  }
}

template <int ND>
__device__ __forceinline__ void
hdg_fast_inv_idx(const struct gkyl_range *r, long loc, int *idx)
{
  long n = loc;
#pragma unroll
  for (int i = 1; i <= ND; i++) {
    const long quot = n / r->iac[i];
    n = n % r->iac[i];
    idx[i - 1] = (int)(quot + r->lower[i - 1]);
  }
}

template <int CDIM, int ORDER>
__device__ __forceinline__ double
hdg_fast_mx_vol(
  const struct dg_maxwell *mx, const double *xc, const double *dx, const double *jp,
  const double *qIn, double *qOut
)
{
  if constexpr (CDIM == 1 && ORDER == 1) {
    return hdg_fast_maxwell_vol_1x_ser_p1(&mx->maxwell_data, xc, dx, jp, qIn, qOut);
  } else if constexpr (CDIM == 1) {
    return hdg_fast_maxwell_vol_1x_ser_p2(&mx->maxwell_data, xc, dx, jp, qIn, qOut);
  } else if constexpr (CDIM == 2 && ORDER == 1) {
    return hdg_fast_maxwell_vol_2x_ser_p1(&mx->maxwell_data, xc, dx, jp, qIn, qOut);
  } else if constexpr (CDIM == 2) {
    return hdg_fast_maxwell_vol_2x_ser_p2(&mx->maxwell_data, xc, dx, jp, qIn, qOut);
  } else if constexpr (ORDER == 1) {
    return hdg_fast_maxwell_vol_3x_ser_p1(&mx->maxwell_data, xc, dx, jp, qIn, qOut);
  } else {
    return hdg_fast_maxwell_vol_3x_ser_p2(&mx->maxwell_data, xc, dx, jp, qIn, qOut);
  }
}

template <int CDIM, int ORDER, int DIR>
__device__ __forceinline__ double
hdg_fast_mx_surf(
  const struct dg_maxwell *mx, const double *xc, const double *dx, const double *jpl,
  const double *jpc, const double *jpr, const double *ql, const double *qc, const double *qr,
  double *qOut
)
{
  if constexpr (CDIM == 1 && DIR == 0 && ORDER == 1) {
    return hdg_fast_maxwell_surfx_1x_ser_p1(
      &mx->maxwell_data, xc, dx, jpl, jpc, jpr, ql, qc, qr, qOut
    );
  } else if constexpr (CDIM == 1 && DIR == 0) {
    return hdg_fast_maxwell_surfx_1x_ser_p2(
      &mx->maxwell_data, xc, dx, jpl, jpc, jpr, ql, qc, qr, qOut
    );
  } else if constexpr (CDIM == 2 && DIR == 0 && ORDER == 1) {
    return hdg_fast_maxwell_surfx_2x_ser_p1(
      &mx->maxwell_data, xc, dx, jpl, jpc, jpr, ql, qc, qr, qOut
    );
  } else if constexpr (CDIM == 2 && DIR == 0) {
    return hdg_fast_maxwell_surfx_2x_ser_p2(
      &mx->maxwell_data, xc, dx, jpl, jpc, jpr, ql, qc, qr, qOut
    );
  } else if constexpr (CDIM == 2 && ORDER == 1) {
    return hdg_fast_maxwell_surfy_2x_ser_p1(
      &mx->maxwell_data, xc, dx, jpl, jpc, jpr, ql, qc, qr, qOut
    );
  } else if constexpr (CDIM == 2) {
    return hdg_fast_maxwell_surfy_2x_ser_p2(
      &mx->maxwell_data, xc, dx, jpl, jpc, jpr, ql, qc, qr, qOut
    );
  } else if constexpr (DIR == 0 && ORDER == 1) {
    return hdg_fast_maxwell_surfx_3x_ser_p1(
      &mx->maxwell_data, xc, dx, jpl, jpc, jpr, ql, qc, qr, qOut
    );
  } else if constexpr (DIR == 0) {
    return hdg_fast_maxwell_surfx_3x_ser_p2(
      &mx->maxwell_data, xc, dx, jpl, jpc, jpr, ql, qc, qr, qOut
    );
  } else if constexpr (DIR == 1 && ORDER == 1) {
    return hdg_fast_maxwell_surfy_3x_ser_p1(
      &mx->maxwell_data, xc, dx, jpl, jpc, jpr, ql, qc, qr, qOut
    );
  } else if constexpr (DIR == 1) {
    return hdg_fast_maxwell_surfy_3x_ser_p2(
      &mx->maxwell_data, xc, dx, jpl, jpc, jpr, ql, qc, qr, qOut
    );
  } else if constexpr (ORDER == 1) {
    return hdg_fast_maxwell_surfz_3x_ser_p1(
      &mx->maxwell_data, xc, dx, jpl, jpc, jpr, ql, qc, qr, qOut
    );
  } else {
    return hdg_fast_maxwell_surfz_3x_ser_p2(
      &mx->maxwell_data, xc, dx, jpl, jpc, jpr, ql, qc, qr, qOut
    );
  }
}

// Replicates the stock hyper_dg advance kernel for the Maxwell equation, calling the volume and
// surface kernels directly and replicating boundary_surf_term's no-op.
template <int ND, int ORDER>
__global__ static void
hdg_fast_hyper_dg_fast_cu_ker(
  const struct gkyl_hyper_dg *up, const struct gkyl_range update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  __shared__ double s_xc[ND * HDG_FAST_THREADS];
  __shared__ double s_xl[ND * HDG_FAST_THREADS];
  __shared__ double s_xr[ND * HDG_FAST_THREADS];

  const struct dg_maxwell *mx = container_of(up->equation, struct dg_maxwell, eqn);
  const struct gkyl_range *cr = &mx->crange;
  double *xc = &s_xc[ND * threadIdx.x];
  double *xl = &s_xl[ND * threadIdx.x];
  double *xr = &s_xr[ND * threadIdx.x];

  for (unsigned long linc1 =
         (unsigned long)threadIdx.x + (unsigned long)blockIdx.x * (unsigned long)blockDim.x;
       linc1 < update_range.volume; linc1 += (unsigned long)blockDim.x * (unsigned long)gridDim.x) {
    int idxg[ND];
    hdg_fast_inv_idx<ND>(&update_range, (long)linc1, idxg);
    hdg_fast_fill_center<ND>(&up->grid, idxg, xc);
    const long linc = hdg_fast_range_idx<ND>(&update_range, idxg);
    const long cidx_c = hdg_fast_range_idx<ND>(cr, idxg);

    if (up->update_vol_term) {
      const double *jp = (const double *)gkyl_array_cfetch(mx->jacob_pos, cidx_c);
      const double cflr = hdg_fast_mx_vol<ND, ORDER>(
        mx, xc, up->grid.dx, jp, (const double *)gkyl_array_cfetch(fIn, linc),
        (double *)gkyl_array_fetch(rhs, linc)
      );
      double *cflrate_d = (double *)gkyl_array_fetch(cflrate, linc);
      cflrate_d[0] += cflr;
    }

    for (int d = 0; d < up->num_up_dirs; ++d) {
      const int dir = up->update_dirs[d];
      const long stride = update_range.ac[dir + 1];

      // Index of this cell along dir, selected without indexing an array by a runtime value.
      int idx_dir = 0;
      bool is_lo = false, is_up = false;
#pragma unroll
      for (int e = 0; e < ND; e++) {
        if (e == dir) {
          idx_dir = idxg[e];
        }
      }
      is_lo = up->zero_flux_flags[dir] && idx_dir == update_range.lower[dir];
      is_up = up->zero_flux_flags[dir + ND] && idx_dir == update_range.upper[dir];

      double cfls = 0.0;
      if (!(is_lo || is_up)) {
        const long linl = linc - stride;
        const long linr = linc + stride;
        const long cidx_l = cidx_c - cr->ac[dir + 1];
        const long cidx_r = cidx_c + cr->ac[dir + 1];
#pragma unroll
        for (int e = 0; e < ND; e++) {
          const double dx = up->grid.dx[e];
          xl[e] = xc[e] - (e == dir ? dx : 0.0);
          xr[e] = xc[e] + (e == dir ? dx : 0.0);
        }
        const double *jpl = (const double *)gkyl_array_cfetch(mx->jacob_pos, cidx_l);
        const double *jpc = (const double *)gkyl_array_cfetch(mx->jacob_pos, cidx_c);
        const double *jpr = (const double *)gkyl_array_cfetch(mx->jacob_pos, cidx_r);
        const double *ql = (const double *)gkyl_array_cfetch(fIn, linl);
        const double *qc = (const double *)gkyl_array_cfetch(fIn, linc);
        const double *qr = (const double *)gkyl_array_cfetch(fIn, linr);
        double *out = (double *)gkyl_array_fetch(rhs, linc);
        if (dir == 0) {
          cfls =
            hdg_fast_mx_surf<ND, ORDER, 0>(mx, xc, up->grid.dx, jpl, jpc, jpr, ql, qc, qr, out);
        } else if (dir == 1) {
          cfls =
            hdg_fast_mx_surf<ND, ORDER, 1>(mx, xc, up->grid.dx, jpl, jpc, jpr, ql, qc, qr, out);
        } else {
          cfls =
            hdg_fast_mx_surf<ND, ORDER, 2>(mx, xc, up->grid.dx, jpl, jpc, jpr, ql, qc, qr, out);
        }
      }
      double *cflrate_d = (double *)gkyl_array_fetch(cflrate, linc);
      cflrate_d[0] += cfls;
    }
  }
}

} // namespace

namespace
{

bool
hdg_fast_eqn_supported(const struct gkyl_dg_eqn *eqn)
{
  if (eqn == nullptr || eqn->ref_count.free != gkyl_maxwell_free) {
    return false;
  }
  const struct dg_maxwell *mx = container_of(eqn, struct dg_maxwell, eqn);
  if (mx->use_conf_flux_surf) {
    return false;
  }
  return mx->cbasis_type == GKYL_BASIS_MODAL_SERENDIPITY &&
         (mx->poly_order == 1 || mx->poly_order == 2) && mx->cdim >= 1 && mx->cdim <= 3;
}

template <int ND, int ORDER>
void
hdg_fast_launch(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (update_range->volume == 0) {
    return;
  }
  const long nblk = (update_range->volume + HDG_FAST_THREADS - 1) / HDG_FAST_THREADS;
  const int nblocks = nblk > 65535 ? 65535 : (int)nblk;
  hdg_fast_hyper_dg_fast_cu_ker<ND, ORDER>
    <<<nblocks, HDG_FAST_THREADS, 0, gkyl_cu_active_stream()>>>(
      up->on_dev, *update_range, fIn->on_dev, cflrate->on_dev, rhs->on_dev
    );
}

} // namespace

extern "C" bool
gkyl_hyper_dg_is_fast_cu(const struct gkyl_hyper_dg *up)
{
  return up != nullptr && (up->advance_fast_cu != nullptr || hdg_fast_eqn_supported(up->equation) ||
                           gkyl_dg_vlasov_is_fast_hyper_cu(up));
}

extern "C" bool
gkyl_hyper_dg_try_fast_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
)
{
  if (up == nullptr) {
    return false;
  }
  if (gkyl_dg_vlasov_try_fast_hyper_cu(up, update_range, fIn, cflrate, rhs)) {
    return true;
  }
  if (!hdg_fast_eqn_supported(up->equation)) {
    return false;
  }
  if (update_range->volume <= 0) {
    return true;
  }
  for (int d = 0; d < up->num_up_dirs; ++d) {
    int dir = up->update_dirs[d];
    if (up->zero_flux_flags[dir] && up->zero_flux_flags[dir + up->ndim] &&
        update_range->lower[dir] == update_range->upper[dir]) {
      return false;
    }
  }
  const struct dg_maxwell *mx = container_of(up->equation, struct dg_maxwell, eqn);
  const bool p1 = mx->poly_order == 1;
  switch (up->ndim) {
    case 1:
      if (p1) {
        hdg_fast_launch<1, 1>(up, update_range, fIn, cflrate, rhs);
      } else {
        hdg_fast_launch<1, 2>(up, update_range, fIn, cflrate, rhs);
      }
      break;
    case 2:
      if (p1) {
        hdg_fast_launch<2, 1>(up, update_range, fIn, cflrate, rhs);
      } else {
        hdg_fast_launch<2, 2>(up, update_range, fIn, cflrate, rhs);
      }
      break;
    default:
      if (p1) {
        hdg_fast_launch<3, 1>(up, update_range, fIn, cflrate, rhs);
      } else {
        hdg_fast_launch<3, 2>(up, update_range, fIn, cflrate, rhs);
      }
      break;
  }
  return true;
}
