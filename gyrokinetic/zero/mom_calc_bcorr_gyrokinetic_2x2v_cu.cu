/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) LBO gyrokinetic boundary corrections
// specialized for 2x2v p1 (serendipity configuration basis, GK hybrid phase
// basis) on the GPU. Compiled with -rdc=false in Makefile-gyrokinetic for
// STACK:0, LOCAL:0.

#include <assert.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_mom_bcorr_lbo_gyrokinetic_kernels.h>
#include <gkyl_mom_calc_bcorr_gyrokinetic_2x2v_priv.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

#include <gkyl_warp_reduce_priv.h>

namespace mom_calc_bcorr_gk_2x2v_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/lbo_gyrokinetic/mom_bcorr_lbo_gyrokinetic_2x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace mom_calc_bcorr_gk_2x2v_inl

static constexpr int MOM_CALC_BCORR_GK_2X2V_CDIM = 2, MOM_CALC_BCORR_GK_2X2V_PDIM = 4;
static constexpr int MOM_CALC_BCORR_GK_2X2V_NTHREADS = 128;
static constexpr int MOM_CALC_BCORR_GK_2X2V_NWARPS = MOM_CALC_BCORR_GK_2X2V_NTHREADS / 32;
static constexpr int MOM_CALC_BCORR_GK_2X2V_NCOMP = 8;

struct mom_calc_bcorr_gk_2x2v_inp {
  double dx[MOM_CALC_BCORR_GK_2X2V_PDIM];
  double vbounds[4];
  double mass;
  const struct gkyl_array *vmap_prime;
  struct gkyl_range vel_range;
};

template <enum gkyl_vel_edge EDGE>
__global__ static void
__launch_bounds__(MOM_CALC_BCORR_GK_2X2V_NTHREADS) mom_calc_bcorr_gk_2x2v_cu_ker(
  const struct mom_calc_bcorr_gk_2x2v_inp inp, const struct gkyl_range conf_rng,
  const struct gkyl_range vel_rng, const uint32_t nconf, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT out
)
{
  constexpr int CDIM = MOM_CALC_BCORR_GK_2X2V_CDIM, PDIM = MOM_CALC_BCORR_GK_2X2V_PDIM;
  constexpr int NCOMP = MOM_CALC_BCORR_GK_2X2V_NCOMP;
  constexpr int K0 = (EDGE == GKYL_VX_LOWER || EDGE == GKYL_VX_UPPER) ? 0 : (NCOMP / 2);

  const uint32_t conf_cell = blockIdx.x * MOM_CALC_BCORR_GK_2X2V_NWARPS + threadIdx.x / 32;
  if (conf_cell >= nconf) {
    return;
  }
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t face_volume = (uint32_t)vel_rng.iac[CDIM];
  int pidx[PDIM];
  warp_reduce_sub_range_inv_idx<PDIM>(&vel_rng, conf_cell * face_volume, pidx);

  double dxv[PDIM], vbounds[4];
#pragma unroll
  for (int d = 0; d < PDIM; ++d) {
    dxv[d] = inp.dx[d];
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    vbounds[i] = inp.vbounds[i];
  }
  double corr[NCOMP];
#pragma unroll
  for (int k = 0; k < NCOMP; ++k) {
    corr[k] = 0.0;
  }

  for (uint32_t vlin = lane; vlin < face_volume; vlin += 32) {
    warp_reduce_sub_range_inv_idx_trailing<CDIM, PDIM>(&vel_rng, vlin, pidx);
    const double *vmap_prime = (const double *)gkyl_array_cfetch(
      inp.vmap_prime, gkyl_ridx2(inp.vel_range, pidx[CDIM], pidx[CDIM + 1])
    );
    const double *fptr = (const double *)gkyl_array_cfetch(
      fin, gkyl_ridx4(vel_rng, pidx[0], pidx[1], pidx[2], pidx[3])
    );
    mom_calc_bcorr_gk_2x2v_inl::mom_bcorr_lbo_gyrokinetic_2x2v_ser_p1(
      pidx, EDGE, vbounds, dxv, vmap_prime, inp.mass, fptr, corr
    );
  }

  double sum[NCOMP];
#pragma unroll
  for (int k = K0; k < NCOMP; ++k) {
    sum[k] = warp_reduce_group_sum(corr[k], 0xffffffffu);
  }
  if (lane == 0) {
    double *mptr = (double *)gkyl_array_fetch(out, gkyl_ridx2(conf_rng, pidx[0], pidx[1]));
#pragma unroll
    for (int k = K0; k < NCOMP; ++k) {
      mptr[k] += sum[k];
    }
  }
}

template <enum gkyl_vel_edge EDGE>
static void
mom_calc_bcorr_gk_2x2v_launch(
  const struct mom_calc_bcorr_gk_2x2v_inp *inp, const struct gkyl_range *conf_rng,
  const struct gkyl_range *vel_rng, const struct gkyl_array *fin, struct gkyl_array *out
)
{
  const long nconf = vel_rng->volume / vel_rng->iac[MOM_CALC_BCORR_GK_2X2V_CDIM];
  const long nblocks = (nconf + MOM_CALC_BCORR_GK_2X2V_NWARPS - 1) / MOM_CALC_BCORR_GK_2X2V_NWARPS;
  mom_calc_bcorr_gk_2x2v_cu_ker<EDGE>
    <<<nblocks, MOM_CALC_BCORR_GK_2X2V_NTHREADS, 0, gkyl_cu_active_stream()>>>(
      *inp, *conf_rng, *vel_rng, (uint32_t)nconf, fin->on_dev, out->on_dev
    );
}

extern "C" void
mom_calc_bcorr_gk_2x2v_edge_launch_cu(
  double mass, const double dx[4], const double vbounds[4], const struct gkyl_range *vel_range,
  const struct gkyl_array *vmap_prime_dev, enum gkyl_vel_edge edge,
  const struct gkyl_range *conf_rng, const struct gkyl_range *vel_rng, const struct gkyl_array *fin,
  struct gkyl_array *out
)
{
  if (vel_rng->volume <= 0) {
    return;
  }
  struct mom_calc_bcorr_gk_2x2v_inp inp;
  for (int d = 0; d < MOM_CALC_BCORR_GK_2X2V_PDIM; ++d) {
    inp.dx[d] = dx[d];
  }
  for (int i = 0; i < 4; ++i) {
    inp.vbounds[i] = vbounds[i];
  }
  inp.mass = mass;
  inp.vmap_prime = vmap_prime_dev;
  inp.vel_range = *vel_range;

  switch (edge) {
    case GKYL_VX_LOWER:
      mom_calc_bcorr_gk_2x2v_launch<GKYL_VX_LOWER>(&inp, conf_rng, vel_rng, fin, out);
      break;
    case GKYL_VY_LOWER:
      mom_calc_bcorr_gk_2x2v_launch<GKYL_VY_LOWER>(&inp, conf_rng, vel_rng, fin, out);
      break;
    case GKYL_VX_UPPER:
      mom_calc_bcorr_gk_2x2v_launch<GKYL_VX_UPPER>(&inp, conf_rng, vel_rng, fin, out);
      break;
    case GKYL_VY_UPPER:
      mom_calc_bcorr_gk_2x2v_launch<GKYL_VY_UPPER>(&inp, conf_rng, vel_rng, fin, out);
      break;
    default:
      assert(false);
      break;
  }
}
