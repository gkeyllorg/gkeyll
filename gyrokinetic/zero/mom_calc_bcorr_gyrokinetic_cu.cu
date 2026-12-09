/* -*- c++ -*- */

// LBO gyrokinetic boundary corrections specialized for 3x2v p1 (serendipity configuration basis,
// hybrid phase basis) on the GPU, one launch per velocity edge as gkyl_mom_calc_bcorr_advance_cu
// requests them. Warp w of CTA b reduces configuration cell 4 b + w of the edge's slab: lane l adds
// the generated kernel (inlined, its components in registers) of the face cells l, l + 32, ...; a
// shuffle tree sums the lanes in a fixed order and lane 0 adds the sums to the output once. There
// is no atomic, no local-memory array and no device function pointer.

#include <assert.h>

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_mom_bcorr_lbo_gyrokinetic.h>
#include <gkyl_mom_bcorr_lbo_gyrokinetic_priv.h>
#include <gkyl_mom_calc_bcorr_gyrokinetic_1x2v_priv.h>
#include <gkyl_mom_calc_bcorr_gyrokinetic_2x2v_priv.h>
#include <gkyl_mom_calc_bcorr_gyrokinetic_priv.h>
#include <gkyl_mom_calc_bcorr_priv.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

#include <gkyl_warp_reduce_priv.h>

namespace mom_calc_bcorr_gk_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/lbo_gyrokinetic/mom_bcorr_lbo_gyrokinetic_3x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace mom_calc_bcorr_gk_inl

static constexpr int MOM_CALC_BCORR_GK_CDIM = 3, MOM_CALC_BCORR_GK_PDIM = 5;
// Threads per CTA: 4 warps, one configuration cell each.
static constexpr int MOM_CALC_BCORR_GK_NTHREADS = 128;
static constexpr int MOM_CALC_BCORR_GK_NWARPS = MOM_CALC_BCORR_GK_NTHREADS / 32;
// Output components: the momentum correction (8 configuration-basis coefficients), then the
// energy correction (8).
static constexpr int MOM_CALC_BCORR_GK_NCOMP = 16;

// What the generated kernel reads besides f, as the moment type's kernel wrapper passes it
// (gkyl_mom_bcorr_lbo_gyrokinetic_priv.h).
struct mom_calc_bcorr_gk_inp {
  double dx[MOM_CALC_BCORR_GK_PDIM]; // Phase-space cell lengths.
  double vbounds[4]; // Velocity bounds: lower vpar, lower mu, upper vpar, upper mu.
  double mass; // Of the species.
  const struct gkyl_array *vmap_prime; // Velocity-mapping derivatives on vel_range (device array).
  struct gkyl_range vel_range; // Velocity-space range of vmap_prime.
};

// Boundary corrections at velocity edge EDGE (a vpar or a mu edge) added to out on the edge's slab
// vel_rng (nconf configuration cells, each with vel_rng.iac[3] face cells). A vpar edge adds to
// both blocks of out, a mu edge to the energy block only (the generated kernel's only nonzero
// components there). Cell positions are 32-bit: a slab of 2^32 or more cells (an f of 1.6 TB or
// more) cannot be on one device.
template <enum gkyl_vel_edge EDGE>
__global__ static void
__launch_bounds__(MOM_CALC_BCORR_GK_NTHREADS) mom_calc_bcorr_gk_3x2v_cu_ker(
  const struct mom_calc_bcorr_gk_inp inp, const struct gkyl_range conf_rng,
  const struct gkyl_range vel_rng, const uint32_t nconf, const struct gkyl_array *GKYL_RESTRICT fin,
  struct gkyl_array *GKYL_RESTRICT out
)
{
  constexpr int CDIM = MOM_CALC_BCORR_GK_CDIM, PDIM = MOM_CALC_BCORR_GK_PDIM;
  constexpr int NCOMP = MOM_CALC_BCORR_GK_NCOMP, K0 = EDGE % 3 == 0 ? 0 : NCOMP / 2;

  const uint32_t conf_cell = blockIdx.x * MOM_CALC_BCORR_GK_NWARPS + threadIdx.x / 32;
  if (conf_cell >= nconf) {
    return; // the warp's lanes leave together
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
      inp.vmap_prime, gkyl_range_idx(&inp.vel_range, pidx + CDIM)
    );
    const double *fptr = (const double *)gkyl_array_cfetch(fin, gkyl_range_idx(&vel_rng, pidx));
    mom_calc_bcorr_gk_inl::mom_bcorr_lbo_gyrokinetic_3x2v_ser_p1(
      pidx, EDGE, vbounds, dxv, vmap_prime, inp.mass, fptr, corr
    );
  }

  double sum[NCOMP];
#pragma unroll
  for (int k = K0; k < NCOMP; ++k) {
    sum[k] = warp_reduce_group_sum(corr[k], 0xffffffffu);
  }
  if (lane == 0) {
    double *mptr = (double *)gkyl_array_fetch(out, gkyl_range_idx(&conf_rng, pidx));
#pragma unroll
    for (int k = K0; k < NCOMP; ++k) {
      mptr[k] += sum[k];
    }
  }
}

template <enum gkyl_vel_edge EDGE>
static void
mom_calc_bcorr_gk_3x2v_launch(
  const struct mom_calc_bcorr_gk_inp *inp, const struct gkyl_range *conf_rng,
  const struct gkyl_range *vel_rng, const struct gkyl_array *fin, struct gkyl_array *out
)
{
  const long nconf = vel_rng->volume / vel_rng->iac[MOM_CALC_BCORR_GK_CDIM];
  const long nblocks = (nconf + MOM_CALC_BCORR_GK_NWARPS - 1) / MOM_CALC_BCORR_GK_NWARPS;
  mom_calc_bcorr_gk_3x2v_cu_ker<EDGE>
    <<<nblocks, MOM_CALC_BCORR_GK_NTHREADS, 0, gkyl_cu_active_stream()>>>(
      *inp, *conf_rng, *vel_rng, (uint32_t)nconf, fin->on_dev, out->on_dev
    );
}

// The edge launch of the generic updater interface (gkyl_mom_calc_bcorr::edge_advance_cu).
static void
mom_calc_bcorr_gk_3x2v_edge_advance_cu(
  const struct gkyl_mom_calc_bcorr *bcorr, enum gkyl_vel_edge edge,
  const struct gkyl_range *conf_rng, const struct gkyl_range *vel_rng, const struct gkyl_array *fin,
  struct gkyl_array *out
)
{
  if (vel_rng->volume <= 0) {
    return; // empty slab: nothing to add, and a launch of no CTAs is invalid
  }
  const struct mom_type_bcorr_lbo_gyrokinetic *mom_bcorr =
    container_of(bcorr->momt, struct mom_type_bcorr_lbo_gyrokinetic, momt);
  const struct gkyl_velocity_map *vel_map = mom_bcorr->vel_map;
  struct mom_calc_bcorr_gk_inp inp;
  for (int d = 0; d < MOM_CALC_BCORR_GK_PDIM; ++d) {
    inp.dx[d] = bcorr->grid.dx[d];
  }
  for (int i = 0; i < 4; ++i) {
    inp.vbounds[i] = vel_map->vbounds[i];
  }
  inp.mass = mom_bcorr->_m;
  inp.vmap_prime = vel_map->vmap_prime->on_dev;
  inp.vel_range = vel_map->local_vel;

  switch (edge) {
    case GKYL_VX_LOWER:
      mom_calc_bcorr_gk_3x2v_launch<GKYL_VX_LOWER>(&inp, conf_rng, vel_rng, fin, out);
      break;
    case GKYL_VY_LOWER:
      mom_calc_bcorr_gk_3x2v_launch<GKYL_VY_LOWER>(&inp, conf_rng, vel_rng, fin, out);
      break;
    case GKYL_VX_UPPER:
      mom_calc_bcorr_gk_3x2v_launch<GKYL_VX_UPPER>(&inp, conf_rng, vel_rng, fin, out);
      break;
    case GKYL_VY_UPPER:
      mom_calc_bcorr_gk_3x2v_launch<GKYL_VY_UPPER>(&inp, conf_rng, vel_rng, fin, out);
      break;
    default:
      assert(false); // 3x2v has no third velocity dimension
      break;
  }
}

static void
mom_calc_bcorr_gk_2x2v_edge_advance_cu(
  const struct gkyl_mom_calc_bcorr *bcorr, enum gkyl_vel_edge edge,
  const struct gkyl_range *conf_rng, const struct gkyl_range *vel_rng, const struct gkyl_array *fin,
  struct gkyl_array *out
)
{
  if (vel_rng->volume <= 0) {
    return;
  }
  const struct mom_type_bcorr_lbo_gyrokinetic *mom_bcorr =
    container_of(bcorr->momt, struct mom_type_bcorr_lbo_gyrokinetic, momt);
  const struct gkyl_velocity_map *vel_map = mom_bcorr->vel_map;
  double dx[4] = {bcorr->grid.dx[0], bcorr->grid.dx[1], bcorr->grid.dx[2], bcorr->grid.dx[3]};
  mom_calc_bcorr_gk_2x2v_edge_launch_cu(
    mom_bcorr->_m, dx, vel_map->vbounds, &vel_map->local_vel, vel_map->vmap_prime->on_dev, edge,
    conf_rng, vel_rng, fin, out
  );
}

static void
mom_calc_bcorr_gk_1x2v_edge_advance_cu(
  const struct gkyl_mom_calc_bcorr *bcorr, enum gkyl_vel_edge edge,
  const struct gkyl_range *conf_rng, const struct gkyl_range *vel_rng, const struct gkyl_array *fin,
  struct gkyl_array *out
)
{
  if (vel_rng->volume <= 0) {
    return;
  }
  const struct mom_type_bcorr_lbo_gyrokinetic *mom_bcorr =
    container_of(bcorr->momt, struct mom_type_bcorr_lbo_gyrokinetic, momt);
  const struct gkyl_velocity_map *vel_map = mom_bcorr->vel_map;
  double dx[3] = {bcorr->grid.dx[0], bcorr->grid.dx[1], bcorr->grid.dx[2]};
  mom_calc_bcorr_gk_1x2v_edge_launch_cu(
    mom_bcorr->_m, dx, vel_map->vbounds, &vel_map->local_vel, vel_map->vmap_prime->on_dev, edge,
    conf_rng, vel_rng, fin, out
  );
}

void
mom_calc_bcorr_gk_select_cu(
  struct gkyl_mom_calc_bcorr *calc, const struct gkyl_basis *cbasis, const struct gkyl_basis *pbasis
)
{
  if (cbasis->ndim == MOM_CALC_BCORR_GK_CDIM && cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY &&
      cbasis->poly_order == 1 && pbasis->ndim == MOM_CALC_BCORR_GK_PDIM &&
      pbasis->b_type == GKYL_BASIS_MODAL_GKHYBRID && pbasis->num_basis == 48) {
    calc->edge_advance_cu = mom_calc_bcorr_gk_3x2v_edge_advance_cu;
  } else if (cbasis->ndim == 2 && cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY &&
             cbasis->poly_order == 1 && pbasis->ndim == 4 &&
             pbasis->b_type == GKYL_BASIS_MODAL_GKHYBRID && pbasis->num_basis == 24) {
    calc->edge_advance_cu = mom_calc_bcorr_gk_2x2v_edge_advance_cu;
  } else if (cbasis->ndim == 1 && cbasis->b_type == GKYL_BASIS_MODAL_SERENDIPITY &&
             cbasis->poly_order == 1 && pbasis->ndim == 3 &&
             pbasis->b_type == GKYL_BASIS_MODAL_GKHYBRID && pbasis->num_basis == 12) {
    calc->edge_advance_cu = mom_calc_bcorr_gk_1x2v_edge_advance_cu;
  }
}
