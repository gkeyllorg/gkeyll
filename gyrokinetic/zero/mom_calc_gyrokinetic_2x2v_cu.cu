/* -*- c++ -*- */

// Self-contained non-RDC (-rdc=false) gyrokinetic moments specialized for
// 2x2v p1 (serendipity configuration basis, GK hybrid phase basis) on the GPU.
// Compiled with -rdc=false in Makefile-gyrokinetic for STACK:0, LOCAL:0.
// The 4 configuration modes are those of the 2D serendipity p1 basis and the 6
// velocity modes are the same as in 1x2v, so this mirrors the 1x2v calculator
// with a 4x larger configuration block (4 coefficients per moment).

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_mom_calc_gyrokinetic_2x2v.h>
#include <gkyl_mom_gyrokinetic_kernels.h>
#include <gkyl_util.h>
}

#include <gkyl_warp_reduce_priv.h>

namespace mom_calc_gk_2x2v_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/mom_gyrokinetic/mom_gyrokinetic_2x2v_ser_p1.c"
#include "../ker/mom_gyrokinetic/int_mom_gyrokinetic_2x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace mom_calc_gk_2x2v_inl

static constexpr int MOM_CALC_GK_2X2V_CU_NTHREADS = 128;
static constexpr int MOM_CALC_GK_2X2V_CDIM = 2, MOM_CALC_GK_2X2V_PDIM = 4;

struct mom_calc_gk_2x2v_cu_inp {
  double dx[GKYL_MAX_DIM];
  double mass, charge;
  const struct gkyl_array *vmap;
  const struct gkyl_array *bmag;
  struct gkyl_range vel_range;
};

typedef void (*mom_calc_gk_2x2v_advance_t)(
  const struct gkyl_mom_calc_gyrokinetic_2x2v *calc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *phi, const struct gkyl_array *fin,
  struct gkyl_array *mout
);

struct gkyl_mom_calc_gyrokinetic_2x2v {
  struct mom_calc_gk_2x2v_cu_inp inp;
  mom_calc_gk_2x2v_advance_t advance;
  struct gkyl_velocity_map *vel_map;
  struct gk_geometry *gk_geom;
};

typedef void (*mom_calc_gk_2x2v_kernel_t)(
  const double *dxv, const double *vmap, double m_, double q_, const double *bmag,
  const double *phi, const double *f, double *GKYL_RESTRICT out
);

template <int NCOMP, bool PHI, mom_calc_gk_2x2v_kernel_t Ker>
// No minBlocksPerSM bound (as in the 3x2v calculator): the wider 4-coefficient
// configuration block needs the full register file to stay STACK:0.
__global__ static void
__launch_bounds__(MOM_CALC_GK_2X2V_CU_NTHREADS) mom_calc_gk_2x2v_cu_ker(
  const struct mom_calc_gk_2x2v_cu_inp inp, const struct gkyl_range phase_range,
  const struct gkyl_range conf_range, const struct gkyl_array *GKYL_RESTRICT phi_arr,
  const struct gkyl_array *GKYL_RESTRICT fin, struct gkyl_array *GKYL_RESTRICT mout
)
{
  constexpr int CDIM = MOM_CALC_GK_2X2V_CDIM, PDIM = MOM_CALC_GK_2X2V_PDIM;
  constexpr int NTHREADS = MOM_CALC_GK_2X2V_CU_NTHREADS;
  __shared__ double partial[(NTHREADS / 32) * NCOMP];
  __shared__ double total[NCOMP];
  int pidx[PDIM];

  const uint32_t vel_volume = (uint32_t)phase_range.iac[CDIM];
  warp_reduce_sub_range_inv_idx<PDIM>(&phase_range, blockIdx.x * vel_volume, pidx);
  // Fixed-dimension index arithmetic, as in the 1x2v/3x2v calculators: the
  // runtime-ndim loops of gkyl_range_contains_idx / gkyl_range_idx index pidx
  // dynamically and put it on the stack.
  if (pidx[0] < conf_range.lower[0] || pidx[0] > conf_range.upper[0] ||
      pidx[1] < conf_range.lower[1] || pidx[1] > conf_range.upper[1]) {
    return;
  }
  const long cidx = gkyl_ridx2(conf_range, pidx[0], pidx[1]);
  const double *bmag = (const double *)gkyl_array_cfetch(inp.bmag, cidx);
  const double *phi = (PHI && phi_arr) ? (const double *)gkyl_array_cfetch(phi_arr, cidx) : 0;

  double mom[NCOMP];
#pragma unroll
  for (int k = 0; k < NCOMP; ++k) {
    mom[k] = 0.0;
  }
  for (uint32_t vlin = threadIdx.x; vlin < vel_volume; vlin += NTHREADS) {
    warp_reduce_sub_range_inv_idx_trailing<CDIM, PDIM>(&phase_range, vlin, pidx);
    const double *vmap =
      (const double *)gkyl_array_cfetch(inp.vmap, gkyl_ridx2(inp.vel_range, pidx[2], pidx[3]));
    const double *fptr = (const double *)gkyl_array_cfetch(
      fin, gkyl_ridx4(phase_range, pidx[0], pidx[1], pidx[2], pidx[3])
    );
    Ker(inp.dx, vmap, inp.mass, inp.charge, bmag, phi, fptr, mom);
  }
  warp_reduce_cta_sum<NTHREADS, NCOMP, false>(mom, partial, total);

  // Recompute the output cell from a fresh (non-CSE-able) read of the block index, so
  // that no 64-bit offset stays live across the ABI calls of the moment kernels.
  uint32_t cta;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(cta));
  int oidx[PDIM];
  warp_reduce_sub_range_inv_idx<PDIM>(&phase_range, cta * vel_volume, oidx);
  double *out = (double *)gkyl_array_fetch(mout, gkyl_ridx2(conf_range, oidx[0], oidx[1]));
  for (size_t k = threadIdx.x; k < mout->ncomp; k += NTHREADS) {
    out[k] = k < NCOMP ? total[k] : 0.0;
  }
}

static bool
mom_calc_gk_2x2v_covers(const struct gkyl_range *phase_range, const struct gkyl_range *conf_range)
{
  return phase_range->lower[0] == conf_range->lower[0] &&
         phase_range->upper[0] == conf_range->upper[0] &&
         phase_range->lower[1] == conf_range->lower[1] &&
         phase_range->upper[1] == conf_range->upper[1];
}

template <int NCOMP, bool PHI, mom_calc_gk_2x2v_kernel_t Ker>
static void
mom_calc_gk_2x2v_advance_cu(
  const struct gkyl_mom_calc_gyrokinetic_2x2v *calc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *phi, const struct gkyl_array *fin,
  struct gkyl_array *mout
)
{
  if (phase_range->volume == 0 || !mom_calc_gk_2x2v_covers(phase_range, conf_range)) {
    gkyl_array_clear_range(mout, 0.0, conf_range);
  }
  if (phase_range->volume == 0) {
    return;
  }
  const long nconf = phase_range->volume / phase_range->iac[MOM_CALC_GK_2X2V_CDIM];
  mom_calc_gk_2x2v_cu_ker<NCOMP, PHI, Ker>
    <<<nconf, MOM_CALC_GK_2X2V_CU_NTHREADS, 0, gkyl_cu_active_stream()>>>(
      calc->inp, *phase_range, *conf_range, phi ? phi->on_dev : 0, fin->on_dev, mout->on_dev
    );
}

static mom_calc_gk_2x2v_advance_t
mom_calc_gk_2x2v_choose_advance(enum gkyl_distribution_moments mom_type, bool is_integrated)
{
  namespace inl = mom_calc_gk_2x2v_inl;
  if (is_integrated) {
    switch (mom_type) {
      case GKYL_F_MOMENT_M0:
        return mom_calc_gk_2x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M0_2x2v_ser_p1>;
      case GKYL_F_MOMENT_M1:
        return mom_calc_gk_2x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M1_2x2v_ser_p1>;
      case GKYL_F_MOMENT_M2:
        return mom_calc_gk_2x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M2_2x2v_ser_p1>;
      case GKYL_F_MOMENT_M3:
        return mom_calc_gk_2x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M3_2x2v_ser_p1>;
      case GKYL_F_MOMENT_M2PAR:
        return mom_calc_gk_2x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M2PAR_2x2v_ser_p1>;
      case GKYL_F_MOMENT_M2PERP:
        return mom_calc_gk_2x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M2PERP_2x2v_ser_p1>;
      case GKYL_F_MOMENT_M3PAR:
        return mom_calc_gk_2x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M3PAR_2x2v_ser_p1>;
      case GKYL_F_MOMENT_M3PERP:
        return mom_calc_gk_2x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M3PERP_2x2v_ser_p1>;
      case GKYL_F_MOMENT_M0M1M2:
        return mom_calc_gk_2x2v_advance_cu<3, false, inl::int_mom_gyrokinetic_M0M1M2_2x2v_ser_p1>;
      case GKYL_F_MOMENT_M0M1M2M3:
        return mom_calc_gk_2x2v_advance_cu<4, false, inl::int_mom_gyrokinetic_M0M1M2M3_2x2v_ser_p1>;
      case GKYL_F_MOMENT_M0M1M2PARM2PERP:
        return mom_calc_gk_2x2v_advance_cu<
          4, false, inl::int_mom_gyrokinetic_M0M1M2PARM2PERP_2x2v_ser_p1>;
      case GKYL_F_MOMENT_M0M1M2PARM2PERPM3PARM3PERP:
        return mom_calc_gk_2x2v_advance_cu<
          6, false, inl::int_mom_gyrokinetic_M0M1M2PARM2PERPM3PARM3PERP_2x2v_ser_p1>;
      case GKYL_F_MOMENT_HAMILTONIAN:
        return mom_calc_gk_2x2v_advance_cu<3, true, inl::int_mom_gyrokinetic_HAMILTONIAN_2x2v_ser_p1>;
      default:
        return 0;
    }
  }
  switch (mom_type) {
    case GKYL_F_MOMENT_M0:
      return mom_calc_gk_2x2v_advance_cu<4, false, inl::mom_gyrokinetic_M0_2x2v_ser_p1>;
    case GKYL_F_MOMENT_M1:
      return mom_calc_gk_2x2v_advance_cu<4, false, inl::mom_gyrokinetic_M1_2x2v_ser_p1>;
    case GKYL_F_MOMENT_M2:
      return mom_calc_gk_2x2v_advance_cu<4, false, inl::mom_gyrokinetic_M2_2x2v_ser_p1>;
    case GKYL_F_MOMENT_M3:
      return mom_calc_gk_2x2v_advance_cu<4, false, inl::mom_gyrokinetic_M3_2x2v_ser_p1>;
    case GKYL_F_MOMENT_M2PAR:
      return mom_calc_gk_2x2v_advance_cu<4, false, inl::mom_gyrokinetic_M2PAR_2x2v_ser_p1>;
    case GKYL_F_MOMENT_M2PERP:
      return mom_calc_gk_2x2v_advance_cu<4, false, inl::mom_gyrokinetic_M2PERP_2x2v_ser_p1>;
    case GKYL_F_MOMENT_M3PAR:
      return mom_calc_gk_2x2v_advance_cu<4, false, inl::mom_gyrokinetic_M3PAR_2x2v_ser_p1>;
    case GKYL_F_MOMENT_M3PERP:
      return mom_calc_gk_2x2v_advance_cu<4, false, inl::mom_gyrokinetic_M3PERP_2x2v_ser_p1>;
    case GKYL_F_MOMENT_M0M1M2:
      return mom_calc_gk_2x2v_advance_cu<12, false, inl::mom_gyrokinetic_M0M1M2_2x2v_ser_p1>;
    case GKYL_F_MOMENT_M0M1M2M3:
      return mom_calc_gk_2x2v_advance_cu<16, false, inl::mom_gyrokinetic_M0M1M2M3_2x2v_ser_p1>;
    case GKYL_F_MOMENT_M0M1M2PARM2PERP:
      return mom_calc_gk_2x2v_advance_cu<16, false, inl::mom_gyrokinetic_M0M1M2PARM2PERP_2x2v_ser_p1>;
    case GKYL_F_MOMENT_M0M1M2PARM2PERPM3PARM3PERP:
      return mom_calc_gk_2x2v_advance_cu<
        24, false, inl::mom_gyrokinetic_M0M1M2PARM2PERPM3PARM3PERP_2x2v_ser_p1>;
    case GKYL_F_MOMENT_HAMILTONIAN:
      return mom_calc_gk_2x2v_advance_cu<12, true, inl::mom_gyrokinetic_HAMILTONIAN_2x2v_ser_p1>;
    default:
      return 0;
  }
}

extern "C" struct gkyl_mom_calc_gyrokinetic_2x2v *
gkyl_mom_calc_gyrokinetic_2x2v_cu_dev_new(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *conf_basis,
  const struct gkyl_basis *phase_basis, double mass, double charge,
  const struct gkyl_velocity_map *vel_map, const struct gk_geometry *gk_geom,
  enum gkyl_distribution_moments mom_type, bool is_integrated
)
{
  if (conf_basis->ndim != MOM_CALC_GK_2X2V_CDIM || phase_basis->ndim != MOM_CALC_GK_2X2V_PDIM ||
      conf_basis->b_type != GKYL_BASIS_MODAL_SERENDIPITY || conf_basis->poly_order != 1 ||
      phase_basis->b_type != GKYL_BASIS_MODAL_GKHYBRID || phase_basis->num_basis != 24) {
    return 0;
  }
  mom_calc_gk_2x2v_advance_t advance = mom_calc_gk_2x2v_choose_advance(mom_type, is_integrated);
  if (!advance) {
    return 0;
  }

  struct gkyl_mom_calc_gyrokinetic_2x2v *calc =
    (struct gkyl_mom_calc_gyrokinetic_2x2v *)gkyl_malloc(sizeof(*calc));
  calc->advance = advance;
  calc->vel_map = gkyl_velocity_map_acquire(vel_map);
  calc->gk_geom = gkyl_gk_geometry_acquire(gk_geom);

  struct mom_calc_gk_2x2v_cu_inp *inp = &calc->inp;
  for (int d = 0; d < GKYL_MAX_DIM; ++d) {
    inp->dx[d] = grid->dx[d];
  }
  inp->mass = mass;
  inp->charge = charge;
  inp->vmap = calc->vel_map->vmap->on_dev;
  inp->bmag = calc->gk_geom->geo_corn.bmag->on_dev;
  inp->vel_range = calc->vel_map->local_vel;
  return calc;
}

extern "C" void
gkyl_mom_calc_gyrokinetic_2x2v_advance_cu(
  const struct gkyl_mom_calc_gyrokinetic_2x2v *calc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *GKYL_RESTRICT phi,
  const struct gkyl_array *GKYL_RESTRICT fin, struct gkyl_array *GKYL_RESTRICT mout
)
{
  calc->advance(calc, phase_range, conf_range, phi, fin, mout);
}

extern "C" void
gkyl_mom_calc_gyrokinetic_2x2v_release(struct gkyl_mom_calc_gyrokinetic_2x2v *calc)
{
  gkyl_velocity_map_release(calc->vel_map);
  gkyl_gk_geometry_release(calc->gk_geom);
  gkyl_free(calc);
}
