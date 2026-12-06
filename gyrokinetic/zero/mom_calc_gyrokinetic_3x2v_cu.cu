/* -*- c++ -*- */

// Gyrokinetic moments specialized for 3x2v p1 (serendipity configuration basis, hybrid phase
// basis) on the GPU. CTA c reduces configuration cell c of the phase range: its threads add the
// generated moment kernel of the cell's velocity cells (inlined, its components in registers),
// then the CTA sums the threads in a fixed order and stores each output component once, so there
// is no atomic, no local-memory array and no clear of the output before the sum.

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_mom_calc_gyrokinetic_3x2v.h>
#include <gkyl_mom_gyrokinetic_kernels.h>
#include <gkyl_util.h>
}

#include <gkyl_warp_reduce_priv.h>

namespace mom_calc_gk_3x2v_inl
{
#undef GKYL_CU_DH
#define GKYL_CU_DH __device__ __forceinline__
#include "../ker/mom_gyrokinetic/mom_gyrokinetic_3x2v_ser_p1.c"
#include "../ker/mom_gyrokinetic/int_mom_gyrokinetic_3x2v_ser_p1.c"
#undef GKYL_CU_DH
#define GKYL_CU_DH __host__ __device__
} // namespace mom_calc_gk_3x2v_inl

// Threads per CTA (a multiple of the warp size); 16 x 8 velocity cells are one per thread.
static constexpr int MOM_CALC_GK_3X2V_CU_NTHREADS = 128;
static constexpr int MOM_CALC_GK_3X2V_CDIM = 3, MOM_CALC_GK_3X2V_PDIM = 5;

// What the kernels read besides f and phi.
struct mom_calc_gk_3x2v_cu_inp {
  double dx[GKYL_MAX_DIM]; // Phase-space cell lengths.
  double mass, charge; // Of the species.
  const struct gkyl_array *vmap; // Velocity mapping, on vel_range (device array).
  const struct gkyl_array *bmag; // Magnetic field magnitude, on conf_range (device array).
  struct gkyl_range vel_range; // Velocity-space range of vmap.
};

// Launch of one moment type (a mom_calc_gk_3x2v_advance_cu instance).
typedef void (*mom_calc_gk_3x2v_advance_t)(
  const struct gkyl_mom_calc_gyrokinetic_3x2v *calc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *phi, const struct gkyl_array *fin,
  struct gkyl_array *mout
);

struct gkyl_mom_calc_gyrokinetic_3x2v {
  struct mom_calc_gk_3x2v_cu_inp inp; // Kernel inputs (device pointers).
  mom_calc_gk_3x2v_advance_t advance; // Launch of the selected moment type.
  struct gkyl_velocity_map *vel_map; // References held for inp's device arrays.
  struct gk_geometry *gk_geom;
};

// Uniform signature of generated gyrokinetic moment kernels.
typedef void (*mom_calc_gk_3x2v_kernel_t)(
  const double *dxv, const double *vmap, double m_, double q_, const double *bmag,
  const double *phi, const double *f, double *GKYL_RESTRICT out
);

// The NCOMP components of the moment of configuration cell blockIdx.x of phase_range, stored (as
// 0.0 + sum) in mout at the cell's index in conf_range, and +0.0 in the components NCOMP to
// mout->ncomp - 1 of a wider mout. Thread t adds the velocity cells t, t + NTHREADS, ... in
// registers; warp_reduce_cta_sum then adds the threads in an order fixed by the CTA layout.
template <int NCOMP, bool PHI, mom_calc_gk_3x2v_kernel_t Ker>
__global__ static void
__launch_bounds__(MOM_CALC_GK_3X2V_CU_NTHREADS) mom_calc_gk_3x2v_cu_ker(
  const struct mom_calc_gk_3x2v_cu_inp inp, const struct gkyl_range phase_range,
  const struct gkyl_range conf_range, const struct gkyl_array *GKYL_RESTRICT phi_arr,
  const struct gkyl_array *GKYL_RESTRICT fin, struct gkyl_array *GKYL_RESTRICT mout
)
{
  constexpr int CDIM = MOM_CALC_GK_3X2V_CDIM, PDIM = MOM_CALC_GK_3X2V_PDIM;
  constexpr int NTHREADS = MOM_CALC_GK_3X2V_CU_NTHREADS;
  __shared__ double partial[NTHREADS / 32 * NCOMP];
  __shared__ double total[NCOMP];
  int pidx[PDIM];

  const uint32_t vel_volume = (uint32_t)phase_range.iac[CDIM];
  warp_reduce_sub_range_inv_idx<PDIM>(&phase_range, blockIdx.x * vel_volume, pidx);
  if (!gkyl_range_contains_idx(&conf_range, pidx)) {
    return;
  }
  const long cidx = gkyl_range_idx(&conf_range, pidx);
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
      (const double *)gkyl_array_cfetch(inp.vmap, gkyl_range_idx(&inp.vel_range, pidx + CDIM));
    const double *fptr = (const double *)gkyl_array_cfetch(fin, gkyl_range_idx(&phase_range, pidx));
    Ker(inp.dx, vmap, inp.mass, inp.charge, bmag, phi, fptr, mom);
  }
  warp_reduce_cta_sum<NTHREADS, NCOMP, false>(mom, partial, total);

  double *out = (double *)gkyl_array_fetch(mout, cidx);
  for (size_t k = threadIdx.x; k < mout->ncomp; k += NTHREADS) {
    out[k] = k < NCOMP ? total[k] : 0.0;
  }
}

// True if the configuration cells of phase_range (its first CDIM dimensions) are those of
// conf_range, so that the kernel stores every cell of conf_range.
static bool
mom_calc_gk_3x2v_covers(const struct gkyl_range *phase_range, const struct gkyl_range *conf_range)
{
  for (int d = 0; d < MOM_CALC_GK_3X2V_CDIM; ++d) {
    if (phase_range->lower[d] != conf_range->lower[d] ||
        phase_range->upper[d] != conf_range->upper[d]) {
      return false;
    }
  }
  return true;
}

// One CTA per configuration cell of phase_range; mout is cleared on conf_range first only where the
// kernel does not store, i.e. when conf_range has other cells. Cell positions are 32-bit: a phase
// range of 2^32 or more cells (an f of 1.6 TB or more) cannot be on one device.
template <int NCOMP, bool PHI, mom_calc_gk_3x2v_kernel_t Ker>
static void
mom_calc_gk_3x2v_advance_cu(
  const struct gkyl_mom_calc_gyrokinetic_3x2v *calc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *phi, const struct gkyl_array *fin,
  struct gkyl_array *mout
)
{
  if (phase_range->volume == 0 || !mom_calc_gk_3x2v_covers(phase_range, conf_range)) {
    gkyl_array_clear_range(mout, 0.0, conf_range);
  }
  if (phase_range->volume == 0) {
    return; // no CTA to launch
  }
  const long nconf = phase_range->volume / phase_range->iac[MOM_CALC_GK_3X2V_CDIM];
  mom_calc_gk_3x2v_cu_ker<NCOMP, PHI, Ker>
    <<<nconf, MOM_CALC_GK_3X2V_CU_NTHREADS, 0, gkyl_cu_active_stream()>>>(
      calc->inp, *phase_range, *conf_range, phi ? phi->on_dev : 0, fin->on_dev, mout->on_dev
    );
}

// The launch for a moment type: NCOMP = num_mom * 8 configuration-basis coefficients, or num_mom
// integrated values.
static mom_calc_gk_3x2v_advance_t
mom_calc_gk_3x2v_choose_advance(enum gkyl_distribution_moments mom_type, bool is_integrated)
{
  namespace inl = mom_calc_gk_3x2v_inl;
  if (is_integrated) {
    switch (mom_type) {
      case GKYL_F_MOMENT_M0:
        return mom_calc_gk_3x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M0_3x2v_ser_p1>;
      case GKYL_F_MOMENT_M1:
        return mom_calc_gk_3x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M1_3x2v_ser_p1>;
      case GKYL_F_MOMENT_M2:
        return mom_calc_gk_3x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M2_3x2v_ser_p1>;
      case GKYL_F_MOMENT_M2PAR:
        return mom_calc_gk_3x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M2PAR_3x2v_ser_p1>;
      case GKYL_F_MOMENT_M2PERP:
        return mom_calc_gk_3x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M2PERP_3x2v_ser_p1>;
      case GKYL_F_MOMENT_M3PAR:
        return mom_calc_gk_3x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M3PAR_3x2v_ser_p1>;
      case GKYL_F_MOMENT_M3PERP:
        return mom_calc_gk_3x2v_advance_cu<1, false, inl::int_mom_gyrokinetic_M3PERP_3x2v_ser_p1>;
      case GKYL_F_MOMENT_M0M1M2:
        return mom_calc_gk_3x2v_advance_cu<3, false, inl::int_mom_gyrokinetic_M0M1M2_3x2v_ser_p1>;
      case GKYL_F_MOMENT_M0M1M2PARM2PERP:
        return mom_calc_gk_3x2v_advance_cu<
          4, false, inl::int_mom_gyrokinetic_M0M1M2PARM2PERP_3x2v_ser_p1>;
      case GKYL_F_MOMENT_HAMILTONIAN:
        return mom_calc_gk_3x2v_advance_cu<3, true, inl::int_mom_gyrokinetic_HAMILTONIAN_3x2v_ser_p1>;
      default:
        return 0;
    }
  }
  switch (mom_type) {
    case GKYL_F_MOMENT_M0:
      return mom_calc_gk_3x2v_advance_cu<8, false, inl::mom_gyrokinetic_M0_3x2v_ser_p1>;
    case GKYL_F_MOMENT_M1:
      return mom_calc_gk_3x2v_advance_cu<8, false, inl::mom_gyrokinetic_M1_3x2v_ser_p1>;
    case GKYL_F_MOMENT_M2:
      return mom_calc_gk_3x2v_advance_cu<8, false, inl::mom_gyrokinetic_M2_3x2v_ser_p1>;
    case GKYL_F_MOMENT_M2PAR:
      return mom_calc_gk_3x2v_advance_cu<8, false, inl::mom_gyrokinetic_M2PAR_3x2v_ser_p1>;
    case GKYL_F_MOMENT_M2PERP:
      return mom_calc_gk_3x2v_advance_cu<8, false, inl::mom_gyrokinetic_M2PERP_3x2v_ser_p1>;
    case GKYL_F_MOMENT_M3PAR:
      return mom_calc_gk_3x2v_advance_cu<8, false, inl::mom_gyrokinetic_M3PAR_3x2v_ser_p1>;
    case GKYL_F_MOMENT_M3PERP:
      return mom_calc_gk_3x2v_advance_cu<8, false, inl::mom_gyrokinetic_M3PERP_3x2v_ser_p1>;
    case GKYL_F_MOMENT_M0M1M2:
      return mom_calc_gk_3x2v_advance_cu<24, false, inl::mom_gyrokinetic_M0M1M2_3x2v_ser_p1>;
    case GKYL_F_MOMENT_M0M1M2PARM2PERP:
      return mom_calc_gk_3x2v_advance_cu<32, false, inl::mom_gyrokinetic_M0M1M2PARM2PERP_3x2v_ser_p1>;
    case GKYL_F_MOMENT_HAMILTONIAN:
      return mom_calc_gk_3x2v_advance_cu<24, true, inl::mom_gyrokinetic_HAMILTONIAN_3x2v_ser_p1>;
    default:
      return 0;
  }
}

struct gkyl_mom_calc_gyrokinetic_3x2v *
gkyl_mom_calc_gyrokinetic_3x2v_cu_dev_new(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *conf_basis,
  const struct gkyl_basis *phase_basis, double mass, double charge,
  const struct gkyl_velocity_map *vel_map, const struct gk_geometry *gk_geom,
  enum gkyl_distribution_moments mom_type, bool is_integrated
)
{
  if (conf_basis->ndim != MOM_CALC_GK_3X2V_CDIM || phase_basis->ndim != MOM_CALC_GK_3X2V_PDIM ||
      conf_basis->b_type != GKYL_BASIS_MODAL_SERENDIPITY || conf_basis->poly_order != 1 ||
      phase_basis->b_type != GKYL_BASIS_MODAL_GKHYBRID || phase_basis->num_basis != 48) {
    return 0;
  }
  mom_calc_gk_3x2v_advance_t advance = mom_calc_gk_3x2v_choose_advance(mom_type, is_integrated);
  if (!advance) {
    return 0;
  }

  struct gkyl_mom_calc_gyrokinetic_3x2v *calc =
    (struct gkyl_mom_calc_gyrokinetic_3x2v *)gkyl_malloc(sizeof(*calc));
  calc->advance = advance;
  calc->vel_map = gkyl_velocity_map_acquire(vel_map);
  calc->gk_geom = gkyl_gk_geometry_acquire(gk_geom);

  struct mom_calc_gk_3x2v_cu_inp *inp = &calc->inp;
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

void
gkyl_mom_calc_gyrokinetic_3x2v_advance_cu(
  const struct gkyl_mom_calc_gyrokinetic_3x2v *calc, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *GKYL_RESTRICT phi,
  const struct gkyl_array *GKYL_RESTRICT fin, struct gkyl_array *GKYL_RESTRICT mout
)
{
  calc->advance(calc, phase_range, conf_range, phi, fin, mout);
}

void
gkyl_mom_calc_gyrokinetic_3x2v_release(struct gkyl_mom_calc_gyrokinetic_3x2v *calc)
{
  gkyl_velocity_map_release(calc->vel_map);
  gkyl_gk_geometry_release(calc->gk_geom);
  gkyl_free(calc);
}
