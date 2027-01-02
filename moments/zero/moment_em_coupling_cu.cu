/* -*- c++ -*- */

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_moment_em_coupling.h>
#include <gkyl_moment_em_coupling_priv.h>
#include <gkyl_range.h>
#include <gkyl_sources_fluid_em_priv.h>
#include <gkyl_util.h>
}

#include <cassert>

// The kernels are templates over the number of fluid species NS. A kernel for NS > 0 has the number
// at compile time, so the compiler unrolls the loops over the species of the cell update
// (gkyl_sources_fluid_em_priv.h) and keeps its small arrays in registers. The kernel for NS = 0
// reads the number from the object and serves any number of species. The host object of a device
// updater holds the launches of its kernels (gkyl_moment_em_coupling_cu_dev_init).

// Largest number of fluid species with kernels compiled for that number.
enum { MOMENT_EM_COUPLING_CU_MAX_NS = 4 };

/**
 * Solve the fluids with the field in every cell of a range. The kernel applies the cell update
 * of the host (gkyl_sources_fluid_em_priv.h) to all the cells at once.
 *
 * @tparam NS Number of fluid species, or 0 to read it from the object.
 * @tparam HAS_COLL True for the solve with collisions.
 * @param mom_em Moment-EM coupling object on the device.
 * @param t_curr Time at the start of the part of the step.
 * @param dt Size of the part of the step.
 * @param part Part of the step.
 * @param update_range Range of the cells to update.
 * @param arr Arrays of the update.
 */
template <int NS, bool HAS_COLL>
__global__ static void
gkyl_moment_em_coupling_implicit_advance_cu_ker(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt, enum gkyl_moment_step_part part,
  struct gkyl_range update_range, struct gkyl_moment_em_coupling_cu_arrays arr
)
{
  const int nfluids = NS > 0 ? NS : mom_em->nfluids;
  int idx[GKYL_MAX_DIM];
  double *fluid_s[GKYL_MAX_SPECIES], *coll_share_s[GKYL_MAX_SPECIES];
  const double *app_accel_s[GKYL_MAX_SPECIES], *p_rhs_s[GKYL_MAX_SPECIES];

  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < update_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&update_range, tid, idx);
    long loc = gkyl_range_idx(&update_range, idx);

    for (int i = 0; i < nfluids; ++i) {
      fluid_s[i] = (double *)gkyl_array_fetch(arr.fluid[i], loc);
      app_accel_s[i] = (const double *)gkyl_array_cfetch(arr.app_accel[i], loc);
      p_rhs_s[i] = (const double *)gkyl_array_cfetch(arr.p_rhs[i], loc);
      coll_share_s[i] = arr.has_coll_share ? (double *)gkyl_array_fetch(arr.coll_share[i], loc) : 0;
    }
    double *em = arr.em ? (double *)gkyl_array_fetch(arr.em, loc) : 0;
    const double *app_current =
      arr.app_current ? (const double *)gkyl_array_cfetch(arr.app_current, loc) : 0;
    const double *ext_em = arr.ext_em ? (const double *)gkyl_array_cfetch(arr.ext_em, loc) : 0;
    const double *sigma = arr.sigma ? (const double *)gkyl_array_cfetch(arr.sigma, loc) : 0;

    if (HAS_COLL) {
      implicit_fluid_em_coll_source_update(
        mom_em, nfluids, t_curr, dt, fluid_s, app_accel_s, p_rhs_s, em, app_current, ext_em, sigma,
        arr.has_coll_share ? coll_share_s : 0, part
      );
    } else {
      implicit_fluid_em_source_update(
        mom_em, nfluids, t_curr, dt, fluid_s, app_accel_s, p_rhs_s, em, app_current, ext_em, sigma
      );
    }
  }
}

/**
 * Take the share of the force of a sweep off the fluids in every cell of a range.
 *
 * @tparam NS Number of fluid species, or 0 to read it from the object.
 * @param mom_em Moment-EM coupling object on the device.
 * @param dt_share Step of the weights of the share.
 * @param dt_sweep Time of the sweep.
 * @param is_trial True for a trial sweep.
 * @param update_range Range of the cells.
 * @param arr Arrays of the update.
 */
template <int NS>
__global__ static void
gkyl_moment_em_coupling_take_share_cu_ker(
  const gkyl_moment_em_coupling *mom_em, double dt_share, double dt_sweep, bool is_trial,
  struct gkyl_range update_range, struct gkyl_moment_em_coupling_cu_arrays arr
)
{
  const int nfluids = NS > 0 ? NS : mom_em->nfluids;
  int idx[GKYL_MAX_DIM];
  double *fluid_s[GKYL_MAX_SPECIES], *share_s[GKYL_MAX_SPECIES];
  const double *fluid_old_s[GKYL_MAX_SPECIES];

  for (unsigned long tid = threadIdx.x + blockIdx.x * blockDim.x; tid < update_range.volume;
       tid += blockDim.x * gridDim.x) {
    gkyl_sub_range_inv_idx(&update_range, tid, idx);
    long loc = gkyl_range_idx(&update_range, idx);

    for (int i = 0; i < nfluids; ++i) {
      fluid_s[i] = (double *)gkyl_array_fetch(arr.fluid[i], loc);
      fluid_old_s[i] = (const double *)gkyl_array_cfetch(arr.fluid_old[i], loc);
      share_s[i] = (double *)gkyl_array_fetch(arr.coll_share[i], loc);
    }
    implicit_fluid_em_coll_take_share(
      mom_em, nfluids, dt_share, dt_sweep, is_trial, fluid_s, fluid_old_s, share_s
    );
  }
}

/**
 * Launch the kernel that solves the fluids with the field.
 *
 * @tparam NS Number of fluid species of the kernel, or 0 for the kernel of any number.
 * @tparam HAS_COLL True for the solve with collisions.
 * @param mom_em Moment-EM coupling object on the host.
 * @param t_curr Time at the start of the part of the step.
 * @param dt Size of the part of the step.
 * @param part Part of the step.
 * @param update_range Range of the cells to update.
 * @param arr Arrays of the update.
 */
template <int NS, bool HAS_COLL>
static void
moment_em_coupling_advance_cu_launch(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt, enum gkyl_moment_step_part part,
  const struct gkyl_range *update_range, const struct gkyl_moment_em_coupling_cu_arrays *arr
)
{
  gkyl_moment_em_coupling_implicit_advance_cu_ker<NS, HAS_COLL>
    <<<update_range->nblocks, update_range->nthreads>>>(
      mom_em->on_dev, t_curr, dt, part, *update_range, *arr
    );
}

/**
 * Launch the kernel that takes the share of a sweep off the fluids.
 *
 * @tparam NS Number of fluid species of the kernel, or 0 for the kernel of any number.
 * @param mom_em Moment-EM coupling object on the host.
 * @param dt_share Step of the weights of the share.
 * @param dt_sweep Time of the sweep.
 * @param is_trial True for a trial sweep.
 * @param update_range Range of the cells.
 * @param arr Arrays of the update.
 */
template <int NS>
static void
moment_em_coupling_take_share_cu_launch(
  const gkyl_moment_em_coupling *mom_em, double dt_share, double dt_sweep, bool is_trial,
  const struct gkyl_range *update_range, const struct gkyl_moment_em_coupling_cu_arrays *arr
)
{
  gkyl_moment_em_coupling_take_share_cu_ker<NS><<<update_range->nblocks, update_range->nthreads>>>(
    mom_em->on_dev, dt_share, dt_sweep, is_trial, *update_range, *arr
  );
}

// Launches by the number of fluid species of the kernel, without and with collisions.
static const moment_em_coupling_advance_cu_t
  moment_em_coupling_advance_cu_funcs[2][MOMENT_EM_COUPLING_CU_MAX_NS + 1] = {
    {moment_em_coupling_advance_cu_launch<0, false>, moment_em_coupling_advance_cu_launch<1, false>,
     moment_em_coupling_advance_cu_launch<2, false>, moment_em_coupling_advance_cu_launch<3, false>,
     moment_em_coupling_advance_cu_launch<4, false>},
    {moment_em_coupling_advance_cu_launch<0, true>, moment_em_coupling_advance_cu_launch<1, true>,
     moment_em_coupling_advance_cu_launch<2, true>, moment_em_coupling_advance_cu_launch<3, true>,
     moment_em_coupling_advance_cu_launch<4, true>}
};

static const moment_em_coupling_take_share_cu_t
  moment_em_coupling_take_share_cu_funcs[MOMENT_EM_COUPLING_CU_MAX_NS + 1] =
    {moment_em_coupling_take_share_cu_launch<0>, moment_em_coupling_take_share_cu_launch<1>,
     moment_em_coupling_take_share_cu_launch<2>, moment_em_coupling_take_share_cu_launch<3>,
     moment_em_coupling_take_share_cu_launch<4>};

void
gkyl_moment_em_coupling_cu_dev_init(gkyl_moment_em_coupling *mom_em)
{
  // The device update is the solve of the fluids with the field.
  assert(!mom_em->use_explicit_em_coupling && !mom_em->use_rel);
  assert(!mom_em->has_nT_sources && !mom_em->has_volume_sources && !mom_em->has_reactive_sources);
  assert(!mom_em->has_einstein_medium_sources && !mom_em->has_gr_ultra_rel_sources);
  assert(!mom_em->has_gr_euler_sources && !mom_em->has_gr_twofluid_sources);
  assert(!mom_em->has_vacuum_einstein_sources && !mom_em->has_vacuum_einstein_conformal_sources);
  assert(!mom_em->has_gr_mhd_sources);

  mom_em->use_gpu = true;
  mom_em->on_dev = (gkyl_moment_em_coupling *)gkyl_cu_malloc(sizeof(gkyl_moment_em_coupling));
  gkyl_cu_memcpy(mom_em->on_dev, mom_em, sizeof(gkyl_moment_em_coupling), GKYL_CU_MEMCPY_H2D);

  // A number of species above the largest compiled one takes the kernels of any number.
  int ns = mom_em->nfluids <= MOMENT_EM_COUPLING_CU_MAX_NS ? mom_em->nfluids : 0;
  mom_em->advance_cu_func = moment_em_coupling_advance_cu_funcs[mom_em->has_collision ? 1 : 0][ns];
  mom_em->take_share_cu_func = moment_em_coupling_take_share_cu_funcs[ns];
}

void
gkyl_moment_em_coupling_implicit_advance_cu(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  const struct gkyl_range *update_range, struct gkyl_array *fluid[GKYL_MAX_SPECIES],
  const struct gkyl_array *app_accel[GKYL_MAX_SPECIES],
  const struct gkyl_array *p_rhs[GKYL_MAX_SPECIES], const struct gkyl_array *sigma,
  struct gkyl_array *em, const struct gkyl_array *app_current, const struct gkyl_array *ext_em,
  struct gkyl_array *const *coll_share, enum gkyl_moment_step_part part
)
{
  struct gkyl_moment_em_coupling_cu_arrays arr = {};
  for (int i = 0; i < mom_em->nfluids; ++i) {
    arr.fluid[i] = fluid[i]->on_dev;
    arr.app_accel[i] = app_accel[i]->on_dev;
    arr.p_rhs[i] = p_rhs[i]->on_dev;
    arr.coll_share[i] = coll_share ? coll_share[i]->on_dev : 0;
  }
  arr.em = em ? em->on_dev : 0;
  arr.app_current = app_current ? app_current->on_dev : 0;
  arr.ext_em = ext_em ? ext_em->on_dev : 0;
  arr.sigma = sigma ? sigma->on_dev : 0;
  arr.has_coll_share = coll_share != 0;

  mom_em->advance_cu_func(mom_em, t_curr, dt, part, update_range, &arr);
}

void
gkyl_moment_em_coupling_take_share_cu(
  const gkyl_moment_em_coupling *mom_em, const struct gkyl_range *update_range, double dt_share,
  double dt_sweep, bool is_trial, struct gkyl_array *fluid[GKYL_MAX_SPECIES],
  const struct gkyl_array *fluid_old[GKYL_MAX_SPECIES],
  struct gkyl_array *coll_share[GKYL_MAX_SPECIES]
)
{
  struct gkyl_moment_em_coupling_cu_arrays arr = {};
  for (int i = 0; i < mom_em->nfluids; ++i) {
    arr.fluid[i] = fluid[i]->on_dev;
    arr.fluid_old[i] = fluid_old[i]->on_dev;
    arr.coll_share[i] = coll_share[i]->on_dev;
  }
  arr.has_coll_share = true;

  mom_em->take_share_cu_func(mom_em, dt_share, dt_sweep, is_trial, update_range, &arr);
}
