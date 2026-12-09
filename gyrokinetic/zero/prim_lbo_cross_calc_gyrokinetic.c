#include <gkyl_prim_lbo_type.h>
#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_prim_lbo_cross_calc.h>
#include <gkyl_prim_lbo_cross_calc_priv.h>
#include <gkyl_mat.h>
#include <assert.h>
#include <gkyl_prim_lbo_gyrokinetic.h>
#include <gkyl_prim_lbo_gyrokinetic_priv.h>

// Cross-primitive-moment updater of the gyrokinetic type prim, which it takes over (the caller's
// reference is released); on the GPU with the single-warp LU advance of its basis, where it has one.
static struct gkyl_prim_lbo_cross_calc *
prim_lbo_gyrokinetic_cross_calc_of_type(
  const struct gkyl_rect_grid *grid, struct gkyl_prim_lbo_type *prim, bool use_gpu
)
{
  struct gkyl_prim_lbo_cross_calc *calc = gkyl_prim_lbo_cross_calc_new(grid, prim, use_gpu);
  // Since calc now has pointer to specific type, decrease reference counter of type
  // so that eventual gkyl_prim_lbo_cross_calc_release method on calculator deallocates it
  gkyl_prim_lbo_type_release(prim);
#ifdef GKYL_HAVE_CUDA
  if (use_gpu) {
    prim_lbo_gyrokinetic_cross_calc_set_advance_cu(calc);
  }
#endif
  return calc;
}

// "derived" class constructors
struct gkyl_prim_lbo_cross_calc *
gkyl_prim_lbo_gyrokinetic_cross_calc_new(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *cbasis,
  const struct gkyl_basis *pbasis, const struct gkyl_range *conf_rng, bool use_gpu
)
{
  return prim_lbo_gyrokinetic_cross_calc_of_type(
    grid, gkyl_prim_lbo_gyrokinetic_new(cbasis, pbasis, use_gpu), use_gpu
  );
}

struct gkyl_prim_lbo_cross_calc *
gkyl_prim_lbo_gyrokinetic_cross_calc_new_with_vdim(
  const struct gkyl_rect_grid *grid, const struct gkyl_basis *cbasis, int vdim, int num_phase,
  bool use_gpu
)
{
  return prim_lbo_gyrokinetic_cross_calc_of_type(
    grid, gkyl_prim_lbo_gyrokinetic_new_with_vdim(cbasis, vdim, num_phase, use_gpu), use_gpu
  );
}
