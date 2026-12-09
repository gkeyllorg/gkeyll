/* -*- c++ -*- */

// Non-RDC (-rdc=false) fast path for the ghost-surface calculator.
//
// gkyl_ghost_surf_calc_advance_cu launches one kernel per (dir, edge) that calls
// equation->boundary_surf_term through a function pointer. For the Maxwell equation the stock
// boundary_surf_term (gkyl_dg_maxwell_priv.h) returns 0 and writes nothing, so the whole ghost
// surface update is an exact no-op: running it through the fast path avoids the indirect call
// (and the RDC stack it bounds) without changing a single output value.
//
// The Vlasov boundary kernels are not covered here; callers fall back to the stock launcher.

extern "C" {
#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_ghost_surf_calc.h>
#include <gkyl_ghost_surf_calc_priv.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
}

// Identity of the Maxwell equation object (declared in gkyl_dg_maxwell_priv.h).
extern "C" void gkyl_maxwell_free(const struct gkyl_ref_count *ref);

extern "C" bool
gkyl_ghost_surf_calc_is_fast_cu(const struct gkyl_ghost_surf_calc *gcalc)
{
  return gcalc != nullptr && gcalc->equation != nullptr &&
         gcalc->equation->ref_count.free == gkyl_maxwell_free;
}

extern "C" bool
gkyl_ghost_surf_calc_try_fast_cu(
  const struct gkyl_ghost_surf_calc *gcalc, const struct gkyl_range *phase_rng,
  const struct gkyl_array *fIn, struct gkyl_array *rhs
)
{
  if (!gkyl_ghost_surf_calc_is_fast_cu(gcalc)) {
    return false;
  }
  // Empty edges (phase_rng->volume == 0, or any upper[d] < lower[d]) and the Maxwell
  // boundary_surf_term both produce no work and no writes.
  (void)phase_rng;
  (void)fIn;
  (void)rhs;
  return true;
}
