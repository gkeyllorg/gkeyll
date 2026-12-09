// Host-side selection of the conf*phase multiply kernel used by the CPU BGK update. This is a
// separate translation unit so bgk_collisions.c (and its CPU-only syntax check) does not need
// the generated core/ker/bin_op include directories pulled in by gkyl_dg_bin_ops_priv.h.
#include <gkyl_bgk_collisions.h>
#include <gkyl_bgk_collisions_priv.h>
#include <gkyl_dg_bin_ops_priv.h>

bgk_mul_op_t
gkyl_bgk_collisions_mul_op(enum gkyl_basis_type b_type, int cdim, int vdim, int poly_order)
{
  return choose_mul_conf_phase_kern(b_type, cdim, vdim, poly_order);
}
