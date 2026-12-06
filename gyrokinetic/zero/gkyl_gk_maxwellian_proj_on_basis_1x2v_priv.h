#pragma once

#include <stdbool.h>
#include <gkyl_array.h>
#include <gkyl_gk_maxwellian_proj_on_basis.h>
#include <gkyl_mat.h>
#include <gkyl_range.h>

#ifdef GKYL_HAVE_CUDA

struct gk_max_proj_1x2v;

struct gk_max_proj_1x2v *gk_max_proj_1x2v_cu_dev_new(
  const struct gkyl_gk_maxwellian_proj_on_basis_inp *inp, const struct gkyl_array *ordinates_ho,
  const struct gkyl_array *conf_ordinates_ho, const struct gkyl_array *conf_basis_at_ords_ho,
  const struct gkyl_mat *nodal_to_modal_ho
);

void gk_max_proj_1x2v_advance_cu(
  const struct gkyl_gk_maxwellian_proj_on_basis *up, const struct gkyl_range *phase_range,
  const struct gkyl_range *conf_range, const struct gkyl_array *moms_maxwellian, bool use_jacobtot,
  struct gkyl_array *f_maxwellian
);

void gk_max_proj_1x2v_release(struct gk_max_proj_1x2v *proj);

#endif
