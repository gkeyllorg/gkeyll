// Private header, not for direct use in user code
#pragma once

#include <gkyl_dg_lbo_pkpm_nodal_priv.h>
#include <gkyl_dg_updater_lbo_pkpm_nodal.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_range.h>
#include <gkyl_rect_grid.h>

struct gkyl_dg_updater_lbo_pkpm_nodal {
  struct gkyl_dg_eqn *eqn; // the operator at the nodes (gkyl_dg_lbo_pkpm_nodal)
  struct gkyl_rect_grid grid; // phase-space grid
  bool use_gpu;
};
