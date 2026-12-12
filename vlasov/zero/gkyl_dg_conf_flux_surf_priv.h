// Private header: not for direct use
#pragma once

#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_util.h>

struct gkyl_dg_conf_flux_surf {
  int cdim; // Configuration-space dimensions.
  double dx[GKYL_MAX_CDIM]; // Cell spacing.
  // Equation object (acquired; host pointer on the host struct, device pointer on the device
  // copy).
  const struct gkyl_dg_eqn *equation;

  bool use_gpu; // Whether the updater runs on the GPU.
  uint32_t flags;
  struct gkyl_dg_conf_flux_surf *on_dev; // pointer to itself or device data
};
