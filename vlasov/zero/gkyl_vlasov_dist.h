#pragma once

#include <gkyl_dist_type.h>
#include <gkyl_eqn_type.h>

/**
 * Create a distribution projection object.
 *
 * @param cdim Configuration-space dimension.
 * @param pdim Phase-space dimension.
 * @param poly_order Polynomial order.
 * @param num_config Number of configuration-space basis functions.
 * @param num_phase Number of phase-space basis functions.
 * @param model_id Vlasov model identifier.
 * @param dist_id Distribution identifier.
 * @return New distribution projection object.
 */
struct gkyl_dist_proj_type *gkyl_vlasov_dist_new(int cdim, int pdim, int poly_order, 
  int num_config, int num_phase, enum gkyl_model_id model_id, enum gkyl_distribution_projection dist_id);