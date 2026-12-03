// Private header: not for direct use
#pragma once

#include <math.h>
#include <stdbool.h>

#include <gkyl_array.h>
#include <gkyl_dg_conf_nodal_priv.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_pkpm_temp_source.h>
#include <gkyl_range.h>
#include <gkyl_util.h>

struct gkyl_pkpm_temp_source {
  int cdim; // configuration-space dimensions
  int num_nodes; // number of nodes (and of p=1 basis functions) per cell
  double energy_fac; // thermal energy per unit of rho vtsq, 1/(gas_gamma - 1)
  dg_conf_nodal_kern_t conf_to_nodal; // expansion to node values
  dg_conf_nodal_kern_t conf_to_modal; // node values to expansion

  uint32_t flags;
  struct gkyl_pkpm_temp_source *on_dev; // pointer to itself or device data
};

// Thermal state of one cell at the nodes.
struct pkpm_temp_source_nodal {
  double eps[PKPM_MAX_CONF_BASIS]; // thermal energy E - |M|^2/(2 rho)
  double eps_target[PKPM_MAX_CONF_BASIS]; // its target energy_fac rho vtsq_Q
  double ratio[PKPM_MAX_CONF_BASIS]; // eps_target/eps (1 at an inadmissible node)
  bool has_density[PKPM_MAX_CONF_BASIS]; // whether the density is positive
};

GKYL_CU_DH static inline void
pkpm_temp_source_nodal_state(
  const struct gkyl_pkpm_temp_source *up, const double *fluid_d, const double *vtsq_d,
  struct pkpm_temp_source_nodal *state
)
{
  int num_nodes = up->num_nodes;
  double fluid_n[PKPM_FLUID_NUM_COMP][PKPM_MAX_CONF_BASIS];
  for (int c = 0; c < PKPM_FLUID_NUM_COMP; ++c) {
    up->conf_to_nodal(&fluid_d[c * num_nodes], fluid_n[c]);
  }
  for (int q = 0; q < num_nodes; ++q) {
    double rho = fluid_n[PKPM_FLUID_RHO][q];
    const double mom[3] = {
      fluid_n[PKPM_FLUID_MOM][q], fluid_n[PKPM_FLUID_MOM + 1][q], fluid_n[PKPM_FLUID_MOM + 2][q]
    };
    double mom_sq = mom[0] * mom[0] + mom[1] * mom[1] + mom[2] * mom[2];
    state->has_density[q] = rho > 0.0;
    state->eps[q] = state->has_density[q] ? fluid_n[PKPM_FLUID_ENERGY][q] - 0.5 * mom_sq / rho :
                                            0.0;
    state->eps_target[q] = up->energy_fac * rho * vtsq_d[q];
    state->ratio[q] = state->eps[q] > 0.0 ? state->eps_target[q] / state->eps[q] : 1.0;
  }
}

// The explicit update of one cell: the energy relaxation accumulated onto rhs, the largest node
// rate onto cflrate, and the relaxation rate of the normalized distributions at the nodes.
GKYL_CU_DH static inline void
pkpm_temp_source_advance_cell(
  const struct gkyl_pkpm_temp_source *up, const double *rate, const double *vtsq,
  const double *fluid, double *GKYL_RESTRICT rhs, double *GKYL_RESTRICT cflrate,
  double *GKYL_RESTRICT shape_rate
)
{
  int num_nodes = up->num_nodes;
  struct pkpm_temp_source_nodal state;
  double incr[PKPM_MAX_CONF_BASIS], incr_modal[PKPM_MAX_CONF_BASIS];
  pkpm_temp_source_nodal_state(up, fluid, vtsq, &state);

  double rate_max = 0.0;
  for (int q = 0; q < num_nodes; ++q) {
    rate_max = fmax(rate_max, rate[q]);
    shape_rate[q] = rate[q] * state.ratio[q];
    incr[q] = state.has_density[q] ? rate[q] * (state.eps_target[q] - state.eps[q]) : 0.0;
  }

  up->conf_to_modal(incr, incr_modal);
  double *rhs_energy = &rhs[PKPM_FLUID_ENERGY * num_nodes];
  for (int k = 0; k < num_nodes; ++k) {
    rhs_energy[k] += incr_modal[k];
  }
  cflrate[0] += rate_max;
}

// The backward-Euler step of the thermal energy of one cell in place, with the shape factor of
// the distributions and the energy before the step over that after it at the nodes.
GKYL_CU_DH static inline void
pkpm_temp_source_implicit_advance_cell(
  const struct gkyl_pkpm_temp_source *up, double dt, const double *rate, const double *vtsq,
  double *GKYL_RESTRICT fluid, double *GKYL_RESTRICT shape, double *GKYL_RESTRICT temp_ratio
)
{
  int num_nodes = up->num_nodes;
  struct pkpm_temp_source_nodal state;
  double incr[PKPM_MAX_CONF_BASIS], incr_modal[PKPM_MAX_CONF_BASIS];
  pkpm_temp_source_nodal_state(up, fluid, vtsq, &state);

  for (int q = 0; q < num_nodes; ++q) {
    double nu_dt = rate[q] * dt;
    shape[q] = 1.0 / (1.0 + nu_dt * state.ratio[q]);
    incr[q] = state.has_density[q] ? nu_dt * (state.eps_target[q] - state.eps[q]) / (1.0 + nu_dt) :
                                     0.0;
    // energy before the step over that after it (the density does not change)
    temp_ratio[q] = state.eps[q] > 0.0 ? state.eps[q] / (state.eps[q] + incr[q]) : 1.0;
  }

  up->conf_to_modal(incr, incr_modal);
  double *energy = &fluid[PKPM_FLUID_ENERGY * num_nodes];
  for (int k = 0; k < num_nodes; ++k) {
    energy[k] += incr_modal[k];
  }
}

/**
 * Sizes and constants of the updater (shared by the host and device constructors); the kernels
 * are not set.
 *
 * @param up Updater to fill.
 * @param inp Input parameters.
 */
void pkpm_temp_source_setup(
  struct gkyl_pkpm_temp_source *up, const struct gkyl_pkpm_temp_source_inp *inp
);

/**
 * Create the updater with its kernels on the device.
 *
 * @param inp Input parameters defined in gkyl_pkpm_temp_source_inp struct.
 * @return New updater pointer.
 */
struct gkyl_pkpm_temp_source *gkyl_pkpm_temp_source_cu_dev_inew(
  const struct gkyl_pkpm_temp_source_inp *inp
);

/**
 * Device version of gkyl_pkpm_temp_source_advance: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param rate Source rate nu_Q at the nodes.
 * @param vtsq Source temperature over the mass, T_Q/m, at the nodes.
 * @param fluid Fluid state [rho, M (3), E] (p=1 expansions).
 * @param rhs Right-hand side of the fluid state to accumulate onto.
 * @param cflrate CFL rate of the fluid state to accumulate onto.
 * @param shape_rate Output relaxation rate of the normalized distributions at the nodes.
 */
void gkyl_pkpm_temp_source_advance_cu(
  const struct gkyl_pkpm_temp_source *up, const struct gkyl_range *conf_range,
  const struct gkyl_array *rate, const struct gkyl_array *vtsq, const struct gkyl_array *fluid,
  struct gkyl_array *rhs, struct gkyl_array *cflrate, struct gkyl_array *shape_rate
);

/**
 * Device version of gkyl_pkpm_temp_source_implicit_advance: the arrays are on the device.
 *
 * @param up Updater.
 * @param conf_range Configuration-space range.
 * @param dt Time step.
 * @param rate Source rate nu_Q at the nodes.
 * @param vtsq Source temperature over the mass, T_Q/m, at the nodes.
 * @param fluid Fluid state [rho, M (3), E] (p=1 expansions), updated in place.
 * @param shape Output shape factor S at the nodes.
 * @param temp_ratio Output: thermal energy before the step over that after it, at the nodes.
 */
void gkyl_pkpm_temp_source_implicit_advance_cu(
  const struct gkyl_pkpm_temp_source *up, const struct gkyl_range *conf_range, double dt,
  const struct gkyl_array *rate, const struct gkyl_array *vtsq, struct gkyl_array *fluid,
  struct gkyl_array *shape, struct gkyl_array *temp_ratio
);
