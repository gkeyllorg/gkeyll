#pragma once

#include <gkyl_eqn_type.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_fluid_conf_flux_surf.h>

struct gkyl_dg_updater_fluid {
  enum gkyl_eqn_type eqn_id; // Identifier for equation type (e.g., Euler, see gkyl_eqn_type.h)
  bool use_gpu; // Boolean for if the update is performed on GPUs
  struct gkyl_dg_eqn *eqn_fluid; // Equation object
  struct gkyl_dg_fluid_conf_flux_surf *flux_slvr; // numerical fluxes on the faces
  struct gkyl_array *conf_flux_surf; // fluxes on the lower faces of each cell (acquired)
  struct gkyl_array *rate_surf; // CFL rates of the lower faces of each cell
  struct gkyl_hyper_dg *up_fluid; // solvers for specific fluid equation

  double fluid_tm; // total time spent in computing fluid equation
};
