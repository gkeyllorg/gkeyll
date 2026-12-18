#pragma once

// Private header for the fem_poisson_perp_floating updater, not for direct use in user code.

#include <gkyl_array_integrate.h>
#include <gkyl_fem_poisson_perp.h>
#include <gkyl_fem_poisson_perp_floating.h>

struct gkyl_fem_poisson_perp_floating {
  struct gkyl_basis basis; // Configuration-space basis.
  struct gkyl_range local; // Local range in which to solve.
  struct gkyl_comm *comm; // Communicator to reduce over ranks (not owned).
  bool use_gpu; // Whether to run on the GPU.

  struct gkyl_array *epsilon; // Polarization weight (permittivity) tensor.
  struct gkyl_fem_poisson_perp *poisson; // Solver with the floating sets grounded.

  int num_sets; // Number of floating sets.
  struct gkyl_array *response[GKYL_FEM_POISSON_PERP_FLOATING_MAX_SETS]; // Unit responses psi_k.
  // Inverse of the capacitance matrix a(psi_k,psi_l).
  double cap_inv[GKYL_FEM_POISSON_PERP_FLOATING_MAX_SETS][GKYL_FEM_POISSON_PERP_FLOATING_MAX_SETS];
  double offset[GKYL_FEM_POISSON_PERP_FLOATING_MAX_SETS]; // a(psi_k,phi_0).
  double potential[GKYL_FEM_POISSON_PERP_FLOATING_MAX_SETS]; // Floating potentials.

  struct gkyl_array *buffer; // Buffer for products and sums of fields.
  struct gkyl_array_integrate *integ; // Computes int f.
  struct gkyl_array_integrate *integ_form; // Computes int epsilon |grad_perp f|^2.
  double *red, *red_global; // Local and global integrals (on the device if use_gpu).
};
