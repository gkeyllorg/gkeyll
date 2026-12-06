#pragma once

// Shared layout of struct mom_type_vlasov without RDC-only kernel tables,
// usable from both -rdc=true and -rdc=false CUDA translation units.

#include <stdbool.h>

#include <gkyl_array.h>
#include <gkyl_basis.h>
#include <gkyl_eqn_type.h>
#include <gkyl_mom_type.h>
#include <gkyl_range.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_vlasov_velocity_map.h>

struct mom_type_vlasov {
  struct gkyl_mom_type momt;
  bool use_vmap; // If using nonuniform velocity space grids.
  int hamil_dim; // Dimensionality of Hamiltonian.
  int hamil_offset; // Offset for indexing Hamiltonian from phase-space index.
  struct gkyl_range
    hamil_range; // Range for indexing Hamiltonian (either velocity-space range or full phase-space range).
  const struct gkyl_array *hamil; // Hamiltonian utilized to compute certain moments.
  struct gkyl_range vel_range; // Range for indexing velocity-space Jacobian and velocity map.
  const struct gkyl_vlasov_velocity_map
    *vel_map; // Velocity-space mapping object (acquired host-side; 0 if not given).
  const struct gkyl_array
    *vmap; // Velocity-space mapping (borrowed from vel_map; device pointer on GPUs).
  const struct gkyl_array
    *jacob_vel; // Velocity-space Jacobian (borrowed from vel_map; device pointer on GPUs).
  double v_thresh; // Threshold velocity for integration of moments over a subset of the domain.
  double f_thresh; // Threshold for whether we accumulate moment over subset of the domain.
  struct gkyl_range conf_range; // Range for indexing the conf-space Jacobian of the position map.
  const struct gkyl_vlasov_position_map
    *pos_map; // Configuration-space mapping object (acquired host-side; 0 if not mapped).
  const struct gkyl_array *jacob_pos; // Conf-space Jacobian (borrowed from pos_map; device pointer on
  // GPUs; 0 if not mapped).
  enum gkyl_distribution_moments mom_id; // Requested moment enum (host & device).
  enum gkyl_basis_type phase_ktype; // Kernel basis type from gkyl_basis_phase_kernel_type.
  enum gkyl_model_id model_id; // Vlasov model id (default, SR, canonical PB).
  enum gkyl_hamil_id hamil_id; // Hamiltonian layout id.
  bool is_integrated; // True for gkyl_int_mom_vlasov_* objects.
};
