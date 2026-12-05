#pragma once

#include <gkyl_basis.h>
#include <gkyl_mom_type.h>
#include <gkyl_range.h>
#include <gkyl_vlasov_velocity_map.h>

// Sets of moments of the PKPM distributions [F, G, M0_perp, N_perp]. Mk is the k-th w moment
// of F, Mk_G that of G, mu = int M0_perp dw, m1 = int w M0_perp dw, m2 = int w^2 M0_perp dw
// and n0 = int N_perp dw (three components each).
enum gkyl_mom_pkpm_set {
  GKYL_MOM_PKPM_CONSTRAINT, // [M0, M2, M0_G, M1, mu (3)]: the moments the closures hold fixed.
  // The constraint moments followed by [M3, M1_G, m1 (3), m2/2 + n0 (3)], the heat fluxes and
  // the stress of the fluid system: all the moments the update takes of the stage state.
  GKYL_MOM_PKPM_UPDATE,
  GKYL_MOM_PKPM_DIAG // [M0, M1, M2, M0_G, M3, M1_G, M4, M2_G]: diagnostics.
};

// Input packaged as a struct
struct gkyl_mom_pkpm_inp {
  const struct gkyl_basis *conf_basis; // Configuration-space basis functions (p=1 serendipity).
  const struct gkyl_basis *phase_basis; // Phase-space basis functions (p=1 x p=2 hybrid).
  const struct gkyl_range *vel_range; // Velocity-space range of the velocity map.
  const struct gkyl_vlasov_velocity_map
    *vel_map; // Velocity map of the normalized velocity (the identity map on a uniform grid).
  double mass; // Mass of species (the moments are mass weighted).
  enum gkyl_mom_pkpm_set mom_set; // Set of moments to compute.
  bool use_gpu; // bool to determine if on GPU.
};

/**
 * Create new Vlasov parallel-kinetic-perpendicular-moment (pkpm) moment type object: the
 * mass-weighted w moments of the distributions [F, G, M0_perp, N_perp], with Mk the k-th w
 * moment of F and Mk_G that of G. The input array holds the distributions times the Jacobian
 * of the velocity map, on the computational velocity grid. The update takes two sets: the
 * constraint moments (7) of the right-hand side of the configuration-space pass, and the
 * moments of the update (15, the constraint moments first) of the stage state. The diagnostic
 * set has 8 moments (see gkyl_mom_pkpm_set).
 *
 * @param inp Input parameters defined in gkyl_mom_pkpm_inp struct.
 * @return New moment type object.
 */
struct gkyl_mom_type *gkyl_mom_pkpm_inew(const struct gkyl_mom_pkpm_inp *inp);

/**
 * Create new PKPM moment type object on NV-GPU. See gkyl_mom_pkpm_inew for documentation.
 *
 * @param inp Input parameters defined in gkyl_mom_pkpm_inp struct.
 * @return New moment type object.
 */
struct gkyl_mom_type *gkyl_mom_pkpm_cu_dev_inew(const struct gkyl_mom_pkpm_inp *inp);
