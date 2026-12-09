#pragma once

// Shared layout of struct dg_vlasov without RDC-only kernel tables,
// usable from both -rdc=true and -rdc=false CUDA translation units.

#include <gkyl_array.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_eqn_type.h>
#include <gkyl_vlasov_kernels.h>
#include <gkyl_vlasov_triad_nodal_kernels.h>
#include <gkyl_vlasov_velocity_map.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_kernel_sets.h>

// Types for various kernels
typedef void (*hamil_vol_t)(
  const double *w, const double *dxv, const double *vmap, const double *jacob_pos,
  const double *jacob_vel, const double *poisson_tensor_conf, const double *hamil, const double *f,
  const double *f_no_J, double *GKYL_RESTRICT out
);

typedef void (*E_vol_t)(
  const double *w, const double *dxv, const double *jacob_vel, const double *qmem, const double *f,
  double *GKYL_RESTRICT out
);

typedef void (*phi_vol_t)(
  const double *w, const double *dxv, const double *jacob_pos, const double *jacob_vel,
  const double *phi, const double *f, double *GKYL_RESTRICT out
);

typedef void (*B_vol_t)(
  const double *w, const double *dxv, const double *jacob_vel, const double *hamil,
  const double *qmem, const double *f, double *GKYL_RESTRICT out
);

typedef void (*rad_vol_t)(
  const double *w, const double *dxv, const double *jacob_vel, const double *rad, const double *f,
  double *GKYL_RESTRICT out
);

typedef double (*vlasov_stream_surf_t)(
  const double *w, const double *dxv, const double *jacob_pos_l, const double *jacob_pos_c,
  const double *jacob_pos_r, const double *jacob_vel, const double *poisson_tensor_conf,
  const double *hamil, const double *fl, const double *fc, const double *fr,
  double *GKYL_RESTRICT out
);

typedef double (*vlasov_stream_boundary_surf_t)(
  const double *w, const double *dxv, const double *jacob_pos_edge, const double *jacob_pos_skin,
  const double *jacob_vel, const double *poisson_tensor_conf, const double *hamil, const int edge,
  const double *fedge, const double *fskin, double *GKYL_RESTRICT out
);

typedef double (*vlasov_stream_surf_from_flux_t)(
  const double *w, const double *dxv, const double *flux_l, const double *flux_r,
  double *GKYL_RESTRICT out
);

typedef double (*vlasov_stream_boundary_surf_from_flux_t)(
  const double *w, const double *dxv, const int edge, const double *flux, double *GKYL_RESTRICT out
);

typedef double (*vlasov_accel_surf_t)(
  const double *w, const double *dxv, const double *flux_l, const double *flux_r,
  double *GKYL_RESTRICT out
);

typedef double (*vlasov_accel_boundary_surf_t)(
  const double *w, const double *dxv, const int edge, const double *flux, double *GKYL_RESTRICT out
);

// The cv_index[cd].vdim[vd] is used to index the various list of
// kernels below
GKYL_CU_D static const struct {
  int vdim[4];
} cv_index[] = {
  {-1, -1, -1, -1}, // 0x makes no sense
  {-1, 0, 1, 2}, // 1x kernel indices
  {-1, 3, 4, 5}, // 2x kernel indices
  {-1, -1, -1, 6} // 3x kernel indices
};

// Volume forces tables.
typedef struct {
  hamil_vol_t kernels[4];
} gkyl_dg_vlasov_hamil_vol_kern_list;
typedef struct {
  E_vol_t kernels[4];
} gkyl_dg_vlasov_E_vol_kern_list;
typedef struct {
  phi_vol_t kernels[4];
} gkyl_dg_vlasov_phi_vol_kern_list;
typedef struct {
  B_vol_t kernels[4];
} gkyl_dg_vlasov_B_vol_kern_list;
typedef struct {
  rad_vol_t kernels[4];
} gkyl_dg_vlasov_rad_vol_kern_list;

// Surface kernel type tables.
typedef struct {
  vlasov_stream_surf_t kernels[4];
} gkyl_dg_vlasov_stream_surf_kern_list;
typedef struct {
  vlasov_stream_boundary_surf_t kernels[4];
} gkyl_dg_vlasov_stream_boundary_surf_kern_list;
typedef struct {
  vlasov_stream_surf_from_flux_t kernels[4];
} gkyl_dg_vlasov_stream_surf_from_flux_kern_list;
typedef struct {
  vlasov_stream_boundary_surf_from_flux_t kernels[4];
} gkyl_dg_vlasov_stream_boundary_surf_from_flux_kern_list;
typedef struct {
  vlasov_accel_surf_t kernels[4];
} gkyl_dg_vlasov_accel_surf_kern_list;
typedef struct {
  vlasov_accel_boundary_surf_t kernels[4];
} gkyl_dg_vlasov_accel_boundary_surf_kern_list;

struct dg_vlasov {
  struct gkyl_dg_eqn eqn; // Base object.
  int cdim; // Configuration-space dimensions.
  int pdim; // Phase-space dimensions.
  double
    skip_cell_thresh; // Phase-space density threshold for skipping cells in the Vlasov equation; by default no cells are skipped.
  int hamil_dim; // Dimensionality of Hamiltonian.
  int hamil_offset; // Offset for indexing Hamiltonian from phase-space index.
  bool use_vmap; // If Using vmap.
  bool use_conf_flux_surf; // If Using configuration-space fluxes for streaming terms (Triads).
  struct gkyl_range
    hamil_range; // Range for indexing Hamiltonian (either velocity-space range or full phase-space range).
  struct gkyl_range
    conf_range; // Configuration-space range for use in indexing forces (EM fields, potentials, etc.)
  struct gkyl_range vel_range; // Velocity-space range for use in velocity-space Jacobian.
  struct gkyl_range phase_range; // Range for indexing velocity-space flux.
  const struct gkyl_vlasov_velocity_map *
    vel_map; // Velocity-space mapping object (acquired host-side for lifetime safety; 0 if not given).
  const struct gkyl_array
    *jacob_vel; // Velocity-space Jacobian (borrowed from vel_map; device pointer on GPUs).
  const struct gkyl_array *
    vmap; // Velocity map (4-slot cubic rep per direction; borrowed from vel_map; device pointer on GPUs).
  const struct gkyl_vlasov_position_map *
    pos_map; // Configuration-space mapping object (acquired host-side for lifetime safety; 0 if not given).
  const struct gkyl_array *
    jacob_pos; // Configuration-space (position-map) Jacobian, per-conf-cell constant (borrowed from pos_map; device pointer on GPUs; defined on the extended conf range).
  const struct gkyl_array *
    poisson_tensor_conf; // Hamiltonian utilized to compute advection in configuration and velocity space.
  const struct gkyl_array
    *hamil; // Hamiltonian utilized to compute advection in configuration and velocity space.
  const struct gkyl_array *
    qmem; // q/m*(E,B) electromagnetic fields (including external electromagnetic fields and forces).
  const struct gkyl_array *pot_tot; // (q/m*(phi + phi_ext) + m*phi_g, q/m*A_ext) total potentials.
  const struct gkyl_array *rad; // Radiation force.
  const struct gkyl_array
    *conf_flux_surf; // Nodal expansion of fluxes at configuration space surfaces.
  const struct gkyl_array *vel_flux_surf; // Nodal expansion of fluxes at velocity space surfaces.
  const struct gkyl_array
    *f_no_J; // Distribution function without velocity-space Jacobian, used by the magnetic
  // field updates; NULL on the identity velocity map, where the input f is used.
  hamil_vol_t hamil_vol; // Volume term for Hamiltonian contribution to update from canonical bracket.
  E_vol_t E_vol; // Volume term for Lorentz forces due to electric fields.
  phi_vol_t phi_vol; // Volume term for scalar potential, -grad(phi), forces.
  B_vol_t Bx_vol; // Volume term for Lorentz forces due to magnetic fields in the x direction.
  B_vol_t By_vol; // Volume term for Lorentz forces due to magnetic fields in the y direction.
  B_vol_t Bz_vol; // Volume term for Lorentz forces due to magnetic fields in the z direction.
  rad_vol_t rad_vol; // Volume term for radiation drag forces.
  vlasov_stream_surf_t stream_surf[3]; // Surface terms for advection in configuration space.
  vlasov_stream_boundary_surf_t
    stream_boundary_surf[3]; // Boundary surface terms for advection in configuration space.
  vlasov_stream_surf_from_flux_t
    stream_surf_from_flux[3]; // Surface terms for streaming using fluxes.
  vlasov_stream_boundary_surf_from_flux_t
    stream_boundary_surf_from_flux[3]; // Surface terms for streaming using fluxes.
  vlasov_accel_surf_t accel_surf[3]; // Surface terms for acceleration.
  vlasov_accel_boundary_surf_t accel_boundary_surf[3]; // Surface terms for acceleration

  // Explicit host-side metadata for self-contained non-RDC fast paths (set in
  // both the CPU and device constructors; never inferred from device pointers).
  enum gkyl_basis_type b_type;
  int poly_order;
  enum gkyl_model_id model_id;
  enum gkyl_hamil_id hamil_id;
  bool has_E;
  bool has_phi;
  bool has_B;
  bool has_rad;
  bool use_lo;
};

#ifdef GKYL_HAVE_CUDA
struct gkyl_hyper_dg;
bool gkyl_dg_vlasov_is_fast_hyper_cu(const struct gkyl_hyper_dg *up);
bool gkyl_dg_vlasov_try_fast_hyper_cu(
  const struct gkyl_hyper_dg *up, const struct gkyl_range *update_range,
  const struct gkyl_array *fIn, struct gkyl_array *cflrate, struct gkyl_array *rhs
);
#endif
