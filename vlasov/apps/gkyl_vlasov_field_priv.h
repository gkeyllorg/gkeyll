#pragma once

// Private header for the Vlasov field object: the field struct shared by
// Vlasov-Maxwell and Vlasov-Poisson (with its dispatch function pointers), the
// type-agnostic vlasov_field_* API, and the vm_field_* / vp_field_* APIs.

#include <gkyl_dg_calc_pkpm_bvar.h>
#include <gkyl_array.h>
#include <gkyl_array_integrate.h>
#include <gkyl_bc_basic.h>
#include <gkyl_dg_bc_wedge.h>
#include <gkyl_dg_calc_em_vars.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_dg_maxwell.h>
#include <gkyl_dg_maxwell_divide_map_jac.h>
#include <gkyl_dg_node_geom.h>
#include <gkyl_dg_gr_maxwell_geom_source.h>
#include <gkyl_dynvec.h>
#include <gkyl_eqn_type.h>
#include <gkyl_eval_on_nodes.h>
#include <gkyl_fem_poisson.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_job_pool.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_vlasov.h>

struct vm_geom; // geometry data, defined in gkyl_vlasov_priv.h, owned by the app.
struct gkyl_vlasov_position_map; // configuration-space position map, defined in zero/, owned by the app.
struct vm_field; // the field object, defined below.

// Maximum number of self-consistent potentials solved for by the Vlasov-Poisson
// field: the electrostatic and the gravitational potential.
#define VP_MAX_POTENTIALS 2

// One scalar potential of the Vlasov-Poisson field: the (screened) Poisson problem
//   - nabla . (epsilon * nabla phi) + epsilon * mu_sq * phi = rho,  rho = sum_s src_weight(q_s, m_s) * n_s
// solved over the species, the weight with which the potential enters each
// species' total potential (acceleration -force_weight(q_s, m_s) * grad(phi)),
// and the integrated |grad phi|^2 + mu_sq phi^2 diagnostic. The electrostatic
// potential has epsilon = epsilon0, src_weight = q and force_weight = q/m, and
// is screened (mu_sq > 0) by a massive dark photon; the gravitational potential
// has epsilon = -1 (so that nabla^2 phi_g = rho), src_weight = alpha_g * m and
// force_weight = 1 (the same acceleration for every species).
struct vp_potential {
  char frame_name[32]; // Output name of the potential frames: <app>-<frame_name>_<frame>.gkyl.
  char energy_name[32]; // Output name of the energy diagnostic: <app>-<energy_name>.gkyl.
  double coupling; // Coupling constant of the source (alpha_g for gravity; unused otherwise).
  double mu_sq; // Inverse screening length squared (0 for an unscreened potential).
  // Factor of the integrated |grad phi|^2 + mu_sq phi^2 that gives the energy of the potential.
  double energy_fac;
  // Weight of a species' number density in the source, and of the potential in
  // that species' total potential, given the species' charge and mass.
  double (*src_weight)(const struct vp_potential *pot, double charge, double mass);
  double (*force_weight)(const struct vp_potential *pot, double charge, double mass);
  // Square of the rate of the potential's response per unit number density of a species: the
  // plasma frequency q^2/(epsilon0 m) of the electrostatic potential and the Jeans rate alpha_g m
  // of the gravitational one (the step bound of the staggered split, where the coupling of the
  // fluids is explicit).
  double (*rate_sq_weight)(const struct vp_potential *pot, double charge, double mass);
  // Whether the force of the potential on a species is q/m times its electric field -grad(phi)
  // (the electrostatic potential), rather than the same acceleration for every species (gravity).
  bool is_electric;
  // Its part of the forces of the kick of the staggered operator split (set by
  // vp_field_set_source_split): the electrostatic potential adds phi to phi_sum, the potential of
  // the electric field; the gravitational one sets accel_grav = -grad(phi_g).
  void (*kick_func)(
    struct gkyl_vlasov_app *app, struct vm_field *field, const struct vp_potential *pot
  );

  struct gkyl_array
    *epsilon; // Permittivity in the Poisson equation (constant, or metric tensor on a mapped mesh).
  struct gkyl_array *rho, *rho_global; // Local and global source density.
  // Source of the held backgrounds (zero without one), subtracted from the source in every solve:
  // the potential is that of the departure of the species from their held backgrounds.
  struct gkyl_array *rho_bg;
  struct gkyl_array *phi, *phi_global; // Local and global potential.
  struct gkyl_array *phi_host; // Host copy of the potential for I/O.
  struct gkyl_array *
    ksq; // -epsilon * mu_sq (times the conf Jacobian on a mapped mesh) in the Helmholtz solve; NULL if unscreened.
  struct gkyl_fem_poisson *fem_poisson; // Poisson solver.
  struct gkyl_array
    *sq_wgt; // Weight (the conf Jacobian) of the int phi^2 energy term; NULL if unscreened.
  // Neutralizing background of an unscreened fully periodic solve. The FEM solve removes the
  // computational-space mean of its source, which carries the position-map Jacobian J: on a
  // position map that is a background proportional to 1/J in physical space. There the source
  // first loses J times its physical mean, int J rho dxi / int J dxi, so the background is uniform
  // (a no-op on a uniform mesh and for other boundary conditions).
  void (*neutralize_func)(
    struct gkyl_vlasov_app *app, struct vm_field *field, struct vp_potential *pot
  );
  struct gkyl_array *jac_dg; // J of each cell as a DG field (NULL without the neutralization)
  struct gkyl_array *rho_avg; // cell averages of the source (buffer)
  double *rho_red; // reduction of the source over the local range
  double jac_sum; // sum of J over the global range
  struct gkyl_array_integrate *calc_sq; // int phi^2 integrator; NULL if unscreened.
  // Memory for use in reduction of the energy: [int |grad phi|^2, int phi^2].
  double *energy_red, *energy_red_global;
  gkyl_dynvec integ_energy; // Integrated energy diagnostic.
};

// field data
struct vm_field {
  struct gkyl_vlasov_field info; // data for field
  enum gkyl_field_id field_id; // Type of field.

  // Pointers to various functions selected at runtime (by field type).
  double (*update_func)(
    gkyl_vlasov_app *app, int stage, double tcurr, const struct gkyl_array *fin[],
    const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
  );
  void (*combine_func)(
    gkyl_vlasov_app *app, struct vm_field *field, struct gkyl_array *out, double c1,
    const struct gkyl_array *arr1, double c2, const struct gkyl_array *arr2
  );
  void (*copy_range_func)(
    gkyl_vlasov_app *app, struct vm_field *field, struct gkyl_array *out,
    const struct gkyl_array *inp
  );
  void (*apply_ic_func)(
    gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *fin[], double t0
  );
  void (*apply_bc_func)(gkyl_vlasov_app *app, const struct vm_field *field, struct gkyl_array *em);
  void (*limiter_func)(gkyl_vlasov_app *app, struct vm_field *field, struct gkyl_array *em);
  void (*complete_update_func)(
    gkyl_vlasov_app *app, double dt, const struct gkyl_array *fin[],
    const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
  );
  void (*calc_ext_em_func)(gkyl_vlasov_app *app, struct vm_field *field, double tm);
  void (*calc_app_current_func)(gkyl_vlasov_app *app, struct vm_field *field, double tm);
  void (*calc_ext_pot_func)(gkyl_vlasov_app *app, struct vm_field *field, double tm);
  void (*calc_energy_func)(
    gkyl_vlasov_app *app, double tm, struct vm_field *field, const struct gkyl_array *fin[]
  );
  void (*write_func)(gkyl_vlasov_app *app, double tm, int frame, const struct gkyl_array *fin[]);
  void (*write_energy_func)(gkyl_vlasov_app *app);
  // The field quantities of PKPM species (b, its gradient, d_t B/|B|, the total field) of the
  // present state, for the output.
  void (*calc_diag_vars_func)(gkyl_vlasov_app *app, struct vm_field *field);
  // Restart the field from the named file. Vlasov-Maxwell reads the EM field;
  // Vlasov-Poisson evaluates its external potentials/fields (the
  // potential is solved from the distribution whenever it is needed); the null
  // field is a no-op.
  struct gkyl_app_restart_status (*from_file_func)(
    gkyl_vlasov_app *app, struct vm_field *field, const char *fname
  );
  void (*release_func)(const gkyl_vlasov_app *app, struct vm_field *field);

  union {
    // Vlasov-Maxwell.
    struct {
      struct gkyl_job_pool *job_pool; // Job pool
      struct gkyl_array *em, *em1, *emnew; // arrays for updates
      struct gkyl_array *cflrate; // CFL rate in each cell
      struct gkyl_array *bc_buffer; // buffer for applying non-periodic BCs
      struct gkyl_array *bc_buffer_lo_fixed[3],
        *bc_buffer_up_fixed[3]; // fixed buffers for time independent BCs
      // Open BCs: the held field (the initial condition, read in the ghost cells; that of a
      // GKYL_FIELD_OPEN_RELAX edge relaxes to the field of the boundary cells; NULL without an
      // open edge).
      struct gkyl_array *em_open_held;

      struct gkyl_array *em_host; // host copy for use IO and initialization

      bool has_sigma; // flag to indicate there is a resistive layer
      struct gkyl_array *sigma; // resistive layer, the damping rate of E at the quadrature points
      struct gkyl_dg_calc_resistive_layer *sigma_slvr; // explicit increment of the resistive layer
      double sigma_max; // largest sigma over the local range (0 without a layer)

      gkyl_hyper_dg *slvr; // Maxwell solver
      // Face fluxes of the Maxwell solve, and the Maxwell equation object whose face-flux terms
      // they are (it holds the held field of the open edges).
      struct gkyl_dg_conf_flux_surf *calc_flux_surf;
      struct gkyl_dg_eqn *eqn_maxwell;

      double psi_damp_rate; // decay rate of the correction potential psi (0: no damping)
      struct gkyl_array *psi_damp; // psi, for its damping (NULL without damping)

      bool limit_em; // boolean for whether or not we are limiting EM fields
      struct gkyl_dg_calc_em_vars *calc_em_vars; // Updater to limit EM fields

      struct gkyl_array *em_energy; // EM energy components in each cell
      double *em_energy_red; // memory for use in GPU reduction of EM energy

      bool use_ghost_current; // Are we using ghost currents to correct dE/dt = -J in 1x
      struct gkyl_array *ghost_current; // Array for storing global average of current density
      double *red_ghost_current; // memory for use in GPU reduction of average of current density

      bool use_geom_sources; // Accumulate the geometric sources of GR-Maxwell onto the field RHS?
      struct gkyl_array *geom_source; // Geometric source contribution to field RHS.
      struct gkyl_dg_gr_maxwell_geom_source
        *calc_geom_source; // Updater for geometric source contribution.

      // boundary conditions on lower/upper edges in each direction
      enum gkyl_field_bc_type lower_bc[3], upper_bc[3];
      enum gkyl_field_bc_type excision_bc; // That of the surface of the excised cells.
      // Pointers to updaters that apply BC.
      struct gkyl_bc_basic *bc_lo[3];
      struct gkyl_bc_basic *bc_up[3];

      double *omega_cfl;
    };

    // Vlasov-Poisson.
    struct {
      // Potentials solved for, in order: the electrostatic potential when
      // epsilon0 > 0 and some species is charged, then the gravitational
      // potential when alpha_g > 0 and some species has mass.
      int num_pots; // Number of potentials solved for (0 to VP_MAX_POTENTIALS).
      struct vp_potential pots[VP_MAX_POTENTIALS];
      // Solve of one potential from its accumulated source: the Poisson solve, or zero while the
      // held backgrounds are captured (vp_field_background_begin).
      void (*pot_solve_func)(
        struct gkyl_vlasov_app *app, struct vm_field *field, struct vp_potential *pot
      );

      struct gkyl_range global_sub_range; // sub range of intersection of global range and local range
        // for solving subset of Poisson solves with parallelization in z

      // Integrated |grad phi|^2 energy diagnostic shared by the potentials: the
      // weight (1 on a uniform mesh, the metric tensor on a mapped mesh) and the
      // integrate updater.
      struct gkyl_array *grad_sq_wgt;
      struct gkyl_array_integrate *calc_grad_sq;

      // Forces of the potentials on the fluid aspects, the kick of the staggered operator split
      // (vp_field_set_source_split; NULL otherwise): the electric field of the electrostatic and
      // the external potential, E = -grad(phi + phi_ext), in the layout of an EM field
      // [E, B, phi, psi] with zero B (the source solve reads it as its static field), and the
      // gravitational acceleration -grad(phi_g) (zero without self-gravity).
      struct gkyl_array *em_pot;
      struct gkyl_array *accel_grav;
      struct gkyl_array *phi_sum; // phi + phi_ext, the potential of em_pot (buffer)
      struct gkyl_basis basis_grad; // p=1 serendipity basis of the gradients (p=1 tensor alike)
      // The physical gradient of a potential, out = -grad(phi) in its first cdim components: the
      // computational gradient, on a position map divided in each direction by the per-cell
      // constant J_d of the map (rjacob_dir holds 1/J_d, grad_buf the computational gradient).
      void (*grad_func)(
        struct gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *phi,
        struct gkyl_array *out
      );
      struct gkyl_array *rjacob_dir;
      struct gkyl_array *grad_buf;
      // The total field of PKPM species with the E of the kick (a no-op without PKPM species).
      void (*kick_tot_em_func)(struct gkyl_vlasov_app *app, struct vm_field *field);
    };
  };

  struct vm_geom *geom; // Geometry data for GR-DG-Maxwell (owned by app as app->vm_geom)
  // Stationary state of the initial condition (0 unless the field takes one).
  struct gkyl_gr_stationary *stationary;
  bool weight_by_pos_jacob; // True for the standard E_B Maxwell field on a non-identity position map
    // and with PKPM species: em stores J*E, J*B; em_no_J holds the physical E, B for force/I/O.
  struct gkyl_array *em_no_J; // EM field without its Jacobian weight (GR: det_h; mapped E_B: J)
  struct gkyl_array *em_no_J_host; // host copy for I/O
  // Geometry at the nodes, acquired from the geometry of the app: the frames of the faces and the
  // metric of the volume nodes.
  struct gkyl_dg_node_geom *node_geom;
  // The standard field on the grid mapped by gkyl_vm.mapc2p: the geometry of the grid at the
  // nodes (host object, acquired from the geometry of the app; 0 without the map). em holds the fields in the Cartesian components of
  // the physical space times the Jacobian of the map, em_no_J the fields divided by the
  // projection of the Jacobian at the nodes.
  bool is_mapped;
  struct gkyl_dg_geom *dg_geom;
  // The Jacobian of em: on the mapping mapc2p jacob, the projection of the Jacobian of the map with
  // the quadrature of dg_geom (0 without the map); jacob_nodes, its values at the p + 1
  // Gauss-Legendre nodes per direction of the node operators, otherwise those of the Jacobian of
  // the position map (the standard field only).
  struct gkyl_array *jacob;
  struct gkyl_array *jacob_nodes;
  // Wedge edges (GKYL_TOPOLOGY_WEDGE on both edges of a direction of the mapped grid): the
  // directions, and the updaters that rotate E and B of the periodic image in the ghost cells of
  // the edges this rank holds (0 elsewhere).
  int num_wedge_dirs;
  int wedge_dirs[GKYL_MAX_CDIM];
  struct gkyl_dg_bc_wedge *wedge_lo[GKYL_MAX_CDIM], *wedge_up[GKYL_MAX_CDIM];
  struct gkyl_array *conf_flux_surf; // Modal expansions of the face fluxes of the Maxwell solve.
  struct gkyl_array *rate_surf; // time-step rate of each lower face, [dir]

  bool has_ext_em; // flag to indicate there are external electromagnetic fields (E, B)
  bool ext_em_evolve; // flag to indicate external electromagnetic fields are time dependent
  struct gkyl_array *ext_em; // external electromagnetic fields
  struct gkyl_array *ext_em_host; // host copy for use in IO and projecting
  gkyl_proj_on_basis *ext_em_proj; // projector for external electromagnetic field

  bool has_app_current; // flag to indicate there is an applied current
  bool app_current_evolve; // flag to indicate applied current is time dependent
  struct gkyl_array *app_current; // applied current
  struct gkyl_array *app_current_host; // host copy for use in IO and projecting
  gkyl_proj_on_basis *app_current_proj; // projector for applied current

  bool has_ext_pot; // flag to indicate there are external potentials (phi, A)
  bool ext_pot_evolve; // flag to indicate external external potentials are time dependent
  struct gkyl_array *ext_pot; // external potentials
  struct gkyl_array *ext_pot_host; // host copy for use in IO and projecting
  gkyl_eval_on_nodes *ext_pot_proj; // evaluates the external potentials at nodes

  gkyl_dynvec
    integ_energy; // integrated energy components (Vlasov-Maxwell; Vlasov-Poisson keeps one per potential)
  bool is_first_energy_write_call; // flag for energy dynvec(s) written first time

  // PKPM species (has_bvar): b = B/|B|, its gradient and d_t B/|B| of the stage, formed from the
  // physical fields of the stage (em_no_J) plus the external ones.
  bool has_bvar; // true if a species needs the magnetic unit vector (PKPM species)
  struct gkyl_array *tot_em; // total electromagnetic field

  struct gkyl_array *bvar; // magnetic field unit vector b = B/|B| [bx, by, bz] (p=1)
  // Field direction on the exterior side of the faces of the edges of the domain, in the ghost
  // cells beyond them: its expansion over the face, [component][surface mode].
  struct gkyl_array *bvar_edge;
  struct gkyl_array *grad_b; // weak (surface-averaged) gradient of b, cdim x 3 expansions
  // physical time derivative [E, B, phi, psi] of the stage fields, the Maxwell right-hand side
  // divided by the position-map Jacobian (computed first in each stage; zero for a static field;
  // its E part lacks the explicit current, which is added after the species update)
  struct gkyl_array *dt_em_no_J;
  // d_t B/|B| of the stage at the Gauss-Legendre nodes of b, interpolated to p=1: the force
  // kernels of the first harmonic form d_t b = (I - b b) . (d_t B/|B|) from it
  struct gkyl_array *dtB_over_magB;
  struct gkyl_dg_calc_pkpm_bvar *calc_bvar; // Updater computing b by nodal normalization
};

/** vlasov_field API: type-agnostic operations on the field object (vlasov_field.c). */

/**
 * Create the field object, dispatching on the field type (Maxwell, Poisson, or
 * the null field when no field is present).
 *
 * @param vm App inputs
 * @param app Vlasov app object
 * @return New field object
 */
struct vm_field *vlasov_field_new(struct gkyl_vm *vm, struct gkyl_vlasov_app *app);

/**
 * Update the field at the current time: the RHS of Maxwell's equations, or the
 * Poisson solve for the potential from the charge density.
 *
 * @param app Vlasov app object
 * @param stage SSP-RK3 stage (1, 2 or 3) of the update
 * @param tcurr Current time
 * @param fin[] Input distribution functions (indexed by species)
 * @param fluidin[] Input fluid states (indexed by species)
 * @param emin Input EM field
 * @param emout On output, the field RHS
 * @return Maximum stable time-step (DBL_MAX for the Poisson solve)
 */
double vlasov_field_update(
  gkyl_vlasov_app *app, int stage, double tcurr, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
);

/**
 * Combine RK stages of the field state, out = c1*arr1 + c2*arr2 (no-op for
 * Vlasov-Poisson).
 *
 * @param app Vlasov app object
 * @param out Output array
 * @param c1 Coefficient of arr1
 * @param arr1 First input array
 * @param c2 Coefficient of arr2
 * @param arr2 Second input array
 */
void vlasov_field_combine(
  gkyl_vlasov_app *app, struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2
);

/**
 * Copy the field state, out = inp (no-op for Vlasov-Poisson).
 *
 * @param app Vlasov app object
 * @param out Output array
 * @param inp Input array
 */
void vlasov_field_copy_range(
  gkyl_vlasov_app *app, struct gkyl_array *out, const struct gkyl_array *inp
);

/**
 * Compute field initial conditions.
 *
 * @param app Vlasov app object
 * @param fin[] Input distribution functions (indexed by species)
 * @param t0 Time for initial conditions
 */
void vlasov_field_apply_ic(gkyl_vlasov_app *app, const struct gkyl_array *fin[], double t0);

/**
 * Apply boundary conditions to the field (no-op for Vlasov-Poisson).
 *
 * @param app Vlasov app object
 * @param em Field to apply BCs to
 */
void vlasov_field_apply_bc(gkyl_vlasov_app *app, struct gkyl_array *em);

/**
 * Limit slopes of the field (no-op for Vlasov-Poisson).
 *
 * @param app Vlasov app object
 * @param em Field to limit
 */
void vlasov_field_limiter(gkyl_vlasov_app *app, struct gkyl_array *em);

/**
 * Complete the field update: for Vlasov-Maxwell, accumulate the species current
 * onto the RHS and finalize emout = emin + dt*RHS (no-op for Vlasov-Poisson).
 *
 * @param app Vlasov app object
 * @param dt Time-step
 * @param fin[] Input distribution functions (indexed by species)
 * @param fluidin[] Input fluid moments (indexed by species)
 * @param emin Input EM field
 * @param emout On input the field RHS, on output the updated field
 */
void vlasov_field_complete_update(
  gkyl_vlasov_app *app, double dt, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
);

/**
 * Compute the external electromagnetic field.
 *
 * @param app Vlasov app object
 * @param tm Time at which to evaluate the field
 */
void vlasov_field_calc_ext_em(gkyl_vlasov_app *app, double tm);

/**
 * Compute the applied current.
 *
 * @param app Vlasov app object
 * @param tm Time at which to evaluate the current
 */
void vlasov_field_calc_app_current(gkyl_vlasov_app *app, double tm);

/**
 * Compute the external potentials.
 *
 * @param app Vlasov app object
 * @param tm Time at which to evaluate the potentials
 */
void vlasov_field_calc_ext_pot(gkyl_vlasov_app *app, double tm);

// What vlasov_field_background_begin sets aside for vlasov_field_background_end.
struct vlasov_field_background_capture {
  bool ext_em_evolve; // the external fields are time dependent
  bool ext_pot_evolve; // the external potentials are time dependent
};

/**
 * Start the capture of the held backgrounds (gkyl_vlasov_app_apply_ic): until
 * vlasov_field_background_end no field exerts an electric force. The evolved Maxwell field is
 * set aside (in em1) and zeroed, the potentials of the Poisson field are zero
 * (vp_field_background_begin), and so are the electric part of the external field and the
 * external scalar potential, which the stages do not evaluate again meanwhile. The external
 * magnetic field and vector potential stay. A kinetic species has the electric forces in its
 * stages and a fluid aspect under the operator split has them in the source step, which the
 * capture does not evaluate: a hold derived with them would differ by type of species, and it
 * would cancel an external electric force on a kinetic species for good.
 *
 * @param app Vlasov app object
 * @param cap What is set aside for vlasov_field_background_end
 */
void vlasov_field_background_begin(
  gkyl_vlasov_app *app, struct vlasov_field_background_capture *cap
);

/**
 * End the capture of the held backgrounds, with the held species on their backgrounds: store
 * their source of the potentials (vp_field_background_end), put the evolved Maxwell field back,
 * and evaluate the external fields and potentials again.
 *
 * @param app Vlasov app object
 * @param cap What vlasov_field_background_begin set aside
 * @param t0 Time of the initial conditions
 */
void vlasov_field_background_end(
  gkyl_vlasov_app *app, const struct vlasov_field_background_capture *cap, double t0
);

/**
 * Compute the field energy diagnostic. Vlasov-Poisson solves for the potential
 * from fin[] so the diagnostic is at time tm.
 *
 * @param app Vlasov app object
 * @param tm Time at which the diagnostic is computed
 * @param fin[] Input distribution functions (indexed by species)
 */
void vlasov_field_calc_energy(gkyl_vlasov_app *app, double tm, const struct gkyl_array *fin[]);

/**
 * Write the field. Vlasov-Poisson solves for the potential from fin[] so the
 * written potential is at time tm.
 *
 * @param app Vlasov app object
 * @param tm Time-stamp
 * @param frame Frame number
 * @param fin[] Input distribution functions (indexed by species)
 */
void vlasov_field_write(gkyl_vlasov_app *app, double tm, int frame, const struct gkyl_array *fin[]);

/**
 * Write the field energy diagnostic.
 *
 * @param app Vlasov app object
 */
void vlasov_field_write_energy(gkyl_vlasov_app *app);

/**
 * Compute the field quantities of PKPM species (b, its gradient, d_t B/|B| and the total field)
 * of the present state, for the output (no-op for the null field).
 *
 * @param app Vlasov app object
 */
void vlasov_field_calc_diag_vars(gkyl_vlasov_app *app);

/**
 * Restart the field from the named file (dispatches by field type).
 *
 * @param app Vlasov app object
 * @param fname File to read
 * @return Restart status
 */
struct gkyl_app_restart_status vlasov_field_from_file(gkyl_vlasov_app *app, const char *fname);

/**
 * Restart the field from a frame: name the frame file, restart from it, mark
 * the energy diagnostic to append, and set the app clock to the frame time
 * when the field has a restart file of its own (the species restart sets the
 * clock for every field type).
 *
 * @param app Vlasov app object
 * @param frame Frame number
 * @return Restart status
 */
struct gkyl_app_restart_status vlasov_field_read_from_frame(gkyl_vlasov_app *app, int frame);

/**
 * Release the field object.
 *
 * @param app Vlasov app object
 */
void vlasov_field_release(gkyl_vlasov_app *app);

/** vm_field API (Vlasov-Maxwell): implemented in vm_field.c. */

/**
 * Create new field object
 *
 * @param vm Input VM data
 * @param app Vlasov app object
 * @return Newly created field
 */
struct vm_field *vm_field_new(struct gkyl_vm *vm, struct gkyl_vlasov_app *app);

/**
 * Compute field initial conditions.
 *
 * @param app Vlasov app object
 * @param field Field object
 * @param fin[] Input distribution functions; unused for Vlasov-Maxwell
 * @param t0 Time for use in ICs
 */
void vm_field_apply_ic(
  gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *fin[], double t0
);

/**
 * Compute external electromagnetic fields
 *
 * @param app Vlasov app object
 * @param field Field object
 * @param tm Time for use in external electromagnetic fields computation
 */
void vm_field_calc_ext_em(gkyl_vlasov_app *app, struct vm_field *field, double tm);

/**
 * Compute applied currents
 *
 * @param app Vlasov app object
 * @param field Field object
 * @param tm Time for use in applied current computation
 */
void vm_field_calc_app_current(gkyl_vlasov_app *app, struct vm_field *field, double tm);

/**
 * Compute external potentials
 *
 * @param app Vlasov app object
 * @param field Field object
 * @param tm Time for use in external potentials computation
 */
void vm_field_calc_ext_pot(gkyl_vlasov_app *app, struct vm_field *field, double tm);

/**
 * Accumulate the current of each species onto the E rows of the field RHS
 * (kinetic: -q/eps0 M1; Euler fluids coupled explicitly: -q/(m eps0) rho u),
 * then the applied current unless the fluid-EM coupling is implicit.
 *
 * @param app Vlasov app object
 * @param fin[] Input distribution functions, indexed by species (NULL for fluid-only species)
 * @param fluidin[] Input fluid arrays, indexed by species (NULL for kinetic-only species)
 * @param emout On output, the RHS from the field solver *with* accumulated current density
 */
void vm_field_accumulate_current(
  gkyl_vlasov_app *app, const struct gkyl_array *fin[], const struct gkyl_array *fluidin[],
  struct gkyl_array *emout
);

/**
 * Accumulate geometric source terms onto RHS from field equations.
 *
 * @param app Vlasov app object
 * @param emin Input field of the stage
 * @param vm_geom Geometry data
 * @param emout On output, the RHS from the field solver *with* geometric sources
 */
void vm_field_accumulate_geom_sources(
  gkyl_vlasov_app *app, const struct gkyl_array *emin, const struct vm_geom *vm_geom,
  struct gkyl_array *emout
);

/**
 * Limit slopes of solution of EM variables
 *
 * @param app Vlasov app object
 * @param field Pointer to field
 * @param em Input (and Output after limiting) EM fields
 */
void vm_field_limiter(gkyl_vlasov_app *app, struct vm_field *field, struct gkyl_array *em);

/**
 * Seed fixed-function field BC buffers from the stored field state.
 *
 * @param app Vlasov app object
 * @param field Pointer to field
 */
void vm_field_buffer_fixed_func_bc(gkyl_vlasov_app *app, struct vm_field *field);

/**
 * Compute RHS from field equations
 *
 * @param app Vlasov app object
 * @param field Pointer to field
 * @param em Input field
 * @param rhs On output, the RHS from the field solver
 * @return Maximum stable time-step
 */
double vm_field_rhs(
  gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *em, struct gkyl_array *rhs
);

/**
 * Accumulate the right-hand side of Maxwell's equations (curl and cleaning terms) of a field onto
 * rhs: the face fluxes of em, then the volume and surface terms of the solver. Accumulates the CFL
 * frequency onto the cflrate of the field.
 *
 * @param app Vlasov app object
 * @param field Pointer to field
 * @param em Input field, with its ghost cells set
 * @param rhs Right-hand side to increment
 */
void vm_field_maxwell_rhs(
  gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *em, struct gkyl_array *rhs
);

/**
 * Switch the field to the transport step of the staggered operator split (see
 * vlasov_update_op_split): the Maxwell RHS with zero E rows and no species
 * currents, since E advances only in the fluid-EM source step, which takes the
 * currents of the kinetic species as known. Called at construction, once the
 * app knows the fluid-EM coupling is implicit.
 *
 * @param app Vlasov app object
 * @param field Pointer to field
 */
void vm_field_set_source_split(gkyl_vlasov_app *app, struct vm_field *field);

/**
 * Ghost-current correction to dE/dt = -J in 1x: remove the global average of the current of a
 * species from the field right-hand side (the cell average of fac * current / nx summed over the
 * domain is added back). A no-op without the ghost current.
 *
 * @param app Vlasov app object
 * @param field Field object
 * @param fac Factor of the current (current holds J_x / fac in its leading component)
 * @param current Current of the species over fac (J-weighted on a position map)
 * @param target Field right-hand side to accumulate onto
 */
void vm_field_accumulate_ghost_current(
  gkyl_vlasov_app *app, struct vm_field *field, double fac, const struct gkyl_array *current,
  struct gkyl_array *target
);

/**
 * Compute the magnetic field unit vector b (of the total field, with the external field) and
 * its gradient, with the physical fields of the stage (em_no_J). Fields with PKPM species only.
 *
 * @param app Vlasov app object
 * @param field Field object (output bvar is stored in field object)
 * @param em Input electromagnetic fields (with boundary conditions applied)
 */
void vm_field_calc_bvar(gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *em);

/**
 * Compute b, its gradient and d_t B/|B| of the current field, for the output. Between updates
 * the field object holds those of the input of the last stage.
 *
 * @param app Vlasov app object
 * @param field Field object
 */
void vm_field_calc_diag_vars(gkyl_vlasov_app *app, struct vm_field *field);

/**
 * Field update of a stage with PKPM species: b and its gradient of the stage fields, the
 * right-hand side of Maxwell's equations and d_t B/|B|.
 *
 * @param app Vlasov app object
 * @param stage SSP-RK3 stage (1, 2 or 3)
 * @param tcurr Time of the stage
 * @param fin Stage distributions (unused)
 * @param fluidin Stage fluid states (unused)
 * @param emin Input electromagnetic fields
 * @param emout On output, the right-hand side of Maxwell's equations
 * @return Maximum stable time-step
 */
double vm_field_update_bvar(
  gkyl_vlasov_app *app, int stage, double tcurr, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
);

/**
 * The physical fields of a state of the standard Maxwell field that carries the Jacobian of the
 * grid, in the cells of a range: the state divided by the Jacobian of the position map, or on the
 * mapping mapc2p the fields of the fluxes of the field (gkyl_dg_maxwell_divide_map_jac).
 *
 * @param app Vlasov app object
 * @param field Pointer to field (with weight_by_pos_jacob or is_mapped)
 * @param range Range of the cells
 * @param em Input state of the field
 * @param em_no_J Output physical fields
 */
void vm_field_physical(
  gkyl_vlasov_app *app, const struct vm_field *field, const struct gkyl_range *range,
  const struct gkyl_array *em, struct gkyl_array *em_no_J
);

/**
 * Physical quantities of the standard Maxwell field on the mapping mapc2p weighted by the Jacobian
 * of its state, in the cells of a range: the projection, by weak multiplication, of the product of
 * the projection of the Jacobian of the map with the quadrature of the field (vm_field.jacob) and
 * each component. A uniform physical current gives the current of a uniform field of the solve.
 *
 * @param app Vlasov app object
 * @param field Pointer to field (with is_mapped)
 * @param range Range of the cells
 * @param num_comp Number of components to weight
 * @param in Input physical quantities
 * @param comp_in First component of in to weight
 * @param out Output weighted quantities, components 0 to num_comp - 1
 */
void vm_field_weight_by_jacob(
  gkyl_vlasov_app *app, const struct vm_field *field, const struct gkyl_range *range, int num_comp,
  const struct gkyl_array *in, int comp_in, struct gkyl_array *out
);

/**
 * Ghost current (1x periodic): fac times the average over the domain of the first coefficient
 * of the first component of an array (the x-component of a current, or E_x), reduced across
 * ranks. The field's ghost_current array is used as scratch.
 *
 * @param app Vlasov app object
 * @param field Pointer to field (with use_ghost_current)
 * @param fac Factor multiplying the average
 * @param arr Array whose leading coefficient is averaged
 * @return fac times the global average
 */
double vm_field_ghost_current_mean(
  gkyl_vlasov_app *app, struct vm_field *field, double fac, const struct gkyl_array *arr
);

/**
 * Update the field at the current time: compute the RHS of Maxwell's equations.
 * Assigned to the field's update_func; returns the max stable time-step.
 *
 * @param app Vlasov app object
 * @param stage SSP-RK3 stage (1, 2 or 3) of the update; unused for Maxwell
 * @param tcurr Current time
 * @param fin[] Input distribution function (num_species size); unused for Maxwell
 * @param fluidin[] Input fluid states (num_species size); unused for Maxwell
 * @param emin Input field
 * @param emout On output, the RHS from the field solver
 * @return Maximum stable time-step
 */
double vm_field_update(
  gkyl_vlasov_app *app, int stage, double tcurr, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
);

/**
 * Complete the field update: accumulate the species current onto the RHS
 * (unless the field is static) and finalize emout = emin + dt*RHS.
 *
 * @param app Vlasov app object
 * @param dt Time-step taken
 * @param fin[] Input distribution function (num_species size)
 * @param fluidin[] Input fluid arrays, indexed by species
 * @param emin Input field of the stage
 * @param emout On output, the completed field emin + dt*RHS
 */
void vm_field_complete_update(
  gkyl_vlasov_app *app, double dt, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
);

/**
 * Combine RK stages of the field state (out = c1*arr1 + c2*arr2).
 *
 * @param app Vlasov app object
 * @param field Pointer to field
 * @param out On output, c1*arr1 + c2*arr2
 * @param c1 Coefficient of arr1
 * @param arr1 First field array
 * @param c2 Coefficient of arr2
 * @param arr2 Second field array
 */
void vm_field_combine(
  gkyl_vlasov_app *app, struct vm_field *field, struct gkyl_array *out, double c1,
  const struct gkyl_array *arr1, double c2, const struct gkyl_array *arr2
);

/**
 * Copy the field state (out = inp).
 *
 * @param app Vlasov app object
 * @param field Pointer to field
 * @param out On output, a copy of inp
 * @param inp Field array to copy
 */
void vm_field_copy_range(
  gkyl_vlasov_app *app, struct vm_field *field, struct gkyl_array *out, const struct gkyl_array *inp
);

/**
 * Apply BCs to field
 *
 * @param app Vlasov app object
 * @param field Pointer to field
 * @param f Field to apply BCs
 */
void vm_field_apply_bc(gkyl_vlasov_app *app, const struct vm_field *field, struct gkyl_array *f);

/**
 * Relax the held field of the GKYL_FIELD_OPEN_RELAX boundaries to the field of the boundary
 * cells over a completed time step.
 *
 * @param app Vlasov app object
 * @param field Pointer to field
 * @param dt Time step that was taken
 */
void vm_field_relax_open_bc(gkyl_vlasov_app *app, struct vm_field *field, double dt);

/**
 * Write out electromagnetic fields.
 *
 * @param app Vlasov app object
 * @param tm Time-stamp
 * @param frame Frame number
 * @param fin[] Input distribution functions; unused for Vlasov-Maxwell
 */
void vm_field_write(gkyl_vlasov_app *app, double tm, int frame, const struct gkyl_array *fin[]);

/**
 * Compute the field energy diagnostic: (epsilon0/2) int E_i^2 and (1/(2 mu0)) int B_i^2 of each
 * component.
 *
 * @param app Vlasov app object
 * @param tm Time at which diagnostic is computed
 * @param field Pointer to field
 * @param fin[] Input distribution functions; unused for Vlasov-Maxwell
 */
void vm_field_calc_energy(
  gkyl_vlasov_app *app, double tm, struct vm_field *field, const struct gkyl_array *fin[]
);

/**
 * Integrals int E_i^2 and int B_i^2 of the Maxwell field over the cells of this rank, as
 * vm_field_calc_energy computes them before the reduction across ranks and the factors
 * epsilon0/2 and 1/(2 mu0).
 *
 * @param app Vlasov app object
 * @param field Pointer to field
 * @param energy On output, the six integrals
 */
void vm_field_energy_local(gkyl_vlasov_app *app, struct vm_field *field, double energy[6]);

/**
 * The integrals of vm_field_energy_local of a given array shaped as the field (its quadratic
 * form; for the bilinear form of two arrays, take that of their sum and of their difference).
 *
 * @param app Vlasov app object
 * @param field Pointer to field (its scratch arrays are used)
 * @param em Array shaped as the field
 * @param energy On output, the six integrals
 */
void vm_field_energy_local_of(
  gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *em, double energy[6]
);

/**
 * Write out electromagnetic field energy.
 *
 * @param app Vlasov app object
 */
void vm_field_write_energy(gkyl_vlasov_app *app);

/**
 * Restart the Vlasov-Maxwell EM field from the named file: seed the fixed-
 * function BC buffers from the initial conditions, read the field, rescale it
 * to the evolved (Jacobian-weighted) representation, apply BCs, and recompute
 * the external EM field and applied current.
 *
 * @param app Vlasov app object
 * @param field Pointer to field
 * @param fname File to read
 * @return Restart status
 */
struct gkyl_app_restart_status vm_field_from_file(
  gkyl_vlasov_app *app, struct vm_field *field, const char *fname
);

/**
 * Release resources allocated by field
 *
 * @param app Vlasov app object
 * @param f Field object to release
 */
void vm_field_release(const gkyl_vlasov_app *app, struct vm_field *f);

/** vp_field API (Vlasov-Poisson): implemented in vp_field.c. */

/**
 * Create new field object.
 *
 * @param vm Input Vlasov data.
 * @param app Vlasov app object.
 * @return Newly created field.
 */
struct vm_field *vp_field_new(struct gkyl_vm *vm, struct gkyl_vlasov_app *app);

/**
 * Compute external electromagnetic fields.
 *
 * @param app Vlasov app object.
 * @param field Field object.
 * @param tm Time for use in external fields computation.
 */
void vp_field_calc_ext_em(gkyl_vlasov_app *app, struct vm_field *field, double tm);

/**
 * Compute external applied currents.
 *
 * @param app Vlasov app object.
 * @param field Field object.
 * @param tm Time for use in external applied currents computation.
 */
void vp_field_calc_app_current(gkyl_vlasov_app *app, struct vm_field *field, double tm);

/**
 * Compute external potentials.
 *
 * @param app Vlasov app object.
 * @param field Field object.
 * @param tm Time for use in external potentials computation.
 */
void vp_field_calc_ext_pot(gkyl_vlasov_app *app, struct vm_field *field, double tm);

/**
 * Vlasov-Poisson initial conditions: evaluate the external potentials and
 * fields at t0. The potential is solved from the species wherever it is needed
 * (each forward Euler step, the kick of the staggered operator split and the
 * field diagnostics); under the split the forces of the kick of the initial
 * state are formed here, and with PKPM species b of the external field.
 *
 * @param app Vlasov app object.
 * @param field Field object.
 * @param fin[] Input distribution functions; unused.
 * @param t0 Time at which to evaluate the externals.
 */
void vp_field_apply_ic(
  gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *fin[], double t0
);

/**
 * Restart for Vlasov-Poisson: no field file is read; evaluates the external
 * potentials and fields exactly as the initial conditions do, and with PKPM
 * species b of the external field (read before the species, whose boundary
 * conditions need it).
 *
 * @param app Vlasov app object.
 * @param field Field object.
 * @param fname Unused.
 * @return Restart status (always success; frame/time come from the species files).
 */
struct gkyl_app_restart_status vp_field_from_file(
  gkyl_vlasov_app *app, struct vm_field *field, const char *fname
);

/**
 * Solve for the potentials (electrostatic and/or gravitational) from the
 * species densities: accumulate each potential's source over all species (the
 * number density of the distribution of a kinetic species, the mass density over
 * the mass of a fluid aspect), then solve its Poisson equation. Called by the
 * field update (each forward Euler stage), by the kick of the staggered operator
 * split and by the field diagnostics.
 *
 * @param app Vlasov app object.
 * @param field Pointer to field.
 * @param fin[] Input distribution functions, indexed by species.
 * @param fluidin[] Input fluid states, indexed by species (NULL entries where a species has none).
 */
void vp_field_solve(
  gkyl_vlasov_app *app, struct vm_field *field, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[]
);

/**
 * Start the capture of the held backgrounds (gkyl_vlasov_app_apply_ic): until
 * vp_field_background_end every solve returns zero potentials, so that the right-hand sides the
 * hold is derived from carry no force of the potentials for any type of species (as the capture
 * zeroes the evolved Maxwell field), and the forces of the kick are formed again without them.
 *
 * @param app Vlasov app object.
 * @param field Pointer to field.
 */
void vp_field_background_begin(gkyl_vlasov_app *app, struct vm_field *field);

/**
 * End the capture of the held backgrounds, with the held species on their backgrounds: store
 * the source of each potential from the held species alone (their charge and mass density),
 * which every later solve subtracts, and solve the Poisson equations again from then on. The
 * potentials are then those of the departure of the species from their held backgrounds, for
 * kinetic, fluid and PKPM species alike; species without a background enter in full.
 *
 * @param app Vlasov app object.
 * @param field Pointer to field.
 */
void vp_field_background_end(gkyl_vlasov_app *app, struct vm_field *field);

/**
 * Switch the field to the staggered operator split (see vlasov_update_op_split), in which the
 * fluid aspects take the forces of the potentials in the kick (the source step) and none in the
 * transport step: allocate the forces of the kick, and solve for the potentials in the stages of
 * the transport step only when a kinetic species needs them there. Called at construction, once
 * the app knows a fluid aspect couples to the potentials.
 *
 * @param app Vlasov app object.
 * @param field Pointer to field.
 */
void vp_field_set_source_split(gkyl_vlasov_app *app, struct vm_field *field);

/**
 * The forces of the kick of the staggered operator split, from the present state of all
 * species: solve for the potentials, then form em_pot (E = -grad(phi + phi_ext)), accel_grav
 * (-grad(phi_g)) and, with PKPM species, the total field tot_em = [E + E_ext, B_ext] that the
 * transport step reads.
 *
 * @param app Vlasov app object.
 * @param field Pointer to field (after vp_field_set_source_split).
 */
void vp_field_calc_kick(gkyl_vlasov_app *app, struct vm_field *field);

/**
 * The field quantities of PKPM species for the output: the total field with the E of the present
 * state (b and its gradient are those of the static external field). Assigned to the field's
 * calc_diag_vars_func.
 *
 * @param app Vlasov app object.
 * @param field Pointer to field.
 */
void vp_field_calc_diag_vars(gkyl_vlasov_app *app, struct vm_field *field);

/**
 * Update the field at the current time: solve for the potentials from the
 * species densities. Assigned to the field's update_func; the elliptic solves
 * impose no CFL constraint, so it returns DBL_MAX.
 *
 * @param app Vlasov app object.
 * @param stage SSP-RK3 stage (1, 2 or 3) of the update; unused for Poisson.
 * @param tcurr Current time.
 * @param fin[] Input distribution function (num_species size).
 * @param fluidin[] Input fluid states (num_species size).
 * @param emin Unused (no EM RK state for Vlasov-Poisson).
 * @param emout Unused (no EM RK state for Vlasov-Poisson).
 * @return DBL_MAX (no stability constraint from the elliptic solve).
 */
double vp_field_update(
  gkyl_vlasov_app *app, int stage, double tcurr, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
);

/**
 * Complete the field update. No-op for Vlasov-Poisson (the potential is solved
 * from the distribution wherever it is needed, not carried in the RK state).
 */
void vp_field_complete_update(
  gkyl_vlasov_app *app, double dt, const struct gkyl_array *fin[],
  const struct gkyl_array *fluidin[], const struct gkyl_array *emin, struct gkyl_array *emout
);

/**
 * Combine RK stages of the field state. No-op for Vlasov-Poisson.
 */
void vp_field_combine(
  gkyl_vlasov_app *app, struct vm_field *field, struct gkyl_array *out, double c1,
  const struct gkyl_array *arr1, double c2, const struct gkyl_array *arr2
);

/**
 * Copy the field state. No-op for Vlasov-Poisson.
 */
void vp_field_copy_range(
  gkyl_vlasov_app *app, struct vm_field *field, struct gkyl_array *out, const struct gkyl_array *inp
);

/**
 * Apply BCs to field. No-op for Vlasov-Poisson (the potential has no EM BCs).
 */
void vp_field_apply_bc(gkyl_vlasov_app *app, const struct vm_field *field, struct gkyl_array *em);

/**
 * Limit slopes of EM variables. No-op for Vlasov-Poisson.
 */
void vp_field_limiter(gkyl_vlasov_app *app, struct vm_field *field, struct gkyl_array *em);

/**
 * Write out the potentials (solved here from fin[] so they are at time tm; the
 * electrostatic potential as <app>-field_<frame>.gkyl, the gravitational one as
 * <app>-field_grav_<frame>.gkyl) and the external fields/potentials.
 *
 * @param app Vlasov app object
 * @param tm Time-stamp
 * @param frame Frame number
 * @param fin[] Input distribution functions, indexed by species
 */
void vp_field_write(gkyl_vlasov_app *app, double tm, int frame, const struct gkyl_array *fin[]);

/**
 * Compute the field energy diagnostic of each potential (the potentials are
 * solved here from fin[] so they are at time tm): (epsilon0/2) int (|grad phi|^2 + mu_sq phi^2)
 * for the electrostatic potential (mu_sq = 0 unless screened) and
 * -int |grad phi_g|^2 / (2 alpha_g) for the gravitational one.
 *
 * @param app Vlasov app object
 * @param tm Time at which diagnostic is computed
 * @param field Pointer to field
 * @param fin[] Input distribution functions, indexed by species
 */
void vp_field_calc_energy(
  gkyl_vlasov_app *app, double tm, struct vm_field *field, const struct gkyl_array *fin[]
);

/**
 * Write out the field energy diagnostic of each potential
 * (<app>-field-energy.gkyl and <app>-field-grav-energy.gkyl).
 *
 * @param app Vlasov app object
 */
void vp_field_write_energy(gkyl_vlasov_app *app);

/**
 * Release resources allocated by field.
 *
 * @param app Vlasov app object.
 * @param f Field object to release.
 */
void vp_field_release(const gkyl_vlasov_app *app, struct vm_field *f);
