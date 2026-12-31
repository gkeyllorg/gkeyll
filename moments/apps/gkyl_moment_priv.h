// Private header for use in moment app: do not include in user-facing
// header files!
#pragma once

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <string.h>

#include <stc/cstr.h>

#include <gkyl_alloc.h>
#include <gkyl_app_priv.h>
#include <gkyl_app_topology.h>
#include <gkyl_array.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_reduce.h>
#include <gkyl_array_rio.h>
#include <gkyl_comm.h>
#include <gkyl_comm_io.h>
#include <gkyl_dflt.h>
#include <gkyl_dynvec.h>
#include <gkyl_elem_type.h>
#include <gkyl_eval_on_nodes.h>
#include <gkyl_fv_proj.h>
#include <gkyl_kep_scheme.h>
#include <gkyl_moment.h>
#include <gkyl_moment_braginskii.h>
#include <gkyl_moment_em_coupling.h>
#include <gkyl_mp_scheme.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_ten_moment_grad_closure.h>
#include <gkyl_ten_moment_nn_closure.h>
#include <gkyl_util.h>
#include <gkyl_vacuum_einstein_der_damp.h>
#include <gkyl_wave_geom.h>
#include <gkyl_wave_prop.h>
#include <gkyl_wv_apply_bc.h>
#include <gkyl_wv_euler.h>
#include <gkyl_gr_euler_source.h>
#include <gkyl_bulk_convect_field.h>
#include <gkyl_gr_fluid_em_source.h>
#include <gkyl_gr_mhd_source.h>
#include <gkyl_wv_embed_geo.h>
#include <gkyl_wv_eqn_src.h>
#include <gkyl_wv_iso_euler.h>
#include <gkyl_wv_maxwell.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_ten_moment.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_gr_stationary_cons.h>

// number of components that various applied functions should return
enum {
  GKYL_MOM_APP_NUM_APPLIED_CURRENT = 3,
  GKYL_MOM_APP_NUM_EXT_EM = 6,
  GKYL_MOM_APP_NUM_APPLIED_ACCELERATION = 3,
  GKYL_MOM_APP_NUM_NT_SOURCE = 2
};

// Species data
// A user function of the physical coordinates, as the projections of the app evaluate it: at the
// physical coordinates the mapping mapc2p gives for the computational ones of the grid. Without a
// mapping eval is the function itself.
struct moment_phys_func {
  evalf_t eval; // Function the projection calls, with the computational coordinates.
  void *eval_ctx; // Its context.
  evalf_t func; // User function of the physical coordinates.
  void *ctx; // Its context.
  evalf_t mapc2p; // Mapping of the app.
  void *c2p_ctx; // Its context.
};

struct moment_species {
  int ndim;
  char name[128]; // species name
  double charge, mass;
  // Stationary state of the initial condition (0 unless the species takes one).
  struct gkyl_gr_stationary_cons *stationary;

  bool is_static; // is the fluid static?

  // Does this fluid require source terms?
  // Set to true if any term which requires source terms is detected
  // including app->has_field (because the fluids couple to EM fields via sources)
  // and various moment_species inputs such as has_volume_sources,
  // has_reactivity, has_app_accel, etc.
  bool update_sources;

  double k0; // Closure parameter (default is 0.0, used by 10 moment).
  bool has_grad_closure; // Has gradient-based closure (only for 10 moment).
  bool has_nn_closure; // Has neural network-based closure (only for 10 moment).
  struct gkyl_kann_net *ann; // Neural network architecture.
  int poly_order; // Polynomial order of learned DG coefficients.
  enum gkyl_braginskii_type type_brag; // which Braginskii equations

  bool has_volume_sources; // Run with volume-based geometrical sources.
  double volume_gas_gamma; // Adiabatic index for volume-based geometrical sources.
  double volume_U0; // Initial comoving plasma velocity for volume-based geometrical sources.
  double
    volume_R0; // Initial radial distance from expansion/contraction center for volume-based geometrical sources.

  bool has_reactivity; // Run with reactive sources.
  double reactivity_gas_gamma; // Adiabatic index for reactive sources.
  double reactivity_specific_heat_capacity; // Specific heat capacity for reactive sources.
  double reactivity_energy_of_formation; // Energy of formation for reactive sources.
  double reactivity_ignition_temperature; // Ignition temperature for reactive sources.
  double reactivity_reaction_rate; // Reaction rate for reactive sources.

  bool has_einstein_medium; // Run with coupled fluid-Einstein sources in plane-symmetric spacetimes.
  double
    medium_gas_gamma; // Adiabatic index for coupled fluid-Einstein sources in plane-symmetric spacetimes.
  double
    medium_kappa; // Stress-energy prefactor for coupled fluid-Einstein sources in plane-symmetric spacetimes.

  bool has_gr_twofluid; // Run with general relativistic two-fluid source terms.
  double gr_twofluid_mass_elc; // Electron mass for general relativistic two-fluid equations.
  double gr_twofluid_mass_ion; // Ion mass for general relativistic two-fluid equations.
  double gr_twofluid_charge_elc; // Electron charge for general relativistic two-fluid equations.
  double gr_twofluid_charge_ion; // Ion charge for general relativistic two-fluid equations.
  double
    gr_twofluid_gas_gamma_elc; // Adiabatic index for electrons in general relativistic two-fluid equations.
  double
    gr_twofluid_gas_gamma_ion; // Adiabatic index for ions in general relativistic two-fluid equations.
  double
    gr_twofluid_e_fact; // Electric field divergence error propagation speed for general relativistic two-fluid equations.

  void *ctx; // context for initial condition init function
  // pointer to initialization function
  void (*init)(double t, const double *xn, double *fout, void *ctx);
  // The initial condition, the applied acceleration and the density and temperature sources as
  // the projections evaluate them.
  struct moment_phys_func init_func, app_accel_func, nT_source_func;

  bool has_app_accel; // flag to indicate there is applied acceleration
  bool app_accel_evolve; // flag to indicate applied acceleration is time-dependent
  struct gkyl_array *app_accel; // applied acceleration
  gkyl_fv_proj *app_accel_proj; // projector for acceleration

  struct gkyl_array *nT_source; // array for num density and temperature sources
  // projection func for num density and temperature sources
  gkyl_fv_proj *proj_nT_source;
  bool nT_source_set_only_once; // set by user
  bool nT_source_is_set; // to be set at run time

  struct gkyl_array *bc_buffer; // buffer for periodic BCs

  struct gkyl_array *embed_mask;
  // Geometric source of a general relativistic Euler species on the spacetime of the app (0 if none).
  struct gkyl_gr_euler_source *gr_euler_source;
  // Geometric source of a general relativistic MHD species on the spacetime of the app (0 if none).
  struct gkyl_gr_mhd_source *gr_mhd_source;
  // Adaptive speed of the GLM correction of an MHD species: the largest MHD speed of the last step,
  // the c_h of the next step (0 before the first step).
  double glm_ch_next;
  // State held in the ghost cells of edges with a fixed boundary condition (0 if none).
  struct gkyl_array *fixed_bc_state;

  enum gkyl_eqn_type eqn_type; // type ID of equation
  int num_equations; // number of equations in species
  struct gkyl_wv_eqn *equation; // equation object

  enum gkyl_moment_scheme scheme_type; // scheme to update equations

  //
  // solvers and data to update fluid equations
  union {
    struct {
      gkyl_wave_prop *slvr[3]; // wave-prop solver in each direction
      struct gkyl_array *fdup, *f[4]; // arrays for updates
    };
    struct {
      union {
        gkyl_mp_scheme *mp_slvr; // monotonicity-preserving scheme
        gkyl_kep_scheme *kep_slvr; // KEP scheme
      };
      struct gkyl_array *f0, *f1, *fnew; // arrays for updates
      struct gkyl_array *cflrate; // CFL rate in each cell
      struct gkyl_array *alpha; // for shock detector
    };
  };
  struct gkyl_array *fcurr; // points to current solution (depends on scheme)

  // boundary condition type
  enum gkyl_species_bc_type lower_bct[3], upper_bct[3];
  // boundary condition solvers on lower/upper edges in each direction
  gkyl_wv_apply_bc *lower_bc[3], *upper_bc[3];

  gkyl_dynvec integ_q; // integrated conserved quantities
  bool is_first_q_write_call; // flag for dynvec written first time
};

// Field data
struct moment_field {
  int ndim;
  double epsilon0, mu0;
  bool is_static; // is the field static?

  void *ctx; // context for initial condition init function
  // pointer to initialization function
  void (*init)(double t, const double *xn, double *fout, void *ctx);
  // The initial condition, the external field and the applied current as the projections evaluate
  // them.
  struct moment_phys_func init_func, ext_em_func, app_current_func;

  struct gkyl_wv_eqn *maxwell; // pointer to Maxwell eqn obj

  bool has_ext_em; // flag to indicate there is external electromagnetic field
  bool ext_em_evolve; // flag to indicate external electromagnetic field is time dependent
  struct gkyl_array *ext_em; // external electromagnetic field
  gkyl_fv_proj *ext_em_proj; // projector for external electromagnetic field
  double t_ramp_E; // linear ramp for turning on external E field

  bool has_app_current; // flag to indicate there is an applied current
  bool app_current_evolve; // flag to indicate applied current is time dependent
  struct gkyl_array *app_current; // applied current
  gkyl_fv_proj *app_current_proj; // projector for applied current
  double t_ramp_curr; // linear ramp for turning on applied currents

  bool
    use_explicit_em_coupling; // flag to indicate if em coupling should be explicit, defaults implicit
  struct gkyl_array
    *app_current1; // additional array for applied currents (for use_explicit_em_coupling stages)
  struct gkyl_array
    *app_current2; // additional array for applied currents (for use_explicit_em_coupling stages)

  bool has_volume_sources; // Run with volume-based geometrical sources.
  double volume_gas_gamma; // Adiabatic index for volume-based geometrical sources.
  double volume_U0; // Initial comoving plasma velocity for volume-based geometrical sources.
  double
    volume_R0; // Initial radial distance from expansion/contraction center for volume-based geometrical sources.

  struct gkyl_array *bc_buffer; // buffer for periodic BCs

  struct gkyl_array *embed_mask;

  // scheme to update equations solvers and data to update fluid
  // equations
  enum gkyl_moment_scheme scheme_type;
  union {
    struct {
      gkyl_wave_prop *slvr[3]; // wave-prop solver in each direction
      struct gkyl_array *fdup, *f[4]; // arrays for updates
    };
    struct {
      gkyl_mp_scheme *mp_slvr; // monotonicity-preserving scheme
      struct gkyl_array *f0, *f1, *fnew; // arrays for updates
      struct gkyl_array *cflrate; // CFL rate in each cell
    };
  };
  struct gkyl_array *fcurr; // points to current solution (depends on scheme)

  // boundary condition type
  enum gkyl_field_bc_type lower_bct[3], upper_bct[3];
  // boundary conditions on lower/upper edges in each direction
  gkyl_wv_apply_bc *lower_bc[3], *upper_bc[3];

  gkyl_dynvec integ_energy; // integrated energy components
  bool is_first_energy_write_call; // flag for dynvec written first time
};

// Initial data of an evolved spacetime from a spacetime object (GKYL_PROJ_GR_SPACETIME).
struct moment_spacetime_init_ctx {
  const struct gkyl_gr_spacetime *metric; // Spacetime of the initial data.
  int ndim; // Number of coordinates of the grid (the others are 0).
  int num_equations; // Number of components of the state (those the data function leaves are 0).
  double lower[3], dx[3]; // Lower edge and cell size of the grid in each coordinate.
  // Mapping of the grid, from its coordinates to those of the spacetime (0 without one), and its
  // context.
  evalf_t mapc2p;
  void *c2p_ctx;
  // State of the equation object of the evolved spacetime at a point of the spacetime, whether or
  // not the point is excised.
  void (*data_func)(
    const struct gkyl_gr_spacetime *spacetime, double t, const double xp[3], double *q
  );
};

// Spacetime of the app: a fixed metric (or flat space), held as it is given, or the state of an
// equation object of the Einstein equations, evolved by the wave-propagation scheme with the
// source of the equation object.
struct moment_spacetime {
  int ndim;
  bool evolve; // is the spacetime evolved?

  // Fixed spacetime (0: flat space, or an evolved spacetime), on which the species take their
  // geometric sources, and whether the cells in its excision region are excised.
  struct gkyl_gr_spacetime *metric;
  bool use_excision;

  // The rest is that of an evolved spacetime.
  struct gkyl_wv_eqn *equation; // equation object of the Einstein equations
  int num_equations; // number of components of the state

  void *ctx; // context of the initial condition
  // initial condition
  void (*init)(double t, const double *xn, double *fout, void *ctx);
  struct moment_phys_func init_func; // the initial condition as the projection evaluates it
  // context of the initial data from a spacetime object (GKYL_PROJ_GR_SPACETIME)
  struct moment_spacetime_init_ctx init_ctx;

  gkyl_wv_eqn_src *src; // source of the equation object
  // damping of the constraint of the derivatives of the metric (0 for none), and its update of the
  // state over a time dt, giving a state at the time tout (it does nothing without the damping, and
  // for a fixed spacetime)
  gkyl_vacuum_einstein_der_damp *der_damp;
  void (*der_damp_update)(
    gkyl_moment_app *app, const struct moment_spacetime *st, double tout, double dt
  );

  struct gkyl_array *bc_buffer; // buffer for periodic BCs

  gkyl_wave_prop *slvr[3]; // wave-prop solver in each direction
  struct gkyl_array *fdup, *f[4]; // arrays for updates
  struct gkyl_array *fcurr; // points to current solution

  // boundary condition type
  enum gkyl_species_bc_type lower_bct[3], upper_bct[3];
  // boundary conditions on lower/upper edges in each direction
  gkyl_wv_apply_bc *lower_bc[3], *upper_bc[3];
  // state held in the ghost cells of the edges with a fixed boundary condition (0 if none)
  struct gkyl_array *fixed_bc_state;
  // Mapping of the grid, from its coordinates to those of the spacetime (the identity without
  // one), and its context: for the radiative edges.
  evalf_t bc_mapc2p;
  void *bc_c2p_ctx;

  gkyl_dynvec integ_q; // integrated diagnostics of the equation object
  bool is_first_q_write_call; // flag for dynvec written first time
};

// Convection of an electric field with the bulk flow of its fluids.
struct moment_convect {
  struct gkyl_bulk_convect_field *slvr; // updater (0 for none)
  struct gkyl_array *vel; // velocity of the flow
  // charge density of the initial condition that is not that of the fluids: a background at rest
  struct gkyl_array *background;
};

// Source data
struct moment_coupling {
  // grid for braginskii variables (braginskii variables located at cell nodes)
  struct gkyl_rect_grid non_ideal_grid;
  // local, local-ext ranges for braginskii variables (loop over nodes)
  struct gkyl_range non_ideal_local, non_ideal_local_ext;

  // Gradient-based closure solver (if present).
  struct gkyl_ten_moment_grad_closure *grad_closure_slvr[GKYL_MAX_SPECIES];
  // Neural network-based closure solver (if present).
  struct gkyl_ten_moment_nn_closure *nn_closure_slvr[GKYL_MAX_SPECIES];
  // Braginskii solver (if present).
  struct gkyl_moment_braginskii *brag_slvr;

  // array for stable time-step from non-ideal terms
  struct gkyl_array *non_ideal_cflrate[GKYL_MAX_SPECIES];
  // array for non-ideal variables
  // Braginskii variables, viscous stress tensor and heat-flux vector for Euler/Isothermal Euler
  // heat-flux tensor for ten-moment
  struct gkyl_array *non_ideal_vars[GKYL_MAX_SPECIES];
  // array for storing RHS of each species from non-ideal term updates
  // Braginskii tranport for Euler/Isothermal Euler
  // Gradient-based closure for ten-moment
  struct gkyl_array *pr_rhs[GKYL_MAX_SPECIES];
  // array for storing RHS of number density and temperature source terms
  struct gkyl_array *nT_sources[GKYL_MAX_SPECIES];

  gkyl_moment_em_coupling *slvr; // source solver function
  // Collisions between the fluids: the share of the force of the sweeps that the friction in the
  // source solve has to balance. Each sweep takes the share of its force off the fluids after it
  // (gkyl_moment_em_coupling_take_share), and each solve gives back the share of the force of the
  // last sweep with its own projector at the step of the split, over half that step, with the
  // balance of what the sweeps took and the solves gave, so that a force is given back at the rate
  // the sweeps of the same step take it for any sequence of steps, and the impulses match but for
  // the balance (gkyl_moment_em_coupling_implicit_advance):
  //  - With the sources in the middle the solve of a step gives back the balance, the impulse of
  //    the sweep before it (with the change of the share over the step before), and the share of
  //    that sweep over half the step, the share of the sweep after it, which takes it back.
  //  - With the sources outside the solve after the sweeps of a step gives back their share over
  //    half the step, the solve that starts the next step the share of the same force at the next
  //    step over its half and the balance (the change of the share over the step).
  //  The first step of a run with the sources outside, which has no sweeps before it, takes the
  //  force of a trial step.
  // coll_share holds the balance and the force per unit volume of each species, [balance (3), force
  // (3)], coll_share_dup and has_coll_share_dup those at the start of the step, for a step taken
  // again.
  struct gkyl_array *coll_share[GKYL_MAX_SPECIES];
  struct gkyl_array *coll_share_dup[GKYL_MAX_SPECIES];
  struct gkyl_array
    *coll_mom[GKYL_MAX_SPECIES]; // density and momentum of each species before the sweeps
  bool has_coll_share, has_coll_share_dup; // has a sweep taken a share since the start of the run?
  struct moment_convect convect; // convection of the field, with a charged relativistic species
};

struct mhd_src {
  gkyl_wv_eqn_src *slvr; // source solver function
};

// One directional sweep of the hyperbolic update of a step.
struct moment_sweep {
  int dir; // direction
  int in, out; // stage arrays f[in] and f[out] of its input and its output
  double bc_time_frac; // time of the boundary conditions of its output, as a fraction of the step
};

// Moment app object: used as opaque pointer in user code
struct gkyl_moment_app {
  char name[128]; // name of app
  int ndim; // space dimensions
  double tcurr; // current time
  double dt_suggested; // step suggested by the last update (0: none since the initial condition)
  double cfl; // CFL number

  enum gkyl_moment_scheme scheme_type; // scheme to use
  enum gkyl_wave_split_type split_type; // edge splitting to use
  enum gkyl_moment_source_split source_split; // place of the sources in a step
  //
  enum gkyl_mp_recon mp_recon; // reconstruction scheme to use
  // should shock-hybrid scheme be used when using KEP?
  bool use_hybrid_flux_kep;

  bool has_braginskii; // has Braginskii transport
  double coll_fac; // multiplicative collisionality factor for Braginskii

  int num_periodic_dir; // number of periodic directions
  int periodic_dirs[3]; // list of periodic directions
  struct gkyl_topology_dir topology[3]; // Kind of each edge of the grid.
  int nghost[3]; // number of ghost-cells in each direction

  int is_dir_skipped[3]; // flags to tell if update in direction are skipped

  // Sweeps of the wave-propagation update of a step, in order: two in each of the directions
  // updated, forwards and then backwards, or a single one if there is only one direction and the
  // sources are not in the middle (see moment_update_one_step). The first takes f[0]. The last gives
  // the new solution, in f[1] if it is the only one and in f[0] otherwise.
  int num_sweeps;
  struct moment_sweep sweeps[2 * GKYL_MAX_CDIM];
  double sweep_dt_frac; // time step of a sweep, as a fraction of the step

  struct gkyl_rect_grid grid; // grid
  struct gkyl_range local, local_ext; // local, local-ext ranges
  struct gkyl_range global, global_ext; // global, global-ext ranges

  struct gkyl_rect_decomp *decomp; // decomposition object
  struct gkyl_comm *comm; // communicator object

  bool has_mapc2p; // flag to indicate if we have mapc2p
  // Whether the geometry of the faces varies across the cells: a map, or a fixed spacetime.
  bool is_geom_varying;
  void *c2p_ctx; // context for mapc2p function
  // pointer to mapc2p function
  void (*mapc2p)(double t, const double *xc, double *xp, void *ctx);

  struct gkyl_wave_geom *geom; // geometry needed for species and field solvers

  struct app_skin_ghost_ranges skin_ghost; // conf-space skin/ghost

  int has_field; // flag to indicate if we have a field
  struct moment_field field; // field data

  // species data
  int num_species;
  struct moment_species *species; // species data

  struct moment_spacetime spacetime; // spacetime data

  // work arrays for use in the KEP and MP scheme: these are stored
  // here so they can be reused
  struct {
    struct gkyl_array *ql, *qr; // expansions on left/right edge of cell
    struct gkyl_array *amdq, *apdq; // minus/plus fluctuations
  };

  int update_sources; // flag to indicate if sources are to be updated
  struct moment_coupling sources; // sources

  int update_mhd_source;
  struct mhd_src mhd_source;

  // Coupling of the charged general relativistic Euler species with the field of the general
  // relativistic Maxwell species (0 without one), and the indices of these species.
  struct gkyl_gr_fluid_em_source *gr_fluid_em_source;
  int num_gr_fluids, gr_fluid_idx[GKYL_MAX_SPECIES], gr_em_idx;
  struct moment_convect gr_convect; // convection of that field with these fluids
  bool has_background; // is the background charge of the convections set?

  struct gkyl_moment_stat stat; // statistics

  // pointer to function that takes a single-step of simulation
  struct gkyl_update_status (*update_func)(gkyl_moment_app *app, double dt0);

  bool has_collision; // has collisions
  // scaling factors for collision frequencies so that nu_sr=nu_base_sr*rho_r and
  // nu_rs=nu_base_rs*rho_s, with nu_base_sr=nu_base_rs
  double nu_base[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
};

// Layout of the files of the share of the sweeps with collisions (moment_output_meta.coll_share):
// 3, the balance of the share and the force of the last sweep of each species, [balance (3), force
// (3)].
#define MOMENT_COLL_SHARE_LAYOUT 3

// Meta-data for IO
struct moment_output_meta {
  int frame; // frame number
  double stime; // output time
  // file of the share of the sweeps with collisions (0 for other files, written when positive): 1
  // for a run that has none yet (the next step starts it), MOMENT_COLL_SHARE_LAYOUT for the balance
  // and the force of the share that the next steps give back (2: the impulse of an earlier layout)
  int coll_share;
  // Step the last update suggested, and the speed of the GLM correction of the next step of an MHD
  // species with the adaptive speed, so a restart continues as the uninterrupted run. Each is
  // written when nonzero.
  double dt_suggested, glm_ch;
};

/** Some common functions to species and fields */

// functions for use in integrated quantities calculation
static inline void
integ_unit(int nc, const double *qin, double *integ_out)
{
  for (int i = 0; i < nc; ++i) {
    integ_out[i] = qin[i];
  }
}
static inline void
integ_sq(int nc, const double *qin, double *integ_out)
{
  for (int i = 0; i < nc; ++i) {
    integ_out[i] = qin[i] * qin[i];
  }
}

// function for copy BC
static inline void
bc_copy(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, double t, int nc,
  const double *skin, double *GKYL_RESTRICT ghost, void *ctx
)
{
  for (int c = 0; c < nc; ++c) {
    ghost[c] = skin[c];
  }
}

// function for skip BCs
static inline void
bc_skip(
  const struct gkyl_wv_eqn *eqn, const struct gkyl_wave_cell_geom *geom, int dir, double t, int nc,
  const double *skin, double *GKYL_RESTRICT ghost, void *ctx
)
{
}

// Compute integrated quantities specified by i_func
void calc_integ_quant(
  const struct gkyl_wv_eqn *eqn, double vol, const struct gkyl_array *q,
  const struct gkyl_wave_geom *geom, struct gkyl_range update_rng, double *integ_q
);

// Check array "q" for nans on this rank
bool check_for_nans(const struct gkyl_array *q, struct gkyl_range update_rng);

// Apply periodic BCs to corner cells of "f" (ONLY WORKS IN 2D)
void moment_apply_periodic_corner_sync_2d(const gkyl_moment_app *app, struct gkyl_array *f);

// Apply wedge-periodic BCs to array "f"
void moment_apply_wedge_bc(
  const gkyl_moment_app *app, double tcurr, const struct gkyl_range *update_rng,
  struct gkyl_array *bc_buffer, int dir, const struct gkyl_wv_apply_bc *lo,
  const struct gkyl_wv_apply_bc *up, struct gkyl_array *f
);

/**
 * Return ghost cell layout for grid.
 *
 * @param app App object.
 * @param nghost On output, ghost-cells used for grid.
 *
 */
void gkyl_moment_app_nghost(gkyl_moment_app *app, int nghost[3]);

/** moment_species API */

// Initialize the moment species object
/**
 * Set a user function of the physical coordinates up for the projections of the app
 * (struct moment_phys_func).
 *
 * @param app Moment app.
 * @param func User function of the physical coordinates.
 * @param ctx Context of the user function.
 * @param phys_func On output, the function as the projections evaluate it. Its address is the
 *   context of the projection: it must stay where it is while a projection uses it.
 */
void moment_phys_func_init(
  const struct gkyl_moment_app *app, evalf_t func, void *ctx, struct moment_phys_func *phys_func
);

/**
 * Mask of an embedded geometry: the projection of its mask function, a function of the physical
 * coordinates, on the cells of the local range.
 *
 * @param app Moment app.
 * @param embed_geo Embedded geometry.
 * @param mask On output, the mask.
 */
void moment_embed_mask(
  const struct gkyl_moment_app *app, const struct gkyl_wv_embed_geo *embed_geo,
  struct gkyl_array *mask
);

void moment_species_init(
  const struct gkyl_moment *mom, const struct gkyl_moment_species *mom_sp,
  struct gkyl_moment_app *app, struct moment_species *sp
);

/**
 * Boundary condition of the surface of the masked (excised) cells for an equation object.
 *
 * @param eqn Equation object.
 * @return That of a general relativistic equation object; a copy for the others.
 */
enum gkyl_wv_excision_bc moment_species_excision_bc(const struct gkyl_wv_eqn *eqn);

// Apply BCs to species data "f"
void moment_species_apply_bc(
  gkyl_moment_app *app, double tcurr, const struct moment_species *sp, struct gkyl_array *f
);

// Largest speed of the equation of a species over the local cells, reduced over the ranks
double moment_species_max_speed(
  const gkyl_moment_app *app, const struct moment_species *sp, const struct gkyl_array *f
);

// Maximum stable time-step from species
double moment_species_max_dt(const gkyl_moment_app *app, const struct moment_species *sp);

// Update by the sweeps (app->sweeps) of a part of a step dt that starts at tcurr, with the solvers
// slvr of each direction, for a species, the field or the spacetime (the one of species, field and
// spacetime that is not 0). The solution is in f[0] before and after a step, and between its halves
// in the output of the last sweep of the first one. The status gives the time step suggested for a
// step, and the largest speed.
struct gkyl_wave_prop_status moment_wave_prop_sweeps(
  gkyl_moment_app *app, enum gkyl_moment_step_part part, double tcurr, double dt,
  gkyl_wave_prop *const slvr[], const struct gkyl_array *mask, struct gkyl_array *const f[],
  const struct moment_species *species, const struct moment_field *field,
  const struct moment_spacetime *spacetime
);

// Set the adaptive speed of the GLM correction of an MHD species for the step about to start
// (nothing for other species): the largest MHD speed of the last step, or before the first step
// a bound of the speeds of the state (in GR the speed of light). Every part of the step (the two
// halves of the sources and the hyperbolic update) then takes the same c_h.
void moment_species_glm_ch_start(const gkyl_moment_app *app, struct moment_species *sp);

// Hyperbolic update of the solution of a species over a part of a step dt that starts at tcurr;
// fcurr points to the result
struct gkyl_update_status moment_species_update(
  gkyl_moment_app *app, enum gkyl_moment_step_part part, struct moment_species *sp, double tcurr,
  double dt
);

// Compute RHS of moment equations
double moment_species_rhs(
  gkyl_moment_app *app, struct moment_species *species, const struct gkyl_array *fin,
  struct gkyl_array *rhs
);

// Free memory allocated by species
void moment_species_release(const struct moment_species *sp);

/** moment_field API */

// Initialize EM field
void moment_field_init(
  const struct gkyl_moment *mom, const struct gkyl_moment_field *mom_fld,
  struct gkyl_moment_app *app, struct moment_field *fld
);

// Apply BCs to EM field
void moment_field_apply_bc(
  gkyl_moment_app *app, double tcurr, const struct moment_field *field, struct gkyl_array *f
);

// Maximum stable time-step due to EM fields
double moment_field_max_dt(const gkyl_moment_app *app, const struct moment_field *fld);

// Hyperbolic update of the EM field over a part of a step dt that starts at tcurr; fcurr points to
// the result
struct gkyl_update_status moment_field_update(
  gkyl_moment_app *app, enum gkyl_moment_step_part part, struct moment_field *fld, double tcurr,
  double dt
);

// Compute RHS of EM equations
double moment_field_rhs(
  gkyl_moment_app *app, struct moment_field *fld, const struct gkyl_array *fin,
  struct gkyl_array *rhs
);

// Release the EM field object
void moment_field_release(const struct moment_field *fld);

/** moment_spacetime API */

// Equation object of an evolved spacetime, from its input (excision threshold, slicing, evolution
// system, conformal or not, Riemann solver)
struct gkyl_wv_eqn *moment_spacetime_equation_new(const struct gkyl_moment_spacetime *mom_st);

// Initialize the spacetime of the app (that of a flat space if the input gives none)
void moment_spacetime_init(
  const struct gkyl_moment *mom, const struct gkyl_moment_spacetime *mom_st,
  struct gkyl_moment_app *app, struct moment_spacetime *st
);

// Apply BCs to the state of an evolved spacetime
void moment_spacetime_apply_bc(
  gkyl_moment_app *app, double tcurr, const struct moment_spacetime *st, struct gkyl_array *f
);

// Maximum stable time-step of an evolved spacetime (DBL_MAX for a fixed one)
double moment_spacetime_max_dt(const gkyl_moment_app *app, const struct moment_spacetime *st);

// Hyperbolic update of an evolved spacetime over a part of a step dt that starts at tcurr; fcurr
// points to the result
struct gkyl_update_status moment_spacetime_update(
  gkyl_moment_app *app, enum gkyl_moment_step_part part, struct moment_spacetime *st, double tcurr,
  double dt
);

// Update of an evolved spacetime by the source of its equation object over a time dt, giving a
// state at the time tout; false if the evolved state of a cell is invalid (the step is retried)
bool moment_spacetime_source_update(
  gkyl_moment_app *app, struct moment_spacetime *st, double tout, double dt
);

// Release the spacetime object
void moment_spacetime_release(const struct moment_spacetime *st);

/** moment_coupling API */

// initialize source solver: this should be called after all species
// and fields are initialized
void moment_coupling_init(const struct gkyl_moment_app *app, struct moment_coupling *src);

/** moment_convect API */

// Initialize the convection of a field with the mask given (may be 0)
void moment_convect_init(
  const struct gkyl_moment_app *app, const struct gkyl_array *mask, struct moment_convect *cv
);

// Set the background charge of the convections of the app from its current state, which has to be the
// initial condition
void moment_convect_set_background(gkyl_moment_app *app);

// Extend the velocity of the flow to the ghost cells: its value in the nearest cell of the domain, or
// that of the neighbour across a periodic edge
void moment_convect_extend_velocity(const gkyl_moment_app *app, struct moment_convect *cv);

// Convect the field f, of a species (species, with field 0) or of the app (field, with species 0),
// over a time dt, with the boundary conditions of the time tout. The directions are taken in the
// opposite order if is_reversed.
void moment_convect_update(
  gkyl_moment_app *app, const struct moment_convect *cv, bool is_reversed, double tout, double dt,
  struct gkyl_array *f, const struct moment_species *species, const struct moment_field *field
);

// Release the convection of a field
void moment_convect_release(const struct moment_convect *cv);

// Collisions between the fluids (nothing without): before the sweeps of a part of a step dt, keep
// the densities and momenta of the species, and after them, take the share of their force off the
// fluids (gkyl_moment_em_coupling_take_share)
void moment_coll_share_start(const gkyl_moment_app *app, struct moment_coupling *src);
// (a trial step, is_trial, leaves the fluids as they are and starts the share of a run; otherwise
// the boundary conditions of the species are applied again at the end of the sweeps of the part of
// the step that starts at tcurr)
void moment_coll_share_end(
  gkyl_moment_app *app, struct moment_coupling *src, enum gkyl_moment_step_part part, double tcurr,
  double dt, bool is_trial
);

// Write the share of the sweeps of a species that the steps after a frame give back, for a restart,
// and read that of the frame of a restart (after a frame of a run that has none yet, or one written
// without it, the run goes on as from its start)
void moment_coll_share_write(
  const gkyl_moment_app *app, const struct moment_coupling *src, int sidx, double tm, int frame
);
struct gkyl_app_restart_status moment_coll_share_read(
  gkyl_moment_app *app, struct moment_coupling *src, int frame
);

/** mhd_src functions */

void mhd_src_init(
  const struct gkyl_moment_app *app, const struct gkyl_moment_species *sp, struct mhd_src *src
);

// Update of the solution (fcurr) by the sources over a time dt, giving a state at the time tout
void mhd_src_update(gkyl_moment_app *app, struct mhd_src *src, double tout, double dt);

void mhd_src_release(const struct mhd_src *src);

// Update of the solution (fcurr) by the sources over a part of a step dt that starts at tcurr, giving
// a state at the time tout. The applied fields, currents and accelerations are those at the middle
// of the part. The status suggests a time step.
struct gkyl_update_status moment_coupling_update(
  gkyl_moment_app *app, struct moment_coupling *src, enum gkyl_moment_step_part part, double tcurr,
  double dt, double tout
);

// Release coupling sources
void moment_coupling_release(const struct gkyl_moment_app *app, const struct moment_coupling *src);

/** Top-level app API */

// Take a single time-step of the wave-propagation scheme (Strang split sources and sweeps)
struct gkyl_update_status moment_update_one_step(gkyl_moment_app *app, double dt0);

// Take a single time-step using a SSP-RK3 stepper
struct gkyl_update_status moment_update_ssp_rk3(gkyl_moment_app *app, double dt0);

/**
 * Create new array meta header from input struct. Free returned
 * object with moment_array_meta_release.
 *
 * @param meta Meta-data for output.
 * @return New meta object to pass to write method.
 */
struct gkyl_msgpack_data *moment_array_meta_new(struct moment_output_meta meta);

/**
 * Release meta struct
 *
 * @param mt Meta object to free
 */
void moment_array_meta_release(struct gkyl_msgpack_data *mt);

/**
 * Read meta-data from mpack formated binary input
 *
 * @param mt Mpack encoded meta-data
 * @return Meta-data for simulation
 */
struct moment_output_meta moment_meta_from_mpack(struct gkyl_msgpack_data *mt);
