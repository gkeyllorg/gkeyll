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
#include <gkyl_mhd_src.h>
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
#include <gkyl_wave_geom.h>
#include <gkyl_wave_prop.h>
#include <gkyl_wv_apply_bc.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_embed_geo.h>
#include <gkyl_wv_resistive_layer.h>
#include <gkyl_wv_iso_euler.h>
#include <gkyl_wv_maxwell.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_ten_moment.h>
#include <gkyl_gr_spacetime.h>

// number of components that various applied functions should return
enum {
  GKYL_MOM_APP_NUM_APPLIED_CURRENT = 3,
  GKYL_MOM_APP_NUM_EXT_EM = 6,
  GKYL_MOM_APP_NUM_APPLIED_ACCELERATION = 3,
  GKYL_MOM_APP_NUM_NT_SOURCE = 2
};

// Species data
struct moment_species {
  int ndim;
  char name[128]; // species name
  double charge, mass;

  bool is_static; // is the fluid static?

  // Does this fluid require source terms?
  // Set to true if any term which requires source terms is detected
  // including app->has_field (because the fluids couple to EM fields via sources)
  // and various moment_species inputs such as has_volume_sources,
  // has_reactivity, has_app_accel, etc.
  bool update_sources;

  double k0; // Closure parameter (default is 0.0, used by 10 moment).
  double nu0; // Relaxation parameter (default is 0.0, used by 10 moment).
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

  bool
    has_gr_ultra_rel; // Run with general relativistic source terms (Euler equations, ultra-relativistic equation of state).
  double
    gr_ultra_rel_gas_gamma; // Adiabatic index for general relativistic Euler equations (ultra-relativistic equation of state).

  bool
    has_gr_euler; // Run with general relativistic source terms (Euler equations, ideal gas equation of state).
  double
    gr_euler_gas_gamma; // Adiabatic index for general relativistic Euler equations (ideal gas equation of state).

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

  bool has_vacuum_einstein; // Run with vacuum Einstein sources using the Bona-Masso formalism.
  double
    vacuum_einstein_excision_threshold; // Excision threshold (lapse) for vacuum Einstein equations using the Bona-Masso formalism.
  enum gkyl_spacetime_slicing
    vacuum_einstein_spacetime_slicing; // Spacetime slicing condition for vacuum Einstein equations using the Bona-Masso formalism.
  enum gkyl_spacetime_evolution
    vacuum_einstein_spacetime_evolution; // Spacetime evolution system for vacuum Einstein equations using the Bona-Masso formalism.

  bool
    has_vacuum_einstein_conformal; // Run with vacuum Einstein sources using the conformal Bona-Masso formalism.
  double
    vacuum_einstein_conformal_excision_threshold; // Excision threshold (lapse) for vacuum Einstein equations using the conformal Bona-Masso formalism.
  enum gkyl_spacetime_slicing
    vacuum_einstein_conformal_spacetime_slicing; // Spacetime slicing condition for vacuum Einstein equations using the conformal Bona-Masso formalism.
  enum gkyl_spacetime_evolution
    vacuum_einstein_conformal_spacetime_evolution; // Spacetime evolution system for vacuum Einstein equations using the conformal Bona-Masso formalism.

  bool
    has_gr_mhd; // Run with general relativistic source terms (general relativistic magnetohydrodynamics equations).
  double gr_mhd_gas_gamma; // Adiabatic index for general relativistic magnetohydrodynamics equations.

  void *ctx; // context for initial condition init function
  // pointer to initialization function
  void (*init)(double t, const double *xn, double *fout, void *ctx);

  bool has_app_accel; // flag to indicate there is applied acceleration
  bool app_accel_evolve; // flag to indicate applied acceleration is time-dependent
  struct gkyl_array *app_accel; // applied acceleration
  struct gkyl_array *app_accel_host; // applied acceleration host-side for projection and I/O
  gkyl_fv_proj *app_accel_proj; // projector for acceleration

  struct gkyl_array *nT_source; // array for num density and temperature sources
  // projection func for num density and temperature sources
  gkyl_fv_proj *proj_nT_source;
  bool nT_source_set_only_once; // set by user
  bool nT_source_is_set; // to be set at run time

  struct gkyl_array *bc_buffer; // buffer for periodic BCs

  struct gkyl_array *embed_mask;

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
  struct gkyl_array *f_host; // host copy for use IO and initialization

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

  struct gkyl_wv_eqn *maxwell; // pointer to Maxwell eqn obj

  bool has_ext_em; // flag to indicate there is external electromagnetic field
  bool ext_em_evolve; // flag to indicate external electromagnetic field is time dependent
  struct gkyl_array *ext_em; // external electromagnetic field
  struct gkyl_array *ext_em_host; // external electromagnetic field host-side for projection and I/O
  gkyl_fv_proj *ext_em_proj; // projector for external electromagnetic field
  double t_ramp_E; // linear ramp for turning on external E field

  bool has_app_current; // flag to indicate there is an applied current
  bool app_current_evolve; // flag to indicate applied current is time dependent
  struct gkyl_array *app_current; // applied current
  struct gkyl_array *app_current_host; // applied current host-side for projection and I/O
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

  struct gkyl_array *conductivity; // conductivity of the resistive layer
  bool has_resistive_layer; // flag to indicate there is a resistive layer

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
  struct gkyl_array *f_host; // host copy for use IO and initialization

  // boundary condition type
  enum gkyl_field_bc_type lower_bct[3], upper_bct[3];
  // boundary conditions on lower/upper edges in each direction
  gkyl_wv_apply_bc *lower_bc[3], *upper_bc[3];

  gkyl_dynvec integ_energy; // integrated energy components
  bool is_first_energy_write_call; // flag for dynvec written first time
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

  // Share of the sweeps with collisions. The friction balances a part of the force of the sweeps
  // within a step. The sweeps give up that part and the collision solve applies it together with
  // the friction (gkyl_moment_em_coupling_take_share). Each array holds the balance and the force
  // per unit volume of a species, [balance (3), force (3)].
  struct gkyl_array *coll_share[GKYL_MAX_SPECIES];
  // Share at the start of the step. A retried step restores it.
  struct gkyl_array *coll_share_dup[GKYL_MAX_SPECIES];
  // Density and momentum of each species before the sweeps.
  struct gkyl_array *coll_mom[GKYL_MAX_SPECIES];
  // Host copy of the share of one species, which a GPU app reads and writes.
  struct gkyl_array *coll_share_host;
  // Has a sweep taken a share since the start of the run, now and at the start of the step?
  bool has_coll_share, has_coll_share_dup;
};

struct mhd_src {
  gkyl_mhd_src *slvr; // source solver function
};

// One directional sweep of the hyperbolic update of a step.
struct moment_sweep {
  int dir; // direction
  int in, out; // the sweep reads the stage array f[in] and writes f[out]
  double bc_time_frac; // time of the boundary conditions of f[out], as a fraction of the step
};

// Moment app object: used as opaque pointer in user code
struct gkyl_moment_app {
  char name[128]; // name of app
  int ndim; // space dimensions
  double tcurr; // current time
  double cfl; // CFL number

  bool use_gpu; // should we use GPU (if present)

  // Work space of the integrated diagnostics on the device. Both are null on the host.
  struct gkyl_array *integ_diag; // diagnostics of each cell
  double *integ_red; // sums of the diagnostics over the cells

  enum gkyl_moment_scheme scheme_type; // scheme to use
  enum gkyl_wave_split_type split_type; // edge splitting to use
  enum gkyl_moment_source_split source_split; // position of the sources in a step
  //
  enum gkyl_mp_recon mp_recon; // reconstruction scheme to use
  // should shock-hybrid scheme be used when using KEP?
  bool use_hybrid_flux_kep;

  bool has_braginskii; // has Braginskii transport
  // Multiplicative factor of the collision times of Braginskii and of the Spitzer collisions.
  double coll_fac;

  int num_periodic_dir; // number of periodic directions
  int periodic_dirs[3]; // list of periodic directions
  int nghost[3]; // number of ghost-cells in each direction

  int is_dir_skipped[3]; // flags to tell if update in direction are skipped

  // Sweeps of the wave-propagation update of a step, in order: a forward and a backward pass over
  // the updated directions. A step with one updated direction and GKYL_MOMENT_SOURCE_OUTER has a
  // single sweep (see mom_update_one_step.c). The first sweep reads f[0]. The last sweep writes
  // the new solution to f[0], or to f[1] if it is the single sweep.
  int num_sweeps;
  struct moment_sweep sweeps[2 * GKYL_MAX_CDIM];
  double sweep_dt_frac; // time step of a sweep, as a fraction of the step

  struct gkyl_rect_grid grid; // grid
  struct gkyl_range local, local_ext; // local, local-ext ranges
  struct gkyl_range global, global_ext; // global, global-ext ranges

  struct gkyl_rect_decomp *decomp; // decomposition object
  struct gkyl_comm *comm; // communicator object

  bool has_mapc2p; // flag to indicate if we have mapc2p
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

  struct gkyl_moment_stat stat; // statistics

  // pointer to function that takes a single-step of simulation
  struct gkyl_update_status (*update_func)(gkyl_moment_app *app, double dt0);

  bool has_collision; // has collisions
  // Scaling factors for the collision frequencies, nu_sr = nu_base_sr * rho_r and
  // nu_rs = nu_base_rs * rho_s, with nu_base_sr = nu_base_rs.
  double nu_base[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  // Pairs of charged species collide at the Spitzer frequency of the local state.
  bool has_spitzer_collision;
};

// Meta-data for IO
// Layout of the files that hold the share of the sweeps with collisions
// (moment_output_meta.coll_share). Layout 3 stores the balance of the share and the force of the
// last sweep of each species, [balance (3), force (3)].
#define MOMENT_COLL_SHARE_LAYOUT 3

struct moment_output_meta {
  int frame; // frame number
  double stime; // output time
  // State of a file of the share of the sweeps with collisions. Other files have 0 and do not
  // write it. A run that has no share yet writes 1. A run with a share writes
  // MOMENT_COLL_SHARE_LAYOUT.
  int coll_share;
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
  const struct gkyl_wv_eqn *eqn, double t, int nc, const double *skin, double *GKYL_RESTRICT ghost,
  void *ctx
)
{
  for (int c = 0; c < nc; ++c) {
    ghost[c] = skin[c];
  }
}

// function for absorb BC
static inline void
bc_absorb(
  const struct gkyl_wv_eqn *eqn, double t, int nc, const double *skin, double *GKYL_RESTRICT ghost,
  void *ctx
)
{
  for (int c = 0; c < nc; ++c) {
    ghost[c] = 0.0;
  }
}

// function for skip BCs
static inline void
bc_skip(
  const struct gkyl_wv_eqn *eqn, double t, int nc, const double *skin, double *GKYL_RESTRICT ghost,
  void *ctx
)
{
}

/**
 * Integrate the diagnostic variables of an equation over the local range.
 *
 * @param app Moment app.
 * @param eqn Equation object.
 * @param q Conserved variables.
 * @param integ_q On output, integrals of the diagnostics (eqn->num_diag components).
 */
void calc_integ_quant(
  const gkyl_moment_app *app, const struct gkyl_wv_eqn *eqn, const struct gkyl_array *q,
  double *integ_q
);

// Check array "q" for nans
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
void moment_species_init(
  const struct gkyl_moment *mom, const struct gkyl_moment_species *mom_sp,
  struct gkyl_moment_app *app, struct moment_species *sp
);

// Apply BCs to species data "f"
void moment_species_apply_bc(
  gkyl_moment_app *app, double tcurr, const struct moment_species *sp, struct gkyl_array *f
);

// Maximum stable time-step from species
double moment_species_max_dt(const gkyl_moment_app *app, const struct moment_species *sp);

/**
 * Run the sweeps (app->sweeps) of a part of a step for one species or for the field. The
 * solution is in f[0] before and after a step. Between the two halves of a step it is in the
 * output array of the last sweep of the first half.
 *
 * @param app Moment app.
 * @param part Part of the step to cover.
 * @param tcurr Time at the start of the step.
 * @param dt Size of the step.
 * @param slvr Wave-propagation solver of each direction.
 * @param mask Mask of the embedded geometry, passed to the solvers.
 * @param f Stage arrays of the solution.
 * @param species Species to update, or NULL to update the field.
 * @param field Field to update if species is NULL.
 * @return Status of the sweeps, with the time step suggested for a step and the largest speed.
 */
struct gkyl_wave_prop_status moment_wave_prop_sweeps(
  gkyl_moment_app *app, enum gkyl_moment_step_part part, double tcurr, double dt,
  gkyl_wave_prop *const slvr[], const struct gkyl_array *mask, struct gkyl_array *const f[],
  const struct moment_species *species, const struct moment_field *field
);

/**
 * Update a species by the sweeps of a part of a step. On output, sp->fcurr points to the result.
 *
 * @param app Moment app.
 * @param part Part of the step to cover.
 * @param sp Species to update.
 * @param tcurr Time at the start of the step.
 * @param dt Size of the step.
 * @return Status of the update, with the suggested time step.
 */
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
void moment_species_release(const gkyl_moment_app *app, const struct moment_species *sp);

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

/**
 * Update the EM field by the sweeps of a part of a step. On output, fld->fcurr points to the
 * result.
 *
 * @param app Moment app.
 * @param part Part of the step to cover.
 * @param fld Field to update.
 * @param tcurr Time at the start of the step.
 * @param dt Size of the step.
 * @return Status of the update, with the suggested time step.
 */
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
void moment_field_release(const gkyl_moment_app *app, const struct moment_field *fld);

/** moment_coupling API */

// initialize source solver: this should be called after all species
// and fields are initialized
void moment_coupling_init(const struct gkyl_moment_app *app, struct moment_coupling *src);

/** mhd_src functions */

void mhd_src_init(
  const struct gkyl_moment_app *app, const struct gkyl_moment_species *sp, struct mhd_src *src
);

/**
 * Apply the MHD sources to the solution (fcurr) over a time dt.
 *
 * @param app Moment app.
 * @param src MHD source object.
 * @param tcurr Current time.
 * @param dt Time over which to apply the sources.
 */
void mhd_src_update(gkyl_moment_app *app, struct mhd_src *src, double tcurr, double dt);

void mhd_src_release(const struct mhd_src *src);

/**
 * Apply the coupling sources to the solution (fcurr) over a part of a step. A half takes half of
 * the step. The source functions are evaluated at the middle of the part.
 *
 * @param app Moment app.
 * @param src Coupling source object.
 * @param part Part of the step that the update covers.
 * @param tcurr Time at the start of the step.
 * @param dt Size of the step.
 * @param tout Time of the boundary conditions of the updated state.
 * @return Status of the update, with the suggested size of a step.
 */
struct gkyl_update_status moment_coupling_update(
  gkyl_moment_app *app, struct moment_coupling *src, enum gkyl_moment_step_part part, double tcurr,
  double dt, double tout
);

/**
 * Store the densities and momenta of the species before the sweeps of a part of a step. Does
 * nothing without collisions.
 *
 * @param app Moment app.
 * @param src Coupling source object.
 */
void moment_coll_share_start(const gkyl_moment_app *app, struct moment_coupling *src);

/**
 * Take the share of the force of the sweeps of a part of a step off the fluids
 * (gkyl_moment_em_coupling_take_share), and apply the boundary conditions of the species again.
 * Does nothing without collisions.
 *
 * @param app Moment app.
 * @param src Coupling source object.
 * @param part Part of the step that the sweeps covered.
 * @param tcurr Time at the start of the step.
 * @param dt Size of the step.
 * @param is_trial True for a trial step, which leaves the fluids unchanged and starts the share
 *   of a run.
 */
void moment_coll_share_end(
  gkyl_moment_app *app, struct moment_coupling *src, enum gkyl_moment_step_part part, double tcurr,
  double dt, bool is_trial
);

/**
 * Write the share of the sweeps of a species, which the steps after a frame give back, for a
 * restart. Does nothing without collisions.
 *
 * @param app Moment app.
 * @param src Coupling source object.
 * @param sidx Index of the species.
 * @param tm Time of the frame.
 * @param frame Frame number.
 */
void moment_coll_share_write(
  const gkyl_moment_app *app, const struct moment_coupling *src, int sidx, double tm, int frame
);

/**
 * Read the share of the sweeps of all species from the files of a frame, for a restart. A frame
 * of a run that has no share yet, or a frame without the files, starts the share as at the start
 * of a run. Does nothing without collisions.
 *
 * @param app Moment app.
 * @param src Coupling source object.
 * @param frame Frame number.
 * @return Status of the read.
 */
struct gkyl_app_restart_status moment_coll_share_read(
  gkyl_moment_app *app, struct moment_coupling *src, int frame
);

// Release coupling sources
void moment_coupling_release(const struct gkyl_moment_app *app, const struct moment_coupling *src);

/** Top-level app API */

/**
 * Take a single time-step of the wave-propagation scheme (Strang split sources and sweeps).
 *
 * @param app Moment app.
 * @param dt0 Suggested time-step.
 * @return Status of the step, with the time-step taken and the next suggested time-step.
 */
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
