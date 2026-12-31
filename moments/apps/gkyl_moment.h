#pragma once

#include <gkyl_app.h>
#include <gkyl_app_geometry.h>
#include <gkyl_comm.h>
#include <gkyl_evalf_def.h>
#include <gkyl_chart.h>
#include <gkyl_moment_braginskii.h>
#include <gkyl_mp_scheme.h>
#include <gkyl_util.h>
#include <gkyl_wave_prop.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_eqn_type.h>
#include <gkyl_gr_spacetime.h>
#include <gkyl_gr_stationary.h>
#include <gkyl_wv_embed_geo.h>
#include <gkyl_wv_vacuum_einstein.h>

#include <time.h>

// Boundary condition of a species on an edge, and those of the two edges of a direction.
struct gkyl_moment_species_bc {
  enum gkyl_species_bc_type type;
  wv_bc_func_t func; // Function of a function boundary condition (GKYL_SPECIES_FUNC).
};

struct gkyl_moment_species_bcs {
  struct gkyl_moment_species_bc lower, upper;
};

// Boundary condition of the field on an edge, and those of the two edges of a direction.
struct gkyl_moment_field_bc {
  enum gkyl_field_bc_type type;
  wv_bc_func_t func; // Function of a function boundary condition (GKYL_FIELD_FUNC).
};

struct gkyl_moment_field_bcs {
  struct gkyl_moment_field_bc lower, upper;
};

// Parameters for moment species
struct gkyl_moment_species {
  char name[128]; // species name
  double charge, mass; // charge and mass

  bool is_static; // set to true if moment species does not change in time

  struct gkyl_wv_eqn *equation; // equation object
  enum gkyl_wave_limiter limiter; // limiter to use
  enum gkyl_wave_split_type split_type; // edge splitting to use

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

  bool force_low_order_flux; // should  we force low-order flux?

  void *ctx; // context for initial condition init function (and potentially other functions)
  // pointer to initialization function
  void (*init)(double t, const double *xn, double *fout, void *ctx);
  // Initial condition: GKYL_PROJ_FUNC (the default: init) or, for the general relativistic Euler
  // and Maxwell equations, GKYL_PROJ_GR_STATIONARY, the stationary state below in place of init.
  // Its spacetime is that of the app, in Cartesian coordinates; for a fluid its equation of state
  // and adiabatic index are those of the equation.
  enum gkyl_projection_id proj_id;
  struct gkyl_gr_stationary_inp stationary;

  void *app_accel_ctx; // context for applied acceleration function
  // pointer to applied acceleration function
  void (*app_accel)(double t, const double *xn, double *app_accel_out, void *ctx);
  bool app_accel_evolve; // set to true if applied acceleration function is time dependent

  void *nT_source_ctx; // context for nT source
  // pointer to user-defined number density and temperature sources
  void (*nT_source_func)(double t, const double *xn, double *fout, void *ctx);
  bool nT_source_set_only_once;

  // Boundary conditions of the physical edges (see the topology of the geometry). A wall of a
  // general relativistic fluid is at rest in the coordinates: a reflecting wall must lie outside of
  // the horizons, a no-slip wall where the spacetime has no shift.
  struct gkyl_moment_species_bcs bcx, bcy, bcz;
};

// Parameter for EM field
struct gkyl_moment_field {
  bool is_static; // set to true if field does not change in time

  double epsilon0, mu0;
  double elc_error_speed_fact, mag_error_speed_fact;

  enum gkyl_wave_limiter limiter; // limiter to use

  void *ctx; // context for initial condition init function (and potentially other functions)
  // pointer to initialization function
  void (*init)(double t, const double *xn, double *fout, void *ctx);

  void *ext_em_ctx; // context for external electromagnetic fields function
  // pointer to external electromagnetic fields function
  void (*ext_em)(double t, const double *xn, double *ext_em_out, void *ctx);
  bool ext_em_evolve; // set to true if external electromagnetic field function is time dependent
  double t_ramp_E; // linear ramp for turning on external E field

  struct gkyl_wv_embed_geo *embed_geo;

  void *app_current_ctx; // context for external electromagnetic fields function
  // pointer to external electromagnetic fields function
  void (*app_current)(double t, const double *xn, double *app_current_out, void *ctx);
  bool app_current_evolve; // set to true if applied current function is time dependent
  double t_ramp_curr; // linear ramp for turning on applied currents

  bool use_explicit_em_coupling; // flag to indicate if using explicit em-coupling

  bool has_volume_sources; // Run with volume-based geometrical sources.
  double volume_gas_gamma; // Adiabatic index for volume-based geometrical sources.
  double volume_U0; // Initial comoving plasma velocity for volume-based geometrical sources.
  double
    volume_R0; // Initial radial distance from expansion/contraction center for volume-based geometrical sources.

  // Boundary conditions of the physical edges (see the topology of the geometry).
  struct gkyl_moment_field_bcs bcx, bcy, bcz;
};

// Spacetime of the app: fixed, or evolved by the Einstein equations.
struct gkyl_moment_spacetime {
  // Fixed spacetime (NULL: flat space), held as it is given. Its metric sets the frames of the
  // faces of the grid (see gkyl_wave_geom_inp), for equations that are solved in the frame of each
  // face, and the geometric sources of the general relativistic species. With evolve, the
  // spacetime of the initial data of GKYL_PROJ_GR_SPACETIME, which sets no frames.
  const struct gkyl_gr_spacetime *metric;
  // Whether the cells whose centre lies in the excision region of the fixed spacetime are excised:
  // they are masked and left as they are. A face between an excised and a live cell is a face of
  // a boundary, whose condition is an input of the equation object of the species (excision_bc):
  // the masked side is a copy of the live cell (an outflow boundary, the default), its image in a
  // wall at rest in the coordinates (the general relativistic fluids; the wall must lie outside of
  // the horizons), empty (Maxwell's equations: waves leave, none enter), or the state the masked
  // cell holds: the masked cells across those faces then keep the initial condition.
  bool use_excision;

  // Whether the spacetime is evolved: its state is that of an equation object of the Einstein
  // equations, updated by the wave-propagation scheme with the boundary conditions of a species
  // and the source of the equation object (source_step_func) split from the sweeps as the
  // sources of the species (source_split). An app with an evolved spacetime has no species, no
  // field and no excision by the metric (the equation object excises the cells whose lapse falls
  // below excision_threshold), and no mapping with use_conformal. The members below are those of
  // an evolved spacetime: a fixed one takes none of them.
  bool evolve;
  // Equation object of the evolved spacetime, which the app builds from the members below: the
  // first-order Bona-Masso system (gkyl_wv_vacuum_einstein.h) or, with use_conformal, its
  // conformal counterpart (gkyl_wv_vacuum_einstein_conformal.h).
  // Lapse below which a cell is excised (default: 0, so that only cells with a zero or negative
  // lapse are).
  double excision_threshold;
  enum gkyl_spacetime_slicing spacetime_slicing; // Slicing condition (default: geodesic).
  // Evolution system (default: Ricci; Z4 adds the component Theta, 65 in all).
  enum gkyl_spacetime_evolution spacetime_evolution;
  enum gkyl_spacetime_shift_condition shift_condition; // Shift condition (default: held).
  // Square c of the ratio of the shift speed to the gauge speed (default: 0.375; the coefficient of
  // the Gamma-driver is mu = c f(alpha) alpha^2, f the slicing function) and damping rate eta
  // (default: 0) of the Gamma-driver.
  double shift_driver_c;
  double shift_driver_eta;
  // Damping kappa_1 and kappa_2 of the Z4 constraints (default: 0, no damping;
  // gkyl_wv_vacuum_einstein_inp).
  double z4_kappa1;
  double z4_kappa2;
  // Whether kappa_1 / alpha takes the place of kappa_1 (default: false).
  bool z4_kappa1_over_lapse;
  // Damping rate, in units of the lapse, of D_kij - d_k gamma_ij / 2 under the Z4 evolution, at the
  // end of each step (default: 0, no damping; gkyl_vacuum_einstein_der_damp.h).
  double z4_kappa_d;
  bool use_conformal; // Whether the equation object is that of the conformal system.
  // Riemann solver (default: HLL; HLL and Lax for either system, Roe for the plain one).
  enum gkyl_wv_vacuum_einstein_rp rp_type;
  // Whether the waves of the Roe solver are limited jointly instead of one by one (see
  // gkyl_wv_vacuum_einstein_inp).
  bool use_joint_limiter;
  enum gkyl_wave_limiter limiter; // Limiter of the evolved spacetime (default: monotonized centered).
  bool force_low_order_flux; // Whether the evolved spacetime takes the first-order fluxes only.
  // Initial condition of the evolved spacetime: GKYL_PROJ_FUNC (the default: init) or
  // GKYL_PROJ_GR_SPACETIME, the state of the equation object of the spacetime metric
  // (gkyl_wv_vacuum_einstein_state_from_spacetime and its conformal counterpart).
  enum gkyl_projection_id proj_id;
  void *ctx; // Context of init.
  // Initial condition of the evolved spacetime (GKYL_PROJ_FUNC), a function of the coordinates
  // that gives the state of the equation object.
  void (*init)(double t, const double *xn, double *fout, void *ctx);
  // Boundary conditions of the physical edges of the evolved spacetime: copy, reflect (the mirror
  // image of the state), function, fixed-function, skip and wedge, as those of a species, and, for
  // the plain system, radiative in three dimensions (GKYL_SPECIES_RADIATIVE: the departure from
  // flat space falls off as that of an isolated source at the origin) and outflow
  // (GKYL_SPECIES_OUTFLOW: the characteristic fields that leave are extrapolated and none enters).
  struct gkyl_moment_species_bcs bcx, bcy, bcz;
};

// Choices of schemes to use in the fluid solver
enum gkyl_moment_scheme {
  GKYL_MOMENT_WAVE_PROP = 0, // default, 2nd-order FV
  GKYL_MOMENT_MP, // monotonicity-preserving Suresh-Huynh scheme
  GKYL_MOMENT_KEP // Kinetic-energy preserving scheme
};

// Place of the sources in a step of the wave-propagation scheme, with S the sources and H_d the sweep
// of direction d. Both are symmetric in time and of second order.
enum gkyl_moment_source_split {
  // S(dt/2) H_x(dt/2) H_y(dt/2) H_y(dt/2) H_x(dt/2) S(dt/2) (default). In 1D the step is
  // S(dt/2) H_x(dt) S(dt/2), of the size of a sweep.
  GKYL_MOMENT_SOURCE_OUTER = 0,
  // H_x(dt/2) H_y(dt/2) S(dt) H_y(dt/2) H_x(dt/2), with the solve of the fluids with the electric
  // field once per step: for steps longer than the plasma period, where the two solves of
  // GKYL_MOMENT_SOURCE_OUTER that follow each other between the sweeps leave a spurious electric
  // field that grows with the step. Not for the explicit coupling of the field.
  // With collisions (has_collision) the solves take from the sweeps the part of their forces that
  // the friction balances within a step, and the friction balances the forces of the sweeps for
  // any nu dt and any sequence of steps (each solve gives back the impulse the sweeps took, and
  // projects the force of the last sweep at its own step). In GKYL_MOMENT_SOURCE_OUTER the
  // impulses balance as well, but the state between steps departs from the balance by the
  // splitting error of the part of the forces that stays in the sweeps (the modes with nu dt
  // below 1): quadratic in nu dt (8e-4 at nu dt = 0.1), and of up to about 2 percent for nu dt
  // near 0.5; at changing steps, within twice that.
  GKYL_MOMENT_SOURCE_MIDDLE
};

// Top-level app parameters
struct gkyl_moment {
  char name[128]; // name of app: used as output prefix

  int ndim; // space dimensions
  double lower[3], upper[3]; // lower, upper bounds
  int cells[3]; // config-space cells

  // Geometry: mapping and topology of the grid. The grid is Cartesian: the app takes mapc2p and
  // the topology, and exits on a chart other than the Cartesian one, on coordinates, on held
  // coordinates and on per-direction mappings.
  // With mapc2p, every function of position of the input (the initial conditions, the applied
  // acceleration and the density and temperature sources of the species, the external field and
  // the applied current of the field, the mask function of an embedded geometry) takes the
  // physical coordinates, and the vector components they give are the Cartesian ones of the
  // physical space.
  // The edges of a direction are physical, those of a periodic direction (a direction that
  // closes on itself), or those of a wedge direction (a part of the full turn about an axis: a
  // mapping that repeats up to a rotation over the extent of the direction).
  struct gkyl_app_geometry geometry;
  // Spacetime: fixed (none: flat space) or evolved (see gkyl_moment_spacetime).
  struct gkyl_moment_spacetime spacetime;

  void (*embed_geo)(double t, const double *xn, double *phi, void *ctx);
  void *embed_ctx;

  double cfl_frac; // CFL fraction to use

  enum gkyl_moment_scheme scheme_type; // scheme to update fluid and moment eqns
  enum gkyl_moment_source_split source_split; // place of the sources in a step (wave-prop only)

  enum gkyl_mp_recon mp_recon; // reconstruction scheme to use
  bool skip_mp_limiter; // should MP limiter be skipped?
  bool use_hybrid_flux_kep; // should shock-hybrid scheme be used when using KEP?

  int num_skip_dirs; // number of directions to skip
  int skip_dirs[3]; // directions to skip

  int num_species; // number of species
  struct gkyl_moment_species species[GKYL_MAX_SPECIES]; // species objects
  struct gkyl_moment_field field; // field object

  bool has_collision; // has collisions
  // scaling factors for collision frequencies so that nu_sr=nu_base_sr*rho_r and
  // nu_rs=nu_base_rs*rho_s, with nu_base_sr=nu_base_rs (exits if they are not equal)
  double nu_base[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];

  bool has_nT_sources;

  bool has_braginskii; // has Braginskii transport
  double coll_fac; // multiplicative collisionality factor for Braginskii

  struct gkyl_app_parallelism_inp parallelism; // Parallelism-related inputs.
};

// Simulation statistics
struct gkyl_moment_stat {
  long nup; // calls to update
  double total_tm; // time for simulation (not including ICs)

  long nfail; // number of failed time-steps

  //// wave_prop stuff
  double species_tm; // time to compute species updates
  double field_tm; // time to compute field updates
  double spacetime_tm; // time to compute updates of the evolved spacetime
  double sources_tm; // time to compute source terms

  //// stuff for MP-XX/SSP-RK schemes
  long nfeuler; // calls to forward-Euler method

  long nstage_2_fail; // number of failed RK stage-2s
  long nstage_3_fail; // number of failed RK stage-3s

  double stage_2_dt_diff[2]; // [min,max] rel-diff for stage-2 failure
  double stage_3_dt_diff[2]; // [min,max] rel-diff for stage-3 failure

  double init_species_tm; // time to initialize all species
  double init_field_tm; // time to initialize fields

  double species_rhs_tm; // time to compute species collisionless RHS
  double species_bc_tm; // time to apply BCs

  double field_rhs_tm; // time to compute field RHS
  double field_bc_tm; // time to apply BCs

  double spacetime_bc_tm; // time to apply BCs of the evolved spacetime
};

// Object representing moments app
typedef struct gkyl_moment_app gkyl_moment_app;

/**
 * Construct a new moments app.
 *
 * @param vm App inputs. See struct docs.
 * @return New moment app object.
 */
gkyl_moment_app *gkyl_moment_app_new(struct gkyl_moment *mom);

/**
 * Compute maximum estimated stable dt wtih current app state. Call
 * after app initialized and after initial conditions set.
 *
 * @param app App object.
 * @retuen maximum estimated stable dt
 */
double gkyl_moment_app_max_dt(gkyl_moment_app *app);

/**
 * Initialize species and field.
 *
 * @param app App object.
 * @param t0 Time for initial conditions.
 */
void gkyl_moment_app_apply_ic(gkyl_moment_app *app, double t0);

/**
 * Initialize field.
 *
 * @param app App object.
 * @param t0 Time for initial conditions
 */
void gkyl_moment_app_apply_ic_field(gkyl_moment_app *app, double t0);

/**
 * Initialize the evolved spacetime (nothing for a fixed one).
 *
 * @param app App object.
 * @param t0 Time for initial conditions
 */
void gkyl_moment_app_apply_ic_spacetime(gkyl_moment_app *app, double t0);

/**
 * Initialize species.
 *
 * @param app App object.
 * @param sidx Index of species to initialize.
 * @param t0 Time for initial conditions
 */
void gkyl_moment_app_apply_ic_species(gkyl_moment_app *app, int sidx, double t0);

/**
 * Initialize embedded geometry.
 *
 * @param app App object.
 * @param t0 Time for initial conditions
 */
void gkyl_moment_app_apply_ic_embed(gkyl_moment_app *app, double t0);

/**
 * Read field data from .gkyl file.
 *
 * @param app App object.
 * @param fname File to read from.
 * @return Status of read
 */
struct gkyl_app_restart_status gkyl_moment_app_from_file_field(
  gkyl_moment_app *app, const char *fname
);

/**
 * Read the evolved spacetime from .gkyl file (nothing for a fixed one).
 *
 * @param app App object.
 * @param fname File to read from.
 * @return Status of read
 */
struct gkyl_app_restart_status gkyl_moment_app_from_file_spacetime(
  gkyl_moment_app *app, const char *fname
);

/**
 * Read species data from .gkyl file.
 *
 * @param app App object.
 * @param sidx Index of species to read
 * @param fname File to read from.
 * @return Status of read
 */
struct gkyl_app_restart_status gkyl_moment_app_from_file_species(
  gkyl_moment_app *app, int sidx, const char *fname
);

/**
 * Read field data from specified frame of previous simulation.
 *
 * @param app App object.
 * @param frame Frame number to read from
 * @return Status of read
 */
struct gkyl_app_restart_status gkyl_moment_app_from_frame_field(gkyl_moment_app *app, int frame);

/**
 * Read the evolved spacetime from specified frame of previous simulation (nothing for a fixed one).
 *
 * @param app App object.
 * @param frame Frame number to read from
 * @return Status of read
 */
struct gkyl_app_restart_status gkyl_moment_app_from_frame_spacetime(gkyl_moment_app *app, int frame);

/**
 * Read species data from specified frame of previous simulation.
 *
 * @param app App object.
 * @param sidx Index of species to read
 * @param frame Frame number to read from
 * @return Status of read
 */
struct gkyl_app_restart_status gkyl_moment_app_from_frame_species(
  gkyl_moment_app *app, int sidx, int frame
);

/**
 * Initialize the Moment app from a specific frame, with the app clock at the time of the frame.
 *
 * @param app App object.
 * @param frame Frame to read.
 * @return Status of the read: the first failure, or the frame, the time and the step suggested
 *   before the frame was written (0 if none).
 */
struct gkyl_app_restart_status gkyl_moment_app_read_from_frame(gkyl_moment_app *app, int frame);

/**
 * Write output to console: this is mainly for diagnostic messages the
 * driver code wants to write to console. It accounts for parallel
 * output by not messing up the console with messages from each rank.
 *
 * @param app App object
 * @param fp File pointer for open file for output
 * @param fmt Format string for console output
 * @param argp Objects to write
 */
void gkyl_moment_app_cout(const gkyl_moment_app *app, FILE *fp, const char *fmt, ...);

/**
 * Write field and species data to file.
 * 
 * @param app App object.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_moment_app_write(const gkyl_moment_app *app, double tm, int frame);

/**
 * Write field data to file.
 * 
 * @param app App object.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_moment_app_write_field(const gkyl_moment_app *app, double tm, int frame);

/**
 * Write the evolved spacetime to file (nothing for a fixed one).
 *
 * @param app App object.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_moment_app_write_spacetime(const gkyl_moment_app *app, double tm, int frame);

/**
 * Write species data to file.
 * 
 * @param app App object.
 * @param sidx Index of species to write
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_moment_app_write_species(const gkyl_moment_app *app, int sidx, double tm, int frame);

/**
 * Write field energy to file.
 *
 * @param app App object.
 */
void gkyl_moment_app_write_field_energy(gkyl_moment_app *app);

/**
 * Write the integrated diagnostics of the evolved spacetime to file.
 *
 * @param app App object.
 */
void gkyl_moment_app_write_integrated_spacetime(gkyl_moment_app *app);

/**
 * Write integrated moments to file.
 *
 * @param app App object.
 */
void gkyl_moment_app_write_integrated_mom(gkyl_moment_app *app);

/**
 * Write stats to file. Data is written in json format.
 *
 * @param app App object.
 */
void gkyl_moment_app_stat_write(const gkyl_moment_app *app);

/**
 * Advance simulation by a suggested time-step 'dt'. The dt may be too
 * large in which case method will attempt to take a smaller time-step
 * and also return it as the 'dt_actual' field of the status
 * object. If the suggested time-step 'dt' is smaller than the largest
 * stable time-step the method will use the smaller value instead,
 * returning the larger time-step in the 'dt_suggested' field of the
 * status object. If the method fails to find any stable time-step
 * then the 'success' flag will be set to 0. At that point the calling
 * code must abort the simulation as this signals a catastrophic
 * failure and the simulation can't be safely continued.
 * 
 * @param app App object.
 * @param dt Suggested time-step to advance simulation
 * @return Status of update.
 */
struct gkyl_update_status gkyl_moment_update(gkyl_moment_app *app, double dt);

/**
 * Get number of values stored for field energy diagnostics
 *
 * @param app App object.
 */
int gkyl_moment_app_field_energy_ndiag(gkyl_moment_app *app);

/**
 * Calculate integrated field energy, (epsilon0/2) int E_i^2 and
 * (1/(2 mu0)) int B_i^2 per component. The "calc" method computes the
 * integrated moments and stores it. The "get" method returns the
 * values in the vals array, without storing it.
 *
 * @param tm Time at which integrated diagnostic are to be computed
 * @param app App object.
 */
void gkyl_moment_app_calc_field_energy(gkyl_moment_app *app, double tm);
void gkyl_moment_app_get_field_energy(gkyl_moment_app *app, double *vals);

/**
 * Get number of values stored for the integrated diagnostics of the evolved spacetime (0 for a
 * fixed one).
 *
 * @param app App object.
 */
int gkyl_moment_app_integrated_spacetime_ndiag(gkyl_moment_app *app);

/**
 * Calculate the integrated diagnostics of the evolved spacetime, those of its equation object
 * (cons_to_diag: the lapse). The "calc" method computes them and stores them. The "get" method
 * returns the values in the vals array, without storing them.
 *
 * @param tm Time at which integrated diagnostic are to be computed
 * @param app App object.
 */
void gkyl_moment_app_calc_integrated_spacetime(gkyl_moment_app *app, double tm);
void gkyl_moment_app_get_integrated_spacetime(gkyl_moment_app *app, double *vals);

/**
 * Calculate integrated moments.
 *
 * @param app App object.
 * @param tm Time at which integrated diagnostic are to be computed
 */
void gkyl_moment_app_calc_integrated_mom(gkyl_moment_app *app, double tm);

/**
 * Get the integrated moments for species @a sidx.
 *
 * @param app App object.
 * @param sidx Species index
 * @param vals On output, value of the integrate moments for species
 */
void gkyl_moment_app_get_integrated_mom(gkyl_moment_app *app, double *vals);

/**
 * Get a pointer to the species array that needs to be written out. If
 * you want to store the pointer, you must gkyl_array_acquire a
 * pointer to it. In general, this is not a method most users should
 * every mess around with!
 *
 * @param app App object.
 * @param sidx Species index
 * @return pointer to the species array for output
 */
struct gkyl_array *gkyl_moment_app_get_write_array_species(const gkyl_moment_app *app, int sidx);

/**
 * Get a pointer to the field array that needs to be written out. If
 * you want to store the pointer, you must gkyl_array_acquire a
 * pointer to it. In general, this is not a method most users should
 * every mess around with!
 *
 * @param app App object.
 * @return pointer to the field array for output
 */
struct gkyl_array *gkyl_moment_app_get_write_array_field(const gkyl_moment_app *app);

/**
 * Get a pointer to the array of the evolved spacetime that needs to be written out (0 for a fixed
 * spacetime). If you want to store the pointer, you must gkyl_array_acquire a pointer to it. In
 * general, this is not a method most users should every mess around with!
 *
 * @param app App object.
 * @return pointer to the spacetime array for output
 */
struct gkyl_array *gkyl_moment_app_get_write_array_spacetime(const gkyl_moment_app *app);

/**
 * Return simulation statistics.
 * 
 * @return Return statistics.
 */
struct gkyl_moment_stat gkyl_moment_app_stat(gkyl_moment_app *app);

/**
 * Free moment app.
 *
 * @param app App to release.
 */
void gkyl_moment_app_release(gkyl_moment_app *app);
