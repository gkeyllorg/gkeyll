#pragma once

#include <gkyl_app.h>
#include <gkyl_basis.h>
#include <gkyl_eqn_type.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_range.h>
#include <gkyl_util.h>
#include <gkyl_velocity_map.h>
#include <gkyl_position_map.h>
#include <gkyl_gyrokinetic_comms.h>
#include <gkyl_mom_type.h>
#include <gkyl_gk_bc_type.h>

#include <stdbool.h>

// Parameters for projection
struct gkyl_gyrokinetic_ic_import {
  // Inputs to initialize the species with the distribution from a file (f_in)
  // and to modify that distribution such that f = alpha(x)*f_in+beta(x,v).
  enum gkyl_ic_import_type type;
  char file_name[128]; // Name of file that contains IC, J*f_in.
  char jacobtot_inv_file_name[128]; // Name of file that contains 1/Jacobian. Used to get f from Jf.
  char jacobvel_file_name[128]; // Name of file that contains the velocity-space Jacobian.
  bool enforce_positivity; // =true sets f to 0 where it was negative.
  void *conf_scale_ctx;
  void (*conf_scale)(double t, const double *xn, double *fout, void *ctx); // alpha(x).
};

struct gkyl_gyrokinetic_projection {
  enum gkyl_projection_id proj_id; // type of projection (see gkyl_eqn_type.h)
  enum gkyl_quad_type quad_type; // quadrature scheme to use: defaults to Gaussian
  double f_floor; // Floor value of the distribution.

  union {
    struct {
      // Distribution function to project and its context. For fluid neutrals
      // this function returns mass density, momentum density, and total
      // energy density.
      void (*func)(double t, const double *xn, double *fout, void *ctx);
      void *ctx_func;
    };
    struct {
      // For Maxwellians (or BiMaxwellians), specify density, parallel speed
      // and temperature (or parallel and perpendicular temperature) functions,
      // and their context.
      void (*density)(double t, const double *xn, double *fout, void *ctx);
      void *ctx_density;
      void (*upar)(double t, const double *xn, double *fout, void *ctx);
      void *ctx_upar;
      void (*temp)(double t, const double *xn, double *fout, void *ctx);
      void *ctx_temp;
      void (*temppar)(double t, const double *xn, double *fout, void *ctx);
      void *ctx_temppar;
      void (*tempperp)(double t, const double *xn, double *fout, void *ctx);
      void *ctx_tempperp;

      // Optionally read primitive moments from files.
      struct gkyl_gyrokinetic_ic_import maxwellian_moms_import;
      struct gkyl_gyrokinetic_ic_import bimaxwellian_moms_import;
      struct gkyl_gyrokinetic_ic_import density_import;
      struct gkyl_gyrokinetic_ic_import upar_import;
      struct gkyl_gyrokinetic_ic_import temp_import;
      struct gkyl_gyrokinetic_ic_import temppar_import;
      struct gkyl_gyrokinetic_ic_import tempperp_import;

      // For kinetic neutrals, specify density, drift velocity (udrift) and
      // temperature, and their context, if projecting a Maxwellian.
      void *ctx_udrift;
      void (*udrift)(double t, const double *xn, double *fout, void *ctx);

      // Options for a Maxwellian in vel-space w/ Gaussian shape in conf-space.
      double gaussian_mean[GKYL_MAX_CDIM]; // Center in configuration space.
      double gaussian_std_dev
        [GKYL_MAX_CDIM]; // Sigma in configuration space, function is constant if sigma is 0.
      // Optional nonnegative configuration envelope for MAXWELLIAN_GAUSSIAN.
      // Evaluated once at t=0 in grid coordinates; overrides gaussian_mean/std_dev.
      // The callback handles periodic wrapping and adds any desired profile floor.
      // Its volume integral is normalized to one by the projection updater.
      void (*configuration_profile)(double t, const double *xn, double *fout, void *ctx);
      void *configuration_profile_ctx;
      double total_num_particles; // Total number of particle (M0 moment).
      double total_kin_energy; // Total kinetic energy (0.5*mass*M2 moment).
      double temp_max; // Maximum temperature of the Gaussian Maxwellian distribution.
      double temp_min; // Minimum temperature of the Gaussian Maxwellian distribution.

      // Boolean if we are correcting all the moments or only density.
      bool correct_all_moms;
      double iter_eps; // Error tolerance for moment fixes (density is always exact).
      int max_iter; // Maximum number of iteration.
      bool use_last_converged; // Use last iteration value regardless of convergence?
    };
  };
};

// Balance diagnostics: time rate of change of a conserved quantity vs its
// sources and boundary fluxes. The particle balance is that of the number of
// particles, sum_s int f. The energy balance is that of the energy
// sum_s int H f - E_field + int rho_bg phi, with E_field the field energy and
// rho_bg the background charge density of the adiabatic species (both absent
// with a static field). The energy balance of a single species omits the field
// terms, so its error is the energy the species exchanges with the field.
// App totals include dynamic charged and neutral species.
enum gkyl_gyrokinetic_balance_diag {
  GKYL_GK_BALANCE_PARTICLE = 0, // Particle balance.
  GKYL_GK_BALANCE_ENERGY, // Energy balance.
  GKYL_GK_BALANCE_COUNT // Number of options (for internal use).
};

// File-name strings corresponding to the enum options above.
static const char *gkyl_gyrokinetic_balance_diag_strs[] = {"particle", "energy"};

// Time-rate diagnostics for a gyrokinetic distribution function.
// Fdot writes the stage-1 RHS on the next update after a phase-space frame is queued;
// a final frame without a subsequent update has no Fdot output.
// Moment diagnostics use completed-step finite differences. Spatial outputs are
// p0 DG representations of cell-averaged, Jacobian-weighted moments; absolute
// diagnostics take the absolute value of each cell integral before summation.
enum gkyl_gyrokinetic_time_rate_diagnostic {
  GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT = 0, // Phase-space stage-1 RHS.
  GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_INTEGRATED_MOMENTS, // Volume-integrated moments of fdot.
  GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_ABS_INTEGRATED_MOMENTS, // Volume integral of the absolute fdot moments.
  GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_MOMENTS, // Configuration-space moments of fdot.
  GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_ABS_MOMENTS, // Absolute value of the configuration-space fdot moments.
  GKYL_GK_TIME_RATE_DIAGNOSTIC_NUM // Sentinel value. Not a diagnostic. Index for total number of time-rate diagnostics.
};

struct gkyl_phase_diagnostics_inp {
  int num_diag_moments; // Number of diagnostic moments.
  enum gkyl_distribution_moments diag_moments[GKYL_F_MOMENT_COUNT]; // List of diagnostic moments.
  int num_integrated_diag_moments; // Number of integrated diagnostic moments.
  enum gkyl_distribution_moments
    integrated_diag_moments[GKYL_F_MOMENT_COUNT]; // List of integrated diagnostic moments.
  int num_balance_diags; // Number of balance diagnostics (only used by the app).
  enum gkyl_gyrokinetic_balance_diag
    balance_diags[GKYL_GK_BALANCE_COUNT]; // List of balance diagnostics (only used by the app).
};

/** Frozen-field POA relaxation (1x2v, P1).
 * The selected closed region relaxes implicitly toward functions of H and mu.
 * This term is independent of collisionless advection. Set collisionless.type
 * to GKYL_GK_COLLISIONLESS_NONE to replace advection during OAP. Zero
 * initialization disables relaxation.
 */
struct gkyl_gyrokinetic_orbit_average {
  bool enabled; // Enable implicit orbit relaxation.
  double frequency; // Finite nonnegative relaxation rate; backward Euler has no rate CFL.
  bool frequency_is_infinite; // Use the projection limit, ignoring frequency.
  int num_energy_nodes; // Energy knots per topology branch (0 selects 16).
  double separatrix_margin; // Nonnegative energy buffer around escape/internal saddle levels.
  bool positivity; // Limit the distribution relaxation at monitored nodes.
  // Distribute the projected source on closed orbits, independently of enabled/frequency.
  // Preserve particle, kinetic-energy, and frozen-H injection within each connected family.
  // A varying potential can require a residual along the contour to conserve kinetic power.
  // Passing and mixed cells retain the input source. The source projection is linear and signed.
  bool distribute_source;
  bool quadratic_energy_knots; // Space knots uniformly in sqrt(H-Hmin) within each branch.
};

/** Cached-space and most recent implicit-relaxation diagnostics. */
struct gkyl_gyrokinetic_orbit_average_stat {
  bool enabled, prepared;
  long num_selected_cells, num_rejected_cells, num_modes;
  long num_limited_blocks;
  double min_blend;
  bool distribute_source; // Whether the source also uses the cached projector.
};

// Parameters for species collisions.
struct gkyl_gyrokinetic_collisions {
  enum gkyl_collision_id collision_id; // type of collisions (see gkyl_eqn_type.h)
  bool write_diagnostics; // Whether to output diagnostics.
  bool not_in_dfdt; // If true, the collision operator will not be added to df/dt.
  // Used to ignore the collisional updates of this species, while updating cross-species collisions.

  double nu_frac; // Rescales collision frequencies (default = 1).

  // Function for computing self-collision frequency.
  void (*self_nu)(double t, const double *xn, double *fout, void *ctx);
  void *self_nu_ctx; // Context for self_nu.

  int num_cross_collisions; // Number of species to collide with.
  char collide_with[GKYL_MAX_SPECIES][128]; // Names of species to collide with.

  // Functions for computing cross-collision frequencies (one for each num_cross_collisions).
  evalf_t cross_nu[GKYL_MAX_SPECIES];
  void *cross_nu_ctx; // Context for cross_nu.

  // Parameters used to compute the Coulomb Logarithm.
  double den_ref; // Reference density.
  double temp_ref; // Regerence temperature.
  double bmag_ref; // Reference magnetic field magnitude.
  double hbar, eps0; // Planck's constant/2 pi, vacuum permittivity.

  // Boolean for using implicit BGK collisions (replaces rk3).
  bool is_implicit;
};

// Parameters for species diffusion.
struct gkyl_gyrokinetic_diffusion {
  int num_diff_dir; // Number of diffusion directions.
  int diff_dirs[GKYL_MAX_CDIM]; // List of diffusion directions.
  double D[GKYL_MAX_CDIM]; // Constant diffusion coefficient in each direction.
  int order; // Order of the diffusion (4 for grad^4, 6 for grad^6, default is 2).
};

// Structure to hold parameters for adaptive source.
struct gkyl_gyrokinetic_adapt_source {
  bool adapt_particle; // Whether to adapt the particle source.
  bool adapt_energy; // Whether to adapt the energy source.
  bool
    has_adapt_particle_fraction; // Whether a recycling rate is provided or if we should just adapt to all the loss.
  double
    adapt_particle_fraction; // Fraction of particle loss to adapt to (default is 1, full adaptation).
  bool has_adapt_energy_fraction; // Whether to specify a fraction of the energy loss to adapt to.
  double
    adapt_energy_fraction; // Fraction of energy loss to adapt to (default is 1, full adaptation).
  char adapt_to_species[16]; // Species to adapt the particle loss to ensure quasi neutrality.
  int num_boundaries; // Number of boundaries to adapt.
  int dir[GKYL_MAX_CDIM * 2]; // Direction to adapt.
  enum gkyl_edge_loc edge[GKYL_MAX_CDIM * 2]; // Edge to adapt.
};

// Parameters for species source
struct gkyl_gyrokinetic_source {
  enum gkyl_source_id source_id; // Type of source.
  int num_sources;
  bool evolve; // Whether the source is time dependent.
  int num_adapt_sources;
  struct gkyl_gyrokinetic_adapt_source adapt[GKYL_MAX_SOURCES]; // Adaptive source parameters
  // sources using projection routine
  struct gkyl_gyrokinetic_projection projection[GKYL_MAX_SOURCES];
  // Sources whose shape is imported directly from a file (used only when
  // source_id == GKYL_SOURCE_FROMFILE).
  struct gkyl_gyrokinetic_ic_import source_import[GKYL_MAX_SOURCES];
  struct gkyl_phase_diagnostics_inp diagnostics;
};

// Parameters for the anomalous diffusion term, d/dx D(x) df/dx.
struct gkyl_gyrokinetic_anomalous_diffusion {
  enum gkyl_gk_anomalous_diff_id anomalous_diff_id; // Type of diffusion term.
  void (*D_profile)(double t, const double *xn, double *fout, void *ctx); // D(x).
  void *D_profile_ctx;
  bool write_diagnostics; // Whether to output diagnostics.
};

// Parameters for species bgk source term either:
// 1. nu_Q(x)*(f_M(n,upar,T_Q(t)*s_Q(x)/m) - f)
//    for default model or
// 2. nu(x)*(f_M(n_S,upar,T) - f)
//    nu(x)*(f_M(n,upar_S,T) - f)
//    nu(x)*(f_M(n,upar,T_S) - f)
//    for external model or
// 3. nu(x)*(F_eq - f)
//    for static model, with F_eq the projection of feq_shape or, if feq_shape
//    is not given, that specified by projection.
struct gkyl_gyrokinetic_source_bgk {
  enum gkyl_source_bgk_id source_bgk_id; // Type of BGK source  term.
  void (*rate_profile)(double t, const double *xn, double *fout, void *ctx); // nu_Q(x,y,z).
  void *rate_profile_ctx;
  void (*feq_shape)(double t, const double *xn, double *fout, void *ctx); // F_eq(x,y,z,vpar,mu).
  void *feq_shape_ctx;
  struct gkyl_gyrokinetic_projection
    projection; // Projection object input (e.g. for MAXWELLIAN_PRIM).
  void (*temp_shape)(double t, const double *xn, double *fout, void *ctx); // s_Q(x,y,z).
  void *temp_shape_ctx;
  double power; // Desired heating power (sets T_Q(t)).
  double injection_time; // Injection time for external source model
  // nu(x) = 1/coupling time
  double damping_factor; // For external source model
  // n_s = max(n_s, damping factor*n)
  // to prevent driving n negative
  bool write_diagnostics; // Whether to output diagnostics.
  struct gkyl_phase_diagnostics_inp diagnostics;
};

// Emitting BCs inputs.
struct gkyl_gyrokinetic_emission_inp {
  int num_species;
  char in_species[GKYL_MAX_SPECIES][128];
  double recycling_frac; // Recycling coefficient.
  double emission_temp; // Temperature of emitted species.
};

// Parameters for boundary conditions
struct gkyl_gyrokinetic_bc {
  int dir; // Direction in which BC is specified.
  enum gkyl_edge_loc edge; // Which edge this BC is for.
  enum gkyl_gyrokinetic_bc_type type; // BC type flag.
  double value[3]; // Meaning depends on type.
  // Auxiliary profile. For a species sheath BC, this is the material-wall potential.
  void (*aux_profile)(double t, const double *xn, double *fout, void *ctx);
  void *aux_ctx; // Context for aux_profile.
  struct gkyl_gyrokinetic_projection projection; // Projection object input (e.g. for FIXED_FUNC).
  struct gkyl_gyrokinetic_emission_inp emission;
  bool write_diagnostics; // Whether to output diagnostics.
  int bidx; // Block index (for multiblock solver).
  char aux_str[128]; // Auxiliary string (e.g. path to surrogate model for sheath BCs).
};

// Parameters for BCs in closed flux surfaces.
struct gkyl_gyrokinetic_core_parallel_bcs {
  // Optional twist-shift functions of x. If given, they override the shift computed from the geometry.
  void (*lower_shift_func)(
    double t, const double *xn, double *fout, void *ctx
  ); // Lower twist-shift function.
  void (*upper_shift_func)(
    double t, const double *xn, double *fout, void *ctx
  ); // Upper twist-shift function.
  void *lower_shift_ctx; // Context for lower twist-shift function.
  void *upper_shift_ctx; // Context for upper twist-shift function.
  bool ts_field_dg; // Keep the shifted potential ghost field discontinuous in x-y (default false).
  int ts_upsample_factor; // Twist-shift supersampling factor (default 4), set to -1 to disable filter.
  int ts_filter_half_width; // Twist-shift filter stencil half-width in cells of the simulation grid (default 1), set to -1 to disable filter.
  double
    ts_filter_cutoff_wavelength; // Twist-shift filter cutoff wavelength (default 2*dx, the coarse mesh Nyquist), set to -1 to disable filter.
};

struct gkyl_gyrokinetic_geometry {
  enum gkyl_geometry_id geometry_id;
  char geometry_path[128]; // Path to geometry files

  // Pointer to mapc2p function: xc are the computational space
  // coordinates and on output xp are the corresponding physical space
  // coordinates.
  void (*mapc2p)(double t, const double *xc, double *xp, void *ctx);
  void *c2p_ctx; // Context for mapc2p function.

  // Pointer to bfield function.
  void (*bfield_func)(double t, const double *xc, double *xp, void *ctx);
  void *bfield_ctx; // Context for bfield function.

  double world[3]; // Extra computational coordinates for cases with reduced dimensionality.

  bool has_LCFS; // Whether the geometry has a last closed flux surface (LCFS).
  double x_LCFS; // x coordinate of the LCFS.

  struct gkyl_gyrokinetic_core_parallel_bcs
    core_parallel_bcs; // BCs info in closed flux surface region.

  struct gkyl_tok_geo_grid_inp
    tok_grid_info; // Context for tokamak geometry with computational domain info.
  struct gkyl_mirror_geo_grid_inp
    mirror_grid_info; // Context for mirror geometry with computational domain info.
  struct gkyl_gen_miller_eqdsk_inp miller_grid_info; // Context for Miller geometry.

  struct gkyl_position_map_inp position_map_info; // Position map object.

  struct gkyl_efit_inp efit_info; // Context with RZ data such as efit file for a tokamak or mirror.

  // Optional function to return the gk_geometry pointer to the user,
  // so they can use it or store it in their context.
  void (*set_gk_geometry)(const struct gk_geometry *geo, void *ctx);
  void *set_gk_geometry_ctx;
};

// Parameters for species radiation.
struct gkyl_gyrokinetic_radiation {
  enum gkyl_radiation_id radiation_id; // Type of radiation.

  int num_cross_collisions; // Number of species to cross-collide with.
  char collide_with[2 * GKYL_MAX_SPECIES][128]; // Names of species to cross collide with.

  int atomic_Z[2 * GKYL_MAX_SPECIES]; // Z of element for desired fit information.
  int charge_state[2 * GKYL_MAX_SPECIES]; // Charge state of element for desired fit information.
  int num_of_densities[GKYL_MAX_RAD_DENSITIES]; // Max number of densities to use per charge state

  // Reference, max and min electron densities to specify range of density fits
  // (when more than 1 density).
  double reference_ne, max_ne, min_ne;

  enum gkyl_te_min_model te_min_model; // How the radiation is turned off (constant or varying Te).
  double Te_min; // Minimum temperature (in J) at which to stop radiating.

  bool write_diagnostics; // Whether to write diagnostics.
};

struct gkyl_gyrokinetic_react_type {
  enum gkyl_react_id react_id; // What type of reaction (ionization, charge exchange, recombination).
  enum gkyl_react_self_type type_self; // What is the role of species in this reaction.
  enum gkyl_ion_type ion_id; // What type of ion is reacting.
  char elc_nm[128]; // Names of electron species in reaction.
  char ion_nm[128]; // Name of ion species in reaction.
  char donor_nm[128]; // Name of donor species in reaction.
  char recvr_nm[128]; // Name of receiver species in reaction.
  char partner_nm[128]; // Name of neut species in cx reaction.
  int charge_state; // Charge state of species in reaction.
  double ion_mass; // Mass of ion in reaction.
  double elc_mass; // Mass of electron in reaction.
  double partner_mass; // Mass of neutral in cx reaction.
  double vt_sq_ion_min;
  double vt_sq_partner_min;
};

// Parameters for species reaction
struct gkyl_gyrokinetic_react {
  int num_react; // number of reactions
  // 3 types of reactions supported currently
  // Ionization, Charge exchange, and Recombination
  // GKYL_MAX_SPECIES number of reactions supported per species (8 different reactions)
  struct gkyl_gyrokinetic_react_type react_type[GKYL_MAX_REACT];
  bool write_diagnostics; // Whether to write diagnostics.
};

// Types of scaling operations for a species.
enum gkyl_gk_species_scaling_type {
  GKYL_GK_SPECIES_SCALING_NONE = 0, // No scaling.
  GKYL_GK_SPECIES_SCALING_RECYCLING_IZ_BALANCE, // Balance between recycling and ionization.
  GKYL_GK_SPECIES_SCALING_FIXED_FRACTION, // Maintains fixed fraction relative to another species.
  GKYL_GK_SPECIES_SCALING_BOLTZMANN, // n_e = n_ref*exp(-q_e*(phi-phi_ref)/T_e0), with prescribed T_e0.
  GKYL_GK_SPECIES_SCALING_ADIABATIC // Adiabatic response for core simulations.
};

// Input parameters for scaling a species every time step.
struct gkyl_gyrokinetic_scaling_inp {
  enum gkyl_gk_species_scaling_type type; // Type of scaling operation.

  // Info for GKYL_GK_SPECIES_SCALING_RECYCLING_IZ_BALANCE.
  int num_boundaries; // Number of boundaries.
  int boundaries_dir[GKYL_MAX_CDIM * 2]; // Direction of boundaries.
  enum gkyl_edge_loc boundaries_edge[GKYL_MAX_CDIM * 2]; // Edge of boundaries.
  char impacting_ion_name[128]; // Name of impacting species.
  enum gkyl_ion_type impacting_ion_id; // Type of impacting ion.
  char electron_name[128]; // Name of electron species.
  double recycling_coeff; // Recycling coefficient.

  // Info for GKYL_GK_SPECIES_SCALING_FIXED_FRACTION.
  char ref_species_name[128]; // Name of reference species.
  double fixed_fraction; // Fraction of reference species density.

  bool write_diagnostics; // Whether to write diagnostics.
};

// Parameters in FLR effects.
struct gkyl_gyrokinetic_flr {
  enum gkyl_gk_flr_type type;
  double Tperp; // Perp temperature used to evaluate gyroradius.
  double bmag; // Magnetic field used to evaluate gyroradius. If not provided
  // it'll use B in the center of the domain.
};

struct gkyl_gyrokinetic_correct_inp {
  bool correct_all_moms; // boolean if we are correcting all the moments or only density
  double iter_eps; // error tolerance for moment fixes (density is always exact)
  int max_iter; // maximum number of iteration
  bool use_last_converged; // Boolean for if we are using the results of the iterative scheme
  // *even if* the scheme fails to converge.
};

enum gkyl_gyrokinetic_positivity_type {
  GKYL_GK_POSITIVITY_NONE = 0, // Do not enforce positivity (default).
  GKYL_GK_POSITIVITY_SHIFT, // Shift f to zero if <0 at Gauss-Legendre nodes.
  GKYL_GK_POSITIVITY_MRS_LIMITER // Use the More-Rossmanith-Seal limiter, and shift when needed.
};

struct gkyl_gyrokinetic_positivity {
  enum gkyl_gyrokinetic_positivity_type type; // Type of positivity enforcement algorithm.
  bool
    quasineutrality_rescale; // Whether to rescale this species to enforce quasineutrality in the simulation.
  bool write_diagnostics; // Whether to output diagnostics.
  // For charged kinetic species, apply bounded velocity-space drags after the
  // shift and density rescaling to remove parallel and perpendicular energy
  // injection independently in each configuration cell (Shi 2017, Sec. 2.4).
  bool energy_drag;
};

enum gkyl_gyrokinetic_damping_type {
  GKYL_GK_DAMPING_NONE = 0,
  GKYL_GK_DAMPING_USER_INPUT,
  GKYL_GK_DAMPING_LOW_PASS_FILTER
};

struct gkyl_gyrokinetic_damping {
  // Add a damping term to the RHS of the gyrokinetic equation
  //   df/dt = - rate(z) * f
  // with the function rate(z) being:
  //   - a function given by the user (type = GKYL_GK_DAMPING_USER_INPUT).
  //   Alternativly, a low-pass filter can be applied (type = GKYL_GK_DAMPING_LOW_PASS_FILTER), which projects f to a lower-dimensional function fbar(z) and applies the damping as df/dt = - rate(z) * (f - fbar).
  // The filtered state evolves as dfbar/dt = rate * (P f - fbar), where P
  // selects the chosen fbar basis. The time-rate multiplier scales both
  // derivatives equally, preserving the filter exchange in the shared modes.
  enum gkyl_gyrokinetic_damping_type type;

  double rate_const;
  void (*rate_profile)(double t, const double *xn, double *fout, void *ctx);
  void *rate_profile_ctx; // Context for rate_profile function.
  int num_quad; // Number of quadrature points in each direction to use in projecting the rate.
  bool write_rate; // Whether to write damping-rate diagnostics.
  bool write_fbar; // For low-pass filter damping, write fbar diagnostics each output frame.
  bool cellwise_const; // For low-pass filter damping, whether fbar uses a single value per cell.
  // Preserve fbar across runtime resets, including while damping is disabled.
  // Basis changes preserve shared modes: expanding p0 zeros higher modes;
  // reducing to p0 discards higher modes.
  bool do_not_reset_fbar;
};

// Types of df/dt multipliers: M(x,v,t) modifies df/dt -> M * df/dt.
enum gkyl_gyrokinetic_fdot_multiplier_type {
  GKYL_GK_FDOT_MULTIPLIER_NONE = 0, // No multiplier applied.
  GKYL_GK_FDOT_MULTIPLIER_USER_INPUT, // User-provided static profile M(z) via function pointer.
  GKYL_GK_FDOT_MULTIPLIER_LOSS_CONE, // M=1 in confined region, M=0 in the loss cone.
  GKYL_GK_FDOT_MULTIPLIER_CONSTANT, // Dilates time by a fixed constant, time_dilation_scale_const.
  GKYL_GK_FDOT_MULTIPLIER_FIXED_DT, // dt floor from user-specified cfl_dt_min_value.
  GKYL_GK_FDOT_MULTIPLIER_FIXED_FACTOR_TIMES_OMEGA_MAX, // dt floor from user-specified factor times maximum characteristic frequency. Specify cfl_factor_times_omega_max.
  GKYL_GK_FDOT_MULTIPLIER_FIXED_DT_OMEGAH, // dt floor from omega_H, an electrostatic GK wave.
  GKYL_GK_FDOT_MULTIPLIER_DT_SET_BY_SPECIES, // Set the dt floor based on the dt from another species.
  GKYL_GK_FDOT_MULTIPLIER_MASK_F_THRESHOLD, // Dilates time in cells where |J_tot*f| < threshold. Specify f_threshold
  GKYL_GK_FDOT_MULTIPLIER_MASK_F_FRAC_LOCAL, // Dilates time in cells where |J_tot*f| < threshold * local_max. Spatially dependent mask. Specify f_threshold
  GKYL_GK_FDOT_MULTIPLIER_MASK_F_FRAC_GLOBAL // Dilates time in cells where |J_tot*f| < threshold * global_max. Specify f_threshold
};

// Input parameters for a single component of the df/dt multiplier chain.
struct gkyl_gyrokinetic_fdot_multiplier_comp {
  enum gkyl_gyrokinetic_fdot_multiplier_type type; // Type of multiplier (see enum comments above).

  // For USER_INPUT type: function pointer defining M(z).
  void (*profile)(double t, const double *xn, double *fout, void *ctx);
  void *profile_ctx;

  bool is_static; // Default false. If true, freeze this component at its first CFL evaluation.
  bool cellwise_const; // If true, multiplier is constant within each cell (p=0 basis).
  bool write_diagnostics; // If true, write multiplier array to file.

  // Parameters for time dilation types (FIXED_DT, MASK_F_*):
  double cfl_dt_min_value; // For FIXED_DT: the minimum allowed dt value.
  double f_threshold; // For MASK_F_* types: absolute value (THRESHOLD)
  // or fraction 0-1 (FRAC_LOCAL, FRAC_GLOBAL).
  double
    time_dilation_scale_const; // A constant which multiplies all of fdot and cfl to dilate time. Small number (0,1] so that dt *= 1/time_dilation_scale_const
  double
    cfl_factor_times_omega_max; // For FIXED_FACTOR_TIMES_OMEGA_MAX: the factor multiplied by the maximum characteristic frequency to get the minimum dt value.

  char dt_set_by_species
    [32]; // For DT_SET_BY_SPECIES: the name of the species whose dt we are using to set the maximum dt for this species. e.g. "elc"
};

// Parameters for a chain of df/dt multipliers. Components are applied in order.
struct gkyl_gyrokinetic_fdot_multiplier {
  int num_multipliers;
  struct gkyl_gyrokinetic_fdot_multiplier_comp multiplier[GKYL_MAX_FDOT_MUL];
};

// Parameters for collisionless terms.
struct gkyl_gyrokinetic_collisionless {
  enum gkyl_gk_collisionless_type type; // Type of collisionless terms.
  bool write_diagnostics; // Whether to output diagnostics.
  double scale_factor; // Factor multiplying collisionless terms (should be > 0).
  // Passive advection speeds in x, y, z (for GKYL_GK_COLLISIONLESS_PASSIVE).
  // Assumes no advection/dependence on vpar/mu. Should return cdim values.
  evalf_t passive_speeds;
  void *passive_speeds_ctx; // Context for passive_speeds.
  // Gyrokinetic species only: multiply the collisionless RHS and CFL rate after scale_factor.
  // Collisions and sources are unaffected. An empty chain leaves the update unchanged.
  struct gkyl_gyrokinetic_fdot_multiplier time_rate_multiplier;
};

// Parameters for gk species.
struct gkyl_gyrokinetic_species {
  char name[128]; // Species name.

  double charge, mass; // Charge and mass.
  int vdim; // Velocity-space dimensions; ignored for fluid species, which always assume 2.
  double lower[GKYL_MAX_VDIM], upper[GKYL_MAX_VDIM]; // Lower, upper bounds of velocity-space.
  int cells[GKYL_MAX_VDIM]; // Velocity-space cells; cells[0]==0 selects fluid.

  struct gkyl_mapc2p_inp mapc2p;

  bool is_static; // Set to true if species does not change in time.

  struct gkyl_gyrokinetic_positivity positivity; // Positivity enforcement options.

  // Initial conditions using projection routine.
  struct gkyl_gyrokinetic_projection projection;
  // Initial conditions from a file.
  struct gkyl_gyrokinetic_ic_import init_from_file;

  // Ordered list of phase-space fields multiplying df/dt.
  struct gkyl_gyrokinetic_fdot_multiplier time_rate_multiplier;

  double polarization_density; // Density factor in LHS of quasineutrality eqn.

  // Whether to scale the density using a polarization solve
  bool scale_with_polarization;

  int num_diag_moments; // number of diagnostic moments
  enum gkyl_distribution_moments diag_moments[GKYL_F_MOMENT_COUNT]; // list of diagnostic moments
  int num_integrated_diag_moments; // Number of integrated diagnostic moments.
  enum gkyl_distribution_moments
    integrated_diag_moments[GKYL_F_MOMENT_COUNT]; // List of integrated diagnostic moments.
  int num_time_rate_diagnostics; // Number of time-rate diagnostics.
  enum gkyl_gyrokinetic_time_rate_diagnostic
    time_rate_diagnostics[GKYL_GK_TIME_RATE_DIAGNOSTIC_NUM]; // List of time-rate diagnostics.
  int num_balance_diags; // Number of balance diagnostics.
  enum gkyl_gyrokinetic_balance_diag
    balance_diags[GKYL_GK_BALANCE_COUNT]; // List of balance diagnostics.
  bool write_omega_cfl; // Whether to ouput dt diagnostic for the CFL constraint.
  // Write <app>-<species>_frequencies.gkyl at integrated diagnostic times
  // for evolving species. Components: omega_H_max, transit_therm, transit_max,
  // transit_min, omega_d_therm (thermal magnetic drift), and nu_max (collisions), in 1/s.
  // File metadata defines scales and reductions for each component.
  // Reductions are within each block in multiblock runs.
  bool frequency_diagnostics;

  struct gkyl_gyrokinetic_collisionless collisionless; // Collisionless terms.

  struct gkyl_gyrokinetic_orbit_average orbit_average; // Implicit frozen-field OAP operator.

  struct gkyl_gyrokinetic_flr flr; // Options for FLR effects.

  // Diagnostics of the fluxes of f at position-space boundaries.
  struct gkyl_phase_diagnostics_inp boundary_flux_diagnostics;

  // Input quantities used by LTE (local thermodynamic equilibrium, or Maxwellian) projection
  // This projection operator is used by BGK collisions and all reactions.
  struct gkyl_gyrokinetic_correct_inp correct;

  // Elastic collisions.
  struct gkyl_gyrokinetic_collisions collisions;

  // Source of particles/momentum/energy.
  struct gkyl_gyrokinetic_source source;

  // A damping term -rate*f on RHS.
  struct gkyl_gyrokinetic_damping damping;

  // Anomalous diffusion.
  struct gkyl_gyrokinetic_anomalous_diffusion anomalous_diffusion;

  // BGK source.
  struct gkyl_gyrokinetic_source_bgk source_bgk;

  // Line radiation.
  struct gkyl_gyrokinetic_radiation radiation;

  // Reactions between plasma species.
  struct gkyl_gyrokinetic_react react;
  // Reactions with neutral species.
  struct gkyl_gyrokinetic_react react_neut;

  // Inputs to operation that scales the species every time step.
  struct gkyl_gyrokinetic_scaling_inp scaling;

  // Boundary conditions.
  struct gkyl_gyrokinetic_bc bcs[2 * GKYL_MAX_CDIM];
};

// Parameters for neutral species.
struct gkyl_gyrokinetic_neut_species {
  char name[128]; // Species name.

  double mass; // Mass.
  int vdim; // Velocity-space dimensions.
  double lower[GKYL_MAX_VDIM], upper[GKYL_MAX_VDIM]; // Lower, upper bounds of velocity-space.
  int cells[GKYL_MAX_VDIM]; // Velocity-space cells.

  struct gkyl_mapc2p_inp mapc2p;

  bool is_static; // Set to true if neutral species does not change in time.

  struct gkyl_gyrokinetic_ic_import init_from_file;

  // Initial conditions using projection routine.
  struct gkyl_gyrokinetic_projection projection;

  bool time_rate_diagnostics; // Write integrated moments of df/dt.
  int num_balance_diags; // Number of particle/energy balance diagnostics.
  enum gkyl_gyrokinetic_balance_diag balance_diags[GKYL_GK_BALANCE_COUNT];

  int num_diag_moments; // Number of diagnostic moments.
  enum gkyl_distribution_moments diag_moments[GKYL_F_MOMENT_COUNT]; // List of diagnostic moments.

  struct gkyl_gyrokinetic_collisionless collisionless; // Collisionless terms.

  // Diagnostics of the fluxes of f at position-space boundaries.
  struct gkyl_phase_diagnostics_inp boundary_flux_diagnostics;

  // Input quantities used by LTE (local thermodynamic equilibrium, or Maxwellian) projection
  // This projection operator is used by BGK collisions and all reactions.
  struct gkyl_gyrokinetic_correct_inp correct;

  // Elastic collisions.
  struct gkyl_gyrokinetic_collisions collisions;

  // Source of particles/momentum/energy.
  struct gkyl_gyrokinetic_source source;

  // Reactions with plasma species.
  struct gkyl_gyrokinetic_react react_neut;

  // Boundary conditions.
  struct gkyl_gyrokinetic_bc bcs[2 * GKYL_MAX_CDIM];

  double gas_gamma; // Adiabatic index (fluid neutrals).

  // Inputs to operation that scales the species every time step.
  struct gkyl_gyrokinetic_scaling_inp scaling;
};

// Parameter for gk field.
struct gkyl_gyrokinetic_field {
  enum gkyl_gkfield_id gkfield_id;
  bool is_static; // =true field does not change in time.
  bool zero_init_field; // =true doesn't compute the initial field.

  double polarization_bmag; // B factor in the polarization density.
  double kperpSq; // kperp^2 parameter for 1D field equations

  // Boltzmann fallback parameters when no species uses SCALING_BOLTZMANN.
  double electron_mass, electron_charge, electron_temp;

  struct gkyl_gyrokinetic_bc poisson_bcs[2 * GKYL_MAX_CDIM];

  bool time_rate_diagnostics; // Writes the time rate of change of field energy.

  // Initial potential used to compute the total polarization density.
  void (*polarization_potential)(double t, const double *xn, double *out, void *ctx);
  void *polarization_potential_ctx;
  struct gkyl_gyrokinetic_ic_import polarization_potential_import;

  // Interface to read a potential from file.
  struct gkyl_gyrokinetic_ic_import init_from_file;

  // Profile for the field at t=0.
  void (*init_field_profile)(double t, const double *xn, double *out, void *ctx);
  void *init_field_profile_ctx;

  struct gkyl_poisson_bias_line_list *bias_line_list; // Biased lines constraining the solution.
};

struct gkyl_gyrokinetic_eirene {
  char input_data_path[128]; // Path to EIRENE data
  char output_data_path[128]; // Path to EIRENE data
  double injection_time[GKYL_MAX_SPECIES]; // Injection time for each species
  double damping_factor[GKYL_MAX_SPECIES]; // Damping Factor
  double core_coll_factor[GKYL_MAX_SPECIES]; // core rate is increased by this factor
  int num_coupling_species; // number of species to couple
  char coupling_species[GKYL_MAX_SPECIES][128]; // Names of species to couple
};

// Additional metadata users can provide. Output files automatically include the
// original key names in input_metadata_keys. Duplicate keys, including collisions
// with Gkeyll metadata, are rejected when lists are combined or serialized.
// input_metadata_keys and is_multib are reserved for internal application use.
struct gkyl_gyrokinetic_metadata_inp {
  struct gkyl_msgpack_map_elem *attributes; // List of metadata elements to add to output files.
  int num_attributes; // Number of attributes.
};

// Top-level app parameters
struct gkyl_gk {
  char name[128]; // Name of app: used as output prefix. Should not end in _b#.

  int cdim; // Configuration-space dimensions.
  double lower[3], upper[3]; // Lower, upper bounds of config-space.
  int cells[3]; // Config-space cells.
  int poly_order; // Polynomial order.
  enum gkyl_basis_type basis_type; // Type of basis functions to use.

  struct gkyl_gyrokinetic_geometry geometry; // Geometry input struct.

  double cfl_frac; // CFL fraction to use (default 1.0).
  double cfl_frac_omegaH; // CFL fraction used for the omega_H dt (default 1.0).

  // App level diagnostics.
  struct gkyl_phase_diagnostics_inp diagnostics;

  int num_periodic_dir; // Number of periodic directions.
  int periodic_dirs[3]; // List of periodic directions.

  int num_species; // Number of species.
  struct gkyl_gyrokinetic_species species[GKYL_MAX_SPECIES]; // Species objects.

  int num_neut_species; // Number of species.
  struct gkyl_gyrokinetic_neut_species neut_species[GKYL_MAX_SPECIES]; // Species objects.

  struct gkyl_gyrokinetic_field field; // Field object.

  struct gkyl_gyrokinetic_eirene eirene; // EIRENE input

  struct gkyl_app_parallelism_inp parallelism; // Parallelism-related inputs.

  struct gkyl_gyrokinetic_metadata_inp metadata; // Optional metadata for output files.
};

// Simulation statistics
struct gkyl_gyrokinetic_stat {
  bool use_gpu; // did this sim use GPU?

  long nup; // calls to update
  long nfeuler; // calls to forward-Euler method

  long nstage_2_fail; // number of failed RK stage-2s
  long nstage_3_fail; // number of failed RK stage-3s

  double stage_2_dt_diff[2]; // [min,max] rel-diff for stage-2 failure
  double stage_3_dt_diff[2]; // [min,max] rel-diff for stage-3 failure

  double init_species_tm; // time to initialize all species
  double init_neut_species_tm; // time to initialize all neutral species

  double time_loop_tm; // time for simulation (not including ICs)
  double fwd_euler_tm; // Time for forward euler
  double fwd_euler_step_f_tm; // Time spent on fwd euler step_f.
  double dfdt_dt_reduce_tm; // Time spent on fwd euler dt reduction.

  double
    species_collisionless_tm; // Time to compute species collisionless RHS (alpha already computed).
  double species_gyroavg_tm; // Time to compute species collisionless RHS.
  double
    species_lte_tm; // total time for species LTE (local thermodynamic equilibrium) projection updater
  double species_bflux_calc_tm; // Time for species boundary flux calculation.
  double species_bflux_moms_tm; // Time for species boundary flux moments.
  double species_coll_mom_tm; // time needed to compute various moments needed in collisions
  double species_coll_tm; // total time for collision updater (excluded moments)
  double species_damp_tm; // Time to accumulate species damping onto RHS.
  double species_fdot_mult_tm; // Time spent on the df/dt multiplier.
  double species_diffusion_tm; // Time to compute species diffusion term.
  double species_rad_mom_tm; // total time to compute various moments needed in radiation operator
  double species_rad_tm; // total time for radiation operator
  double species_react_mom_tm; // total time to compute various moments needed in reactions
  double species_react_tm; // total time for reactions updaters
  double species_src_tm; // Time to accumulate species source onto RHS.
  double species_source_bgk_tm; // Time to compute bgk source term RHS.
  double species_omega_cfl_tm; // time spent in all-reduce for omega-cfl

  double neut_species_collisionless_tm; // Time to compute neutral species collisionless RHS.
  double
    neut_species_lte_tm; // total time for neutral species LTE (local thermodynamic equilibrium) projection updater
  double neut_species_bflux_calc_tm; // Time for neutral species boundary flux calculation.
  double neut_species_bflux_moms_tm; // Time for neutral species boundary flux moments.
  double neut_species_coll_tm; // total time for neutral self-collisions updater (excluded moments)
  double
    neut_species_coll_mom_tm; // time needed to compute various moments needed in neutral self-collisions
  double
    neut_species_react_mom_tm; // total time to compute various moments needed in neutral reactions
  double neut_species_react_tm; // total time for neutral reactions updaters
  double neut_species_src_tm; // Time to accumulate neutral species source onto RHS.
  double neut_species_omega_cfl_tm; // time spent in all-reduce for omega-cfl for neutrals

  double time_rate_diags_tm; // Time spent on time rate of change diagnostics.
  double fdot_tm; // Time spent on computing \dot{f} diagnostics.
  double phidot_tm; // Time spent on computing \dot{phi} diagnostics.

  double field_tm; // Time to compute fields.
  double field_phi_rhs_tm; // Time spent on poisson eqn RHS.
  double field_phi_solve_tm; // Time spent to solve poisson eqn.

  double bc_tm; // Time to compute BCs.
  double species_bc_tm; // Time to compute species BCs.
  double neut_species_bc_tm; // Time to compute neutral species BCs.

  double time_stepper_arithmetic_tm; // Time spent on arithmetic ops in time stepper.

  double pos_shift_tm; // Time spent on positivity shift.
  double species_pos_shift_tm; // Time spent on species positivity shift.
  double neut_species_pos_shift_tm; // Time spent on neutral species positivity shift.
  double pos_shift_quasineut_tm; // Time spent on positivity shift quasineutrality.

  // Group timers: additions of several of the above timers.
  double fwd_euler_sum_tm;
  double field_sum_tm;
  double bc_sum_tm;
  double time_rate_diags_sum_tm;
  double pos_shift_sum_tm;
  double time_stepper_sum_tm;
  double io_sum_tm;

  double species_io_tm; // Time to write the species distribution.
  double species_diag_calc_tm; // Time to compute species diagnostics.
  double species_diag_io_tm; // Time to write species diagnostics.

  double neut_species_io_tm; // Time to write the neutral species distribution.
  double neut_species_diag_calc_tm; // Time to compute neutral species diagnostics.
  double neut_species_diag_io_tm; // Time to write neutral species diagnostics.

  double field_io_tm; // Time to write the fields.
  double field_diag_calc_tm; // Time to compute field diagnostics.
  double field_diag_io_tm; // Time to write field diagnostics.

  double app_io_tm; // Time to write common diagnostics.
  double io_tm; // Time to write common diagnostics.

  long
    n_iter_corr[GKYL_MAX_SPECIES]; // total number of iterations used to correct species LTE projection
  long num_corr
    [GKYL_MAX_SPECIES]; // total number of times correction updater for species LTE projection is called
  long neut_n_iter_corr
    [GKYL_MAX_SPECIES]; // total number of iterations used to correct neutral species LTE projection
  long neut_num_corr
    [GKYL_MAX_SPECIES]; // total number of times correction updater for neutral species LTE projection is called

  long n_species_omega_cfl; // number of times CFL-omega all-reduce is called
  long n_mom; // total number of calls to moment updater routines
  long n_diag; // total number of calls to diagnostics
  long n_io; // number of calls to IO
  long n_diag_io; // number of calls to IO for diagnostics

  long n_neut_species_omega_cfl; // number of times CFL-omega all-reduce is called for neutrals
  long n_neut_mom; // total number of calls to neutrals moment updater routines
  long n_neut_diag; // total number of calls to diagnostics for neutral species
  long n_neut_io; // number of calls to IO for neutral species
  long n_neut_diag_io; // number of calls to IO for neutral species diagnostics

  long n_field_diag; // total number of calls to diagnostics for field
  long n_field_io; // number of calls to IO for field
  long n_field_diag_io; // number of calls to IO for field diagnostics
};

// Object representing gk app
typedef struct gkyl_gyrokinetic_app gkyl_gyrokinetic_app;

/**
 * Construct a new gk app.
 *
 * @param gk App inputs. See struct docs. All struct params MUST be
 *     initialized
 * @return New gk app object.
 */
gkyl_gyrokinetic_app *gkyl_gyrokinetic_app_new(struct gkyl_gk *gk);

/**
 * Construct a new gk app (geometry only).
 *
 * @param gk App inputs. See struct docs. All struct params MUST be
 *     initialized
 * @return New gk app object.
 */
gkyl_gyrokinetic_app *gkyl_gyrokinetic_app_new_geom(struct gkyl_gk *gk);

/**
 * Initialize species and field by projecting initial conditions on
 * basis functions.
 *
 * @param app App object.
 * @param t0 Time for initial conditions.
 */
void gkyl_gyrokinetic_app_apply_ic(gkyl_gyrokinetic_app *app, double t0);

/**
 * Write geometry file.
 *
 * @param app App object.
 */
void gkyl_gyrokinetic_app_write_geometry(
  gkyl_gyrokinetic_app *app, struct gkyl_gk_geometry_inp *geometry_inp
);

/**
 * Write field data to file.
 * 
 * @param app App object.
 * @param tm Time-stamp.
 * @param frame Frame number.
 */
void gkyl_gyrokinetic_app_write_field(gkyl_gyrokinetic_app *app, double tm, int frame);

/**
 * Calculate integrated field energy
 *
 * @param tm Time at which integrated diagnostic are to be computed
 * @param app App object.
 */
void gkyl_gyrokinetic_app_calc_field_energy(gkyl_gyrokinetic_app *app, double tm);

/**
 * Write field energy to file. Field energy data is appended to the
 * same file.
 * 
 * @param app App object.
 */
void gkyl_gyrokinetic_app_write_field_energy(gkyl_gyrokinetic_app *app);

/**
 * Write eirene data to file.
 * 
 * @param app App object.
 * @param tm Time-stamp.
 * @param frame Frame number.
 */
void gkyl_gyrokinetic_app_write_eirene_diagnostics(gkyl_gyrokinetic_app *app, double tm, int frame);

/**
 * Calculate eirene integrated diagnostics.
 * 
 * @param app App object.
 * @param tm Time-stamp.
 */
void gkyl_gyrokinetic_app_calc_eirene_integrated_diagnostics(gkyl_gyrokinetic_app *app, double tm);

/**
 * Write eirene integrated diagnostics.
 * 
 * @param app App object.
 */
void gkyl_gyrokinetic_app_write_eirene_integrated_diagnostics(gkyl_gyrokinetic_app *app);

/**
 * Write species data to file.
 * 
 * @param app App object.
 * @param sidx Index of species to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_species(gkyl_gyrokinetic_app *app, int sidx, double tm, int frame);

/**
 * Write neutral species data to file.
 * 
 * @param app App object.
 * @param sidx Index of neutral species to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_neut_species(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Write diagnostic moments for species to file.
 * 
 * @param app App object.
 * @param sidx Index of species whose moments to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_species_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Write diagnostic moments for neutral species to file.
 * 
 * @param app App object.
 * @param sidx Index of neutral species whose moments to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_neut_species_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Calculate integrated diagnostic moments for a plasma species.
 *
 * @param app App object.
 * @param sidx Index of species whose integrated moments to compute.
 * @param tm Time at which integrated diagnostics are to be computed
 */
void gkyl_gyrokinetic_app_calc_species_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm
);

/**
 * Calculate integrated diagnostic moments for a neutral species.
 *
 * @param app App object.
 * @param sidx Index of neutral species whose integrated moments to compute.
 * @param tm Time at which integrated diagnostics are to be computed
 */
void gkyl_gyrokinetic_app_calc_neut_species_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm
);

/**
 * Calculate the L2 norm of a plasma species.
 *
 * @param app App object.
 * @param sidx Index of species whose L2 norm to compute.
 * @param tm Time at which L2 norm is to be computed.
 */
void gkyl_gyrokinetic_app_calc_species_L2norm(gkyl_gyrokinetic_app *app, int sidx, double tm);

/**
 * Calculate integrated diagnostic moments of the boundary fluxes for a plasma species.
 *
 * @param app App object.
 * @param sidx Index of species whose integrated moments to compute.
 * @param tm Time at which integrated diagnostics are to be computed
 */
void gkyl_gyrokinetic_app_calc_species_boundary_flux_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm
);

/**
 * Calculate integrated diagnostic moments of the boundary fluxes for a neutral species.
 *
 * @param app App object.
 * @param sidx Index of species whose integrated moments to compute.
 * @param tm Time at which integrated diagnostics are to be computed
 */
void gkyl_gyrokinetic_app_calc_neut_species_boundary_flux_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm
);

/**
 * Write integrated diagnostic moments for charged species to file. Integrated
 * moments are appended to the same file.
 * 
 * @param app App object.
 * @param sidx Index of species whose integrated moments to write.
 */
void gkyl_gyrokinetic_app_write_species_integrated_mom(gkyl_gyrokinetic_app *app, int sidx);

/**
 * Compute the moment balance of a plasma species from its integrated moment diagnostics.
 *
 * @param app App object.
 * @param sidx Index of species whose balance to compute.
 * @param tm Time at which integrated diagnostics are to be computed
 * @param dt Last time step taken (<= 0 if none, e.g. at the initial time).
 */
void gkyl_gyrokinetic_app_calc_species_balance(
  gkyl_gyrokinetic_app *app, int sidx, double tm, double dt
);

/**
 * Write the balance diagnostic of a plasma species to file.
 *
 * @param app App object.
 * @param sidx Index of species whose balance to write.
 */
void gkyl_gyrokinetic_app_write_species_balance(gkyl_gyrokinetic_app *app, int sidx);

/**
 * Calculate neutral balances after its integrated moments, sources and boundary fluxes.
 *
 * @param app App object.
 * @param sidx Neutral species index.
 * @param tm Current simulation time.
 * @param dt Last accepted step size (zero at initialization).
 */
void gkyl_gyrokinetic_app_calc_neut_species_balance(
  gkyl_gyrokinetic_app *app, int sidx, double tm, double dt
);

/**
 * Write and clear buffered neutral balance diagnostics.
 *
 * @param app App object.
 * @param sidx Neutral species index.
 */
void gkyl_gyrokinetic_app_write_neut_species_balance(gkyl_gyrokinetic_app *app, int sidx);

/**
 * Compute the balance diagnostics including all species and fields.
 *
 * @param app App object.
 * @param tm Time at which integrated diagnostics are to be computed
 * @param dt Last time step taken (<= 0 if none, e.g. at the initial time).
 */
void gkyl_gyrokinetic_app_calc_balance(gkyl_gyrokinetic_app *app, double tm, double dt);

/**
 * Write the balance diagnostics summed over species to file. Appended to the
 * same file after the first write.
 *
 * @param app App object.
 */
void gkyl_gyrokinetic_app_write_balance(gkyl_gyrokinetic_app *app);

/**
 * Write neutral integrated moments to <app>-<species>_integrated_<moment>.gkyl,
 * and optional rates with the fdot_ prefix. Subsequent writes append. A restart
 * creates a named file if absent, leaving legacy _integrated_moms files untouched.
 * 
 * @param app App object.
 * @param sidx Index of neutral species whose integrated moments to write.
 */
void gkyl_gyrokinetic_app_write_neut_species_integrated_mom(gkyl_gyrokinetic_app *app, int sidx);

/**
 * Write the L2 norm of a charged species to file. Subsequent calculations of
 * L2 norm are appended to the same file.
 * 
 * @param app App object.
 * @param sidx Index of species whose L2 norm to write out.
 */
void gkyl_gyrokinetic_app_write_species_L2norm(gkyl_gyrokinetic_app *app, int sidx);

/**
 * Write integrated diagnostic moments of the boundary fluxes for charged
 * species to file. Integrated moments are appended to the same file.
 * 
 * @param app App object.
 * @param sidx Index of species whose integrated moments to write.
 */
void gkyl_gyrokinetic_app_write_species_boundary_flux_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx
);

/**
 * Write integrated diagnostic moments of the boundary fluxes for neutral
 * species to file. Integrated moments are appended to the same file.
 * 
 * @param app App object.
 * @param sidx Index of species whose integrated moments to write.
 */
void gkyl_gyrokinetic_app_write_neut_species_boundary_flux_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx
);

/**
 * Write species source to file.
 * 
 * @param app App object.
 * @param sidx Index of species whose source to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_species_source(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Write neutral species source to file.
 * 
 * @param app App object.
 * @param sidx Index of neutral species whose source to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_neut_species_source(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Write diagnostic moments for species source to file.
 * 
 * @param app App object.
 * @param sidx Index of species whose source moments to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_species_source_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Write diagnostic moments for neutral species source to file.
 * 
 * @param app App object.
 * @param sidx Index of neutral species whose source moments to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_neut_species_source_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Calculate integrated diagnostic moments for a plasma species source.
 *
 * @param app App object.
 * @param sidx Index of species whose integrated moments to write.
 * @param tm Time at which integrated diagnostics are to be computed
 */
void gkyl_gyrokinetic_app_calc_species_source_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm
);

/**
 * Calculate integrated diagnostic moments for a neutral species source.
 *
 * @param app App object.
 * @param sidx Index of neutral species whose integrated moments to write.
 * @param tm Time at which integrated diagnostics are to be computed
 */
void gkyl_gyrokinetic_app_calc_neut_species_source_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm
);

/**
 * Calculate integrated diagnostic moments for a plasma species BGK source.
 *
 * @param app App object.
 * @param sidx Index of species whose integrated moments to write.
 * @param tm Time at which integrated diagnostics are to be computed
 */
void gkyl_gyrokinetic_app_calc_species_source_bgk_integrated_diagnostics(
  gkyl_gyrokinetic_app *app, int sidx, double tm
);

/**
 * Write integrated diagnostic moments for charged species source to file. Integrated
 * moments are appended to the same file.
 * 
 * @param app App object.
 * @param sidx Index of species whose source integrated moments to write.
 */
void gkyl_gyrokinetic_app_write_species_source_integrated_mom(gkyl_gyrokinetic_app *app, int sidx);

/**
 * Write integrated diagnostic moments for charged species BGK source to file. Integrated
 * moments are appended to the same file.
 * 
 * @param app App object.
 * @param sidx Index of species whose source integrated moments to write.
 */
void gkyl_gyrokinetic_app_write_species_source_bgk_integrated_diagnostics(
  gkyl_gyrokinetic_app *app, int sidx
);

/**
 * Write integrated diagnostic moments for neutral species source to file. Integrated
 * moments are appended to the same file.
 * 
 * @param app App object.
 * @param sidx Index of neutral species whose source integrated moments to write.
 */
void gkyl_gyrokinetic_app_write_neut_species_source_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx
);

/**
 * Write LBO collisional moments for species to file.
 * 
 * @param app App object.
 * @param sidx Index of species whose LBO moments to write.
 * @param tm Time-stamp.
 * @param frame Frame number.
 */
void gkyl_gyrokinetic_app_write_species_lbo_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Write BGK collisional moments for species to file.
 * 
 * @param app App object.
 * @param sidx Index of species to write.
 * @param tm Time-stamp.
 * @param frame Frame number.
 */
void gkyl_gyrokinetic_app_write_species_bgk_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Write species integrated correct Maxwellian status of the to file. 
 * Correct Maxwellian status is appended to the same file.
 * 
 * @param app App object.
 * @param sidx Index of species whose Maxwellian correction status to write.
 */
void gkyl_gyrokinetic_app_write_species_lte_max_corr_status(gkyl_gyrokinetic_app *app, int sidx);

/**
 * Write neutral species integrated correct Maxwellian status of the to file. 
 * Correct Maxwellian status is appended to the same file.
 * 
 * @param app App object.
 * @param sidx Index of neutral species whose Maxwellian correction status to write.
 */
void gkyl_gyrokinetic_app_write_neut_species_lte_max_corr_status(
  gkyl_gyrokinetic_app *app, int sidx
);

/**
 * Write radiation drag coefficients for species to file.
 * 
 * @param app App object.
 * @param sidx Index of species whose radiation drag coefficients to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_species_rad_drag(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Write radiation emissivity of each species that species sidx collides with
 * 
 * @param app App object.
 * @param sidx Index of species whose radiation emissivity to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_species_rad_emissivity(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Calculate integrated diagnostic moments of the radiation model.
 *
 * @param app App object.
 * @param sidx Index of species to whose radiation int moments to compute.
 * @param tm Time at which integrated diagnostics are to be computed
 */
void gkyl_gyrokinetic_app_calc_species_rad_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm
);

/**
 * Write integrated moments of radiation rhs for radiating species 
 * 
 * @param app App object.
 * @param sidx Index of species to whose radiation int moments to write.
 */
void gkyl_gyrokinetic_app_write_species_rad_integrated_mom(gkyl_gyrokinetic_app *app, int sidx);

/**
 * Write iz react rate coefficients for species to file.
 * 
 * @param app App object.
 * @param sidx Index of species to write.
 * @param ridx Index of reaction to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_species_iz_react(
  gkyl_gyrokinetic_app *app, int sidx, int ridx, double tm, int frame
);

/**
 * Write iz react rate coefficients for species to file.
 * 
 * @param app App object.
 * @param sidx Index of species to whose ionization diagnostics to write.
 * @param ridx Index of reaction to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_species_iz_react_neut(
  gkyl_gyrokinetic_app *app, int sidx, int ridx, double tm, int frame
);

/**
 * Write recomb react rate coefficients for species to file.
 * 
 * @param app App object.
 * @param sidx Index of species whose recombination diagnostics to write.
 * @param ridx Index of reaction to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_species_recomb_react(
  gkyl_gyrokinetic_app *app, int sidx, int ridx, double tm, int frame
);

/**
 * Write recomb react rate coefficients for species to file.
 * 
 * @param app App object.
 * @param sidx Index of species whose recombination diagnostics to write.
 * @param ridx Index of reaction to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_species_recomb_react_neut(
  gkyl_gyrokinetic_app *app, int sidx, int ridx, double tm, int frame
);

/**
 * Write the phase-space diagnostics for a charged species.
 * 
 * @param app App object.
 * @param sidx Index of species to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_species_phase(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Write the phase-space diagnostics for a neutral species.
 * 
 * @param app App object.
 * @param sidx Index of neutral species to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_neut_species_phase(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Write the conf-space diagnostics for a charged species.
 * 
 * @param app App object.
 * @param sidx Index of species to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_species_conf(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Write the conf-space diagnostics for a neutral species.
 * 
 * @param app App object.
 * @param sidx Index of neutral species to write.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_neut_species_conf(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
);

/**
 * Write diagnostic moments for all species (including sources) to file.
 * 
 * @param app App object.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_mom(gkyl_gyrokinetic_app *app, double tm, int frame);

/**
 * Calculate integrated diagnostic moments for all species (including sources),
 * and the balance diagnostics.
 *
 * @param app App object.
 * @param tm Time at which integrated diagnostics are to be computed
 * @param dt Last time step taken (<= 0 if none, e.g. at the initial time).
 */
void gkyl_gyrokinetic_app_calc_integrated_mom(gkyl_gyrokinetic_app *app, double tm, double dt);

/**
 * Calculate the L2 norm for all species.
 *
 * @param app App object.
 * @param tm Time at which L2 norms are to be computed.
 */
void gkyl_gyrokinetic_app_calc_L2norm(gkyl_gyrokinetic_app *app, double tm);

/**
 * Write integrated diagnostic moments for all species (including sources)
 * to file. Integrated moments are appended to the same file.
 * 
 * @param app App object.
 */
void gkyl_gyrokinetic_app_write_integrated_mom(gkyl_gyrokinetic_app *app);

/**
 * Write the L2 norm for all species (including sources)
 * to file. L2 norms are appended to the same file.
 * 
 * @param app App object.
 */
void gkyl_gyrokinetic_app_write_L2norm(gkyl_gyrokinetic_app *app);

/**
 * Write phase space diagnostics to file.
 * 
 * @param app App object.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_phase(gkyl_gyrokinetic_app *app, double tm, int frame);

/**
 * Write configuration space diagnostics to file.
 * 
 * @param app App object.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write_conf(gkyl_gyrokinetic_app *app, double tm, int frame);

/**
 * Write both conf and phase-space diagnostics to file.
 * 
 * @param app App object.
 * @param tm Time-stamp
 * @param frame Frame number
 */
void gkyl_gyrokinetic_app_write(gkyl_gyrokinetic_app *app, double tm, int frame);

/**
 * Write stats to file. Data is written in json format.
 *
 * @param app App object.
 */
void gkyl_gyrokinetic_app_stat_write(gkyl_gyrokinetic_app *app);

/**
 * Print timing of solver components to iostream.
 *
 * @param app App object.
 * @param iostream Where to write timers to (e.g. stdout, stderr);
 */
void gkyl_gyrokinetic_app_print_timings(gkyl_gyrokinetic_app *app, FILE *iostream);

/**
 * Record the time step (in private dynvector).
 *
 * @param app App object.
 * @param tm Time stamp.
 * @param dt Time step to record (e.g. provided by app's status object).
 */
void gkyl_gyrokinetic_app_save_dt(gkyl_gyrokinetic_app *app, double tm, double dt);

/**
 * Write the time step over time.
 *
 * @param app App object.
 */
void gkyl_gyrokinetic_app_write_dt(gkyl_gyrokinetic_app *app);

/**
 * Read geometry file.
 *
 * @param app App object.
 */
void gkyl_gyrokinetic_app_read_geometry(
  gkyl_gyrokinetic_app *app, struct gkyl_gk_geometry_inp *geometry_inp
);

/**
 * Initialize field from file
 *
 * @param app App object
 * @param fname file to read
 */
struct gkyl_app_restart_status gkyl_gyrokinetic_app_from_file_field(
  gkyl_gyrokinetic_app *app, const char *fname
);

/**
 * Initialize gyrokinetic species from file
 *
 * @param app App object
 * @param sidx gk species index
 * @param fname file to read
 */
struct gkyl_app_restart_status gkyl_gyrokinetic_app_from_file_species(
  gkyl_gyrokinetic_app *app, int sidx, const char *fname
);

/**
 * Initialize neutral species from file
 *
 * @param app App object
 * @param sidx neut species index
 * @param fname file to read
 */
struct gkyl_app_restart_status gkyl_gyrokinetic_app_from_file_neut_species(
  gkyl_gyrokinetic_app *app, int sidx, const char *fname
);

/**
 * Restore the gyrokinetic app and its clock from a specific frame.
 * A static field uses its frame-zero checkpoint.
 *
 * @param app App object
 * @param frame frame to read
 */
struct gkyl_app_restart_status gkyl_gyrokinetic_app_read_from_frame(
  gkyl_gyrokinetic_app *app, int frame
);

/**
 * Restore a checkpoint taken after a field was frozen at a phase boundary.
 * Rebuild the Boltzmann reference from the boundary ions before loading the
 * checkpoint distributions. An evolving field is solved at the checkpoint.
 *
 * @param app App object.
 * @param frame Distribution frame to read.
 * @param field_frame Frame holding the frozen potential (ignored for evolving fields).
 */
struct gkyl_app_restart_status gkyl_gyrokinetic_app_read_from_frame_with_field(
  gkyl_gyrokinetic_app *app, int frame, int field_frame
);

/**
 * Initialize field from frame
 *
 * @param app App object
 * @param frame frame to read
 */
struct gkyl_app_restart_status gkyl_gyrokinetic_app_from_frame_field(
  gkyl_gyrokinetic_app *app, int frame
);

/**
 * Initialize gyrokinetic species from file
 *
 * @param app App object
 * @param sidx gk species index
 * @param frame frame to read
 */
struct gkyl_app_restart_status gkyl_gyrokinetic_app_from_frame_species(
  gkyl_gyrokinetic_app *app, int sidx, int frame
);

/**
 * Initialize neutral species from file
 *
 * @param app App object
 * @param sidx neut species index
 * @param frame frame to read
 */
struct gkyl_app_restart_status gkyl_gyrokinetic_app_from_frame_neut_species(
  gkyl_gyrokinetic_app *app, int sidx, int frame
);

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
void gkyl_gyrokinetic_app_cout(const gkyl_gyrokinetic_app *app, FILE *fp, const char *fmt, ...);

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
struct gkyl_update_status gkyl_gyrokinetic_update(gkyl_gyrokinetic_app *app, double dt);

/**
 * Return simulation statistics.
 * 
 * @return Return statistics object.
 */
struct gkyl_gyrokinetic_stat gkyl_gyrokinetic_app_stat(gkyl_gyrokinetic_app *app);

/**
 * Free gk app.
 *
 * @param app App to release.
 */
void gkyl_gyrokinetic_app_release(gkyl_gyrokinetic_app *app);

/**
 * Free gk app (geom only).
 *
 * @param app App to release.
 */
void gkyl_gyrokinetic_app_release_geom(gkyl_gyrokinetic_app *app);

/**
 * Reset the CFL factor for the omega_H frequency.
 *
 * @param app App object.
 * @param tm Time-stamp.
 * @param cfl_frac_omegaH New CFL factor to use for the omega_H mode.
 */
void gkyl_gyrokinetic_app_reset_cfl_frac_omegaH(
  gkyl_gyrokinetic_app *app, double tm, double cfl_frac_omegaH
);

/**
 * Reset the df/dt multiplier operator for a given species.
 * Static components are recomputed at the next CFL/RHS evaluation, then frozen
 * until the next reset.
 *
 * @param app App object.
 * @param tm Time-stamp.
 * @param species_name Name of the species to reset.
 * @param fdot_mult_inp Input struct for the fdot_multiplier.
 */
void gkyl_gyrokinetic_app_reset_species_fdot_multiplier(
  gkyl_gyrokinetic_app *app, double tm, const char *species_name,
  struct gkyl_gyrokinetic_fdot_multiplier fdot_mult_inp
);

/**
 * Reset the collisionless type and multiplier for a given species.
 * The type may be NONE or the type configured at initialization. Solvers and
 * diagnostics are retained when disabled, allowing the original type to be
 * restored without reallocating them. A zero scale factor retains the default
 * multiplier of one; use type NONE to disable collisionless terms.
 * An empty time-rate multiplier chain disables collisionless time dilation.
 *
 * @param app App object.
 * @param tm Time-stamp.
 * @param species_name Name of the species to reset.
 * @param gkcls Input parameters for collisionless terms.
 */
void gkyl_gyrokinetic_app_reset_species_collisionless(
  gkyl_gyrokinetic_app *app, double tm, const char *species_name,
  struct gkyl_gyrokinetic_collisionless gkcls_inp
);

/**
 * Enable/disable or reconfigure orbit averaging at a POA phase boundary.
 * Rebuilds the frozen projector on the next update or orbit-source diagnostic.
 * Disabling source distribution restores the original projection. Enable only with a static
 * electrostatic field; periodic or time-dependent wall topology is unsupported.
 * Reselects the time integrator without changing the collisionless terms.
 * Call after changing the frozen field, reapplying initial conditions, or
 * loading a restart into an app that already has a prepared projector.
 * @param app Application.
 * @param species_name Charged kinetic species name.
 * @param inp Orbit-average options (zero initialized disables relaxation).
 */
void gkyl_gyrokinetic_app_reset_species_orbit_average(
  gkyl_gyrokinetic_app *app, const char *species_name, struct gkyl_gyrokinetic_orbit_average inp
);

/** Read orbit diagnostics for a charged species; an unknown name returns zeros. */
struct gkyl_gyrokinetic_orbit_average_stat gkyl_gyrokinetic_app_species_orbit_average_stat(
  const gkyl_gyrokinetic_app *app, const char *species_name
);

/**
 * Reset enforce_positivity for a given species.
 *
 * @param app App object.
 * @param tm Time-stamp.
 * @param pos_inp Positivity input parameters.
 */
void gkyl_gyrokinetic_app_reset_species_positivity(
  gkyl_gyrokinetic_app *app, double tm, const char *species_name,
  struct gkyl_gyrokinetic_positivity pos_inp
);

/**
 * Reset the damping for a given species.
 *
 * @param app App object.
 * @param tm Time-stamp.
 * @param species_name Name of the species to reset.
 * @param damping_inp Input parameters for damping terms.
 */
void gkyl_gyrokinetic_app_reset_species_damping(
  gkyl_gyrokinetic_app *app, double tm, const char *species_name,
  struct gkyl_gyrokinetic_damping damping_inp
);

/**
 * Reset the field solver.
 *
 * @param app App object.
 * @param tm Time-stamp.
 * @param field_inp Input struct for the field object.
 */
void gkyl_gyrokinetic_app_reset_field(
  gkyl_gyrokinetic_app *app, double tm, struct gkyl_gyrokinetic_field field_inp
);
