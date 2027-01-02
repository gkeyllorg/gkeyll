#pragma once

// Private header for the Vlasov species objects: the species container (struct
// vlasov_species), its kinetic (struct vm_species) and fluid (struct
// vm_fluid_species) aspects, their sub-structs, and the species private API.
// struct vm_geom is defined in gkyl_vlasov_priv.h.

#include <gkyl_alloc.h>
#include <gkyl_array.h>
#include <gkyl_array_integrate.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_reduce.h>
#include <gkyl_array_rio.h>
#include <gkyl_bc_basic.h>
#include <gkyl_bc_emission.h>
#include <gkyl_bc_emission_spectrum.h>
#include <gkyl_bc_emission_elastic.h>
#include <gkyl_bgk_collisions.h>
#include <gkyl_dg_advection.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_calc_canonical_pb_vars.h>
#include <gkyl_dg_calc_canonical_pb_fluid_vars.h>
#include <gkyl_dg_calc_em_vars.h>
#include <gkyl_dg_calc_prim_vars.h>
#include <gkyl_dg_bc_wedge.h>
#include <gkyl_dg_calc_fluid_vars.h>
#include <gkyl_dg_calc_gr_fluid_vars.h>
#include <gkyl_dg_calc_mhd_vars.h>
#include <gkyl_dg_calc_ten_moment_vars.h>
#include <gkyl_dg_calc_sr_fluid_vars.h>
#include <gkyl_dg_calc_sr_ultra_rel_fluid_vars.h>
#include <gkyl_dg_calc_fluid_em_coupling.h>
#include <gkyl_dg_calc_sr_vars.h>
#include <gkyl_dg_canonical_pb_fluid.h>
#include <gkyl_dg_gr_maxwell_current_deposition.h>
#include <gkyl_dg_gr_maxwell_divide_Jc.h>
#include <gkyl_dg_gr_maxwell_lorentz_conf.h>
#include <gkyl_dg_gr_maxwell_surf_and_vol_nodes.h>
#include <gkyl_dg_euler.h>
#include <gkyl_dg_conf_flux_surf.h>
#include <gkyl_dg_gr_euler.h>
#include <gkyl_dg_gr_mhd.h>
#include <gkyl_dg_mhd.h>
#include <gkyl_dg_sr_mhd.h>
#include <gkyl_dg_ten_moment.h>
#include <gkyl_wv_mhd.h>
#include <gkyl_wv_ten_moment.h>
#include <gkyl_dg_sr_euler.h>
#include <gkyl_dg_sr_ultra_rel_euler.h>
#include <gkyl_dg_gaussian_filter.h>
#include <gkyl_dg_fluid_limiter.h>
#include <gkyl_dg_limiter_ghost.h>
#include <gkyl_dg_maxwell.h>
#include <gkyl_dg_updater_fluid.h>
#include <gkyl_dg_updater_diffusion_fluid.h>
#include <gkyl_dg_updater_diffusion_gen.h>
#include <gkyl_dg_updater_lbo_vlasov.h>
#include <gkyl_dg_vlasov.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_dg_vlasov_calc_radiation.h>
#include <gkyl_dg_vlasov_conf_flux_surf.h>
#include <gkyl_dg_vlasov_wall.h>
#include <gkyl_dg_vlasov_vel_flux_surf.h>
#include <gkyl_dynvec.h>
#include <gkyl_elem_type.h>
#include <gkyl_eqn_type.h>
#include <gkyl_eval_on_nodes.h>
#include <gkyl_fem_poisson.h>
#include <gkyl_ghost_surf_calc.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_mom_bcorr_lbo_vlasov.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_calc_bcorr.h>
#include <gkyl_mom_vlasov.h>
#include <gkyl_null_pool.h>
#include <gkyl_prim_lbo_calc.h>
#include <gkyl_prim_lbo_cross_calc.h>
#include <gkyl_prim_lbo_type.h>
#include <gkyl_prim_lbo_vlasov.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_spitzer_coll_freq.h>
#include <gkyl_util.h>
#include <gkyl_vlasov.h>
#include <gkyl_vlasov_cross_prim_moms_bgk.h>
#include <gkyl_vlasov_lte_correct.h>
#include <gkyl_vlasov_lte_moments.h>
#include <gkyl_vlasov_lte_proj_on_basis.h>
#include <gkyl_vlasov_chart_geom.h>
#include <gkyl_vlasov_triad_geom.h>
#include <gkyl_vlasov_velocity_map.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_wave_geom.h>
#include <gkyl_bc_pkpm_species_reflect.h>
#include <gkyl_comm_io.h>
#include <gkyl_dg_calc_pkpm_bvar.h>
#include <gkyl_dg_calc_pkpm_vars.h>
#include <gkyl_dg_pkpm_fluid.h>
#include <gkyl_pkpm_layout.h>
#include <gkyl_dg_pkpm_remap_flux_surf.h>
#include <gkyl_dg_pkpm_kinetic_conf.h>
#include <gkyl_dg_pkpm_kinetic_vel.h>
#include <gkyl_dg_pkpm_harm_exp.h>
#include <gkyl_dg_pkpm_harm_vol.h>
#include <gkyl_dg_pkpm_vel_flux_surf.h>
#include <gkyl_dg_pkpm_mom_diffusion.h>
#include <gkyl_dg_updater_moment_pkpm.h>
#include <gkyl_mom_pkpm.h>
#include <gkyl_pkpm_bgk_collisions.h>
#include <gkyl_pkpm_coll_nu.h>
#include <gkyl_dg_conf_nodal.h>
#include <gkyl_dg_updater_lbo_pkpm_nodal.h>
#include <gkyl_pkpm_coll_cross.h>
#include <gkyl_fluid_coll_cross.h>
#include <gkyl_fluid_coll_static.h>
#include <gkyl_pkpm_stage_weights.h>
#include <gkyl_pkpm_lbo_moms.h>
#include <gkyl_pkpm_lte.h>
#include <gkyl_pkpm_lte_proj_on_basis.h>
#include <gkyl_pkpm_temp_source.h>
#include <gkyl_wv_canonical_pb_fluid.h>
#include <gkyl_wv_eqn.h>
#include <gkyl_wv_maxwell.h>

struct vm_geom; // geometry data, defined in gkyl_vlasov_priv.h, owned by the app.

// ---- species/fluid building-block sub-structs ----
// struct for holding moment correction inputs
struct correct_all_moms_inp {
  bool correct_all_moms; // boolean if we are correcting all the moments or only density
  double iter_eps; // error tolerance for moment fixes (density is always exact)
  int max_iter; // maximum number of iterations
  bool use_last_converged; // use last iteration value regardless of convergence?
};

// data for moments
struct vm_species_moment {
  struct gkyl_array *marr; // array to moment data
  struct gkyl_array *marr_host; // host copy (same as marr if not on GPUs)
  // Options for moment calculation:
  // 1. Compute the moment directly with gkyl_mom_calc
  // 2. Compute the moments of the equivalent LTE (local thermodynamic equilibrium)
  //    distribution (n, V_drift, T/m) with specialized updater
  //    Note: in relativity V_drift is the bulk four-velocity (GammaV, GammaV*V_drift)
  union {
    struct {
      struct gkyl_vlasov_lte_moments *vlasov_lte_moms; // Updater for computing LTE moments.
    };
    struct {
      struct gkyl_mom_type *mom_type; // Moment type.
      struct gkyl_mom_calc *mom_calc; // Moment calculator.
    };
  };

  // Moment specific pointers for the moment hamiltonian and it's range
  struct gkyl_array *mom_hamil;
  struct gkyl_range *mom_hamil_range;

  bool is_vlasov_lte_moms;
  bool is_integrated; // =True means volume integrated moment.
};

// forward declare species struct
struct vm_species;

// Context for the computational->physical coordinate transform (c2p) used when
// projecting on non-uniform meshes: configuration coords are mapped by the
// position map, velocity coords (for phase-space projections) by the velocity map.
struct vm_proj_c2p_ctx {
  int cdim; // number of configuration-space dimensions
  const struct gkyl_vlasov_position_map *pos_map; // configuration-space map
  const struct gkyl_vlasov_velocity_map *vel_map; // velocity-space map
};

// Phase-space computational-to-physical map (position map for the conf coordinates, velocity
// map for the velocity coordinates), shared by the projections and the emission BCs.
void vm_proj_c2p_phase(const double *xcomp, double *xphys, void *ctx);

// What the app applies to the values of a function of a kinetic species on the mapping mapc2p,
// whose functions take the coordinates of the chart (the position of the cubic of the map).
enum vm_map_eval_kind {
  VM_MAP_EVAL_SCALAR = 0, // Values as given (a temperature, a collision frequency, a profile).
  VM_MAP_EVAL_DENSITY, // A density times the volume element of the chart: times the Jacobian.
  VM_MAP_EVAL_COVECTOR, // Covariant components in the basis of the chart: to the computational one.
  VM_MAP_EVAL_PHASE // Function of position and of the covariant momentum in the chart basis.
};

// Context of vm_map_eval: a function of the user of the coordinates of the chart, evaluated at the
// computational (phase-space) coordinates of a mapped grid.
struct vm_map_eval_ctx {
  enum vm_map_eval_kind kind;
  int cdim, vdim; // Configuration and velocity dimensions.
  evalf_t func; // Function of the user.
  void *func_ctx; // Context of func.
  const struct gkyl_vlasov_velocity_map *vel_map; // Velocity map (VM_MAP_EVAL_PHASE).
  struct gkyl_vlasov_chart_geom_ctx geom; // Chart and mapping; keeps the cubic of the last cell.
};

// Value of the function of a struct vm_map_eval_ctx at the computational coordinates xn
// (configuration, or phase space for VM_MAP_EVAL_PHASE).
void vm_map_eval(double t, const double *xn, double *fout, void *ctx);

// Evaluation function, context and coordinate map of a projection (inp->eval, ctx, c2p_func,
// c2p_func_ctx) of a function of a kinetic species: the function at the physical coordinates of
// the position map (and of the velocity map, with c2p_ctx, for VM_MAP_EVAL_PHASE), or on the
// mapping mapc2p through map_ctx (filled here; it must outlive the projection), which takes it from
// the coordinates of the chart.
void vm_species_proj_sampling(
  const struct vm_species *vms, enum vm_map_eval_kind kind, evalf_t func, void *ctx,
  struct vm_proj_c2p_ctx *c2p_ctx, struct vm_map_eval_ctx *map_ctx,
  struct gkyl_proj_on_basis_inp *inp
);

struct vm_proj {
  enum gkyl_projection_id proj_id; // type of projection
  enum gkyl_model_id model_id;
  struct vm_proj_c2p_ctx
    c2p_ctx; // coordinate-map context for projections (captured by proj_on_basis)
  // On the mapping mapc2p: the functions of the projection (the function, or the density, drift
  // and temperature of an LTE projection), taken from the coordinates of the chart.
  struct vm_map_eval_ctx map_eval[3];
  // Stationary state of a GKYL_PROJ_GR_STATIONARY projection (0 otherwise) and the context of
  // its functions; the projection then proceeds as that of a function or of an LTE distribution.
  struct gkyl_gr_stationary *stationary;
  struct gkyl_vlasov_chart_geom_stationary_ctx stationary_ctx;
  // organization of the different projection objects and the required data and solvers
  union {
    // function projection
    struct {
      struct gkyl_proj_on_basis *proj_func; // projection operator for specified function
      struct gkyl_array *proj_host; // array for projection on host-side if running on GPUs
    };
    // LTE (Local thermodynamic equilibrium) distribution function project with moment correction
    // (Maxwellian for non-relativistic, Maxwell-Juttner for relativistic)
    struct {
      struct gkyl_array *dens; // host-side density
      struct gkyl_array *V_drift; // host-side V_drift
      struct gkyl_array *T_over_m; // host-side T/m (temperature/mass)

      struct gkyl_array *vlasov_lte_moms_host; // host-side LTE moms (n, V_drift, T/m)
      struct gkyl_array *vlasov_lte_moms; // LTE moms (n, V_drift, T/m) for passing to updaters

      struct gkyl_proj_on_basis *proj_dens; // projection operator for density
      struct gkyl_proj_on_basis *proj_V_drift; // projection operator for V_drift
      struct gkyl_proj_on_basis *proj_temp; // projection operator for temperature

      // LTE distribution function projection object
      // also corrects the density of projected distribution function
      struct gkyl_vlasov_lte_proj_on_basis *proj_lte;

      // Correction updater for ensuring LTE distribution has desired LTE (n, V_drift, T/m) moments
      bool correct_all_moms; // boolean if we are correcting all the moments
      struct gkyl_vlasov_lte_correct *corr_lte;
    };
  };
};

// Correction-status channels of an LTE object: the LTE diagnostic, the BGK self
// collisions, the temperature source, and the BGK cross collisions with each partner.
#define VM_LTE_MAX_CORR_CHANNELS (3 + GKYL_MAX_SPECIES)
// Columns of a correction-status row: number of corrections, maximum iterations,
// 1 if any correction did not converge (0 otherwise), the maximum error of each LTE
// moment (vdim + 2 <= 5 used), and the cells that fell back to the uncorrected
// projection (summed).
#define VM_LTE_CORR_STAT_NCOMP 9

// Status of the LTE moment corrections one user of the LTE object (e.g. the BGK self
// collisions) made since the last snapshot, and the snapshots not yet written.
struct vm_lte_corr_channel {
  char name[128]; // Tag in the output file name, e.g. "bgk-self".
  long num_corr; // Corrections since the last snapshot (this rank).
  double max_iter; // Maximum number of iterations of a correction.
  bool not_converged; // Did any correction fail to converge?
  double max_error[5]; // Maximum error in each LTE moment.
  double num_dropped; // Cells that fell back to the uncorrected projection.
  gkyl_dynvec stats; // Snapshots (VM_LTE_CORR_STAT_NCOMP columns), reduced over ranks.
  bool is_first_write_call; // Write a new file (true) or append to it.
};

struct vm_lte {
  struct gkyl_array *f_lte;

  // LTE moments (n, V_drift, T/m) of the stored J_x J_v f, with the configuration-space
  // Jacobian divided out of the density (see vm_species_lte_moms), so they are physical.
  struct vm_species_moment moms;

  // LTE distribution function projection object
  // also corrects the density of projected distribution function
  struct gkyl_vlasov_lte_proj_on_basis *proj_lte;
  // LTE correction object.
  struct gkyl_vlasov_lte_correct *corr_lte;

  long n_iter; // total number of iterations from correcting moments
  long num_corr; // total number of times the correction updater is called
  bool correct_all_moms; // boolean if we are correcting all the moments

  // Correction status of each user of this LTE object (see vm_lte_corr_channel).
  int num_corr_channels;
  struct vm_lte_corr_channel corr_channels[VM_LTE_MAX_CORR_CHANNELS];
  int corr_channel_diag; // Channel of the LTE diagnostic (vm_species_lte).
};

struct vm_collisionless {
  bool has_app_accel; // the force includes an applied acceleration (app_accel or a held background)
  bool app_accel_evolve; // flag to indicate applied acceleration is time dependent
  struct gkyl_array *app_accel; // applied acceleration: that of app_accel plus background_accel
  struct gkyl_array *app_accel_host; // host copy for projecting (NULL without app_accel)
  gkyl_proj_on_basis *app_accel_proj; // projector for acceleration (NULL without app_accel)
  struct vm_map_eval_ctx app_accel_map; // app_accel on the mapping mapc2p (covariant components)
  struct gkyl_array *background_accel; // force of a held background (bg.accel; NULL if not held)

  bool use_lo; // bool to determine if using low-order kernels for non-canonical Hamiltonian models.

  double qbym; // Charge (q) divided by mass (m).
  struct gkyl_array *qmem; // array for q/m*(E,B)
  struct gkyl_array *
    em_no_J; // physical E,B (stored field J*E,J*B divided by the conf Jacobian) for the Lorentz force on a mapped grid
  struct gkyl_array *pot_tot; // array for total potentials (q/m*(phi + phi_ext) + phi_g, q/m*A_ext)
  bool has_E; // Do we have electric fields?
  bool has_phi; // Do we have scalar potentials (electrostatic/gravitational)?
  bool has_B; // Do we have magnetic fields?
  bool has_gr_em_triad_coupling; // Do we need GR-Maxwell Lorentz-force fields for triad species?
  int num_surf_conf_basis; // Surface modal basis size per configuration direction.
  int num_surf_vel_basis; // Surface modal basis size per velocity direction.

  struct gkyl_array *conf_flux_surf; // Modal expansion of surface fluxes at conf-space surfaces.
  struct gkyl_array *vel_flux_surf; // Modal expansion of surface fluxes at velocity-space surfaces.
  struct gkyl_array *conf_rate_surf; // time-step rate of each lower conf-space face, [dir]
  struct gkyl_array *vel_rate_surf; // time-step rate of each lower velocity-space face, [dir]
  struct gkyl_dg_vlasov_conf_flux_surf
    *calc_conf_flux; // Updater for computing modal expansion of surface fluxes (conf).
  struct gkyl_dg_vlasov_vel_flux_surf
    *calc_vel_flux; // Updater for computing modal expansion of surface fluxes (vel).
  struct gkyl_dg_gr_maxwell_lorentz_conf *calc_lorentz; // Updater for local GR Lorentz-force fields.
  struct gkyl_dg_gr_maxwell_current_deposition
    *calc_current_dep; // Updater for GR current deposition.

  struct gkyl_dg_eqn *eqn; // Vlasov equation object.
  struct gkyl_hyper_dg *slvr; // Vlasov solver.
  // Updater of the reflecting walls of the species (NULL without one on this rank).
  struct gkyl_dg_vlasov_wall *wall;

  void (*rhs_func)(
    gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls,
    const struct gkyl_array *fin, const struct gkyl_array *em, struct gkyl_array *rhs
  );
};

struct vm_lbo_collisions {
  enum gkyl_collision_id collision_id; // type of collisions
  bool write_coll_diagnostics; // Whether to write diagnostics out.

  struct gkyl_array *self_nu; // Self-collision frequency.
  struct gkyl_array *boundary_corrections; // LBO boundary corrections.
  struct gkyl_mom_calc_bcorr *bcorr_calc; // LBO boundary corrections calculator.
  struct gkyl_array *nu_sum; // Sum of collision frequencies.
  struct gkyl_array *prim_moms, *nu_prim_moms; // Primitive moments.
  struct gkyl_array *nu_sum_host, *nu_prim_moms_host; // Host arrays for I/O.
  bool norm_nu_self; // Whether to compute self-species collision frequency in space and time.
  double norm_nu_fac_self; // Self collision frequency without factor of n_s/(2*v_ts^2)^(3/2).
  double vtsq_min; // Minimum vtsq.
  struct gkyl_spitzer_coll_freq
    *spitzer_calc; // Updater for Spitzer collisionality if computing Spitzer value.
  struct gkyl_array *nu_boundary_corrections; // Boundary corrections multiplied by nu.
  struct gkyl_array *nu_moms; // Moments multiplied by nu.
  gkyl_prim_lbo_calc *coll_pcalc; // LBO primitive moment calculator

  int num_cross_collisions; // number of species we cross-collide with
  struct vm_species *collide_with[GKYL_MAX_SPECIES]; // pointers to cross-species we collide with
  bool norm_nu_cross; // Whether to compute cross-species collision frequency in space and time.
  bool needs_lte_moms; // Whether the per-stage LTE moments (n, V_drift, T/m) must be computed:
    // set if this species' self or cross nu is computed (Spitzer), or if a
    // partner's computed cross nu reads this species' LTE moments.
  double norm_nu_fac_cross
    [GKYL_MAX_SPECIES]; // Cross collision frequency without factor of n_r/(v_ts^2+v_tr^2)^(3/2).
  double alpha_E_fac[GKYL_MAX_SPECIES]; // Time-independent factor in alpha_E.
  double betaGreenep1; // Value of Greene's factor beta + 1.
  double delta_sr; // Free parameter in relationship between alpha_E and nu_sr.
  double other_m[GKYL_MAX_SPECIES]; // Masses of species colliding with.
  struct gkyl_array
    *other_prim_moms[GKYL_MAX_SPECIES]; // Self-primitive moments of species colliding with.
  struct gkyl_array *cross_prim_moms[GKYL_MAX_SPECIES]; // Cross-primitive moments.
  struct gkyl_array *cross_nu[GKYL_MAX_SPECIES]; // Cross-species collision frequencies.
  struct gkyl_array
    *cross_nu_prim_moms; // Weak multiplication of collision frequency and primitive moments.
  struct gkyl_array *alpha_E; // Morse's alpha_E factor.
  gkyl_prim_lbo_cross_calc *cross_calc; // LBO cross-primitive moment calculator
  struct gkyl_array *other_moms[GKYL_MAX_SPECIES]; // Moments (M0, M1, M2) of species colliding with.

  // PKPM partners (three velocity dimensions, CPU). A kinetic partner gives the cross operator
  // its own moments and primitive moments; for a PKPM partner this species forms both from the
  // node values of the partner's fluid state. The PKPM species has no collision operator that
  // moves momentum or energy, so its fluid state takes the opposite of what the cross operator
  // gives this species: exch, read by the right-hand side of the partner's fluid state.
  int num_pkpm_partners; // number of PKPM species among the partners
  const struct vlasov_species *pkpm_partner[GKYL_MAX_SPECIES]; // a PKPM partner (NULL: kinetic)
  struct gkyl_array *exch[GKYL_MAX_SPECIES]; // [d(m M1)/dt (3), d(m M2)/dt] with a PKPM partner
  struct gkyl_array *exch_term; // one term of the above
  struct gkyl_array *prim_nodal; // node values [n, u (3), vtsq] of this species, for the partners
  gkyl_pkpm_coll_cross *pkpm_conv; // conversions between node values and moments
  // Moments of partner coll_idx for the cross operator (nothing to do for a kinetic partner).
  void (*other_moms_func[GKYL_MAX_SPECIES])(
    gkyl_vlasov_app *app, struct vm_lbo_collisions *lbo, int coll_idx
  );
  // Momentum and energy the cross operator with partner coll_idx gives this species, from the
  // cross primitive moments times the frequency (nothing to do for a kinetic partner).
  void (*exch_func[GKYL_MAX_SPECIES])(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_lbo_collisions *lbo, int coll_idx,
    const struct gkyl_array *nu_cross_prim_moms
  );
  // Node values of this species for its PKPM partners (nothing to do without one).
  void (*prim_nodal_func)(gkyl_vlasov_app *app, struct vm_lbo_collisions *lbo);

  struct vm_species_moment moms; // Moments needed in LBO (M0, M1, M2).

  gkyl_dg_updater_collisions *coll_slvr; // collision solver

  // Pointers to methods chosen at runtime.
  void (*moms_func)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_lbo_collisions *lbo,
    const struct gkyl_array *fin
  );
  void (*self_nu_func)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_lbo_collisions *lbo,
    const struct gkyl_array *fin
  );
  void (*cross_nu_func)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_lbo_collisions *lbo, int coll_idx
  );
  void (*cross_moms_func)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_lbo_collisions *lbo
  );
  void (*rhs_func)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_lbo_collisions *lbo,
    const struct gkyl_array *fin, struct gkyl_array *rhs
  );
  void (*write_mom_func)(gkyl_vlasov_app *app, struct vm_species *vms, double tm, int frame);
};

struct vm_bgk_collisions {
  enum gkyl_collision_id collision_id; // Type of collisions.
  bool write_coll_diagnostics; // Whether to write diagnostics out.

  struct gkyl_array *self_nu; // Self-collision frequency.
  struct gkyl_array
    *ref_self_nu; // Reference self-collision frequency needed for robustness checks n, T < 0.
  struct gkyl_array *nu_sum; // Sum of collision frequencies.
  struct gkyl_array *nu_sum_host; // Host arrays for I/O.
  bool norm_nu_self; // Whether to compute self-species collision frequency in space and time.
  double norm_nu_fac_self; // Self collision frequency without factor of n_s/(2*v_ts^2)^(3/2).
  double vtsq_min; // Minimum vtsq.
  struct gkyl_spitzer_coll_freq
    *spitzer_calc; // Updater for Spitzer collisionality if computing Spitzer value

  int num_cross_collisions; // number of species we cross-collide with
  struct vm_species *collide_with[GKYL_MAX_SPECIES]; // pointers to cross-species we collide with
  bool norm_nu_cross; // Whether to compute cross-species collision frequency in space and time.
  double norm_nu_fac_cross
    [GKYL_MAX_SPECIES]; // Cross collision frequency without factor of n_r/(v_ts^2+v_tr^2)^(3/2).
  double alpha_E_fac[GKYL_MAX_SPECIES]; // Time-independent factor in alpha_E.
  double betaGreenep1; // Value of Greene's factor beta + 1.
  double delta_sr; // Free parameter in relationship between alpha_E and nu_sr.
  double other_m[GKYL_MAX_SPECIES]; // Masses of species colliding with.
  struct gkyl_array
    *other_prim_moms[GKYL_MAX_SPECIES]; // Self-primitive moments of species colliding with.
  struct gkyl_array *cross_prim_moms; // Cross-primitive moments.
  struct gkyl_array *cross_nu[GKYL_MAX_SPECIES]; // Cross-species collision frequencies.
  struct gkyl_array *ref_cross_nu
    [GKYL_MAX_SPECIES]; // Reference cross-collision frequencies needed for robustness checks n, T < 0.
  struct gkyl_array *alpha_E; // Morse's alpha_E factor.
  struct gkyl_vlasov_cross_prim_moms_bgk *cross_calc; // Cross-species moment computation.

  struct gkyl_array *nu_f_lte; // Collision frequency times Maxwellian.
  struct gkyl_bgk_collisions *up_bgk; // BGK updater (also computes stable timestep).

  bool fixed_temp_relax; // Boolean for whether the temperature being relaxed to is fixed in time.
  struct gkyl_array *fixed_temp; // Array of fixed temperature BGK collisions are relaxing to.

  bool implicit_step; // Whether or not to take an implicit BGK step.

  // LTE correction-status channels of the self and cross Maxwellians.
  int corr_channel_self;
  int corr_channel_cross[GKYL_MAX_SPECIES];

  // Pointers to methods chosen at runtime.
  void (*moms_func)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_bgk_collisions *bgk,
    const struct gkyl_array *fin
  );
  void (*moms_func_implicit)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_bgk_collisions *bgk,
    const struct gkyl_array *fin
  );
  void (*self_nu_func)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_bgk_collisions *bgk
  );
  void (*cross_nu_func)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_bgk_collisions *bgk, int coll_idx
  );
  void (*alpha_E_func)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_bgk_collisions *bgk, int coll_idx
  );
  void (*cross_moms_func)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_bgk_collisions *bgk, int coll_idx
  );
  void (*rhs_func)(
    gkyl_vlasov_app *app, struct vm_species *vms, struct vm_bgk_collisions *bgk,
    const struct gkyl_array *fin, double dt, struct gkyl_array *rhs
  );
  void (*rhs_func_implicit)(
    gkyl_vlasov_app *app, struct vm_species *vms, struct vm_bgk_collisions *bgk,
    const struct gkyl_array *fin, double dt, struct gkyl_array *rhs
  );
  void (*target_func_implicit)(
    gkyl_vlasov_app *app, struct vm_species *vms, struct vm_bgk_collisions *bgk,
    const struct gkyl_array *fin
  );
  void (*fixed_temp_calc_func)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_bgk_collisions *bgk,
    const struct gkyl_array *fin
  );
  void (*write_mom_func)(gkyl_vlasov_app *app, struct vm_species *vms, double tm, int frame);
};

// BGK-form temperature source nu_Q (f_M(n, u, T_Q) - f) (see struct gkyl_vlasov_source_bgk)
struct vm_source_bgk {
  enum gkyl_source_bgk_id source_bgk_id; // type of temperature source
  bool is_implicit; // backward Euler in each RK stage instead of the explicit update

  struct gkyl_array *nu; // source rate nu_Q, zeroed where the cell-average density or T_Q <= 0
  struct gkyl_array *ref_nu; // source rate nu_Q as projected
  struct gkyl_array *vtsq; // source temperature over the mass, T_Q/m
  struct gkyl_array *moms; // LTE moments (n, V_drift, T_Q/m) of the target
  struct gkyl_array *nu_f_lte; // source rate times the target Maxwellian
  struct gkyl_bgk_collisions *up_bgk; // BGK updater (also computes stable timestep)
  int corr_channel; // LTE correction-status channel of the target Maxwellian

  // Implicit source only.
  bool has_implicit_coll; // the species also has implicit BGK collisions (taken in the same step)
  struct gkyl_array *nu_tot; // source rate plus the collision frequencies (with collisions only)
  struct gkyl_array *vtsq_new; // T'/m, the temperature the source gives the species over a step
  struct gkyl_array *div_num, *div_den; // numerator and denominator of T'/m
  gkyl_dg_bin_op_mem *div_mem; // memory of the weak division

  // Methods chosen at runtime. Explicit update: moms_func, rhs_func. Implicit update:
  // moms_implicit_func, implicit_func. The methods of the other update, and all of them without
  // a source or for a static species, are empty.
  void (*moms_func)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_source_bgk *src,
    const struct gkyl_array *fin
  );
  void (*rhs_func)(
    gkyl_vlasov_app *app, struct vm_species *vms, struct vm_source_bgk *src,
    const struct gkyl_array *fin, struct gkyl_array *rhs
  );
  void (*moms_implicit_func)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_source_bgk *src,
    const struct gkyl_array *fin, double dt
  );
  void (*implicit_func)(
    gkyl_vlasov_app *app, struct vm_species *vms, struct vm_source_bgk *src,
    const struct gkyl_array *fin, double dt, struct gkyl_array *out
  );
};

struct vm_boundary_fluxes {
  struct gkyl_rect_grid boundary_grid[2 * GKYL_MAX_CDIM];
  struct gkyl_array *flux_arr[2 * GKYL_MAX_CDIM];
  struct gkyl_array *mom_arr[2 * GKYL_MAX_CDIM];
  struct gkyl_range flux_r[2 * GKYL_MAX_CDIM];
  struct gkyl_range conf_r[2 * GKYL_MAX_CDIM];
  struct gkyl_mom_type *mom_type;
  struct gkyl_mom_calc *integ_moms[2 * GKYL_MAX_CDIM];
  gkyl_ghost_surf_calc *flux_slvr; // boundary flux solver
  double *red_mom; // reduction of the integrated moments of a boundary (on the device in GPU runs)
  // Factor of the flux of each edge: 0 on a reflecting wall, which returns what reaches it (its
  // ghost cells are empty, so the solver gives the flux that leaves alone), 1 elsewhere.
  double loss_fac[2 * GKYL_MAX_CDIM];
};

struct vm_emitting_wall {
  // emitting wall sheath boundary conditions
  int num_species;
  int dir;
  enum gkyl_edge_loc edge;
  double *scale_ptr;
  double t_bound;
  bool elastic;
  bool write;

  struct gkyl_spectrum_model *spectrum_model[GKYL_MAX_SPECIES];
  struct gkyl_yield_model *yield_model[GKYL_MAX_SPECIES];
  struct gkyl_elastic_model *elastic_model;
  struct gkyl_bc_emission_ctx *params;

  struct gkyl_bc_emission_spectrum *update[GKYL_MAX_SPECIES];
  struct gkyl_bc_emission_elastic *elastic_update;
  struct gkyl_array *f_emit;
  struct gkyl_array *f_emit_host;
  // Ghost cells of the emitting species at the wall, written with every frame and restored on
  // a restart. Every stage applies this BC before the stages are combined, over the extended
  // range, so the ghost cells are a running average over stages and steps that the frame of
  // the distribution (interior cells only) does not hold.
  struct gkyl_array *ghost_restart;
  struct gkyl_array *ghost_restart_ho;
  bool has_ghost_restart; // Were the ghost cells read from the file of the restart frame?
  struct gkyl_array *buffer;
  struct gkyl_array *elastic_yield;
  struct gkyl_array *yield[GKYL_MAX_SPECIES]; // projected secondary electron yield
  struct gkyl_array *spectrum[GKYL_MAX_SPECIES]; // projected secondary electron spectrum
  struct gkyl_array *weight[GKYL_MAX_SPECIES];
  struct gkyl_array *flux[GKYL_MAX_SPECIES];
  struct gkyl_array *bflux_arr[GKYL_MAX_SPECIES];
  struct gkyl_array *k[GKYL_MAX_SPECIES];
  // Yield diagnostic: per impact species, the flux-weighted effective yield and the incoming
  // flux the emitted spectrum is normalized with, appended at every frame.
  struct gkyl_array *weight_host[GKYL_MAX_SPECIES];
  struct gkyl_array *flux_host[GKYL_MAX_SPECIES];
  gkyl_dynvec yield_diag;
  bool is_first_yield_write_call;
  struct vm_species *impact_species[GKYL_MAX_SPECIES]; // pointers to impacting species
  // Coordinate maps: the yield is evaluated on the impacting species' phase space, the spectrum
  // and elastic yield on the emitting species' phase space.
  struct vm_proj_c2p_ctx c2p_emit;
  struct vm_proj_c2p_ctx c2p_impact[GKYL_MAX_SPECIES];
  struct gkyl_range impact_normal_r[GKYL_MAX_SPECIES];
  // Moment type of each impact species (its basis, velocity map and Hamiltonian),
  // for the boundary-flux moments.
  struct gkyl_mom_type *mom_type[GKYL_MAX_SPECIES];
  struct gkyl_mom_calc *flux_slvr[GKYL_MAX_SPECIES]; // integrated moments

  struct gkyl_rect_grid *impact_grid[GKYL_MAX_SPECIES];
  struct gkyl_range *impact_ghost_r[GKYL_MAX_SPECIES];
  struct gkyl_range *impact_skin_r[GKYL_MAX_SPECIES];
  struct gkyl_range *impact_buff_r[GKYL_MAX_SPECIES];
  struct gkyl_range *impact_cbuff_r[GKYL_MAX_SPECIES];

  struct gkyl_rect_grid *emit_grid;
  struct gkyl_range *emit_buff_r;
  struct gkyl_range *emit_ghost_r;
  struct gkyl_range *emit_skin_r;
};

struct vm_source {
  bool write_source; // Are we writing out the source?
  bool evolve_source; // Are our sources time-dependent?

  bool calc_bflux; // boolean for if we are using boundary fluxes to rescale sources
  double scale_factor; // factor to scale source function
  double source_length; // length used to scale the source function
  struct vlasov_species *source_species; // species whose wall losses set the rate (of any type)

  bool rescale_m0; // boolean for if we are rescaling M0
  int num_cross_source; // how many other species are we obtaining sources from?
  struct vm_species *adapt_source_species[GKYL_MAX_SPECIES]; // list of species to use for the source
  int adapt_source_slot[GKYL_MAX_SPECIES]; // this species' slot in each partner's source_with list
    // (indexes the partner's scale_m0 in the cross rescale)
  struct gkyl_array
    *scale_m0[GKYL_MAX_SPECIES]; // Time-dependent re-scaling of the density of the source.
  struct gkyl_array *scale_m0_host[GKYL_MAX_SPECIES]; // host copy for use in IO
  struct gkyl_mom_calc *m0_reduced[GKYL_MAX_SPECIES]; // Reduced density update for rescaling source.
  struct gkyl_array *adapt_source[GKYL_MAX_SPECIES]; // adaptive source array
  int adapt_proj_source[GKYL_MAX_SPECIES]; // Index of projection function to use for adaptive source.

  bool filter; // boolean for if we are filtering rescaled M0
  int num_filters; // number of times to apply filter
  gkyl_dg_gaussian_filter *gauss_filter; // updater for filtering rescaled M0
  // Ghost cells of the rescaled M0 are filled before every filter pass: periodic directions are
  // synchronized and non-periodic directions copy the skin value into the ghosts.
  struct gkyl_bc_basic *filter_bc_lo[GKYL_MAX_CDIM]; // copy BC updaters, lower edges
  struct gkyl_bc_basic *filter_bc_up[GKYL_MAX_CDIM]; // copy BC updaters, upper edges
  struct gkyl_array *filter_bc_buffer; // buffer for the copy BC updaters

  struct gkyl_array *source; // applied source
  struct gkyl_array *source_host; // host copy for use in IO
  struct gkyl_array *source_tmp; // temporary array for sources for accumulation if num_sources>1
  struct vm_proj proj_source[GKYL_MAX_PROJ]; // projector for source
  int num_sources; // Number of sources.

  int num_diag_moments; // number of diagnostics moments
  struct vm_species_moment *moms; // diagnostic moments
  struct vm_species_moment integ_moms; // integrated moments
  double *red_integ_diag; // for reduction of integrated moments
  gkyl_dynvec integ_diag; // integrated moments reduced across grid
  bool is_first_integ_write_call; // flag for integrated moments dynvec written first time
};

// Held background of an aspect (First_Fourier_Harmonic_Notes/background_density_gradient.tex),
// captured at the end of the initial conditions (gkyl_vlasov_app_apply_ic): the force per unit
// mass that holds it, which joins the applied acceleration, and the remainder of the right-hand
// side on it, which every stage subtracts. A PKPM species holds both aspects; the force acts on its
// fluid only (its kinetic equations do not see an applied acceleration).
struct vm_background {
  bool is_held; // the aspect is held about a background
  struct vm_proj proj; // projector of the background (kinetic species only)
  struct gkyl_array *accel; // force per unit mass (3 components; NULL for a PKPM kinetic aspect)
  struct gkyl_array *rhs; // remainder of the right-hand side on the background
  // Stage method: nothing until the remainder is stored (and without a background), then its
  // subtraction.
  void (*rhs_func)(const struct vm_background *bg, struct gkyl_array *rhs);
};

// ---- PKPM species: sub-objects and the PKPM-only state of the two aspects ----
struct vlasov_species;
struct vm_species;
struct vm_fluid_species;

// data for moments
struct vm_pkpm_species_moment {
  struct gkyl_dg_updater_moment *mcalc; // moment update

  struct gkyl_array *marr; // array to moment data
  struct gkyl_array *marr_host; // host copy (same as marr if not on GPUs)
};

struct vm_pkpm_source {
  enum gkyl_source_id source_id;
  bool calc_bflux; // rate from the wall losses of source_species
  double source_length;
  struct vlasov_species *source_species;
  double scale; // rate factor of the stage (1 for a projected source)
  struct gkyl_array *moms_lte; // [n_s, u_s (3), T_s/m] of the profile (physical)
  struct gkyl_array *fluid_src,
    *fluid_src_host; // J [rho, M, E] of the profile; physical copy for IO
  struct gkyl_array *f_src; // J [S_F, S_G] of the stage
  struct gkyl_array *n_src; // m n_s (physical)
  struct gkyl_array *n_ratio; // m n_s / rho
  gkyl_dg_bin_op_mem *div_mem;
  struct gkyl_pkpm_lte_proj_on_basis *proj_lte; // source distributions from moms_lte
};

struct vm_pkpm_bgk_collisions;

// Compute the node values [n, u (3), vtsq] of a species from a fluid state (with the Jacobian).
typedef void (*vm_coll_cross_prim_t)(
  gkyl_vlasov_app *app, struct vlasov_species *s, const struct gkyl_array *fluid
);

// Compute the rate of the kinetic operator of a species with its partners at the nodes.
typedef void (*vm_coll_cross_moms_t)(gkyl_vlasov_app *app, struct vlasov_species *s);

// Collision frequencies and cross-species collisions of a species with a fluid aspect at the
// configuration-space nodes (CPU runs): the node values of its fluid state, and for each partner
// the frequencies and the coefficient of the momentum and energy exchange (struct
// vm_coll_exchange). A PKPM species (LBO or BGK) also has its self-collision frequency when it is
// computed from the local moments and the rate each partner adds to its kinetic operator; an
// Euler fluid has no operator.
struct vm_coll_cross {
  bool is_active; // the species computes its self frequency or has partners
  int num_cross_collisions; // number of species we cross-collide with
  struct vlasov_species *collide_with[GKYL_MAX_SPECIES]; // pointers to cross-species we collide with
  int other_idx[GKYL_MAX_SPECIES]; // position of this species in each partner's collide_with
  struct gkyl_array *prim_fluid; // [n, u (3), vtsq] of the species at the nodes
  // prim_fluid of the state at the start of a source step whose collisions take further iterations
  // at the time-centred state (vm_coll_exchange_source_centre)
  struct gkyl_array *prim_start;
  // whether a frequency with a partner depends on the node values (computed or tabulated; one of
  // the input, cross_nu, depends on the position only)
  bool has_state_rates;
  struct gkyl_array *self_nu_ref; // constant of the computed self frequency
  struct gkyl_array *nu_ref[GKYL_MAX_SPECIES]; // reference cross frequencies at the nodes
  struct gkyl_array *nu_self; // frequency of this species on the current partner
  struct gkyl_array *nu_other; // frequency of the current partner on this species
  struct gkyl_array *coef[GKYL_MAX_SPECIES]; // exchange coefficient with each partner at the nodes
  struct gkyl_array *temp_ratio; // temperature before the exchange over that after it
  // Kinetic partners of a PKPM species (three velocity dimensions). Their cross operator carries
  // the momentum and energy of the pair, so they are not in the exchange: the species adds the
  // rate they give its kinetic operator, and its fluid state takes the opposite of what their
  // operator receives (kin_exch of the fluid aspect).
  int num_kin_partners; // number of kinetic species we cross-collide with
  struct vlasov_species *kin_partner[GKYL_MAX_SPECIES]; // those species
  struct gkyl_array *kin_nu_self[GKYL_MAX_SPECIES]; // frequency of this species on each, at the nodes
  struct gkyl_array
    *kin_nu_other[GKYL_MAX_SPECIES]; // frequency of each on this species, at the nodes
  const struct gkyl_array *kin_prim[GKYL_MAX_SPECIES]; // node values [n, u (3), vtsq] of each
  struct gkyl_array *nu_kin_self; // rate of the kinetic operator from self collisions
  struct gkyl_array *nu_kin; // rate of the kinetic operator (self plus partners)
  gkyl_pkpm_coll_nu *up_self_nu; // computed self frequency
  // cross frequency with each partner: given, computed (Spitzer) or tabulated
  gkyl_pkpm_coll_nu *up_cross_nu[GKYL_MAX_SPECIES];
  gkyl_pkpm_coll_cross *up; // kinetic rate and exchange coefficient with a partner
  vm_coll_cross_prim_t calc_prim; // node values and self frequency of the stage
  vm_coll_cross_prim_t calc_step_prim; // node values and self frequency of the implicit stage
  // the self frequency of calc_step_prim from the present node values (nothing where calc_step_prim
  // computes none)
  vm_coll_cross_moms_t calc_step_nu;
  vm_coll_cross_moms_t calc_moms; // rate of the kinetic operator of the stage
  // Partners of a special relativistic Euler fluid (other such fluids), which collide through
  // Coulomb collisions; such a species has, of the data above, the temperature ratio only.
  int num_sr_partners; // number of those partners
  struct vlasov_species *sr_partner[GKYL_MAX_SPECIES]; // those species
  struct gkyl_array *sr_coef[GKYL_MAX_SPECIES]; // coefficient kappa of the pair with each (nodes)
  // Static partners (static fluid species) of a species that is not static. Their collisions are
  // not in the exchange: they are a friction and a relaxation of the internal energy of the
  // species, taken in the source step of the implicit fluid-EM coupling or, with explicit
  // sources, in the right-hand side of its fluid state (vm_coll_static.c).
  int num_static; // number of static species among the partners
  int static_idx[GKYL_MAX_SPECIES]; // their positions in collide_with
  gkyl_fluid_coll_static *up_static; // coefficients, explicit source and gains
  struct gkyl_array *fric; // coefficients of the friction and of the relaxation at the nodes
  // time averages of the species over a source step at the nodes (NULL without static partners and
  // without diagnostics of the collisions in the source step)
  struct gkyl_array *fric_avg;
  struct gkyl_array *static_transfer; // its gains from the static partners in each cell
};

// Momentum and energy exchange of the species with a fluid aspect that have partners (PKPM
// species and Euler fluids, Newtonian or special relativistic), taken in one place for the whole
// app (is_in_source): in the source step of the implicit fluid-EM coupling, in one solve with the
// Lorentz force, or as one backward-Euler step over all of them in each SSP-RK3 stage
// (gkyl_fluid_coll_cross). Static species are not in the exchange: their partners take a friction
// and a relaxation of their internal energy (vm_coll_static.c).
struct vm_coll_exchange {
  int num_active; // number of species with collision data (partners or a computed self frequency)
  struct vlasov_species *active[GKYL_MAX_SPECIES]; // those species
  // species of the exchange: those that are not static and have partners that are not static
  int num_species; // their number
  struct vlasov_species *species[GKYL_MAX_SPECIES]; // those species
  // Newtonian species that are not static and have partners: the rate of their kinetic operator
  // is rebuilt from the frequencies of the stage
  int num_rate_species; // their number
  struct vlasov_species *rate_species[GKYL_MAX_SPECIES]; // those species
  // Pairs of two such species: the two frequencies and the exchange coefficient of each, formed
  // once, by its first species
  int num_pairs; // their number
  struct vlasov_species *pair_species[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES]; // first species
  int pair_idx[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES]; // position of the other among its partners
  // Static partners of PKPM species: the frequency each adds to the kinetic operator
  int num_static_rates; // their number
  struct vlasov_species *static_rate_species[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES]; // the species
  int static_rate_idx[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES]; // position of the partner
  gkyl_fluid_coll_cross *up; // the backward-Euler step, with the data of the species
  // The collision rates of the input, while the app is created (the species read them as they
  // set up their partners).
  int num_rates_inp; // number of entries
  const struct gkyl_vlasov_coll_rate *rates_inp; // the entries (NULL once the app is created)
  // Further iterations of the step (coll_exchange_iters > 1): the states before the step and the
  // states the previous iteration gave, at which the collision rates are evaluated.
  int num_iters; // number of iterations of the step
  int iters_inp; // coll_exchange_iters of the input (0: the default)
  // Iterations of the collisions in the source step (where it takes them): the first takes the
  // coefficients of the state at its start, each further one those of the time-centred state of
  // the one before (vm_coll_exchange_source_centre). coll_exchange_iters, or by default 2 where a
  // frequency depends on the node values (second order in the step) and 1 where none does.
  int source_iters;
  struct gkyl_array *fluid_save[GKYL_MAX_SPECIES]; // states before the step
  struct gkyl_array *fluid_rate[GKYL_MAX_SPECIES]; // states of the rates
  // Whether the source step of the fluid-EM coupling takes the collisions, among the species and
  // with static ones, in one solve with the Lorentz force (Euler fluids and PKPM species, with a
  // field or with static species, implicit sources); the stages then have no exchange.
  bool is_in_source;
  // the step on the given fluid states, or nothing without such species
  void (*exchange)(gkyl_vlasov_app *app, double dt, struct gkyl_array *fluid[]);
  // Whether the stages form the rates of the kinetic operators without a step of the exchange
  // (vm_coll_exchange_pair_coefs): a PKPM species with partners has an implicit operator that reads
  // them, and no exchange in the stages forms them.
  bool has_stage_rates;

  // Collisions with static species (vm_coll_static.c).
  int num_static; // number of static species with partners
  struct vlasov_species *statics[GKYL_MAX_SPECIES]; // those species
  int num_fric; // number of species that are not static and have static partners
  struct vlasov_species *fric_species[GKYL_MAX_SPECIES]; // those species
  // whether their collisions are explicit sources of the stages (use_explicit_sources) or part
  // of the source step
  bool fric_explicit;

  // Diagnostics (write_coll_diagnostics of a Newtonian species with partners): the momentum and
  // the energy each such species gained from each of its partners since the start of the run,
  // integrated over the domain. The gains of a stage (the exchange, and explicit collisions with
  // static species) enter the state a step ends at with the weights 1/6, 2/3 and 1 of the SSP-RK3
  // combinations that follow it; those of a step are kept apart until its last stage, so that a
  // step that is taken again leaves none. The gains of a source step (collisions with static
  // species, and all of them if is_in_source) are kept apart until its update completes, and those of the source step of a
  // synchronization are reported while the app holds the synchronized state, not added.
  bool has_diag; // some species writes its gains
  int stage; // SSP-RK3 stage of the present step of the exchange
  int num_diag; // number of Newtonian species with partners (those that may write gains)
  struct vlasov_species *diag_species[GKYL_MAX_SPECIES]; // those species
  int diag_pos[GKYL_MAX_SPECIES]; // position among them of each species of the app (-1: none)
  bool diag_write[GKYL_MAX_SPECIES]; // whether each of them writes its gains
  int diag_num_partners[GKYL_MAX_SPECIES]; // number of partners of each
  // position of each partner of each species of the exchange among all the partners of the species
  int diag_partner[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  struct gkyl_array *diag_prim
    [GKYL_MAX_SPECIES]; // node values of each species of the exchange after the step of a stage
  struct gkyl_array *diag_transfer[GKYL_MAX_SPECIES]; // its gains from its partners in it, per cell
  double *diag_red; // sum of the gains of a species over the cells (where the arrays live)
  // gains of each species from its partners (4 values each) on this rank: in the stages of the
  // present step, in the completed steps, per unit time in the present stage (explicit
  // collisions with static species) and in the last source step
  double diag_step[GKYL_MAX_SPECIES][4 * GKYL_MAX_SPECIES];
  double diag_total[GKYL_MAX_SPECIES][4 * GKYL_MAX_SPECIES];
  double diag_rate[GKYL_MAX_SPECIES][4 * GKYL_MAX_SPECIES];
  double diag_src[GKYL_MAX_SPECIES][4 * GKYL_MAX_SPECIES];
  gkyl_dynvec diag_gain[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES]; // gains from each partner in time
  bool is_first_diag_write_call; // whether the gains were written before
  // record the gains of the step of a stage from the states it gave (nothing without diagnostics)
  void (*record)(gkyl_vlasov_app *app, double dt, struct gkyl_array *fluid_exch[]);

  // Fields of the exchange (write_coll_exchange of a species of the exchange): the closure of the
  // exchange at the written states (gkyl_fluid_coll_cross_exchange), with node values and
  // coefficients of its own, which the evolution does not read.
  bool has_fields; // some species writes them
  gkyl_fluid_coll_cross *up_fields; // the closure, with the arrays below
  // node values [n, u (3), vtsq] of each species of the exchange (Newtonian ones)
  struct gkyl_array *field_prim[GKYL_MAX_SPECIES];
  // exchange coefficient K of each pair of Newtonian species (in the order of pair_species)
  struct gkyl_array *field_coef[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES];
  struct gkyl_array *field_nu[2]; // the two frequencies of a pair (a buffer)
  struct gkyl_array *field[GKYL_MAX_SPECIES]; // [R (3), R^0, Q] of each species of the exchange
  bool field_write[GKYL_MAX_SPECIES]; // whether each species of the exchange writes them
};

// Accumulate the kinetic BGK term of a species onto rhs.
typedef void (*vm_pkpm_bgk_kinetic_rhs_t)(
  gkyl_vlasov_app *app, struct vm_species *kin, struct vm_pkpm_bgk_collisions *bgk,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

// Compute the shape factor of the implicit BGK step of a species.
typedef void (*vm_pkpm_bgk_shape_t)(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_bgk_collisions *bgk, double dt
);

struct vm_pkpm_bgk_collisions {
  // The operator at the configuration-space nodes.
  bool is_implicit; // backward Euler in each SSP-RK3 stage
  struct gkyl_array *rate_self; // self-collision frequency at the nodes (given or computed)
  struct gkyl_array *rate; // relaxation rate at the nodes (rate_self itself without partners)
  struct gkyl_array *shape; // implicit shape factor S at the nodes
  vm_pkpm_bgk_shape_t calc_shape; // shape factor of the implicit step (self, or with a partner)
  struct gkyl_array *f_lte; // corrected unit Maxwellian in w, 3 modes per velocity cell
  gkyl_pkpm_bgk_collisions *up_bgk; // updater
  vm_pkpm_bgk_kinetic_rhs_t kinetic_rhs; // the explicit kinetic term, or nothing
};

struct vm_pkpm_source_bgk;

// Compute the energy relaxation of the temperature source of a species for its fluid aspect, and
// the rate of the distributions.
typedef void (*vm_pkpm_source_bgk_calc_fluid_t)(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_source_bgk *src,
  const struct gkyl_array *fluidin
);

// Accumulate the temperature source of a species onto the kinetic right-hand side.
typedef void (*vm_pkpm_source_bgk_kinetic_rhs_t)(
  gkyl_vlasov_app *app, struct vm_species *kin, struct vm_pkpm_source_bgk *src,
  const struct gkyl_array *fin, struct gkyl_array *rhs_f
);

// BGK-form temperature source, with its rate and energy relaxation at the configuration-space
// nodes.
struct vm_pkpm_source_bgk {
  enum gkyl_source_bgk_id source_bgk_id; // type of source
  bool is_implicit; // backward Euler in each SSP-RK3 stage
  bool has_implicit_coll; // the implicit step includes the implicit BGK collisions of the species
  struct gkyl_array *rate; // source rate nu_Q at the nodes
  struct gkyl_array *vtsq; // source temperature over the mass, T_Q/m, at the nodes
  struct gkyl_array *shape; // rate (explicit) or shape factor (implicit) of the distributions
  struct gkyl_array *temp_ratio; // temperature before the implicit step over that after it
  struct gkyl_array *f_lte; // corrected unit Maxwellian in w, 3 modes per velocity cell
  gkyl_pkpm_temp_source *up_temp; // thermal-energy relaxation of the fluid state
  gkyl_pkpm_bgk_collisions *up_bgk; // relaxation of the distributions
  vm_pkpm_source_bgk_calc_fluid_t calc_fluid; // the explicit fluid term of the stage, or nothing
  vm_pkpm_source_bgk_kinetic_rhs_t kinetic_rhs; // the explicit kinetic term, or nothing
};

struct vm_pkpm_lbo_collisions;

// Compute the primitive moments of the self LBO of a species.
typedef void (*vm_pkpm_lbo_moms_t)(
  gkyl_vlasov_app *app, const struct vlasov_species *species, struct vm_pkpm_lbo_collisions *lbo,
  const struct gkyl_array *fin
);

// Accumulate the self LBO of a species onto rhs.
typedef void (*vm_pkpm_lbo_kinetic_rhs_t)(
  gkyl_vlasov_app *app, const struct vm_species *kin, struct vm_pkpm_lbo_collisions *lbo,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

struct vm_pkpm_lbo_collisions {
  // The operator at the configuration-space nodes.
  struct gkyl_array *nu; // collision frequency of the operator at the nodes
  gkyl_pkpm_lbo_moms *up_moms; // primitive moments at the nodes
  gkyl_dg_updater_lbo_pkpm_nodal *up_coll; // the operator at the nodes
  vm_pkpm_lbo_moms_t calc_moms; // the primitive moments at the nodes
  vm_pkpm_lbo_kinetic_rhs_t kinetic_rhs; // the operator

  struct gkyl_array *prim_moms; // [u, vtsq] at the nodes
  struct gkyl_array *nu_self; // self-collision frequency at the nodes (given or computed)
};

// Records of the fluid positivity limiter (gkyl_dg_fluid_limiter_positivity): the per-cell
// count [cells scaled for the density, for the internal energy, inadmissible averages], and
// the statistics per integrated-moment interval, which append the number of limiter
// applications.
enum vm_pkpm_positivity_record { PKPM_POS_NUM_COUNT = 3, PKPM_POS_NUM_STAT = 4 };

// PKPM-only state of the kinetic aspect of a PKPM species (struct vm_species): the distributions [F, G, M0_perp, N_perp] on the grid of
// the normalized velocity and everything the kinetic right-hand side reads
struct vm_pkpm_kinetic {
  struct gkyl_range
    local_ext_conf; // local range extended in configuration space only (moments, distribution BCs, sync)
  struct gkyl_array *blk_in,
    *blk_out; // one-block (F or G) scratch for configuration x phase products
  struct gkyl_array *f_no_J_host; // host array of the output distributions (fnew on CPU)

  struct vm_pkpm_species_moment moms_diag; // for computing pkpm moments diagnostics
  // Raw moments of the normalized distributions (mass 1), with mu, m1, m2 = int (1, w, w^2)
  // M0_perp dw and n0 = int N_perp dw. nmoms: the moments of the update of the stage state, the
  // constraint moments [M0, M2, M0_G, M1, mu (3)] followed by the flux moments [M3, M1_G, m1 (3),
  // m2/2 + n0 (3)]. rhs_nmoms: the constraint moments of the configuration-pass right-hand side.
  struct vm_pkpm_species_moment nmoms;
  struct vm_pkpm_species_moment rhs_nmoms;
  struct gkyl_array *
    cmoms; // the constraints [M0(F), M1(F), (M2(F) + 2 M0(G))/3, int M0_perp dw (x, y, z)], [1, 0, 1, 0, 0, 0] when the closures hold
  struct gkyl_array *cmoms_host; // host copy for output
  struct gkyl_array *
    grad_u; // gradient of u for the sources: in-cell plus the blended face lift, cdim x 3 expansions
  struct gkyl_array *theta; // T_perp/T = M0(G)
  // Copies of the flow velocity and of [xi, xi^2, p] of the fluid aspect, set with them
  // (vm_pkpm_species_calc_pkpm_vars).
  struct gkyl_array *u, *xi;
  // Components of the flow velocity and of the magnetic field unit vector along the dual vectors
  // of the grid, e^d . u and e^d . b (cdim expansions each), set with the flow
  // (vm_pkpm_species_calc_pkpm_vars): the volume terms of the blocks and of the fluid take them.
  struct gkyl_array *u_contra;
  struct gkyl_array *b_contra;
  // Dual vectors of the grid, [e^d_x, e^d_y, e^d_z] per direction d (3 cdim expansions), which
  // the configuration-flux couplings of the stored first-harmonic operator and the volume term
  // of the fluid take.
  struct gkyl_array *dual;
  struct gkyl_dg_calc_pkpm_vars *calc_pkpm_vars; // Updater for the closures and the constraints
  struct gkyl_array *grad_xi; // gradient of [xi, ...] (grad_u layout; blocks (d, 0) hold d_d xi)
  struct gkyl_array *grad_ln_n; // grad(ln n), cdim expansions
  struct gkyl_array *c_0; // normalization closure (zeroth w moment of F)
  struct gkyl_array *alpha_0; // pressure force a_P/xi closing the first w moment
  struct gkyl_array *c_h; // heating rate closing the scalar second moment M2(F) + 2 M0(G)
  struct gkyl_array *a_perp; // perpendicular force closing int M0_perp dw [x, y, z]
  // [alpha_0, c] of the last stage of the last completed step: the closures of the first stage
  // of a step take the speeds of the velocity-domain edges from them. Written with the species.
  struct gkyl_array *closure_step;
  bool closure_from_step; // the stage is the first of a step (set with the moments of the stage)
  struct gkyl_array *closure_step_host; // host copy for output
  struct gkyl_array
    *conf_flux_surf; // stored modal configuration-space kinetic fluxes, [dir][side][block][mode]
  struct gkyl_array *flux_blend; // weight of the label-paired flux of each lower face, [dir]
  struct gkyl_array *rate_surf; // kinetic time-step rate of each lower face, [dir]
  struct gkyl_array *vel_flux_surf; // stored modal v_par kinetic fluxes
  struct gkyl_dg_pkpm_harm_vol
    *harm_vol; // modal volume integrals of the first-harmonic terms (configuration pass)
  struct gkyl_array *harm_coef; // stored operator of the stage (gkyl_pkpm_harm_ops.h)
  struct gkyl_array *harm_wnode; // raw w-flux values of the stage at the w-face nodes
  struct gkyl_dg_pkpm_harm_exp *harm_exp; // gyrophase-mixing integrating factor of the first harmonic
  struct gkyl_array *harm_exp_coef; // its field (q/m) B frozen at the start of the step
  struct gkyl_array *harm_exp_nu; // gyrophase-mixing rate at the phase nodes, frozen per step
  struct gkyl_array *harm_exp_act; // configuration cells with a damped node (momentum restoration)
  struct gkyl_array *harm_exp_col; // w integrals of F and M0_perp of the restoration
  struct gkyl_dg_pkpm_remap_flux_surf
    *calc_face_flux; // configuration-space face flux updater (kinetic and fluid)
  struct gkyl_dg_pkpm_vel_flux_surf *calc_vel_flux; // v_par flux updater
  struct gkyl_dg_eqn *eqn_kinetic_conf; // equation object of the configuration pass
  struct gkyl_dg_eqn *eqn_kinetic_vel; // equation object of the velocity pass
  gkyl_hyper_dg *slvr_kinetic_conf; // hyper_dg over the configuration directions
  gkyl_hyper_dg *slvr_kinetic_vel; // hyper_dg over v_par
  long
    num_null_closure; // accumulated count of closure nodes nulled (M0 <= 0 or a non-positive determinant)
  double closure_cond_min; // smallest det/det0 of the closure solves over the run
  // both for the stages of the step in progress, added to the run when the step completes
  long num_null_closure_step;
  double closure_cond_min_step;
  bool closure_null_warned; // the velocity-extent warning was printed
  // Diagnostic output: the variables
  // [u (3), T_perp/m, a_P, div b, bb:grad u, T_perp/m div b, xi, c]
  struct gkyl_array *vars_io;
  struct gkyl_array *vars_io_host;
  int num_face_nodes; // Transverse Gauss-Legendre nodes of a configuration face, per direction
  // reflecting walls of the distributions (0 at other walls): the mirror image in the ghost
  // cell's field-aligned coordinates, from b in the skin and ghost cells
  struct gkyl_bc_pkpm_species_reflect *bc_lo_reflect[3];
  struct gkyl_bc_pkpm_species_reflect *bc_up_reflect[3];
  // absorbing walls (0 at other walls): theta mirrored (even image) into the ghost cells, whose
  // empty G has no T_perp/T of its own, so that its face averages are the interior wall traces
  struct gkyl_bc_basic *bc_lo_theta[3], *bc_up_theta[3];
  bool bc_is_absorb; // whether any boundary is absorbing (wall fluxes from the kinetic upwind flux)

  enum gkyl_collision_id collision_id; // type of collisions
  struct vm_pkpm_lbo_collisions lbo; // collisions object
  struct vm_pkpm_bgk_collisions bgk; // BGK collisions object
  struct vm_coll_cross cross; // cross-species collisions (LBO or BGK)
  // Stage combination of a species whose implicit kinetic relaxation carries a temperature change
  // (implicit BGK with partners, implicit temperature source): the stages combine the
  // distributions with weights that are linear in the physical second moments.
  bool has_stage_weights;
  struct gkyl_array *stage_lam; // temperature factor of the implicit steps of this step, at the nodes
  gkyl_pkpm_stage_weights *up_stage_weights; // the weighted combination

  struct vm_pkpm_source src; // source object
  struct vm_pkpm_source_bgk src_bgk; // temperature source object
  double bflux
    [2 *
     GKYL_MAX_CDIM]; // particle loss rate through the absorbing walls [lower, upper] per direction (stage)
  gkyl_dynvec bflux_diag; // the loss rates on the cadence of the integrated moments
  bool is_first_bflux_write_call;
};

// fluid aspect of a PKPM species: the fluid state [rho, rho ux, rho uy, rho uz, E] and
// everything the fluid right-hand side reads
struct vm_pkpm_fluid {
  struct gkyl_array *
    moms; // kinetic coupling moments [p_par, p_perp, q_par, q_perp, s (3), r (3)] = [p M2, p M0_G, p xi M3, p xi M1_G, p m1, p xi (m2/2 + n0)]

  // Configuration-space variables of the update (p=1).
  struct gkyl_array *u; // flow velocity [ux, uy, uz], nodal quotient M/rho (the weak division at p=1)
  struct gkyl_array *xi; // thermal speed and scalar pressure [xi, xi^2, p] of the fluid state (nodal)
  struct gkyl_array *xi3; // copy of [xi, xi^2, p] for the gradient (only xi is read downstream)
  struct gkyl_array *scratch; // one-expansion scratch for weak products
  struct gkyl_array *
    fluid_no_J; // PHYSICAL fluid state [rho, M, E] of the stage (position-map Jacobian divided out)
  struct gkyl_array *fluid_no_J_host; // host copy of fluid_no_J for I/O
  struct gkyl_array *moms_no_J; // physical coupling moments (diagnostics)
  struct gkyl_array *rho; // physical mass density of the stage (leading block of fluid_no_J);
    // vm_pkpm_species_moment_diag_calc overwrites it with n = rho/m
  struct gkyl_array *rho3; // [rho, 0, 0] for the weak-gradient kernels
  struct gkyl_array
    *mom3; // momentum block of the fluid array (scratch for the 3-component consumers)
  struct gkyl_array *grad_rho; // gradient of [rho, 0, 0] (scratch)
  struct gkyl_array *fluid_flux_surf; // stored modal fluid fluxes [F_rho, F_x, F_y, F_z, F_E]
  struct gkyl_array *rate_surf; // fluid time-step rate of each lower face, [dir]

  struct gkyl_dg_calc_pkpm_vars *calc_pkpm_vars; // Updater for the configuration-space variables
  struct gkyl_dg_eqn *eqn_fluid; // fluid equation object
  gkyl_hyper_dg *slvr_fluid; // hyper_dg for the fluid equations
  struct gkyl_array
    *pos_count; // per-cell record of the positivity limiter [rho, e, avg] (cumulative)
  struct gkyl_array *pos_io,
    *pos_io_host; // the record as cell averages of a p=1 field for IO
  long pos_count_since
    [PKPM_POS_NUM_STAT]; // limiter counts [rho, e, avg, applications] since the last integrated-moment call
  // the per-cell record and the applications of the limiter in the step in progress, added to the
  // records of the run when the step completes
  struct gkyl_array *pos_count_step;
  long pos_num_apply_step;
  gkyl_dynvec pos_stat; // the counts per integrated-moment interval, summed over ranks
  bool is_first_pos_stat_write_call; // flag for the positivity statistics dynvec written first time

  // Diagnostic output: the pressure tensor and heat flux [P_ij (6), q_i (3)] of the fluid equations
  struct gkyl_array *prim_io;
  struct gkyl_array *prim_io_host;
  struct gkyl_array *fluid_flux_surf_host; // host mirror of the stored fluid fluxes (GPU only)
  struct gkyl_dg_pkpm_mom_diffusion *mom_diff; // momentum diffusion on the position map

  // What the fluid right-hand side needs from the sources of the kinetic aspect, set by the
  // source objects and the staging phases: the fluid image J [rho, M, E] of the source profile
  // with the rate of the stage, and the energy relaxation of the explicit temperature source.
  const struct gkyl_array *src_fluid; // fluid image of the source profile (0 without a source)
  double src_scale; // rate factor of the stage (0 without a source)
  bool has_src_bgk_rhs; // flag to indicate there is an explicit temperature source
  struct gkyl_array *src_bgk_rhs; // its energy relaxation of the stage
  // Kinetic collision partners: the momentum and energy their cross operators receive from this
  // species per unit time, [d(m M1)/dt (3), d(m M2)/dt]; the right-hand side takes the opposite.
  int num_kin_exch;
  const struct gkyl_array *kin_exch[GKYL_MAX_SPECIES];
};

// ---- kinetic and fluid aspect objects ----
// species data
struct vm_species {
  struct gkyl_vlasov_kinetic_species info; // data for species

  char name[128]; // Species name.
  double charge, mass; // Charge and mass.

  struct gkyl_basis basis; // Phase-space basis.
  struct gkyl_basis basis_vel; // Velocity-space basis.
  struct gkyl_basis *basis_on_dev; // Pointer to phase-space basis on device.

  struct gkyl_job_pool *job_pool; // Job pool
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext; // local, local-ext phase-space ranges
  struct gkyl_range global, global_ext; // global, global-ext phase-space ranges

  struct gkyl_comm *comm; // communicator object for phase-space arrays
  int nghost[GKYL_MAX_DIM]; // number of ghost-cells in each direction

  struct gkyl_rect_grid grid_vel; // velocity space grid
  struct gkyl_range local_vel, local_ext_vel; // local, local-ext velocity-space ranges

  struct gkyl_array *f, *f1, *fnew; // arrays for updates
  struct gkyl_array *cflrate; // CFL rate in each cell
  struct gkyl_array *bc_buffer; // buffer for BCs (used by bc_basic)
  // buffers of the fixed-function BCs per direction (allocated for the edges that have one)
  struct gkyl_array *bc_buffer_lo_fixed[3], *bc_buffer_up_fixed[3];

  struct gkyl_array *f_host; // Host-side distribution function for I/O on GPUs.
  struct gkyl_array *cflrate_host; // Host-side cflrate for I/O on GPUs.
  bool write_cell_avg; // Boolean for only writing cell average of f.

  enum gkyl_field_id field_id; // Type of field equation.
  enum gkyl_model_id model_id; // type of Vlasov equation (e.g., non-relativistic vs. relativistic).
  enum gkyl_hamil_id hamil_id; // Representation of the equation-object Hamiltonian (hamil):
    // sparse/dense velocity-space expansion or phase-space expansion.
  enum gkyl_hamil_id mom_hamil_id; // Representation of the moment Hamiltonian (mom_hamil).
    // Differs from hamil_id for triad-GR: the equation Hamiltonian
    // is a phase-space expansion while moments use the dense
    // velocity-space (SR) Hamiltonian.

  struct gkyl_vlasov_velocity_map
    *vel_map; // Velocity-space mapping object (owns all velocity map arrays).
  struct gkyl_vlasov_position_map
    *pos_map; // Configuration-space mapping object (acquired reference to the app's pos_map).

  struct gkyl_array *f_no_J; // Distribution function without velocity-space Jacobian.
    // When using uniform velocity-space mesh, just stores the distribution function at that RK stage.
    // NULL for the kinetic aspect of a PKPM species, which computes it in fnew when needed.

  // Organization of the different equation objects and the required data.
  bool has_rad; // Do we have a radiation drag force?
  struct gkyl_array *rad; // array for radiation drag force.

  // Geometry
  struct vm_geom *geom; // Geometry structure for vm
  // Geometry of the triad and canonical Poisson-bracket models: the chart and the spacetime of the
  // app, with the velocity directions of the species.
  struct gkyl_vlasov_chart_geom_ctx chart_geom_ctx;

  // Organization of the different equation objects and the required data.
  struct gkyl_range
    mom_hamil_range; // Range Hamiltonian (for moments) is defined over (only velocity-space or all phase-space).
  struct gkyl_array
    *mom_hamil; // Specified Hamiltonian (for moments) function for canonical poisson bracket.
  struct gkyl_range
    hamil_range; // Range Hamiltonian is defined over (only velocity-space or all phase-space).
  struct gkyl_array *hamil; // Specified Hamiltonian function for canonical poisson bracket.
  struct gkyl_array *hamil_host; // Host-side Hamiltonian array for initial projection.
  struct gkyl_array *conf_poisson_tensor; // Configuration space Poisson tensor representation
  // Poisson tensor read by the configuration-space surface flux: the face-node storage
  // of the nodal triad kernels, otherwise the same array as conf_poisson_tensor.
  struct gkyl_array *conf_poisson_tensor_surf;
  struct gkyl_array
    *conf_poisson_tensor_host; // Host-side configuration space Poisson tensor representation
  union {
    // Special relativistic Vlasov-Maxwell model.
    struct {
      struct gkyl_array *gamma_inv; // array for 1/gamma = 1.0/sqrt(1 + p^2)
      struct gkyl_dg_calc_sr_vars *sr_vars; // updater for computing SR variables
    };
    // Canonical Poisson Bracket using specified Hamiltonian in phase space.
    struct {
      struct gkyl_array *h_ij; // Specified metric (covariant) for canonical poisson bracket
      struct gkyl_array *h_ij_host; // Host side metric array for initial projection
      struct gkyl_array *h_ij_inv; // Specified metric inverse for canonical poisson bracket
      struct gkyl_array *h_ij_inv_host; // Host side metric inverse array for initial projection
      struct gkyl_array *det_h; // Specified metric determinant
      struct gkyl_array *det_h_host; // Host side metric determinant
      struct gkyl_array *background_flows; // Specified background flows
      struct gkyl_array *background_flows_host; // Host side background flows
      struct gkyl_array *effective_potential; // Specified effective potential
      struct gkyl_array *effective_potential_host; // Host side effective potential
    };
  };

  struct vm_species_moment m1i; // for computing currents
  struct vm_species_moment m0; // for computing charge density
  struct vm_species_moment integ_moms; // integrated moments
  struct vm_species_moment *moms; // diagnostic moments
  struct gkyl_array *L2_f; // L2 energy f^2
  double *red_L2_f; // for reduction of integrated L^2 energy on GPU
  double *red_integ_diag; // for reduction of integrated moments on GPU
  gkyl_dynvec integ_L2_f; // integrated L^2 energy reduced across grid
  gkyl_dynvec integ_diag; // integrated moments reduced across grid
  bool is_first_integ_L2_write_call; // flag for integrated L^2 energy dynvec written first time
  bool is_first_integ_write_call; // flag for integrated moments dynvec written first time

  // boundary conditions on lower/upper edges in each direction
  struct gkyl_vlasov_bc lower_bc[3], upper_bc[3];
  // emitting wall sheath boundary conditions
  struct vm_emitting_wall bc_emission_lo;
  struct vm_emitting_wall bc_emission_up;
  bool emit_lo; // flag to indicate if there emission BCs
  bool emit_up;
  // Pointers to updaters that apply BC.
  struct gkyl_bc_basic *bc_lo[3];
  struct gkyl_bc_basic *bc_up[3];
  // To simplify BC application, store local skin and ghost ranges
  struct gkyl_range lower_skin[GKYL_MAX_DIM];
  struct gkyl_range lower_ghost[GKYL_MAX_DIM];
  struct gkyl_range upper_skin[GKYL_MAX_DIM];
  struct gkyl_range upper_ghost[GKYL_MAX_DIM];
  // Global skin/ghost ranges, valid (i.e. volume>0) in ranks abutting boundaries.
  struct gkyl_range global_lower_skin[GKYL_MAX_DIM];
  struct gkyl_range global_lower_ghost[GKYL_MAX_DIM];
  struct gkyl_range global_upper_skin[GKYL_MAX_DIM];
  struct gkyl_range global_upper_ghost[GKYL_MAX_DIM];

  int num_init; // Number of initial condition functions.
  struct vm_proj proj_init[GKYL_MAX_PROJ]; // projectors for initial conditions
  struct vm_background bg; // held background

  struct vm_lte lte; // object needed for the lte equilibrium

  struct vm_collisionless collisionless; // Collisionless terms.

  struct vm_lbo_collisions lbo; // LBO collisions object
  struct vm_bgk_collisions bgk; // BGK collisions object
  struct vm_source_bgk src_bgk; // temperature source object

  bool calc_bflux; // are we computing boundary fluxes?
  struct vm_boundary_fluxes bflux; // boundary flux object

  enum gkyl_source_id source_id; // type of source
  struct vm_source src; // applied source

  struct vm_pkpm_kinetic pkpm; // PKPM-only state (PKPM species)

  double *omega_cfl;

  // Pointer to various functions selected at runtime.
  void (*apply_ic_func)(gkyl_vlasov_app *app, struct vm_species *vms, double tm);
  double (*rhs_func)(
    gkyl_vlasov_app *app, struct vm_species *vms, const struct gkyl_array *fin,
    const struct gkyl_array *em, struct gkyl_array *rhs
  );
  double (*rhs_implicit_func)(
    gkyl_vlasov_app *app, struct vm_species *vms, const struct gkyl_array *fin,
    struct gkyl_array *rhs, double dt
  );
  // Moments of the implicit update over dt (computed for every species before
  // any rhs_implicit_func, which reads the moments of the collision partners).
  void (*calc_implicit_moms_func)(
    gkyl_vlasov_app *app, struct vm_species *vms, const struct gkyl_array *fin, double dt
  );
  // Source phases of a forward-Euler stage, run after every species' RHS:
  // moments that rescale adaptive sources, then the source onto the RHS.
  void (*calc_source_moms_func)(
    gkyl_vlasov_app *app, struct vm_species *vms, const struct gkyl_array *fin
  );
  void (*rhs_source_func)(
    gkyl_vlasov_app *app, struct vm_species *vms, double tcurr, struct gkyl_array *rhs
  );
  void (*bc_func)(
    gkyl_vlasov_app *app, const struct vm_species *vms, struct gkyl_array *f, double tcurr
  );
  // Read the distribution from a file and rebuild what the file does not carry.
  struct gkyl_app_restart_status (*from_file_func)(
    gkyl_vlasov_app *app, struct vm_species *vms, const char *fname
  );
  void (*release_func)(const gkyl_vlasov_app *app, const struct vm_species *vms);
  void (*step_f_func)(struct gkyl_array *out, double dt, const struct gkyl_array *inp);
  void (*combine_func)(
    struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
    const struct gkyl_array *arr2, const struct gkyl_range *rng
  );
  void (*copy_func)(
    struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
  );
  void (*write_func)(gkyl_vlasov_app *app, struct vm_species *vms, double tm, int frame);
  void (*write_lte_func)(gkyl_vlasov_app *app, struct vm_species *vms, double tm, int frame);
  void (*write_cfl_func)(gkyl_vlasov_app *app, struct vm_species *vms, double tm, int frame);
  void (*write_cell_avg_func)(gkyl_vlasov_app *app, struct vm_species *vms, double tm, int frame);
  void (*write_mom_func)(gkyl_vlasov_app *app, struct vm_species *vms, double tm, int frame);
  void (*calc_integrated_mom_func)(gkyl_vlasov_app *app, struct vm_species *vms, double tm);
  void (*write_integrated_mom_func)(gkyl_vlasov_app *app, struct vm_species *vms);
  void (*calc_L2_func)(gkyl_vlasov_app *app, struct vm_species *vms, double tm);
  void (*write_L2_func)(gkyl_vlasov_app *app, struct vm_species *vms);
};

// Velocity dimension written with the metadata of a species' phase-space files when its basis is
// a p=1 hybrid, whose id and component count alone do not fix the configuration/velocity split;
// 0 (not written) otherwise.
static inline int
vm_species_meta_num_vdim(const struct vm_species *vms)
{
  bool hybrid = vms->basis.b_type == GKYL_BASIS_MODAL_SER_HYBRID ||
                vms->basis.b_type == GKYL_BASIS_MODAL_TENSOR_HYBRID;
  return hybrid ? vms->basis_vel.ndim : 0;
}

// Source of a fluid species: the rate of the state (with the position-map Jacobian of the state),
// times scale (1, or the wall-loss rate of the source species over the source length).
struct vm_fluid_source {
  struct gkyl_array
    *source; // rate of the state, J-weighted like the state (num_equations components)
  struct gkyl_array *source_host; // physical rate (host), for I/O
  bool calc_bflux; // the source is scaled by the wall losses of source_species
  double source_length; // length over which the wall losses are replaced
  const struct vlasov_species *source_species; // species whose wall losses set the rate
  double scale; // factor of the source in the stage (1 without the boundary flux)
};

// Temperature source of an Euler fluid, d_t E = (nu_Q T_Q/m rho - nu_Q p)/(gas_gamma - 1).
// Explicit: the weak products of the coefficients (evaluated at the nodes, at the physical
// coordinates) in the right-hand side of every stage. Implicit: one backward-Euler step of the
// thermal energy at the Gauss-Legendre nodes in each stage (vlasov_stage_implicit), the fluid
// part of the step of a PKPM species.
struct vm_fluid_temp_source {
  bool is_on; // the species has a temperature source
  bool is_implicit; // backward Euler in each stage instead of the explicit update
  double inv_gamma_m1; // 1/(gas_gamma - 1)
  // rate of the explicit source onto the right-hand side (nothing without one)
  void (*rhs_func)(
    gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid,
    struct gkyl_array *rhs
  );
  // backward-Euler step of the implicit source in place (Euler or SR Euler)
  void (*implicit_func)(
    gkyl_vlasov_app *app, struct vm_fluid_species *f, double dt, struct gkyl_array *fluid
  );
  // explicit source of an Euler fluid
  struct gkyl_array *nu_temp; // nu_Q T_Q / m
  struct gkyl_array *nu; // nu_Q
  struct gkyl_array *nu_cfl; // cell average of nu_Q (its rate in the time step)
  struct gkyl_array *buf; // buffer for the weak products
  // implicit source of an Euler fluid, and both sources of an SR Euler fluid
  gkyl_pkpm_temp_source *up_temp; // backward-Euler step of the thermal energy at the nodes
  struct gkyl_array *rate; // nu_Q at the Gauss-Legendre nodes
  struct gkyl_array *vtsq; // T_Q / m at the Gauss-Legendre nodes
  // outputs of the step for the distributions of a PKPM species, which a fluid does not use
  struct gkyl_array *shape, *temp_ratio;
};

// fluid species data
struct vm_fluid_species {
  struct gkyl_vlasov_fluid_species info; // data for fluid

  char name[128]; // Species name.
  double charge, mass; // Charge and mass.
  struct vlasov_species *species; // The species this fluid aspect belongs to.

  struct gkyl_job_pool *job_pool; // Job pool
  struct gkyl_array *fluid, *fluid1, *fluidnew; // arrays for updates
  struct gkyl_array *cflrate; // CFL rate in each cell
  struct gkyl_array *bc_buffer; // buffer for BCs (used by bc_basic)

  struct gkyl_array *fluid_host; // host copy for use IO and initialization

  enum gkyl_eqn_type eqn_type; // type ID of equation
  int num_equations; // number of equations in species
  struct gkyl_wv_eqn *equation; // equation object
  bool has_poisson;
  // The GLM correction of an MHD fluid (Newtonian, SR and GR MHD).
  struct gkyl_array *mhd_speed; // Bound of the largest MHD speed of each cell (for c_h).
  double *red_mhd_speed; // Its largest value over the range (device memory on the GPU).
  struct gkyl_dg_eqn *mhd_eqn; // Equation object of the solver (acquired), whose c_h is set.
  // Function of the equation object (MHD, SR MHD or GR MHD) that sets its c_h.
  void (*mhd_set_glm_ch_func)(struct gkyl_dg_eqn *eqn, double glm_ch);
  bool glm_ch_adaptive; // c_h of each step is the largest MHD speed at its start.
  double glm_alpha; // Damping of psi, alpha of Mignone & Tzeferacos (2010) (0: none).
  double glm_dx_min; // Smallest physical cell size: the damping rate is alpha c_h/dx_min.
  // organization of the different equation objects and the required data and solvers
  union {
    // Applied advection
    struct {
      struct gkyl_array *app_advect; // applied advection
      struct gkyl_array *app_advect_host; // host copy for use in IO and projecting
    };
    // Euler/Isothermal Euler
    struct {
      // u: flow velocity (ux, uy, uz). p: pressure, vth^2*rho for isothermal Euler and
      // (gamma - 1)*(E - 1/2 rho u^2) for Euler.
      // Also a prim_vars and prim_vars_host array for I/O of (u,p)
      struct gkyl_array *u;
      struct gkyl_array *p;
      struct gkyl_array *prim_vars;
      struct gkyl_array *prim_vars_host;
      struct gkyl_dg_calc_fluid_vars
        *calc_fluid_vars; // Updater to compute fluid variables (flow velocity and pressure)
    };
    // SR Euler
    struct {
      // Primitive variables at the interior Gauss-Legendre nodes, [v_x, v_y, v_z, p, cs^2] (read by
      // the volume term), and the expansions [rho, v_x, v_y, v_z, p] written with each frame.
      struct gkyl_array *sr_prim;
      struct gkyl_array *sr_prim_out;
      struct gkyl_array *sr_prim_out_host;
      struct gkyl_dg_calc_sr_fluid_vars *calc_sr_fluid_vars; // Recovery.
    };
    // Newtonian and SR MHD (with the GLM members above)
    struct {
      // SR MHD: node primitive variables [v_x, v_y, v_z, p, 1/W^2] (0 for Newtonian MHD), read by
      // the volume term.
      struct gkyl_array *sr_mhd_prim;
      // The expansions [rho, u_x, u_y, u_z, p] written with each frame (u the three-velocity).
      struct gkyl_array *mhd_prim_out;
      struct gkyl_array *mhd_prim_out_host;
      struct gkyl_dg_calc_mhd_vars *calc_mhd_vars; // Recovery (SR), speed bound, GLM damping, output.
    };
    // Ten-moment
    struct {
      // The expansions [rho, u_x, u_y, u_z, p_xx, p_xy, p_xz, p_yy, p_yz, p_zz] written with each
      // frame.
      struct gkyl_array *ten_moment_prim_out;
      struct gkyl_array *ten_moment_prim_out_host;
      // Sources of the pressure tensor at the nodes (in the implicit source step) and primitive
      // output.
      struct gkyl_dg_calc_ten_moment_vars *calc_ten_moment_vars;
      double ten_moment_k0; // Closure parameter: the relaxation rate per thermal speed.
    };
    // Ultra-relativistic SR Euler
    struct {
      // Primitive variables at the interior Gauss-Legendre nodes, [v_x, v_y, v_z, p, 1/W^2] (read
      // by the volume term), and the expansions [e, v_x, v_y, v_z] written with each frame.
      struct gkyl_array *sr_ultra_rel_prim;
      struct gkyl_array *sr_ultra_rel_prim_out;
      struct gkyl_array *sr_ultra_rel_prim_out_host;
      struct gkyl_dg_calc_sr_ultra_rel_fluid_vars *calc_sr_ultra_rel_fluid_vars; // Recovery.
    };
    // GR Euler, ultra-relativistic GR Euler and GR MHD (with the GLM members above)
    struct {
      // Primitive variables at the interior Gauss-Legendre nodes,
      // [v^x, v^y, v^z, J sqrt(gamma) p, cs^2, 1/W^2] with J the Jacobian of the map of the grid
      // (read by the volume term), and the expansions [rho, v^x, v^y, v^z, p] or
      // [e, v^x, v^y, v^z] written with each frame.
      struct gkyl_array *gr_prim;
      struct gkyl_array *gr_prim_out;
      struct gkyl_array *gr_prim_out_host; // Output expansions on the host (I/O).
      // Recovery and integrated quantities.
      struct gkyl_dg_calc_gr_fluid_vars *calc_gr_fluid_vars;
    };
    // Canonical PB Fluid such as incompressible Euler or Hasegawa-Wakatani
    struct {
      struct gkyl_array *
        phi; // potential determined by canonical PB Poisson equation on local range used by updater
      struct gkyl_array *
        phi_global; // potential determined by canonical PB Poisson equation on global range given by Poisson solver
      struct gkyl_array *
        poisson_rhs_global; // global RHS of Poisson equation, simply an all-gather of, e.g., the vorticity
      struct gkyl_array *phi_host; // host copy for use IO
      struct gkyl_array
        *can_pb_n0; // background density gradient for driving turbulence in some fluid systems.
      // Rate of the adiabatic (alpha) coupling for the slowest box mode, alpha (1 + k_min^2)/k_min^2,
      // seeding the CFL rate so the explicit RK stepping of this stiff mode stays stable.
      double can_pb_alpha_cfl_rate;
      struct gkyl_array *
        epsilon; // Permittivity in Poisson equation, set to -1.0 for canonical PB Poisson equations.
      struct gkyl_array *
        kSq; // k^2 factor in Helmholtz equation needed for Hasegawa-Mima where we solve (grad^2 - 1) phi = RHS

      struct gkyl_range global_sub_range; // sub range of intersection of global range and local range
        // for solving Poisson equation on each MPI process in parallel

      struct gkyl_fem_poisson
        *fem_poisson; // Poisson solver for - nabla . (epsilon * nabla phi) - kSq * phi = rho.

      struct gkyl_array
        *alpha_surf; // Surface configuration space velocity (derivatives of potential, phi)
      struct gkyl_array *sgn_alpha_surf; // sign(alpha_surf) at quadrature points
      struct gkyl_array
        *const_sgn_alpha; // boolean for if sign(alpha_surf) is a constant, either +1 or -1
      struct gkyl_dg_calc_canonical_pb_fluid_vars
        *calc_can_pb_fluid_vars; // Updater for computing surface alpha and sources.
      struct gkyl_array
        *can_pb_energy_fac; // Factor in calculation of canonical PB energy diagnostic.
      struct gkyl_array_integrate *calc_can_pb_energy;
      double *red_can_pb_energy,
        *red_can_pb_energy_global; // Memory for use in GPU reduction of canonical PB energy.
    };
  };

  struct gkyl_dg_updater_fluid *advect_slvr; // Fluid equation solver
  // Numerical fluxes on the lower faces of each cell, filled by the solver in every stage (the
  // faces with a flux boundary condition hold its flux).
  struct gkyl_array *conf_flux_surf;

  // fluid diffusion
  bool has_diffusion; // flag to indicate there is applied diffusion
  struct gkyl_array *diffD; // array for diffusion tensor
  struct gkyl_dg_updater_diffusion_fluid *diff_slvr; // Fluid equation solver
  struct gkyl_dg_updater_diffusion_gen *diff_slvr_gen;

  // boundary conditions on lower/upper edges in each direction
  enum gkyl_species_bc_type lower_bc[3], upper_bc[3];
  // Pointers to updaters that apply BC.
  struct gkyl_bc_basic *bc_lo[3];
  struct gkyl_bc_basic *bc_up[3];
  // buffers of the fixed-function BCs per direction (allocated for the edges that have one)
  struct gkyl_array *bc_buffer_lo_fixed[3], *bc_buffer_up_fixed[3];
  // Held state of the inflow and open BCs: the initial condition, read in the ghost cells (NULL
  // without such an edge).
  struct gkyl_array *bc_inflow_fixed;
  // Positivity limiter and, with limit_fluid, characteristic slope limiter of an Euler-family fluid
  // or of the fluid aspect of a PKPM species (0 for other fluids), and the rules of the ghost cell
  // averages the slope limiter reads at the edges of the global domain whose ghost cells hold a
  // copy or a mirror image of the boundary cells (copy, absorbing, reflecting and no-slip edges).
  struct gkyl_dg_fluid_limiter *limiter;
  int num_lim_ghost; // number of such edges this rank holds
  struct gkyl_dg_limiter_ghost *lim_ghost[2 * GKYL_MAX_CDIM];
  // Absorbing walls of an Euler or isothermal Euler fluid: the wall flux stored on the faces of
  // the edges this rank holds, and the particle loss rate through them in the last stage.
  bool has_wall_flux; // some edge of the global domain is an absorbing wall
  bool wall_flux_edge[2 * GKYL_MAX_CDIM]; // [d] lower, [d + cdim] upper edge of d: absorbing
  struct gkyl_dg_eqn
    *wall_eqn; // equation object that integrates the wall flux (acquired; Euler fluids)
  struct gkyl_array *wall_flux_int; // integrated wall flux of the boundary cells (num_equations)
  double *red_wall_flux; // reduction of the integrated wall flux (device memory on GPUs)
  double wall_loss_rate; // particle loss rate through the absorbing walls (stage), all ranks

  // Position map: the state carries the position-map Jacobian J (constant in a cell) on a
  // non-identity map, and the solvers take it with the node geometry of the map (node_geom). On the
  // identity map the state is the physical one (fluid_no_J is NULL).
  bool weight_by_pos_jacob; // the state carries the position-map Jacobian
  struct gkyl_array *fluid_no_J; // physical state (NULL on the identity map)
  struct gkyl_array *em_no_J; // physical field of the explicit Lorentz force on a position map
  // Multiply a physical state by J in place over a range (no-op on the identity map).
  void (*weight_func)(gkyl_vlasov_app *app, struct gkyl_array *arr, const struct gkyl_range *range);

  // Mapping mapc2p (an Euler or isothermal Euler fluid): the state is J times the physical state,
  // with J the Jacobian of the map, and the solver reads it with the geometry of the map at the
  // p + 1 Gauss-Legendre nodes per direction (dg_geom, on the host) through its node geometry. The
  // physical state of the output is the state times the reciprocal of the projection of J at
  // those nodes (fluid_no_J, with its host array fluid_no_J_host).
  // In a chart of flat space other than the Cartesian one (geometry.chart; with or without mapc2p,
  // whose map then gives the coordinates of the chart) the solve is the same with the metric of
  // the chart in the node geometry: the state is J sqrt(gamma) [rho, S_i, E], with the momentum
  // covariant in the basis of the chart and sqrt(gamma) its volume element.
  bool is_mapped; // the grid is mapped by mapc2p or has a chart of flat space
  bool is_chart; // the coordinates are those of a chart of flat space other than the Cartesian
  struct gkyl_chart_metric_ctx chart_ctx; // context of the metric of the chart
  // geometry of the map (acquired from the geometry of the app; 0 without the map)
  struct gkyl_dg_geom *dg_geom;
  // Stationary state of the initial condition (0 unless the species takes one).
  struct gkyl_gr_stationary_cons *stationary;
  // Node geometry of the grid for the Euler-family fluids (0 for the other fluids), acquired from
  // the geometry of the app: that of mapc2p, of the position map or of the identity, for a general
  // relativistic fluid in the spacetime of the app. The solvers of the Euler, isothermal Euler and
  // general relativistic fluids read it, and the slope limiter of every one of them, with the
  // frames of the cell centers.
  struct gkyl_dg_node_geom *node_geom;
  struct gkyl_array *fluid_no_J_host; // host array of fluid_no_J (0 without the map)
  // The physical state of a state for the output and its primitive variables: the state itself on
  // the identity map, or its division by J into fluid_no_J (on the mapping mapc2p over the local
  // range).
  const struct gkyl_array *(*physical_out_func)(
    gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
  );
  // The state of the file of an Euler or isothermal Euler fluid: physical_out_func, or in a chart
  // of flat space the state without the Jacobian of the map (the physical state times the volume
  // element of the chart).
  const struct gkyl_array *(*written_func)(
    gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
  );
  // Flow velocity and pressure of a state for the output and the diagnostics of an Euler or
  // isothermal Euler fluid (in a chart of flat space: the contravariant velocity). The pressure of
  // the evolved state carries the Jacobian of the map.
  void (*out_prim_vars_func)(
    gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
  );
  // Flux boundary condition of each edge this rank holds ([d] lower, [d + cdim] upper edge of
  // d): the absorbing walls, the copy and reflecting edges of the Euler, isothermal Euler and
  // general relativistic fluids, and the axis of a chart.
  enum gkyl_dg_fluid_flux_bc flux_bc[2 * GKYL_MAX_CDIM];
  // Boundary condition of the surface of the excised cells, and its flux boundary condition.
  enum gkyl_species_bc_type excision_bc;
  enum gkyl_dg_fluid_flux_bc excision_flux_bc;
  // Wedge directions of the mapping mapc2p (the map repeats up to a rotation over their extent):
  // their ghost cells take the periodic image, and on the ranks that hold the edge the momentum
  // there is rotated (0 for the edges this rank does not hold and for the other directions).
  int num_wedge_dirs;
  int wedge_dirs[GKYL_MAX_CDIM];
  struct gkyl_dg_bc_wedge *wedge_lo[GKYL_MAX_CDIM], *wedge_up[GKYL_MAX_CDIM];

  struct vm_fluid_temp_source tsrc; // temperature source (Euler)

  struct gkyl_array *integ_mom; // Integrated moments
  double *red_integ_diag; // for reduction on GPU
  gkyl_dynvec integ_diag; // Integrated moments reduced across grid
  bool is_first_integ_write_call; // flag for int-moments dynvec written first time

  bool has_app_accel; // the force includes an applied acceleration (app_accel or a held background)
  bool app_accel_evolve; // flag to indicate applied acceleration is time dependent
  struct gkyl_array *app_accel; // applied acceleration: that of app_accel plus bg.accel
  struct gkyl_array *app_accel_host; // host copy for projecting (NULL without app_accel)
  gkyl_proj_on_basis *app_accel_proj; // projector for acceleration (NULL without app_accel)
  // applied acceleration times the Jacobian of the map, at the nodes of the geometry (host; on
  // the mapping mapc2p with app_accel, else NULL)
  struct gkyl_array *app_accel_jac;
  struct vm_background bg; // held background

  struct vm_coll_cross coll_cross; // collisions of a fluid species with other species (exchange)

  // Positivity limiter of the fluid state (a no-op without a limiter).
  void (*positivity_func)(
    gkyl_vlasov_app *app, struct vm_fluid_species *f, struct gkyl_array *fluid
  );

  // Forces in the fluid's own RHS: the applied acceleration in every case (with the pressure
  // gradient it may balance), and with it the Lorentz force of a Maxwell field coupled explicitly
  // (use_explicit_sources). With the implicit fluid-EM coupling the solve applies the Lorentz force.
  bool has_explicit_force; // the RHS of the fluid applies a force
  struct gkyl_array *qmem; // [a, q/m B]: acceleration (applied + q/m E) and q/m times B (NULL
    // unless the field is coupled explicitly; always allocated for a PKPM species)
  struct gkyl_array *mom; // momentum density, for the current of the explicit coupling (same)
  void (*rhs_force_func)(
    gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid,
    const struct gkyl_array *em, struct gkyl_array *rhs
  );
  // Source of the equation in the fluid's own RHS, from the state the solver takes (the damping of
  // psi of MHD; nothing for the other fluids).
  void (*rhs_eqn_source_func)(
    gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid,
    struct gkyl_array *rhs
  );
  // Start of a stage of a time step (stage 1 is the start of the step) with the state of the
  // stage: MHD with an adaptive c_h sets c_h of the step; nothing for the other fluids.
  void (*stage_start_func)(
    gkyl_vlasov_app *app, struct vm_fluid_species *f, int stage, const struct gkyl_array *fluid
  );

  // fluid source
  enum gkyl_source_id source_id; // type of source
  struct vm_fluid_source src; // applied source

  struct vm_pkpm_fluid pkpm; // PKPM-only state (PKPM species)

  double *omegaCfl_ptr;

  // Pointers to functions selected at runtime.
  void (*apply_ic_func)(gkyl_vlasov_app *app, struct vm_fluid_species *f, double t0);
  double (*rhs_func)(
    gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid,
    const struct gkyl_array *em, struct gkyl_array *rhs
  );
  // Source onto the RHS, run after every species' RHS.
  void (*rhs_source_func)(gkyl_vlasov_app *app, struct vm_fluid_species *f, struct gkyl_array *rhs);
  void (*step_f_func)(struct gkyl_array *out, double dt, const struct gkyl_array *inp);
  void (*combine_func)(
    struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
    const struct gkyl_array *arr2, const struct gkyl_range *rng
  );
  void (*copy_func)(
    struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
  );
  void (*bc_func)(gkyl_vlasov_app *app, const struct vm_fluid_species *f, struct gkyl_array *fluid);
  // Slope and positivity limiters of a stepped state, then the BCs (set by the equation type).
  void (*limiter_func)(gkyl_vlasov_app *app, struct vm_fluid_species *f, struct gkyl_array *fluid);
  // Read the fluid state from a file and rebuild what the file does not carry.
  struct gkyl_app_restart_status (*from_file_func)(
    gkyl_vlasov_app *app, struct vm_fluid_species *f, const char *fname
  );
  // Function pointers for computing primitive/auxiliary variables,
  // and also write method, release method, and method for calculating integrated quantities.
  void (*prim_vars_func)(
    gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
  );
  void (*calc_integrated_mom_func)(gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm);
  // Euler and isothermal Euler: the cell average of the energy density times the Jacobian of the
  // map (E, or the kinetic energy (1/2) rho u.u of component 4 plus the isothermal free energy
  // v_t^2 rho ln rho) of the evolved state, in component 6 of integ_mom.
  void (*integrated_energy_func)(
    gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid
  );
  // Energy of the evolved state as the integrated diagnostics sum it, over the cells of this rank
  // (no reduction across ranks), with integ_mom as scratch; NULL for a species without one. The
  // staggered operator split books with it the energy its source steps move.
  double (*energy_local_func)(gkyl_vlasov_app *app, struct vm_fluid_species *f);
  void (*write_func)(gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm, int frame);
  // Write of the frames after frame 0 (write_func, or nothing for a static species).
  void (*write_frame_func)(gkyl_vlasov_app *app, struct vm_fluid_species *f, double tm, int frame);
  void (*write_integrated_mom_func)(gkyl_vlasov_app *app, struct vm_fluid_species *f);
  void (*release_func)(const gkyl_vlasov_app *app, struct vm_fluid_species *f);
};

// RK buffers of a species: the solution (f, fluid), the first-stage buffer
// (f1, fluid1) and the new-stage buffer (fnew, fluidnew).
enum vm_rk_buf { VM_RK_F, VM_RK_F1, VM_RK_FNEW };

// ---- species container ----
// A species owns a kinetic aspect (kinetic), a fluid aspect (fluid) or, a PKPM
// species, both; an absent one is NULL. Per-aspect operations apply to the
// aspects present; the staging phases, the explicit field coupling, the
// diagnostics, output and restart of the species as a whole and the release are
// dispatched through the function pointers below, set by the constructors.
struct vlasov_species {
  enum gkyl_species_type type; // Which aspects this species owns.

  // Identity, copied into each aspect at construction and never changed after.
  char name[128]; // Species name.
  double charge, mass; // Charge and mass.

  struct vm_species *kinetic; // kinetic aspect (NULL if absent)
  struct vm_fluid_species *fluid; // fluid aspect (NULL if absent)

  // Staging phases that fill the pre-RHS auxiliary arrays. calc_self_moms:
  // moments of the species' own stage state (kinetic: LBO moments and boundary
  // corrections, explicit BGK moments, target moments of the explicit temperature
  // source; fluid: node values of the state for collision partners). The stage
  // distribution is passed non-const because a PKPM species projects its first-harmonic
  // blocks in place. calc_coupled_vars: quantities that read other species or
  // the fluid state, i.e. LBO cross-collision moments (kinetic) and primitive
  // variables (fluid); it runs after every species' self moments. BGK cross
  // moments are formed inside the BGK RHS.
  void (*calc_self_moms_func)(
    gkyl_vlasov_app *app, struct vlasov_species *sp, int stage, struct gkyl_array *fin,
    const struct gkyl_array *fluidin
  );
  void (*calc_coupled_vars_func)(
    gkyl_vlasov_app *app, struct vlasov_species *sp, const struct gkyl_array *fin,
    const struct gkyl_array *fluidin
  );
  // Update of the stepped state at the end of a forward-Euler stage, after
  // step_f and before the boundary conditions (empty for kinetic and fluid
  // species).
  void (*finish_stage_func)(
    gkyl_vlasov_app *app, struct vlasov_species *sp, int stage, double dt, struct gkyl_array *fout,
    struct gkyl_array *fluidout
  );
  // Accumulate the species' coupling onto the field's target array. Maxwell: the
  // current onto the EM RHS (kinetic species; Euler fluids with
  // use_explicit_sources). Poisson: the weighted number density onto the source
  // of each potential (target unused). Empty for the null field and all other
  // fluid species.
  void (*accumulate_field_coupling_func)(
    gkyl_vlasov_app *app, struct vlasov_species *sp, const struct gkyl_array *fin,
    const struct gkyl_array *fluidin, struct gkyl_array *target
  );
  // Accumulate weight times the cell average of the physical density of the species (see
  // vlasov_species_accumulate_omega_sq).
  void (*accumulate_omega_sq_func)(
    gkyl_vlasov_app *app, struct vlasov_species *sp, const struct gkyl_array *fin,
    const struct gkyl_array *fluidin, double weight, struct gkyl_array *buffer,
    struct gkyl_array *omega_sq
  );
  // Completion of a time step, once its last stage has been accepted (empty for
  // kinetic and fluid species).
  void (*complete_step_func)(gkyl_vlasov_app *app, struct vlasov_species *sp);
  // Discard what the species recorded since its last completed step (empty for kinetic
  // and fluid species).
  void (*discard_step_func)(gkyl_vlasov_app *app, struct vlasov_species *sp);
  // Diagnostics, output and restart of the species as a whole (those of the aspect
  // of a kinetic or of a fluid species; a PKPM species forms its diagnostics from
  // both aspects and names the files of both).
  void (*calc_integrated_mom_func)(gkyl_vlasov_app *app, struct vlasov_species *sp, double tm);
  void (*write_func)(gkyl_vlasov_app *app, struct vlasov_species *sp, double tm, int frame);
  void (*write_mom_func)(gkyl_vlasov_app *app, struct vlasov_species *sp, double tm, int frame);
  void (*write_integrated_mom_func)(gkyl_vlasov_app *app, struct vlasov_species *sp);
  struct gkyl_app_restart_status (*read_from_frame_func)(
    gkyl_vlasov_app *app, struct vlasov_species *sp, int frame
  );
  // Collision data of a species with a fluid aspect (that of the kinetic aspect of a PKPM species,
  // of the fluid aspect of a fluid species; NULL for a kinetic species), for its partners.
  struct vm_coll_cross *coll_cross;
  // Number of particles per unit time the species loses through its walls, from the boundary
  // fluxes of the stage (kinetic species: known once its right-hand side is; PKPM species: once
  // its self moments are; zero for a fluid species).
  double (*wall_loss_rate_func)(gkyl_vlasov_app *app, const struct vlasov_species *sp);
  // Release the aspects of the species and the container's allocations.
  void (*release_func)(const gkyl_vlasov_app *app, struct vlasov_species *sp);
};

/** vlasov_species API: type-agnostic operations on the species container (vlasov_species.c). */

/**
 * Construct a species from its input: validate the declared type against the
 * input blocks (a kinetic species needs a velocity grid and no fluid equation;
 * a fluid species needs an equation and no velocity grid; a PKPM species needs
 * a velocity grid and no fluid equation) and dispatch to the typed constructor.
 * The field must already be constructed.
 *
 * @param app Vlasov app object
 * @param inp Species input
 * @param sp Species container to construct
 */
void vlasov_species_init(
  struct gkyl_vlasov_app *app, const struct gkyl_vlasov_species *inp, struct vlasov_species *sp
);

/**
 * Construct a kinetic species: allocate the kinetic aspect, store its input
 * block and identity, and set the container's methods. The aspect is then
 * initialized by vm_species_init.
 *
 * @param app Vlasov app object
 * @param inp Species input
 * @param sp Species container to construct
 */
void vlasov_kinetic_species_init(
  struct gkyl_vlasov_app *app, const struct gkyl_vlasov_species *inp, struct vlasov_species *sp
);

/**
 * Construct a fluid species: allocate the fluid aspect, store its input block
 * and identity, and set the container's methods. The aspect is then initialized
 * by vm_fluid_species_init.
 *
 * @param app Vlasov app object
 * @param inp Species input
 * @param sp Species container to construct
 */
void vlasov_fluid_species_init(
  struct gkyl_vlasov_app *app, const struct gkyl_vlasov_species *inp, struct vlasov_species *sp
);

/**
 * Construct a PKPM species: allocate both aspects, store their input blocks and
 * the identity, and set the container's methods. The aspects are then
 * initialized together by vm_pkpm_species_init (vlasov_species_init_pkpm).
 *
 * @param app Vlasov app object
 * @param inp Species input
 * @param sp Species container to construct
 */
void vlasov_pkpm_species_init(
  struct gkyl_vlasov_app *app, const struct gkyl_vlasov_species *inp, struct vlasov_species *sp
);

/**
 * Compute the moments of the species' own stage state needed by its RHS: LBO
 * moments and boundary corrections, explicit BGK moments, target moments of the
 * explicit temperature source; node values of a fluid state for collision partners
 * (staging phase 1).
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param stage SSP-RK3 stage (1, 2 or 3)
 * @param fin Stage distribution function (NULL if no kinetic aspect)
 * @param fluidin Stage fluid moments (NULL if no fluid aspect)
 */
void vlasov_species_calc_self_moms(
  gkyl_vlasov_app *app, struct vlasov_species *sp, int stage, struct gkyl_array *fin,
  const struct gkyl_array *fluidin
);

/**
 * Compute the coupled variables (staging phase 2): LBO cross-collision moments
 * (kinetic) or primitive variables (fluid). Must run after phase 1 for all
 * species.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param fin Input distribution function (NULL if no kinetic aspect)
 * @param fluidin Input fluid moments (NULL if no fluid aspect)
 */
void vlasov_species_calc_coupled_vars(
  gkyl_vlasov_app *app, struct vlasov_species *sp, const struct gkyl_array *fin,
  const struct gkyl_array *fluidin
);

/**
 * Accumulate the species' coupling onto the field's target array. Maxwell: the
 * current onto emout (kinetic species; Euler fluids with use_explicit_sources).
 * Poisson: the weighted number density onto the source of each potential the
 * field solves for. Empty for the null field and all other fluid species.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param fin Input distribution function (NULL if no kinetic aspect)
 * @param fluidin Input fluid moments (NULL if no fluid aspect)
 * @param target Field array to accumulate onto (unused for Poisson)
 */
void vlasov_species_accumulate_field_coupling(
  gkyl_vlasov_app *app, struct vlasov_species *sp, const struct gkyl_array *fin,
  const struct gkyl_array *fluidin, struct gkyl_array *target
);

/**
 * Accumulate the square of a rate of a field set by the density of the species in each cell of
 * the local range: weight times the cell average of its physical density, the number density of
 * a kinetic species (from its distribution function) or the mass density of a fluid aspect (the
 * first component of its state). The position-map Jacobian a state carries is divided out. With
 * weight q^2/(epsilon0 m) per unit number density it is the plasma frequency squared, with
 * alpha_g m the Jeans rate squared. It bounds the time-step of a density that couples explicitly
 * to a field.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param fin Input distribution function (NULL if no kinetic aspect)
 * @param fluidin Input fluid state (NULL if no fluid aspect)
 * @param weight Square of the rate per unit number density (kinetic) or mass density (fluid)
 * @param buffer Buffer (one component per cell)
 * @param omega_sq Square of the rate (one component per cell), incremented
 */
void vlasov_species_accumulate_omega_sq(
  gkyl_vlasov_app *app, struct vlasov_species *sp, const struct gkyl_array *fin,
  const struct gkyl_array *fluidin, double weight, struct gkyl_array *buffer,
  struct gkyl_array *omega_sq
);

/**
 * Compute the time-dependent applied acceleration of each present aspect at a
 * stage time (no-op for an aspect whose acceleration does not evolve, and for
 * a fluid aspect whose acceleration the implicit fluid-EM coupling applies).
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param tcurr Current time
 */
void vlasov_species_calc_app_accel(gkyl_vlasov_app *app, struct vlasov_species *sp, double tcurr);

/**
 * Compute the RHS of each present aspect.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param fin Input distribution function (NULL if no kinetic aspect)
 * @param fluidin Input fluid moments (NULL if no fluid aspect)
 * @param emin Input EM field
 * @param fout On output, the distribution RHS
 * @param fluidout On output, the fluid RHS
 * @return Maximum stable time-step across aspects
 */
double vlasov_species_rhs(
  gkyl_vlasov_app *app, struct vlasov_species *sp, const struct gkyl_array *fin,
  const struct gkyl_array *fluidin, const struct gkyl_array *emin, struct gkyl_array *fout,
  struct gkyl_array *fluidout
);

/**
 * Compute the moments needed to rescale adaptive sources (kinetic aspect).
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param fin Input distribution function (NULL if no kinetic aspect)
 */
void vlasov_species_calc_source_moms(
  gkyl_vlasov_app *app, struct vlasov_species *sp, const struct gkyl_array *fin
);

/**
 * Accumulate the source onto the RHS of each present aspect. Run after the RHS
 * of every species: a boundary-flux source reads the boundary fluxes its
 * source species computed in its RHS.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param tcurr Current time
 * @param fout Distribution RHS (NULL if no kinetic aspect)
 * @param fluidout Fluid RHS (NULL if no fluid aspect)
 */
void vlasov_species_source_rhs(
  gkyl_vlasov_app *app, struct vlasov_species *sp, double tcurr, struct gkyl_array *fout,
  struct gkyl_array *fluidout
);

/**
 * Forward-Euler accumulate, out = dt*out + in, for each present aspect.
 *
 * @param sp Species container
 * @param dt Time-step
 * @param fin Input distribution function (NULL if no kinetic aspect)
 * @param fluidin Input fluid moments (NULL if no fluid aspect)
 * @param fout Distribution to update
 * @param fluidout Fluid moments to update
 */
void vlasov_species_step_f(
  struct vlasov_species *sp, double dt, const struct gkyl_array *fin,
  const struct gkyl_array *fluidin, struct gkyl_array *fout, struct gkyl_array *fluidout
);

/**
 * Finish a forward-Euler stage of a species: update of its stepped state after
 * step_f and before the boundary conditions (empty for kinetic and fluid
 * species).
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param stage SSP-RK3 stage (1, 2 or 3)
 * @param dt Time-step taken
 * @param fout Stepped distribution function (NULL if no kinetic aspect)
 * @param fluidout Stepped fluid moments (NULL if no fluid aspect)
 */
void vlasov_species_finish_stage(
  gkyl_vlasov_app *app, struct vlasov_species *sp, int stage, double dt, struct gkyl_array *fout,
  struct gkyl_array *fluidout
);

/**
 * Complete a time step of a species, once its last stage has been accepted and
 * before the stage state is copied into the solution (empty for kinetic and
 * fluid species).
 *
 * @param app Vlasov app object
 * @param sp Species container
 */
void vlasov_species_complete_step(gkyl_vlasov_app *app, struct vlasov_species *sp);

/**
 * Discard what the species recorded since its last completed step: called when a
 * step is retaken, and after an update that is not part of the evolution (empty
 * for kinetic and fluid species).
 *
 * @param app Vlasov app object
 * @param sp Species container
 */
void vlasov_species_discard_step(gkyl_vlasov_app *app, struct vlasov_species *sp);

// Held backgrounds, captured in gkyl_vlasov_app_apply_ic (vlasov.c), over the aspects of a species:
// is it held; forget a previous capture; put it on its background (with its BCs); the force that holds
// it, from the right-hand side of a stage on the background without the force (written out once);
// the remainder, the right-hand side with the force, which every stage then subtracts.
bool vlasov_species_has_background(const struct vlasov_species *sp);
void vlasov_species_background_reset(gkyl_vlasov_app *app, struct vlasov_species *sp);
void vlasov_species_background_project(gkyl_vlasov_app *app, struct vlasov_species *sp, double t0);
void vlasov_species_background_calc_force(
  gkyl_vlasov_app *app, struct vlasov_species *sp, const struct gkyl_array *fin,
  const struct gkyl_array *fluidin, const struct gkyl_array *fout, const struct gkyl_array *fluidout
);
void vlasov_species_background_store(
  gkyl_vlasov_app *app, struct vlasov_species *sp, const struct gkyl_array *fout,
  const struct gkyl_array *fluidout
);

/**
 * Combine RK buffers, out = c1*b1 + c2*b2, for each present aspect. The
 * stepper selects the buffers.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param out Output buffer
 * @param c1 Coefficient of b1
 * @param b1 First input buffer
 * @param c2 Coefficient of b2
 * @param b2 Second input buffer
 */
void vlasov_species_combine(
  gkyl_vlasov_app *app, struct vlasov_species *sp, enum vm_rk_buf out, double c1, enum vm_rk_buf b1,
  double c2, enum vm_rk_buf b2
);

/**
 * Copy one RK buffer into another, out = inp, for each present aspect.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param out Output buffer
 * @param inp Input buffer
 */
void vlasov_species_copy_range(
  gkyl_vlasov_app *app, struct vlasov_species *sp, enum vm_rk_buf out, enum vm_rk_buf inp
);

/**
 * Gather the RK-stage input/output arrays of every species, indexed by species
 * (NULL where a species lacks that aspect).
 *
 * @param app Vlasov app object
 * @param in Buffer this stage reads
 * @param out Buffer this stage writes
 * @param fin On output, the input distributions
 * @param fout On output, the output distributions
 * @param fluidin On output, the input fluid moments
 * @param fluidout On output, the output fluid moments
 */
void vlasov_species_gather_rk_state(
  gkyl_vlasov_app *app, enum vm_rk_buf in, enum vm_rk_buf out, struct gkyl_array *fin[],
  struct gkyl_array *fout[], const struct gkyl_array *fluidin[], struct gkyl_array *fluidout[]
);

/**
 * Apply boundary conditions to each present aspect.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param f Distribution function (NULL if no kinetic aspect)
 * @param fluid Fluid moments (NULL if no fluid aspect)
 * @param tcurr Current time
 */
void vlasov_species_apply_bc(
  gkyl_vlasov_app *app, struct vlasov_species *sp, struct gkyl_array *f, struct gkyl_array *fluid,
  double tcurr
);

/**
 * Apply the limiters to the stepped fluid state (fluid aspect).
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param fluid Fluid moments to limit (NULL if no fluid aspect)
 */
void vlasov_species_limiter(
  gkyl_vlasov_app *app, struct vlasov_species *sp, struct gkyl_array *fluid
);

/**
 * Implicit update of a stage (BGK collisions and the temperature source), phase 1:
 * moments of the input distribution.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param fin Input distribution function (NULL if no kinetic aspect)
 * @param dt Time-step of the implicit update
 */
void vlasov_species_calc_implicit_moms(
  gkyl_vlasov_app *app, struct vlasov_species *sp, const struct gkyl_array *fin, double dt
);

/**
 * Implicit update, phase 2: the backward-Euler step, fout = fin + dt*(implicit
 * RHS). Must run after phase 1 for all species (cross collisions read the
 * partners' moments).
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param fin Input distribution function (NULL if no kinetic aspect)
 * @param fout On output, the updated distribution
 * @param dt Time-step
 */
void vlasov_species_rhs_implicit(
  gkyl_vlasov_app *app, struct vlasov_species *sp, const struct gkyl_array *fin,
  struct gkyl_array *fout, double dt
);

/**
 * Implicit update, phase 3: apply BCs and copy the update into the stage
 * state.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param fout Updated distribution (NULL if no kinetic aspect)
 * @param fstage Stage distribution the update replaces (NULL if no kinetic aspect)
 * @param tcurr Current time
 */
void vlasov_species_finish_implicit_update(
  gkyl_vlasov_app *app, struct vlasov_species *sp, struct gkyl_array *fout,
  struct gkyl_array *fstage, double tcurr
);

/**
 * Project initial conditions for each present aspect.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param t0 Time for initial conditions
 */
void vlasov_species_apply_ic(gkyl_vlasov_app *app, struct vlasov_species *sp, double t0);

/**
 * Compute integrated diagnostic moments for each present aspect.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param tm Time at which the diagnostic is computed
 */
void vlasov_species_calc_integrated_mom(gkyl_vlasov_app *app, struct vlasov_species *sp, double tm);

/**
 * Compute the integrated L2 norm of the distribution (kinetic aspect).
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param tm Time at which the diagnostic is computed
 */
void vlasov_species_calc_integrated_L2_f(gkyl_vlasov_app *app, struct vlasov_species *sp, double tm);

/**
 * Write the evolved state and attendant diagnostics (sources, emission spectra,
 * fluid primitive variables) of each present aspect.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param tm Time-stamp
 * @param frame Frame number
 */
void vlasov_species_write(gkyl_vlasov_app *app, struct vlasov_species *sp, double tm, int frame);

/**
 * Write diagnostic moments (kinetic aspect).
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param tm Time-stamp
 * @param frame Frame number
 */
void vlasov_species_write_mom(gkyl_vlasov_app *app, struct vlasov_species *sp, double tm, int frame);

/**
 * Append integrated diagnostic moments for each present aspect.
 *
 * @param app Vlasov app object
 * @param sp Species container
 */
void vlasov_species_write_integrated_mom(gkyl_vlasov_app *app, struct vlasov_species *sp);

/**
 * Append the integrated L2 norm of the distribution (kinetic aspect).
 *
 * @param app Vlasov app object
 * @param sp Species container
 */
void vlasov_species_write_integrated_L2_f(gkyl_vlasov_app *app, struct vlasov_species *sp);

/**
 * Append the LTE-correction iteration status (kinetic aspect).
 *
 * @param app Vlasov app object
 * @param sp Species container
 */
void vlasov_species_write_lte_corr_status(gkyl_vlasov_app *app, struct vlasov_species *sp);

/**
 * Read each present aspect's evolved state from the named file and rebuild what
 * a restart does not carry (Jacobian rescales, sources, applied accelerations),
 * through the aspect's own method. The boundary fluxes and BCs of a kinetic or a
 * fluid species are rebuilt separately (vlasov_species_restart_bflux/_bc), after
 * every species is read; a PKPM species applies its BCs with the read.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param fname File to read
 * @return Restart status
 */
struct gkyl_app_restart_status vlasov_species_from_file(
  gkyl_vlasov_app *app, struct vlasov_species *sp, const char *fname
);

/**
 * Rebuild the boundary fluxes of a species read from a restart file (no-op for
 * species without them, and for static species, which compute theirs with the
 * initial condition). Call for every species before any restart BCs, since an
 * emitting wall reads its impact species' boundary fluxes.
 *
 * @param app Vlasov app object.
 * @param sp Species container.
 */
void vlasov_species_restart_bflux(gkyl_vlasov_app *app, struct vlasov_species *sp);

/**
 * Whether the state of a species never changes: a static kinetic aspect, or a static fluid
 * species. Such a species is in the file of frame 0 only.
 *
 * @param sp Species container.
 * @return True if the species is static.
 */
bool vlasov_species_is_static(const struct vlasov_species *sp);

/**
 * Apply the boundary conditions of a species read from a restart file, at the app
 * time (no-op for a PKPM species, whose read applies them). Call after
 * vlasov_species_restart_bflux on every species.
 *
 * @param app Vlasov app object.
 * @param sp Species container.
 */
void vlasov_species_restart_bc(gkyl_vlasov_app *app, struct vlasov_species *sp);

/**
 * Restart a species from a frame: project the initial conditions of each
 * present aspect (fills the fixed-function BC buffers), read each aspect's
 * frame file, mark its diagnostics to append, and set the app clock to the
 * frame time.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @param frame Frame number
 * @return Restart status
 */
struct gkyl_app_restart_status vlasov_species_read_from_frame(
  gkyl_vlasov_app *app, struct vlasov_species *sp, int frame
);

/**
 * Initialize the kinetic aspect of every kinetic species. Species are
 * looked up by name during initialization, so every container must already
 * be constructed.
 *
 * @param vm App inputs
 * @param app Vlasov app object
 */
void vlasov_species_init_kinetic_aspects(struct gkyl_vm *vm, gkyl_vlasov_app *app);

/**
 * Link the kinetic aspects to each other: emission walls to their impact
 * species, cross-collision partners, and sources (which may create boundary-
 * flux updaters on their source species). Runs after all kinetic aspects are
 * initialized.
 *
 * @param app Vlasov app object
 */
void vlasov_species_link_kinetic_aspects(gkyl_vlasov_app *app);

/**
 * Initialize the fluid aspect of every fluid species, then its source.
 *
 * @param vm App inputs
 * @param app Vlasov app object
 */
void vlasov_species_init_fluid_aspects(struct gkyl_vm *vm, gkyl_vlasov_app *app);

/**
 * Write the record of the closure solves of a PKPM species to the statistics
 * (the nodes where the closures were nulled and the smallest conditioning proxy,
 * reduced over ranks).
 *
 * @param app Vlasov app object
 * @param sp Species container (a PKPM species)
 * @param fp File of the statistics (NULL on ranks other than 0)
 */
void vlasov_pkpm_species_stat_write(gkyl_vlasov_app *app, struct vlasov_species *sp, FILE *fp);

/**
 * Initialize both aspects of every PKPM species, then what refers to other
 * species: the sources (the boundary-flux rate) and the cross-species collision
 * terms.
 *
 * @param vm App inputs
 * @param app Vlasov app object
 */
void vlasov_species_init_pkpm(struct gkyl_vm *vm, gkyl_vlasov_app *app);

/**
 * Number of particles per unit time the species loses through its walls, from the
 * boundary fluxes of the stage. For the boundary-flux source of a species of any type.
 *
 * @param app Vlasov app object
 * @param sp Species container
 * @return Loss rate summed over the walls and the ranks
 */
double vlasov_species_wall_loss_rate(gkyl_vlasov_app *app, const struct vlasov_species *sp);

/**
 * Release the aspects of the species and the container's allocations.
 *
 * @param app Vlasov app object
 * @param sp Species container
 */
void vlasov_species_release(const gkyl_vlasov_app *app, struct vlasov_species *sp);

/**
 * Gather the current evolved state of every species into arrays indexed by
 * species (NULL where a species lacks that aspect).
 *
 * @param app Vlasov app object
 * @param distf On output, distf[i] is the distribution of species i (may be NULL to skip)
 * @param fluid On output, fluid[i] is the fluid moments of species i (may be NULL to skip)
 */
void vlasov_species_gather_state(
  gkyl_vlasov_app *app, struct gkyl_array *distf[], struct gkyl_array *fluid[]
);

/**
 * Gather the distribution function of every species as read-only inputs for the
 * field initial conditions, energy diagnostic and output.
 *
 * @param app Vlasov app object
 * @param fin On output, fin[i] is the distribution of species i (NULL if it has no kinetic aspect)
 */
void vlasov_species_gather_dist(gkyl_vlasov_app *app, const struct gkyl_array *fin[]);

/** vm_species / vm_fluid_species private API (vm_species*.c, vm_fluid_species*.c). */

/** vm_species_moment API */

/**
 * Initialize species moment object.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param sm Species moment object
 * @param mom_type Type of moment to compute.
 * @param is_integrated Whether to compute volume-integrated moment.
 */
void vm_species_moment_init(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct vm_species_moment *sm,
  enum gkyl_distribution_moments mom_type, bool is_integrated
);

/**
 * Calculate moment, given distribution function @a fin.
 *
 * @param sm vm species moment
 * @param phase_rng Phase-space range
 * @param conf_rng Config-space range
 * @param fin Input distribution function array
 */
void vm_species_moment_calc(
  const struct vm_species_moment *sm, const struct gkyl_range phase_rng,
  const struct gkyl_range conf_rng, const struct gkyl_array *fin
);

/**
 * Divide the configuration-space Jacobian J_x of the position map out of a moment of the stored
 * J_x*J_v*f, giving the physical moment (no-op on an identity map). Such moments carry J_x in every
 * component, except the LTE moments (n, V_drift, T/m), where only the density does.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param sm Species moment object @a mom holds a moment of
 * @param mom Moment array (sm->marr or sm->marr_host), divided in place over the local range
 */
void vm_species_moment_divide_Jx(
  const struct gkyl_vlasov_app *app, const struct vm_species *s, const struct vm_species_moment *sm,
  struct gkyl_array *mom
);

/**
 * Release species moment object.
 *
 * @param app Vlasov app object
 * @param sm Species moment object to release
 */
void vm_species_moment_release(
  const struct gkyl_vlasov_app *app, const struct vm_species_moment *sm
);

/** vm_species_projection API */

/**
 * Project a configuration-space function (e.g. a collision frequency) onto the
 * configuration-space basis, sampling it where the initial conditions and sources
 * are sampled: at physical coordinates on a position map, at the coordinates of
 * the chart on the mapping mapc2p.
 *
 * @param app vlasov app object
 * @param vms Species object (provides the position map)
 * @param func Function to project
 * @param ctx Context for func
 * @param fout_ho Output (host) array
 */
void vm_species_proj_conf_func(
  struct gkyl_vlasov_app *app, struct vm_species *vms, evalf_t func, void *ctx,
  struct gkyl_array *fout_ho
);

// Reference parameters for Spitzer collision frequencies and Morse's alpha_E.
struct vm_coll_ref_params {
  double den, temp; // Reference density and temperature.
  double hbar, eps0; // Planck's constant/2 pi, vacuum permittivity.
};

/**
 * Reference parameters of a collisions input block, with unset (zero) entries
 * defaulting to 1 (normalized units), matching the Lua interface.
 *
 * @param coll Collisions input block
 * @return Reference parameters
 */
struct vm_coll_ref_params vm_species_coll_ref_params(const struct gkyl_vlasov_collisions *coll);

/**
 * Initialize species projection object.
 *
 * @param app vlasov app object
 * @param s Species object
 * @param inp Input struct for projection (contains functions pointers for type of projection)
 * @param proj Species projection object
 */
void vm_species_projection_init(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct gkyl_vlasov_projection inp,
  struct vm_proj *proj
);

/**
 * Compute species projection
 *
 * @param app vlasov app object
 * @param species Species object
 * @param proj Species projection object
 * @param f Output distribution function from projection
 * @param tm Time for use in projection
 */
void vm_species_projection_calc(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_proj *proj,
  struct gkyl_array *f, double tm
);

/**
 * Complete the species projection in the ghost cells of an edge of the configuration space, the
 * state a fixed-function boundary holds. Called after vm_species_projection_calc, which projects
 * the function or the LTE moments there.
 *
 * @param app vlasov app object
 * @param species Species object
 * @param proj Species projection object
 * @param dir Direction of the edge
 * @param edge Edge (lower or upper)
 * @param f Output distribution function from projection
 */
void vm_species_projection_calc_ghost(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_proj *proj, int dir,
  enum gkyl_edge_loc edge, struct gkyl_array *f
);

/**
 * Release species projection object.
 *
 * @param app vlasov app object
 * @param proj Species projection object to release
 */
void vm_species_projection_release(const struct gkyl_vlasov_app *app, const struct vm_proj *proj);

/** vm_species_lte API */

/**
 * Initialize species lte object.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param lte Species lte object
 * @param corr_inp Input struct with moment correction inputs
 */
void vm_species_lte_init(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct vm_lte *lte,
  struct correct_all_moms_inp corr_inp
);

/**
 * Compute the LTE moments (n, V_drift, T/m) of fin into lte->moms, dividing the
 * configuration-space Jacobian out of the density in place so the moments are
 * physical (the stored fin is J_x J_v f).
 *
 * @param app Vlasov app object
 * @param vms Pointer to species
 * @param lte Pointer to lte object
 * @param fin Input distribution function
 */
void vm_species_lte_moms(
  gkyl_vlasov_app *app, const struct vm_species *vms, const struct vm_lte *lte,
  const struct gkyl_array *fin
);

/**
 * Register a user of the LTE object for its own correction status (a separate
 * '<app>-<species>-<name>-corr-stat.gkyl' file), e.g. the BGK self collisions.
 *
 * @param lte Pointer to lte object
 * @param name Tag of the channel in the output file name
 * @return Index of the channel, passed to vm_species_lte_from_moms
 */
int vm_species_lte_add_corr_channel(struct vm_lte *lte, const char *name);

/**
 * Compute LTE distribution from input moments
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param lte Pointer to lte object
 * @param moms_lte Input LTE moments
 * @param corr_channel Correction-status channel of the caller (vm_species_lte_add_corr_channel)
 */
void vm_species_lte_from_moms(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_lte *lte,
  const struct gkyl_array *moms_lte, int corr_channel
);

/**
 * Compute equivalent LTE distribution from input distribution function.
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param lte Pointer to lte
 * @param fin Input distribution function
 */
void vm_species_lte(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_lte *lte,
  const struct gkyl_array *fin, int corr_channel
);

/**
 * Snapshot the correction status of each channel: reduce the corrections made since
 * the last snapshot over ranks and append a row at time tm (channels without
 * corrections append nothing). Called at the integrated-moment cadence.
 *
 * @param app Vlasov app object.
 * @param lte Pointer to lte object.
 * @param tm Time of the snapshot.
 */
void vm_species_lte_calc_corr_status(gkyl_vlasov_app *app, struct vm_lte *lte, double tm);

/**
 * Write the correction-status snapshots of each channel to
 * '<app>-<species>-<channel>-corr-stat.gkyl' and clear them.
 *
 * @param app Vlasov app object.
 * @param vms Pointer to species.
 */
void vm_species_lte_write_corr_status(gkyl_vlasov_app *app, struct vm_species *vms);

/**
 * Release species lte object.
 *
 * @param app Vlasov app object
 * @param lte Species lte object to release
 */
void vm_species_lte_release(const struct gkyl_vlasov_app *app, const struct vm_lte *lte);

/** vm_species_collisionless API */

/**
 * Whether a kinetic species couples to a GR-Maxwell field through the triad
 * Lorentz force and current deposition: requires a GR-Maxwell field, a triad
 * model, and a geometry object whose GR coupling is enabled.
 *
 * @param app Vlasov app object
 * @param field_id Field type
 * @param model_id Species model type
 * @return True if the GR triad-Maxwell coupling is active for this species
 */
bool vm_species_has_gr_em_triad_coupling(
  const struct gkyl_vlasov_app *app, enum gkyl_field_id field_id, enum gkyl_model_id model_id
);

/**
 * Initialize species collisionless object.
 *
 * @param app Vlasov app object.
 * @param vms Species object.
 * @param cls Species collisionless object.
 */
void vm_species_collisionless_init(
  struct gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls
);

/**
 * Compute species applied acceleration term
 *
 * @param app Vlasov app object
 * @param cls Species collisionless object
 * @param tm Time for use in acceleration
 */
void vm_species_collisionless_app_accel(
  gkyl_vlasov_app *app, struct vm_collisionless *cls, double tm
);

/**
 * Compute RHS contribution from collisionless terms.
 *
 * @param app Vlasov app object.
 * @param vms Pointer to species.
 * @param cls Species collisionless object.
 * @param fin Input distribution function.
 * @param em Input electromagnetic fields.
 * @param rhs Collisionless contribution to df/dt.
 */
void vm_species_collisionless_rhs(
  gkyl_vlasov_app *app, struct vm_species *vms, struct vm_collisionless *cls,
  const struct gkyl_array *fin, const struct gkyl_array *em, struct gkyl_array *rhs
);

/**
 * Release species collisionless object.
 *
 * @param app Vlasov app object.
 * @param vms Pointer to species.
 * @param cls Species collisionless object.
 */
void vm_species_collisionless_release(
  const struct gkyl_vlasov_app *app, const struct vm_species *vms,
  const struct vm_collisionless *cls
);

/** vm_species_lbo API */

/**
 * Initialize species LBO collisions object.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param lbo Species LBO object
 */
void vm_species_lbo_init(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct vm_lbo_collisions *lbo
);

/**
 * Initialize species LBO cross-collisions object.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param lbo Species LBO object
 */
void vm_species_lbo_cross_init(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct vm_lbo_collisions *lbo
);

/**
 * Compute necessary moments and boundary
 * corrections for LBO collisions
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param lbo Pointer to LBO
 * @param fin Input distribution function
 */
void vm_species_lbo_moms(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_lbo_collisions *lbo,
  const struct gkyl_array *fin
);

/**
 * Compute necessary moments for cross-species LBO collisions
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param lbo Pointer to LBO
 * @param fin Input distribution function
 */
void vm_species_lbo_cross_moms(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_lbo_collisions *lbo,
  const struct gkyl_array *fin
);

/**
 * Compute RHS from LBO collisions
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param lbo Pointer to LBO
 * @param fin Input distribution function
 * @param rhs On output, the RHS from LBO
 */
void vm_species_lbo_rhs(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_lbo_collisions *lbo,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Write moments from LBO object.
 *
 * @param app Vlasov app object.
 * @param species Pointer to species.
 * @param tm Simulation time.
 * @param frame Simulation output frame.
 */
void vm_species_lbo_write_mom(
  gkyl_vlasov_app *app, struct vm_species *species, double tm, int frame
);

/**
 * Release species LBO object.
 *
 * @param app Vlasov app object
 * @param lbo Species LBO object to release
 */
void vm_species_lbo_release(const struct gkyl_vlasov_app *app, const struct vm_lbo_collisions *lbo);

/** vm_species_bgk API */

/**
 * Initialize species BGK collisions object.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param bgk Species BGK object
 */
void vm_species_bgk_init(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct vm_bgk_collisions *bgk
);

/**
 * Initialize species BGK cross-collisions object.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param bgk Species BGK object
 */
void vm_species_bgk_cross_init(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct vm_bgk_collisions *bgk
);

/**
 * Compute necessary moments for BGK collisions.
 *
 * @param app Vlasov app object
 * @param vms Pointer to species.
 * @param bgk Pointer to BGK.
 * @param fin Input distribution function.
 */
void vm_species_bgk_moms(
  gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_bgk_collisions *bgk,
  const struct gkyl_array *fin
);

/**
 * Compute the moments needed by implicit BGK collisions (no-op without them).
 *
 * @param app Vlasov app object
 * @param vms Pointer to species
 * @param bgk Pointer to BGK
 * @param fin Input distribution function
 */
void vm_species_bgk_moms_implicit(
  gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_bgk_collisions *bgk,
  const struct gkyl_array *fin
);

/**
 * Compute and store a fixed temperature for BGK collisions
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param bgk Pointer to BGK
 * @param fin Input distribution function
 */
void vm_species_bgk_moms_fixed_temp(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_bgk_collisions *bgk,
  const struct gkyl_array *fin
);

/**
 * Compute RHS from BGK collisions.
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param bgk Pointer to BGK
 * @param fin Input distribution function
 * @param rhs On output, the RHS from bgk
 */
void vm_species_bgk_rhs(
  gkyl_vlasov_app *app, struct vm_species *species, struct vm_bgk_collisions *bgk,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Build the target of implicit BGK collisions without applying the operator (no-op without
 * them): the sum over self and cross collisions of the collision frequency times its
 * Maxwellian in bgk->nu_f_lte and the sum of the frequencies in bgk->nu_sum. For an implicit
 * update that takes the collisions together with another operator of the same form.
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param bgk Pointer to BGK
 * @param fin Input distribution function
 */
void vm_species_bgk_target_implicit(
  gkyl_vlasov_app *app, struct vm_species *species, struct vm_bgk_collisions *bgk,
  const struct gkyl_array *fin
);

/**
 * Compute RHS from BGK collisions (implicit integrator).
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param bgk Pointer to BGK
 * @param fin Input distribution function
 * @param dt Time step.
 * @param rhs On output, the implicit RHS from bgk
 */
void vm_species_bgk_rhs_implicit(
  gkyl_vlasov_app *app, struct vm_species *species, struct vm_bgk_collisions *bgk,
  const struct gkyl_array *fin, double dt, struct gkyl_array *rhs
);

/**
 * Write moments from BGK object.
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param tm Simulation time.
 * @param frame Simulation output frame.
 */
void vm_species_bgk_write_mom(
  gkyl_vlasov_app *app, struct vm_species *species, double tm, int frame
);

/**
 * Release species BGK object.
 *
 * @param app Vlasov app object
 * @param bgk Species BGK object to release
 */
void vm_species_bgk_release(const struct gkyl_vlasov_app *app, const struct vm_bgk_collisions *bgk);

/** vm_species_source_bgk API */

/**
 * Initialize the temperature source nu_Q (f_M(n, u, T_Q) - f) of a species: project the
 * rate and the temperature, allocate the target and choose the methods of the explicit or
 * the implicit update (all empty without a source and for a static species). The collision
 * objects of the species must be initialized first.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param src Temperature source object
 */
void vm_species_source_bgk_init(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct vm_source_bgk *src
);

/**
 * Compute the moments of the target of the explicit temperature source: the LTE moments of
 * the input distribution with the temperature replaced by T_Q.
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param src Pointer to temperature source
 * @param fin Input distribution function
 */
void vm_species_source_bgk_moms(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_source_bgk *src,
  const struct gkyl_array *fin
);

/**
 * Accumulate the explicit temperature source onto the RHS of the species and its rate onto
 * the CFL frequency. Run after vm_species_source_bgk_moms.
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param src Pointer to temperature source
 * @param fin Input distribution function
 * @param rhs RHS of the species to accumulate onto
 */
void vm_species_source_bgk_rhs(
  gkyl_vlasov_app *app, struct vm_species *species, struct vm_source_bgk *src,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Compute the moments of the implicit temperature source over dt (no-op without one):
 * those of its target, and the temperature it gives the species over the step,
 * T' = (T + dt nu_Q T_Q)/(1 + dt nu_Q), written into the LTE moments of the species, where
 * implicit BGK collisions (of the species and of its partners) read their targets. Run after
 * vm_species_bgk_moms_implicit.
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param src Pointer to temperature source
 * @param fin Input distribution function
 * @param dt Time-step of the backward-Euler step
 */
void vm_species_source_bgk_moms_implicit(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_source_bgk *src,
  const struct gkyl_array *fin, double dt
);

/**
 * Accumulate the implicit RHS of the temperature source, together with the implicit BGK
 * collisions of the species if it has them, onto out (no-op without an implicit source):
 * (nu_c f_M(n, u, T') + nu_Q f_M(n, u, T_Q) - (nu_c + nu_Q) fin)/(1 + dt (nu_c + nu_Q)),
 * so that fin + dt out is the backward-Euler step of both. Run after the moments of every
 * species.
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param src Pointer to temperature source
 * @param fin Input distribution function
 * @param dt Time-step of the backward-Euler step
 * @param out Array to accumulate the implicit RHS onto
 */
void vm_species_source_bgk_implicit_advance(
  gkyl_vlasov_app *app, struct vm_species *species, struct vm_source_bgk *src,
  const struct gkyl_array *fin, double dt, struct gkyl_array *out
);

/**
 * Release the temperature source object.
 *
 * @param app Vlasov app object
 * @param src Temperature source object to release
 */
void vm_species_source_bgk_release(
  const struct gkyl_vlasov_app *app, const struct vm_source_bgk *src
);

/** vm_species_boundary_fluxes API */

/**
 * Initialize species boundary flux object.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param bflux Species boundary flux object
 */
void vm_species_bflux_init(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct vm_boundary_fluxes *bflux
);

/**
 * Compute the boundary fluxes of the input distribution and their integrated
 * moments (used by boundary-flux sources).
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param bflux Species boundary flux object
 * @param fin Input distribution function
 * @param rhs Work array whose ghost cells receive the boundary fluxes (overwritten by the BCs)
 */
void vm_species_bflux_rhs(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_boundary_fluxes *bflux,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Number of particles per unit time through the boundaries, from the integrated
 * moments of the boundary fluxes vm_species_bflux_rhs last computed.
 *
 * @param app Vlasov app object
 * @param bflux Species boundary flux object
 * @return Loss rate summed over the boundaries and the ranks
 */
double vm_species_bflux_loss_rate(gkyl_vlasov_app *app, const struct vm_boundary_fluxes *bflux);

/**
 * Release species boundary flux object.
 *
 * @param app Vlasov app object
 * @param bflux Species boundary flux object to release
 */
void vm_species_bflux_release(
  const struct gkyl_vlasov_app *app, const struct vm_boundary_fluxes *bflux
);

/** vm_species_emission API */

/**
 * Initialize species emission object
 *
 * @param app Vlasov app object
 * @param emit Species emission object
 * @param dir Direction of BC
 * @param edge Edge of configuration space
 * @param ctx Emission context
 */
void vm_species_emission_init(
  struct gkyl_vlasov_app *app, struct vm_emitting_wall *emit, int dir, enum gkyl_edge_loc edge,
  void *ctx
);

/**
 * Initialize emission BC cross-species object.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param emit Species emission object
 */
void vm_species_emission_cross_init(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct vm_emitting_wall *emit
);

/**
 * Apply emission BCs to species distribution function
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param emit Pointer to emission object
 * @param fout Field to apply BCs
 * @param tcurr Current time
 */
void vm_species_emission_apply_bc(
  struct gkyl_vlasov_app *app, const struct vm_species *s, const struct vm_emitting_wall *emit,
  struct gkyl_array *fout, double tcurr
);

/**
 * Write emission spectrum distribution function
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param emit Pointer to emission object
 * @param mt Write meta
 * @param frame Current frame
 */
void vm_species_emission_write(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct vm_emitting_wall *emit,
  struct gkyl_msgpack_data *mt, int frame
);

/**
 * Write the ghost cells of the emitting species at the wall, as the stepper holds them, to
 * '<app>-<species>_bc_{lo,up}_restart_<frame>.gkyl', for a restart. As the emitted
 * distribution, they are written by the rank that owns the wall (1x only).
 *
 * @param app Vlasov app object.
 * @param s Species object.
 * @param emit Pointer to emission object.
 * @param f Distribution function of the species.
 * @param mt Write meta.
 * @param frame Current frame.
 */
void vm_species_emission_write_restart(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct vm_emitting_wall *emit,
  const struct gkyl_array *f, struct gkyl_msgpack_data *mt, int frame
);

/**
 * Read the ghost cells of the emitting species at the wall written with a frame. A frame
 * without the file leaves the ghost cells to the BC of the restart, as a new run does.
 *
 * @param app Vlasov app object.
 * @param s Species object.
 * @param emit Pointer to emission object.
 * @param frame Frame to restart from.
 */
void vm_species_emission_read_restart(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct vm_emitting_wall *emit, int frame
);

/**
 * Put the ghost cells read from a restart frame (if any) into the distribution function.
 * Call after the BCs of the restart, which rebuild them from the restart state alone.
 *
 * @param app Vlasov app object.
 * @param s Species object.
 * @param emit Pointer to emission object.
 * @param f Distribution function of the species.
 */
void vm_species_emission_restart_bc(
  struct gkyl_vlasov_app *app, const struct vm_species *s, struct vm_emitting_wall *emit,
  struct gkyl_array *f
);

/**
 * Release species emission object.
 *
 * @param emit Species emission object to release
 */
void vm_species_emission_release(const struct vm_emitting_wall *emit);

/** vm_species_source API */

/**
 * Initialize species source object.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param src Species source object
 */
void vm_species_source_init(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct vm_source *src
);

/**
 * Compute species applied source term
 *
 * @param app Vlasov app object
 * @param species Species object
 * @param src Pointer to source
 * @param tm Time for use in source
 */
void vm_species_source_calc(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_source *src, double tm
);

/**
 * Compute the moments needed to re-scale the density of adaptive sources.
 *
 * @param app Vlasov app object
 * @param species Species object
 * @param src Pointer to source
 * @param fin Input distribution function
 */
void vm_species_source_adapt_moms(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_source *src,
  const struct gkyl_array *fin
);

/**
 * Re-scale the adaptive source from the moments computed by
 * vm_species_source_adapt_moms.
 *
 * @param app Vlasov app object
 * @param species Species object
 * @param src Pointer to source
 */
void vm_species_source_adapt(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_source *src
);

/**
 * Accumulate the source onto the RHS of the species (a boundary-flux source is
 * scaled by the boundary fluxes of its source species first).
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param src Pointer to source
 * @param rhs RHS of the species to accumulate onto
 */
void vm_species_source_rhs(
  gkyl_vlasov_app *app, const struct vm_species *species, struct vm_source *src,
  struct gkyl_array *rhs
);

/**
 * Write source diagnostics.
 *
 * @param app Vlasov app object.
 * @param vms Pointer to species.
 * @param src Pointer to source.
 * @param tm Time for source diagnostic.
 * @param frame Output frame.
 */
void vm_species_source_write(
  gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_source *src, double tm, int frame
);

/**
 * Write source moment diagnostics.
 *
 * @param app Vlasov app object.
 * @param vms Pointer to species.
 * @param src Pointer to source.
 * @param tm Time for source diagnostic.
 * @param frame Output frame.
 */
void vm_species_source_write_mom(
  gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_source *src, double tm, int frame
);

/**
 * Calc source integrated moment diagnostics.
 *
 * @param app Vlasov app object.
 * @param vms Pointer to species.
 * @param src Pointer to source.
 * @param tm Time for source diagnostic.
 */
void vm_species_source_calc_integrated_mom(
  gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_source *src, double tm
);

/**
 * Write source integrated moment diagnostics.
 *
 * @param app Vlasov app object.
 * @param vms Pointer to species.
 * @param src Pointer to source.
 */
void vm_species_source_write_integrated_mom(
  gkyl_vlasov_app *app, const struct vm_species *vms, struct vm_source *src
);

/**
 * Release species source object.
 *
 * @param app Vlasov app object
 * @param src Species source object to release
 */
void vm_species_source_release(const struct gkyl_vlasov_app *app, const struct vm_source *src);

/** vm_species API */

/**
 * Initialize species.
 *
 * @param vm Input VM data
 * @param app Vlasov app object
 * @param s On output, initialized species object
 */
void vm_species_init(struct gkyl_vm *vm, struct gkyl_vlasov_app *app, struct vm_species *s);

/**
 * Compute species initial conditions.
 *
 * @param app Vlasov app object
 * @param species Species object
 * @param t0 Time for use in ICs
 */
void vm_species_apply_ic(gkyl_vlasov_app *app, struct vm_species *species, double t0);

/**
 * Compute RHS from species distribution function
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param fin Input distribution function
 * @param em EM field
 * @param rhs On output, the RHS from the species object
 * @return Maximum stable time-step
 */
double vm_species_rhs(
  gkyl_vlasov_app *app, struct vm_species *species, const struct gkyl_array *fin,
  const struct gkyl_array *em, struct gkyl_array *rhs
);

/**
 * Take the implicit step of the species (implicit BGK collisions and/or
 * temperature source): one backward-Euler step over dt.
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param fin Input distribution function
 * @param rhs On output, the updated distribution fin + dt*(implicit RHS)
 * @param dt Time-step of the backward-Euler step
 * @return DBL_MAX (the implicit step does not limit the time-step)
 */
double vm_species_rhs_implicit(
  gkyl_vlasov_app *app, struct vm_species *species, const struct gkyl_array *fin,
  struct gkyl_array *rhs, double dt
);

/**
 * Compute the moments of the implicit update of the species (BGK collisions and
 * the temperature source). Run for every species before any
 * vm_species_rhs_implicit, which reads the partners' moments.
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param fin Input distribution function
 * @param dt Time-step of the implicit update
 */
void vm_species_calc_implicit_moms(
  gkyl_vlasov_app *app, struct vm_species *species, const struct gkyl_array *fin, double dt
);

/**
 * Compute the time-dependent applied acceleration (no-op when it does not
 * evolve in time).
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param tcurr Current time
 */
void vm_species_calc_app_accel(gkyl_vlasov_app *app, struct vm_species *species, double tcurr);

/**
 * Compute the moments that rescale adaptive sources (no-op for other sources).
 * Run for every species before any source is accumulated: an adaptive source
 * reads its partners' moments.
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param fin Input distribution function
 */
void vm_species_calc_source_moms(
  gkyl_vlasov_app *app, struct vm_species *species, const struct gkyl_array *fin
);

/**
 * Accumulate the source of the species onto its RHS (no-op without a source):
 * project a time-dependent source, rescale an adaptive one, and accumulate (a
 * static species only projects a time-dependent source). Run after
 * vm_species_calc_source_moms for every species.
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param tcurr Current time
 * @param rhs RHS of the species to accumulate onto
 */
void vm_species_rhs_source(
  gkyl_vlasov_app *app, struct vm_species *species, double tcurr, struct gkyl_array *rhs
);

/**
 * Scale and accumulate for the forward Euler method: out = a*out + inp.
 *
 * @param vms Pointer to species.
 * @param out Output array.
 * @param a Scale factor (the time-step).
 * @param inp Input array.
 */
void vm_species_step_f(
  struct vm_species *vms, struct gkyl_array *out, double a, const struct gkyl_array *inp
);

/**
 * Combine for rk3 method.
 *
 * @param vms Pointer to species.
 * @param out Output array.
 * @param c1 Scaling factor.
 * @param arr1 Input array.
 * @param c2 Scaling factor.
 * @param arr2 Input array.
 * @param rng Range.
 */
void vm_species_combine(
  struct vm_species *vms, struct gkyl_array *out, double c1, const struct gkyl_array *arr1,
  double c2, const struct gkyl_array *arr2, const struct gkyl_range *rng
);

/**
 * Copy for rk3 method.
 *
 * @param vms Pointer to species.
 * @param out Output array.
 * @param inp Input array.
 * @param range Range.
 */
void vm_species_copy_range(
  struct vm_species *vms, struct gkyl_array *out, const struct gkyl_array *inp,
  const struct gkyl_range *range
);

/**
 * Apply BCs to species distribution function
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param f Field to apply BCs
 * @param tcurr Current time
 */
void vm_species_apply_bc(
  gkyl_vlasov_app *app, const struct vm_species *species, struct gkyl_array *f, double tcurr
);

/**
 * Species write function: the distribution function and, when requested, the
 * source and the emission spectra of the frame.
 *
 * @param app Vlasov app object.
 * @param vms Species object.
 * @param tm simulation time.
 * @param frame simulation frame.
 */
void vm_species_write(gkyl_vlasov_app *app, struct vm_species *vms, double tm, int frame);

/**
 * Species moment write function: the diagnostic moments of the distribution
 * and, when requested, of the source.
 *
 * @param app Vlasov app object.
 * @param vms Species object.
 * @param tm simulation time.
 * @param frame simulation frame.
 */
void vm_species_write_mom(gkyl_vlasov_app *app, struct vm_species *vms, double tm, int frame);

/**
 * Mass, momentum and energy from the integrated moments [int f, int p_i f, int H f] of a species,
 * in place: [m int f, m int p_i f, m int H f], with m int (gamma - 1) f as the energy of the models
 * whose moment Hamiltonian is the Lorentz factor (SR, GR triad).
 *
 * @param vms Species object.
 * @param vdim Number of velocity dimensions.
 * @param avals In/out integrated moments (vdim + 2 values).
 */
void vm_species_integrated_mom_physical(const struct vm_species *vms, int vdim, double *avals);

/**
 * Species calc integrated moment function (of the distribution and, when
 * requested, of the source): mass, momentum and energy (vm_species_integrated_mom_physical).
 *
 * @param app Vlasov app object.
 * @param vms Species object.
 * @param tm Time at which diagnostic is computed.
 */
void vm_species_calc_integrated_mom(gkyl_vlasov_app *app, struct vm_species *vms, double tm);

/**
 * Species write integrated moment function (of the distribution and, when
 * requested, of the source).
 *
 * @param app Vlasov app object.
 * @param vms Species object.
 */
void vm_species_write_integrated_mom(gkyl_vlasov_app *app, struct vm_species *vms);

/**
 * Read the distribution function from a file and rebuild what the file does
 * not carry: the velocity- and configuration-space Jacobian rescale, the
 * boundary fluxes, the BCs, and the source and the applied acceleration at the
 * time of the file.
 *
 * @param app Vlasov app object.
 * @param vms Species object.
 * @param fname File to read.
 * @return Restart status.
 */
struct gkyl_app_restart_status vm_species_from_file(
  gkyl_vlasov_app *app, struct vm_species *vms, const char *fname
);

/**
 * Restart the species from its file of a frame (see vm_species_from_file) and
 * mark its diagnostics to append to their existing files.
 *
 * @param app Vlasov app object.
 * @param vms Species object.
 * @param frame Frame number.
 * @return Restart status.
 */
struct gkyl_app_restart_status vm_species_read_from_frame(
  gkyl_vlasov_app *app, struct vm_species *vms, int frame
);

/**
 * Compute L2 energy (f^2) of the distribution function diagnostic
 *
 * @param app Vlasov app object.
 * @param vms Species object.
 * @param tm Time at which diagnostic is computed.
 */
void vm_species_calc_L2(gkyl_vlasov_app *app, struct vm_species *vms, double tm);

/**
 * Species write integrated L^2 energy (f^2) function.
 *
 * @param app Vlasov app object.
 * @param vms Species object.
 */
void vm_species_write_L2(gkyl_vlasov_app *app, struct vm_species *vms);

/**
 * Fill stat object in app with total number of iterations
 * used to correct moments in LTE projection object.
 * Also fills stat object with number of times correction object called.
 *
 * @param app App object to update stat timers.
 */
void vm_species_n_iter_corr(gkyl_vlasov_app *app);

/**
 * Delete resources used in species.
 *
 * @param app Vlasov app object
 * @param s Species object to delete
 */
void vm_species_release(const gkyl_vlasov_app *app, const struct vm_species *s);

/** The vm_field/vp_field API is declared in gkyl_vlasov_field_priv.h. */

/** vm_species_background API (held background of a kinetic species, vm_species_background.c) */

/**
 * Initialize the held background of a kinetic species: none without a background projection;
 * otherwise its projector, the arrays of the force and the remainder.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param bg Background object
 */
void vm_species_background_init(
  struct gkyl_vlasov_app *app, struct vm_species *s, struct vm_background *bg
);

/**
 * No background: no arrays and the empty stage method (the start of every kinetic aspect).
 *
 * @param bg Background object
 */
void vm_species_background_init_none(struct vm_background *bg);

/**
 * Allocate the remainder of a held kinetic aspect (of a kinetic or a PKPM species), the stage
 * method still empty.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param bg Background object
 */
void vm_species_background_alloc_rhs(
  struct gkyl_vlasov_app *app, const struct vm_species *s, struct vm_background *bg
);

/**
 * Forget a previous capture: no force, no stage method.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param bg Background object
 */
void vm_species_background_reset(
  gkyl_vlasov_app *app, struct vm_species *s, struct vm_background *bg
);

/**
 * Project the background of a kinetic species into its distribution f.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param bg Background object
 * @param t0 Time of the projection
 */
void vm_species_background_project(
  gkyl_vlasov_app *app, struct vm_species *s, struct vm_background *bg, double t0
);

/**
 * The force that holds the background of a kinetic species, from the right-hand side of a stage on
 * the background: a with P[n a] = -M1(rhs) (weak division by the density of the background; the
 * first moment of -div_v(a f) is n a). It joins the applied acceleration.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param bg Background object
 * @param fin Background distribution
 * @param rhs Right-hand side of the stage on the background, without the force
 */
void vm_species_background_calc_force(
  gkyl_vlasov_app *app, struct vm_species *s, struct vm_background *bg,
  const struct gkyl_array *fin, const struct gkyl_array *rhs
);

/**
 * Write the force that holds the background, <name>-<species>_background_accel.gkyl.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param bg Background object
 */
void vm_species_background_write(
  gkyl_vlasov_app *app, const struct vm_species *s, const struct vm_background *bg
);

/**
 * Store the remainder, the right-hand side of a stage on the background with the force, and start
 * subtracting it in every stage.
 *
 * @param bg Background object
 * @param rhs Right-hand side of the stage on the background
 */
void vm_species_background_store(struct vm_background *bg, const struct gkyl_array *rhs);

/**
 * Stage method of a kinetic aspect: subtract the remainder from the right-hand side (nothing
 * without a background or before the remainder is stored).
 *
 * @param bg Background object
 * @param rhs Right-hand side of the stage, decremented
 */
void vm_species_background_rhs(const struct vm_background *bg, struct gkyl_array *rhs);

/**
 * Release the held background of a kinetic aspect.
 *
 * @param app Vlasov app object
 * @param bg Background object
 */
void vm_species_background_release(
  const struct gkyl_vlasov_app *app, const struct vm_background *bg
);

/** vm_fluid_species_background API (held background of a fluid aspect, vm_fluid_species_background.c) */

/**
 * Initialize the held background of a fluid species (Euler or isothermal Euler): none without a
 * background function; otherwise the arrays of the force and the remainder.
 *
 * @param app Vlasov app object
 * @param f Fluid species object
 * @param bg Background object
 */
void vm_fluid_species_background_init(
  struct gkyl_vlasov_app *app, struct vm_fluid_species *f, struct vm_background *bg
);

/**
 * No background: no arrays and the empty stage method (the start of every fluid aspect).
 *
 * @param bg Background object
 */
void vm_fluid_species_background_init_none(struct vm_background *bg);

/**
 * Allocate the force and the remainder of a held fluid aspect (of a fluid or a PKPM species), the
 * stage method still empty.
 *
 * @param app Vlasov app object
 * @param f Fluid species object
 * @param bg Background object
 */
void vm_fluid_species_background_alloc(
  struct gkyl_vlasov_app *app, const struct vm_fluid_species *f, struct vm_background *bg
);

/**
 * Forget a previous capture: no force, no stage method.
 *
 * @param app Vlasov app object
 * @param f Fluid species object
 * @param bg Background object
 */
void vm_fluid_species_background_reset(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, struct vm_background *bg
);

/**
 * Project the background of a fluid species into its state: on the basis or, with eval_on_nodes,
 * at its nodes, then limited with the ghost cells of the boundary conditions, as the initial
 * condition is.
 *
 * @param app Vlasov app object
 * @param f Fluid species object
 * @param t0 Time of the projection
 */
void vm_fluid_species_background_project(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, double t0
);

/**
 * The force that holds the background of a fluid aspect, from the right-hand side of a stage on the
 * background: a with P[rho a] = -(momentum rows of rhs), by weak division (the state and the
 * right-hand side of a PKPM species carry the same position-map Jacobian, so a is physical). It joins
 * the applied acceleration.
 *
 * @param app Vlasov app object
 * @param f Fluid species object
 * @param bg Background object
 * @param fluidin Background state
 * @param rhs Right-hand side of the stage on the background, without the force
 */
void vm_fluid_species_background_calc_force(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, struct vm_background *bg,
  const struct gkyl_array *fluidin, const struct gkyl_array *rhs
);

/**
 * Write the force that holds the background, <name>-<species>_background_accel.gkyl.
 *
 * @param app Vlasov app object
 * @param f Fluid species object
 * @param bg Background object
 */
void vm_fluid_species_background_write(
  gkyl_vlasov_app *app, const struct vm_fluid_species *f, const struct vm_background *bg
);

/**
 * Store the remainder, the right-hand side of a stage on the background with the force, and start
 * subtracting it in every stage.
 *
 * @param bg Background object
 * @param rhs Right-hand side of the stage on the background
 */
void vm_fluid_species_background_store(struct vm_background *bg, const struct gkyl_array *rhs);

/**
 * Stage method of a fluid aspect: subtract the remainder from the right-hand side (nothing without
 * a background or before the remainder is stored).
 *
 * @param bg Background object
 * @param rhs Right-hand side of the stage, decremented
 */
void vm_fluid_species_background_rhs(const struct vm_background *bg, struct gkyl_array *rhs);

/**
 * Release the held background of a fluid aspect.
 *
 * @param app Vlasov app object
 * @param bg Background object
 */
void vm_fluid_species_background_release(
  const struct gkyl_vlasov_app *app, const struct vm_background *bg
);

/** vm_fluid_species_source API */

/**
 * Initialize fluid species source object.
 *
 * @param app Vlasov app object
 * @param fluid_species Species object
 * @param src Species source object
 */
void vm_fluid_species_source_init(
  struct gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, struct vm_fluid_source *src
);

/**
 * Set the factor of a boundary-flux source of a fluid species for the stage: the wall-loss rate of
 * the source species over the source length (no-op for other sources).
 *
 * @param app Vlasov app object
 * @param src Pointer to source
 */
void vm_fluid_species_source_calc_rate(gkyl_vlasov_app *app, struct vm_fluid_source *src);

/**
 * Accumulate the fluid source onto the fluid RHS (scaled by the wall losses of the source species
 * for a boundary-flux source).
 *
 * @param app Vlasov app object
 * @param species Pointer to fluid species
 * @param src Pointer to source
 * @param rhs Fluid RHS of the species to accumulate onto
 */
void vm_fluid_species_source_rhs(
  gkyl_vlasov_app *app, const struct vm_fluid_species *species, struct vm_fluid_source *src,
  struct gkyl_array *rhs
);

/**
 * Write the physical rate of the source profile of a fluid species (if write_source).
 *
 * @param app Vlasov app object
 * @param fluid_species Pointer to fluid species
 * @param src Pointer to source
 * @param tm Time of the frame
 * @param frame Frame number
 */
void vm_fluid_species_source_write(
  gkyl_vlasov_app *app, const struct vm_fluid_species *fluid_species,
  const struct vm_fluid_source *src, double tm, int frame
);

/**
 * Release fluid species source object.
 *
 * @param app Vlasov app object
 * @param src Species source object to release
 */
void vm_fluid_species_source_release(
  const struct gkyl_vlasov_app *app, const struct vm_fluid_source *src
);

/** vm_fluid_species_source_bgk API */

/**
 * Initialize the temperature source of a fluid species (Euler; nothing without a source).
 *
 * @param app Vlasov app object
 * @param f Fluid species object
 * @param tsrc Temperature source object
 */
void vm_fluid_species_temp_source_init(
  struct gkyl_vlasov_app *app, struct vm_fluid_species *f, struct vm_fluid_temp_source *tsrc
);

/**
 * Accumulate the rate of the explicit temperature source of the physical state onto the physical
 * rate, and its frequency onto the CFL rate (nothing without a source or with the implicit one).
 * Needs the pressure of the state (prim vars).
 *
 * @param app Vlasov app object
 * @param f Fluid species object
 * @param fluid Physical fluid state
 * @param rhs Physical rate to accumulate onto
 */
void vm_fluid_species_temp_source_rhs(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, const struct gkyl_array *fluid,
  struct gkyl_array *rhs
);

/**
 * One backward-Euler step of the implicit temperature source on a stage state, in place: the
 * thermal energy at the Gauss-Legendre nodes, eps <- (eps + nu_Q dt eps_Q)/(1 + nu_Q dt), with
 * the density and the momentum unchanged, then the vertex positivity limiter and the boundary
 * conditions.
 *
 * @param app Vlasov app object
 * @param f Fluid species object
 * @param dt Time step of the stage
 * @param fluid Fluid state (with its position-map Jacobian), updated in place
 */
void vm_fluid_species_temp_source_implicit_advance(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, double dt, struct gkyl_array *fluid
);

/**
 * Release the temperature source of a fluid species.
 *
 * @param app Vlasov app object
 * @param tsrc Temperature source object
 */
void vm_fluid_species_temp_source_release(
  const struct gkyl_vlasov_app *app, const struct vm_fluid_temp_source *tsrc
);

/** vm_fluid_species API */

/**
 * Record the particle loss rate of an Euler or isothermal Euler fluid through its absorbing walls
 * (the flux stored on the wall faces in this stage, integrated over the walls and summed over
 * ranks) in wall_loss_rate.
 *
 * @param app Vlasov app object
 * @param f Fluid species object
 */
void vm_fluid_species_calc_wall_loss(gkyl_vlasov_app *app, struct vm_fluid_species *f);

/**
 * Create new fluid species object
 *
 * @param vm Input VM data
 * @param app Vlasov app object
 * @param f On output, initialized fluid species object
 */
void vm_fluid_species_init(
  struct gkyl_vm *vm, struct gkyl_vlasov_app *app, struct vm_fluid_species *f
);

/**
 * Compute fluid species initial conditions.
 *
 * @param app Vlasov app object
 * @param fluid_species Fluid Species object
 * @param t0 Time for use in ICs
 */
void vm_fluid_species_apply_ic(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, double t0
);

/**
 * Project a fluid state (the initial condition or the background) into the state of an Euler,
 * isothermal Euler or other fluid species: on the basis or, with eval_on_nodes, at its nodes.
 *
 * @param app Vlasov app object
 * @param fluid_species Fluid species object
 * @param func Function returning the state
 * @param ctx Context of func
 * @param t0 Time of the evaluation
 */
void vm_fluid_species_project_state(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, evalf_t func, void *ctx, double t0
);

/**
 * Project a function of the position on the basis, sampled where the initial state is sampled:
 * at the physical coordinates of the position map or, on the mapping mapc2p, at the positions of
 * the nodes of the geometry (the projection of the function times the Jacobian of the map divided
 * node by node by the projection of the Jacobian, which keeps the values at the nodes). Host
 * arrays.
 *
 * @param app Vlasov app object
 * @param f Fluid species object
 * @param func Function of the time and the position
 * @param ctx Context of func
 * @param num_ret_vals Number of components of func
 * @param tm Time of the evaluation
 * @param out Output projection on the extended range (host)
 */
void vm_fluid_species_proj_conf_func(
  gkyl_vlasov_app *app, const struct vm_fluid_species *f, evalf_t func, void *ctx, int num_ret_vals,
  double tm, struct gkyl_array *out
);

/**
 * A configuration-space profile of a fluid species, sampled as in vm_fluid_species_proj_conf_func
 * and scaled, at the 2^cdim interior Gauss-Legendre nodes (vm_pkpm_species_coll_profile_new
 * without the mapping mapc2p).
 *
 * @param app Vlasov app object
 * @param f Fluid species object
 * @param func Function of the time and the position
 * @param ctx Context of func
 * @param scale Factor of the profile
 * @return New array (on the device in a GPU run) on the extended range
 */
struct gkyl_array *vm_fluid_species_profile_new(
  gkyl_vlasov_app *app, const struct vm_fluid_species *f, evalf_t func, void *ctx, double scale
);

/**
 * Compute fluid species applied acceleration term
 *
 * @param app Vlasov app object
 * @param fluid_species Fluid Species object
 * @param tm Time for use in acceleration
 */
void vm_fluid_species_calc_app_accel(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, double tm
);

/**
 * Recompute a time-dependent applied acceleration at a stage time, when the
 * RHS of the fluid species applies it (no field, or a field coupled
 * explicitly). Otherwise the implicit fluid-EM coupling applies the
 * acceleration and evaluates it at its own time.
 *
 * @param app Vlasov app object
 * @param fluid_species Fluid Species object
 * @param tm Stage time
 */
void vm_fluid_species_calc_stage_app_accel(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, double tm
);

/**
 * Apply the positivity limiter to a fluid state over the local range (Euler-family fluids and the
 * fluid aspect of a PKPM species; a no-op otherwise). The boundary conditions are not reapplied.
 *
 * @param app Vlasov app object
 * @param fluid_species Fluid Species object
 * @param fluid In/out fluid state
 */
void vm_fluid_species_apply_positivity(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, struct gkyl_array *fluid
);

/**
 * Sums over the cells of this rank of the components of integ_mom of a fluid species, times the
 * cell volume (no reduction across ranks).
 *
 * @param app Vlasov app object
 * @param f Fluid species object
 * @param avals On output, the integ_mom->ncomp sums
 */
void vm_fluid_species_integ_mom_sum_local(
  gkyl_vlasov_app *app, struct vm_fluid_species *f, double *avals
);

/**
 * Accumulate the current of a fluid species coupled explicitly to the Maxwell
 * field onto the RHS of the electric field: -q/(m eps0) times its momentum.
 *
 * @param app Vlasov app object
 * @param fluid_species Fluid Species object
 * @param fluid Input array fluid species
 * @param emout On output, the RHS of the field with the current accumulated
 */
void vm_fluid_species_accumulate_current(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid,
  struct gkyl_array *emout
);

/**
 * Start of a stage of a time step with the state of the stage (stage 1 is the start of the step):
 * an MHD fluid with an adaptive c_h sets c_h of the step.
 *
 * @param app Vlasov app object
 * @param fluid_species Fluid species object
 * @param stage Stage of the time step (1, 2 or 3)
 * @param fluid State of the stage
 */
void vm_fluid_species_stage_start(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, int stage,
  const struct gkyl_array *fluid
);

/**
 * Accumulate the density of a fluid aspect onto the source of each potential of the Poisson
 * field: its mass density over its mass (the number density) times the coupling weight of the
 * potential (q for the electrostatic potential, alpha_g m for the gravitational one).
 *
 * @param app Vlasov app object
 * @param fluid_species Fluid aspect (fluid species or the fluid aspect of a PKPM species)
 * @param fluid Input fluid state, its first component the mass density
 */
void vm_fluid_species_accumulate_poisson_sources(
  gkyl_vlasov_app *app, const struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid
);

/**
 * Compute primitive variables (bulk velocity, u, and pressure, p, if pressure present)
 *
 * @param app Vlasov app object
 * @param fluid_species Fluid Species object (where primitive variables are stored)
 * @param fluid Input array fluid species
 */
void vm_fluid_species_prim_vars(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid
);

/**
 * Limit the slopes of the fluid state (with limit_fluid), apply the positivity limiter and
 * reapply the BCs (Euler-family fluids; no-op for other equations).
 *
 * @param app Vlasov app object
 * @param fluid_species Pointer to fluid species
 * @param fluid Fluid state, limited in place
 */
void vm_fluid_species_limiter(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, struct gkyl_array *fluid
);

/**
 * Compute RHS from fluid species equations
 *
 * @param app Vlasov app object
 * @param fluid_species Pointer to fluid species
 * @param fluid Input fluid species
 * @param em EM field
 * @param rhs On output, the RHS from the fluid species solver
 * @return Maximum stable time-step
 */
double vm_fluid_species_rhs(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const struct gkyl_array *fluid,
  const struct gkyl_array *em, struct gkyl_array *rhs
);

/**
 * Accumulate the source of the fluid species onto its RHS (no-op without a
 * source). Run after the RHS of every species.
 *
 * @param app Vlasov app object
 * @param fluid_species Pointer to fluid species
 * @param rhs Fluid RHS of the species to accumulate onto
 */
void vm_fluid_species_rhs_source(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, struct gkyl_array *rhs
);

/**
 * Forward-Euler accumulate for the fluid state: out = dt*out + inp.
 */
void vm_fluid_species_step_f(
  struct vm_fluid_species *fluid_species, struct gkyl_array *out, double dt,
  const struct gkyl_array *inp
);

/**
 * Combine fluid RK stages: out = c1*arr1 + c2*arr2 over rng.
 */
void vm_fluid_species_combine(
  struct vm_fluid_species *fluid_species, struct gkyl_array *out, double c1,
  const struct gkyl_array *arr1, double c2, const struct gkyl_array *arr2,
  const struct gkyl_range *rng
);

/**
 * Copy the fluid state: out = inp over range.
 */
void vm_fluid_species_copy_range(
  struct vm_fluid_species *fluid_species, struct gkyl_array *out, const struct gkyl_array *inp,
  const struct gkyl_range *range
);

/**
 * Apply BCs to fluid species
 *
 * @param app Vlasov app object
 * @param fluid_species Pointer to fluid species
 * @param f Fluid Species to apply BCs
 */
void vm_fluid_species_apply_bc(
  gkyl_vlasov_app *app, const struct vm_fluid_species *fluid_species, struct gkyl_array *f
);

/**
 * Computed the integrated quantities for the fluid system.
 *
 * @param app Vlasov app object
 * @param fluid_species Pointer to fluid species
 * @param tm Time integrated quantities are being computed at.
 */
void vm_fluid_species_calc_integrated_mom(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, double tm
);

/**
 * Write out the evolved fluid species and other potential primitive/auxiliary variables.
 *
 * @param app Vlasov app object
 * @param fluid_species Pointer to fluid species
 * @param tm Time fluid quantities are being written at.
 * @param frame Frame number for I/O.
 */
void vm_fluid_species_write(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, double tm, int frame
);

/**
 * Write fluid species integrated moment diagnostics.
 *
 * @param app Vlasov app object.
 * @param fluid_species Pointer to fluid species.
 */
void vm_fluid_species_write_integrated_mom(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species
);

/**
 * Read the fluid state from a file and rebuild what the file does not carry:
 * the BCs, and the source and the applied acceleration at the time of the file.
 *
 * @param app Vlasov app object.
 * @param fluid_species Pointer to fluid species.
 * @param fname File to read.
 * @return Restart status.
 */
struct gkyl_app_restart_status vm_fluid_species_from_file(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, const char *fname
);

/**
 * Restart the fluid species from its file of a frame (see
 * vm_fluid_species_from_file) and mark its diagnostics to append to their
 * existing files.
 *
 * @param app Vlasov app object.
 * @param fluid_species Pointer to fluid species.
 * @param frame Frame number.
 * @return Restart status.
 */
struct gkyl_app_restart_status vm_fluid_species_read_from_frame(
  gkyl_vlasov_app *app, struct vm_fluid_species *fluid_species, int frame
);

/**
 * Release resources allocated by fluid species
 *
 * @param app Vlasov app object
 * @param f Fluid_Species object to release
 */
void vm_fluid_species_release(const gkyl_vlasov_app *app, struct vm_fluid_species *f);

// ---- PKPM species route (vm_pkpm_species*.c) ----

/** vm_pkpm_species_moment API */

/**
 * Compute the diagnostic moments [rho, M1, p_par, p_perp, q_par, q_perp, r_parpar, r_parperp]
 * into s->kinetic->pkpm.moms_diag: the moments of the normalized distributions times n xi^k,
 * k = [0, 1, 2, 2, 3, 3, 4, 4]. Uses s->fluid->pkpm.prim_io as scratch; s->fluid->pkpm.xi must be
 * current.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param phase_rng Phase-space range
 * @param conf_rng Configuration-space range
 * @param fin Input distribution functions
 * @param fluid Input fluid state (the density gives n)
 */
void vm_pkpm_species_moment_diag_calc(
  struct gkyl_vlasov_app *app, struct vlasov_species *s, const struct gkyl_range phase_rng,
  const struct gkyl_range conf_rng, const struct gkyl_array *fin, const struct gkyl_array *fluid
);

/**
 * Initialize species moment object with a given mass factor.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param sm Species moment object
 * @param mom_set Set of moments to compute (gkyl_mom_pkpm.h)
 * @param mass Mass factor of the moments (1.0 for the moments of the normalized distributions)
 */
void vm_pkpm_species_moment_init_mass(
  struct gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_species_moment *sm,
  enum gkyl_mom_pkpm_set mom_set, double mass
);

/**
 * Initialize species moment object with the species mass.
 *
 * @param app Vlasov app object
 * @param s Species object
 * @param sm Species moment object
 * @param mom_set Set of moments to compute (gkyl_mom_pkpm.h)
 */
void vm_pkpm_species_moment_init(
  struct gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_species_moment *sm,
  enum gkyl_mom_pkpm_set mom_set
);

/**
 * Calculate moment, given distribution function @a fin.
 *
 * @param phase_rng Phase-space range
 * @param conf_rng Config-space range
 * @param fin Input distribution function array
 */
void vm_pkpm_species_moment_calc(
  const struct vm_pkpm_species_moment *sm, const struct gkyl_range phase_rng,
  const struct gkyl_range conf_rng, const struct gkyl_array *fin
);

/**
 * Release species moment object.
 *
 * @param app Vlasov app object
 * @param sm Species moment object to release
 */
void vm_pkpm_species_moment_release(
  const struct gkyl_vlasov_app *app, const struct vm_pkpm_species_moment *sm
);

/** vm_pkpm_species_lbo API */

/**
 * Initialize species LBO collisions object.
 *
 * @param app Vlasov app object
 * @param s Species object 
 * @param lbo Species LBO object
 */
void vm_pkpm_species_lbo_init(
  struct gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_lbo_collisions *lbo
);

/**
 * Compute necessary moments and boundary
 * corrections for LBO collisions
 *
 * @param app Vlasov app object
 * @param species Pointer to species
 * @param lbo Pointer to LBO
 * @param fin Input distribution function
 */
void vm_pkpm_species_lbo_moms(
  gkyl_vlasov_app *app, const struct vlasov_species *species, struct vm_pkpm_lbo_collisions *lbo,
  const struct gkyl_array *fin
);

/**
 * Accumulate the LBO (applied at the configuration-space nodes) onto rhs.
 *
 * @param app Vlasov app object
 * @param kin Kinetic aspect of the species
 * @param lbo Pointer to LBO
 * @param fin Input distribution function
 * @param rhs RHS, incremented
 */
void vm_pkpm_species_lbo_rhs(
  gkyl_vlasov_app *app, const struct vm_species *kin, struct vm_pkpm_lbo_collisions *lbo,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Release species LBO object.
 *
 * @param app Vlasov app object
 * @param sm Species LBO object to release
 */
void vm_pkpm_species_lbo_release(
  const struct gkyl_vlasov_app *app, const struct vm_pkpm_lbo_collisions *lbo
);

/** vm_pkpm_species API */

/**
 * Node geometry of the grid of the app for the PKPM solver, from the geometry of the app
 * (vm_geom_node_geom_acquire): 2 nodes per direction in the volume, at which the flow, the
 * thermal speed and the field direction are formed, with the Jacobian of the map in its terms.
 *
 * @param app Vlasov app object
 * @param num_surf_quad Nodes per direction of a face (0: those of the volume)
 * @return Acquired pointer to the node geometry
 */
struct gkyl_dg_node_geom *vm_pkpm_species_node_geom_acquire(
  struct gkyl_vlasov_app *app, int num_surf_quad
);

/**
 * Initialize species.
 *
 * @param pkpm App input
 * @param app Vlasov app object
 * @param s On output, initialized species object
 */
void vm_pkpm_species_init(
  struct gkyl_vm *pkpm, struct gkyl_vlasov_app *app, struct vlasov_species *s
);

/**
 * Compute the configuration-space variables of a stage over the extended range: the raw
 * moments of the normalized distributions, the flow u and the thermal speed xi (nodal
 * quotients of the fluid state), the kinetic coupling moments
 * [p_par, p_perp, q_par, q_perp, s (3), r (3)], the constraints and theta = T_perp/T.
 *
 * @param app Vlasov app object
 * @param species Species object
 * @param fin Input distribution functions
 * @param fluidin Input fluid state [rho, M (3), E]
 */
void vm_pkpm_species_calc_pkpm_vars(
  gkyl_vlasov_app *app, struct vlasov_species *species, const struct gkyl_array *fin,
  const struct gkyl_array *fluidin
);

/**
 * Configuration-space face fluxes of the stage, the kinetic and the fluid flux and both rates in
 * one pass (the species' rates must be cleared by the caller), then the frame gradients of the
 * volume terms, which need the blend of the faces.
 */
void vm_pkpm_species_face_flux(
  gkyl_vlasov_app *app, struct vlasov_species *species, const struct gkyl_array *fin
);

/** Particle loss rates through the absorbing walls from the stored fluxes (into the bflux of the kinetic aspect). */
void vm_pkpm_species_calc_bflux(gkyl_vlasov_app *app, struct vlasov_species *s);

// Held background (vm_pkpm_species_background.c): the distributions (the background of the kinetic
// block) and the fluid state (that of the fluid block), both or neither; the force, the remainder,
// the stage methods and the release are those of the two aspects.
void vm_pkpm_species_background_init(struct gkyl_vlasov_app *app, struct vlasov_species *s);

// Project the background of a PKPM species into its state: the distributions, normalized to the
// constraints at the nodes, and the fluid state, limited as the initial condition is.
void vm_pkpm_species_background_project(gkyl_vlasov_app *app, struct vlasov_species *s, double t0);

// Multiply (divide = false) or divide (divide = true) every block of the phase-space expansions
// of fin by the velocity-space Jacobian of its velocity cell, into fout (which may be fin). The
// Jacobian of the continuous piecewise-linear velocity map is one number per velocity cell, so
// this is exact: from the distributions to the stored ones and back. Host arrays.
void vm_pkpm_species_scale_jacobvel(
  const struct vm_species *kin, const struct gkyl_range *phase_range, bool divide,
  const struct gkyl_array *fin, struct gkyl_array *fout
);

// Check a projection of the distributions of a PKPM species (initial condition or background):
// GKYL_PROJ_FUNC or GKYL_PROJ_VLASOV_LTE without moment functions (the moments are those of the
// fluid block); exits otherwise. Returns whether it gives distributions (false for a
// GKYL_PROJ_FUNC projection without a function).
bool vm_pkpm_kinetic_species_check_proj(const struct gkyl_vlasov_projection *proj);

// The unit Maxwellian in w on the velocity grid of the kinetic aspect (3 modes per velocity cell,
// times the velocity-space Jacobian), its discrete moments corrected to [1, 0, 1]: a new host
// array. It is the local thermodynamic equilibrium of the normalized distributions and the target
// of the BGK-form operators.
struct gkyl_array *vm_pkpm_kinetic_species_unit_maxwellian_new(
  gkyl_vlasov_app *app, const struct vm_species *kin
);

// The eight distributions of a projection checked by vm_pkpm_kinetic_species_check_proj into the
// state of the kinetic aspect (projected, rescaled to the constraints at the nodes, with the
// velocity-map and position-map Jacobians); f1 is used as a buffer.
void vm_pkpm_kinetic_species_project(
  gkyl_vlasov_app *app, struct vm_species *kin, const struct gkyl_vlasov_projection *proj, double t0
);

// A fluid state given by func into the state of the fluid aspect (on the basis or, with
// eval_on_nodes, at its nodes; with the position-map Jacobian).
void vm_pkpm_fluid_species_project(
  gkyl_vlasov_app *app, struct vm_fluid_species *fl, evalf_t func, void *ctx, double t0
);

// Source object: see the source member of gkyl_vlasov_kinetic_species in gkyl_vlasov.h.
void vm_pkpm_species_source_init(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_source *src
);
void vm_pkpm_species_source_calc_rate(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_source *src
);
void vm_pkpm_species_source_calc_dist(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_source *src
);
void vm_pkpm_species_source_kinetic_rhs(
  gkyl_vlasov_app *app, struct vm_species *kin, struct vm_pkpm_source *src,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);
void vm_pkpm_species_source_write(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_source *src, double tm, int frame
);
void vm_pkpm_species_source_release(const gkyl_vlasov_app *app, const struct vm_pkpm_source *src);

// Project a configuration-space profile at the physical coordinates of the position map and
// scale it. Returns a new array (on the device in a GPU run) on the extended range with the
// values at the 2^cdim interior Gauss-Legendre nodes.
struct gkyl_array *vm_pkpm_species_coll_profile_new(
  gkyl_vlasov_app *app, void (*eval)(double t, const double *xn, double *fout, void *ctx),
  void *ctx, double scale
);
// The self-collision frequency of the input at the nodes, scaled by nu_frac: a new array (on the
// device in a GPU run) on the extended range. Without an input function it is zero and the
// species' collision-frequency object (vm_pkpm_species_coll_cross.c) fills it every stage.
struct gkyl_array *vm_pkpm_species_coll_self_nu_new(
  gkyl_vlasov_app *app, const struct vlasov_species *s, double nu_frac
);
// The target of the BGK-form operators: vm_pkpm_kinetic_species_unit_maxwellian_new on the device
// in a GPU run.
struct gkyl_array *vm_pkpm_species_bgk_target_new(gkyl_vlasov_app *app, struct vlasov_species *s);

// BGK collisions: nu (f_target - f) with the normalized unit Maxwellian target. Self collisions
// conserve the density, momentum and energy, so they never touch the fluid.
void vm_pkpm_species_bgk_init(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_bgk_collisions *bgk
);

// Cross-species collisions of the species with a fluid aspect (vm_coll_exchange.c).
// Operations of a species that needs none.
void vm_coll_cross_prim_none(
  gkyl_vlasov_app *app, struct vlasov_species *s, const struct gkyl_array *fluid
);
void vm_coll_cross_moms_none(gkyl_vlasov_app *app, struct vlasov_species *s);
// Node values [n, u (3), vtsq] of a fluid state of the species.
void vm_coll_cross_prim_nodal(
  gkyl_vlasov_app *app, struct vlasov_species *s, const struct gkyl_array *fluid
);
// The two frequencies of the pair (species, partner i) at the nodes, into nu_self and nu_other of
// the species. The partner forms the same two from the same node values.
void vm_coll_cross_pair_nu(gkyl_vlasov_app *app, struct vlasov_species *s, int i);
// Reference density, temperature, Planck constant and permittivity of the Coulomb logarithm of
// a computed frequency (1 where the input does not set them).
void vm_coll_cross_ref_params(const struct gkyl_vlasov_collisions *coll, double ref[4]);
// The partners of a species among the first num_partners of its input: those with a fluid
// aspect, with their reference frequencies and exchange coefficients, and the kinetic ones (of
// a PKPM species); and the node values of its fluid state. Call once the containers of all
// species exist and the kinetic species are linked.
void vm_coll_cross_partners_init(gkyl_vlasov_app *app, struct vlasov_species *s, int num_partners);
void vm_coll_cross_partners_release(const struct vm_coll_cross *cross);
// Collision data of a fluid species; call for every fluid species. One without partners gets
// operations that do nothing.
void vm_fluid_species_coll_cross_init(gkyl_vlasov_app *app, struct vlasov_species *s);
void vm_fluid_species_coll_cross_release(
  const gkyl_vlasov_app *app, const struct vm_coll_cross *cross
);
// Initialize the exchange of the species that have partners; call after the collision data of
// every species (vm_pkpm_species_coll_cross_init, vm_fluid_species_coll_cross_init).
void vm_coll_exchange_init(gkyl_vlasov_app *app);

/**
 * The exchange coefficients of the pairs of species from their fluid states at the start of a
 * source step (nothing if the source step does not take the exchange); call after
 * vm_coll_static_source_coefs.
 *
 * @param app Vlasov app object.
 */
void vm_coll_exchange_source_coefs(gkyl_vlasov_app *app);

/**
 * Keep the node values of the species whose collisions the source step takes (those of the
 * exchange and those with static partners) at the start of the step, for its further iterations
 * (vm_coll_exchange_source_centre); call after vm_coll_exchange_source_coefs.
 *
 * @param app Vlasov app object.
 */
void vm_coll_exchange_source_save(gkyl_vlasov_app *app);

/**
 * The coefficients of the collisions of a further iteration of the source step at the time-centred
 * state of the iteration before: the node values of the present fluid states (those the iteration
 * before gave) averaged with those of the start of the step (vm_coll_exchange_source_save), the
 * computed self frequencies of implicit kinetic operators, the exchange coefficients of the pairs
 * and the coefficients of the collisions with static partners from them. The average of n, u and
 * vtsq at each node takes the mean of the temperatures, with no part of the energy of the change
 * of the flows. Rates that depend on the temperature then make the step second order in it where
 * one iteration from the start state is first order.
 *
 * @param app Vlasov app object.
 */
void vm_coll_exchange_source_centre(gkyl_vlasov_app *app);

/**
 * Record what the species gained from their partners that are not static in a source step, from the
 * averages of the step (nothing without diagnostics or if the source step does not take the
 * exchange); the update that completes adds it to the totals (vm_coll_static_source_commit).
 *
 * @param app Vlasov app object.
 * @param dt Source step.
 */
void vm_coll_exchange_source_record(gkyl_vlasov_app *app, double dt);

/**
 * Append the momentum and the energy each species that writes collision diagnostics gained from
 * each of its partners in the exchange since the start of the run (integrated over the domain)
 * to its record in time.
 *
 * @param app Vlasov app object.
 * @param tm Time-stamp.
 */
void vm_coll_exchange_calc_integrated(gkyl_vlasov_app *app, double tm);

/**
 * Scale the gains of the species in the collisions of the last source step (the time-centred
 * state for output takes half of those of its step).
 *
 * @param app Vlasov app object
 * @param fac Factor
 */
void vm_coll_exchange_scale_source(gkyl_vlasov_app *app, double fac);

/**
 * Write the records of the gains (vm_coll_exchange_calc_integrated) to the files
 * <app>-<species>-coll_exch_<partner>.gkyl, with the columns [momentum (3), energy], and clear
 * them. After a restart they are appended.
 *
 * @param app Vlasov app object.
 */
void vm_coll_exchange_write_integrated(gkyl_vlasov_app *app);

/**
 * Write the exchange of a species with its partners at the present states of the species
 * (write_coll_exchange), the p=1 expansions of [R (3), R^0, Q] (gkyl_fluid_coll_cross_exchange),
 * to <app>-<species>_coll_exchange_<frame>.gkyl. Its node values and collision frequencies are
 * formed from those states in arrays of its own. No-op for a species that does not write it.
 *
 * @param app Vlasov app object.
 * @param s Species.
 * @param tm Time of the frame.
 * @param frame Frame number.
 */
void vm_coll_exchange_write_fields(
  gkyl_vlasov_app *app, const struct vlasov_species *s, double tm, int frame
);

/**
 * Mark the records of the gains as written before (a restart: the files are appended to; the
 * gains start from zero again).
 *
 * @param app Vlasov app object.
 */
void vm_coll_exchange_restart(gkyl_vlasov_app *app);

/**
 * Check the collision rates of the input of the app (held by its exchange while the app is
 * created): the species they name exist and each has a function or a table on at least two
 * temperatures. Exits otherwise.
 *
 * @param app Vlasov app object.
 */
void vm_coll_exchange_check_rates(const gkyl_vlasov_app *app);
// The momentum and energy exchange between the species with partners over dt, on the given
// fluid states (indexed by the species of the app), which it updates in place, in SSP-RK3 stage
// stage (which sets the weight of its gains in the diagnostics). It first forms the node values
// of those states (and the self frequencies of implicit operators).
void vm_coll_exchange_advance(
  gkyl_vlasov_app *app, int stage, double dt, struct gkyl_array *fluid[]
);
void vm_coll_exchange_release(const gkyl_vlasov_app *app);

// Collisions of the species with a fluid aspect with static fluid species (vm_coll_static.c): a
// friction and a relaxation of the internal energy of the species, with the exchange
// coefficients of the Greene closure of the species with each static species.
/**
 * Create the updaters and arrays of the species with static partners (the lists of the exchange
 * are set); call from vm_coll_exchange_init.
 *
 * @param app Vlasov app object.
 */
void vm_coll_static_init(gkyl_vlasov_app *app);

/**
 * The coefficients of the collisions of every species with static partners for a source step,
 * from the present fluid states (the node values of the static species and of the species are
 * formed first).
 *
 * @param app Vlasov app object.
 */
void vm_coll_static_source_coefs(gkyl_vlasov_app *app);

/**
 * The coefficients of the collisions of every species with static partners from the present node
 * values of the species and of the static species (vm_coll_exchange_source_centre sets those of
 * the species).
 *
 * @param app Vlasov app object.
 */
void vm_coll_static_source_coefs_nodal(gkyl_vlasov_app *app);

/**
 * Record the momentum and energy every species gained from its static partners in the source
 * step just taken over dt, from the time averages the solve returned (nothing without collision
 * diagnostics).
 *
 * @param app Vlasov app object.
 * @param dt Time step of the source step.
 */
void vm_coll_static_source_record(gkyl_vlasov_app *app, double dt);

/**
 * Add the gains of the last source step to those of the completed steps (the update that took
 * it is complete).
 *
 * @param app Vlasov app object.
 */
void vm_coll_static_source_commit(gkyl_vlasov_app *app);

/**
 * The collisions of a species with its static partners as explicit sources of a stage: their
 * momentum and energy sources added to the right-hand side of its fluid state, their rate to
 * the rate of its step bound, and the gains per unit time recorded (nothing unless the
 * collisions with static species are explicit and the species has static partners).
 *
 * @param app Vlasov app object.
 * @param s Species.
 * @param fluid Fluid state of the stage.
 * @param jacob Jacobian of the grid at the nodes that the right-hand side carries (NULL: none).
 * @param rhs Right-hand side of the fluid state, incremented.
 */
void vm_coll_static_rhs(
  gkyl_vlasov_app *app, struct vlasov_species *s, const struct gkyl_array *fluid,
  const struct gkyl_array *jacob, struct gkyl_array *rhs
);

/**
 * Add the gains per unit time of the explicit collisions with static species in the present
 * stage, over its step, to those of the step (the last stage completes it).
 *
 * @param app Vlasov app object.
 * @param stage SSP-RK3 stage.
 * @param dt Step of the stage (dt, dt/4, 2 dt/3).
 */
void vm_coll_static_stage_record(gkyl_vlasov_app *app, int stage, double dt);

// Computed self-collision frequency and the kinetic part of the cross-species collisions of a
// PKPM species (vm_pkpm_species_coll_cross.c), for LBO and BGK alike.
// Initialize them for a species; call for every PKPM species, after the collision objects of all
// species exist. A species with a given self frequency and no partners gets operations that do
// nothing.
void vm_pkpm_species_coll_cross_init(gkyl_vlasov_app *app, struct vlasov_species *s);
// Node values [n, u (3), vtsq] of the species from the fluid state of the stage, and its
// self-collision frequency when it is computed.
void vm_pkpm_species_coll_cross_prim(
  gkyl_vlasov_app *app, struct vlasov_species *s, const struct gkyl_array *fluidin
);
// The rate of the kinetic operator of the stage with every partner at the nodes. Call after the
// node values (and the LBO moments) of every species.
void vm_pkpm_species_coll_cross_moms(gkyl_vlasov_app *app, struct vlasov_species *s);
void vm_pkpm_species_coll_cross_release(
  const gkyl_vlasov_app *app, const struct vm_coll_cross *cross
);

// Temperature source (vm_pkpm_species_source_bgk.c). The explicit form enters the right-hand
// sides before the closures: its energy relaxation is computed with the species' staging and
// added by the fluid right-hand side, the relaxation of the distributions by the kinetic one. The
// implicit form is one backward-Euler step over dt on a distribution and a fluid state of the
// species (interior only), together with its implicit BGK collisions if it has them: _moms steps
// the energy of the fluid and forms the shape factor (after vm_coll_exchange_advance), _advance
// steps the distribution.
void vm_pkpm_species_source_bgk_init(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_source_bgk *src
);
void vm_pkpm_species_source_bgk_calc_fluid(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_source_bgk *src,
  const struct gkyl_array *fluidin
);
void vm_pkpm_species_source_bgk_kinetic_rhs(
  gkyl_vlasov_app *app, struct vm_species *kin, struct vm_pkpm_source_bgk *src,
  const struct gkyl_array *fin, struct gkyl_array *rhs_f
);
void vm_pkpm_species_source_bgk_implicit_moms(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_source_bgk *src, double dt,
  struct gkyl_array *fluid
);
void vm_pkpm_species_source_bgk_implicit_advance(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_source_bgk *src,
  struct gkyl_array *f
);
void vm_pkpm_species_source_bgk_release(
  const gkyl_vlasov_app *app, const struct vm_pkpm_source_bgk *src
);
// Project M0_perp and N_perp of the distributions f onto the plane perpendicular to the current b
// at the Gauss-Legendre nodes of b, in place, over the extended ranges.
void vm_pkpm_species_project_transverse(
  gkyl_vlasov_app *app, struct vlasov_species *species, struct gkyl_array *f
);
// Gyrophase-mixing integrating factor of the first-harmonic blocks, after the
// forward Euler accumulate of stage s (fout = fin + h rhs; the gyration is explicit in rhs). At
// s = 1 it freezes the mixing of the step (the field and the rate at the phase nodes). At damped
// nodes it writes the first-harmonic blocks of fout as the value whose SSP-RK3 combination with the
// state at the start of the step is the integrating-factor stage, and restores int M0_perp dw = 0
// where the mixing acted.
void vm_pkpm_species_harm_exp_advance(
  gkyl_vlasov_app *app, struct vlasov_species *species, int stage, double h, struct gkyl_array *fout
);

// out += a conf * phase for every block of a phase array (the bin-op kernels act on one
// block of num_basis components); phase may hold fewer blocks than out (e.g. [F, G] only).
void vm_pkpm_species_accumulate_conf_phase(
  gkyl_vlasov_app *app, struct vm_species *kin, struct gkyl_array *out, double a,
  const struct gkyl_array *conf, const struct gkyl_array *phase
);

void vm_pkpm_species_bgk_kinetic_rhs(
  gkyl_vlasov_app *app, struct vm_species *kin, struct vm_pkpm_bgk_collisions *bgk,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);
// One backward-Euler step of the BGK operator over dt on a distribution of the species (interior
// only): _moms forms the shape factor of the step (after vm_coll_exchange_advance), _advance
// steps the distribution.
void vm_pkpm_species_bgk_implicit_moms(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_bgk_collisions *bgk, double dt
);
void vm_pkpm_species_bgk_implicit_advance(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_bgk_collisions *bgk,
  struct gkyl_array *f
);
void vm_pkpm_species_bgk_release(
  const gkyl_vlasov_app *app, const struct vm_pkpm_bgk_collisions *bgk
);

/**
 * Apply the vertex positivity limiter to a fluid state over the local range and record the
 * cells it acted on and its counts for the step in progress. The records of the run take those
 * of a step when it completes (vm_pkpm_species_complete_step), so a step that is retaken leaves
 * none.
 *
 * @param app Vlasov app object
 * @param fl Fluid aspect of the species
 * @param fluid Fluid state [rho, M, E] to limit in place
 */
void vm_pkpm_species_apply_positivity(
  gkyl_vlasov_app *app, struct vm_fluid_species *fl, struct gkyl_array *fluid
);

/**
 * Compute the diagnostic variables that need the configuration pass (the pressure
 * force a_P), for output. Uses the species scratch arrays.
 *
 * @param app Vlasov app object
 * @param species Species object
 * @param fin Input distribution function
 * @param fluidin Input fluid species array
 */
void vm_pkpm_species_calc_diag_vars(
  gkyl_vlasov_app *app, struct vlasov_species *species, const struct gkyl_array *fin,
  const struct gkyl_array *fluidin
);

/**
 * Compute everything of the stage that reads this species and the field alone (staging phase
 * 1): the transverse projection of the first harmonic, the moments, the primitive variables,
 * the coupling moments and T_perp/T, the distributions at the nodes, the LBO moments, the node
 * values of the fluid state, the face fluxes with their gradients and wall losses, and the
 * energy relaxation of the explicit temperature source.
 *
 * @param app Vlasov app object
 * @param sp Species object
 * @param stage SSP-RK3 stage (1, 2 or 3): the closures take the speeds of the velocity-domain
 *              edges from the closures of the stage before, those of stage 1 from the last stage
 *              of the last completed step
 * @param fin Distribution functions of the stage (the first harmonic is projected in place)
 * @param fluidin Fluid state of the stage
 */
void vm_pkpm_species_calc_self_moms(
  gkyl_vlasov_app *app, struct vlasov_species *sp, int stage, struct gkyl_array *fin,
  const struct gkyl_array *fluidin
);

/**
 * Compute what reads other species (staging phase 2): the rate of the kinetic operator with
 * the collision partners, the rate of the boundary-flux source and the source distributions.
 * Must run after phase 1 for all species.
 *
 * @param app Vlasov app object
 * @param sp Species object
 * @param fin Distribution functions of the stage
 * @param fluidin Fluid state of the stage
 */
void vm_pkpm_species_calc_coupled_vars(
  gkyl_vlasov_app *app, struct vlasov_species *sp, const struct gkyl_array *fin,
  const struct gkyl_array *fluidin
);

/**
 * Compute the right-hand side of the kinetic equations of a species: the configuration pass,
 * the first-harmonic terms, sources, collisions, the closures and the velocity pass.
 *
 * @param app Vlasov app object
 * @param kin Kinetic aspect of the species
 * @param fin Input distribution functions
 * @param em EM field (unused: the species reads the physical fields of the stage on the field)
 * @param rhs On output, the right-hand side of the kinetic equations
 * @return Maximum stable time-step
 */
double vm_pkpm_kinetic_species_rhs(
  gkyl_vlasov_app *app, struct vm_species *kin, const struct gkyl_array *fin,
  const struct gkyl_array *em, struct gkyl_array *rhs
);

/**
 * Compute the right-hand side of the fluid equations of a species: the fluid solve on the
 * stored face fluxes, the source and the energy relaxation of the temperature source, momentum
 * diffusion and, with explicit sources, the electromagnetic force.
 *
 * @param app Vlasov app object
 * @param fl Fluid aspect of the species
 * @param fluidin Input fluid state
 * @param em EM field
 * @param rhs On output, the right-hand side of the fluid equations
 * @return Maximum stable time-step
 */
double vm_pkpm_fluid_species_rhs(
  gkyl_vlasov_app *app, struct vm_fluid_species *fl, const struct gkyl_array *fluidin,
  const struct gkyl_array *em, struct gkyl_array *rhs
);

/**
 * Complete a time step of a species: keep the closures of its last stage for the first stage of
 * the next step, and add the records of its stages (the positivity limiter, the nulled closure
 * nodes) to those of the run.
 *
 * @param app Vlasov app object
 * @param sp Species object
 */
void vm_pkpm_species_complete_step(gkyl_vlasov_app *app, struct vlasov_species *sp);

/**
 * Discard the records of the stages since the last completed step (the positivity limiter, the
 * nulled closure nodes).
 *
 * @param app Vlasov app object
 * @param sp Species object
 */
void vm_pkpm_species_discard_step(gkyl_vlasov_app *app, struct vlasov_species *sp);

/**
 * Complete the stage of a species after the forward-Euler accumulate: the gyrophase-mixing
 * integrating factor of the first harmonic and the positivity limiter of the fluid state.
 *
 * @param app Vlasov app object
 * @param sp Species object
 * @param stage Stage of the SSP-RK3 step (1, 2 or 3)
 * @param dt Time-step
 * @param fout Distribution functions of the completed stage
 * @param fluidout Fluid state of the completed stage
 */
void vm_pkpm_species_finish_stage(
  gkyl_vlasov_app *app, struct vlasov_species *sp, int stage, double dt, struct gkyl_array *fout,
  struct gkyl_array *fluidout
);

/**
 * Apply BCs to species distribution functions 
 *
 * @param app Vlasov app object
 * @param kin Kinetic aspect of the species
 * @param f Distribution function to apply BCs to
 */
void vm_pkpm_species_apply_bc(
  gkyl_vlasov_app *app, const struct vm_species *kin, struct gkyl_array *f
);

/**
 * Apply BCs to the fluid state of a species
 *
 * @param app Vlasov app object
 * @param fl Fluid aspect of the species
 * @param fluid Fluid state [rho, M, E] to apply BCs to
 */
void vm_pkpm_fluid_species_apply_bc(
  gkyl_vlasov_app *app, const struct vm_fluid_species *fl, struct gkyl_array *fluid
);

/**
 * Delete resources used in species.
 *
 * @param app Vlasov app object
 * @param species Species object to delete
 */
void vm_pkpm_species_release(const gkyl_vlasov_app *app, struct vlasov_species *s);
