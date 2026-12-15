// Private header for use in Gyrokinetic app: do not include in user-facing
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
#include <gkyl_array_average.h>
#include <gkyl_array_integrate.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_reduce.h>
#include <gkyl_array_dg_reduce.h>
#include <gkyl_array_rio.h>
#include <gkyl_bc_basic.h>
#include <gkyl_bc_basic_gyrokinetic.h>
#include <gkyl_bc_emission.h>
#include <gkyl_bc_emission_spectrum.h>
#include <gkyl_bc_emission_elastic.h>
#include <gkyl_bc_sheath_gyrokinetic.h>
#include <gkyl_bc_twistshift.h>
#include <gkyl_twistshift_dg.h>
#include <gkyl_bgk_collisions.h>
#include <gkyl_boundary_flux.h>
#include <gkyl_dg_advection.h>
#include <gkyl_dg_array_mask.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_dg_calc_gk_rad_vars.h>
#include <gkyl_gk_collisionless_flux.h>
#include <gkyl_gk_collisionless_passive_flux.h>
#include <gkyl_dg_cx.h>
#include <gkyl_dg_gyrokinetic.h>
#include <gkyl_dg_gyrokinetic_passive.h>
#include <gkyl_dg_iz.h>
#include <gkyl_dg_rad_gyrokinetic_drag.h>
#include <gkyl_dg_recomb.h>
#include <gkyl_dg_updater_gk_anomalous_diffusion.h>
#include <gkyl_dg_updater_gyrokinetic.h>
#include <gkyl_dg_updater_gyrokinetic_passive.h>
#include <gkyl_dg_updater_lbo_gyrokinetic.h>
#include <gkyl_mom_gyrokinetic.h>
#include <gkyl_mom_weighted_gyrokinetic.h>
#include <gkyl_dg_updater_rad_gyrokinetic.h>
#include <gkyl_dg_vlasov.h>
#include <gkyl_dg_vlasov_calc_hamil.h>
#include <gkyl_dg_vlasov_conf_flux_surf.h>
#include <gkyl_dg_vlasov_vel_flux_surf.h>
#include <gkyl_mom_vlasov.h>
#include <gkyl_mom_calc.h>
#include <gkyl_vlasov_position_map.h>
#include <gkyl_vlasov_triad_geom.h>
#include <gkyl_dynvec.h>
#include <gkyl_elem_type.h>
#include <gkyl_eqn_type.h>
#include <gkyl_eval_on_nodes.h>
#include <gkyl_fem_parproj.h>
#include <gkyl_fem_poisson_bctype.h>
#include <gkyl_deflated_fem_poisson.h>
#include <gkyl_ghost_surf_calc.h>
#include <gkyl_fem_poisson_perp.h>
#include <gkyl_fem_poisson_perp_adiabatic.h>
#include <gkyl_flux_surf_avg.h>
#include <gkyl_gk_geometry.h>
#include <gkyl_gk_geometry_mapc2p.h>
#include <gkyl_gk_geometry_tok.h>
#include <gkyl_gk_geometry_mirror.h>
#include <gkyl_gk_maxwellian_correct.h>
#include <gkyl_gk_maxwellian_proj_on_basis.h>
#include <gkyl_gk_maxwellian_moments.h>
#include <gkyl_gk_neut_fluid_prim_vars.h>
#include <gkyl_tok_geo.h>
#include <gkyl_translate_dim.h>
#include <gkyl_velocity_map.h>
#include <gkyl_gyrokinetic.h>
#include <gkyl_time_integ_gyrokinetic.h>
#include <gkyl_gyrokinetic_cross_prim_moms_bgk.h>
#include <gkyl_hyper_dg.h>
#include <gkyl_mat.h>
#include <gkyl_mom_bcorr_lbo_gyrokinetic.h>
#include <gkyl_mom_calc.h>
#include <gkyl_mom_calc_bcorr.h>
#include <gkyl_mom_gyrokinetic.h>
#include <gkyl_mom_weighted_gyrokinetic.h>
#include <gkyl_null_pool.h>
#include <gkyl_position_map.h>
#include <gkyl_prim_cross_m0deltas.h>
#include <gkyl_prim_lbo_calc.h>
#include <gkyl_prim_lbo_cross_calc.h>
#include <gkyl_prim_lbo_gyrokinetic.h>
#include <gkyl_prim_lbo_type.h>
#include <gkyl_proj_on_basis.h>
#include <gkyl_proj_powsqrt_on_basis.h>
#include <gkyl_proj_exp_on_basis.h>
#include <gkyl_range.h>
#include <gkyl_radiation_read.h>
#include <gkyl_rect_decomp.h>
#include <gkyl_rect_grid.h>
#include <gkyl_spitzer_coll_freq.h>
#include <gkyl_skin_surf_from_ghost.h>
#include <gkyl_tok_geo.h>
#include <gkyl_positivity_shift_gyrokinetic.h>
#include <gkyl_vlasov_lte_correct.h>
#include <gkyl_vlasov_lte_moments.h>
#include <gkyl_vlasov_lte_proj_on_basis.h>
#include <gkyl_vlasov_velocity_map.h>
#include <gkyl_util.h>

// Definitions of private structs and APIs attached to these objects
// for use in Gyrokinetic app.

// struct for holding moment correction inputs
struct correct_all_moms_inp {
  bool correct_all_moms; // boolean if we are correcting all the moments or only density
  double iter_eps; // error tolerance for moment fixes (density is always exact)
  int max_iter; // maximum number of iterations
  bool use_last_converged; // use last iteration value regardless of convergence?
};

// data for gyrokinetic moments
struct gk_species_moment {
  struct gk_geometry *gk_geom; // geometry struct for dividing moments by Jacobian
  struct gkyl_dg_bin_op_mem *mem_geo; // memory needed in dividing moments by Jacobian
  bool is_integrated; // boolean for if computing integrated moments
  // integrated moments do not need to divide by Jacobian since
  // the inverse Jacobian is already included in the computation
  int num_mom; // number of moments

  struct gkyl_array *marr; // array to moment data
  struct gkyl_array *marr_host; // host copy (same as marr if not on GPUs)

  enum gkyl_distribution_moments type; // Moment computed.

  // Species the moments are of (kinetic species only). Its gyroaveraged potential, gyro_phi,
  // enters the Hamiltonian moments.
  const struct gk_species *species;

  // MF 2025/07/18: These two objects shouldn't be here. They are needed by
  // fluid neutral moments, and we should get them directly from app->basis or
  // species->info, but these are not passes to some of the methods. Should
  // change that.
  int num_basis_conf; // Number of conf-space basis functions.
  double mass; // Species mass.
  // This method should probably be replaced by an updater.
  void (*fluid_calc_M)(
    const struct gk_species_moment *sm, const struct gkyl_range phase_rng,
    const struct gkyl_range conf_rng, const struct gkyl_array *fin
  );

  union {
    // Kinetic species .............................................. //
    struct {
      // Options for moment calculation:
      // 1. Compute the moment directly with dg_updater_moment_gyrokinetic
      // 2. Compute the moments of the equivalent Maxwellian (n, u_par, T/m)
      // 3. Compute the moments of the equivalent Bi-Maxwellian (n, u_par, T_par/m, T_perp/m)
      //    Latter two options use specialized gkyl_gyrokinetic_maxwellian_moments updater
      union {
        struct {
          struct gkyl_gk_maxwellian_moments *gyrokinetic_maxwellian_moms;
        };
        struct {
          struct gkyl_vlasov_lte_moments *vlasov_lte_moms; // Updater for computing LTE moments
        };
        struct {
          struct gkyl_mom_gyrokinetic *mcalc;
          struct gkyl_mom_weighted_gyrokinetic *mcalc_weighted;
        };
        struct {
          struct gkyl_mom_type *mom_type; // Vlasov (triad) moment type for neutrals.
          struct gkyl_mom_calc *mom_calc; // Vlasov moment calculator for neutrals.
        };
      };
    };

    // Fluid species .............................................. //
    struct {
      struct gkyl_gk_neut_fluid_prim_vars *nf_prim_vars;
      struct gkyl_gk_fluid_moments *gf_moms;
    };
  };

  // Methods chosen at runtime.
  void (*calc_func)(
    const struct gkyl_gyrokinetic_app *app, const struct gk_species_moment *sm,
    const struct gkyl_range phase_rng, const struct gkyl_range conf_rng,
    const struct gkyl_array *fin
  );
  void (*weighted_calc_func)(
    const struct gkyl_gyrokinetic_app *app, const struct gk_species_moment *sm,
    const struct gkyl_range phase_rng, const struct gkyl_range conf_rng,
    const struct gkyl_array *fin, const struct gkyl_range *wgt_rng, const struct gkyl_array *wgt
  );
  void (*release_func)(const struct gkyl_gyrokinetic_app *app, const struct gk_species_moment *sm);
  void (*diag_jacobgeo_div_func)(
    const struct gkyl_gyrokinetic_app *app, struct gk_species_moment *sm,
    struct gkyl_array *Jmom_in, struct gkyl_array *mom_out
  );
};

// Volume-integrated moments.
struct gk_integ_moms {
  int num; // Number of integrated moments.
  struct gk_species_moment *ops; // Moment calculators.
  int offset[GKYL_F_MOMENT_COUNT]; // Index of the first component of each moment in red_*.
  int num_mom_all; // Number of components of all the moments.
  double *red_local, *red_global; // Reduction buffers (on device if using GPUs).
  gkyl_dynvec *diag; // Integrated moments over time (one per moment).
  bool is_first_write; // Whether diag is being written for the first time.
};

// Arrays stepped in time along with the distribution function of a species.
struct gk_stepped_moms {
  int num; // Number of arrays.
  struct gkyl_array **f, **f1, **fnew; // Time integrated moment rates, f=0 at start of each step.
  struct gkyl_array **rate; // Final step-average rates, retained if step fails.
  const struct gkyl_range **range; // Range each array is stepped on.
};

// Forward declare species struct.
struct gk_species;
struct gk_neut_species;

struct gk_lte {
  struct gkyl_array *f_lte; // Maxwellian distribution.

  struct gk_species_moment moms; // Computes Maxwellian moments.

  // LTE distribution function projection object
  // also corrects the density of projected distribution function
  union {
    struct {
      struct gkyl_gk_maxwellian_proj_on_basis *proj_max;
      struct gkyl_gk_maxwellian_correct *corr_max;
    };
    struct {
      struct gkyl_vlasov_lte_proj_on_basis *proj_lte;
      struct gkyl_vlasov_lte_correct *corr_lte;
    };
  };

  long n_iter; // Total number of iterations from correcting moments.
  long num_corr; // Total number of times the correction updater is called.
  bool correct_all_moms; // Boolean if we are correcting all the moments.
  gkyl_dynvec corr_stat;
  bool is_first_corr_status_write_call;

  // Methods chosen at runtime.
  void (*from_moms_func)(
    gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_lte *lte,
    const struct gkyl_array *moms_lte
  );
  void (*from_f_func)(
    gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_lte *lte,
    const struct gkyl_array *fin
  );
  void (*write_max_corr_status_func)(gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns);
  void (*release_func)(const struct gkyl_gyrokinetic_app *app, const struct gk_lte *lte);
};

struct gk_rad_drag {
  enum gkyl_radiation_id radiation_id; // Type of radiation.
  bool write_diagnostics; // Whether to write diagnostics out.
  int num_cross_collisions; // Number of species we cross-collide with.
  struct gk_species *collide_with[GKYL_MAX_SPECIES]; // Cross-species we collide with.
  struct gk_neut_species
    *collide_with_neut[GKYL_MAX_SPECIES]; // Neutral cross-species we collide with.
  int collide_with_idx[2 * GKYL_MAX_SPECIES]; // Index of species we collide with.
  bool is_neut_species[2 * GKYL_MAX_SPECIES]; // Flag of whether neutral or Gk species.

  // Drag coefficients in vparallel and mu for each species being collided with.
  struct gkyl_gk_rad_drag *vnu_surf;
  struct gkyl_gk_rad_drag *vnu;
  struct gkyl_gk_rad_drag *vsqnu_surf;
  struct gkyl_gk_rad_drag *vsqnu;
  struct gkyl_dg_calc_gk_rad_vars *calc_gk_rad_vars;
  struct gkyl_array *rad_fit_ne[2 * GKYL_MAX_SPECIES];

  struct gk_species_moment
    moms[2 * GKYL_MAX_SPECIES]; // Moments needed in radiation update (need number density).

  struct gk_species_moment m2; // M2 of radiation update (needed for emissivity).
  struct gkyl_array *emissivity[2 * GKYL_MAX_SPECIES];
  struct gkyl_array *emissivity_host[2 * GKYL_MAX_SPECIES];
  struct gkyl_array *emissivity_rhs;
  struct gkyl_array *emissivity_denominator;

  struct gkyl_array
    *nvnu_surf; // Total vparallel radiation drag surface expansion including density scaling.
  struct gkyl_array
    *nvnu; // Total vparallel radiation drag volume expansion including density scaling.
  struct gkyl_array
    *nvsqnu_surf; // Total mu radiation drag surface expansion including density scaling.
  struct gkyl_array *nvsqnu; // Total mu radiation drag volume expansion including density scaling.

  struct gkyl_array *
    *vtsq_min_per_species; // Smallest vtsq that radiation is calculated (one for each
  // fit), divided by configuration space normalization
  struct gk_species_moment prim_moms; // Primitive moments.
  struct gkyl_array *vtsq; // Thermal speed squared.
  struct gkyl_array *m0; // M0 moment.

  // Host-side copies for I/O.
  struct gkyl_array *nvnu_surf_host;
  struct gkyl_array *nvnu_host;
  struct gkyl_array *nvsqnu_surf_host;
  struct gkyl_array *nvsqnu_host;

  gkyl_dg_updater_collisions *drag_slvr; // Radiation solver.

  struct gk_species_moment integ_moms; // Integrated moments.
  double *red_integ_diag, *red_integ_diag_global; // Reduced integrated moments.
  gkyl_dynvec integ_diag; // Integrated moments in time.
  bool is_first_integ_write_call; // Whether dynvec is being written for the 1st time.

  struct gkyl_msgpack_map_elem *io_meta_surfmu; // Metadata for I/O of mu surf array.
  int io_meta_surfmu_len; // Number of elements in io_meta_surfmu.
  struct gkyl_msgpack_map_elem *io_meta_surfvpar; // Metadata for I/O of vpar surf array.
  int io_meta_surfvpar_len; // Number of elements in io_meta_surfvpar.

  // Methods chosen at runtime:
  void (*moms_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_rad_drag *rad,
    const struct gkyl_array *fin[], const struct gkyl_array *fin_neut[]
  );
  void (*rhs_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_rad_drag *rad,
    const struct gkyl_array *fin, struct gkyl_array *rhs
  );
  void (*write_drag_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame);
  void (*write_emissivity_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame
  );
  void (*calc_integrated_mom_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm);
  void (*write_integrated_mom_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks);
};

struct gk_collisionless {
  enum gkyl_gk_collisionless_type collisionless_id; // Type of collisionless terms.
  // Whether the full distribution or its perturbation around a static background is evolved.
  enum gkyl_gk_deltaf_type deltaf_id;
  bool no_by; // Whether to neglect the toroidal field (b_y=0).
  bool write_diagnostics; // Whether to write diagnostics out.
  double scale_fac; // Factor multiplying collisionless terms.

  // Organization of the different equation objects and the required data and solvers
  union {
    // Charged (gyrokinetic) species ............................................ //
    struct {
      struct gkyl_array *flux_surf; // Array for surface phase space flux
      struct gkyl_array *flux_surf_ho; // Host array for surface phase space flux
      struct gkyl_gk_collisionless_flux *surf_flux_op; // Collisionless fluxes.
      struct gkyl_gk_collisionless_flux
        *surf_flux_em_complete_op; // EM collisionless fluxes without Apardot contribution.
      gkyl_dg_updater_gyrokinetic *slvr; // Collisionless solver.
      gkyl_dg_updater_gyrokinetic *slvr_em_complete; // EM without Apardot contribution.

      // Passive advection (only for GKYL_GK_COLLISIONLESS_PASSIVE).
      struct gkyl_array *passive_speeds; // Conf-space passive speeds.
      struct gkyl_array *passive_speeds_ho; // Host copy of passive_speeds.
      struct gkyl_gk_collisionless_passive_flux *passive_surf_flux_op; // Passive flux updater.
      gkyl_dg_updater_gyrokinetic_passive *passive_slvr; // Passive collisionless solver.

      // Static background distribution, with conf-space ghost cells filled (only for the
      // delta-f model, which evolves the perturbation around it).
      struct gkyl_array *f0;
      struct gkyl_array *f0_m0; // Its number density (times Jacobian).
      double f0_int_m0; // Its number of particles (integrated over the global domain).

      // Methods chosen at runtime.
      void (*flux_func)(
        gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
        const struct gkyl_array *fin
      );
      void (*flux_func_em_complete)(
        gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
        const struct gkyl_array *fin
      );
      void (*subtract_background_func)(
        const struct gk_collisionless *gkcls, struct gkyl_array *fin,
        const struct gkyl_range *phase_rng
      );
      void (*total_dens_func)(
        gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
        const struct gkyl_array *fin
      );
      void (*total_dens_gyroavg_func)(
        gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
        const struct gkyl_array *fin
      );
    };
    // Neutral (Vlasov) species ............................................ //
    struct {
      int num_surf_conf_nodes; // Number of surface nodes at configuration-space surfaces.
      int num_surf_vel_nodes; // Number of surface nodes at velocity-space surfaces.

      struct gkyl_array *conf_flux_surf; // Modal expansion of surface fluxes at conf-space surfaces.
      struct gkyl_array
        *vel_flux_surf; // Modal expansion of surface fluxes at velocity-space surfaces.
      struct gkyl_dg_vlasov_conf_flux_surf
        *calc_conf_flux; // Updater for computing surface fluxes (conf).
      struct gkyl_dg_vlasov_vel_flux_surf
        *calc_vel_flux; // Updater for computing surface fluxes (vel).

      struct gkyl_dg_eqn *eqn_vlasov; // Vlasov (triad) equation object.
      struct gkyl_hyper_dg *slvr_vlasov; // Vlasov solver.
    };
  };
  void (*rhs_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls,
    const struct gkyl_array *fin, struct gkyl_array *rhs
  );
  void (*rhs_em_complete_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls,
    const struct gkyl_array *fin, struct gkyl_array *rhs
  );
  void (*fdot_scaling)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls,
    struct gkyl_array *rhs, struct gkyl_array *cflrate, struct gkyl_range *rng
  );
  void (*write_diags_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls, double tm,
    int frame
  );
  // Methods for neutral species.
  void (*rhs_func_neut)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_collisionless *gkcls,
    const struct gkyl_array *fin, struct gkyl_array *rhs
  );
  void (*write_diags_func_neut)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_collisionless *gkcls,
    double tm, int frame
  );
};

struct gk_lbo_collisions {
  enum gkyl_collision_id collision_id; // type of collisions
  bool write_diagnostics; // Whether to write diagnostics out.
  bool not_in_dfdt; // Whether to not add collision contribution to df/dt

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
  struct gkyl_array *m2self; // Second velocity moment of self species.
  gkyl_prim_lbo_calc *coll_pcalc; // LBO primitive moment calculator

  int num_cross_collisions; // number of species we cross-collide with
  struct gk_species *collide_with[GKYL_MAX_SPECIES]; // pointers to cross-species we collide with
  bool norm_nu_cross; // Whether to compute cross-species collision frequency in space and time.
  double norm_nu_fac_cross
    [GKYL_MAX_SPECIES]; // Cross collision frequency without factor of n_r/(v_ts^2+v_tr^2)^(3/2).
  double alpha_E_fac[GKYL_MAX_SPECIES]; // Time-independent factor in alpha_E.
  double betaGreenep1; // Galue of Greene's factor beta + 1.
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

  struct gk_species_moment moms; // Moments needed in LBO (M0, M1, M2).

  gkyl_dg_updater_collisions *coll_slvr; // collision solver

  // Pointers to methods chosen at runtime.
  void (*moms_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_lbo_collisions *lbo,
    const struct gkyl_array *fin
  );
  void (*self_nu_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_lbo_collisions *lbo,
    const struct gkyl_array *fin
  );
  void (*cross_nu_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_lbo_collisions *lbo,
    int coll_idx
  );
  void (*alpha_E_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_lbo_collisions *lbo,
    int coll_idx
  );
  void (*cross_moms_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_lbo_collisions *lbo
  );
  void (*rhs_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_lbo_collisions *lbo,
    const struct gkyl_array *fin, struct gkyl_array *rhs
  );
  void (*write_mom_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame);
};

struct gk_bgk_collisions {
  enum gkyl_collision_id collision_id; // Type of collisions.
  bool write_diagnostics; // Whether to write diagnostics out.

  struct gkyl_array *self_nu; // Self-collision frequency.
  struct gkyl_array *nu_sum; // Sum of collision frequencies.
  struct gkyl_array *nu_sum_host; // Host arrays for I/O.
  bool norm_nu_self; // Whether to compute self-species collision frequency in space and time.
  double norm_nu_fac_self; // Self collision frequency without factor of n_s/(2*v_ts^2)^(3/2).
  double vtsq_min; // Minimum vtsq.
  struct gkyl_spitzer_coll_freq
    *spitzer_calc; // Updater for Spitzer collisionality if computing Spitzer value

  int num_cross_collisions; // number of species we cross-collide with
  struct gk_species *collide_with[GKYL_MAX_SPECIES]; // pointers to cross-species we collide with
  bool norm_nu_cross; // Whether to compute cross-species collision frequency in space and time.
  double norm_nu_fac_cross
    [GKYL_MAX_SPECIES]; // Cross collision frequency without factor of n_r/(v_ts^2+v_tr^2)^(3/2).
  double alpha_E_fac[GKYL_MAX_SPECIES]; // Time-independent factor in alpha_E.
  double betaGreenep1; // Galue of Greene's factor beta + 1.
  double delta_sr; // Free parameter in relationship between alpha_E and nu_sr.
  double other_m[GKYL_MAX_SPECIES]; // Masses of species colliding with.
  struct gkyl_array
    *other_prim_moms[GKYL_MAX_SPECIES]; // Self-primitive moments of species colliding with.
  struct gkyl_array *cross_prim_moms; // Cross-primitive moments.
  struct gkyl_array *cross_nu[GKYL_MAX_SPECIES]; // Cross-species collision frequencies.
  struct gkyl_array *alpha_E; // Morse's alpha_E factor.
  struct gkyl_gyrokinetic_cross_prim_moms_bgk *cross_calc; // Cross-species moment computation.

  struct gkyl_array *nu_fmax; // Collision frequency times Maxwellian.
  struct gkyl_bgk_collisions *up_bgk; // BGK updater (also computes stable timestep).

  bool implicit_step; // Whether or not to take an implcit BGK step.
  double dt_implicit; // Timestep used by the implicit collisions.

  // Pointers to methods chosen at runtime.
  void (*moms_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_bgk_collisions *bgk,
    const struct gkyl_array *fin
  );
  void (*moms_func_implicit)(
    gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_bgk_collisions *bgk,
    const struct gkyl_array *fin
  );
  void (*self_nu_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_bgk_collisions *bgk
  );
  void (*cross_nu_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_bgk_collisions *bgk,
    int coll_idx
  );
  void (*alpha_E_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_bgk_collisions *bgk,
    int coll_idx
  );
  void (*cross_moms_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_bgk_collisions *bgk,
    int coll_idx
  );
  void (*cross_moms_method_func)(gkyl_gyrokinetic_app *, const struct gk_species *, struct gk_bgk_collisions *, const struct gkyl_array *);
  void (*cross_moms_method_implicit_func)(gkyl_gyrokinetic_app *, const struct gk_species *, struct gk_bgk_collisions *, const struct gkyl_array *);
  void (*rhs_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_bgk_collisions *bgk,
    const struct gkyl_array *fin, double dt, struct gkyl_array *rhs
  );
  void (*rhs_func_implicit)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_bgk_collisions *bgk,
    const struct gkyl_array *fin, double dt, struct gkyl_array *rhs
  );
  void (*write_mom_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame);
  // For neutral species (will hopefully remove when we unify species types).
  void (*moms_func_neut)(
    gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
    const struct gkyl_array *fin
  );
  void (*moms_func_implicit_neut)(
    gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
    const struct gkyl_array *fin
  );
  void (*self_nu_func_neut)(
    gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk
  );
  void (*cross_nu_func_neut)(
    gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
    int coll_idx
  );
  void (*alpha_E_func_neut)(
    gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
    int coll_idx
  );
  void (*cross_moms_func_neut)(
    gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
    int coll_idx
  );
  void (*rhs_func_neut)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
    const struct gkyl_array *fin, double dt, struct gkyl_array *rhs
  );
  void (*rhs_func_implicit_neut)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
    const struct gkyl_array *fin, double dt, struct gkyl_array *rhs
  );
  void (*write_mom_func_neut)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
  );
};

struct gk_anomalous_diff {
  enum gkyl_gk_anomalous_diff_id anom_diff_id; // Type of diffusion.
  bool write_diagnostics; // Whether to write diagnostics out.
  struct gkyl_array *diffD; // Diffusivity.
  struct gkyl_dg_updater_gk_anomalous_diffusion *slvr; // Anomalous diffusion equation solver.
  // Methods chosen at runtime.
  void (*rhs_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_anomalous_diff *gkad,
    const struct gkyl_array *fin, struct gkyl_array *rhs
  );
  void (*write_diags_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_anomalous_diff *gkad, double tm,
    int frame
  );
};

enum gkyl_species_bflux_type {
  GK_SPECIES_BFLUX_NONE = 0, // Do nothing.
  GK_SPECIES_BFLUX_CALC_FLUX, // Put boundary fluxes in ghost of rhs.
  GK_SPECIES_BFLUX_CALC_FLUX_STEP_MOMS, // Also step the moments of bflux.
  GK_SPECIES_BFLUX_CALC_FLUX_STEP_MOMS_DIAGS // Also compute/write diagnostics.
};

#define BFLUX_MAX_MOM_NAMES 12
// Also the core parts of the parallel boundaries (has_LCFS).
#define BFLUX_MAX_BOUNDARIES (2 * GKYL_MAX_CDIM + 2)

struct gk_boundary_fluxes {
  bool allocated_solver, allocated_moms, allocated_diags;
  // Objects used to compute boundary fluxes.
  int num_boundaries; // Number of boundaries to compute bfluxes at.
  int num_calc_boundaries; // Also counts the core parts, after the boundaries.
  int boundaries_core_idx[2 * GKYL_MAX_CDIM]; // Index of the core part, or -1.
  int boundaries_dir[BFLUX_MAX_BOUNDARIES]; // Direction of bflux boundaries.
  enum gkyl_edge_loc boundaries_edge[BFLUX_MAX_BOUNDARIES]; // Edge of bflux boundaries.
  struct gkyl_range
    *boundaries_conf_skin[BFLUX_MAX_BOUNDARIES]; // Conf-space ghost range of boundaries.
  struct gkyl_range
    *boundaries_conf_ghost[BFLUX_MAX_BOUNDARIES]; // Conf-space ghost range of boundaries.
  struct gkyl_range
    *boundaries_phase_skin[BFLUX_MAX_BOUNDARIES]; // Phase-space skin range of boundaries.
  struct gkyl_range
    *boundaries_phase_ghost[BFLUX_MAX_BOUNDARIES]; // Phase-space ghost range of boundaries.
  struct gkyl_range *boundaries_phase_ghost_nosub; // Not a sub range of local_ext.
  struct gkyl_range *boundaries_conf_skin_fullx[2 * GKYL_MAX_CDIM]; // Whole x range (for IWL).
  int num_eqns; // Number of equations with boundary fluxes.
  const struct gkyl_dg_eqn **eqns; // Array of equation objects with boundary fluxes.
  gkyl_boundary_flux *flux_slvr[BFLUX_MAX_BOUNDARIES]; // boundary flux solver
  struct gkyl_array **flux; // Array storing boundary fluxes.
  // Objects used for calculating moments.
  int num_calc_moms; // Number of moments of boundary fluxes to compute.
  bool *is_hamiltonian_mom; // True if need Hamiltonian moments.
  bool a_hamiltonian_mom; // There is one Hamiltonian moment.
  struct gkyl_array *phi; // Potential used by the Hamiltonian moments.
  struct gkyl_bc_basic_gyrokinetic *gfss_bc_op[BFLUX_MAX_BOUNDARIES]; // Applies BCs to bmag and phi.
  struct gkyl_array *bc_buffer; // Buffer used by gfss_bc_op;
  struct gk_stepped_moms step_moms; // Owned boundary-flux moments.
  int step_moms_idx; // Index of the first boundary-flux moment in the species view.
  struct gk_species_moment *moms_op; // Moments calculator.
  // Objects used for calculating diagnostics.
  int *diag_mom_idx; // Index of each diag mom in the array of calc moms.
  int num_calc_integ_moms; // Number of integrated moments to compute.
  int *calc_integ_mom_idx; // Index of each calc integ mom in the array of calc moms.
  struct gkyl_translate_dim **transdim; // Updater that projects to lower dim.
  struct gkyl_rect_decomp *decomp_surf[GKYL_MAX_CDIM]; // Surface decomposition object.
  struct gkyl_comm *comm_surf[GKYL_MAX_CDIM]; // Surface communicator object.
  struct gkyl_range surf_local[GKYL_MAX_CDIM],
    surf_local_ext[GKYL_MAX_CDIM]; // local, local-ext surface ranges.
  struct gkyl_rect_grid grid_surf[GKYL_MAX_CDIM]; // Surface grid.
  struct gkyl_array **mom_surf, **mom_surf_ho; // Moments on the surface.
  struct gkyl_array **mom_sol_core; // Moments with SOL and core components (has_LCFS).
  struct gkyl_array_integrate **integ_op; // Operator that integrates over volume.
  double *integ_moms_local, *integ_moms_global; // Integrated moments in this time step.
  gkyl_dynvec *intmom; // Integrated moments of the boundary fluxes.
  bool is_first_intmom_write_call[2 * GKYL_MAX_CDIM]; // Flag 1st writing of blux_intmom.
  // Function pointers to various methods.
  void (*bflux_rhs_func)(
    gkyl_gyrokinetic_app *app, struct gk_boundary_fluxes *bflux, const struct gkyl_array *fin,
    struct gkyl_array *rhs
  );
  void (*bflux_calc_moms_func)(
    gkyl_gyrokinetic_app *app, struct gk_boundary_fluxes *bflux, const struct gkyl_array *rhs,
    struct gkyl_array **bflux_moms
  );
  void (*bflux_get_flux_func)(
    struct gk_boundary_fluxes *bflux, int dir, enum gkyl_edge_loc edge, struct gkyl_array *out,
    const struct gkyl_range *out_rng
  );
  void (*bflux_get_flux_mom_func)(
    struct gk_boundary_fluxes *bflux, int dir, enum gkyl_edge_loc edge,
    enum gkyl_distribution_moments mom_type, struct gkyl_array **bflux_moms, struct gkyl_array *out,
    const struct gkyl_range *out_rng
  );
  void (*bflux_calc_integrated_mom_func)(
    gkyl_gyrokinetic_app *app, void *species, struct gk_boundary_fluxes *bflux, double tm
  );
  void (*bflux_write_integrated_mom_func)(
    gkyl_gyrokinetic_app *app, void *species, struct gk_boundary_fluxes *bflux
  );
  void (*bflux_write_mom_func)(
    gkyl_gyrokinetic_app *app, void *species, struct gk_boundary_fluxes *bflux, double tm, int frame
  );
};

struct gk_recycle_wall {
  // Recycling wall boundary conditions.
  // Input struct must include number of impact species,
  // name of the species, and recycling fraction.
  struct gkyl_gyrokinetic_emission_inp *params;
  int num_species;

  int dir; // Direction orthogonal to the recycling boundary..
  enum gkyl_edge_loc edge; // Edge of the recycling boundary.
  gkyl_boundary_flux *f0_flux_slvr; // Operator that computes the neutral flux.
  struct gkyl_dg_bin_op_mem *mem_geo; // Memory for calculating flux ratio.

  struct gkyl_rect_grid emit_grid; // Ghost grid of the emitting boundary.
  struct gkyl_range *emit_ghost_r; // Ghost range of the emitting boundary (sub of local_ext).
  struct gkyl_range *emit_skin_r; // Skin range of the emitting boundary (sub of local_ext).
  struct gkyl_range emit_buff_r; // Ghost range of the emitting boundary.
  struct gkyl_range emit_cbuff_r; // Conf-space ghost range of the emitting boundary.

  struct gk_species *impact_species[GKYL_MAX_SPECIES]; // Pointers to impacting species

  struct gkyl_rect_grid impact_grid[GKYL_MAX_SPECIES]; // Ghost grid of the impacting boundary.
  struct gkyl_range
    *impact_ghost_r[GKYL_MAX_SPECIES]; // Ghost range of the impacting boundary (sub of local_ext).
  struct gkyl_range impact_buff_r[GKYL_MAX_SPECIES]; // Ghost range of the impacting boundary.
  struct gkyl_range
    impact_cbuff_r[GKYL_MAX_SPECIES]; // Conf-space ghost range of the impacting boundary.

  struct gkyl_array *bc_buffer; // Fixed buffers for recycle BCs.
  struct gkyl_array *phase_flux_gk[GKYL_MAX_SPECIES]; // Array to put phase-flux into.
  struct gkyl_array *m0_flux_gk[GKYL_MAX_SPECIES]; // M0 moment of ion flux.
  struct gkyl_mom_gyrokinetic *m0op_gk[GKYL_MAX_SPECIES]; // M0 moment solver for ion flux.

  struct gkyl_array *unit_phase_flux_neut; // Unit-density neutral flux.
  struct gkyl_array *unit_m0_flux_neut; // MO moment of unit-density flux.
  struct gkyl_mom_type *m0op_neut_type; // M0 moment type for unit-density flux.
  struct gkyl_mom_calc *m0op_neut; // M0 moment solver for unit-density flux.

  struct gkyl_array *spectrum[GKYL_MAX_SPECIES]; // Unit-density Maxwellian is copied and scaled here.
  struct gkyl_range
    impact_normal_r[GKYL_MAX_SPECIES]; // Phase-space range w/ only velocities towards the boundary.
  struct gkyl_array *f_emit; // Array to fill neutral ghost cell with scaled Maxwellian distf.

  // Objects used for diagnostics.
  bool write_diagnostics;
  struct gkyl_array *f_diag;
  struct gkyl_array *emit_flux;
  struct gkyl_array *diag_out;
  struct gkyl_array *diag_out_ho;
  // Function pointers to diagnostic functions.
  void (*write_flux_func)(
    struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_recycle_wall *recyc,
    double tm, int frame
  );
};

struct gk_react {
  int num_react; // Number of reactions.
  bool all_gk; // Boolean for if reactions are only between gyrokinetic species.
  bool write_diagnostics; // Whether to write diagnostics out.
  struct gkyl_gyrokinetic_react_type
    react_type[GKYL_MAX_REACT]; // Input struct for type of reactions.

  struct gkyl_array *f_react; // Distribution function array which holds update for each reaction
  // form depends on type_self, e.g., for ionization and type_self == GKYL_SELF_ELC
  // f_react = n_donor*(fmax1(n_elc, upar_elc, vtiz1^2) + fmax2(n_elc, upar_donor, vtiz2^2) - f_elc)
  // RHS update is then obtained by incrementing rhs += coeff_react*f_react

  enum gkyl_react_id
    react_id[GKYL_MAX_REACT]; // What type of reaction (ionization, charge exchange, recombination).
  enum gkyl_react_self_type type_self[GKYL_MAX_REACT]; // What is the role of species in this reaction
  struct gk_species *species_elc[GKYL_MAX_REACT]; // Electron species being reacted with.
  struct gk_species *species_ion[GKYL_MAX_REACT]; // Ion species being reacted with.
  int elc_idx[GKYL_MAX_REACT]; // Integer index of electron species being reacted with.
  int ion_idx[GKYL_MAX_REACT]; // Integer index of ion species being reacted with.
  int donor_idx[GKYL_MAX_REACT]; // Integer index of donor species being reacted with.
  int partner_idx[GKYL_MAX_REACT]; // Integer index of neut species in cx reaction.

  struct gkyl_array *coeff_react[GKYL_MAX_REACT]; // Reaction rate.
  struct gkyl_array *coeff_react_host[GKYL_MAX_REACT]; // Reaction rate.
  struct gkyl_array *vt_sq_iz1[GKYL_MAX_REACT]; // Ionization temperature.
  struct gkyl_array *vt_sq_iz2[GKYL_MAX_REACT]; // Ionization temperature.
  struct gkyl_array *Jm0_elc[GKYL_MAX_REACT]; // J*electron density.
  struct gkyl_array *Jm0_ion[GKYL_MAX_REACT]; // J*ion density.
  struct gkyl_array *Jm0_donor[GKYL_MAX_REACT]; // J*donor density.
  struct gkyl_array *Jm0_partner[GKYL_MAX_REACT]; // J*partner density.

  struct gkyl_array
    *react_lte_moms[GKYL_MAX_REACT]; // LTE/Maxwellian moments used for Maxwellian projection.
  struct gkyl_array *u_i[GKYL_MAX_REACT]; // Vector flow velocity for neutrals (ux, uy, uz).
  struct gkyl_array
    *u_i_dot_b_i[GKYL_MAX_REACT]; // u_i . b_i (Cartesian compoments of magnetic field unit vector).
  struct gkyl_array *vt_sq_donor[GKYL_MAX_REACT]; // Donor thermal velocity.
  struct gkyl_array *upar_ion[GKYL_MAX_REACT]; // Ion vector parallel flow velocity upar b_i.
  struct gkyl_array *vt_sq_ion[GKYL_MAX_REACT]; // Ion thermal velocity.
  struct gkyl_array *vt_sq_partner[GKYL_MAX_REACT]; // Neutral (partner) thermal velocity.

  union {
    // Ionization.
    struct {
      struct gkyl_dg_iz *iz[GKYL_MAX_REACT];
    };
    // Recombination.
    struct {
      struct gkyl_dg_recomb *recomb[GKYL_MAX_REACT];
    };
    // Charge exchange.
    struct {
      struct gkyl_dg_cx *cx[GKYL_MAX_REACT];
    };
  };

  // Methods chosen at runtime:
  void (*cross_moms_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_react *react,
    const struct gkyl_array *fin[], const struct gkyl_array *fin_neut[]
  );
  void (*rhs_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_react *react,
    const struct gkyl_array *fin, struct gkyl_array *rhs
  );
  void (*write_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_react *gkr, int ridx, double tm,
    int frame
  );
  // Neutral methods (MF 2025/10/28: to get rid of by unifying species types).
  void (*cross_moms_func_neut)(
    gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_react *react,
    const struct gkyl_array *fin[], const struct gkyl_array *fin_neut[]
  );
  void (*rhs_func_neut)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_react *react,
    const struct gkyl_array *fin, struct gkyl_array *rhs
  );
  void (*write_func_neut)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_react *gkr, int ridx,
    double tm, int frame
  );
};

struct gk_scaling {
  void (*set_density_func)(gkyl_gyrokinetic_app *, struct gk_species *, struct gkyl_array *, struct gkyl_array *);
  bool write_diagnostics; // Whether to write diagnostics.
  enum gkyl_gk_species_scaling_type type; // Type of scaling operation.

  union {
    struct {
      // Objects for GKYL_GK_SPECIES_SCALING_RECYCLING_IZ_BALANCE.
      int num_boundaries; // Number of boundaries.
      int boundaries_dir[GKYL_MAX_CDIM * 2]; // Direction of boundaries.
      enum gkyl_edge_loc boundaries_edge[GKYL_MAX_CDIM * 2]; // Edge of boundaries.
      int elc_idx; // Index of electron species.
      int ion_idx; // Index of ion species.
      double recycling_coeff; // Recycling coefficient.

      struct gkyl_array *Jm0_init; // Initial number density times jacobgeo.
      struct gkyl_array *reactivity; // Reactivity.
      struct gkyl_array *dndt_react; // Reaction contribution.
      struct gkyl_dg_iz *iz_react_calc; // Operator to compute ionization rate.
      struct gkyl_array_integrate *integrate_op; // Operator that integrates an array.
      double react_vol_integ, *react_vol_integ_local,
        *react_vol_integ_global; // Volume integral of reaction contribution.

      struct gkyl_range
        boundaries_conf_ghost[2 * GKYL_MAX_CDIM]; // Ghost cells to where integrated M0 is computed.

      double *bflux_m0_vol_integ_local; // Local volume integral of boundary flux M0.
    };
    struct {
      // Info for GKYL_GK_SPECIES_SCALING_FIXED_FRACTION.
      int ref_species_idx; // Index of reference species species.
      double fixed_fraction; // Fraction of reference species density.
    };
    struct {
      // Objects for GKYL_GK_SPECIES_SCALING_BOLTZMANN.
      struct gkyl_proj_exp_on_basis *proj_exp; // Operator to project exp(A).
      struct gkyl_array *sheath_val; // Value at the sheath entrance, copied to interior cells.
      struct gkyl_array *buffer_conf; // Conf-space buffer array.
    };
    struct {
      // Objects for GKYL_GK_SPECIES_SCALING_ADIABATIC.
      struct gkyl_array *rho_bg; // Background charge density q_s n_s0 J (t=0 moments).
      struct gkyl_array *kJ; // K_s = (q_s^2 n_s0/T_s)*J (t=0 moments).
      struct gkyl_array *dens_adiab; // Adiabatic density times J (and density ratio).
    };
  };

  // Methods chosen at runtime.
  void (*cross_moms_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_scaling *sca,
    const struct gkyl_array *fin[], const struct gkyl_array *fin_neut[]
  );
  void (*rhs_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_scaling *sca,
    const struct gkyl_array *fin, struct gkyl_array *rhs
  );
  void (*apply_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_scaling *sca,
    struct gkyl_array *fin, struct gkyl_array **bflux[]
  );
  void (*write_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_scaling *sca, int ridx, double tm,
    int frame
  );
  // Neutral species function pointers (MF 2025/11/03: to be removed when we unify species types).
  void (*cross_moms_func_neut)(
    gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_scaling *sca,
    const struct gkyl_array *fin[], const struct gkyl_array *fin_neut[]
  );
  void (*rhs_func_neut)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_scaling *sca,
    const struct gkyl_array *fin, struct gkyl_array *rhs
  );
  void (*apply_func_neut)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_scaling *sca,
    struct gkyl_array *fin, struct gkyl_array **bflux[]
  );
  void (*write_func_neut)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_scaling *sca, int ridx,
    double tm, int frame
  );
};

// Context for c2p function passed to proj_on_basis.
struct gk_proj_on_basis_c2p_func_ctx {
  int cdim, vdim;
  struct gkyl_position_map *pos_map;
  struct gkyl_velocity_map *vel_map;
};

struct gk_proj {
  enum gkyl_projection_id proj_id; // Type of projection.
  struct gk_proj_on_basis_c2p_func_ctx proj_on_basis_c2p_ctx; // c2p function context.

  struct gkyl_array *fluid_prim; // Four primitive fields on the selected device.
  // Function that performs the projection.
  void (*calc_func)(
    gkyl_gyrokinetic_app *, struct gk_species *, struct gk_proj *, struct gkyl_array *, double
  );
  void (*from_moms_func)(
    gkyl_gyrokinetic_app *, struct gk_species *, struct gk_proj *, struct gkyl_array *, double
  );

  union {
    // Function projection.
    struct {
      struct gkyl_proj_on_basis *proj_func; // Projection operator for specified function.
      struct gkyl_array *proj_host; // Array for projection on host-side if running on GPUs.
    };
    // Maxwellian and Bi-Maxwellian projection from primitive moments.
    struct {
      struct gkyl_array *dens; // Density (on device for GK Maxwellian Gaussian).

      struct gkyl_array *prim_moms_host; // Host-side prim_moms for initialization with proj_on_basis
      struct gkyl_array
        *prim_moms; // Prim_moms we pass to Maxwellian projection object (potentially on device)
      bool maxwellian_moms_from_file;
      bool bimaxwellian_moms_from_file;
      bool dens_from_file;
      bool upar_from_file;
      bool temp_from_file;
      bool temppar_from_file;
      bool tempperp_from_file;

      bool correct_all_moms; // Boolean if we are correcting all the moments.

      struct gkyl_proj_on_basis *proj_dens; // Projection operator for density
      struct gkyl_array
        *vtsq; // vt^2 = T/m (temperature/mass) (on device for GK Maxwellian Gaussian).
      struct gkyl_proj_on_basis *proj_temp; // Projection operator for temperature.
      struct gkyl_array *vtsqpar; // Host-side vt_par^2 = Tpar/m (parallel temperature/mass).
      struct gkyl_array *vtsqperp; // Host-side vt_perp^2 = Tperp/m (perpendicular temperature/mass).
      struct gkyl_proj_on_basis *proj_temppar; // Projection operator for parallel temperature.
      struct gkyl_proj_on_basis *proj_tempperp; // Projection operator for perpendicular temperature.

      struct gkyl_array *gaussian_profile; // Shape of the source in configuration space (on device).
      struct gkyl_proj_on_basis
        *proj_gaussian; // Projection operator for the shape of the source in config space.

      union {
        struct {
          struct gkyl_array *
            upar; // upar for GK Maxwellian/Bi-Maxwellian projection (on device for GK Maxwellian Gaussian)
          struct gkyl_proj_on_basis
            *proj_upar; // Projection operator for upar for GK Maxwellian/Bi-Maxwellian projection.
          struct gkyl_gk_maxwellian_proj_on_basis *proj_max; // Maxwellian projection object for GK.
          struct gkyl_gk_maxwellian_correct *corr_max; // Maxwellian correction object for GK.
        };
        struct {
          struct gkyl_array *udrift; // Host-side udrift for Vlasov neutrals LTE projection.
          struct gkyl_proj_on_basis
            *proj_udrift; // Projection operator for udrift for Vlasov neutrals LTE projection.
          struct gkyl_vlasov_lte_proj_on_basis
            *proj_lte; // Maxwellian projection object for Vlasov neutrals.
          struct gkyl_vlasov_lte_correct
            *corr_lte; // Maxwellian correction object for Vlasov neutrals.
        };
      };
    };
  };

  // Functions chosen at runtime.
  void (*projection_calc)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_proj *proj, struct gkyl_array *f,
    double tm
  );
  void (*neut_calc_func)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_proj *proj,
    struct gkyl_array *f, double tm
  );
  void (*moms_correct)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_proj *proj, struct gkyl_array *f,
    double tm
  );
  void (*release_func)(const struct gkyl_gyrokinetic_app *app, const struct gk_proj *proj);
};

struct gk_adapt_source {
  bool adapt_particle, adapt_energy; // Adaptation flags.
  struct gk_species *
    adapt_species; // Non-owning pointer to the species whose particle loss is being adapted; lifetime managed elsewhere.
  int adapt_species_idx; // Index of the species whose particle loss is being adapted.
  double adapt_particle_fraction; // Fraction of particle loss to adapt to.
  double adapt_energy_fraction; // Fraction of energy loss to adapt to.

  int num_boundaries; // Number of boundaries to adapt to.
  int dir[2 * GKYL_MAX_CDIM]; // Direction to adapt.
  enum gkyl_edge_loc edge[2 * GKYL_MAX_CDIM]; // Edge to adapt.
  struct gkyl_range boundaries_phase_ghost
    [2 * GKYL_MAX_CDIM]; // Range of computation of the bflux and moment (ALL phase space ghost).
  struct gkyl_range boundaries_conf_ghost
    [2 * GKYL_MAX_CDIM]; // Range of integration in each boundary (SOL config space ghost).

  struct gk_species_moment integ_threemoms; // Integrated moment updater.
  double *red_integ_mom, *red_integ_mom_global; // For reduction.

  struct gkyl_array_integrate *integrate_op; // Operator that integrates an array.
  struct gkyl_array *bflux_m0, *bflux_m2; // Boundary flux moments.
  double *integ_m0,
    *integ_m2; // Integrated boundary flux moments for one boundary and one mpi process. (on device)

  double particle_src_curr, energy_src_curr; // current injection rates of the source.
  double particle_rate_loss, energy_rate_loss; // Loss rates we adapt to.
  double temperature_curr; // Current density and temperature.
};

struct gk_source {
  enum gkyl_source_id source_id; // Type of source.
  bool evolve; // Whether the source is time dependent.
  struct gkyl_array *source; // Applied source.
  struct gkyl_array *source_host; // Host copy for use in IO and projecting.
  struct gk_proj proj_source[GKYL_MAX_SOURCES]; // Projector for source.
  int num_sources; // Number of sources.

  int num_diag_mom; // Number of diagnostics moments.
  struct gk_species_moment *moms; // Diagnostic moments.
  struct gk_integ_moms integ_moms; // Integrated moments (requested + needed by the balance).
  gkyl_dynvec temp_diag, part_diag; // Src temperature and particle count diags.
  bool is_first_integ_write_call_adapt; // Flag for integrated moments dynvec written first time.
  struct gk_adapt_source adapt[GKYL_MAX_SOURCES]; // Adaptation source.
  int num_adapt_sources; // Number of adaptive sources.
  // Functions chosen at runtime.
  void (*write_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame);
  void (*write_mom_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame);
  void (*calc_integrated_mom_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm);
  void (*write_integrated_mom_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks);
  void (*adapt_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_source *src,
    struct gkyl_array *f_buffer, struct gkyl_array **bflux_moms[], double tm
  );
};

struct gk_damping {
  enum gkyl_gyrokinetic_damping_type type; // Type of damping term.
  bool evolve; // Whether the source is time dependent.
  struct gkyl_array *rate; // Damping rate.
  struct gkyl_array *rate_host; // Host copy for use in IO and projecting.
  // Functions chosen at runtime.
  void (*write_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame);
};

struct gk_fdot_multiplier_comp {
  enum gkyl_gyrokinetic_fdot_multiplier_type type; // Type of multiplicative function term.
  bool evolve; // Whether the multiplicative function is time dependent.
  struct gkyl_array *buffer; // Per-component working storage.
  struct gkyl_array *buffer_ho; // Host copy for use in IO and projecting.
  struct gk_proj_on_basis_c2p_func_ctx proj_on_basis_c2p_ctx; // c2p function context.

  // Loss cone mask objects
  struct gkyl_loss_cone_mask_gyrokinetic *lcm_proj_op; // Operator that projects the loss cone mask.
  struct gkyl_array *bmag_global; // Global bmag field used by the loss-cone updater.
  struct gkyl_array *phi_global; // Global phi field used by the loss-cone updater.
  struct gkyl_array *phi_wall_lo_global; // Global lower-wall potential used by the loss-cone updater.
  struct gkyl_array *phi_wall_up_global; // Global upper-wall potential used by the loss-cone updater.

  // Time dilation parameters (from input).
  double cfl_dt_min_value; // User-specified minimum dt value.
  double
    cfl_factor_times_omega_max; // User-specified factor multiplied by maximum characteristic frequency to get minimum dt.
  double f_threshold; // Threshold for mask-based time dilation.
  double time_dilation_scale_const; // Constant scale applied to the time dilation multiplier.

  // Time dilation mask object.
  struct gkyl_dg_array_mask *cfl_mask; // Mask object for time dilation masking.

  // Scratch doubles for time dilation computation.
  double *omega_max_local_cu; // GPU scratch space for reduce operation.
  double *global_max_f; // Allreduced global maximum across all processes
  double *local_max_f; // Process specific maximum

  struct gk_species
    *species_dt_is_set_from; // Pointer to another species which sets dt for the present species.

  // Function chosen at runtime: computes this component's contribution and multiplies it into combined_multiplier.
  void (*advance_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_fdot_multiplier_comp *fdmul,
    const struct gkyl_array *phi, const struct gkyl_array *f, const struct gkyl_array *cflrate,
    struct gkyl_array *combined_multiplier
  );
};

struct gk_fdot_multiplier {
  int num_multipliers; // Number of df/dt multipliers in chain.
  struct gk_fdot_multiplier_comp comp[GKYL_MAX_FDOT_MUL]; // Array of df/dt multiplier components.
  struct gkyl_array *multiplier; // Combined product of all component multipliers.
  struct gkyl_array *multiplier_host; // Host copy for I/O and projecting.
  bool write_diagnostics; // Whether to write the combined multiplier as a diagnostic.
  // Functions chosen at runtime.
  void (*write_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_fdot_multiplier *fdot_mult,
    double tm, int frame
  );
  void (*advance_times_cfl_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_fdot_multiplier *fdot_mult,
    const struct gkyl_array *phi, const struct gkyl_array *f, struct gkyl_array *cflrate
  );
  void (*advance_times_rate_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_fdot_multiplier *fdot_mult,
    const struct gkyl_array *phi, const struct gkyl_array *f, struct gkyl_array *rhs
  );
};

struct gk_source_bgk {
  enum gkyl_source_bgk_id source_bgk_id; // Type of source_bgk source.
  bool write_diagnostics; // Whether to write diagnostics out.
  double norm_power; // Normalized power, 2*P/(vdim_phys*m).
  struct gkyl_array *rate; // Sourcing rate.
  struct gkyl_array *Jrate; // Sourcing rate times the conf-space Jacobian.
  struct gkyl_array *vtsq_shape; // Spatial profile of the eq. Maxwellian's v_t^2.
  struct gkyl_array *Jrate_vtsq_shape; // Jrate times vtsq_shape.
  struct gkyl_array *Jrate_df; // Jrate times the difference between current and eq. distribution.
  struct gkyl_proj_on_basis *proj_feq; // Operator to project the equilibrium distribution function.
  struct gkyl_array *Jrate_mom; // Jrate times a velocity moment.
  struct gkyl_array *Jrate_cap; // Max value for Jrate_mom.
  struct gkyl_array_integrate *vol_integ_op; // Volume integrator.
  double *volint_local, *volint_global; // Local and global volume integrals.
  struct gkyl_array *M0dot, *M1dot, *M2dot; // Source rates for external sourcing
  struct gkyl_array *M0dot_host, *M1dot_host,
    *M2dot_host; // Host source rates for external sourcing
  double injection_time; // Injection time for external heating model
  double damping_factor; // Damping factor used to prevent negative densities
  double vtsq_amplitude; // Amplitude of squared thermal speed.
  struct gkyl_bgk_collisions *bgk_op; // BGK operator.
  bool implicit_step; // Whether or not to take an implcit BGK step.
  double dt_implicit; // Timestep used by the implicit collisions.
  struct gk_integ_moms integ_moms;
  struct gk_stepped_moms step_moms; // Owned BGK-source moments.
  int step_moms_idx; // Index of the first integrated moment in the species view.
  struct gk_species_moment correct_mom_op; // Correction moments.
  gkyl_dynvec vtsq_amp_diag; // Stores vtsq_amplitude for diagnostics.
  bool is_first_diag_dynvec_write_call; // Whether vtsq_amp_diag is being written for the first time.
  // Methods chosen at runtime.
  void (*rhs_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_source_bgk *src,
    const struct gkyl_array *fin, struct gkyl_array *rhs, struct gkyl_array **step_moms_out
  );
  void (*write_diags_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_source_bgk *src, double tm,
    int frame
  );
  void (*update_integrated_diags_rhs_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_source_bgk *src,
    struct gkyl_array **step_moms_out
  );
  void (*calc_integrated_diags_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_source_bgk *src, double tm
  );
  void (*write_integrated_diags_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_source_bgk *src
  );
};

struct gk_positivity {
  // Updater that enforces positivity by shifting f.
  enum gkyl_gyrokinetic_positivity_type type; // Type of positivity enforcement algorithm.
  bool
    quasineut_rescale; // Whether to rescale this species to enforce quasineutrality in the simulation.
  bool write_diagnostics; // Whether to output diagnostics.

  struct gkyl_array *fbuffer_ptr; // Pointer to an array were we store delta f.
  struct gkyl_array *delta_m0; // Number density of the positivity shift.
  struct gkyl_positivity_shift_gyrokinetic *shift_op_gk;
  struct gkyl_array *delta_m0s_tot; // Density of total positivity shift (like-species).
  struct gkyl_array *delta_m0r_tot; // Density of total positivity shift (other species).

  struct gk_species_moment moms; // Positivity shift diagnostic moments.
  struct gk_species_moment integ_moms; // Integrated moments.
  double *red_integ_diag, *red_integ_diag_global; // Reduced integrated moments.
  gkyl_dynvec integ_diag; // Integrated moments of the positivity shift.
  bool is_first_integ_write_call; // Flag first time writing integ_diag.
  bool integ_diag_file_exists; // Whether the integrated diagnostics file exists.

  // Methods chosen at runtime.
  void (*apply_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_positivity *pos,
    struct gkyl_array *fbuffer, struct gkyl_array *fout
  );
  void (*deltaf_moms_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_positivity *pos
  );
  void (*deltaf_integ_moms_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_positivity *pos
  );
  void (*write_diags_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_positivity *pos, double tm,
    int frame
  );
  void (*calc_integrated_diags_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_positivity *pos, double tm
  );
  void (*write_integrated_diags_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_positivity *pos
  );
};

// Terms of the balance of a species, each from the integrated moments of a module.
enum gk_species_balance_term {
  GK_SPECIES_BALANCE_TERM_F = 0, // Integrated moments of f (and of df/dt).
  GK_SPECIES_BALANCE_TERM_SRC, // Integrated moments of the source.
  GK_SPECIES_BALANCE_TERM_SRC_BGK, // Integrated moments of the BGK source.
  GK_SPECIES_BALANCE_TERM_BFLUX, // Integrated moments of the boundary fluxes.
  GK_SPECIES_BALANCE_TERM_COUNT // Number of terms (for internal use).
};

// Components of a species balance diagnostic.
enum gk_species_balance_comp {
  GK_SPECIES_BALANCE_COMP_ERR = 0, // mom_err = src + src_bgk - bflux_tot - mom_dot.
  GK_SPECIES_BALANCE_COMP_ERR_NORM, // mom_err*dt/mom.
  GK_SPECIES_BALANCE_COMP_MOM_DOT, // Time rate of change of the balanced quantity.
  GK_SPECIES_BALANCE_COMP_SRC, // Source contribution.
  GK_SPECIES_BALANCE_COMP_SRC_BGK, // BGK source contribution.
  GK_SPECIES_BALANCE_COMP_BFLUX, // Total flux through the boundaries.
  GK_SPECIES_BALANCE_COMP_COUNT // Number of components (for internal use).
};

// Components of an app balance diagnostic: those of the species balances,
// then the field terms of the energy balance.
enum gk_app_balance_comp {
  GK_APP_BALANCE_COMP_FIELD_DOT = GK_SPECIES_BALANCE_COMP_COUNT, // dE_field/dt.
  GK_APP_BALANCE_COMP_BG_DOT, // d/dt int rho_bg phi.
  GK_APP_BALANCE_COMP_APAR_DOT, // d/dt of -int |grad_perp A_par|^2/(2 mu0) (EM only).
  GK_APP_BALANCE_COMP_COUNT // Number of components (for internal use).
};

// Species level balance diagnostics.
struct gk_species_balance {
  int num_diags; // Number of balance diagnostics.
  enum gkyl_gyrokinetic_balance_diag diag_types[GKYL_GK_BALANCE_COUNT]; // Balance diagnostics.
  // Moment with every balanced quantity, added to the integrated diagnostics missing one.
  enum gkyl_distribution_moments mom_type;
  bool has_term[GK_SPECIES_BALANCE_TERM_COUNT]; // Whether the species has each term.
  enum gkyl_distribution_moments integ_mom[GK_SPECIES_BALANCE_TERM_COUNT][GKYL_GK_BALANCE_COUNT];
  int integ_comp[GK_SPECIES_BALANCE_TERM_COUNT][GKYL_GK_BALANCE_COUNT];
  double
    mom[GKYL_GK_BALANCE_COUNT]; // Last value of each balanced quantity (for the sum over species).
  // Amount of each balanced quantity in the static background of a delta-f species (0 otherwise),
  // added to mom so the error is normalized to the whole distribution.
  double mom_bg[GKYL_GK_BALANCE_COUNT];
  int num_comp; // Number of components in each balance diagnostic.
  gkyl_dynvec diag[GKYL_GK_BALANCE_COUNT]; // Balance diagnostic of each quantity.
  bool is_first_write
    [GKYL_GK_BALANCE_COUNT]; // Whether each diagnostic is being written for the first time.
};

// App level balance diagnostics.
struct gk_app_balance {
  int num_diags; // Number of balance diagnostics.
  enum gkyl_gyrokinetic_balance_diag diag_types[GKYL_GK_BALANCE_COUNT]; // Balance diagnostics.
  int num_comp[GKYL_GK_BALANCE_COUNT]; // Number of components in each balance diagnostic.
  gkyl_dynvec diag[GKYL_GK_BALANCE_COUNT]; // Balance diagnostic of each quantity.
  bool is_first_write
    [GKYL_GK_BALANCE_COUNT]; // Whether each diagnostic is being written for the first time.
};

// Projected material-wall potential associated with a species sheath BC.
struct gk_species_wall_potential {
  struct gkyl_array *phi;
  struct gkyl_array *phi_host;
  double last_time; // Time at which the prescribed profile was projected.
  bool has_time; // Whether last_time holds a valid evaluation time.
  gkyl_eval_on_nodes *projector;
  void (*advance_func)(
    gkyl_gyrokinetic_app *app, const struct gk_species_wall_potential *wall, double tm
  );
};

// Smoother along z of the FLR model, applied in place.
typedef void (*gk_species_flr_smooth_func)(gkyl_gyrokinetic_app *app, struct gkyl_array *arr);

// Moment (M0 or M1) gyroaveraged by the Pade FLR model.
struct gk_species_flr_pade_mu_mom {
  struct gk_species_moment calc; // Computes the moment (times J) in one mu cell.
  // Smoother along z of the moment of each mu cell, that of the field it is paired with.
  gk_species_flr_smooth_func smooth_func;
  struct gkyl_array *mom_mu; // Moment (times J) of each mu cell, from the last gyroaverage.
  // Gyroaveraged minus gyrocenter moment (times J) of the initial condition (M0 only).
  struct gkyl_array *offset;
  // Applies the offset to the gyroaveraged moment, given the moment of the gyrocenters.
  void (*offset_func)(
    gkyl_gyrokinetic_app *app, struct gk_species_flr_pade_mu_mom *pmom,
    const struct gkyl_array *mom, struct gkyl_array *mom_gyroavg
  );
};

// Pade FLR model of a species with the gyroradius of each magnetic moment.
struct gk_species_flr_pade_mu {
  int num_mu; // Number of mu cells.
  double *mu_node; // Magnetic moment each mu cell is gyroaveraged at.
  struct gkyl_range *mu_ranges; // Phase space range of each mu cell.
  // Gyroaverage operator of each mu cell (a perpendicular Helmholtz solver).
  struct gkyl_fem_poisson_perp **ops;
  struct gkyl_array *buff, *buff_gyroavg; // Buffers: general, and a gyroaveraged field.
  // Gyroaveraged moments: density (M0) and, with electromagnetic fields, particle flow (M1).
  struct gk_species_flr_pade_mu_mom mom[2];
  bool use_em; // Whether the particle flow is gyroaveraged (see gk_species_flr_em_new).
  // Weight of each mu cell in the average over mu (its density fraction), and the memory of
  // the division that computes it.
  struct gkyl_array *mu_avg_weight;
  // Density (times J) of each mu cell the weights are computed from: that of the last
  // gyroaveraged distribution, or that of the static background of a delta-f species.
  struct gkyl_array *mu_avg_dens;
  gkyl_dg_bin_op_mem *div_mem;
};

// FLR model of a species, chosen in the field input (see gk_species_flr.c).
struct gk_species_flr {
  struct gk_species_flr_pade_mu pade_mu; // Pade model with the gyroradius of each mu cell.
  // Whether the model removes the gyroaveraged minus gyrocenter density of the initial
  // condition, which a restart then has to compute from the initial condition as well.
  bool dens_offset_from_ic;
  // Functions that gyroaverage the potential, A_parallel and its time derivative (nothing
  // unless electromagnetic), and a moment of a distribution.
  void (*gyroaverage_phi_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
    const struct gkyl_array *phi, struct gkyl_array *phi_mu, struct gkyl_array *phi_avg
  );
  void (*gyroaverage_apar_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
    const struct gkyl_array *apar, struct gkyl_array *apar_mu
  );
  void (*gyroaverage_apardot_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
    const struct gkyl_array *apardot, struct gkyl_array *apardot_mu
  );
  void (*gyroaverage_mom_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
    const struct gk_species_moment *mom, const struct gkyl_array *fin,
    struct gkyl_array *mom_gyroavg
  );
  // Function scaling the distribution so its gyroaveraged density is a target.
  void (*correct_density_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
    const struct gkyl_array *target
  );
  // Function adapting the model to a species that evolves a perturbation around a static
  // background.
  void (*use_background_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
    const struct gkyl_array *f0
  );
  // Pointer to function releasing the objects of the model.
  void (*release_func)(const gkyl_gyrokinetic_app *app, const struct gk_species *gks);
};

// Species data.
struct gk_species {
  struct gkyl_gyrokinetic_species info; // Input data.
  bool is_fluid; // Species grid, basis and ranges describe configuration space.
  int num_moments; // Number of conservative moments in the fluid species state.
  void (*release_species_func)(const gkyl_gyrokinetic_app *, const struct gk_species *);

  struct gkyl_basis basis; // Phase-space basis for kinetic species, conf-space for fluid.

  // Basis on device (points to host basis if running w/o GPU).
  struct gkyl_basis *basis_on_dev;

  struct gkyl_job_pool *job_pool; // Job pool
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext; // Local ranges in the species grid.
  struct gkyl_range global, global_ext; // Global ranges in the species grid.

  struct gkyl_comm *comm; // Communicator for species-state arrays.
  int nghost[GKYL_MAX_DIM]; // Number of ghost-cells in each direction.

  struct gkyl_rect_grid grid_vel; // Velocity space grid.
  struct gkyl_range local_vel, local_ext_vel; // Local, local-ext velocity-space ranges.

  struct gkyl_velocity_map *vel_map; // Velocity mapping objects.

  struct gkyl_msgpack_map_elem *io_meta_basic; // Basic metadata for I/O (e.g. int diags).
  struct gkyl_msgpack_map_elem *io_meta_phase; // Metadata for I/O of phase grid quantities.
  struct gkyl_msgpack_map_elem *io_meta_conf; // Metadata for I/O of conf grid quantities.
  int io_meta_basic_len; // Number of elements in io_meta_basic.
  int io_meta_phase_len; // Number of elements in io_meta_phase.
  int io_meta_conf_len; // Number of elements in io_meta_conf.

  // Kinetic: distribution. Fluid: J*(rho, Mpar, E, pperp/B) on the conf grid.
  struct gkyl_array *f, *f1, *fnew; // State and time-stepping arrays.
  struct gkyl_array *cflrate; // CFL rate in each cell.
  struct gkyl_array *cflrate_ho; // CFL rate in each cell on host-side.

  struct gkyl_array *bc_buffer; // Buffer for BCs (used by bc_basic)
  struct gkyl_array *bc_buffer_lo_fixed, *bc_buffer_up_fixed; // Buffers for time independent BCs.

  struct gkyl_array *f_host; // Host copy for IO and initialization.

  struct gkyl_array *gyro_phi; // Gyroaveraged electrostatic potential.
  // Gyroaveraged parallel vector potential and its time derivative. Like hamil_phi, they have
  // the coefficients of each of the hamil_num_mu mu cells, one after the other, when the
  // gyroaverage depends on mu (FLR model with electromagnetic fields).
  struct gkyl_array *gyro_apar;
  struct gkyl_array *gyro_apardot;
  struct gkyl_array *apar_in; // A_parallel that is gyroaveraged into gyro_apar.
  // Potential in the Hamiltonian of the collisionless terms. It is gyro_phi, unless the
  // gyroaverage depends on mu, in which case it has the coefficients of the gyroaveraged
  // potential in each of the hamil_num_mu mu cells, one after the other.
  struct gkyl_array *hamil_phi;
  int hamil_num_mu;

  struct gk_species_moment
    sheath_moms; // Maxwellian moment array to get temperature and density for sheath BCs.
  struct gkyl_array *dens_sheath; // Zeroth maxwellian moment, at the sheath used for surrogate BCs.
  struct gkyl_array
    *temp_sheath; // Third maxwellian moment times mass, at the sheath used for surrogate BCs.

  struct gk_species_moment m0; // Computes charge density.
  struct gk_species_moment m1; // Computes current density.
  struct gk_species_moment *moms; // Diagnostic moments
  struct gk_integ_moms integ_moms; // Integrated moments (requested + needed by the balance).

  bool time_rate_diags; // Whether to compute df/dt diagnostics (requested or needed by the balance).
  struct gk_integ_moms fdot_integ_moms; // Integrated moments of df/dt.
  struct gkyl_array **fdot_mom_old, **fdot_mom_new; // Integrated moments of f_old/dt and f_new/dt.

  // Non-owning view of arrays stepped along with f in other modules.
  struct gk_stepped_moms step_moms;

  struct gk_species_balance gksbal; // Balance computations.

  struct gkyl_array_integrate *integ_wfsq_op; // Operator to integrate w*f^2.
  double *L2norm_local, *L2norm_global; // L2norm in local MPI process and across the communicator.
  gkyl_dynvec L2norm; // L2 norm.
  bool is_first_L2norm_write_call; // Whether dynvec is being written for the first time.

  int num_periodic_dir; // Number of periodic directions.
  int periodic_dirs[GKYL_MAX_CDIM]; // List of periodic directions.
  bool bc_is_np[GKYL_MAX_CDIM]; // Whether BC is nonperiodic.

  // Boundary conditions on lower/upper edges in each direction.
  struct gkyl_gyrokinetic_bc lower_bc[GKYL_MAX_CDIM], upper_bc[GKYL_MAX_CDIM];
  // Wall potentials supplied by the parallel sheath BCs.
  struct gk_species_wall_potential phi_wall_lo, phi_wall_up;
  // gyrokinetic sheath boundary conditions
  struct gkyl_bc_sheath_gyrokinetic *bc_sheath_lo;
  struct gkyl_bc_sheath_gyrokinetic *bc_sheath_up;
  // Pointers to updaters that apply (non-sheath) BC.
  struct gkyl_bc_basic_gyrokinetic *bc_lo[GKYL_MAX_CDIM];
  struct gkyl_bc_basic_gyrokinetic *bc_up[GKYL_MAX_CDIM];
  // Local skin/ghost ranges.
  struct gkyl_range local_lower_skin[GKYL_MAX_DIM];
  struct gkyl_range local_lower_ghost[GKYL_MAX_DIM];
  struct gkyl_range local_upper_skin[GKYL_MAX_DIM];
  struct gkyl_range local_upper_ghost[GKYL_MAX_DIM];
  // Global skin/ghost ranges.
  struct gkyl_range global_lower_skin[GKYL_MAX_DIM];
  struct gkyl_range global_lower_ghost[GKYL_MAX_DIM];
  struct gkyl_range global_upper_skin[GKYL_MAX_DIM];
  struct gkyl_range global_upper_ghost[GKYL_MAX_DIM];
  struct gkyl_range local_par_ext; // Range extended in parallel direction for TS BC.
  // Core and SOL ranges for IWL sims.
  struct gkyl_range global_core, global_ext_core, global_sol, global_ext_sol;
  struct gkyl_range local_core, local_ext_core, local_sol, local_ext_sol;
  struct gkyl_range local_lower_skin_par_core, local_lower_ghost_par_core;
  struct gkyl_range local_upper_skin_par_core, local_upper_ghost_par_core;
  struct gkyl_range local_lower_skin_par_sol, local_lower_ghost_par_sol;
  struct gkyl_range local_upper_skin_par_sol, local_upper_ghost_par_sol;
  // GK IWL sims need a core range extended in z, and a TS BC updater.
  struct gkyl_range local_par_ext_core; // Core range extended in parallel direction.
  // Objects used for TS BCs.
  struct gkyl_bc_twistshift *bc_ts[2]; // Twist-shift operators (lower and upper).
  struct gkyl_range *bc_ts_skin[2], *bc_ts_ghost[2]; // Twist-shift skin and ghost ranges.
  int bc_ts_num_edge, bc_ts_edge[2]; // Twist-shift boundaries this MPI rank is on.
  struct gkyl_boundary_flux *bc_ts_flux_slvr[2]; // Fluxes leaving through the boundaries.
  bool has_bc_ts; // Whether there are twist-shift BCs.
  void (*bc_ts_flux_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
    struct gkyl_array *rhs
  );

  struct gk_proj proj_init; // Projector for initial conditions.

  struct gk_collisionless collisionless; // Collisionless terms.

  struct gk_source src; // Plasma source.

  struct gk_damping damping; // Damping term: -nu(z)*f.

  struct gk_fdot_multiplier fdot_mult; // Functions multiplying df/dt.

  struct gk_anomalous_diff anom_diff; // Anomalous diffusion.

  struct gk_source_bgk bgk_src; // BGK source.

  // Boundary fluxes used for other solvers and diagnostics.
  struct gk_boundary_fluxes bflux;

  struct gk_lte lte; // Object constructing LTE distributions.

  struct gk_scaling sca; // Recycle react scale.

  struct gk_lbo_collisions lbo; // LBO collisions object.
  struct gk_bgk_collisions bgk; // BGK collisions object.

  struct gk_react react; // Object for reactions with charged species.
  struct gk_react react_neut; // Object for reactions with neutral species.

  struct gk_rad_drag rad; // Radiation object.

  struct gk_positivity positivity; // Positivity enforcing operator.

  // Pointer to full RHS (ES + [Apar + Apardot]).
  void (*rhs_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
    struct gkyl_array *rhs, struct gkyl_array **bflux_moms
  );
  // Pointer to RHS star function (ES + [Apar]).
  void (*rhs_em_complete_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
    struct gkyl_array *rhs, struct gkyl_array **bflux_moms
  );
  void (*bflux_update)(
    gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
    struct gkyl_array *rhs, struct gkyl_array **bflux_moms
  );
  double (*get_cfl)(
    gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
    struct gkyl_array *rhs, struct gkyl_array **bflux_moms
  );
  double (*rhs_implicit_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
    struct gkyl_array *rhs, struct gkyl_array **bflux_moms, double dt
  );
  void (*bc_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *species, double tm, struct gkyl_array *f
  );
  void (*release_func)(const gkyl_gyrokinetic_app *app, const struct gk_species *gks);
  void (*step_f_func)(struct gkyl_array *out, double dt, const struct gkyl_array *inp);
  void (*combine_func)(
    struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
    const struct gkyl_array *arr2, const struct gkyl_range *rng
  );
  void (*copy_func)(
    struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
  );
  void (*write_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame);
  void (*write_cfl_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame);
  void (*write_mom_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame);
  void (*calc_integrated_mom_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm);
  void (*write_integrated_mom_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks);
  void (*calc_L2norm_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm);
  void (*write_L2norm_func)(gkyl_gyrokinetic_app *app, struct gk_species *gks);
  void (*calc_integ_mom_dt_func)(
    gkyl_gyrokinetic_app *app, struct gk_species *gks, const struct gkyl_array *fin, double dt,
    struct gkyl_array **fdot_integ_mom
  );

  // Quantities used for FLR model:
  struct gkyl_array *m0_gyroavg; // Gyroaveraged particle density (times J).
  struct gkyl_array *m1_gyroavg; // Gyroaveraged particle flow (times J).
  bool use_flr; // Whether this species is gyroaveraged.
  struct gk_species_flr flr; // Objects of the FLR model of this species.

  double dt_omegaH; // Recorded at the end of the rhs evaluation.
  double dt_cfl_global_ho; // Global maximum Omega_CFL across all MPI processes.
  double *omega_cfl; // Maximum Omega_CFL in this MPI process.
  double *m0_max; // Maximum number density in this MPI process.
};

// Neutral species data.
struct gk_neut_species {
  struct gkyl_gyrokinetic_neut_species info; // Data for neutral species.

  bool is_fluid; // Whether this is a fluid species.
  enum gkyl_field_id field_id; // Type of Field equation (always GKYL_FIELD_NULL).
  enum gkyl_model_id model_id; // Type of Vlasov equation (always GKYL_MODEL_TRIAD).

  struct gkyl_basis basis; // Species basis.
  struct gkyl_basis *basis_on_dev; // Species basis on device (or host if use_gpu=false).

  struct gkyl_job_pool *job_pool; // Job pool.
  struct gkyl_rect_grid grid;
  struct gkyl_range local, local_ext; // Local, local-ext species ranges.
  struct gkyl_range global, global_ext; // Global, global-ext species ranges.

  struct gkyl_comm *comm; // Communicator object for this species.
  int nghost[GKYL_MAX_DIM]; // Number of ghost-cells in each direction

  struct gkyl_msgpack_map_elem *io_meta_basic; // Basic metadata for I/O (e.g. int diags).
  struct gkyl_msgpack_map_elem *io_meta_phase; // Metadata for I/O of phase grid quantities.
  struct gkyl_msgpack_map_elem *io_meta_conf; // Metadata for I/O of conf grid quantities.
  int io_meta_basic_len; // Number of elements in io_meta_basic.
  int io_meta_phase_len; // Number of elements in io_meta_phase.
  int io_meta_conf_len; // Number of elements in io_meta_conf.

  struct gkyl_array *f, *f1, *fnew; // Arrays for updates.
  struct gkyl_array *f_host; // Host array for initialization and I/O.

  struct gkyl_array *cflrate; // CFL rate in each cell.

  struct gk_species_moment *moms; // Compute diagnostic moments.
  struct gk_integ_moms integ_moms; // Integrated moments.
  struct gk_species_balance gksbal; // Neutral contributions to species and app balances.
  bool time_rate_diags; // Compute df/dt diagnostics when requested or needed by balances.
  struct gk_integ_moms fdot_integ_moms; // Integrated moments of df/dt.
  struct gkyl_array **fdot_mom_old, **fdot_mom_new; // Cell moments divided by dt at each endpoint.

  // Local skin/ghost ranges.
  struct gkyl_range local_lower_skin[GKYL_MAX_DIM];
  struct gkyl_range local_lower_ghost[GKYL_MAX_DIM];
  struct gkyl_range local_upper_skin[GKYL_MAX_DIM];
  struct gkyl_range local_upper_ghost[GKYL_MAX_DIM];
  // Global skin/ghost ranges.
  struct gkyl_range global_lower_skin[GKYL_MAX_DIM];
  struct gkyl_range global_lower_ghost[GKYL_MAX_DIM];
  struct gkyl_range global_upper_skin[GKYL_MAX_DIM];
  struct gkyl_range global_upper_ghost[GKYL_MAX_DIM];

  struct gk_proj proj_init; // Projector for initial conditions.

  struct gk_source src; // External source.

  struct gk_lte lte; // Object needed for the lte equilibrium.

  struct gk_scaling sca; // Recycle react scale.

  int num_periodic_dir; // Number of periodic directions.
  int periodic_dirs[GKYL_MAX_CDIM]; // List of periodic directions.
  bool bc_is_np[GKYL_MAX_CDIM]; // Whether BC is nonperiodic.

  bool enforce_positivity; // Enforces positivity of f or mass/energy density.

  double *omega_cfl; // CFL frequency.

  struct gk_bgk_collisions bgk; // BGK collisions object.

  struct gk_react react_neut; // Reaction object.

  // Boundary fluxes used for other solvers and diagnostics.
  struct gk_boundary_fluxes bflux;
  struct gk_stepped_moms step_moms; // Non-owning view of boundary-flux moments.

  union {
    // Kinetic neutrals ............................................ //
    struct {
      struct gkyl_rect_grid grid_vel; // Velocity space grid.
      struct gkyl_range local_vel, local_ext_vel; // Local, local-ext velocity-space ranges.

      struct gkyl_velocity_map *vel_map; // Velocity mapping objects.
      // Identity Vlasov velocity map, passed to the Vlasov moment/LTE updaters.
      struct gkyl_vlasov_velocity_map *vlasov_vel_map;
      // Identity Vlasov position map, required by the Vlasov flux updaters.
      struct gkyl_vlasov_position_map *vlasov_pos_map;

      struct gkyl_array *g_ij, *gij; // Metric tensor and its conjugate.
      struct gkyl_basis basis_vel; // Velocity-space basis.
      enum gkyl_hamil_id hamil_id; // Hamiltonian representation (velocity-space sparse for triads).
      struct gkyl_range hamil_range; // Range the Hamiltonian is defined on (velocity space).
      struct gkyl_array *hamil; // Hamiltonian H = v^2/2 on the velocity-space grid.
      struct gkyl_array *hamil_host; // Host side hamiltonian array for intial projection
      // Poisson tensor of the GK geometry triads at the configuration-space
      // Gauss-Legendre nodes: interior nodes (volume and velocity-surface updates)
      // and face nodes (configuration-surface updates).
      struct gkyl_array *conf_poisson_tensor; // [node][component] at the interior nodes.
      struct gkyl_array *conf_poisson_tensor_surf; // [dir][face][face node][component].
      struct gkyl_array *f_no_J; // Distribution function with the velocity Jacobian divided out.
      struct gk_species_moment m0; // Computes density.

      struct gkyl_array *bc_buffer; // Buffer for BCs (used by bc_basic)
      struct gkyl_array *bc_buffer_lo_fixed, *bc_buffer_up_fixed; // Buffers for ghost-buffer BCs.

      // Recycling wall boundaries.
      struct gk_recycle_wall bc_recycle_lo, bc_recycle_up;
      bool recyc_lo, recyc_up;

      // Boundary conditions on lower/upper edges in each direction.
      struct gkyl_gyrokinetic_bc lower_bc[GKYL_MAX_CDIM], upper_bc[GKYL_MAX_CDIM];
      // Pointers to updaters that apply BC.
      struct gkyl_bc_basic *bc_lo[GKYL_MAX_CDIM];
      struct gkyl_bc_basic *bc_up[GKYL_MAX_CDIM];

      struct gk_collisionless collisionless; // Collisionless terms.
    };

    // Fluid neutrals .............................................. //
    struct {
      int num_moments; // Number of fluid moments.
      struct gkyl_array *prim_var; // Primitive variables (udrift, pressure).
      struct gkyl_array *prim_var_host; // prim_var on the host for I/O.
    };
  };

  // Pointer to various functions selected at runtime.
  double (*rhs_func)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, const struct gkyl_array *fin,
    struct gkyl_array *rhs, struct gkyl_array **bflux_moms
  );
  double (*rhs_implicit_func)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, const struct gkyl_array *fin,
    struct gkyl_array *rhs, struct gkyl_array **bflux_moms, double dt
  );
  void (*bc_func)(
    gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gkyl_array *f
  );
  void (*apply_pos_shift_func)(gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns);
  void (*step_f_func)(struct gkyl_array *out, double dt, const struct gkyl_array *inp);
  void (*combine_func)(
    struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
    const struct gkyl_array *arr2, const struct gkyl_range *rng
  );
  void (*copy_func)(
    struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
  );
  void (*write_func)(gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame);
  void (*write_mom_func)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
  );
  void (*calc_integrated_mom_func)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm
  );
  void (*calc_integ_mom_dt_func)(
    gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, const struct gkyl_array *fin,
    double dt, struct gkyl_array **mom_dt
  );
  void (*write_integrated_mom_func)(gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns);
  void (*report_n_iter_corr_func)(
    gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, int sidx
  );
  void (*release_is_static_func)(
    const gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns
  );
  void (*release_func)(const gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns);
};

// Field data.
struct gk_field;

// Adiabatic species response.
struct gk_field_adiabatic {
  int num_species; // Number of adiabatic species.
  int species_idx[GKYL_MAX_SPECIES]; // Indices of the adiabatic species.
  struct gkyl_array *kJ; // K = sum_s (q_s^2 n_s0/T_s)*J over the adiabatic species.
  struct gkyl_array *rho_bg; // sum_s q_s n_s0 J, background charge density.
  // Methods selected for the dimensionality. They initialize the response once K is known,
  // compute out = phi - <phi> (no flux-surface average in 1x), and release the response.
  void (*init_func)(gkyl_gyrokinetic_app *app, struct gk_field *gkf);
  void (*dphi_func)(
    gkyl_gyrokinetic_app *app, const struct gk_field *gkf, const struct gkyl_array *phi,
    struct gkyl_array *out
  );
  void (*release_func)(const gkyl_gyrokinetic_app *app, struct gk_field *gkf);

  // Adiabatic electron objects (2x/3x): flux-surface average and field solver.
  struct gkyl_basis basis_x; // 1D basis in x.
  struct gkyl_range local_x, local_x_ext; // 1D ranges in x.
  struct gkyl_flux_surf_avg *fsa; // Flux-surface average and its extension.
  struct gkyl_fem_poisson_perp_adiabatic *solver; // Poisson solver with the adiabatic response.
  struct gkyl_array *phi_fsa; // Flux-surface average of phi (1D in x).
  struct gkyl_array *phi_buff; // Buffer for phi - <phi>.

  struct gkyl_array_integrate *calc_energy; // Computes int K (phi-<phi>)^2.
  double *energy_red; // Memory for the energy reduction.

  // Background-charge energy int rho_bg phi, for the energy balance of the app.
  struct gkyl_array *rho_bg_phi; // rho_bg*phi.
  struct gkyl_array_integrate *calc_bg_energy; // Computes int rho_bg phi.
};

struct gk_field {
  struct gk_field_ts_fem_perpproj *ts_fem_perpproj; // Optional boundary projection resources.
  struct gk_field_ts_fem_perpproj *ts_fem_perpproj_apar; // Same for A_parallel (EM only).
  void (*ts_fem_perpproj_func)(
    const gkyl_gyrokinetic_app *app, struct gk_field_ts_fem_perpproj *proj,
    struct gkyl_array *potential
  );
  struct gkyl_gyrokinetic_field info; // Data for field.

  enum gkyl_gkfield_id gkfield_id; // Field solver ID.
  enum gkyl_gyrokinetic_bc_type bc_par_phi; // Parallel BC to enforce on phi.

  bool update_field; // Are we updating the field?.
  bool calc_init_field; // Whether to compute the t=0 field.
  bool is_em; // Whether we solve the EM field equations.
  bool calc_init_apar; // Whether to initialize A_parallel with Ampere's law solve.

  // Arrays for local charge density, global charge density, and global smoothed (in z) charge density.
  struct gkyl_array *rho_c;
  struct gkyl_array
    *rho_c_global_dg; // Auxiliary array for global charge density but also used in smoothing.
  struct gkyl_array *rho_c_global_smooth;
  struct gkyl_array *phi_fem, *phi_smooth; // Arrays for updates.

  struct gkyl_array *phi_host; // host copy for use IO and initialization

  bool init_phi_pol; // Whether to use the initial user polarization phi.
  struct gkyl_array *phi_pol; // Initial polarization density potential.

  struct gkyl_range global_sub_range; // sub range of intersection of global range and local range
  // for solving subset of Poisson solves with parallelization in z

  // Organization of the different equation objects and the required data and solvers.
  struct gk_field_boltzmann *boltzmann; // Boltzmann field solver resources.
  // EM GK model.
  double mu0; // Magnetic permeability.
  struct gkyl_array *apar, *apar1, *aparnew; // Array for A_parallel and RK stages.
  struct gkyl_array *apar_curr; // A_parallel at current RK stage.
  struct gkyl_array *apar_smooth_aux; // Auxiliary array for smoothing A_parallel in z.
  struct gkyl_array *apar_host; // Host copy for use IO.
  struct gkyl_array *apardot; // Array for d(A_parallel)/dt (solved through Ohm's law).
  struct gkyl_array *apardot_host; // Host copy for use IO.
  struct gkyl_array *amperesol; // Array for Ampere's law solution.
  struct gkyl_array *amperesol_host; // Host copy for use IO.
  struct gkyl_array *apar_bg; // Solution of Ampere's law for the initial condition.
  struct gkyl_array *currentDens; // Current density.
  struct gkyl_array *currentDens_global; // Current density.
  struct gkyl_array *currentDensdot; // Time derivative of current density.
  struct gkyl_array *dApartdtSlvr_kSq; // Contains sum_s q_s^2/m_s n_s.
  struct gkyl_array
    *dApartdtSlvr_lhs_factor; // Contains kperp^2/mu_0 + sum_s q_s^2/m_s n_s for 1D Ohm solve.
  struct gkyl_array *dApartdtSlvr_rhs; // Contains sum_s q_s int dv vpar d/dt(F_s)*.
  gkyl_dg_bin_op_mem *div_mem; // Memory for div operation in 1x Ohm's law.
  struct gkyl_array
    *lapWeightAmpere; // Factor in front of the laplacian operator (1/mu0 or kperp^2/mu0 for 1D).
  struct gkyl_fem_parproj *fem_apar_parproj; // FEM smoother for Apar.
  struct gkyl_fem_parproj *fem_apar_parproj_sol; // FEM smoother for Apar in the SOL.
  struct gkyl_fem_poisson_perp *fem_apar_solver; // Solver for IC Apar.
  struct gkyl_fem_poisson_perp *fem_apardot_solver; // Solver for d(Apar)/dt.
  struct gkyl_poisson_bc ampere_bcs; // BCs for Apar and d(Apar)/dt.
  enum gkyl_fem_parproj_bc_type fem_parproj_ampere_bc; // Type of BC for projecting onto FEM basis.

  double es_energy_fac_1d;
  struct gkyl_array *es_energy_fac;
  double apar_energy_fac_1d;
  struct gkyl_array *apar_energy_fac;
  bool is_dirichletvar; // Whether user provided spatially varying phi BCs.
  struct gkyl_array *phi_bc; // Spatially varying BC.
  struct gkyl_array *epsilon; // Polarization weight including geometric factors.
  bool has_adiabatic_species; // Whether a species has an adiabatic response.
  struct gkyl_poisson_bc poisson_bcs; // Perpendicular Poisson BCs (2x/3x).
  struct gk_field_adiabatic gk_adiab; // Adiabatic species response.
  int num_rhoc_species; // Number of species whose charge density enters rho_c.
  int rhoc_species_idx[GKYL_MAX_SPECIES]; // Indices of the species whose charge enters rho_c.

  struct gkyl_poisson_bias_line_list
    fem_parproj_bias_line_list; // Biased lines constraining the solution.

  struct gkyl_fem_parproj
    *fem_parproj; // Projects DG function onto continuous  FEM basis:  weight*phi_{fem} = phi_{dg}
  struct gkyl_fem_parproj *fem_parproj_rho_sol, *fem_parproj_phi_sol; // FEM projection in the SOL.
  struct gkyl_fem_parproj *fem_parproj_rho_core,
    *fem_parproj_phi_core; // FEM projection in the core.

  struct gkyl_fem_poisson_perp
    *fem_poisson_perp; // Solves - nabla . (epsilon * nabla phi) - kSq * phi = rho.

  struct gkyl_array_integrate *calc_em_energy; // Operator computing EM energy.
  double *em_energy_red, *em_energy_red_global; // memory for use in GPU reduction of EM energy
  gkyl_dynvec integ_energy; // integrated energy components
  gkyl_dynvec
    integ_apar_energy; // integrated EM energy components (separate from electrostatic energy for debugging purposes)
  gkyl_dynvec integ_apardot_energy; // time derivative of integrated EM energy components
  bool is_first_energy_write_call; // flag for energy dynvec written first time

  // Energies/dt at the beginning (old) and end (new) of a time step, for the
  // energy rate diagnostic and the energy balance of the app.
  bool energy_balance; // Whether the app computes the energy balance.
  bool time_rate_diags; // Whether to compute d(energy)/dt (requested or needed by the balance).
  double *em_energy_red_old, *em_energy_red_new; // memory for use in GPU reduction of EM energy.
  double *bg_energy_red, *bg_energy_red_old,
    *bg_energy_red_new; // memory for use in GPU reduction of the background-charge energy.
  gkyl_dynvec integ_energy_dot; // d/dt of integrated energy components.
  bool is_first_energy_dot_write_call; // flag for d(energy)/dt dynvec written first time
  double *apar_energy_red_old,
    *apar_energy_red_new; // memory for use in GPU reduction of old Apar energy.
  gkyl_dynvec
    integ_apar_energy_dot; // d/dt of integrated EM energy components (separate from electrostatic energy for debugging purposes)
  bool is_first_apar_energy_dot_write_call; // flag for d(energy)/dt dynvec written first time

  void (*remove_em_zonal_func)(
    gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *phi
  ); // Function to remove zonal component.
  struct gkyl_array_average *fs_avg_op; // Updater for flux surface averaging.
  struct gkyl_array *fs_avg; // Array for storing flux-surface averaged quantities.
  struct gkyl_array
    *fs_avg_conf_one; // Array of ones in configuration space for flux-surface averaging.
  struct gkyl_range fs_avg_range; // Range for flux-surface average arrays.
  struct gkyl_basis fs_avg_basis; // Basis for flux-surface average arrays.
  struct gkyl_range fs_avg_range_ext; // Range for flux-surface average arrays.
  int *fs_avg_subdir; // Subscript for flux-surface average direction.

  // Pointer to function that stores the energies/dt at the beginning or end of a time step.
  void (*calc_energy_dt_func)(
    gkyl_gyrokinetic_app *app, const struct gk_field *field, double dt, bool is_old
  );
  void (*calc_apar_energy_dt_func)(
    gkyl_gyrokinetic_app *app, const struct gk_field *field, double dt, bool is_old
  );

  // Objects used in IWL simulations and TS BCs.
  struct gkyl_bc_twistshift *bc_ts_lo, *bc_ts_up; // Fills z-ghosts with TS BC.
  struct gkyl_bc_basic_gyrokinetic
    *gfss_bc_op_core_up; // Fills upper core  z-ghost with skin  boundary value.
  struct gkyl_bc_basic_gyrokinetic
    *gfss_bc_op_core_lo; // Fills lower core  z-ghost with skin  boundary value.
  struct gkyl_array *bc_buffer; // Buffer for bc_basic.

  // Pointer to functions that make phi continuous along z.
  void (*fem_projection_par_rho_func)(
    gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
    struct gkyl_array *arr_fem
  );
  void (*fem_projection_par_phi_func)(
    gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
    struct gkyl_array *arr_fem
  );
  void (*fem_projection_par_apar_func)(
    gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *arr_dg,
    struct gkyl_array *arr_fem
  );
  void (*twistshift_func)(
    struct gkyl_bc_twistshift *up, struct gkyl_array *fdo, struct gkyl_array *ftar
  );

  // Pointer to function for electromagnetic field solve.
  void (*accumulate_current)(
    struct gkyl_gyrokinetic_app *app, struct gk_field *field, const struct gkyl_array *fin[]
  );
  void (*accumulate_ohms_kSq)(
    struct gkyl_gyrokinetic_app *app, struct gk_field *field, const struct gkyl_array *fin[]
  );
  void (*accumulate_current_dot)(
    struct gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *rhs_in[]
  );
  void (*ampere_solve)(
    struct gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *out
  );
  void (*ohm_solve)(
    struct gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *out
  );
  void (*step_apar)(
    struct gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *out, double a,
    const struct gkyl_array *inp
  );
  void (*em_combine_func)(
    struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
    const struct gkyl_array *arr2, const struct gkyl_range *rng
  );
  void (*em_copy_func)(
    struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
  );
  // Pointer to function to calculate the potential.
  void (*rhs_phi_func)(
    struct gkyl_gyrokinetic_app *app, struct gk_field *field, double tcurr,
    const struct gkyl_array *fin[]
  );

  void (*em_rhs_func)(
    struct gkyl_gyrokinetic_app *app, struct gk_field *field, const struct gkyl_array *f_in[],
    struct gkyl_array *rhs_in[]
  );
  // Pointer to function that calculates the field energy.
  void (*calc_energy_func)(gkyl_gyrokinetic_app *app, const struct gk_field *field, double tm);
  // Pointer to function that accumulates the charge density.
  void (*accumulate_rhoc_func)(
    gkyl_gyrokinetic_app *app, struct gk_field *field, struct gk_species *gks
  );
  // Pointer to function that adds a background charge density (e.g. of an adiabatic species).
  void (*accumulate_rhoc_bg_func)(gkyl_gyrokinetic_app *app, struct gk_field *field);
  // Pointer to function that adds the adiabatic species energy, factor*(1/2) int K (phi-<phi>)^2.
  void (*energy_adiab_func)(
    gkyl_gyrokinetic_app *app, const struct gk_field *field, double factor, double *out
  );
  // Pointer to function that computes the background-charge energy, factor*int rho_bg phi.
  void (*energy_bg_func)(
    gkyl_gyrokinetic_app *app, const struct gk_field *field, double factor, double *out
  );
  // Pointer to function that frees memory.
  void (*release_func)(const struct gkyl_gyrokinetic_app *app, struct gk_field *field);
};

// Eirene data
struct gk_eirene {
  struct gkyl_gyrokinetic_eirene info; // data for coupling
  struct gk_species *coupling_species[GKYL_MAX_SPECIES]; // pointers to species to couple
  struct gk_source_bgk bgk_src[GKYL_MAX_SPECIES];
};

// Gyrokinetic object: used as opaque pointer in user code.
struct gkyl_gyrokinetic_app {
  struct gkyl_gyrokinetic_fdot_args fdot_args; // Solver-owned state pointer arrays.
  char name[128]; // Name of app.
  struct gkyl_job_pool *job_pool; // Job pool.

  int cdim; // Configuration space dimensions.
  int poly_order; // Polynomial order.
  struct gkyl_gyrokinetic_core_parallel_bcs core_parallel_bcs; // BCs in closed flux surface region.
  double tcurr; // Current time.
  double cfl; // CFL number.
  double cfl_omegaH; // CFL number used for omega_H.
  double bmag_ref; // Reference magnetic field.

  bool use_gpu; // Should we use GPU (if present).

  int num_periodic_dir; // Number of periodic directions.
  int periodic_dirs[3]; // List of periodic directions.

  struct gkyl_rect_grid grid; // Config-space grid.
  struct gkyl_range local, local_ext; // Local, local-ext conf-space ranges.
  struct gkyl_range global, global_ext; // Global, global-ext conf-space ranges.
  // To simplify BC application, store local skin and ghost ranges.
  struct gkyl_range local_lower_skin[GKYL_MAX_DIM];
  struct gkyl_range local_lower_ghost[GKYL_MAX_DIM];
  struct gkyl_range local_upper_skin[GKYL_MAX_DIM];
  struct gkyl_range local_upper_ghost[GKYL_MAX_DIM];
  // Global skin/ghost ranges, valid (i.e. volume>0) in ranks abutting boundaries.
  struct gkyl_range global_lower_skin[GKYL_MAX_DIM];
  struct gkyl_range global_lower_ghost[GKYL_MAX_DIM];
  struct gkyl_range global_upper_skin[GKYL_MAX_DIM];
  struct gkyl_range global_upper_ghost[GKYL_MAX_DIM];

  // Range extended in parallel direction (for TS BCs).
  struct gkyl_range global_par_ext, local_par_ext;
  // Core and SOL ranges for sims with a LCFS.
  struct gkyl_range global_core, global_ext_core, global_sol, global_ext_sol;
  struct gkyl_range global_par_ext_core; // Core range extended in parallel direction.
  struct gkyl_range global_lower_skin_par_core, global_lower_ghost_par_core;
  struct gkyl_range global_upper_skin_par_core, global_upper_ghost_par_core;
  struct gkyl_range global_lower_skin_par_sol, global_lower_ghost_par_sol;
  struct gkyl_range global_upper_skin_par_sol, global_upper_ghost_par_sol;
  struct gkyl_range local_core, local_ext_core, local_sol, local_ext_sol;
  struct gkyl_range local_par_ext_core; // Core range extended in parallel direction.
  struct gkyl_range local_lower_skin_par_core, local_lower_ghost_par_core;
  struct gkyl_range local_upper_skin_par_core, local_upper_ghost_par_core;
  struct gkyl_range local_lower_skin_par_sol, local_lower_ghost_par_sol;
  struct gkyl_range local_upper_skin_par_sol, local_upper_ghost_par_sol;

  struct gkyl_basis basis; // conf-space basis

  struct gkyl_rect_decomp *decomp; // Volume decomposition object.
  struct gkyl_comm *comm; // Volume communicator object for conf-space arrays.

  struct gkyl_rect_decomp *decomp_plane[GKYL_MAX_CDIM]; // Plane/slab decomposition object.
  struct gkyl_comm
    *comm_plane[GKYL_MAX_CDIM]; // Plane/slab communicator object for conf-space arrays.

  struct gkyl_rect_decomp *decomp_line[GKYL_MAX_CDIM]; // Global in dir, local in other directions.
  struct gkyl_comm *comm_line[GKYL_MAX_CDIM]; // Communicators for ranks along each direction.

  // pointer to basis on device
  // (points to host structs if not on GPU)
  struct gkyl_basis *basis_on_dev;

  struct gk_geometry *gk_geom;
  struct gk_geometry *gk_geom_ho; // Retained host geometry for input callbacks, or NULL.
  struct gkyl_dg_geom *dg_geom;
  struct gkyl_gk_dg_geom *gk_dg_geom;
  struct gkyl_array *jacobtot_inv_weak; // 1/(J.B) computed via weak mul and div.
  double omegaH_gf; // Geometry and field model dependent part of omega_H.
  bool omegaH_es_only; // Use the electrostatic omega_H bound even with EM fields.
  bool omegaH_em; // Whether omega_H includes the inductive (finite beta) term.
  struct gkyl_array *omegaH_GA; // Cell values of omegaH_gf^2 * kperp.w.kperp (0 in ghosts).
  struct gkyl_array *omegaH_A; // Cell values of kperp.w.kperp, w = J g^ij/mu0 (1 in ghosts).
  struct gkyl_array *omegaH_num, *omegaH_den; // Buffers for the EM omega_H^2 per cell.
  double *omegaH_red; // Reduction buffer for the EM omega_H^2.
  // Shift (for TS BC) as a function of x, and objects associated with it.
  struct gkyl_range delta_ts_x_rng;
  struct gkyl_basis delta_ts_x_basis;
  struct gkyl_rect_grid delta_ts_x_grid;
  struct gkyl_array *delta_ts_x_lo, *delta_ts_x_up; // Should live on the host.

  struct gkyl_position_map *position_map; // Position mapping object.

  struct gk_field *field; // pointer to field object
  // Pointer to function that computes the fields.
  void (*calc_field_func)(gkyl_gyrokinetic_app *app, double tcurr, const struct gkyl_array *fin[]);

  struct gk_eirene *eirene; // EIRENE coupling object.

  int num_species; // Number of charged species.
  struct gk_species *species; // Data for each charged species.

  int num_neut_species; // Number of neutral species.
  struct gk_neut_species *neut_species; // Data for each neutral species.
  bool has_kinetic_neut; // Whether any neutral species is kinetic (set with the geometry).

  // Enforce quasineutrality of sum_s delta f_s after enforcing positivity of charged species.
  bool post_positivity_quasineut;
  struct gkyl_array *ps_delta_m0_ions; // Number density of the total ion positivity shift.
  struct gkyl_array *ps_delta_m0_elcs; // Number density of the total elc positivity shift.
  void (*post_pos_quasineut_func)(gkyl_gyrokinetic_app *app, struct gkyl_array *fout[]);

  // pointer to function that takes a single-step of simulation
  struct gkyl_update_status (*update_func)(gkyl_gyrokinetic_app *app, double dt0);

  struct gkyl_gyrokinetic_stat stat; // Statistics.

  struct gkyl_msgpack_map_elem *io_meta_basic; // Basic metadata for I/O.
  int io_meta_basic_len; // Number of elements in io_meta_basic.
  struct gkyl_msgpack_map_elem *io_meta_dg; // Metadata for I/O of grid quantities.
  int io_meta_dg_len; // Number of elements in io_meta_grid.

  gkyl_dynvec dts; // Record time step over time.
  bool is_first_dt_write_call; // Flag for integrated moments dynvec written first time.

  struct gk_app_balance gkbal; // App level balance diagnostics.

  bool is_multib; // Is this a block in a multiblock sim?
};

/**
 * Merge application defaults and input metadata, recording the original input keys.
 * 
 * @param num_defaults Number of application defaults.
 * @param defaults Application metadata entries.
 * @param input Metadata supplied by the input file, before application defaults are merged.
 * @param num_metadata On return, number of entries in the owned result.
 * @return Owned metadata list. Free with gkyl_msgpack_map_elem_release.
 */
struct gkyl_msgpack_map_elem *gyrokinetic_app_input_metadata(
  int num_defaults, const struct gkyl_msgpack_map_elem *defaults,
  const struct gkyl_gyrokinetic_metadata_inp *input, int *num_metadata
);

/**
 * Construct geometry with an explicit internal multiblock status.
 * 
 * @param gk Input, with already-merged metadata for a multiblock child.
 * @param is_multib True only for a child created by the multiblock app.
 * @return App with initialized geometry.
 */
gkyl_gyrokinetic_app *gyrokinetic_app_new_geom(struct gkyl_gk *gk, bool is_multib);

/** gkyl_gyrokinetic_app private API */

static inline struct gkyl_gyrokinetic_bc *
gk_fetch_bc_with_dir_edge(
  struct gkyl_gyrokinetic_bc *bc_list, int num_bcs, int dir, enum gkyl_edge_loc edge
)
{
  // Given a list of gyrokinetic BCs `bc_list` of length `num_bcs`, return the
  // entry corresponding to the BC in the `dir` direction and the `edge` edge.
  // It omits GKYL_BC_GK_SKIP BCs.
  struct gkyl_gyrokinetic_bc *out = 0;
  for (int i = 0; i < num_bcs; ++i) {
    struct gkyl_gyrokinetic_bc *bc_curr = &bc_list[i];
    if (bc_curr->dir == dir && bc_curr->edge == edge && bc_curr->type != GKYL_BC_GK_SKIP) {
      out = bc_curr;
      break;
    }
  }
  return out;
}

/**
 * Allocate a new gyrokinetic app and initialize its conf-space grid and
 * geometry. This method needs to be complemented by
 * gkyl_gyrokinetic_app_new_solver below.
 *
 * @param gk Gyrokinetic input struct.
 * @return A gyrokinetic app object.
 */
gkyl_gyrokinetic_app *gkyl_gyrokinetic_app_new_geom(struct gkyl_gk *gk);

/**
 * Initialize the rest of the gyrokinetic app solver, after having called
 * the gkyl_gyrokinetic_app_new_geom method.
 *
 * @param gk Gyrokinetic input struct.
 * @param app Gyrokinetic app.
 */
void gkyl_gyrokinetic_app_new_solver(struct gkyl_gk *gk, gkyl_gyrokinetic_app *app);

/**
 * Deflate the shift used for twistshift BCs from 3D to 1D.
 *
 * @param app Gyrokinetic app object.
 * @param delta_ts Shift in 3D array.
 */
void gyrokinetic_deflate_delta_ts(struct gkyl_gyrokinetic_app *app, struct gkyl_array *delta_ts);

/**
 * Write the twistshift shift.
 *
 * @param app Gyrokinetic app object.
 */
void gyrokinetic_app_write_ts_shift(gkyl_gyrokinetic_app *app);

/**
 * Find species with given name.
 *
 * @param app Top-level app to look into
 * @param nm Name of species
 * @return Pointer to species with given name. NULL if not found.
 */
struct gk_species *gk_find_species(const gkyl_gyrokinetic_app *app, const char *nm);

/**
 * Return index of species in the order it appears in the input.
 *
 * @param app Top-level app to look into.
 * @param nm Name of species.
 * @return Index of species, -1 if not found.
 */
int gk_find_species_idx(const gkyl_gyrokinetic_app *app, const char *nm);

/**
 * Find neutral species with given name.
 *
 * @param app Top-level app to look into.
 * @param nm Name of neutral species.
 * @return Pointer to neutral species with given name. NULL if not found.
 */
struct gk_neut_species *gk_find_neut_species(const gkyl_gyrokinetic_app *app, const char *nm);

/**
 * Return index of neutral species in the order it appears in the input.
 *
 * @param app Top-level app to look into.
 * @param nm Name of neutral species.
 * @return Index of neutral species, -1 if not found.
 */
int gk_find_neut_species_idx(const gkyl_gyrokinetic_app *app, const char *nm);

/**
 * Initialize species by projecting initial conditions on basis
 * functions. Species index (sidx) is the same index used to specify
 * the species in the gkyl_gk object used to construct app.
 *
 * @param app App object.
 * @param sidx Index of species to initialize.
 * @param t0 Time for initial conditions.
 */
void gkyl_gyrokinetic_app_apply_ic_species(gkyl_gyrokinetic_app *app, int sidx, double t0);

/**
 * Initialize neutral species by projecting initial conditions on basis
 * functions. Neutral species index (sidx) is the same index used to specify
 * the neutral species in the gkyl_gk object used to construct app.
 *
 * @param app App object.
 * @param sidx Index of neutral species to initialize.
 * @param t0 Time for initial conditions.
 */
void gkyl_gyrokinetic_app_apply_ic_neut_species(gkyl_gyrokinetic_app *app, int sidx, double t0);

/**
 * Perform part of initialization that depends on the other species being
 * (partially) initialized.
 *
 * @param app App object.
 * @param sidx Index of species to initialize.
 * @param t0 Time for initial conditions.
 */
void gkyl_gyrokinetic_app_apply_ic_cross_species(gkyl_gyrokinetic_app *app, int sidx, double t0);

/**
 * Perform part of neutral species initialization that depends on the other species being
 * (partially) initialized.
 *
 * @param app App object.
 * @param sidx Index of neutral species to initialize.
 * @param t0 Time for initial conditions.
 */
void gkyl_gyrokinetic_app_apply_ic_cross_neut_species(
  gkyl_gyrokinetic_app *app, int sidx, double t0
);

/** gk_species_moment API */

/**
 * Initialize species moment object.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param sm Species moment object.
 * @param mom_type Moment selector.
 * @param weight_type NONE, CONF or VEL; fluid moments support NONE or CONF.
 * @param is_integrated Whether to compute the volume integrated moment.
 */
void gk_species_moment_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_moment *sm,
  enum gkyl_distribution_moments mom_type, enum gkyl_mom_weight_type weight_type, bool is_integrated
);

/**
 * Calculate an unweighted moment from a kinetic distribution or conservative fluid state.
 *
 * @param app Gyrokinetic application providing the current field.
 * @param sm Species moment object initialized with weight type NONE.
 * @param species_rng Phase-space range for kinetic species, configuration-space range for fluids.
 * @param conf_rng Configuration-space range.
 * @param fin Input distribution function or conservative fluid moment array.
 */
void gk_species_moment_calc(
  const struct gkyl_gyrokinetic_app *app, const struct gk_species_moment *sm,
  const struct gkyl_range species_rng, const struct gkyl_range conf_rng,
  const struct gkyl_array *fin
);

/**
 * Calculate a weighted moment from a kinetic distribution or conservative fluid state.
 *
 * @param app Gyrokinetic application providing the current field.
 * @param sm Species moment object initialized with CONF or VEL weights (CONF only for fluids).
 * @param species_rng Phase-space range for kinetic species, configuration-space range for fluids.
 * @param conf_rng Configuration-space range.
 * @param fin Input distribution function or conservative fluid moment array.
 * @param weight_range Weight storage range; must not be NULL.
 * @param weight Current weight array; must not be NULL.
 */
void gk_species_moment_calc_weighted(
  const struct gkyl_gyrokinetic_app *app, const struct gk_species_moment *sm,
  const struct gkyl_range species_rng, const struct gkyl_range conf_rng,
  const struct gkyl_array *fin, const struct gkyl_range *weight_range,
  const struct gkyl_array *weight
);

/**
 * Divide the moment by the configuration-space Jacobian for diagnostic
 * purposes. Not all components of the diagnostic moment are divided, depending
 * on the type.
 * 
 * @param app Gyrokinetic app object.
 * @param sm Species moment object.
 * @param Jmom_in Moment(s) to be divided by J.
 * @param mom_out Array in which to place the output.
 */
void gk_species_moment_diag_jacobgeo_div(
  const struct gkyl_gyrokinetic_app *app, struct gk_species_moment *sm, struct gkyl_array *Jmom_in,
  struct gkyl_array *mom_out
);

/**
 * Release species moment object.
 *
 * @param app gyrokinetic app object
 * @param sm Species moment object to release.
 */
void gk_species_moment_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_species_moment *sm
);

/**
 * Save neutral integrated moments divided by dt at an RK3 endpoint.
 *
 * @param app App object.
 * @param gkns Neutral species.
 * @param fin Input neutral state (kinetic distribution or fluid moments).
 * @param dt Step size.
 * @param fdot_integ_mom Output cell moments divided by dt, before spatial reduction.
 */
void gk_neut_species_calc_integ_mom_dt(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, const struct gkyl_array *fin, double dt,
  struct gkyl_array **fdot_integ_mom
);

/** gk_integ_moms API */

/**
 * Allocate zeroed cell-moment buffers for one time-step endpoint.
 *
 * @param app App object.
 * @param im Moment container defining the buffer shapes.
 * @return Owned array pointers; release with gk_integ_moms_release_dt.
 */
struct gkyl_array **gk_integ_moms_alloc_dt(
  const gkyl_gyrokinetic_app *app, const struct gk_integ_moms *im
);

/**
 * Clear both saved endpoints when no accepted step is available.
 *
 * @param im Rate moment container.
 * @param mom_old Old endpoint buffers.
 * @param mom_new New endpoint buffers.
 */
void gk_integ_moms_clear_dt(
  const struct gk_integ_moms *im, struct gkyl_array **mom_old, struct gkyl_array **mom_new
);

/**
 * Release endpoint buffers and their pointer array.
 *
 * @param im Rate moment container.
 * @param arrs Owned endpoint buffers.
 */
void gk_integ_moms_release_dt(const struct gk_integ_moms *im, struct gkyl_array **arrs);

/**
 * Save computed cell moments divided by the accepted step size.
 *
 * @param im Container with freshly computed moment arrays.
 * @param dt Positive step size.
 * @param arrs Output endpoint buffers.
 */
void gk_integ_moms_save_dt(const struct gk_integ_moms *im, double dt, struct gkyl_array **arrs);

/**
 * Subtract saved endpoints into the moment workspace, then reduce and append rates.
 *
 * @param app App object.
 * @param im Rate moment container.
 * @param mom_old Old moments divided by dt; preserved.
 * @param mom_new New moments divided by dt; preserved.
 * @param tm Diagnostic time.
 */
void gk_integ_moms_calc_rate(
  gkyl_gyrokinetic_app *app, struct gk_integ_moms *im, struct gkyl_array **mom_old,
  struct gkyl_array **mom_new, double tm
);

/**
 * Compute neutral cell-integrated moments.
 *
 * @param app App object.
 * @param gkns Neutral species.
 * @param im Moment container.
 * @param fin Distribution or fluid state.
 */
void gk_integ_moms_neut_calc(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, const struct gk_integ_moms *im,
  const struct gkyl_array *fin
);

/**
 * Compute, reduce and append neutral integrated moments.
 *
 * @param app App object.
 * @param gkns Neutral species.
 * @param im Moment container.
 * @param fin Distribution or fluid state.
 * @param tm Diagnostic time.
 */
void gk_integ_moms_neut_calc_append(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_integ_moms *im,
  const struct gkyl_array *fin, double tm
);

/**
 * Write neutral moments using moment names and native component metadata.
 *
 * @param app App object.
 * @param gkns Neutral species.
 * @param im Moment container; dynvecs are cleared after writing.
 * @param tag Prefix before integrated_, e.g. fdot_ or source_.
 * @param description Description including any per-time units.
 */
void gk_integ_moms_neut_write(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_integ_moms *im,
  const char *tag, const char *description
);

/**
 * Initialize ordinary and optional time-rate neutral moments.
 *
 * @param app App object.
 * @param gkns Dynamic neutral species.
 */
void gk_neut_species_init_integrated_mom(gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns);

/**
 * Release ordinary and optional time-rate neutral moments.
 *
 * @param app App object.
 * @param gkns Dynamic neutral species.
 */
void gk_neut_species_release_integrated_mom(
  const gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns
);

/**
 * Initialize a set of volume-integrated moments. Nothing is allocated if num=0.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param im Integrated moments object.
 * @param num Number of integrated moments.
 * @param types Type of each moment.
 */
void gk_integ_moms_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_integ_moms *im, int num,
  const enum gkyl_distribution_moments *types
);

/**
 * Initialize a set of volume-integrated moments of a neutral species. Nothing
 * is allocated if num=0. The moments are computed with the moment calculators
 * im->ops, and reduced with gk_integ_moms_reduce_append.
 *
 * @param app Gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param im Integrated moments object.
 * @param num Number of integrated moments.
 * @param types Type of each moment.
 */
void gk_integ_moms_neut_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_integ_moms *im, int num,
  const enum gkyl_distribution_moments *types
);

/**
 * Index of a moment type in a set of integrated moments, -1 if absent.
 *
 * @param im Integrated moments object.
 * @param type Moment type.
 * @return Index of the moment in im, or -1.
 */
int gk_integ_moms_find(const struct gk_integ_moms *im, enum gkyl_distribution_moments type);

/**
 * Compute the integrated moments of fin (not yet reduced) into the arrays of
 * the moment calculators, im->ops[m].marr.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param im Integrated moments object.
 * @param fin Distribution function (or phase-space source term).
 */
void gk_integ_moms_charged_calc(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, const struct gk_integ_moms *im,
  const struct gkyl_array *fin
);

/**
 * Sum arrays of integrated moments (one per moment, laid out like
 * im->ops[m].marr) over the whole domain, and append them to the diagnostic.
 *
 * @param app Gyrokinetic app object.
 * @param im Integrated moments object.
 * @param arrs Integrated moment arrays, one per moment.
 * @param tm Time of the diagnostic.
 */
void gk_integ_moms_reduce_append(
  gkyl_gyrokinetic_app *app, struct gk_integ_moms *im, struct gkyl_array *const *arrs, double tm
);

/**
 * Compute the integrated moments of fin, sum them over the whole domain, and
 * append them to the diagnostic.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param im Integrated moments object.
 * @param fin Distribution function (or phase-space source term).
 * @param tm Time of the diagnostic.
 */
void gk_integ_moms_charged_calc_append(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_integ_moms *im,
  const struct gkyl_array *fin, double tm
);

/**
 * Write the integrated moment diagnostics to
 * <name>-<species>_<tag>integrated_<moment>.gkyl, and clear them.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param im Integrated moments object.
 * @param tag Diagnostic tag in the file name (e.g. "" or "source_").
 * @param description Description of the diagnostic for the metadata.
 */
void gk_integ_moms_charged_write(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_integ_moms *im,
  const char *tag, const char *description
);

/**
 * Release a set of integrated moments.
 *
 * @param app Gyrokinetic app object.
 * @param im Integrated moments object.
 */
void gk_integ_moms_release(const struct gkyl_gyrokinetic_app *app, const struct gk_integ_moms *im);

/** gk_stepped_moms API */

/**
 * Add a moment slot with zero-initialized integral, stage and accepted-rate arrays.
 *
 * @param sm Stepped moments object.
 * @param use_gpu Whether to allocate the array on the GPU.
 * @param ncomp Number of components of the array.
 * @param size Number of cells of the array.
 * @param range Range the array is stepped on.
 * @return Index of the new array in sm->f, sm->f1, sm->fnew and sm->rate.
 */
int gk_stepped_moms_add(
  struct gk_stepped_moms *sm, bool use_gpu, long ncomp, long size, const struct gkyl_range *range
);

/**
 * Append references to an owner's stepped arrays to a non-owning view.
 *
 * @param view Non-owning stepped-moment view.
 * @param owner Stepped moments that own their arrays and ranges.
 * @return Index of the first appended array in the view.
 */
int gk_stepped_moms_append_refs(struct gk_stepped_moms *view, const struct gk_stepped_moms *owner);

/**
 * Clear every stepped array on its own range.
 *
 * @param sm Stepped moments object.
 * @param fout Output arrays.
 * @param value Value assigned to every component.
 */
void gk_stepped_moms_clear(const struct gk_stepped_moms *sm, struct gkyl_array **fout, double value);

/**
 * Forward Euler step of every stepped array: fout = fin + dt*fout.
 *
 * @param sm Stepped moments object.
 * @param fout Output (holds the rates on input).
 * @param dt Time step.
 * @param fin Input.
 */
void gk_stepped_moms_step_f(
  const struct gk_stepped_moms *sm, struct gkyl_array **fout, double dt, struct gkyl_array **fin
);

/**
 * Set every stepped array: fout = fac*fin.
 *
 * @param sm Stepped moments object.
 * @param fout Output.
 * @param fac Factor multiplying fin.
 * @param fin Input.
 */
void gk_stepped_moms_set(
  const struct gk_stepped_moms *sm, struct gkyl_array **fout, double fac, struct gkyl_array **fin
);

/**
 * Accumulate into every stepped array: fout += fac*fin.
 *
 * @param sm Stepped moments object.
 * @param fout Output.
 * @param fac Factor multiplying fin.
 * @param fin Input.
 */
void gk_stepped_moms_accumulate(
  const struct gk_stepped_moms *sm, struct gkyl_array **fout, double fac, struct gkyl_array **fin
);

/**
 * Combine every stepped array: fout = fac1*fin1 + fac2*fin2.
 *
 * @param sm Stepped moments object.
 * @param fout Output.
 * @param fac1 Factor multiplying fin1.
 * @param fin1 First input.
 * @param fac2 Factor multiplying fin2.
 * @param fin2 Second input.
 */
void gk_stepped_moms_combine(
  const struct gk_stepped_moms *sm, struct gkyl_array **fout, double fac1, struct gkyl_array **fin1,
  double fac2, struct gkyl_array **fin2
);

/**
 * Copy every stepped array: fout = fin.
 *
 * @param sm Stepped moments object.
 * @param fout Output.
 * @param fin Input.
 */
void gk_stepped_moms_copy(
  const struct gk_stepped_moms *sm, struct gkyl_array **fout, struct gkyl_array **fin
);

/**
 * Release the stepped arrays.
 *
 * @param sm Stepped moments object.
 */
void gk_stepped_moms_release(const struct gk_stepped_moms *sm);

/**
 * Release only the pointer lists of a non-owning stepped-moment view.
 *
 * @param view Non-owning stepped-moment view.
 */
void gk_stepped_moms_release_view(const struct gk_stepped_moms *view);

/**
 * Write the shared charged/neutral species balance format and clear its buffers.
 *
 * @param app App object.
 * @param name Species name.
 * @param num_meta Number of species metadata entries.
 * @param meta Species metadata.
 * @param gksbal Balance diagnostics.
 */
void gk_species_balance_write_diag(
  gkyl_gyrokinetic_app *app, const char *name, int num_meta,
  const struct gkyl_msgpack_map_elem *meta, struct gk_species_balance *gksbal
);

/**
 * Collect neutral balances and enable required boundary moments before bflux initialization.
 *
 * @param app App object.
 * @param gkns Neutral species.
 * @param bal Balance diagnostics.
 * @param bflux_type Boundary-flux operation type to update.
 * @param add_moms Additional boundary moments to request.
 */
void gk_neut_species_balance_pre_init(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_species_balance *bal,
  enum gkyl_species_bflux_type *bflux_type, struct gkyl_phase_diagnostics_inp *add_moms
);

/**
 * Compute balances from current integrated diagnostics and saved rates.
 *
 * @param app App object.
 * @param gkns Neutral species.
 * @param tm Diagnostic time.
 * @param dt Last step size, or zero at initialization.
 */
void gk_neut_species_balance_calc(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, double dt
);

/**
 * Write the neutral species balances and clear their diagnostic buffers.
 *
 * @param app App object.
 * @param gkns Neutral species.
 * @param gksbal Balance diagnostics.
 */
void gk_neut_species_balance_write(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_species_balance *gksbal
);

/** gk_species_balance API */

/**
 * Collect the balance diagnostics requested by the species and by the app, and
 * turn on the integrated boundary-flux diagnostics they are computed from.
 * Must be called before the boundary fluxes are initialized.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param gksbal Balance diagnostic object.
 * @param bflux_type Boundary flux type, activated by this function if needed.
 * @param add_bflux_moms_inp Additional bflux moments (integrated diagnostic moments appended).
 */
void gk_species_balance_pre_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_balance *gksbal,
  enum gkyl_species_bflux_type *bflux_type, struct gkyl_phase_diagnostics_inp *add_bflux_moms_inp
);

/**
 * Append to the integrated moments of a module the moment the balance needs if
 * they miss a balanced quantity, and record which moment (and component) has
 * each quantity. Must be called before the module creates its integrated
 * moments, after gk_species_balance_pre_init.
 *
 * @param gksbal Balance diagnostic object.
 * @param term Term of the balance the integrated moments are of.
 * @param num_moms Number of integrated moments (incremented if a moment is appended).
 * @param moms Integrated moments of the module (GKYL_F_MOMENT_COUNT at most).
 */
void gk_species_balance_add_integ_moms(
  struct gk_species_balance *gksbal, enum gk_species_balance_term term, int *num_moms,
  enum gkyl_distribution_moments *moms
);

/**
 * Append to the moments whose df/dt is computed those of f the balance needs,
 * if missing. Must be called after gk_species_balance_add_integ_moms for the
 * moments of f.
 *
 * @param gksbal Balance diagnostic object.
 * @param num_moms Number of df/dt moments (incremented for each moment appended).
 * @param moms df/dt moments (GKYL_F_MOMENT_COUNT at most).
 */
void gk_species_balance_add_fdot_moms(
  const struct gk_species_balance *gksbal, int *num_moms, enum gkyl_distribution_moments *moms
);

/**
 * Allocate the balance diagnostics.
 *
 * @param app Gyrokinetic app object.
 * @param gksbal Balance diagnostic object.
 */
void gk_species_balance_init(struct gkyl_gyrokinetic_app *app, struct gk_species_balance *gksbal);

/**
 * Compute each balance over the last time step and append it to its
 * diagnostic: [mom_err, mom_err_norm, mom_dot, src_mom, bflux_tot_mom]. Uses
 * the integrated diagnostics of the species at time tm, which must be
 * computed first.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param gksbal Balance diagnostic object.
 * @param tm Current time.
 * @param dt Last time step (<= 0 if no step has been taken, then rates are 0).
 */
void gk_species_balance_calc(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_balance *gksbal, double tm,
  double dt
);

/**
 * Write the balances of the species to <name>-<species>_balance_<balance>.gkyl.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param gksbal Balance diagnostic object.
 */
void gk_species_balance_write(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_balance *gksbal
);

/**
 * Release the balance diagnostics.
 *
 * @param app Gyrokinetic app object.
 * @param gksbal Balance diagnostic object.
 */
void gk_species_balance_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_species_balance *gksbal
);

/**
 * Initialize the balance diagnostics of the app (summed over species). Must be
 * called after the field is created (the energy balance has an apar_dot column if EM).
 *
 * @param app Gyrokinetic app object.
 * @param gkbal App balance diagnostic object.
 * @param diags Diagnostics requested for the app.
 */
void gk_app_balance_init(
  struct gkyl_gyrokinetic_app *app, struct gk_app_balance *gkbal,
  const struct gkyl_phase_diagnostics_inp *diags
);

/**
 * Sum the balances of the species, and add the field terms to the energy
 * balance. Must be called after the species balances are computed.
 *
 * @param app Gyrokinetic app object.
 * @param gkbal App balance diagnostic object.
 * @param tm Current time.
 * @param dt Last time step (<= 0 if no step has been taken).
 */
void gk_app_balance_calc(
  struct gkyl_gyrokinetic_app *app, struct gk_app_balance *gkbal, double tm, double dt
);

/**
 * Write the balances of the app to <name>-balance_<balance>.gkyl.
 *
 * @param app Gyrokinetic app object.
 * @param gkbal App balance diagnostic object.
 */
void gk_app_balance_write(struct gkyl_gyrokinetic_app *app, struct gk_app_balance *gkbal);

/**
 * Release the balance diagnostics of the app.
 *
 * @param gkbal App balance diagnostic object.
 */
void gk_app_balance_release(const struct gk_app_balance *gkbal);

/** gk_positivity API */

/**
 * Initialize species positivity operator.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param pos Positivity object.
 */
void gk_species_positivity_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_positivity *pos
);

/**
 * Determine how many species participate in the quasineutrality enforcement
 * after applying the positivity operator.
 *
 * @param app Gyrokinetic app object.
 */
int gk_species_positivity_num_species_in_quasineut(gkyl_gyrokinetic_app *app);

/**
 * Apply the positivity operator.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param pos Positivity object.
 * @param fbuffer Buffer array where delta f will be held.
 * @param fout State array to apply the positivity operation to.
 */
void gk_species_positivity_apply(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_positivity *pos,
  struct gkyl_array *fbuffer, struct gkyl_array *fout
);

/**
 * Write conf-space diagnostics of the positivity operator.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param pos Positivity object.
 * @param tm Current simulation time.
 * @param frame Current I/O frame.
 */
void gk_species_positivity_write_diags(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_positivity *pos, double tm, int frame
);

/**
 * Calculate integrated diagnostics of the positivity operator.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param pos Positivity object.
 * @param tm Current simulation time.
 */
void gk_species_positivity_calc_integrated_diags(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_positivity *pos, double tm
);

/**
 * Write integrated diagnostics of the positivity operator.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param pos Positivity object.
 */
void gk_species_positivity_write_integrated_diags(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_positivity *pos
);

/**
 * Release species positivity operator.
 *
 * @param app Gyrokinetic app object.
 * @param pos Positivity object.
 */
void gk_species_positivity_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_positivity *pos
);

/**
 * Reset the positivity operator.
 *
 * @param app gyrokinetic app object.
 * @param tm Time-stamp.
 * @param gks Species object to delete.
 * @param pos Positivity object.
 * @param pos_inp Positivity input parameters.
 */
void gk_species_positivity_reset(
  gkyl_gyrokinetic_app *app, double tm, struct gk_species *gks, struct gk_positivity *pos,
  struct gkyl_gyrokinetic_positivity pos_inp
);

/** gk_species_lte API */

/**
 * Initialize species lte object.
 *
 * @param app Gyrokinetic app object
 * @param gks Species object 
 * @param lte Species lte object
 * @param corr_inp Input struct with moment correction inputs
 */
void gk_species_lte_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_lte *lte,
  struct correct_all_moms_inp corr_inp
);

/**
 * Compute LTE distribution from input moments
 *
 * @param app Gyrokinetic app object
 * @param species Pointer to species
 * @param lte Pointer to lte object
 * @param moms_lte Input LTE moments
 */
void gk_species_lte_from_moms(
  gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_lte *lte,
  const struct gkyl_array *moms_lte
);

/**
 * Compute equivalent LTE distribution from input distribution function. 
 *
 * @param app Gyrokinetic app object
 * @param species Pointer to species
 * @param lte Pointer to lte
 * @param fin Input distribution function
 */
void gk_species_lte(
  gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_lte *lte,
  const struct gkyl_array *fin
);

/**
 * Write the LTE correction status. 
 *
 * @param app Gyrokinetic app object
 * @param gks Pointer to species
 */
void gk_species_lte_write_max_corr_status(gkyl_gyrokinetic_app *app, struct gk_species *gks);

/**
 * Release species lte object.
 *
 * @param app gyrokinetic app object
 * @param lte Species lte object to release
 */
void gk_species_lte_release(const struct gkyl_gyrokinetic_app *app, const struct gk_lte *lte);

/** gk_species_collisionless API */

/**
 * Initialize species collisionless object.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param gkcls Species collisionless object.
 */
void gk_species_collisionless_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls
);

/**
 * Compute the collisionless phase-space flux.
 *
 * @param app Gyrokinetic app object.
 * @param gks Pointer to species.
 * @param gkcls Species collisionless object.
 * @param fin Input distribution function.
 */
void gk_species_collisionless_flux(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
);

/**
 * Compute RHS contribution from collisionless terms.
 *
 * @param app Gyrokinetic app object.
 * @param gks Pointer to species.
 * @param gkcls Species collisionless object.
 * @param fin Input distribution function.
 * @param rhs collisionless contribution to df/dt.
 */
void gk_species_collisionless_rhs(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Compute RHS star (ES + Aparallel).
 *
 * @param app Gyrokinetic app object.
 * @param gks Pointer to species.
 * @param gkcls Species collisionless object.
 * @param fin Input distribution function.
 * @param rhs collisionless contribution to df/dt.
 */
void gk_species_collisionless_rhs_em_complete(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Whether the collisionless terms evolve the perturbation around a static background
 * (delta-f) rather than the full distribution.
 *
 * @param inp Input parameters of the collisionless terms.
 * @return True for the delta-f model.
 */
static inline bool
gk_collisionless_is_deltaf(const struct gkyl_gyrokinetic_collisionless *inp)
{
  return inp->deltaf != GKYL_GK_DELTAF_NONE;
}

/**
 * Subtract the static background distribution of a delta-f species from a (full)
 * distribution, turning it into a perturbation. It does nothing for other species.
 *
 * @param gkcls Species collisionless object.
 * @param fin Distribution function to subtract the background from.
 * @param phase_rng Phase-space range to operate in.
 */
void gk_species_collisionless_subtract_background(
  const struct gk_collisionless *gkcls, struct gkyl_array *fin, const struct gkyl_range *phase_rng
);

/**
 * Compute the number density (times Jacobian) of the full distribution of a species into
 * gks->m0.marr. It is that of the distribution evolved or, for delta-f species (which
 * evolve a perturbation), that of the static background plus, with the nonlinear terms,
 * that of the perturbation. It sets the omega_H time step limit.
 *
 * @param app Gyrokinetic app object.
 * @param gks Pointer to species.
 * @param gkcls Species collisionless object.
 * @param fin Distribution function evolved.
 */
void gk_species_collisionless_total_dens(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
);

/**
 * Compute the number density (times Jacobian) of the full distribution of a species, as
 * the FLR model of the species deposits it, into gks->m0_gyroavg. It weights the time
 * derivative of A_parallel in Ohm's law. For delta-f species (see
 * gk_species_collisionless_total_dens) only the density of the perturbation is
 * gyroaveraged.
 *
 * @param app Gyrokinetic app object.
 * @param gks Pointer to species.
 * @param gkcls Species collisionless object.
 * @param fin Distribution function evolved.
 */
void gk_species_collisionless_total_dens_gyroavg(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
);

/**
 * Write out diagnostics from the collisionless terms.
 *
 * @param app Gyrokinetic app object.
 * @param gks Pointer to species.
 * @param gkcls Species collisionless object.
 * @param tm Current simulation time.
 * @param frame Current I/O frame.
 */
void gk_species_collisionless_write_diags(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_collisionless *gkcls, double tm,
  int frame
);

/**
 * Release species collisionless object.
 *
 * @param app Gyrokinetic app object.
 * @param gkcls Species collisionless object.
 */
void gk_species_collisionless_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_collisionless *gkcls
);

/**
 * Reset the collisionless solver.
 *
 * @param app gyrokinetic app object.
 * @param tm Time-stamp.
 * @param gks Species object to delete.
 * @param gkcls Input parameters for collisionless solver.
 */
void gk_species_collisionless_reset(
  gkyl_gyrokinetic_app *app, double tm, struct gk_species *gks, struct gk_collisionless *gkcls,
  struct gkyl_gyrokinetic_collisionless gkcls_inp
);

/** gk_neut_species_collisionless API */

/**
 * Initialize species collisionless object.
 *
 * @param app Gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param gkcls Species collisionless object.
 */
void gk_neut_species_collisionless_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_collisionless *gkcls
);

/**
 * Compute the collisionless phase-space flux.
 *
 * @param app Gyrokinetic app object.
 * @param gkns Pointer to neutral species.
 * @param gkcls Species collisionless object.
 * @param fin Input distribution function.
 */
void gk_neut_species_collisionless_flux(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin
);

/**
 * Compute RHS contribution from collisionless terms.
 *
 * @param app Gyrokinetic app object.
 * @param gkns Pointer to neutral species.
 * @param gkcls Species collisionless object.
 * @param fin Input distribution function.
 * @param rhs collisionless contribution to df/dt.
 */
void gk_neut_species_collisionless_rhs(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_collisionless *gkcls,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Write out diagnostics from the collisionless terms.
 *
 * @param app Gyrokinetic app object.
 * @param gkns Pointer to neutral species.
 * @param gkcls Species collisionless object.
 * @param tm Current simulation time.
 * @param frame Current I/O frame.
 */
void gk_neut_species_collisionless_write_diags(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_collisionless *gkcls,
  double tm, int frame
);

/**
 * Release species collisionless object.
 *
 * @param app Gyrokinetic app object.
 * @param gkcls Species collisionless object.
 */
void gk_neut_species_collisionless_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_collisionless *gkcls
);

/** gk_species_radiation API */

/**
 * Initialize species radiation drag object.
 *
 * @param app gyrokinetic app object
 * @param gks Species object 
 * @param rad Species radiation drag object
 */
void gk_species_radiation_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_rad_drag *rad
);

/**
 * Compute necessary moments for radiation drag object
 *
 * @param app gyrokinetic app object
 * @param species Pointer to species
 * @param rad Species radiation drag object
 * @param fin Input distribution functions (size num_species)
 * @param fin_neut Input neutral distribution functions (size num_species)
 */
void gk_species_radiation_moms(
  gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_rad_drag *rad,
  const struct gkyl_array *fin[], const struct gkyl_array *fin_neut[]
);

/**
 * Compute RHS from radiation drag object.
 *
 * @param app gyrokinetic app object
 * @param species Pointer to species
 * @param rad Species radiation drag object
 * @param fin Input distribution function
 * @param rhs On output, the RHS from LBO
 */
void gk_species_radiation_rhs(
  gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_rad_drag *rad,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Write species radiation drag.
 *
 * @param app gyrokinetic app object
 * @param gks Pointer to species
 * @param tm Simulation time
 * @param frame Simulation output frame
 */
void gk_species_radiation_write_drag(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame
);

/**
 * Write species radiation emissivity.
 *
 * @param app gyrokinetic app object
 * @param gks Pointer to species
 * @param tm Simulation time
 * @param frame Simulation output frame
 */
void gk_species_radiation_write_emissivity(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame
);

/**
 * Calculate species radiation integrated moments.
 *
 * @param app gyrokinetic app object
 * @param gks Pointer to species
 * @param tm Simulation time
 */
void gk_species_radiation_calc_integrated_mom(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm
);

/**
 * Write species radiation integrated moments.
 *
 * @param app gyrokinetic app object
 * @param gks Pointer to species
 */
void gk_species_radiation_write_integrated_mom(gkyl_gyrokinetic_app *app, struct gk_species *gks);

/**
 * Release species radiation drag object.
 *
 * @param app gyrokinetic app object
 * @param rad Species radiation drag object to release
 */
void gk_species_radiation_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_rad_drag *rad
);

/** gk_species_lbo API */

/**
 * Initialize species LBO collisions object.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param lbo Species LBO object.
 */
void gk_species_lbo_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_lbo_collisions *lbo
);

/**
 * Initialize species LBO cross-collisions object.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param lbo Species LBO object.
 */
void gk_species_lbo_cross_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_lbo_collisions *lbo
);

/**
 * Compute necessary moments and boundary
 * corrections for LBO collisions.
 *
 * @param app gyrokinetic app object.
 * @param species Pointer to species.
 * @param lbo Pointer to LBO.
 * @param fin Input distribution function.
 */
void gk_species_lbo_moms(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_lbo_collisions *lbo,
  const struct gkyl_array *fin
);

/**
 * Compute necessary moments for cross-species LBO collisions.
 *
 * @param app gyrokinetic app object.
 * @param species Pointer to species.
 * @param lbo Pointer to LBO.
 * @param fin Input distribution function.
 */
void gk_species_lbo_cross_moms(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_lbo_collisions *lbo,
  const struct gkyl_array *fin
);

/**
 * Compute RHS from LBO collisions.
 *
 * @param app gyrokinetic app object.
 * @param species Pointer to species.
 * @param lbo Pointer to LBO.
 * @param fin Input distribution function.
 * @param rhs On output, the RHS from LBO.
 */
void gk_species_lbo_rhs(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_lbo_collisions *lbo,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Write moments from LBO object.
 *
 * @param app gyrokinetic app object.
 * @param gks Pointer to species.
 * @param tm Simulation time.
 * @param frame Simulation output frame.
 */
void gk_species_lbo_write_mom(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame
);

/**
 * Release species LBO object.
 *
 * @param app gyrokinetic app object.
 * @param lbo Species LBO object to release.
 */
void gk_species_lbo_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_lbo_collisions *lbo
);

/** gk_species_bgk API */

/**
 * Initialize species BGK collisions object.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param bgk Species BGK object.
 */
void gk_species_bgk_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_bgk_collisions *bgk
);

/**
 * Initialize species BGK cross-collisions object.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param bgk Species BGK object.
 */
void gk_species_bgk_cross_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_bgk_collisions *bgk
);

/**
 * Compute necessary moments and boundary
 * corrections for BGK collisions.
 *
 * @param app gyrokinetic app object.
 * @param gks Pointer to species.
 * @param bgk Pointer to BGK.
 * @param fin Input distribution function.
 */
void gk_species_bgk_moms(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_bgk_collisions *bgk,
  const struct gkyl_array *fin
);

void gk_species_bgk_moms_implicit(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_bgk_collisions *bgk,
  const struct gkyl_array *fin
);

/**
 * Compute necessary moments for cross-species BGK collisions.
 *
 * @param app gyrokinetic app object.
 * @param gks Pointer to species.
 * @param bgk Pointer to BGK.
 * @param fin Input distribution function.
 */
void gk_species_bgk_cross_moms(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_bgk_collisions *bgk,
  const struct gkyl_array *fin
);

void gk_species_bgk_cross_moms_implicit(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_bgk_collisions *bgk,
  const struct gkyl_array *fin
);

/**
 * Compute RHS from BGK collisions (explicit integrator).
 *
 * @param app gyrokinetic app object.
 * @param gks Pointer to species.
 * @param bgk Pointer to BGK.
 * @param fin Input distribution function.
 * @param rhs On output, the RHS from BGK.
 */
void gk_species_bgk_rhs(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_bgk_collisions *bgk,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Compute RHS from BGK collisions (implicit integrator).
 *
 * @param app gyrokinetic app object.
 * @param gks Pointer to species.
 * @param bgk Pointer to BGK.
 * @param fin Input distribution function.
 * @param dt Time step.
 * @param rhs On output, the RHS from BGK.
 */
void gk_species_bgk_rhs_implicit(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_bgk_collisions *bgk,
  const struct gkyl_array *fin, double dt, struct gkyl_array *rhs
);

/**
 * Write moments from BGK object.
 *
 * @param app gyrokinetic app object.
 * @param gks Pointer to species.
 * @param tm Simulation time.
 * @param frame Simulation output frame.
 */
void gk_species_bgk_write_mom(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame
);

/**
 * Release species BGK object.
 *
 * @param app gyrokinetic app object.
 * @param bgk Species BGK object to release.
 */
void gk_species_bgk_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_bgk_collisions *bgk
);

/** gk_species_react API */

/**
 * Initialize species reactions object.
 *
 * @param app gyrokinetic app object
 * @param gks Species object 
 * @param inp Input reaction struct for determining types of reactions
 * @param react Species reaction object
 * @param all_gk Boolean for if the reactions are between only GK species
 */
void gk_species_react_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gkyl_gyrokinetic_react inp,
  struct gk_react *react, bool all_gk
);

/**
 * Initialize species reactions "cross-collisions" object
 * for who is reacting with whom
 *
 * @param app gyrokinetic app object
 * @param gks Species object 
 * @param react Species react object
 */
void gk_species_react_cross_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_react *react
);

/**
 * Compute necessary rates and moments for reactions
 *
 * @param app gyrokinetic app object
 * @param species Pointer to species
 * @param react Pointer to react
 * @param f_self Input self distribution function
 * @param fin Input distribution functions (size: num_species)
 * @param fin_neut Input neutral distribution functions (size: num_neut_species)
 */
void gk_species_react_cross_moms(
  gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_react *react,
  const struct gkyl_array *fin[], const struct gkyl_array *fin_neut[]
);

/**
 * Compute RHS from reactions 
 * (e.g., ionization, charge exchange, recombination, or radiation)
 *
 * @param app gyrokinetic app object
 * @param gks Pointer to species
 * @param react Pointer to react
 * @param fin Input distribution function
 * @param rhs On output, the RHS from react (df/dt)
 */
void gk_species_react_rhs(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_react *react,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Write reaction rate.
 *
 * @param app gyrokinetic app object
 * @param gks Pointer to species
 * @param gkr Pointer to react object
 * @param ridx Index for reaction species
 * @param tm Simulation time
 * @param frame Simulation output frame
 */
void gk_species_react_write(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_react *gkr, int ridx, double tm,
  int frame
);

/**
 * Release species react object.
 *
 * @param app gyrokinetic app object
 * @param react Species react object to release
 */
void gk_species_react_release(const struct gkyl_gyrokinetic_app *app, const struct gk_react *react);

/** gk_species_boundary_fluxes API */

/**
 * Initialize species boundary flux object.
 *
 * @param app Gyrokinetic app object.
 * @param species Species object. 
 * @param bflux Species boundary flux object.
 * @param bflux_type Indicate whether to compute fluxes, flux moments or diagnostics.
 * @param add_moms_inp Additional moments to step in time if bflux_type=GK_SPECIES_BFLUX_CALC_FLUX_STEP_MOMS.
 */
void gk_species_bflux_init(
  struct gkyl_gyrokinetic_app *app, void *species, struct gk_boundary_fluxes *bflux,
  enum gkyl_species_bflux_type bflux_type, struct gkyl_phase_diagnostics_inp add_moms_inp
);

/**
 * Compute boundary flux, either for another solver or for diagnostics.
 * Note: stores the boundary flux in the ghost cells of rhs.
 * The ghost cells are overwritten by apply_bc.
 *
 * @param app Gyrokinetic app object.
 * @param bflux Species boundary flux object.
 * @param fin Input distribution function.
 * @param rhs On output, the boundary fluxes stored in the ghost cells of rhs.
 */
void gk_species_bflux_rhs(
  gkyl_gyrokinetic_app *app, struct gk_boundary_fluxes *bflux, const struct gkyl_array *fin,
  struct gkyl_array *rhs
);

/**
 * Like gk_species_bflux_rhs but actually calculates boundary fluxes, unlike
 * gk_species_bflux_rhs which may be empty.
 *
 * @param app Gyrokinetic app object.
 * @param bflux Species boundary flux object.
 * @param fin Input distribution function.
 * @param rhs On output, the boundary fluxes stored in the ghost cells of rhs.
 */
void gk_species_bflux_rhs_calc(
  gkyl_gyrokinetic_app *app, struct gk_boundary_fluxes *bflux, const struct gkyl_array *fin,
  struct gkyl_array *rhs
);

/**
 * Copy the boundary fluxes into a given range of a given phase-space array.
 *
 * @param bflux Species boundary flux object.
 * @param dir Direction of the boundary.
 * @param edge Edge of the boundary.
 * @param out Array to copy the boundary flux into.
 * @param out_rng Range to copy the boundary flux into.
 */
void gk_species_bflux_get_flux(
  struct gk_boundary_fluxes *bflux, int dir, enum gkyl_edge_loc edge, struct gkyl_array *out,
  const struct gkyl_range *out_rng
);

/**
 * Copy a boundary fluxe moment into a given range of a given conf-space array.
 *
 * @param bflux Species boundary flux object.
 * @param dir Direction of the boundary.
 * @param edge Edge of the boundary.
 * @param mom_type Name of the moment desired.
 * @param bflux_moms Array of moments of boundary fluxes through every boundary.
 * @param out Array to copy the boundary flux moment into.
 * @param out_rng Range to copy the boundary flux moment into.
 */
void gk_species_bflux_get_flux_mom(
  struct gk_boundary_fluxes *bflux, int dir, enum gkyl_edge_loc edge,
  enum gkyl_distribution_moments mom_type, struct gkyl_array **bflux_moms, struct gkyl_array *out,
  const struct gkyl_range *out_rng
);

/**
 * Compute moments of the boundary fluxes.
 *
 * @param app Gyrokinetic app object.
 * @param bflux Species boundary flux object.
 * @param rhs On output, the boundary fluxes stored in the ghost cells of rhs.
 * @param bflux_moms Array of moments of boundary fluxes through every boundary.
 */
void gk_species_bflux_calc_moms(
  gkyl_gyrokinetic_app *app, struct gk_boundary_fluxes *bflux, const struct gkyl_array *rhs,
  struct gkyl_array **bflux_moms
);

/**
 * Calculate the integrated moments of the diagnostic boundary fluxes.
 *
 * @param app Gyrokinetic app object
 * @param species Species object.
 * @param tm Current simulation time.
 */
void gk_species_bflux_calc_integrated_mom(
  gkyl_gyrokinetic_app *app, void *species, struct gk_boundary_fluxes *bflux, double tm
);

/**
 * Write the integrated moments of the diagnostic boundary fluxes.
 *
 * @param app Gyrokinetic app object.
 * @param species Species object.
 */
void gk_species_bflux_write_integrated_mom(
  gkyl_gyrokinetic_app *app, void *species, struct gk_boundary_fluxes *bflux
);

/**
 * Write the moments of the diagnostic boundary fluxes.
 *
 * @param app Gyrokinetic app object.
 * @param species Species object.
 * @param tm Current simulation time.
 * @param frame Current frame.
 */
void gk_species_bflux_write_mom(
  gkyl_gyrokinetic_app *app, void *species, struct gk_boundary_fluxes *bflux, double tm, int frame
);

/**
 * Release species boundary flux object.
 *
 * @param app Gyrokinetic app object.
 * @param species Species object.
 * @param bflux Species boundary flux object to release.
 */
void gk_species_bflux_release(
  const struct gkyl_gyrokinetic_app *app, const void *species,
  const struct gk_boundary_fluxes *bflux
);

/** gk_neut_species_boundary_fluxes API */

/**
 * Initialize species boundary flux object.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object. 
 * @param bflux Species boundary flux object.
 * @param bflux_type Indicate whether to compute fluxes, flux moments or diagnostics.
 * @param add_moms_inp Additional moments to step in time if bflux_type=gk_neut_species_BFLUX_CALC_FLUX_STEP_MOMS.
 */
void gk_neut_species_bflux_init(
  struct gkyl_gyrokinetic_app *app, void *species, struct gk_boundary_fluxes *bflux,
  enum gkyl_species_bflux_type bflux_type, struct gkyl_phase_diagnostics_inp add_moms_inp
);

/**
 * Compute boundary flux, either for another solver or for diagnostics.
 * Note: stores the boundary flux in the ghost cells of rhs.
 * The ghost cells are overwritten by apply_bc.
 *
 * @param app Gyrokinetic app object.
 * @param bflux Species boundary flux object.
 * @param fin Input distribution function.
 * @param rhs On output, the boundary fluxes stored in the ghost cells of rhs.
 */
void gk_neut_species_bflux_rhs(
  gkyl_gyrokinetic_app *app, struct gk_boundary_fluxes *bflux, const struct gkyl_array *fin,
  struct gkyl_array *rhs
);

/**
 * Like gk_neut_species_bflux_rhs but actually calculates boundary fluxes, unlike
 * gk_neut_species_bflux_rhs which may be empty.
 *
 * @param app Gyrokinetic app object.
 * @param bflux Species boundary flux object.
 * @param fin Input distribution function.
 * @param rhs On output, the boundary fluxes stored in the ghost cells of rhs.
 */
void gk_neut_species_bflux_rhs_calc(
  gkyl_gyrokinetic_app *app, struct gk_boundary_fluxes *bflux, const struct gkyl_array *fin,
  struct gkyl_array *rhs
);

/**
 * Copy the boundary fluxes into a given range of a given phase-space array.
 *
 * @param bflux Species boundary flux object.
 * @param dir Direction of the boundary.
 * @param edge Edge of the boundary.
 * @param out Array to copy the boundary flux into.
 * @param out_rng Range to copy the boundary flux into.
 */
void gk_neut_species_bflux_get_flux(
  struct gk_boundary_fluxes *bflux, int dir, enum gkyl_edge_loc edge, struct gkyl_array *out,
  const struct gkyl_range *out_rng
);

/**
 * Copy a boundary fluxe moment into a given range of a given conf-space array.
 *
 * @param bflux Species boundary flux object.
 * @param dir Direction of the boundary.
 * @param edge Edge of the boundary.
 * @param mom_name Name of the moment desired.
 * @param bflux_moms Array of moments of boundary fluxes through every boundary.
 * @param out Array to copy the boundary flux moment into.
 * @param out_rng Range to copy the boundary flux moment into.
 */
void gk_neut_species_bflux_get_flux_mom(
  struct gk_boundary_fluxes *bflux, int dir, enum gkyl_edge_loc edge,
  enum gkyl_distribution_moments mom_type, struct gkyl_array **bflux_moms, struct gkyl_array *out,
  const struct gkyl_range *out_rng
);

/**
 * Compute moments of the boundary fluxes.
 *
 * @param app Gyrokinetic app object.
 * @param bflux Species boundary flux object.
 * @param rhs On output, the boundary fluxes stored in the ghost cells of rhs.
 * @param bflux_out Array of moments of boundary fluxes through every boundary.
 */
void gk_neut_species_bflux_calc_moms(
  gkyl_gyrokinetic_app *app, struct gk_boundary_fluxes *bflux, const struct gkyl_array *rhs,
  struct gkyl_array **bflux_moms
);

/**
 * Calculate the integrated moments of the diagnostic boundary fluxes.
 *
 * @param app Gyrokinetic app object
 * @param species Species object.
 * @param tm Current simulation time.
 */
void gk_neut_species_bflux_calc_integrated_mom(
  gkyl_gyrokinetic_app *app, void *species, struct gk_boundary_fluxes *bflux, double tm
);

/**
 * Write the integrated moments of the diagnostic boundary fluxes.
 *
 * @param app Gyrokinetic app object.
 * @param species Species object.
 */
void gk_neut_species_bflux_write_integrated_mom(
  gkyl_gyrokinetic_app *app, void *species, struct gk_boundary_fluxes *bflux
);

/**
 * Write the moments of the diagnostic boundary fluxes.
 *
 * @param app Gyrokinetic app object.
 * @param species Species object.
 * @param tm Current simulation time.
 * @param frame Current frame.
 */
void gk_neut_species_bflux_write_mom(
  gkyl_gyrokinetic_app *app, void *species, struct gk_boundary_fluxes *bflux, double tm, int frame
);

/**
 * Release species boundary flux object.
 *
 * @param app Gyrokinetic app object.
 * @param species Species object.
 * @param bflux Species boundary flux object to release.
 */
void gk_neut_species_bflux_release(
  const struct gkyl_gyrokinetic_app *app, const void *species,
  const struct gk_boundary_fluxes *bflux
);

/** gk_species_projection API */

/**
 * Initialize species projection object.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param inp Input struct for projection (contains functions pointers for type of projection).
 * @param proj Species projection object.
 */
void gk_species_projection_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gkyl_gyrokinetic_projection inp,
  struct gk_proj *proj
);

/**
 * Compute species projection.
 *
 * @param app gyrokinetic app object.
 * @param species Species object.
 * @param proj Species projection object.
 * @param f Output distribution function from projection.
 * @param tm Time for use in projection.
 */
void gk_species_projection_calc(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_proj *proj, struct gkyl_array *f,
  double tm
);

/**
 * Release species projection object.
 *
 * @param app gyrokinetic app object.
 * @param proj Species projection object to release.
 */
void gk_species_projection_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_proj *proj
);

/**
 * Read a distribution function from a file (optionally rescaling by
 * 1/Jacobian and the velocity-space Jacobian, and translating/interpolating
 * to the target grid) into aout.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object (defines the target grid/basis/geometry).
 * @param inp Input struct describing the file(s) to import.
 * @param aout Output array to write the imported distribution into.
 */
void gk_species_kinetic_read_distf_from_file(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gkyl_gyrokinetic_ic_import inp,
  struct gkyl_array *aout
);

/** gk_species_source API */

/**
 * Initialize species source object.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param src Species source object.
 */
void gk_species_source_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_source *src
);

/**
 * Compute species applied source term.
 *
 * @param app Gyrokinetic app object.
 * @param species Species object.
 * @param src Species source object.
 * @param f_buffer Phase-space buffer used to project the source.
 * @param tm Time for use in source.
 */
void gk_species_source_calc(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_source *src,
  struct gkyl_array *f_buffer, double tm
);

/**
 * Adapt source to maintain input power and/or particle content constant.
 * 
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param src Species source object.
 * @param f_buffer Phase-space buffer used to accumulate the source.
 * @param bflux_moms Moments of boundary fluxes passed in through the gyrokinetic rhs routine.
 * @param tm Time for use in source.
 */
void gk_species_source_adapt(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_source *src,
  struct gkyl_array *f_buffer, struct gkyl_array **bflux_moms[], double tm
);

/**
 * Compute RHS contribution from source.
 *
 * @param app Gyrokinetic app object.
 * @param species Pointer to species.
 * @param src Pointer to source.
 * @param fin Input distribution function.
 * @param rhs Source contribution to df/dt.
 */
void gk_species_source_rhs(
  gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_source *src,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Write source diagnostics.
 *
 * @param app Gyrokinetic app object.
 * @param gks Pointer to species.
 * @param tm Time for source diagnostic.
 * @param frame Output frame.
 */
void gk_species_source_write(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame
);

/**
 * Write source moment diagnostics.
 *
 * @param app Gyrokinetic app object.
 * @param gks Pointer to species.
 * @param tm Time for source diagnostic.
 * @param frame Output frame.
 */
void gk_species_source_write_mom(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame
);

/**
 * Calc source integrated moment diagnostics.
 *
 * @param app Gyrokinetic app object.
 * @param gks Pointer to species.
 * @param tm Time for source diagnostic.
 */
void gk_species_source_calc_integrated_mom(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm
);

/**
 * Write source integrated moment diagnostics.
 *
 * @param app Gyrokinetic app object.
 * @param gks Pointer to species.
 */
void gk_species_source_write_integrated_mom(gkyl_gyrokinetic_app *app, struct gk_species *gks);

/**
 * Release species source object.
 *
 * @param app Gyrokinetic app object.
 * @param src Species source object to release.
 */
void gk_species_source_release(const struct gkyl_gyrokinetic_app *app, const struct gk_source *src);

/** gk_species_flr API */

/**
 * Create the objects of the FLR model of a species (chosen in the field input), i.e. its
 * gyroaveraged potential and density and the potential of its Hamiltonian. Call after the
 * density moment of the species is created.
 *
 * @param app Gyrokinetic app.
 * @param gks Species.
 */
void gk_species_flr_new(gkyl_gyrokinetic_app *app, struct gk_species *gks);

/**
 * Create the gyroaveraged particle flow (m1_gyroavg), A_parallel and its time derivative
 * (gyro_apar, gyro_apardot) of a kinetic species, and the A_parallel they are computed from
 * (apar_in). With electromagnetic fields the FLR model gyroaverages them in each mu cell;
 * otherwise A_parallel and its time derivative are those of the field.
 * Call after gk_species_flr_new and the M1 moment of the species, and before the collisionless
 * terms are initialized.
 *
 * @param app Gyrokinetic app.
 * @param gks Species.
 */
void gk_species_flr_em_new(gkyl_gyrokinetic_app *app, struct gk_species *gks);

/**
 * Gyroaverage the potential in each mu cell, and average it over mu weighting each mu cell with
 * its density fraction.
 *
 * @param app Gyrokinetic app.
 * @param gks Species.
 * @param flr FLR model of the species.
 * @param phi Potential.
 * @param phi_mu Gyroaveraged potential of each mu cell, one after the other (unchanged if the
 *   species has no FLR effects).
 * @param phi_avg Gyroaveraged potential averaged over mu (unchanged if the species has no FLR
 *   effects).
 */
void gk_species_flr_gyroaverage_phi(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *phi, struct gkyl_array *phi_mu, struct gkyl_array *phi_avg
);

/**
 * Gyroaverage A_parallel in each mu cell (nothing unless the field is electromagnetic).
 *
 * @param app Gyrokinetic app.
 * @param gks Species.
 * @param flr FLR model of the species.
 * @param apar A_parallel.
 * @param apar_mu Gyroaveraged A_parallel of each mu cell, one after the other.
 */
void gk_species_flr_gyroaverage_apar(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *apar, struct gkyl_array *apar_mu
);

/**
 * Gyroaverage the time derivative of A_parallel in each mu cell (nothing unless the field is
 * electromagnetic).
 *
 * @param app Gyrokinetic app.
 * @param gks Species.
 * @param flr FLR model of the species.
 * @param apardot Time derivative of A_parallel.
 * @param apardot_mu Gyroaveraged time derivative of A_parallel of each mu cell, one after the
 *   other.
 */
void gk_species_flr_gyroaverage_apardot(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *apardot, struct gkyl_array *apardot_mu
);

/**
 * Gyroaverage a moment (times J) of a distribution, adding up the mu cells.
 *
 * @param app Gyrokinetic app.
 * @param gks Species.
 * @param flr FLR model of the species.
 * @param mom Moment (M0, or M1 with electromagnetic fields) of the species, computed from fin
 *   beforehand.
 * @param fin Distribution function.
 * @param mom_gyroavg Gyroaveraged moment (unchanged if the species has no FLR effects).
 */
void gk_species_flr_gyroaverage_mom(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gk_species_moment *mom, const struct gkyl_array *fin, struct gkyl_array *mom_gyroavg
);

/**
 * Scale the distribution function of a species so its gyroaveraged density is a target, as far
 * as the gyroaverage and the field solve see it. Used to make the initial condition quasineutral.
 *
 * @param app Gyrokinetic app.
 * @param gks Species, whose f is scaled (with FLR effects f1 is used as a buffer and cleared).
 * @param flr FLR model of the species.
 * @param target Gyroaveraged density to reach.
 */
void gk_species_flr_correct_density(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *target
);

/**
 * Adapt the FLR model of a species to the evolution of a perturbation around a static
 * background (delta-f): the background is not deposited, so no density offset of the
 * initial condition is removed, and averages over mu are weighted with the background.
 *
 * @param app Gyrokinetic app.
 * @param gks Species.
 * @param flr FLR model of the species.
 * @param f0 Static background distribution (times the Jacobians).
 */
void gk_species_flr_use_background(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *f0
);

/**
 * Release the objects of the FLR model of a species.
 *
 * @param app Gyrokinetic app.
 * @param gks Species.
 */
void gk_species_flr_release(const gkyl_gyrokinetic_app *app, const struct gk_species *gks);

/** gk_species_damping API */

/**
 * Initialize species damping object.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param damp Species damping object.
 */
void gk_species_damping_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_damping *damp
);

/**
 * Compute species applied source term.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param damp Species damping object.
 * @param phi Current electrostatic potential.
 * @param fin Current distribution function.
 * @param f_buffer Phase-space buffer.
 * @param rhs df/dt damping term gets added to.
 * @param cflrate CFL frequency in phase space.
 */
void gk_species_damping_advance(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_damping *damp,
  const struct gkyl_array *phi, const struct gkyl_array *fin, struct gkyl_array *f_buffer,
  struct gkyl_array *rhs, struct gkyl_array *cflrate
);

/**
 * Write damping diagnostics.
 *
 * @param app gyrokinetic app object.
 * @param gks Pointer to species.
 * @param tm Time for damping diagnostic.
 * @param frame Output frame.
 */
void gk_species_damping_write(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame
);

/**
 * Release species damping object.
 *
 * @param app gyrokinetic app object.
 * @param damp Species damping object to release.
 */
void gk_species_damping_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_damping *damp
);

/** gk_species_fdot_multiplier API */

/**
 * Initialize species df/dt multiplier object.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param fdmul Species df/dt multiplier object.
 */
void gk_species_fdot_multiplier_init(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_fdot_multiplier *fdot_mult
);

/**
 * Multiply the CFL rate.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param fdmul Species df/dt multiplier object.
 * @param phi Current electrostatic potential.
 * @param f Current distribution function.
 * @param out CFL rate to multiply.
 */
void gk_species_fdot_multiplier_advance_times_cfl(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_fdot_multiplier *fdot_mult,
  const struct gkyl_array *phi, const struct gkyl_array *f, struct gkyl_array *out
);

/**
 * Multiply df/dt.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param fdmul Species df/dt multiplier object.
 * @param phi Current electrostatic potential.
 * @param f Current distribution function.
 * @param out df/dt to multiply.
 */
void gk_species_fdot_multiplier_advance_times_rate(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_fdot_multiplier *fdot_mult,
  const struct gkyl_array *phi, const struct gkyl_array *f, struct gkyl_array *out
);

/**
 * Get the constant time dilation scale factor, if applicable.
 *
 * @param app gyrokinetic app object.
 * @param fdot_mult Species df/dt multiplier object.
 * @return The constant time dilation scale factor, or 1.0 if not applicable.
 */
double gk_fdot_multiplier_get_time_dilation_scale_const(
  gkyl_gyrokinetic_app *app, const struct gk_fdot_multiplier *fdot_mult
);

/**
 * Write damping diagnostics.
 *
 * @param app gyrokinetic app object.
 * @param gks Pointer to species.
 * @param tm Time for damping diagnostic.
 * @param frame Output frame.
 */
void gk_species_fdot_multiplier_write(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_fdot_multiplier *fdot_mult,
  double tm, int frame
);

/**
 * Release species damping object.
 *
 * @param app gyrokinetic app object.
 * @param fdmul Species df/dt multiplier object.
 */
void gk_species_fdot_multiplier_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_fdot_multiplier *fdot_mult
);

/**
 * Reset the df/dt multiplier operator.
 *
 * @param app gyrokinetic app object.
 * @param tm Current simulation time.
 * @param gks Pointer to species.
 * @param fdmul Species df/dt multiplier object.
 * @param fdot_mult_inp New input struct for the fdot_multiplier.
 */
void gk_species_fdot_multiplier_reset(
  gkyl_gyrokinetic_app *app, double tm, struct gk_species *gks,
  struct gk_fdot_multiplier *fdot_mult, struct gkyl_gyrokinetic_fdot_multiplier fdot_mult_inp
);

/** gk_anomalous_diff API */

/**
 * Initialize species anomalous diffusion object.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param gkad Species anomalous diffusion object.
 */
void gk_species_anomalous_diff_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_anomalous_diff *gkad
);

/**
 * Compute RHS contribution from anomalous diffusion.
 *
 * @param app Gyrokinetic app object.
 * @param species Pointer to species.
 * @param gkad Species anomalous diffusion object.
 * @param fin Input distribution function.
 * @param rhs Anomalous diffusion contribution to df/dt.
 */
void gk_species_anomalous_diff_rhs(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_anomalous_diff *gkad,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Write out diagnostics from the anomalous diffusion term.
 *
 * @param app Gyrokinetic app object.
 * @param species Pointer to species.
 * @param gkad Species anomalous diffusion object.
 * @param tm Current simulation time.
 * @param frame Current I/O frame.
 */
void gk_species_anomalous_diff_write_diags(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_anomalous_diff *gkad, double tm,
  int frame
);

/**
 * Release species anomalous diffusion object.
 *
 * @param app Gyrokinetic app object.
 * @param gkad Species anomalous diffusion object.
 */
void gk_species_anomalous_diff_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_anomalous_diff *gkad
);

/** gk_source_bgk API */

/**
 * Initialize species source_bgk object.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param src Species source_bgk object.
 */
void gk_species_source_bgk_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_source_bgk *src
);

/**
 * Compute RHS contribution from source_bgk source.
 *
 * @param app Gyrokinetic app object.
 * @param species Pointer to species.
 * @param src Pointer to source.
 * @param fin Input distribution function.
 * @param rhs source_bgk contribution to df/dt.
 * @param step_moms_out Stepped moments of the species, where the integrated moments
 *   of the source term are put (if computed).
 */
void gk_species_source_bgk_rhs(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gk_source_bgk *src,
  const struct gkyl_array *fin, struct gkyl_array *rhs, struct gkyl_array **step_moms_out
);

/**
 * Write out diagnostics from the source_bgk source.
 *
 * @param app Gyrokinetic app object.
 * @param gks Pointer to species.
 * @param src Pointer to source.
 * @param tm Current simulation time.
 * @param frame Current I/O frame.
 */
void gk_species_source_bgk_write_diags(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_source_bgk *src, double tm, int frame
);

/**
 * Calculate integrated diagnostics of the BGK source operator.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param src BGK source object.
 * @param tm Current simulation time.
 */
void gk_species_source_bgk_calc_integrated_diags(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_source_bgk *src, double tm
);

/**
 * Write integrated diagnostics of the BGK source operator.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param src BGK source object.
 */
void gk_species_source_bgk_write_integrated_diags(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_source_bgk *src
);

/**
 * Release species source_bgk object.
 *
 * @param app Gyrokinetic app object.
 * @param src Species source_bgk object to release.
 */
void gk_species_source_bgk_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_source_bgk *src
);

/** gk_species API */

/**
 * Initialize species.
 *
 * @param gk Input gk data.
 * @param app gyrokinetic app object.
 * @param gks On output, initialized species object.
 */
void gk_species_init(struct gkyl_gk *gk, struct gkyl_gyrokinetic_app *app, struct gk_species *gks);

/**
 * Read a fluid or kinetic state on the species grid, without import transformations.
 * @param app Gyrokinetic app.
 * @param gks Species whose f/f_host arrays receive the state.
 * @param fname State file to validate and read.
 * @return I/O status; device state is copied only after a successful read.
 */
enum gkyl_array_rio_status gk_species_read(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, const char *fname
);

/**
 * Compute species initial conditions.
 *
 * @param app gyrokinetic app object.
 * @param species Species object.
 * @param t0 Time for use in ICs.
 */
void gk_species_apply_ic(gkyl_gyrokinetic_app *app, struct gk_species *species, double t0);

/**
 * Compute the part of the species initial conditions that depends on other
 * species.
 *
 * @param app gyrokinetic app object.
 * @param species Species object.
 * @param t0 Time for use in ICs.
 */
void gk_species_apply_ic_cross(gkyl_gyrokinetic_app *app, struct gk_species *species, double t0);

/**
 * Compute RHS from species distribution function. 
 * In EM simulation, this does not include contribution from Apardot and vpar surface flux.
 *
 * @param app gyrokinetic app object.
 * @param species Pointer to species.
 * @param fin Input distribution function.
 * @param rhs On output, the RHS from the species object.
 * @param bflux_moms Output boundary flux moments.
 */
void gk_species_rhs(
  gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms
);

/**
 * Complete the EM RHS by adding the contribution from Apardot and vpar surface flux.
 * 
 * @param app gyrokinetic app object.
 * @param species Pointer to species.
 * @param fin Input distribution function.
 * @param rhs On output, the RHS from the species object.
 * @param bflux_moms Output boundary flux moments.
 */
void gk_species_rhs_em_complete(
  gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms
);

/**
 * Update the boundary flux moments from species distribution function
 *
 * @param app gyrokinetic app object.
 * @param species Pointer to species.
 * @param fin Input distribution function.
 * @param rhs On output, the RHS from the species object.
 * @param bflux_moms Output boundary flux moments (for diagnostics, stepped in time).
 */
void gk_species_update_bflux(
  gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms
);

/**
 * Reduce and return the CFL condition from species distribution function
 *
 * @param app gyrokinetic app object.
 * @param species Pointer to species.
 * @param fin Input distribution function.
 * @param rhs On output, the RHS from the species object.
 * @param bflux_moms Output boundary flux moments (for diagnostics, stepped in time).
 * @return Maximum stable time-step.
 */
double gk_species_get_cfl(
  gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms
);

/**
 * Compute the *implicit* RHS from species distribution function
 *
 * @param app gyrokinetic app object.
 * @param species Pointer to species.
 * @param fin Input distribution function.
 * @param rhs On output, the RHS from the species object.
 * @param bflux_moms Output boundary flux moments.
 * @param dt timestep size (used in the implcit coef.).
 * @return Maximum stable time-step.
 */
double gk_species_rhs_implicit(
  gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms, double dt
);

/**
 * Scale and accumulate for forward euler method. out = dt*out + inp
 *
 * @param species Pointer to species.
 * @param out Output array.
 * @param dt Timestep.
 * @param inp Input array.
 */
void gk_species_step_f(
  struct gk_species *species, struct gkyl_array *out, double dt, const struct gkyl_array *inp
);

/**
 * Combine for rk3 method.
 *
 * @param species Pointer to species.
 * @param out Output array.
 * @param c1 Scaling factor.
 * @param arr1 Input array.
 * @param c2 Scaling factor.
 * @param arr2 Input array.
 * @param rng Range.
 */
void gk_species_combine(
  struct gk_species *species, struct gkyl_array *out, double c1, const struct gkyl_array *arr1,
  double c2, const struct gkyl_array *arr2, const struct gkyl_range *rng
);

/**
 * Copy for rk3 method.
 *
 * @param species Pointer to species.
 * @param out Output array.
 * @param inp Input array.
 * @param range Range.
 */
void gk_species_copy_range(
  struct gk_species *species, struct gkyl_array *out, const struct gkyl_array *inp,
  const struct gkyl_range *range
);

/**
 * Apply the positivity shift (to enforce f>=0) to a charged species.
 *
 * @param app Gyrokinetic app object.
 * @param gks Gyrokinetic species object.
 */
void gk_species_apply_pos_shift(gkyl_gyrokinetic_app *app, struct gk_species *gks);

/**
 * Apply BCs to dynamic species distribution function.
 *
 * @param app gyrokinetic app object.
 * @param species Pointer to species.
 * @param tm Time at which to apply the BCs.
 * @param f Field to apply BCs.
 */
void gk_species_apply_bc(
  gkyl_gyrokinetic_app *app, struct gk_species *species, double tm, struct gkyl_array *f
);

/**
 * Fill stat object in app with collision timers.
 *
 * @param app App object to update stat timers.
 */
void gk_species_coll_tm(gkyl_gyrokinetic_app *app);

/**
 * Fill stat object in app with total number of iterations
 * used to correct moments in LTE projection object.
 * Also fills stat object with number of times correction object called. 
 *
 * @param app App object to update stat timers.
 * @param gks Species object.
 * @param sidx Index of current species.
 */
void gk_species_n_iter_corr(gkyl_gyrokinetic_app *app, const struct gk_species *gks, int sidx);

/**
 * Species write function.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param tm simulation time.
 * @param frame simulation frame.
 */
void gk_species_write(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame);

/**
 * Species moment write function.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param tm simulation time.
 * @param frame simulation frame.
 */
void gk_species_write_mom(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame);

/**
 * Species calc integrated moment function.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param tm simulation time.
 */
void gk_species_calc_integrated_mom(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm);

/**
 * Species write integrated moment function.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 */
void gk_species_write_integrated_mom(gkyl_gyrokinetic_app *app, struct gk_species *gks);

/**
 * Species calc L2norm function.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param tm simulation time.
 */
void gk_species_calc_L2norm(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm);

/**
 * Species write L2norm function.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 */
void gk_species_write_L2norm(gkyl_gyrokinetic_app *app, struct gk_species *gks);

/**
 * Calculate the integrated moments divided by dt, for the df/dt diagnostics.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param fin Distribution or fluid state.
 * @param dt Time step.
 * @param fdot_integ_mom Integrated moments divided by dt (not yet reduced over comm).
 */
void gk_species_calc_integ_mom_dt(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, const struct gkyl_array *fin, double dt,
  struct gkyl_array **fdot_integ_mom
);

/**
 * Delete resources used in species.
 *
 * @param app gyrokinetic app object.
 * @param species Species object to delete.
 */
void gk_species_release(const gkyl_gyrokinetic_app *app, const struct gk_species *gks);

/**
 * Initialize a wall potential owned by a species sheath BC.
 *
 * @param app Gyrokinetic app object.
 * @param bc Species sheath BC input.
 * @param wall Wall-potential object.
 */
void gk_species_phi_wall_init(
  gkyl_gyrokinetic_app *app, const struct gkyl_gyrokinetic_bc *bc,
  struct gk_species_wall_potential *wall
);

/**
 * Evaluate a species sheath wall-potential profile at the requested time.
 *
 * @param app Gyrokinetic app object.
 * @param wall Wall-potential object.
 * @param tm Time at which to evaluate the profiles.
 */
void gk_species_phi_wall_advance(
  gkyl_gyrokinetic_app *app, struct gk_species_wall_potential *wall, double tm
);

/**
 * Release a species sheath wall-potential resource.
 *
 * @param app Gyrokinetic app object.
 * @param wall Wall-potential object.
 */
void gk_species_phi_wall_release(
  const gkyl_gyrokinetic_app *app, const struct gk_species_wall_potential *wall
);

/** gk_neut_species_moment API */

/**
 * Initialize neutral species moment object.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param sm Neutral species moment object.
 * @param nm Name string indicating moment type.
 * @param is_integrated Whether to compute the volume integrated moment.
 */
void gk_neut_species_moment_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_species_moment *sm,
  enum gkyl_distribution_moments mom_type, bool is_integrated
);

/**
 * Calculate neutral species moment, given input neutral distribution function fin.
 * 
 * @param app Gyrokinetic application.
 * @param sm Neutral species moment object.
 * @param phase_rng Phase-space range.
 * @param conf_rng Config-space range.
 * @param fin Input neutral distribution function array.
 */
void gk_neut_species_moment_calc(
  const struct gkyl_gyrokinetic_app *app, const struct gk_species_moment *sm,
  const struct gkyl_range phase_rng, const struct gkyl_range conf_rng, const struct gkyl_array *fin
);

/**
 * Divide the moment by the configuration-space Jacobian for diagnostic
 * purposes. Not all components of the diagnostic moment are divided, depending
 * on the type.
 * 
 * @param app Gyrokinetic app object.
 * @param sm Species moment object.
 * @param Jmom_in Moment(s) to be divided by J.
 * @param mom_out Array in which to place the output.
 */
void gk_neut_species_moment_diag_jacobgeo_div(
  const struct gkyl_gyrokinetic_app *app, struct gk_species_moment *sm, struct gkyl_array *Jmom_in,
  struct gkyl_array *mom_out
);

/**
 * Release neutral species moment object.
 *
 * @param app gyrokinetic app object.
 * @param sm Neutral species moment object to release.
 */
void gk_neut_species_moment_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_species_moment *sm
);

/** gk_neut_species_lte API */

/**
 * Initialize species lte object.
 *
 * @param app Gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param lte Neutral species lte object.
 * @param corr_inp Input struct with moment correction inputs.
 */
void gk_neut_species_lte_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_lte *lte,
  struct correct_all_moms_inp corr_inp
);

/**
 * Compute LTE distribution from input moments.
 *
 * @param app Gyrokinetic app object.
 * @param gkns Pointer to neutral species.
 * @param lte Pointer to lte object.
 * @param moms_lte Input LTE moments.
 */
void gk_neut_species_lte_from_moms(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_lte *lte,
  const struct gkyl_array *moms_lte
);

/**
 * Compute equivalent LTE distribution from input distribution function. 
 *
 * @param app Gyrokinetic app object.
 * @param gkns Pointer to neutral species.
 * @param lte Pointer to lte.
 * @param fin Input distribution function.
 */
void gk_neut_species_lte(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_lte *lte,
  const struct gkyl_array *fin
);

/**
 * Write the LTE correction status for the neutral species. 
 *
 * @param app Gyrokinetic app object.
 * @param gkns Pointer to neutral species.
 */
void gk_neut_species_lte_write_max_corr_status(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns
);

/**
 * Release species lte object.
 *
 * @param app gyrokinetic app object.
 * @param lte Neutral species lte object to release.
 */
void gk_neut_species_lte_release(const struct gkyl_gyrokinetic_app *app, const struct gk_lte *lte);

/** gk_neut_species_bgk API */

/**
 * Initialize neut species BGK collisions object.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param bgk Species BGK object.
 */
void gk_neut_species_bgk_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk
);

/**
 * Initialize species BGK cross-collisions object.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param bgk Species BGK object.
 */
void gk_neut_species_bgk_cross_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk
);

/**
 * Compute necessary moments and boundary
 * corrections for BGK collisions.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param bgk Pointer to BGK.
 * @param fin Input distribution function.
 */
void gk_neut_species_bgk_moms(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
  const struct gkyl_array *fin
);

void gk_neut_species_bgk_moms_implicit(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
  const struct gkyl_array *fin
);

/**
 * Compute necessary moments for cross-species BGK collisions.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param bgk Pointer to BGK.
 * @param fin Input distribution function.
 */
void gk_neut_species_bgk_cross_moms(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
  const struct gkyl_array *fin
);

void gk_neut_species_bgk_cross_moms_implicit(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
  const struct gkyl_array *fin
);

/**
 * Compute RHS from BGK collisions (explicit integrator).
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param bgk Pointer to BGK.
 * @param fin Input distribution function.
 * @param rhs On output, the RHS from BGK.
 */
void gk_neut_species_bgk_rhs(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Compute RHS from BGK collisions (implicit integrator).
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param bgk Pointer to BGK.
 * @param fin Input distribution function.
 * @param dt Time step.
 * @param rhs On output, the RHS from BGK.
 */
void gk_neut_species_bgk_rhs_implicit(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_bgk_collisions *bgk,
  const struct gkyl_array *fin, double dt, struct gkyl_array *rhs
);

/**
 * Write moments from BGK object.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param tm Simulation time.
 * @param frame Simulation output frame.
 */
void gk_neut_species_bgk_write_mom(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
);

/**
 * Release species BGK object.
 *
 * @param app gyrokinetic app object.
 * @param bgk Species BGK object to release.
 */
void gk_neut_species_bgk_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_bgk_collisions *bgk
);

/** gk_neut_species_recycle API **/

/**
 * Initialize recycling object.
 *
 * @param app Gyrokinetic app object.
 * @param recyc Recycling bc object.
 * @param dir Direction for BC (x, y, or z).
 * @param edge Edge for BC (lower/upper).
 * @param params Input params for recycling BCs.
 * @param gkns Gk_neut_species to apply BCs for.
 * @param use_gpu Boolean for using GPUs.
 */
void gk_neut_species_recycle_init(
  struct gkyl_gyrokinetic_app *app, struct gk_recycle_wall *recyc, int dir, enum gkyl_edge_loc edge,
  struct gkyl_gyrokinetic_emission_inp *params, struct gk_neut_species *gkns, bool use_gpu
);

/**
 * Initialize recycling cross moments.
 *
 * @param app Gyrokinetic app object.
 * @param gkns Gk_neut_species to apply BCs for.
 * @param recyc Recycling bc object.
 */
void gk_neut_species_recycle_cross_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_recycle_wall *recyc
);

/**
 * Apply recycling BCs.
 *
 * @param app Gyrokinetic app object.
 * @param recyc Recycling bc object.
 * @param gkns Gk_neut_species to apply BCs for.
 * @param fout Gk_neut_species distf.
 */
void gk_neut_species_recycle_apply_bc(
  struct gkyl_gyrokinetic_app *app, const struct gk_recycle_wall *recyc,
  const struct gk_neut_species *gkns, struct gkyl_array *fout
);

/**
 * Write recycle flux diagnostics.
 *
 * @param app Gyrokinetic app object.
 * @param gkns Gk_neut_species to apply BCs for.
 * @param recyc Recycling bc object.
 * @param tm Simulation time.
 * @param frame Simulation frame.
 */
void gk_neut_species_recycle_write_flux(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_recycle_wall *recyc,
  double tm, int frame
);

/**
 * Release recycle BC object.
 *
 * @param app Gyrokinetic app object
 * @param recyc Recycling bc object
 */
void gk_neut_species_recycle_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_recycle_wall *recyc
);

/** gk_neut_species_react API */

/**
 * Initialize neutral species reactions object.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param inp Input reaction struct for determining types of reactions.
 * @param react Neutral species reaction object.
 */
void gk_neut_species_react_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gkyl_gyrokinetic_react inp,
  struct gk_react *react
);

/**
 * Initialize neutral species reactions "cross-collisions" object
 * for who is reacting with whom.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param react Neutral species react object.
 */
void gk_neut_species_react_cross_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_react *react
);

/**
 * Compute necessary rates and moments for reactions.
 *
 * @param app gyrokinetic app object.
 * @param gkns Pointer to neutral species.
 * @param react Pointer to react.
 * @param fin Input distribution functions (size: num_species).
 * @param fin_neut Input neutral distribution functions (size: num_neut_species).
 */
void gk_neut_species_react_cross_moms(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_react *react,
  const struct gkyl_array *fin[], const struct gkyl_array *fin_neut[]
);

/**
 * Compute RHS from reactions for neutrals
 * (e.g., ionization, charge exchange, recombination, or radiation).
 *
 * @param app gyrokinetic app object.
 * @param gkns Pointer to neutral species.
 * @param react Pointer to react.
 * @param fin Input neutral distribution function.
 * @param rhs On output, the neutral RHS from react (df/dt).
 */
void gk_neut_species_react_rhs(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_react *react,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Write neutral reaction rate.
 *
 * @param app gyrokinetic app object.
 * @param gkns Pointer to neutral species.
 * @param gkr Pointer to react object.
 * @param ridx Index for reaction species.
 * @param tm Simulation time.
 * @param frame Simulation output frame.
 */
void gk_neut_species_react_write(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_react *gkr, int ridx,
  double tm, int frame
);

/**
 * Release neutral species react object.
 *
 * @param app gyrokinetic app object.
 * @param react Neutral species react object to release.
 */
void gk_neut_species_react_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_react *react
);

/** gk_species_scaling API */

/**
 * Initialize operator that scales the species according to some criteria.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param sca Recycle react scale object.
 */
void gk_species_scaling_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_scaling *sca
);

/**
 * Compute the adiabatic response coefficients of the species from its current (t=0) moments:
 * the background charge density q_s n_s0 J and K_s = (q_s^2 n_s0/T_s) J.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param sca Recycle react scale object.
 */
void gk_species_scaling_adiabatic_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_scaling *sca
);

/**
 * Initialize the part of scaling that depends on other species.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param sca Recycle react scale object.
 */
void gk_species_scaling_cross_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_scaling *sca
);

/**
 * Store initial condition of the species.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param sca Recycle react scale object.
 */
void gk_species_scaling_apply_ic_cross(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_scaling *sca
);

/**
 * Compute the cross-species moments needed.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param sca Recycle react scale object.
 * @param fin Input distribution for charged species.
 * @param fin_neut Input distribution/moments for neutral species.
 */
void gk_species_scaling_cross_moms(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_scaling *sca,
  const struct gkyl_array *fin[], const struct gkyl_array *fin_neut[]
);

/**
 * Compute factor to scale species by.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param sca Recycle react scale object.
 * @param fin Input distribution/moments for species.
 * @param rhs df/dt to add to.
 */
void gk_species_scaling_rhs(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_scaling *sca,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Add up the integrated boundary fluxes and scale the species.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param sca Recycle react scale object.
 * @param fin Distribution/moments to scale.
 * @param bflux Boundary fluxes of charged species.
 */
void gk_species_scaling_apply(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_scaling *sca, struct gkyl_array *fin,
  struct gkyl_array **bflux[]
);

/**
 * Write scaling diagnostics.
 *
 * @param app gyrokinetic app object.
 * @param gks Species object.
 * @param sca Recycle react scale object.
 * @param fin Input distribution/moments for species.
 * @param rhs df/dt to add to.
 */
void gk_species_scaling_write(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_scaling *sca, int ridx, double tm,
  int frame
);

/**
 * Free memory associated with the scaling operator.
 *
 * @param app gyrokinetic app object.
 * @param sca Recycle react scale object.
 */
void gk_species_scaling_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_scaling *sca
);

/** gk_neut_species_scaling API */

/**
 * Initialize operator that scales the neutral species according to some criteria.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param sca Recycle react scale object.
 */
void gk_neut_species_scaling_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_scaling *sca
);

/**
 * Initialize the part of scaling that depends on other species.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param sca Recycle react scale object.
 */
void gk_neut_species_scaling_cross_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_scaling *sca
);

/**
 * Store initial condition of the neutral species.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param sca Recycle react scale object.
 */
void gk_neut_species_scaling_apply_ic_cross(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_scaling *sca
);

/**
 * Compute the cross-species moments needed.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param sca Recycle react scale object.
 * @param fin Input distribution for charged species.
 * @param fin_neut Input distribution/moments for neutral species.
 */
void gk_neut_species_scaling_cross_moms(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_scaling *sca,
  const struct gkyl_array *fin[], const struct gkyl_array *fin_neut[]
);

/**
 * Compute factor to scale neutrals by.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param sca Recycle react scale object.
 * @param fin Input distribution/moments for neutral species.
 * @param rhs df/dt to add to.
 */
void gk_neut_species_scaling_rhs(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_scaling *sca,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Add up the integrated boundary fluxes and scale the neutral species.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param sca Recycle react scale object.
 * @param fin Distribution/moments to scale.
 * @param bflux Boundary fluxes of charged species.
 */
void gk_neut_species_scaling_apply(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_scaling *sca,
  struct gkyl_array *fin, struct gkyl_array **bflux[]
);

/**
 * Write scaling diagnostics.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param sca Recycle react scale object.
 * @param fin Input distribution/moments for neutral species.
 * @param rhs df/dt to add to.
 */
void gk_neut_species_scaling_write(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_scaling *sca, int ridx,
  double tm, int frame
);

/**
 * Free memory associated with the scaling operator.
 *
 * @param app gyrokinetic app object.
 * @param sca Recycle react scale object.
 */
void gk_neut_species_scaling_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_scaling *sca
);

/** gk_neut_species_projection API */

/**
 * Initialize neutral species projection object.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param inp Input struct for projection (contains functions pointers for type of projection).
 * @param proj Neutral species projection object.
 */
void gk_neut_species_projection_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns,
  struct gkyl_gyrokinetic_projection inp, struct gk_proj *proj
);

/**
 * Compute neutral species projection
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param proj Neutral species projection object.
 * @param f Output Neutral distribution function from projection.
 * @param tm Time for use in projection.
 */
void gk_neut_species_projection_calc(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_proj *proj,
  struct gkyl_array *f, double tm
);

/**
 * Release neutral species projection object.
 *
 * @param app gyrokinetic app object.
 * @param proj Neutral species projection object to release.
 */
void gk_neut_species_projection_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_proj *proj
);

/**
 * Read a distribution function from a file (optionally rescaling by
 * 1/Jacobian and translating/interpolating to the target grid) into aout.
 *
 * @param app Gyrokinetic app object.
 * @param s Neutral species object (defines the target grid/basis/geometry).
 * @param inp Input struct describing the file(s) to import.
 * @param aout Output array to write the imported distribution into.
 */
void gk_neut_species_kinetic_read_distf_from_file(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *s,
  struct gkyl_gyrokinetic_ic_import inp, struct gkyl_array *aout
);

/** gk_neut_species_source API */

/**
 * Initialize neutral species source object.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param src Neutral species source object.
 */
void gk_neut_species_source_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_source *src
);

/**
 * Compute Neutral species applied source term
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param src Neutral species source object.
 * @param f_buffer Phase-space buffer used to project the source.
 * @param tm Time for use in source.
 */
void gk_neut_species_source_calc(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_source *src,
  struct gkyl_array *f_buffer, double tm
);

/**
 * Compute RHS contribution from source
 *
 * @param app gyrokinetic app object.
 * @param gkns Pointer to Neutral species.
 * @param src Pointer to source.
 * @param fin Input neutral distribution function.
 * @param rhs On output, the incremented rhs (df/dt).
 */
void gk_neut_species_source_rhs(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_source *src,
  const struct gkyl_array *fin, struct gkyl_array *rhs
);

/**
 * Write neutral source diagnostics.
 *
 * @param app gyrokinetic app object.
 * @param gkns Pointer to species.
 * @param tm Time for source diagnostic.
 * @param frame Output frame.
 */
void gk_neut_species_source_write(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
);

/**
 * Write neutral source moment diagnostics.
 *
 * @param app gyrokinetic app object.
 * @param gkns Pointer to species.
 * @param tm Time for source diagnostic.
 * @param frame Output frame.
 */
void gk_neut_species_source_write_mom(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
);

/**
 * Calc neutral source integrated moment diagnostics.
 *
 * @param app gyrokinetic app object.
 * @param gkns Pointer to species.
 * @param tm Time for source diagnostic.
 */
void gk_neut_species_source_calc_integrated_mom(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm
);

/**
 * Write neutral source integrated moment diagnostics.
 *
 * @param app gyrokinetic app object.
 * @param gkns Pointer to species.
 * @param tm Time for source diagnostic.
 */
void gk_neut_species_source_write_integrated_mom(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns
);

/**
 * Release Neutral species source object.
 *
 * @param app gyrokinetic app object.
 * @param src Neutral species source object to release.
 */
void gk_neut_species_source_release(
  const struct gkyl_gyrokinetic_app *app, const struct gk_source *src
);

/** gk_neut_species API */

/**
 * Initialize neutral species.
 *
 * @param gk Input gk data.
 * @param app gyrokinetic app object.
 * @param gkns On output, initialized neutral species object.
 */
void gk_neut_species_init(
  struct gkyl_gk *gk, struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns
);

/**
 * Compute neutral species initial conditions.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param t0 Time for use in ICs.
 */
void gk_neut_species_apply_ic(gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double t0);

/**
 * Compute the part of the neutral species initial conditions
 * that depends on other species.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param t0 Time for use in ICs.
 */
void gk_neut_species_apply_ic_cross(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double t0
);

/**
 * Compute RHS from neutral species distribution function.
 *
 * @param app gyrokinetic app object.
 * @param gkns Pointer to neutral species.
 * @param fin Input distribution function.
 * @param rhs On output, the RHS from the neutral species object (df/dt).
 * @param bflux_moms Output boundary flux moments.
 * @return Maximum stable time-step.
 */
double gk_neut_species_rhs(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms
);

/**
 * Compute the *implicit* RHS from neutral species distribution function.
 *
 * @param app gyrokinetic app object.
 * @param gkns Pointer to neutral species.
 * @param fin Input distribution function.
 * @param rhs On output, the RHS from the species object.
 * @param bflux_moms Output boundary flux moments.
 * @param dt timestep size (used in the implcit coef).
 * @return Maximum stable time-step.
 */
double gk_neut_species_rhs_implicit(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms, double dt
);

/**
 * Apply BCs to neutral species distribution function.
 *
 * @param app gyrokinetic app object.
 * @param gkns Pointer to neutral species.
 * @param f Field to apply BCs.
 */
void gk_neut_species_apply_bc(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gkyl_array *f
);

/**
 * Fill stat object in app with total number of iterations
 * used to correct moments in LTE projection object for neutral species.
 * Also fills stat object with number of times correction object called. 
 *
 * @param app App object to update stat timers.
 * @param gkns Species object.
 * @param sidx Index of current species.
 */
void gk_neut_species_n_iter_corr(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, int sidx
);

/**
 * Scale and accumulate for forward euler method.
 *
 * @param gkns Pointer to neutral species.
 * @param out Output array.
 * @param dt Timestep.
 * @param inp Input array.
 */
void gk_neut_species_step_f(
  struct gk_neut_species *gkns, struct gkyl_array *out, double dt, const struct gkyl_array *inp
);

/**
 * Combine for rk3 method.
 *
 * @param gkns Pointer to species.
 * @param out Output array.
 * @param c1 Scaling factor.
 * @param arr1 Input array.
 * @param c2 Scaling factor.
 * @param arr2 Input array.
 * @param rng Range.
 */
void gk_neut_species_combine(
  struct gk_neut_species *gkns, struct gkyl_array *out, double c1, const struct gkyl_array *arr1,
  double c2, const struct gkyl_array *arr2, const struct gkyl_range *rng
);

/**
 * Copy for rk3 method.
 *
 * @param gkns Pointer to species.
 * @param out Output array.
 * @param inp Input array.
 * @param range Range.
 */
void gk_neut_species_copy_range(
  struct gk_neut_species *gkns, struct gkyl_array *out, const struct gkyl_array *inp,
  const struct gkyl_range *range
);

/**
 * Apply the positivity shift (to enforce f>=0) to a neutral species.
 *
 * @param app Gyrokinetic app object.
 * @param gkns Neutral species object.
 */
void gk_neut_species_apply_pos_shift(gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns);

/**
 * Species write function.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param tm simulation time.
 * @param frame simulation frame.
 */
void gk_neut_species_write(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
);

/**
 * Species moment write function.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param tm simulation time.
 * @param frame simulation frame.
 */
void gk_neut_species_write_mom(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm, int frame
);

/**
 * Species calc integrated moment function.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 * @param tm simulation time.
 */
void gk_neut_species_calc_integrated_mom(
  gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, double tm
);

/**
 * Species write integrated moment function.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object.
 */
void gk_neut_species_write_integrated_mom(gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns);

/**
 * Delete resources used in neutral species.
 *
 * @param app gyrokinetic app object.
 * @param gkns Neutral species object to delete.
 */
void gk_neut_species_release(const gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns);

/** gk_field API */

/**
 * Check whether a field ID selects a Boltzmann electron closure.
 *
 * @param id Field solver ID.
 * @return True for either Boltzmann closure.
 */
static inline bool
gk_field_is_boltzmann(enum gkyl_gkfield_id id)
{
  return id == GKYL_GK_FIELD_BOLTZMANN_ZERO_CURRENT || id == GKYL_GK_FIELD_BOLTZMANN_AMBIPOLAR;
}

/**
 * Create new field object.
 *
 * @param gk Input gk data.
 * @param app gyrokinetic app object.
 * @return Newly created field.
 */
struct gk_field *gk_field_new(struct gkyl_gk *gk, struct gkyl_gyrokinetic_app *app);

/**
 * Accumulate charge density for Poisson solve.
 *
 * @param app gyrokinetic app object.
 * @param field Pointer to field.
 * @param fin[] Input distribution function (num_species size).
 */
void gk_field_accumulate_rho_c(
  gkyl_gyrokinetic_app *app, struct gk_field *field, const struct gkyl_array *fin[]
);

/**
 * Accumulate current density for Ampere solve.
 *
 * @param app gyrokinetic app object.
 * @param field Pointer to field.
 * @param fin[] Input distribution function (num_species size).
 */
void gk_field_accumulate_current_dens(
  gkyl_gyrokinetic_app *app, struct gk_field *field, const struct gkyl_array *fin[]
);

/**
 * Accumulate time derivative of current density for Ohm solve.
 *
 * @param app gyrokinetic app object.
 * @param field Pointer to field.
 * @param rhs_in[] right-hand side of the ES GK equation for each species.
 */
void gk_field_accumulate_current_dens_dot(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *rhs_in[]
);

/**
 * Accumulate kSq term for Ohm solve.
 *
 * @param app gyrokinetic app object.
 * @param field Pointer to field.
 * @param fin[] Input distribution function (num_species size).
 */
void gk_field_accumulate_ohms_kSq(
  gkyl_gyrokinetic_app *app, struct gk_field *field, const struct gkyl_array *fin[]
);

/**
 * Compute the parallel component of the magnetic vector potential with Ampere's
 * law, minus the static background if there is one (zero_init_apar). The current
 * density must have been accumulated (gk_field_accumulate_current_dens).
 *
 * @param app gyrokinetic app object.
 * @param field Pointer to field.
 * @param out Output array. (apar)
 */
void gk_field_calc_apar_ic(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *out
);

/**
 * Set the static background of A_parallel to the solution of Ampere's law for
 * the current density accumulated in the field (zero_init_apar). Does nothing
 * if the field has no background.
 *
 * @param app gyrokinetic app object.
 * @param field Pointer to field.
 */
void gk_field_calc_apar_bg(gkyl_gyrokinetic_app *app, struct gk_field *field);

/**
 * Step the parallel component of the magnetic vector potential, apar, forward in time.
 * 
 * @param app gyrokinetic app object.
 * @param field Pointer to field.
 * @param out Output array. (apar)
 * @param dt Timestep.
 * @param inp Input array. (apardot from Ohm's law)
 */
void gk_field_step_apar(
  gkyl_gyrokinetic_app *app, struct gk_field *field, struct gkyl_array *out, double dt,
  const struct gkyl_array *inp
);

/**
 * Combine method for Apar stepping, disabled if electrostatic.
 *
 * @param field Pointer to field.
 * @param out Output array.
 * @param c1 Scaling factor.
 * @param arr1 Input array.
 * @param c2 Scaling factor.
 * @param arr2 Input array.
 * @param rng Range.
 */
void gk_field_em_combine(
  struct gk_field *field, struct gkyl_array *out, double c1, const struct gkyl_array *arr1,
  double c2, const struct gkyl_array *arr2, const struct gkyl_range *rng
);

/**
 * Copy method for Apar stepping, disabled if electrostatic.
 *
 * @param field Pointer to field.
 * @param out Output array.
 * @param inp Input array.
 * @param range Range.
 */
void gk_field_em_copy_range(
  struct gk_field *field, struct gkyl_array *out, const struct gkyl_array *inp,
  const struct gkyl_range *range
);

/**
 * Compute electrostatic potential, phi, from charge density and
 * time derivative of the parallel component of the vector potential, apardot,
 * from the m1 moment of the GK rhs computed in the last gyrokinetic_rhs call,
 * and from the kSq term computed in the last gk_field_accumulate_rho_c call.
 * Compute the adiabatic response (K and the background charge density) from the t=0 moments
 * of the adiabatic species, and initialize the field solver that depends on it. Call once
 * the species initial conditions are applied.
 *
 * @param app Gyrokinetic app object.
 * @param gkf Field object.
 */
void gk_field_adiabatic_init(struct gkyl_gyrokinetic_app *app, struct gk_field *gkf);

/**
 * Compute EM field.
 *
 * @param app gyrokinetic app object.
 * @param field Pointer to field.
 * @param tcurr Time at which to evaluate prescribed fields or wall biases.
 * @param fin Current distributions for instantaneous field closures.
 */
void gk_field_rhs(
  gkyl_gyrokinetic_app *app, struct gk_field *field, double tcurr, const struct gkyl_array *fin[]
);

/**
 * Initialize the Boltzmann boundary closure after species construction.
 *
 * @param app Gyrokinetic app.
 * @param field Boltzmann field.
 */
void gk_field_boltzmann_init(gkyl_gyrokinetic_app *app, struct gk_field *field);

/**
 * Compute Apardot from Ohm's law using the m1 moment of the GK electrostatic RHS.
 *
 * @param app gyrokinetic app object.
 * @param field Pointer to field.
 * @param fin[] Input distribution function (num_species size).
 * @param rhs_in[] right-hand side of the ES GK equation for each species.
 */
void gk_field_em_rhs(
  gkyl_gyrokinetic_app *app, struct gk_field *field, const struct gkyl_array *f_in[],
  struct gkyl_array *rhs_in[]
);

/**
 * Read the field from a file.
 *
 * @param app Gyrokinetic app.
 * @param inp Input struct with importing parameters (and file name).
 */
void gk_field_file_import_init(
  struct gkyl_gyrokinetic_app *app, struct gkyl_gyrokinetic_ic_import inp
);

/**
 * Project the initial field using a user provided function.
 *
 * @param app Gyrokinetic app.
 */
void gk_field_project_init(struct gkyl_gyrokinetic_app *app);

/**
 * Compute field energy diagnostic.
 *
 * @param app gyrokinetic app object.
 * @param tm Time at which diagnostic is computed.
 * @param field Pointer to field.
 */
void gk_field_calc_energy(gkyl_gyrokinetic_app *app, double tm, const struct gk_field *field);

/**
 * Store the field and background-charge energies divided by dt at the beginning
 * (is_old=true) or end of a time step, for the energy rate and balance diagnostics.
 *
 * @param app gyrokinetic app object.
 * @param field Pointer to field.
 * @param dt Time step.
 * @param is_old Whether this is the beginning of the time step.
 */
void gk_field_calc_energy_dt(
  gkyl_gyrokinetic_app *app, const struct gk_field *field, double dt, bool is_old
);

/**
 * Field terms of the energy balance: the field energy, the A_parallel energy
 * -int |grad_perp A_par|^2/(2 mu0) (zero if electrostatic) and the
 * background-charge energy int rho_bg phi, and their rates of change over the
 * last time step. Uses the field energy diagnostics at time tm, which must be
 * computed first.
 *
 * @param app gyrokinetic app object.
 * @param field Pointer to field.
 * @param tm Time of the field energy diagnostics.
 * @param energy Field energy.
 * @param energy_dot Rate of change of the field energy.
 * @param apar_energy A_parallel energy.
 * @param apar_energy_dot Rate of change of the A_parallel energy.
 * @param bg_energy Background-charge energy.
 * @param bg_energy_dot Rate of change of the background-charge energy.
 */
void gk_field_calc_energy_balance(
  gkyl_gyrokinetic_app *app, const struct gk_field *field, double tm, double *energy,
  double *energy_dot, double *apar_energy, double *apar_energy_dot, double *bg_energy,
  double *bg_energy_dot
);

/**
 * Compute Apar energy divided by dt for energy balance diagnostics.
 *
 * @param app gyrokinetic app object.
 * @param field Pointer to field.
 * @param dt Time step.
 * @param is_old Whether this is the beginning of the time step.
 */
void gk_field_calc_apar_energy_dt(
  gkyl_gyrokinetic_app *app, const struct gk_field *field, double dt, bool is_old
);

/**
 * Release resources allocated by field.
 *
 * @param app gyrokinetic app object.
 * @param gkf Field object to release.
 */
void gk_field_release(const gkyl_gyrokinetic_app *app, struct gk_field *gkf);

/** gk_eirene API */

/**
 * Initialize Eirene coupling object.
 *
 * @param app Gyrokinetic app object.
 * @param gk Input gk data.
 * @returns Eirene object
 */
struct gk_eirene *gk_eirene_init(gkyl_gyrokinetic_app *app, struct gkyl_gk *gk);

/**
 * Compute RHS for sources from eirene
 *
 * @param app Gyrokinetic app object.
 * @param fin Array of distribution functions (one for each species) .
 * @param fout Output array of distribution functions (one for each species).
 * @param step_moms_out Stepped moments of each species (where the BGK sources put
 *   the integrated moments of the source term).
 */
void gk_eirene_rhs(
  gkyl_gyrokinetic_app *app, const struct gkyl_array *fin[], struct gkyl_array *rhs[],
  struct gkyl_array **step_moms_out[]
);

/**
 * Write moments of eirene sources
 *
 * @param app Gyrokinetic app object.
 * @param tm simulation time.
 * @param frame simulation frame.
 */
void gk_eirene_write(gkyl_gyrokinetic_app *app, double tm, int frame);

/**
* Compute integrated moments of eirene sources
 *
 * @param app Gyrokinetic app object.
 * @param tm simulation time.
 */
void gk_eirene_calc_integrated_diagnostics(struct gkyl_gyrokinetic_app *app, double tm);

/**
* Write integrated moments of eirene sources
 *
 * @param app Gyrokinetic app object.
 */
void gk_eirene_write_integrated_diagnostics(struct gkyl_gyrokinetic_app *app);

/**
* Release gk_eirene object
 *
 * @param app Gyrokinetic app object.
 * @param eirene Eirene object.
 */
void gk_eirene_release(gkyl_gyrokinetic_app *app, struct gk_eirene *eirene);

/** Time stepping API */

/**
 * Perform operations before the first RK stage of the step.
 * Call before timestep selection, and do not repeat this operation on retries.
 * Source adaptation uses the app-owned accepted moment rates. This neither
 * changes the input moments nor prepares the field or BCs.
 *
 * @param app Gyrokinetic app.
 * @param tcurr Initial step time.
 * @param args Input pointers bound to the accepted state and stepped moments.
 */
void gyrokinetic_pre_process_step(
  gkyl_gyrokinetic_app *app, double tcurr, const struct gkyl_gyrokinetic_fdot_args *args
);

/**
 * Save old distribution-moment and field-energy quantities divided by dt.
 * Call after timestep selection while the initial field is still prepared.
 * Retries overwrite these diagnostic buffers using the new dt; no time-series
 * records are appended. This is also used for each local block in multiblock.
 *
 * @param app Gyrokinetic app.
 * @param dt Actual trial timestep.
 * @param args Input state pointers matching the prepared initial field.
 */
void gyrokinetic_save_old_step_diagnostics(
  gkyl_gyrokinetic_app *app, double dt, const struct gkyl_gyrokinetic_fdot_args *args
);

/**
 * Operations at the end of a step.
 * Save accepted average moment rates without changing the integral state.
 * Compute new distribution-moment quantities, scale species, and save new field
 * energies, in that order. Positivity corrections and field/BC calculation must
 * already be complete. This neither calculates fields/BCs nor appends time-series
 * records. Multiblock keeps its own finalization without single-block scaling.
 *
 * @param app Gyrokinetic app.
 * @param t_end Accepted-state time at which field and BC data were prepared.
 * @param dt Accepted timestep.
 * @param args Output pointers bound to accepted distributions and moment integrals.
 */
void gyrokinetic_post_process_step(
  gkyl_gyrokinetic_app *app, double t_end, double dt, struct gkyl_gyrokinetic_fdot_args *args
);

/**
 * Compute the app-owned gyrokinetic field via elliptic/field equations.
 *
 * @param app Gyrokinetic app.
 * @param tcurr Current simulation time.
 * @param fin Array of distribution functions (one for each species) .
 */
void gyrokinetic_calc_field(gkyl_gyrokinetic_app *app, double tcurr, const struct gkyl_array *fin[]);

/**
 * Compute the app-owned gyrokinetic field via elliptic/field equations,
 * and apply boundary conditions to the supplied state (only ghost
 * cells of are modified). Input stepped moments are
 * read without rescaling or accumulation.
 *
 * @param app Gyrokinetic app.
 * @param tcurr Time at which boundary data will be used.
 * @param distf Charged states, with writable ghost storage.
 * @param distf_neut Neutral states, with writable ghost storage; NULL if there are none.
 */
void gyrokinetic_calc_field_and_apply_bc(
  gkyl_gyrokinetic_app *app, double tcurr, struct gkyl_array *distf[],
  struct gkyl_array *distf_neut[]
);

/**
 * Compute the combined gyrokinetic RHS (and dA_parallel/dt into fdot_args->aparout
 * in EM simulations) and its rank-local CFL timestep.
 * The caller must prepare the app-owned field and input boundary data for the
 * supplied state at tcurr, using gyrokinetic_calc_field_and_apply_bc (or its
 * multiblock counterpart).
 *
 * @param app Gyrokinetic app.
 * @param tcurr Current simulation time.
 * @param fdot_args Borrowed input states and output rate/stepped-moment arrays.
 * @return Rank-local CFL timestep estimate.
 */
double gyrokinetic_dfdt(
  gkyl_gyrokinetic_app *app, double tcurr, struct gkyl_gyrokinetic_fdot_args *fdot_args
);

/**
 * Compute the combined RHS and choose the native CFL-limited timestep.
 * Requires the same field and boundary preparation as gyrokinetic_dfdt.
 *
 * @param app Gyrokinetic app.
 * @param tcurr Current simulation time.
 * @param dt Suggested time step.
 * @param fdot_args Borrowed input states and output rate/stepped-moment arrays.
 * @param st Output actual and suggested timesteps.
 */
void gyrokinetic_rhs(
  gkyl_gyrokinetic_app *app, double tcurr, double dt, struct gkyl_gyrokinetic_fdot_args *fdot_args,
  struct gkyl_update_status *st
);

/**
 * Compute the timestep-dependent implicit collision update.
 *
 * @param app Gyrokinetic app.
 * @param tcurr Current simulation time.
 * @param dt Time step used by the implicit update.
 * @param fdot_args Borrowed input states and output updated states/stepped moments.
 * @param st Time stepping status object (unchanged).
 */
void gyrokinetic_rhs_implicit(
  gkyl_gyrokinetic_app *app, double tcurr, double dt, struct gkyl_gyrokinetic_fdot_args *fdot_args,
  struct gkyl_update_status *st
);

/**
 * Take time-step using the RK3 method. Also sets the status object
 * which has the actual and suggested dts used. These can be different
 * from the actual time-step.
 *
 * @param app Gyrokinetic app.
 * @param dt0 Suggessted time step.
 */
struct gkyl_update_status gyrokinetic_update_ssp_rk3(gkyl_gyrokinetic_app *app, double dt0);

/**
 * Take time-step of the (BGK) collision operator using a first order implicit method. 
 *
 * @param app Gyrokinetic app.
 * @param dt0 Suggessted time step.
 */
void gyrokinetic_update_implicit_coll(gkyl_gyrokinetic_app *app, double dt0);

/**
 * Take time-step using a first order operator split combining 
 * the RK3 method for the collisionless advection with a first order implicit
 * method for BGK collisions. The first order implicit step occurs *after* the 
 * RK3 step and utilizes the stable RK3 time step. Also sets the status object
 * which has the actual and suggested dts used. These can be different
 * from the actual time-step.
 *
 * @param app Gyrokinetic app.
 * @param dt0 Suggessted time step.
 */
struct gkyl_update_status gyrokinetic_update_op_split(gkyl_gyrokinetic_app *app, double dt0);

/**
 * Initialize enforcement of quasineutrality of the guiding centers after
 * applying the positivity operator to enforce f>=0 of each charged species.
 *
 * @param app Gyrokinetic app object.
 */
void gyrokinetic_post_positivity_quasineut_init(gkyl_gyrokinetic_app *app);

/**
 * Enforce quasineutrality of the guiding centers after applying the positivity
 * operator to enforce f>=0 of each charged species.
 *
 * @param app Gyrokinetic app object.
 * @param fout State field of each species.
 */
void gyrokinetic_post_positivity_quasineut(gkyl_gyrokinetic_app *app, struct gkyl_array *fout[]);

/**
 * Release resources used to enforce quasineutrality of the guiding centers after
 * applying the positivity operator to enforce f>=0 of each charged species.
 *
 * @param app Gyrokinetic app object.
 */
void gyrokinetic_post_positivity_quasineut_release(gkyl_gyrokinetic_app *app);
