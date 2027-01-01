#include <gkyl_moment_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

/**
 * Create the updater that applies the boundary condition of one edge of a species on the device.
 * The device has the copy, absorbing, reflecting wall and no-slip wall conditions.
 *
 * @param app Moment app.
 * @param eqn Equation object of the species on the device.
 * @param dir Direction of the edge.
 * @param edge Edge of the boundary.
 * @param nghost Number of ghost cells in each direction.
 * @param bc Boundary condition of the edge.
 * @return New updater.
 */
static gkyl_wv_apply_bc *
species_bc_dev_new(
  const gkyl_moment_app *app, const struct gkyl_wv_eqn *eqn, int dir, enum gkyl_edge_loc edge,
  const int *nghost, enum gkyl_species_bc_type bc
)
{
#ifdef GKYL_HAVE_CUDA
  bool is_avail = true;
  enum gkyl_wv_apply_bc_type bc_type = GKYL_WV_APPLY_BC_COPY;
  switch (bc) {
    case GKYL_SPECIES_COPY:
      bc_type = GKYL_WV_APPLY_BC_COPY;
      break;

    case GKYL_SPECIES_ABSORB:
      bc_type = GKYL_WV_APPLY_BC_ABSORB;
      break;

    case GKYL_SPECIES_REFLECT:
      bc_type = GKYL_WV_APPLY_BC_WALL;
      break;

    case GKYL_SPECIES_NO_SLIP:
      bc_type = GKYL_WV_APPLY_BC_NO_SLIP;
      is_avail = eqn->type == GKYL_EQN_EULER;
      break;

    default:
      is_avail = false;
      break;
  }
  if (is_avail) {
    return gkyl_wv_apply_bc_cu_dev_new(&app->grid, eqn, app->geom, dir, edge, nghost, bc_type);
  }
#endif
  gkyl_exit(
    "moment_species_init: a species on GPUs has periodic, copy, absorbing and reflecting wall "
    "boundary conditions only, with no-slip walls for the Euler equations."
  );
  return 0;
}

// initialize species
void
moment_species_init(
  const struct gkyl_moment *mom, const struct gkyl_moment_species *mom_sp,
  struct gkyl_moment_app *app, struct moment_species *sp
)
{
  sp->ndim = mom->ndim;
  strcpy(sp->name, mom_sp->name);
  sp->charge = mom_sp->charge;
  sp->mass = mom_sp->mass;
  sp->is_static = mom_sp->is_static;
  sp->ctx = mom_sp->ctx;
  sp->init = mom_sp->init;

  sp->eqn_type = mom_sp->equation->type;
  sp->num_equations = mom_sp->equation->num_equations;
  sp->equation = gkyl_wv_eqn_acquire(mom_sp->equation);
  if (app->use_gpu && !gkyl_wv_eqn_is_cu_dev(sp->equation)) {
    gkyl_exit(
      "moment_species_init: a species on GPUs takes Euler or ten-moment equations created on "
      "the device."
    );
  }

  // Do we need to update source terms for this fluid?
  // Sources can be electromagnetic fields, closure-related, applied accelerations
  // volume expansion, reactivity, etc.
  sp->update_sources = false;
  if (app->has_field) {
    sp->update_sources = true;
  }

  sp->k0 = 0.0;
  sp->nu0 = 0.0;
  sp->has_grad_closure = false;
  sp->has_nn_closure = false;
  if (mom_sp->equation->type == GKYL_EQN_TEN_MOMENT) {
    sp->update_sources = true;
    sp->k0 = gkyl_wv_ten_moment_k0(mom_sp->equation);
    sp->nu0 = gkyl_wv_ten_moment_nu0(mom_sp->equation);
    sp->has_grad_closure = gkyl_wv_ten_moment_use_grad_closure(mom_sp->equation);
    sp->has_nn_closure = gkyl_wv_ten_moment_use_nn_closure(mom_sp->equation);
    sp->poly_order = gkyl_wv_ten_moment_poly_order(mom_sp->equation);
    sp->ann = gkyl_wv_ten_moment_ann(mom_sp->equation);
  }

  // check if we are running with Braginskii transport and fetch Braginskii type
  if (app->has_braginskii) {
    sp->update_sources = true;
    sp->type_brag = mom_sp->type_brag;
  }

  sp->has_volume_sources = false;
  if (mom_sp->has_volume_sources) {
    sp->update_sources = true;
    sp->has_volume_sources = true;

    sp->volume_gas_gamma = mom_sp->volume_gas_gamma;
    sp->volume_U0 = mom_sp->volume_U0;
    sp->volume_R0 = mom_sp->volume_R0;
  }

  sp->has_reactivity = false;
  if (mom_sp->has_reactivity) {
    sp->update_sources = true;
    sp->has_reactivity = true;

    sp->reactivity_gas_gamma = mom_sp->reactivity_gas_gamma;
    sp->reactivity_specific_heat_capacity = mom_sp->reactivity_specific_heat_capacity;
    sp->reactivity_energy_of_formation = mom_sp->reactivity_energy_of_formation;
    sp->reactivity_ignition_temperature = mom_sp->reactivity_ignition_temperature;
    sp->reactivity_reaction_rate = mom_sp->reactivity_reaction_rate;
  }

  sp->has_einstein_medium = false;
  if (mom_sp->has_einstein_medium) {
    sp->update_sources = true;
    sp->has_einstein_medium = true;

    sp->medium_gas_gamma = mom_sp->medium_gas_gamma;
    sp->medium_kappa = mom_sp->medium_kappa;
  }

  sp->has_gr_ultra_rel = false;
  if (mom_sp->has_gr_ultra_rel) {
    sp->update_sources = true;
    sp->has_gr_ultra_rel = true;

    sp->gr_ultra_rel_gas_gamma = mom_sp->gr_ultra_rel_gas_gamma;
  }

  sp->has_gr_euler = false;
  if (mom_sp->has_gr_euler) {
    sp->update_sources = true;
    sp->has_gr_euler = true;

    sp->gr_euler_gas_gamma = mom_sp->gr_euler_gas_gamma;
  }

  sp->has_gr_twofluid = false;
  if (mom_sp->has_gr_twofluid) {
    sp->update_sources = true;
    sp->has_gr_twofluid = true;

    sp->gr_twofluid_mass_elc = mom_sp->gr_twofluid_mass_elc;
    sp->gr_twofluid_mass_ion = mom_sp->gr_twofluid_mass_ion;
    sp->gr_twofluid_charge_elc = mom_sp->gr_twofluid_charge_elc;
    sp->gr_twofluid_charge_ion = mom_sp->gr_twofluid_charge_ion;
    sp->gr_twofluid_gas_gamma_elc = mom_sp->gr_twofluid_gas_gamma_elc;
    sp->gr_twofluid_gas_gamma_ion = mom_sp->gr_twofluid_gas_gamma_ion;
    sp->gr_twofluid_e_fact = mom_sp->gr_twofluid_e_fact;
  }

  sp->has_vacuum_einstein = false;
  if (mom_sp->has_vacuum_einstein) {
    sp->update_sources = true;
    sp->has_vacuum_einstein = true;

    sp->vacuum_einstein_excision_threshold = mom_sp->vacuum_einstein_excision_threshold;
    sp->vacuum_einstein_spacetime_slicing = mom_sp->vacuum_einstein_spacetime_slicing;
    sp->vacuum_einstein_spacetime_evolution = mom_sp->vacuum_einstein_spacetime_evolution;
  }

  sp->has_vacuum_einstein_conformal = false;
  if (mom_sp->has_vacuum_einstein_conformal) {
    sp->update_sources = true;
    sp->has_vacuum_einstein_conformal = true;

    sp->vacuum_einstein_conformal_excision_threshold =
      mom_sp->vacuum_einstein_conformal_excision_threshold;
    sp->vacuum_einstein_conformal_spacetime_slicing =
      mom_sp->vacuum_einstein_conformal_spacetime_slicing;
    sp->vacuum_einstein_conformal_spacetime_evolution =
      mom_sp->vacuum_einstein_conformal_spacetime_evolution;
  }

  sp->has_gr_mhd = false;
  if (mom_sp->has_gr_mhd) {
    sp->update_sources = true;
    sp->has_gr_mhd = true;

    sp->gr_mhd_gas_gamma = mom_sp->gr_mhd_gas_gamma;
  }

  sp->scheme_type = mom->scheme_type;

  // choose default limiter
  enum gkyl_wave_limiter limiter = mom_sp->limiter == 0 ? GKYL_MONOTONIZED_CENTERED :
                                                          mom_sp->limiter;

  enum gkyl_wave_split_type split_type = mom_sp->split_type;

  int ndim = mom->ndim;
  int meqn = sp->num_equations;

  if (sp->scheme_type == GKYL_MOMENT_WAVE_PROP) {
    // create updaters for each directional update
    const enum gkyl_species_bc_type *edge_bcs[3] = {mom_sp->bcx, mom_sp->bcy, mom_sp->bcz};
    for (int d = 0; d < ndim; ++d) {
      bool is_periodic = false;
      for (int i = 0; i < app->num_periodic_dir; ++i) {
        is_periodic = is_periodic || app->periodic_dirs[i] == d;
      }
      // The two edges of a wedge are the same faces, like those of a periodic direction. The
      // other edges are physical boundaries, where the grid and its geometry end. The ghost cells
      // of a wall hold the mirror image of the cells.
      enum gkyl_species_bc_type bc_lo = edge_bcs[d][0], bc_up = edge_bcs[d][1];
      bool is_physical_lo = !is_periodic && bc_lo != GKYL_SPECIES_WEDGE;
      bool is_physical_up = !is_periodic && bc_up != GKYL_SPECIES_WEDGE;
      struct gkyl_wave_prop_inp slvr_inp = {
        .grid = &app->grid,
        .equation = mom_sp->equation,
        .update_range = &app->local,
        .update_range_ext = &app->local_ext,
        .num_periodic_dir = is_periodic ? 1 : 0,
        .periodic_dirs = {d},
        .split_type = split_type,
        .limiter = limiter,
        .num_up_dirs = app->is_dir_skipped[d] ? 0 : 1,
        .force_low_order_flux = mom_sp->force_low_order_flux,
        .check_inv_domain = true,
        .update_dirs = {d},
        .cfl = app->cfl,
        .is_geom_varying = app->has_mapc2p,
        .geom = app->geom,
        .comm = app->comm,
        .use_gpu = app->use_gpu,
        .fuse_cell_update = mom->fuse_cell_update,
        // The sweeps run one direction at a time, so the directions share the work arrays.
        .work_src = d > 0 ? sp->slvr[0] : 0,
      };
      slvr_inp.is_physical_edge[d][0] = is_physical_lo;
      slvr_inp.is_physical_edge[d][1] = is_physical_up;
      slvr_inp.is_wall_edge[d][0] =
        is_physical_lo && (bc_lo == GKYL_SPECIES_REFLECT || bc_lo == GKYL_SPECIES_NO_SLIP);
      slvr_inp.is_wall_edge[d][1] =
        is_physical_up && (bc_up == GKYL_SPECIES_REFLECT || bc_up == GKYL_SPECIES_NO_SLIP);
      sp->slvr[d] = gkyl_wave_prop_new(&slvr_inp);
    }

    sp->fdup = mkarr(app->use_gpu, meqn, app->local_ext.volume);
    // allocate arrays
    for (int d = 0; d < ndim + 1; ++d) {
      sp->f[d] = mkarr(app->use_gpu, meqn, app->local_ext.volume);
    }

    // set current solution so ICs and IO work properly
    sp->fcurr = sp->f[0];
    sp->f_host = sp->f[0];
    if (app->use_gpu) {
      sp->f_host = mkarr(false, meqn, app->local_ext.volume);
    }
  } else if (sp->scheme_type == GKYL_MOMENT_MP || sp->scheme_type == GKYL_MOMENT_KEP) {
    // determine directions to update
    int num_up_dirs = 0, update_dirs[GKYL_MAX_CDIM] = {0};
    for (int d = 0; d < ndim; ++d) {
      if (!app->is_dir_skipped[d]) {
        update_dirs[num_up_dirs] = d;
        num_up_dirs += 1;
      }
    }

    if (sp->scheme_type == GKYL_MOMENT_MP) {
      // single MP updater updates all directions
      sp->mp_slvr = gkyl_mp_scheme_new(&(struct gkyl_mp_scheme_inp){
        .grid = &app->grid,
        .equation = mom_sp->equation,
        .mp_recon = app->mp_recon,
        .skip_mp_limiter = mom->skip_mp_limiter,
        .num_up_dirs = num_up_dirs,
        .update_dirs = {update_dirs[0], update_dirs[1], update_dirs[2]},
        .cfl = app->cfl,
        .geom = app->geom,
      });
    } else {
      // single KEP updater updates all directions
      sp->kep_slvr = gkyl_kep_scheme_new(&(struct gkyl_kep_scheme_inp){
        .grid = &app->grid,
        .equation = mom_sp->equation,
        .use_hybrid_flux = app->use_hybrid_flux_kep,
        .num_up_dirs = num_up_dirs,
        .update_dirs = {update_dirs[0], update_dirs[1], update_dirs[2]},
        .cfl = app->cfl,
        .geom = app->geom,
      });
    }

    // allocate arrays
    sp->f0 = mkarr(app->use_gpu, meqn, app->local_ext.volume);
    sp->f1 = mkarr(app->use_gpu, meqn, app->local_ext.volume);
    sp->fnew = mkarr(app->use_gpu, meqn, app->local_ext.volume);
    sp->cflrate = mkarr(app->use_gpu, 1, app->local_ext.volume);
    sp->alpha = mkarr(app->use_gpu, 1, app->local_ext.volume);

    // set current solution so ICs and IO work properly
    sp->fcurr = sp->f0;
    sp->f_host = sp->f0;
    if (app->use_gpu) {
      sp->f_host = mkarr(false, meqn, app->local_ext.volume);
    }
  }

  // determine which directions are not periodic
  int num_periodic_dir = app->num_periodic_dir, is_np[3] = {1, 1, 1};
  for (int d = 0; d < num_periodic_dir; ++d) {
    is_np[app->periodic_dirs[d]] = 0;
  }

  for (int i = 0; i < 3; ++i) {
    sp->lower_bc[i] = 0;
    sp->upper_bc[i] = 0;
  }

  int nghost[3] = {2, 2, 2};
  for (int dir = 0; dir < app->ndim; ++dir) {
    if (is_np[dir]) {
      const enum gkyl_species_bc_type *bc;
      if (dir == 0) {
        bc = mom_sp->bcx;
      } else if (dir == 1) {
        bc = mom_sp->bcy;
      } else {
        bc = mom_sp->bcz;
      }

      wv_bc_func_t bc_lower_func;
      if (dir == 0) {
        bc_lower_func = mom_sp->bcx_func[0];
      } else if (dir == 1) {
        bc_lower_func = mom_sp->bcy_func[0];
      } else {
        bc_lower_func = mom_sp->bcz_func[0];
      }

      wv_bc_func_t bc_upper_func;
      if (dir == 0) {
        bc_upper_func = mom_sp->bcx_func[1];
      } else if (dir == 1) {
        bc_upper_func = mom_sp->bcy_func[1];
      } else {
        bc_upper_func = mom_sp->bcz_func[1];
      }

      sp->lower_bct[dir] = bc[0];
      sp->upper_bct[dir] = bc[1];

      if (app->use_gpu) {
        sp->lower_bc[dir] =
          species_bc_dev_new(app, mom_sp->equation, dir, GKYL_LOWER_EDGE, nghost, bc[0]);
        sp->upper_bc[dir] =
          species_bc_dev_new(app, mom_sp->equation, dir, GKYL_UPPER_EDGE, nghost, bc[1]);
        continue;
      }

      // lower BCs
      switch (bc[0]) {
        case GKYL_SPECIES_REFLECT:
          sp->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_LOWER_EDGE, nghost,
            mom_sp->equation->wall_bc_func, 0
          );
          break;

        case GKYL_SPECIES_NO_SLIP:
          sp->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_LOWER_EDGE, nghost,
            mom_sp->equation->no_slip_bc_func, 0
          );
          break;

        case GKYL_SPECIES_FUNC:
          sp->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_LOWER_EDGE, nghost, bc_lower_func,
            mom_sp->ctx
          );
          break;

        case GKYL_SPECIES_COPY:
        case GKYL_SPECIES_WEDGE: // wedge also uses bc_copy
          sp->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_LOWER_EDGE, nghost, bc_copy, 0
          );
          break;

        case GKYL_SPECIES_ABSORB:
          sp->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_LOWER_EDGE, nghost, bc_absorb, 0
          );
          break;

        case GKYL_SPECIES_SKIP:
          sp->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_LOWER_EDGE, nghost, bc_skip, 0
          );
          break;

        default:
          assert(false);
          break;
      }

      // upper BCs
      switch (bc[1]) {
        case GKYL_SPECIES_REFLECT:
          sp->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_UPPER_EDGE, nghost,
            mom_sp->equation->wall_bc_func, 0
          );
          break;

        case GKYL_SPECIES_NO_SLIP:
          sp->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_UPPER_EDGE, nghost,
            mom_sp->equation->no_slip_bc_func, 0
          );
          break;

        case GKYL_SPECIES_FUNC:
          sp->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_UPPER_EDGE, nghost, bc_upper_func,
            mom_sp->ctx
          );
          break;

        case GKYL_SPECIES_COPY:
        case GKYL_SPECIES_WEDGE:
          sp->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_UPPER_EDGE, nghost, bc_copy, 0
          );
          break;

        case GKYL_SPECIES_ABSORB:
          sp->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_UPPER_EDGE, nghost, bc_absorb, 0
          );
          break;

        case GKYL_SPECIES_SKIP:
          sp->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_UPPER_EDGE, nghost, bc_skip, 0
          );
          break;

        default:
          assert(false);
          break;
      }
    }
  }

  // allocate array for applied acceleration/forces for each species
  sp->app_accel = mkarr(app->use_gpu, 3, app->local_ext.volume);
  sp->app_accel_host = sp->app_accel;
  if (app->use_gpu) {
    sp->app_accel_host = mkarr(false, 3, app->local_ext.volume);
  }
  gkyl_array_clear(sp->app_accel, 0.0);
  sp->has_app_accel = false;
  sp->app_accel_evolve = false;
  if (mom_sp->app_accel) {
    sp->update_sources = true;
    sp->has_app_accel = true;
    if (mom_sp->app_accel_evolve) {
      sp->app_accel_evolve = mom_sp->app_accel_evolve;
    }
    sp->app_accel_proj = gkyl_fv_proj_new(
      &app->grid, 2, GKYL_MOM_APP_NUM_APPLIED_ACCELERATION, mom_sp->app_accel, mom_sp->app_accel_ctx
    );
  }

  sp->embed_mask = mkarr(app->use_gpu, 1, app->local_ext.volume);
  gkyl_array_clear(sp->embed_mask, 1.0);

  if (mom_sp->equation->embed_geo) {
    gkyl_wv_embed_geo_new_mask(
      mom_sp->equation->embed_geo, &app->grid, &app->local_ext, sp->embed_mask
    );
  }

  sp->nT_source = mkarr(app->use_gpu, 2, app->local_ext.volume);
  sp->nT_source_is_set = false;
  sp->proj_nT_source = 0;
  if (mom_sp->nT_source_func) {
    sp->update_sources = true;
    void *ctx = sp->ctx;
    if (mom_sp->nT_source_ctx) {
      ctx = mom_sp->nT_source_ctx;
    }

    sp->proj_nT_source =
      gkyl_fv_proj_new(&app->grid, 2, GKYL_MOM_APP_NUM_NT_SOURCE, mom_sp->nT_source_func, ctx);
    sp->nT_source_set_only_once = mom_sp->nT_source_set_only_once;
  }

  // allocate buffer for applying BCs (used for periodic BCs)
  long buff_sz = 0;
  // compute buffer size needed
  for (int d = 0; d < app->ndim; ++d) {
    long vol = app->skin_ghost.lower_skin[d].volume;
    buff_sz = buff_sz > vol ? buff_sz : vol;
  }
  sp->bc_buffer = mkarr(app->use_gpu, meqn, buff_sz);

  // Diagnostics need not have the same size as the evolved state (e.g. GR equations).
  sp->integ_q = gkyl_dynvec_new(GKYL_DOUBLE, mom_sp->equation->num_diag);

  sp->is_first_q_write_call = true;
}

// apply BCs to species
void
moment_species_apply_bc(
  gkyl_moment_app *app, double tcurr, const struct moment_species *sp, struct gkyl_array *f
)
{
  struct timespec wst = gkyl_wall_clock();

  int num_periodic_dir = app->num_periodic_dir, ndim = app->ndim, is_non_periodic[3] = {1, 1, 1};

  for (int d = 0; d < num_periodic_dir; ++d) {
    is_non_periodic[app->periodic_dirs[d]] = 0;
  }

  for (int d = 0; d < ndim; ++d) {
    if (is_non_periodic[d]) {
      // handle non-wedge BCs
      if (sp->lower_bct[d] != GKYL_SPECIES_WEDGE) {
        gkyl_wv_apply_bc_advance(sp->lower_bc[d], tcurr, &app->local, f);
      }
      if (sp->upper_bct[d] != GKYL_SPECIES_WEDGE) {
        gkyl_wv_apply_bc_advance(sp->upper_bc[d], tcurr, &app->local, f);
      }

      // wedge BCs for upper/lower must be handled in one shot
      if (sp->lower_bct[d] == GKYL_SPECIES_WEDGE) {
        moment_apply_wedge_bc(
          app, tcurr, &app->local, sp->bc_buffer, d, sp->lower_bc[d], sp->upper_bc[d], f
        );
      }
    }
  }

  // sync interior ghost cells
  gkyl_comm_array_sync(app->comm, &app->local, &app->local_ext, f);
  // sync periodic ghost cells
  gkyl_comm_array_per_sync(
    app->comm, &app->local, &app->local_ext, num_periodic_dir, app->periodic_dirs, f
  );

  app->stat.species_bc_tm += gkyl_time_diff_now_sec(wst);
}

// maximum stable time-step
double
moment_species_max_dt(const gkyl_moment_app *app, const struct moment_species *sp)
{
  double max_dt = DBL_MAX;
  if (sp->scheme_type == GKYL_MOMENT_WAVE_PROP) {
    for (int d = 0; d < app->ndim; ++d) {
      max_dt = fmin(max_dt, gkyl_wave_prop_max_dt(sp->slvr[d], &app->local, sp->f[0]));
    }
  } else if (sp->scheme_type == GKYL_MOMENT_MP) {
    max_dt = fmin(max_dt, gkyl_mp_scheme_max_dt(sp->mp_slvr, &app->local, sp->f0));
  } else if (sp->scheme_type == GKYL_MOMENT_KEP) {
    max_dt = fmin(max_dt, gkyl_kep_scheme_max_dt(sp->kep_slvr, &app->local, sp->f0));
  }
  return max_dt;
}

struct gkyl_update_status
moment_species_update(
  gkyl_moment_app *app, enum gkyl_moment_step_part part, struct moment_species *sp, double tcurr,
  double dt
)
{
  struct gkyl_wave_prop_status stat =
    moment_wave_prop_sweeps(app, part, tcurr, dt, sp->slvr, sp->embed_mask, sp->f, sp, 0);
  if (!stat.success) {
    return (struct gkyl_update_status){.success = false, .dt_suggested = stat.dt_suggested};
  }
  sp->fcurr = sp->f[part == GKYL_MOMENT_STEP_FIRST_HALF ? app->num_sweeps / 2 : 0];

  struct gkyl_wv_eqn *eqn = sp->equation;
  if (eqn->type == GKYL_EQN_MHD) {
    gkyl_wv_mhd_set_glm_ch(eqn, stat.max_speed);
  }
  if (app->update_mhd_source) {
    // app->mhd_source.slvr->glm_ch = max_speed;
    // gkyl_mhd_src_set_glm_ch(app->mhd_source.slvr, max_speed);
  }

  return (struct gkyl_update_status){.success = true, .dt_suggested = stat.dt_suggested};
}

// Compute RHS of moment equations
double
moment_species_rhs(
  gkyl_moment_app *app, struct moment_species *species, const struct gkyl_array *fin,
  struct gkyl_array *rhs
)
{
  struct timespec tm = gkyl_wall_clock();

  gkyl_array_clear(species->cflrate, 0.0);
  gkyl_array_clear(rhs, 0.0);

  if (app->scheme_type == GKYL_MOMENT_MP) {
    gkyl_mp_scheme_advance(
      species->mp_slvr, &app->local, fin, app->ql, app->qr, app->amdq, app->apdq, species->cflrate,
      species->embed_mask, rhs
    );
  } else {
    gkyl_kep_scheme_advance(
      species->kep_slvr, &app->local, fin, species->alpha, species->cflrate, rhs
    );
  }

  double omegaCfl[1];
  gkyl_array_reduce_range(omegaCfl, species->cflrate, GKYL_MAX, &(app->local));

  app->stat.species_rhs_tm += gkyl_time_diff_now_sec(tm);

  return app->cfl / omegaCfl[0];
}

// free species
void
moment_species_release(const gkyl_moment_app *app, const struct moment_species *sp)
{
  gkyl_wv_eqn_release(sp->equation);

  for (int d = 0; d < sp->ndim; ++d) {
    if (sp->lower_bc[d]) {
      gkyl_wv_apply_bc_release(sp->lower_bc[d]);
    }
    if (sp->upper_bc[d]) {
      gkyl_wv_apply_bc_release(sp->upper_bc[d]);
    }
  }

  if (sp->scheme_type == GKYL_MOMENT_WAVE_PROP) {
    for (int d = 0; d < sp->ndim; ++d) {
      gkyl_wave_prop_release(sp->slvr[d]);
    }

    gkyl_array_release(sp->fdup);
    for (int d = 0; d < sp->ndim + 1; ++d) {
      gkyl_array_release(sp->f[d]);
    }
    if (app->use_gpu) {
      gkyl_array_release(sp->f_host);
    }
  } else if (sp->scheme_type == GKYL_MOMENT_MP || sp->scheme_type == GKYL_MOMENT_KEP) {
    if (sp->scheme_type == GKYL_MOMENT_MP) {
      gkyl_mp_scheme_release(sp->mp_slvr);
    } else {
      gkyl_kep_scheme_release(sp->kep_slvr);
    }

    gkyl_array_release(sp->f0);
    gkyl_array_release(sp->f1);
    gkyl_array_release(sp->fnew);
    gkyl_array_release(sp->cflrate);
    gkyl_array_release(sp->alpha);
    if (app->use_gpu) {
      gkyl_array_release(sp->f_host);
    }
  }

  gkyl_array_release(sp->app_accel);
  if (sp->has_app_accel) {
    gkyl_fv_proj_release(sp->app_accel_proj);
  }
  if (app->use_gpu) {
    gkyl_array_release(sp->app_accel_host);
  }

  gkyl_array_release(sp->nT_source);
  if (sp->proj_nT_source) {
    gkyl_fv_proj_release(sp->proj_nT_source);
  }

  gkyl_array_release(sp->embed_mask);

  gkyl_array_release(sp->bc_buffer);

  gkyl_dynvec_release(sp->integ_q);
}

/** mhd_src functions */

void
mhd_src_init(
  const struct gkyl_moment_app *app, const struct gkyl_moment_species *sp, struct mhd_src *src
)
{
  double dxyz_min = DBL_MAX;
  for (int d = 0; d < app->grid.ndim; ++d) {
    double dx = app->grid.dx[d];
    dxyz_min = dx < dxyz_min ? dx : dxyz_min;
  }

  struct gkyl_mhd_src_inp src_inp = {
    .grid = &app->grid,
    .divergence_constraint = gkyl_wv_mhd_divergence_constraint(sp->equation),
    .glm_ch = gkyl_wv_mhd_glm_ch(sp->equation),
    .glm_alpha = gkyl_wv_mhd_glm_ch(sp->equation),
    .dxyz_min = dxyz_min,
  };

  src->slvr = gkyl_mhd_src_new(src_inp, &app->local_ext);
}

void
mhd_src_update(gkyl_moment_app *app, struct mhd_src *src, double tcurr, double dt)
{
  int i = 0; // mhd has only one 'species'
  struct gkyl_array *fluid = app->species[i].fcurr;

  if (app->species[i].app_accel_proj) {
    gkyl_fv_proj_advance(
      app->species[i].app_accel_proj, tcurr, &app->local, app->species[i].app_accel
    );
  }

  // FIXME presently needed for computing divB etc
  moment_species_apply_bc(app, tcurr, &app->species[i], fluid);

  gkyl_mhd_src_advance(src->slvr, dt, &app->local, fluid, app->species[i].app_accel);

  moment_species_apply_bc(app, tcurr, &app->species[i], fluid);
}

void
mhd_src_release(const struct mhd_src *src)
{
  gkyl_mhd_src_release(src->slvr);
}
