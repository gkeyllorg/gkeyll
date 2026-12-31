#include <gkyl_wv_gr_euler.h>
#include <gkyl_wv_gr_maxwell.h>
#include <gkyl_wv_gr_mhd.h>
#include <gkyl_wv_gr_ultra_rel_euler.h>
#include <gkyl_moment_priv.h>
#include <gkyl_util.h>
#include <gkyl_wv_euler.h>

// Check the walls of a general relativistic (Euler or MHD) species on the faces of the edges this rank
// holds (those of masked cells have no flux).
static void
moment_species_check_gr_walls(const struct gkyl_moment_app *app, const struct moment_species *sp)
{
  for (int d = 0; d < app->ndim; ++d) {
    for (int e = 0; e < 2; ++e) {
      enum gkyl_species_bc_type bct = e == 0 ? sp->lower_bct[d] : sp->upper_bct[d];
      int edge_idx = e == 0 ? app->global.lower[d] : app->global.upper[d];
      if (bct != GKYL_SPECIES_REFLECT && bct != GKYL_SPECIES_NO_SLIP) {
        continue;
      }
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &app->local);
      while (gkyl_range_iter_next(&iter)) {
        const double *mask =
          gkyl_array_cfetch(sp->embed_mask, gkyl_range_idx(&app->local_ext, iter.idx));
        if (iter.idx[d] != edge_idx || mask[0] < 0.0) {
          continue;
        }
        int idx[GKYL_MAX_DIM];
        gkyl_copy_int_arr(app->ndim, iter.idx, idx);
        idx[d] += e; // the upper face of a cell is the lower face of the next
        const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(app->geom, idx);
        const double *shift = cg->shift[d];
        // Fundamental: in the frame of the Eulerian observer the wall moves at shift/lenr along its
        // normal, which is below the speed of light only outside of the horizons.
        if (bct == GKYL_SPECIES_REFLECT && !(cg->lenr[d] > fabs(shift[0]))) {
          gkyl_exit("moment_species: a reflecting edge of a GR species is a wall at rest in "
                    "the coordinates of the spacetime, which must lie outside of the horizons.");
        }
        // Deferred, not fundamental: the gas at a no-slip wall has the velocity of the wall, with
        // the tangential parts of the shift, which the equation objects do not take.
        if (bct == GKYL_SPECIES_NO_SLIP &&
            (shift[0] != 0.0 || shift[1] != 0.0 || shift[2] != 0.0)) {
          gkyl_exit("moment_species: a no-slip edge of a GR species needs a spacetime "
                    "without a shift there (deferred, not fundamental).");
        }
      }
    }
  }
}

// Check the excision surface of a general relativistic (Euler or MHD) species for which it is a
// wall: the faces between a masked and a live cell this rank holds.
static void
moment_species_check_gr_excision_wall(
  const struct gkyl_moment_app *app, const struct moment_species *sp
)
{
  for (int d = 0; d < app->ndim; ++d) {
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &app->local_ext);
    while (gkyl_range_iter_next(&iter)) {
      if (iter.idx[d] == app->local_ext.lower[d]) {
        continue;
      }
      int idx_lo[GKYL_MAX_DIM];
      gkyl_copy_int_arr(app->ndim, iter.idx, idx_lo);
      idx_lo[d] -= 1;
      const double *mask_lo =
        gkyl_array_cfetch(sp->embed_mask, gkyl_range_idx(&app->local_ext, idx_lo));
      const double *mask_up =
        gkyl_array_cfetch(sp->embed_mask, gkyl_range_idx(&app->local_ext, iter.idx));
      if ((mask_lo[0] < 0.0) == (mask_up[0] < 0.0)) {
        continue;
      }
      // Fundamental: in the frame of the Eulerian observer the wall moves at shift/lenr along its
      // normal, which is below the speed of light only outside of the horizons.
      const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(app->geom, iter.idx);
      if (!(cg->lenr[d] > fabs(cg->shift[d][0]))) {
        gkyl_exit(
          "moment_species: the excision surface of a GR species for which it is a wall "
          "(GKYL_WV_EXCISION_REFLECT) is at rest in the coordinates of the spacetime, and must "
          "lie outside of the horizons."
        );
      }
    }
  }
}

enum gkyl_wv_excision_bc
moment_species_excision_bc(const struct gkyl_wv_eqn *eqn)
{
  if (eqn->type == GKYL_EQN_GR_EULER) {
    return gkyl_wv_gr_euler_excision_bc(eqn);
  }
  if (eqn->type == GKYL_EQN_GR_ULTRA_REL_EULER) {
    return gkyl_wv_gr_ultra_rel_euler_excision_bc(eqn);
  }
  if (eqn->type == GKYL_EQN_GR_MAXWELL) {
    return gkyl_wv_gr_maxwell_excision_bc(eqn);
  }
  if (eqn->type == GKYL_EQN_GR_MHD) {
    return gkyl_wv_gr_mhd_excision_bc(eqn);
  }
  return GKYL_WV_EXCISION_COPY;
}

// initialize species
void
moment_species_init(
  const struct gkyl_moment *mom, const struct gkyl_moment_species *mom_sp,
  struct gkyl_moment_app *app, struct moment_species *sp
)
{
  // The state of the Einstein equations is that of the spacetime, whose object holds the source of
  // its equation object.
  enum gkyl_eqn_type eqn_type = mom_sp->equation->type;
  if (eqn_type == GKYL_EQN_VACUUM_EINSTEIN || eqn_type == GKYL_EQN_VACUUM_EINSTEIN_CONFORMAL ||
      mom_sp->proj_id == GKYL_PROJ_GR_SPACETIME) {
    gkyl_exit("moment_species: the state of the Einstein equations is that of an evolved "
              "spacetime (spacetime.evolve), not of a species.");
  }

  sp->ndim = mom->ndim;
  strcpy(sp->name, mom_sp->name);
  sp->charge = mom_sp->charge;
  sp->mass = mom_sp->mass;
  sp->is_static = mom_sp->is_static;
  sp->ctx = mom_sp->ctx;
  sp->init = mom_sp->init;
  sp->stationary = 0;
  if (mom_sp->proj_id == GKYL_PROJ_GR_STATIONARY) {
    bool is_gr_eqn = eqn_type == GKYL_EQN_GR_EULER || eqn_type == GKYL_EQN_GR_ULTRA_REL_EULER ||
                     eqn_type == GKYL_EQN_GR_MHD || eqn_type == GKYL_EQN_GR_MAXWELL;
    if (!is_gr_eqn || !app->spacetime.metric) {
      gkyl_exit("moment_species: a stationary state (GKYL_PROJ_GR_STATIONARY) is the initial "
                "condition of a species of the general relativistic Euler, MHD or Maxwell "
                "equations on a spacetime.");
    }
    // The conserved state of the species, sqrt(gamma) times it, as an init function gives it.
    struct gkyl_gr_stationary_inp inp = mom_sp->stationary;
    inp.chart_ctx = (struct gkyl_chart_metric_ctx){
      .chart = GKYL_CHART_CART,
      .ndim = mom->ndim,
      .spacetime = app->spacetime.metric,
    };
    sp->stationary = gkyl_gr_stationary_cons_new(&inp, mom_sp->equation);
    // Excised cells may lie where the state does not exist.
    sp->init = app->spacetime.use_excision ? gkyl_gr_stationary_cons_eval_excised :
                                             gkyl_gr_stationary_cons_eval;
    sp->ctx = sp->stationary;
  }
  moment_phys_func_init(app, sp->init, sp->ctx, &sp->init_func);

  sp->eqn_type = mom_sp->equation->type;
  sp->num_equations = mom_sp->equation->num_equations;
  sp->equation = gkyl_wv_eqn_acquire(mom_sp->equation);

  // Do we need to update source terms for this fluid?
  // Sources can be electromagnetic fields, closure-related, applied accelerations
  // volume expansion, reactivity, etc.
  sp->update_sources = false;
  if (app->has_field) {
    sp->update_sources = true;
  }

  sp->k0 = 0.0;
  sp->has_grad_closure = false;
  sp->has_nn_closure = false;
  if (mom_sp->equation->type == GKYL_EQN_TEN_MOMENT) {
    sp->update_sources = true;
    sp->k0 = gkyl_wv_ten_moment_k0(mom_sp->equation);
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

  sp->scheme_type = mom->scheme_type;

  // choose default limiter
  enum gkyl_wave_limiter limiter = mom_sp->limiter == 0 ? GKYL_MONOTONIZED_CENTERED :
                                                          mom_sp->limiter;

  enum gkyl_wave_split_type split_type = mom_sp->split_type;

  int ndim = mom->ndim;
  int meqn = sp->num_equations;

  if (sp->scheme_type == GKYL_MOMENT_WAVE_PROP) {
    if (app->is_geom_varying && !mom_sp->equation->char_parts_func &&
        !mom_sp->equation->flux_jac_vec_func) {
      gkyl_exit(
        "moment_species: on a map or a spacetime (geometry.mapc2p, spacetime.metric) the "
        "wave-propagation scheme needs the characteristic fields of the equations of the "
        "species (char_parts_func or flux_jac_vec_func), which this equation object does not give."
      );
    }
    // create updaters for each directional update
    const struct gkyl_moment_species_bcs *edge_bcs[3] = {&mom_sp->bcx, &mom_sp->bcy, &mom_sp->bcz};
    for (int d = 0; d < ndim; ++d) {
      // The two edges of a direction are the same faces if it is periodic or a wedge.
      bool is_periodic = app->topology[d].lower == GKYL_TOPOLOGY_PERIODIC ||
                         app->topology[d].lower == GKYL_TOPOLOGY_WEDGE;
      // The ghost cells of a wall hold the mirror image of the cells. A wall is on a physical
      // edge; on a mirror edge the geometry beyond the edge is the mirror image too.
      enum gkyl_species_bc_type bc_lo = edge_bcs[d]->lower.type, bc_up = edge_bcs[d]->upper.type;
      bool is_physical_lo = app->topology[d].lower == GKYL_TOPOLOGY_PHYSICAL;
      bool is_physical_up = app->topology[d].upper == GKYL_TOPOLOGY_PHYSICAL;
      bool is_wall_lo = is_physical_lo &&
                        (bc_lo == GKYL_SPECIES_REFLECT || bc_lo == GKYL_SPECIES_NO_SLIP);
      bool is_wall_up = is_physical_up &&
                        (bc_up == GKYL_SPECIES_REFLECT || bc_up == GKYL_SPECIES_NO_SLIP);
      struct gkyl_wave_prop_inp slvr_inp = {
        .grid = &app->grid,
        .update_range = &app->local,
        .update_range_ext = &app->local_ext,
        .num_periodic_dir = is_periodic ? 1 : 0,
        .periodic_dirs = {d},
        .equation = mom_sp->equation,
        .split_type = split_type,
        .limiter = limiter,
        .num_up_dirs = app->is_dir_skipped[d] ? 0 : 1,
        .force_low_order_flux = mom_sp->force_low_order_flux,
        .check_inv_domain = true,
        .update_dirs = {d},
        .cfl = app->cfl,
        .is_geom_varying = app->is_geom_varying,
        .geom = app->geom,
        .comm = app->comm,
      };
      slvr_inp.is_wall_edge[d][0] = is_wall_lo;
      slvr_inp.is_wall_edge[d][1] = is_wall_up;
      slvr_inp.is_physical_edge[d][0] = is_physical_lo;
      slvr_inp.is_physical_edge[d][1] = is_physical_up;
      sp->slvr[d] = gkyl_wave_prop_new(&slvr_inp);
    }

    sp->fdup = mkarr(false, meqn, app->local_ext.volume);
    // allocate arrays
    for (int d = 0; d < ndim + 1; ++d) {
      sp->f[d] = mkarr(false, meqn, app->local_ext.volume);
    }

    // set current solution so ICs and IO work properly
    sp->fcurr = sp->f[0];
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
    sp->f0 = mkarr(false, meqn, app->local_ext.volume);
    sp->f1 = mkarr(false, meqn, app->local_ext.volume);
    sp->fnew = mkarr(false, meqn, app->local_ext.volume);
    sp->cflrate = mkarr(false, 1, app->local_ext.volume);
    sp->alpha = mkarr(false, 1, app->local_ext.volume);

    // set current solution so ICs and IO work properly
    sp->fcurr = sp->f0;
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

  // Boundary conditions of every edge: those the species gives on the physical and mirror edges,
  // checked against the topology, and those the topology sets on the other edges.
  const struct gkyl_moment_species_bcs *bcs[3] = {&mom_sp->bcx, &mom_sp->bcy, &mom_sp->bcz};
  enum gkyl_species_bc_type edge_bc[3][2];
  for (int dir = 0; dir < app->ndim; ++dir) {
    edge_bc[dir][0] =
      gkyl_app_topology_species_bc(mom_sp->name, app->topology, dir, 0, bcs[dir]->lower.type);
    edge_bc[dir][1] =
      gkyl_app_topology_species_bc(mom_sp->name, app->topology, dir, 1, bcs[dir]->upper.type);
    // Deferred, not fundamental: the image of a state in a no-slip wall is not its mirror image,
    // and on a grid whose lines curve along the edge the second-order correction of the face of
    // the edge then carries mass and energy, unless it is restricted to the momentum.
    for (int e = 0; e < 2; ++e) {
      if (gkyl_app_topology_edge(app->topology, dir, e) == GKYL_TOPOLOGY_MIRROR &&
          edge_bc[dir][e] == GKYL_SPECIES_NO_SLIP) {
        gkyl_exit("moment_species: a mirror edge (GKYL_TOPOLOGY_MIRROR) takes a reflecting wall "
                  "(GKYL_SPECIES_REFLECT); a no-slip wall goes on a physical edge (deferred, not "
                  "fundamental).");
      }
    }
  }

  int nghost[3] = {2, 2, 2};
  for (int dir = 0; dir < app->ndim; ++dir) {
    if (is_np[dir]) {
      const enum gkyl_species_bc_type *bc = edge_bc[dir];
      wv_bc_func_t bc_lower_func = bcs[dir]->lower.func;
      wv_bc_func_t bc_upper_func = bcs[dir]->upper.func;

      sp->lower_bct[dir] = bc[0];
      sp->upper_bct[dir] = bc[1];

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
        case GKYL_SPECIES_FIXED_FUNC: // ghost cells are set from the fixed state afterwards
        case GKYL_SPECIES_WEDGE: // wedge also uses bc_copy
          sp->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_LOWER_EDGE, nghost, bc_copy, 0
          );
          break;

        case GKYL_SPECIES_SKIP:
          sp->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_LOWER_EDGE, nghost, bc_skip, 0
          );
          break;

        default:
          gkyl_exit("moment_species: the edges of a species take copy, reflect, no-slip, function, "
                    "fixed-function, skip or wedge boundary conditions.");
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
        case GKYL_SPECIES_FIXED_FUNC: // ghost cells are set from the fixed state afterwards
        case GKYL_SPECIES_WEDGE:
          sp->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_UPPER_EDGE, nghost, bc_copy, 0
          );
          break;

        case GKYL_SPECIES_SKIP:
          sp->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, mom_sp->equation, app->geom, dir, GKYL_UPPER_EDGE, nghost, bc_skip, 0
          );
          break;

        default:
          gkyl_exit("moment_species: the edges of a species take copy, reflect, no-slip, function, "
                    "fixed-function, skip or wedge boundary conditions.");
          break;
      }
    }
  }

  // allocate array for applied acceleration/forces for each species
  sp->app_accel = mkarr(false, 3, app->local_ext.volume);
  gkyl_array_clear(sp->app_accel, 0.0);
  sp->has_app_accel = false;
  sp->app_accel_evolve = false;
  if (mom_sp->app_accel) {
    sp->update_sources = true;
    sp->has_app_accel = true;
    if (mom_sp->app_accel_evolve) {
      sp->app_accel_evolve = mom_sp->app_accel_evolve;
    }
    moment_phys_func_init(app, mom_sp->app_accel, mom_sp->app_accel_ctx, &sp->app_accel_func);
    sp->app_accel_proj = gkyl_fv_proj_new(
      &app->grid, 2, GKYL_MOM_APP_NUM_APPLIED_ACCELERATION, sp->app_accel_func.eval,
      sp->app_accel_func.eval_ctx
    );
  }

  sp->embed_mask = mkarr(false, 1, app->local_ext.volume);
  gkyl_array_clear(sp->embed_mask, 1.0);

  if (mom_sp->equation->embed_geo) {
    moment_embed_mask(app, mom_sp->equation->embed_geo, sp->embed_mask);
  }

  // Cells whose centre lies in the excision region of the spacetime are masked.
  if (app->spacetime.metric && app->spacetime.use_excision) {
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &app->local_ext);
    while (gkyl_range_iter_next(&iter)) {
      double xc[GKYL_MAX_CDIM] = {0.0}, xp[GKYL_MAX_CDIM] = {0.0};
      gkyl_rect_grid_cell_center(&app->grid, iter.idx, xc);
      for (int i = 0; i < app->ndim; ++i) {
        xp[i] = xc[i];
      }
      if (app->has_mapc2p) {
        app->mapc2p(0.0, xc, xp, app->c2p_ctx);
      }
      for (int i = app->ndim; i < GKYL_MAX_CDIM; ++i) {
        xp[i] = 0.0;
      }
      bool in_excision_region;
      app->spacetime.metric->excision_region_func(
        app->spacetime.metric, 0.0, xp[0], xp[1], xp[2], &in_excision_region
      );
      if (in_excision_region) {
        double *mask = gkyl_array_fetch(sp->embed_mask, gkyl_range_idx(&app->local_ext, iter.idx));
        mask[0] = -1.0;
      }
    }
  }

  if (mom_sp->equation->type == GKYL_EQN_GR_EULER ||
      mom_sp->equation->type == GKYL_EQN_GR_ULTRA_REL_EULER ||
      mom_sp->equation->type == GKYL_EQN_GR_MHD) {
    moment_species_check_gr_walls(app, sp);
    if (moment_species_excision_bc(mom_sp->equation) == GKYL_WV_EXCISION_REFLECT) {
      moment_species_check_gr_excision_wall(app, sp);
    }
  }

  // State held in the ghost cells of the edges with a fixed boundary condition: the initial
  // condition of the species there (set when the initial condition is applied).
  sp->fixed_bc_state = 0;
  for (int d = 0; d < app->ndim; ++d) {
    if (sp->lower_bct[d] == GKYL_SPECIES_FIXED_FUNC ||
        sp->upper_bct[d] == GKYL_SPECIES_FIXED_FUNC) {
      sp->fixed_bc_state = sp->fixed_bc_state ? sp->fixed_bc_state :
                                                mkarr(false, meqn, app->local_ext.volume);
    }
  }

  // A general relativistic Euler species takes its geometric source from the spacetime of the app.
  sp->gr_euler_source = 0;
  if (app->spacetime.metric && (mom_sp->equation->type == GKYL_EQN_GR_EULER ||
                                mom_sp->equation->type == GKYL_EQN_GR_ULTRA_REL_EULER)) {
    sp->gr_euler_source = gkyl_gr_euler_source_inew(&(struct gkyl_gr_euler_source_inp){
      .grid = &app->grid,
      .range = &app->local,
      .range_ext = &app->local_ext,
      .equation = mom_sp->equation,
      .spacetime = app->spacetime.metric,
      .mapc2p = app->mapc2p,
      .c2p_ctx = app->c2p_ctx,
      .mask = sp->embed_mask,
    });
  }

  // A general relativistic MHD species takes its geometric source from the spacetime of the app.
  sp->glm_ch_next = 0.0;
  sp->gr_mhd_source = 0;
  if (app->spacetime.metric && mom_sp->equation->type == GKYL_EQN_GR_MHD) {
    sp->gr_mhd_source = gkyl_gr_mhd_source_inew(&(struct gkyl_gr_mhd_source_inp){
      .grid = &app->grid,
      .range = &app->local,
      .range_ext = &app->local_ext,
      .equation = mom_sp->equation,
      .spacetime = app->spacetime.metric,
      .mask = sp->embed_mask,
    });
  }

  sp->nT_source = mkarr(false, 2, app->local_ext.volume);
  sp->nT_source_is_set = false;
  sp->proj_nT_source = 0;
  if (mom_sp->nT_source_func) {
    sp->update_sources = true;
    void *ctx = sp->ctx;
    if (mom_sp->nT_source_ctx) {
      ctx = mom_sp->nT_source_ctx;
    }

    moment_phys_func_init(app, mom_sp->nT_source_func, ctx, &sp->nT_source_func);
    sp->proj_nT_source = gkyl_fv_proj_new(
      &app->grid, 2, GKYL_MOM_APP_NUM_NT_SOURCE, sp->nT_source_func.eval,
      sp->nT_source_func.eval_ctx
    );
    sp->nT_source_set_only_once = mom_sp->nT_source_set_only_once;
  }

  // allocate buffer for applying BCs (used for periodic BCs)
  long buff_sz = 0;
  // compute buffer size needed
  for (int d = 0; d < app->ndim; ++d) {
    long vol = app->skin_ghost.lower_skin[d].volume;
    buff_sz = buff_sz > vol ? buff_sz : vol;
  }
  sp->bc_buffer = mkarr(false, meqn, buff_sz);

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
      // Edges with a fixed boundary condition hold their fixed state.
      if (sp->lower_bct[d] == GKYL_SPECIES_FIXED_FUNC) {
        gkyl_array_copy_range(f, sp->fixed_bc_state, &app->skin_ghost.lower_ghost[d]);
      }
      if (sp->upper_bct[d] == GKYL_SPECIES_FIXED_FUNC) {
        gkyl_array_copy_range(f, sp->fixed_bc_state, &app->skin_ghost.upper_ghost[d]);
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

// largest speed of the equation over the local cells, reduced over the ranks (for an equation of
// flat space, whose speed does not depend on the face: it is given the lower face of the cell
// along the first direction)
double
moment_species_max_speed(
  const gkyl_moment_app *app, const struct moment_species *sp, const struct gkyl_array *f
)
{
  double max_speed = 0.0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local);
  while (gkyl_range_iter_next(&iter)) {
    const double *q = gkyl_array_cfetch(f, gkyl_range_idx(&app->local, iter.idx));
    max_speed = fmax(
      max_speed, gkyl_wv_eqn_max_speed(sp->equation, gkyl_wave_geom_get(app->geom, iter.idx), 0, q)
    );
  }
  double max_speed_global = max_speed;
  gkyl_comm_allreduce(app->comm, GKYL_DOUBLE, GKYL_MAX, 1, &max_speed, &max_speed_global);
  return max_speed_global;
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

void
moment_species_glm_ch_start(const gkyl_moment_app *app, struct moment_species *sp)
{
  struct gkyl_wv_eqn *eqn = sp->equation;
  if (!(gkyl_wv_eqn_is_mhd(eqn) && gkyl_wv_mhd_glm_ch_is_adaptive(eqn))) {
    return;
  }
  double ch = sp->glm_ch_next;
  if (ch == 0.0) {
    // Before the first step: the bound of the largest MHD speed of the state (in GR, the speed of
    // light, the bound of the speeds in the frame of the Eulerian observer, in which c_h is
    // measured; the speeds of max_speed_func are through a face).
    ch = eqn->type == GKYL_EQN_GR_MHD ? 1.0 : moment_species_max_speed(app, sp, sp->f[0]);
  }
  gkyl_wv_mhd_set_glm_ch(eqn, ch);
}

struct gkyl_update_status
moment_species_update(
  gkyl_moment_app *app, enum gkyl_moment_step_part part, struct moment_species *sp, double tcurr,
  double dt
)
{
  struct gkyl_wave_prop_status stat =
    moment_wave_prop_sweeps(app, part, tcurr, dt, sp->slvr, sp->embed_mask, sp->f, sp, 0, 0);
  sp->fcurr = sp->f[part == GKYL_MOMENT_STEP_FIRST_HALF ? app->num_sweeps / 2 : 0];

  struct gkyl_wv_eqn *eqn = sp->equation;
  if (stat.success && gkyl_wv_eqn_is_mhd(eqn) && gkyl_wv_mhd_glm_ch_is_adaptive(eqn)) {
    // c_h of the next step: the largest MHD speed of this step (the speed of the GLM waves is not
    // in max_speed, so c_h follows the flow down as well as up); set at the start of that step.
    bool is_step_start = part != GKYL_MOMENT_STEP_SECOND_HALF;
    sp->glm_ch_next = is_step_start ? stat.max_speed : fmax(sp->glm_ch_next, stat.max_speed);
  }

  return (struct gkyl_update_status){.success = stat.success, .dt_suggested = stat.dt_suggested};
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
moment_species_release(const struct moment_species *sp)
{
  gkyl_wv_eqn_release(sp->equation);
  if (sp->stationary) {
    gkyl_gr_stationary_cons_release(sp->stationary);
  }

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
  }

  gkyl_array_release(sp->app_accel);
  if (sp->has_app_accel) {
    gkyl_fv_proj_release(sp->app_accel_proj);
  }

  gkyl_array_release(sp->nT_source);
  if (sp->proj_nT_source) {
    gkyl_fv_proj_release(sp->proj_nT_source);
  }

  gkyl_array_release(sp->embed_mask);
  if (sp->gr_euler_source) {
    gkyl_gr_euler_source_release(sp->gr_euler_source);
  }
  if (sp->gr_mhd_source) {
    gkyl_gr_mhd_source_release(sp->gr_mhd_source);
  }
  if (sp->fixed_bc_state) {
    gkyl_array_release(sp->fixed_bc_state);
  }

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
    dxyz_min = fmin(dxyz_min, app->grid.dx[d]);
  }
  // The source of the equation object damps psi over the smallest cell spacing.
  gkyl_wv_mhd_set_glm_dx_damp(sp->equation, dxyz_min);
  src->slvr = gkyl_wv_eqn_src_inew(&(struct gkyl_wv_eqn_src_inp){.equation = sp->equation});
}

void
mhd_src_update(gkyl_moment_app *app, struct mhd_src *src, double tout, double dt)
{
  struct moment_species *sp = &app->species[0]; // mhd has only one 'species'
  gkyl_wv_eqn_src_advance(src->slvr, dt, &app->local, sp->fcurr);
  moment_species_apply_bc(app, tout, sp, sp->fcurr);
}

void
mhd_src_release(const struct mhd_src *src)
{
  gkyl_wv_eqn_src_release(src->slvr);
}
