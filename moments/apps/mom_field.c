#include <gkyl_moment_priv.h>

// initialize field
void
moment_field_init(
  const struct gkyl_moment *mom, const struct gkyl_moment_field *mom_fld,
  struct gkyl_moment_app *app, struct moment_field *fld
)
{
  fld->ndim = mom->ndim;
  double epsilon0 = fld->epsilon0 = mom_fld->epsilon0;
  double mu0 = fld->mu0 = mom_fld->mu0;
  bool is_static = fld->is_static = mom_fld->is_static;

  fld->ctx = mom_fld->ctx;
  fld->init = mom_fld->init;
  moment_phys_func_init(app, fld->init, fld->ctx, &fld->init_func);

  fld->scheme_type = mom->scheme_type;

  // choose default limiter
  enum gkyl_wave_limiter limiter = mom_fld->limiter == 0 ? GKYL_MONOTONIZED_CENTERED :
                                                           mom_fld->limiter;

  double c = 1 / sqrt(epsilon0 * mu0);
  struct gkyl_wv_eqn *maxwell = gkyl_wv_maxwell_inew(&(struct gkyl_wv_maxwell_inp){
    .c = c,
    .e_fact = mom_fld->elc_error_speed_fact,
    .b_fact = mom_fld->mag_error_speed_fact,
    .rp_type = GKYL_MAXWELL_FRAME_RP_ROE,
    .embed_geo = mom_fld->embed_geo,
    .use_gpu = false,
  });

  fld->maxwell = gkyl_wv_eqn_acquire(maxwell);

  int ndim = mom->ndim;

  if (fld->scheme_type == GKYL_MOMENT_WAVE_PROP) {
    if (app->is_geom_varying && !maxwell->char_parts_func && !maxwell->flux_jac_vec_func) {
      gkyl_exit(
        "moment_field: on a map or a spacetime (geometry.mapc2p, spacetime.metric) the "
        "wave-propagation scheme needs the characteristic fields of the equations of the "
        "field (char_parts_func or flux_jac_vec_func), which this equation object does not give."
      );
    }
    // create updaters for each directional update
    const struct gkyl_moment_field_bcs *edge_bcs[3] = {&mom_fld->bcx, &mom_fld->bcy, &mom_fld->bcz};
    for (int d = 0; d < ndim; ++d) {
      struct gkyl_wave_prop_inp slvr_inp = {
        .grid = &app->grid,
        .update_range = &app->local,
        .update_range_ext = &app->local_ext,
        .equation = maxwell,
        .split_type = GKYL_WAVE_QWAVE, // q-waves is fine for linear systems
        .limiter = limiter,
        .num_up_dirs = app->is_dir_skipped[d] ? 0 : 1,
        .update_dirs = {d},
        .check_inv_domain = false,
        .cfl = app->cfl,
        .is_geom_varying = app->is_geom_varying,
        .geom = app->geom,
        .comm = app->comm,
      };
      // The ghost cells of a perfectly conducting or symmetry wall hold the mirror image of the
      // cells. A wall is on a physical edge; on a mirror edge the geometry beyond the edge is the
      // mirror image too.
      enum gkyl_field_bc_type bc_lo = edge_bcs[d]->lower.type, bc_up = edge_bcs[d]->upper.type;
      bool is_physical_lo = app->topology[d].lower == GKYL_TOPOLOGY_PHYSICAL;
      bool is_physical_up = app->topology[d].upper == GKYL_TOPOLOGY_PHYSICAL;
      slvr_inp.is_wall_edge[d][0] = is_physical_lo &&
                                    (bc_lo == GKYL_FIELD_PEC_WALL || bc_lo == GKYL_FIELD_SYM_WALL);
      slvr_inp.is_wall_edge[d][1] = is_physical_up &&
                                    (bc_up == GKYL_FIELD_PEC_WALL || bc_up == GKYL_FIELD_SYM_WALL);
      slvr_inp.is_physical_edge[d][0] = is_physical_lo;
      slvr_inp.is_physical_edge[d][1] = is_physical_up;
      fld->slvr[d] = gkyl_wave_prop_new(&slvr_inp);
    }

    // allocate arrays
    fld->fdup = mkarr(false, 8, app->local_ext.volume);
    for (int d = 0; d < ndim + 1; ++d) {
      fld->f[d] = mkarr(false, 8, app->local_ext.volume);
    }

    // set current solution so ICs and IO work properly
    fld->fcurr = fld->f[0];
  } else if (fld->scheme_type == GKYL_MOMENT_MP || fld->scheme_type == GKYL_MOMENT_KEP) {
    // NOTE: there is no KEP scheme for Maxwell, and we simply use MP scheme instead

    // determine directions to update
    int num_up_dirs = 0, update_dirs[GKYL_MAX_CDIM] = {0};
    for (int d = 0; d < ndim; ++d) {
      if (!app->is_dir_skipped[d]) {
        update_dirs[num_up_dirs] = d;
        num_up_dirs += 1;
      }
    }

    // choose U3 as field reconstruction if using KEP
    enum gkyl_mp_recon mp_recon = fld->scheme_type == GKYL_MOMENT_KEP ? GKYL_MP_U3 : app->mp_recon;

    // single MP updater updates all directions
    fld->mp_slvr = gkyl_mp_scheme_new(&(struct gkyl_mp_scheme_inp){
      .grid = &app->grid,
      .equation = maxwell,
      .mp_recon = mp_recon,
      .skip_mp_limiter = mom->skip_mp_limiter,
      .num_up_dirs = num_up_dirs,
      .update_dirs = {update_dirs[0], update_dirs[1], update_dirs[2]},
      .cfl = app->cfl,
      .geom = app->geom,
    });

    // allocate arrays
    fld->f0 = mkarr(false, 8, app->local_ext.volume);
    fld->f1 = mkarr(false, 8, app->local_ext.volume);
    fld->fnew = mkarr(false, 8, app->local_ext.volume);
    fld->cflrate = mkarr(false, 1, app->local_ext.volume);

    // set current solution so ICs and IO work properly
    fld->fcurr = fld->f0;
  }

  // determine which directions are not periodic
  int num_periodic_dir = app->num_periodic_dir, is_np[3] = {1, 1, 1};
  for (int d = 0; d < num_periodic_dir; ++d) {
    is_np[app->periodic_dirs[d]] = 0;
  }

  for (int i = 0; i < 3; ++i) {
    fld->lower_bc[i] = 0;
    fld->upper_bc[i] = 0;
  }

  // Boundary conditions of every edge: those the field gives on the physical edges, checked
  // against the topology, and those the topology sets on the other edges. Without a field every
  // edge copies.
  const struct gkyl_moment_field_bcs *bcs[3] = {&mom_fld->bcx, &mom_fld->bcy, &mom_fld->bcz};
  enum gkyl_field_bc_type edge_bc[3][2];
  for (int dir = 0; dir < app->ndim; ++dir) {
    edge_bc[dir][0] = edge_bc[dir][1] = GKYL_FIELD_COPY;
    if (app->has_field) {
      edge_bc[dir][0] =
        gkyl_app_topology_field_bc("field", app->topology, dir, 0, bcs[dir]->lower.type);
      edge_bc[dir][1] =
        gkyl_app_topology_field_bc("field", app->topology, dir, 1, bcs[dir]->upper.type);
    }
  }

  int nghost[3] = {2, 2, 2};
  for (int dir = 0; dir < app->ndim; ++dir) {
    if (is_np[dir]) {
      const enum gkyl_field_bc_type *bc = edge_bc[dir];
      wv_bc_func_t bc_lower_func = bcs[dir]->lower.func;
      wv_bc_func_t bc_upper_func = bcs[dir]->upper.func;

      fld->lower_bct[dir] = bc[0];
      fld->upper_bct[dir] = bc[1];

      switch (bc[0]) {
        case GKYL_FIELD_PEC_WALL:
          fld->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_LOWER_EDGE, nghost, maxwell->wall_bc_func, 0
          );
          break;

        case GKYL_FIELD_SYM_WALL:
          fld->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_LOWER_EDGE, nghost,
            gkyl_wv_maxwell_sym_wall_bc, 0
          );
          break;

        case GKYL_FIELD_FUNC:
          fld->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_LOWER_EDGE, nghost, bc_lower_func,
            mom_fld->ctx
          );
          break;

        case GKYL_FIELD_ABSORB:
          fld->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_LOWER_EDGE, nghost,
            gkyl_wv_maxwell_absorb_lower_bc, 0
          );
          break;

        case GKYL_FIELD_COPY:
        case GKYL_FIELD_WEDGE:
          fld->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_LOWER_EDGE, nghost, bc_copy, 0
          );
          break;

        case GKYL_FIELD_SKIP:
          fld->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_LOWER_EDGE, nghost, bc_skip, 0
          );
          break;

        default:
          assert(false);
          break;
      }

      switch (bc[1]) {
        case GKYL_FIELD_PEC_WALL:
          fld->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_UPPER_EDGE, nghost, maxwell->wall_bc_func, 0
          );
          break;

        case GKYL_FIELD_SYM_WALL:
          fld->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_UPPER_EDGE, nghost,
            gkyl_wv_maxwell_sym_wall_bc, 0
          );
          break;

        case GKYL_FIELD_FUNC:
          fld->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_UPPER_EDGE, nghost, bc_upper_func,
            mom_fld->ctx
          );
          break;

        case GKYL_FIELD_ABSORB:
          fld->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_UPPER_EDGE, nghost,
            gkyl_wv_maxwell_absorb_upper_bc, 0
          );
          break;

        case GKYL_FIELD_COPY:
        case GKYL_FIELD_WEDGE:
          fld->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_UPPER_EDGE, nghost, bc_copy, 0
          );
          break;

        case GKYL_FIELD_SKIP:
          fld->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_UPPER_EDGE, nghost, bc_skip, 0
          );
          break;

        default:
          assert(false);
          break;
      }
    }
  }

  fld->use_explicit_em_coupling = mom_fld->use_explicit_em_coupling;

  fld->embed_mask = mkarr(false, 1, app->local_ext.volume);
  gkyl_array_clear(fld->embed_mask, 1.0);

  if (maxwell->embed_geo) {
    moment_embed_mask(app, maxwell->embed_geo, fld->embed_mask);
  }

  fld->ext_em = mkarr(false, 6, app->local_ext.volume);
  gkyl_array_clear(fld->ext_em, 0.0);
  fld->has_ext_em = false;
  fld->ext_em_evolve = false;
  fld->t_ramp_E = mom_fld->t_ramp_E ? mom_fld->t_ramp_E : 0.0;
  // setup external electromagnetic field
  if (mom_fld->ext_em) {
    fld->has_ext_em = true;
    // Only set the external field to evolve if a user asks for
    // dynamic external field and t_ramp_E = 0.0, otherwise
    // we project the external field once and any variation
    // in time is encoded linearly in t_ramp_E.
    if (mom_fld->ext_em_evolve && mom_fld->t_ramp_E == 0.0) {
      fld->ext_em_evolve = mom_fld->ext_em_evolve;
    }
    moment_phys_func_init(app, mom_fld->ext_em, mom_fld->ext_em_ctx, &fld->ext_em_func);
    fld->ext_em_proj = gkyl_fv_proj_new(
      &app->grid, 2, GKYL_MOM_APP_NUM_EXT_EM, fld->ext_em_func.eval, fld->ext_em_func.eval_ctx
    );
  }

  fld->app_current = mkarr(false, 3, app->local_ext.volume);
  gkyl_array_clear(fld->app_current, 0.0);
  if (mom_fld->use_explicit_em_coupling) {
    fld->app_current1 = mkarr(false, 3, app->local_ext.volume);
    gkyl_array_clear(fld->app_current1, 0.0);
    fld->app_current2 = mkarr(false, 3, app->local_ext.volume);
    gkyl_array_clear(fld->app_current2, 0.0);
  }
  fld->has_app_current = false;
  fld->app_current_evolve = false;
  if (mom_fld->app_current) {
    fld->has_app_current = true;
    // Only set the applied current to evolve if a user asks for
    // dynamic applied current and t_ramp_curr = 0.0, otherwise
    // we project the applied current once and any variation
    // in time is encoded linearly in t_ramp_curr.
    if (mom_fld->app_current_evolve && mom_fld->t_ramp_curr == 0.0) {
      fld->app_current_evolve = mom_fld->app_current_evolve;
    }
    moment_phys_func_init(
      app, mom_fld->app_current, mom_fld->app_current_ctx, &fld->app_current_func
    );
    fld->app_current_proj = gkyl_fv_proj_new(
      &app->grid, 2, GKYL_MOM_APP_NUM_APPLIED_CURRENT, fld->app_current_func.eval,
      fld->app_current_func.eval_ctx
    );
  }

  fld->has_volume_sources = mom_fld->has_volume_sources;
  fld->volume_gas_gamma = mom_fld->volume_gas_gamma;
  fld->volume_U0 = mom_fld->volume_U0;
  fld->volume_R0 = mom_fld->volume_R0;

  // allocate buffer for applying BCs (used for periodic BCs)
  long buff_sz = 0;
  // compute buffer size needed
  for (int d = 0; d < app->ndim; ++d) {
    long vol = app->skin_ghost.lower_skin[d].volume;
    buff_sz = buff_sz > vol ? buff_sz : vol;
  }
  fld->bc_buffer = mkarr(false, 8, buff_sz);

  gkyl_wv_eqn_release(maxwell);

  fld->integ_energy = gkyl_dynvec_new(GKYL_DOUBLE, 6);
  fld->is_first_energy_write_call = true;
}

// apply BCs to EM field
void
moment_field_apply_bc(
  gkyl_moment_app *app, double tcurr, const struct moment_field *field, struct gkyl_array *f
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
      if (field->lower_bct[d] != GKYL_FIELD_WEDGE) {
        gkyl_wv_apply_bc_advance(field->lower_bc[d], tcurr, &app->local, f);
      }
      if (field->upper_bct[d] != GKYL_FIELD_WEDGE) {
        gkyl_wv_apply_bc_advance(field->upper_bc[d], tcurr, &app->local, f);
      }

      // wedge BCs for upper/lower must be handled in one shot
      if (field->lower_bct[d] == GKYL_FIELD_WEDGE) {
        moment_apply_wedge_bc(
          app, tcurr, &app->local, field->bc_buffer, d, field->lower_bc[d], field->upper_bc[d], f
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

  app->stat.field_bc_tm += gkyl_time_diff_now_sec(wst);
}

double
moment_field_max_dt(const gkyl_moment_app *app, const struct moment_field *fld)
{
  double max_dt = DBL_MAX;
  if (fld->scheme_type == GKYL_MOMENT_WAVE_PROP) {
    for (int d = 0; d < app->ndim; ++d) {
      max_dt = fmin(max_dt, gkyl_wave_prop_max_dt(fld->slvr[d], &app->local, fld->f[0]));
    }
  } else if (fld->scheme_type == GKYL_MOMENT_MP || fld->scheme_type == GKYL_MOMENT_KEP) {
    max_dt = fmin(max_dt, gkyl_mp_scheme_max_dt(fld->mp_slvr, &app->local, fld->f0));
  }
  return max_dt;
}

struct gkyl_update_status
moment_field_update(
  gkyl_moment_app *app, enum gkyl_moment_step_part part, struct moment_field *fld, double tcurr,
  double dt
)
{
  if (fld->is_static) {
    return (struct gkyl_update_status){.success = true, .dt_suggested = DBL_MAX};
  }
  struct gkyl_wave_prop_status stat =
    moment_wave_prop_sweeps(app, part, tcurr, dt, fld->slvr, fld->embed_mask, fld->f, 0, fld, 0);
  fld->fcurr = fld->f[part == GKYL_MOMENT_STEP_FIRST_HALF ? app->num_sweeps / 2 : 0];
  return (struct gkyl_update_status){.success = stat.success, .dt_suggested = stat.dt_suggested};
}

// Compute RHS of EM equations
double
moment_field_rhs(
  gkyl_moment_app *app, struct moment_field *fld, const struct gkyl_array *fin,
  struct gkyl_array *rhs
)
{
  struct timespec tm = gkyl_wall_clock();

  gkyl_array_clear(fld->cflrate, 0.0);
  gkyl_array_clear(rhs, 0.0);

  gkyl_mp_scheme_advance(
    fld->mp_slvr, &app->local, fin, app->ql, app->qr, app->amdq, app->apdq, fld->cflrate,
    fld->embed_mask, rhs
  );

  double omegaCfl[1];
  gkyl_array_reduce_range(omegaCfl, fld->cflrate, GKYL_MAX, &(app->local));

  app->stat.field_rhs_tm += gkyl_time_diff_now_sec(tm);

  return app->cfl / omegaCfl[0];
}

// free field
void
moment_field_release(const struct moment_field *fld)
{
  gkyl_wv_eqn_release(fld->maxwell);

  for (int d = 0; d < fld->ndim; ++d) {
    if (fld->lower_bc[d]) {
      gkyl_wv_apply_bc_release(fld->lower_bc[d]);
    }
    if (fld->upper_bc[d]) {
      gkyl_wv_apply_bc_release(fld->upper_bc[d]);
    }
  }

  if (fld->scheme_type == GKYL_MOMENT_WAVE_PROP) {
    for (int d = 0; d < fld->ndim; ++d) {
      gkyl_wave_prop_release(fld->slvr[d]);
    }

    gkyl_array_release(fld->fdup);
    for (int d = 0; d < fld->ndim + 1; ++d) {
      gkyl_array_release(fld->f[d]);
    }
  } else if (fld->scheme_type == GKYL_MOMENT_MP || fld->scheme_type == GKYL_MOMENT_KEP) {
    gkyl_mp_scheme_release(fld->mp_slvr);
    gkyl_array_release(fld->f0);
    gkyl_array_release(fld->f1);
    gkyl_array_release(fld->fnew);
    gkyl_array_release(fld->cflrate);
  }

  gkyl_array_release(fld->ext_em);
  if (fld->has_ext_em) {
    gkyl_fv_proj_release(fld->ext_em_proj);
  }

  gkyl_array_release(fld->app_current);
  if (fld->use_explicit_em_coupling) {
    gkyl_array_release(fld->app_current1);
    gkyl_array_release(fld->app_current2);
  }
  if (fld->has_app_current) {
    gkyl_fv_proj_release(fld->app_current_proj);
  }

  gkyl_array_release(fld->embed_mask);

  gkyl_dynvec_release(fld->integ_energy);
  gkyl_array_release(fld->bc_buffer);
}
