#include <gkyl_moment_priv.h>

/**
 * Create the updater that applies the boundary condition of one edge of the field on the device.
 * The device has the copy and the perfectly conducting wall conditions.
 *
 * @param app Moment app.
 * @param maxwell Maxwell equation object on the device.
 * @param dir Direction of the edge.
 * @param edge Edge of the boundary.
 * @param nghost Number of ghost cells in each direction.
 * @param bc Boundary condition of the edge.
 * @return New updater.
 */
static gkyl_wv_apply_bc *
field_bc_dev_new(
  const gkyl_moment_app *app, const struct gkyl_wv_eqn *maxwell, int dir, enum gkyl_edge_loc edge,
  const int *nghost, enum gkyl_field_bc_type bc
)
{
#ifdef GKYL_HAVE_CUDA
  if (bc == GKYL_FIELD_PEC_WALL || bc == GKYL_FIELD_COPY) {
    enum gkyl_wv_apply_bc_type bc_type = bc == GKYL_FIELD_COPY ? GKYL_WV_APPLY_BC_COPY :
                                                                 GKYL_WV_APPLY_BC_WALL;
    return gkyl_wv_apply_bc_cu_dev_new(&app->grid, maxwell, app->geom, dir, edge, nghost, bc_type);
  }
#endif
  gkyl_exit("moment_field_init: the field on GPUs has periodic, copy and perfectly conducting wall "
            "boundary conditions only.");
  return 0;
}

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

  fld->scheme_type = mom->scheme_type;

  // choose default limiter
  enum gkyl_wave_limiter limiter = mom_fld->limiter == 0 ? GKYL_MONOTONIZED_CENTERED :
                                                           mom_fld->limiter;

  // An app without a field has a null field object, whose unused updaters stay on the host.
  bool use_gpu = app->use_gpu && app->has_field;

  double c = 1 / sqrt(epsilon0 * mu0);
  struct gkyl_wv_eqn *maxwell = gkyl_wv_maxwell_inew(&(struct gkyl_wv_maxwell_inp){
    .c = c,
    .e_fact = mom_fld->elc_error_speed_fact,
    .b_fact = mom_fld->mag_error_speed_fact,
    .rp_type = WV_MAXWELL_RP_ROE,
    .embed_geo = mom_fld->embed_geo,
    .resistive_layer = mom_fld->resistive_layer,
    .use_gpu = use_gpu,
  });

  fld->maxwell = gkyl_wv_eqn_acquire(maxwell);

  int ndim = mom->ndim;

  if (fld->scheme_type == GKYL_MOMENT_WAVE_PROP) {
    // create updaters for each directional update
    const enum gkyl_field_bc_type *edge_bcs[3] = {mom_fld->bcx, mom_fld->bcy, mom_fld->bcz};
    for (int d = 0; d < ndim; ++d) {
      bool is_periodic = false;
      for (int i = 0; i < app->num_periodic_dir; ++i) {
        is_periodic = is_periodic || app->periodic_dirs[i] == d;
      }
      // The two edges of a wedge are the same faces, like those of a periodic direction. The
      // other edges are physical boundaries, where the grid and its geometry end. The ghost cells
      // of a perfectly conducting or symmetry wall hold the mirror image of the cells.
      enum gkyl_field_bc_type bc_lo = edge_bcs[d][0], bc_up = edge_bcs[d][1];
      bool is_physical_lo = !is_periodic && bc_lo != GKYL_FIELD_WEDGE;
      bool is_physical_up = !is_periodic && bc_up != GKYL_FIELD_WEDGE;
      struct gkyl_wave_prop_inp slvr_inp = {
        .grid = &app->grid,
        .equation = maxwell,
        .update_range = &app->local,
        .update_range_ext = &app->local_ext,
        .num_periodic_dir = is_periodic ? 1 : 0,
        .periodic_dirs = {d},
        .split_type = GKYL_WAVE_QWAVE, // q-waves is fine for linear systems
        .limiter = limiter,
        .num_up_dirs = app->is_dir_skipped[d] ? 0 : 1,
        .update_dirs = {d},
        .check_inv_domain = false,
        .cfl = app->cfl,
        .is_geom_varying = app->has_mapc2p,
        .geom = app->geom,
        .comm = app->comm,
        .use_gpu = use_gpu,
        .fuse_cell_update = mom->fuse_cell_update,
        // The sweeps run one direction at a time, so the directions share the work arrays.
        .work_src = d > 0 ? fld->slvr[0] : 0,
      };
      slvr_inp.is_physical_edge[d][0] = is_physical_lo;
      slvr_inp.is_physical_edge[d][1] = is_physical_up;
      slvr_inp.is_wall_edge[d][0] = is_physical_lo &&
                                    (bc_lo == GKYL_FIELD_PEC_WALL || bc_lo == GKYL_FIELD_SYM_WALL);
      slvr_inp.is_wall_edge[d][1] = is_physical_up &&
                                    (bc_up == GKYL_FIELD_PEC_WALL || bc_up == GKYL_FIELD_SYM_WALL);
      fld->slvr[d] = gkyl_wave_prop_new(&slvr_inp);
    }

    // allocate arrays
    fld->fdup = mkarr(app->use_gpu, 8, app->local_ext.volume);
    for (int d = 0; d < ndim + 1; ++d) {
      fld->f[d] = mkarr(app->use_gpu, 8, app->local_ext.volume);
    }

    // set current solution so ICs and IO work properly
    fld->fcurr = fld->f[0];
    fld->f_host = fld->f[0];
    if (app->use_gpu) {
      fld->f_host = mkarr(false, 8, app->local_ext.volume);
    }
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
    fld->f0 = mkarr(app->use_gpu, 8, app->local_ext.volume);
    fld->f1 = mkarr(app->use_gpu, 8, app->local_ext.volume);
    fld->fnew = mkarr(app->use_gpu, 8, app->local_ext.volume);
    fld->cflrate = mkarr(app->use_gpu, 1, app->local_ext.volume);

    // set current solution so ICs and IO work properly
    fld->fcurr = fld->f0;
    fld->f_host = fld->f0;
    if (app->use_gpu) {
      fld->f_host = mkarr(false, 8, app->local_ext.volume);
    }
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

  int nghost[3] = {2, 2, 2};
  for (int dir = 0; dir < app->ndim; ++dir) {
    if (is_np[dir]) {
      const enum gkyl_field_bc_type *bc;
      if (dir == 0) {
        bc = mom_fld->bcx;
      } else if (dir == 1) {
        bc = mom_fld->bcy;
      } else {
        bc = mom_fld->bcz;
      }

      wv_bc_func_t bc_lower_func;
      if (dir == 0) {
        bc_lower_func = mom_fld->bcx_func[0];
      } else if (dir == 1) {
        bc_lower_func = mom_fld->bcy_func[0];
      } else {
        bc_lower_func = mom_fld->bcz_func[0];
      }

      wv_bc_func_t bc_upper_func;
      if (dir == 0) {
        bc_upper_func = mom_fld->bcx_func[1];
      } else if (dir == 1) {
        bc_upper_func = mom_fld->bcy_func[1];
      } else {
        bc_upper_func = mom_fld->bcz_func[1];
      }

      fld->lower_bct[dir] = bc[0];
      fld->upper_bct[dir] = bc[1];

      if (use_gpu) {
        fld->lower_bc[dir] = field_bc_dev_new(app, maxwell, dir, GKYL_LOWER_EDGE, nghost, bc[0]);
        fld->upper_bc[dir] = field_bc_dev_new(app, maxwell, dir, GKYL_UPPER_EDGE, nghost, bc[1]);
        continue;
      }

      switch (bc[0]) {
        case GKYL_FIELD_PEC_WALL:
          fld->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_LOWER_EDGE, nghost, maxwell->wall_bc_func, 0
          );
          break;

        case GKYL_FIELD_FUNC:
          fld->lower_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_LOWER_EDGE, nghost, bc_lower_func,
            mom_fld->ctx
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

        case GKYL_FIELD_FUNC:
          fld->upper_bc[dir] = gkyl_wv_apply_bc_new(
            &app->grid, maxwell, app->geom, dir, GKYL_UPPER_EDGE, nghost, bc_upper_func,
            mom_fld->ctx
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

  // The device equation object has no embedded geometry.
  fld->embed_mask = mkarr(app->use_gpu, 1, app->local_ext.volume);
  gkyl_array_clear(fld->embed_mask, 1.0);

  if (maxwell->embed_geo) {
    gkyl_wv_embed_geo_new_mask(maxwell->embed_geo, &app->grid, &app->local_ext, fld->embed_mask);
  }

  fld->conductivity = mkarr(app->use_gpu, 1, app->local_ext.volume);
  gkyl_array_clear(fld->conductivity, 0.0);

  if (maxwell->resistive_layer) {
    fld->has_resistive_layer = true;
    // The profile is computed on the host.
    struct gkyl_array *conductivity_host = app->use_gpu ? mkarr(false, 1, app->local_ext.volume) :
                                                          gkyl_array_acquire(fld->conductivity);
    gkyl_wv_resistive_layer_new_profile(
      maxwell->resistive_layer, &app->grid, &app->local, conductivity_host
    );
    if (app->use_gpu) {
      gkyl_array_copy(fld->conductivity, conductivity_host);
    }
    gkyl_array_release(conductivity_host);
  }

  fld->ext_em = mkarr(app->use_gpu, 6, app->local_ext.volume);
  fld->ext_em_host = fld->ext_em;
  if (app->use_gpu) {
    fld->ext_em_host = mkarr(false, 6, app->local_ext.volume);
  }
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
    fld->ext_em_proj = gkyl_fv_proj_new(
      &app->grid, 2, GKYL_MOM_APP_NUM_EXT_EM, mom_fld->ext_em, mom_fld->ext_em_ctx
    );
  }

  fld->app_current = mkarr(app->use_gpu, 3, app->local_ext.volume);
  fld->app_current_host = fld->app_current;
  if (app->use_gpu) {
    fld->app_current_host = mkarr(false, 3, app->local_ext.volume);
  }
  gkyl_array_clear(fld->app_current, 0.0);
  if (mom_fld->use_explicit_em_coupling) {
    fld->app_current1 = mkarr(app->use_gpu, 3, app->local_ext.volume);
    gkyl_array_clear(fld->app_current1, 0.0);
    fld->app_current2 = mkarr(app->use_gpu, 3, app->local_ext.volume);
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
    fld->app_current_proj = gkyl_fv_proj_new(
      &app->grid, 2, GKYL_MOM_APP_NUM_APPLIED_CURRENT, mom_fld->app_current,
      mom_fld->app_current_ctx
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
  fld->bc_buffer = mkarr(app->use_gpu, 8, buff_sz);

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
  // a static field stays in f[0]
  if (fld->is_static) {
    return (struct gkyl_update_status){.success = true, .dt_suggested = DBL_MAX};
  }
  struct gkyl_wave_prop_status stat =
    moment_wave_prop_sweeps(app, part, tcurr, dt, fld->slvr, fld->embed_mask, fld->f, 0, fld);
  if (!stat.success) {
    return (struct gkyl_update_status){.success = false, .dt_suggested = stat.dt_suggested};
  }
  fld->fcurr = fld->f[part == GKYL_MOMENT_STEP_FIRST_HALF ? app->num_sweeps / 2 : 0];
  return (struct gkyl_update_status){.success = true, .dt_suggested = stat.dt_suggested};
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
moment_field_release(const gkyl_moment_app *app, const struct moment_field *fld)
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
    if (app->use_gpu) {
      gkyl_array_release(fld->f_host);
    }
  } else if (fld->scheme_type == GKYL_MOMENT_MP || fld->scheme_type == GKYL_MOMENT_KEP) {
    gkyl_mp_scheme_release(fld->mp_slvr);
    gkyl_array_release(fld->f0);
    gkyl_array_release(fld->f1);
    gkyl_array_release(fld->fnew);
    gkyl_array_release(fld->cflrate);
    if (app->use_gpu) {
      gkyl_array_release(fld->f_host);
    }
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
  if (app->use_gpu) {
    gkyl_array_release(fld->ext_em_host);
    gkyl_array_release(fld->app_current_host);
  }

  gkyl_array_release(fld->embed_mask);
  gkyl_array_release(fld->conductivity);

  gkyl_dynvec_release(fld->integ_energy);
  gkyl_array_release(fld->bc_buffer);
}
