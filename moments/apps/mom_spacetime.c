#include <gkyl_moment_priv.h>
#include <gkyl_wv_vacuum_einstein.h>
#include <gkyl_wv_vacuum_einstein_conformal.h>

// Initial data of an evolved spacetime from a spacetime object (ctx: a struct
// moment_spacetime_init_ctx): the state of the equation object at the point of the spacetime.
static void
moment_spacetime_init_from_metric(double t, const double *xn, double *fout, void *ctx)
{
  const struct moment_spacetime_init_ctx *init_ctx = ctx;
  double xp[3] = {0.0, 0.0, 0.0};
  for (int d = 0; d < init_ctx->ndim; ++d) {
    xp[d] = xn[d];
  }
  init_ctx->state_func(init_ctx->metric, t, xp, fout);
}

struct gkyl_wv_eqn *
moment_spacetime_equation_new(const struct gkyl_moment_spacetime *mom_st)
{
  if (mom_st->use_conformal) {
    return gkyl_wv_vacuum_einstein_conformal_inew(&(struct gkyl_wv_vacuum_einstein_conformal_inp){
      .excision_threshold = mom_st->excision_threshold,
      .spacetime_slicing = mom_st->spacetime_slicing,
      .spacetime_evolution = mom_st->spacetime_evolution,
      .rp_type = mom_st->rp_type == WV_VACUUM_EINSTEIN_RP_LAX ?
                   WV_VACUUM_EINSTEIN_CONFORMAL_RP_LAX :
                   WV_VACUUM_EINSTEIN_CONFORMAL_RP_HLL,
      .use_gpu = false,
    });
  }
  return gkyl_wv_vacuum_einstein_inew(&(struct gkyl_wv_vacuum_einstein_inp){
    .excision_threshold = mom_st->excision_threshold,
    .spacetime_slicing = mom_st->spacetime_slicing,
    .spacetime_evolution = mom_st->spacetime_evolution,
    .rp_type = mom_st->rp_type,
    .use_gpu = false,
  });
}

// Check the input of an evolved spacetime against the rest of the app.
static void
moment_spacetime_check_evolved(
  const struct gkyl_moment *mom, const struct gkyl_moment_spacetime *mom_st,
  const struct gkyl_moment_app *app
)
{
  // Deferred, not fundamental: the coupling of matter and fields to the Einstein equations.
  if (mom->num_species > 0 || mom->field.init) {
    gkyl_exit("moment_spacetime: an app with an evolved spacetime has no species and no field "
              "(deferred, not fundamental: their coupling to the Einstein equations).");
  }
  // Deferred, not fundamental: the equation objects are written in Cartesian coordinates.
  if (app->has_mapc2p) {
    gkyl_exit("moment_spacetime: an evolved spacetime takes no mapping of the grid (deferred, not "
              "fundamental).");
  }
  // The equation object excises the cells whose lapse falls below its threshold.
  if (mom_st->use_excision) {
    gkyl_exit("moment_spacetime: an evolved spacetime takes no excision by the metric "
              "(spacetime.use_excision); its equation object excises the cells whose lapse falls "
              "below its threshold.");
  }
  // Deferred, not fundamental: the source split from the stages of the SSP-RK3 schemes.
  if (app->scheme_type != GKYL_MOMENT_WAVE_PROP) {
    gkyl_exit("moment_spacetime: an evolved spacetime is updated by the wave-propagation scheme "
              "(deferred, not fundamental: the MP and KEP schemes).");
  }
  bool is_from_metric = mom_st->proj_id == GKYL_PROJ_GR_SPACETIME && mom_st->metric;
  bool is_from_func = mom_st->proj_id == GKYL_PROJ_FUNC && mom_st->init && !mom_st->metric;
  if (!is_from_metric && !is_from_func) {
    gkyl_exit("moment_spacetime: the initial condition of an evolved spacetime is GKYL_PROJ_FUNC "
              "(spacetime.init) or GKYL_PROJ_GR_SPACETIME (spacetime.metric, the spacetime of "
              "the initial data).");
  }
}

// Boundary condition of an edge of an evolved spacetime.
static gkyl_wv_apply_bc *
moment_spacetime_bc_new(
  const struct gkyl_moment_app *app, const struct gkyl_wv_eqn *eqn, int dir,
  enum gkyl_edge_loc edge, enum gkyl_species_bc_type bct, wv_bc_func_t func, void *ctx
)
{
  // A wedge copies, and a fixed edge copies before its ghost cells are set from the fixed state.
  wv_bc_func_t bc_func = bc_copy;
  void *bc_ctx = 0;
  switch (bct) {
    case GKYL_SPECIES_REFLECT:
      bc_func = eqn->wall_bc_func;
      break;

    case GKYL_SPECIES_FUNC:
      bc_func = func;
      bc_ctx = ctx;
      break;

    case GKYL_SPECIES_SKIP:
      bc_func = bc_skip;
      break;

    case GKYL_SPECIES_COPY:
    case GKYL_SPECIES_FIXED_FUNC:
    case GKYL_SPECIES_WEDGE:
      break;

    default:
      // Fundamental: a no-slip wall stops a flow, which the state of a spacetime does not have.
      gkyl_exit("moment_spacetime: the edges of an evolved spacetime take no no-slip boundary "
                "condition.");
      break;
  }
  int nghost[3] = {2, 2, 2};
  return gkyl_wv_apply_bc_new(&app->grid, eqn, app->geom, dir, edge, nghost, bc_func, bc_ctx);
}

// initialize spacetime
void
moment_spacetime_init(
  const struct gkyl_moment *mom, const struct gkyl_moment_spacetime *mom_st,
  struct gkyl_moment_app *app, struct moment_spacetime *st
)
{
  st->ndim = mom->ndim;
  st->evolve = mom_st->evolve;
  st->use_excision = mom_st->use_excision;

  if (!st->evolve) {
    bool has_equation = mom_st->excision_threshold != 0.0 || mom_st->spacetime_slicing ||
                        mom_st->spacetime_evolution || mom_st->use_conformal || mom_st->rp_type;
    if (has_equation || mom_st->init || mom_st->proj_id != GKYL_PROJ_FUNC) {
      gkyl_exit("moment_spacetime: the equation object (excision_threshold, spacetime_slicing, "
                "spacetime_evolution, use_conformal, rp_type) and the initial condition of a "
                "spacetime are those of an evolved spacetime (spacetime.evolve).");
    }
    st->metric = mom_st->metric ? gkyl_gr_spacetime_acquire(mom_st->metric) : 0;
    return;
  }

  moment_spacetime_check_evolved(mom, mom_st, app);

  // The metric of an evolved spacetime is that of its initial data only.
  st->metric = 0;
  st->equation = moment_spacetime_equation_new(mom_st);
  int meqn = st->num_equations = st->equation->num_equations;

  st->ctx = mom_st->ctx;
  st->init = mom_st->init;
  st->init_ctx = (struct moment_spacetime_init_ctx){};
  if (mom_st->proj_id == GKYL_PROJ_GR_SPACETIME) {
    st->init_ctx = (struct moment_spacetime_init_ctx){
      .metric = gkyl_gr_spacetime_acquire(mom_st->metric),
      .ndim = app->ndim,
      .state_func = mom_st->use_conformal ? gkyl_wv_vacuum_einstein_conformal_state_from_spacetime :
                                            gkyl_wv_vacuum_einstein_state_from_spacetime,
    };
    st->init = moment_spacetime_init_from_metric;
    st->ctx = &st->init_ctx;
  }
  moment_phys_func_init(app, st->init, st->ctx, &st->init_func);

  st->src = gkyl_wv_eqn_src_inew(&(struct gkyl_wv_eqn_src_inp){.equation = st->equation});

  // choose default limiter
  enum gkyl_wave_limiter limiter = mom_st->limiter == 0 ? GKYL_MONOTONIZED_CENTERED :
                                                          mom_st->limiter;

  int ndim = mom->ndim;
  // create updaters for each directional update
  for (int d = 0; d < ndim; ++d) {
    // The two edges of a direction are the same faces if it is periodic or a wedge.
    bool is_periodic = app->topology[d].lower == GKYL_TOPOLOGY_PERIODIC ||
                       app->topology[d].lower == GKYL_TOPOLOGY_WEDGE;
    st->slvr[d] = gkyl_wave_prop_new(&(struct gkyl_wave_prop_inp){
      .grid = &app->grid,
      .update_range = &app->local,
      .update_range_ext = &app->local_ext,
      .num_periodic_dir = is_periodic ? 1 : 0,
      .periodic_dirs = {d},
      .equation = st->equation,
      .split_type = GKYL_WAVE_QWAVE,
      .limiter = limiter,
      .num_up_dirs = app->is_dir_skipped[d] ? 0 : 1,
      .force_low_order_flux = mom_st->force_low_order_flux,
      .check_inv_domain = true,
      .update_dirs = {d},
      .cfl = app->cfl,
      .geom = app->geom,
      .comm = app->comm,
    });
  }

  // allocate arrays
  st->fdup = mkarr(false, meqn, app->local_ext.volume);
  for (int d = 0; d < ndim + 1; ++d) {
    st->f[d] = mkarr(false, meqn, app->local_ext.volume);
  }
  // set current solution so ICs and IO work properly
  st->fcurr = st->f[0];

  // determine which directions are not periodic
  int num_periodic_dir = app->num_periodic_dir, is_np[3] = {1, 1, 1};
  for (int d = 0; d < num_periodic_dir; ++d) {
    is_np[app->periodic_dirs[d]] = 0;
  }

  // Boundary conditions of every edge: those the spacetime gives on the physical edges, checked
  // against the topology, and those the topology sets on the other edges.
  const struct gkyl_moment_species_bcs *bcs[3] = {&mom_st->bcx, &mom_st->bcy, &mom_st->bcz};
  st->fixed_bc_state = 0;
  for (int dir = 0; dir < app->ndim; ++dir) {
    if (!is_np[dir]) {
      continue;
    }
    st->lower_bct[dir] =
      gkyl_app_topology_species_bc("spacetime", app->topology, dir, 0, bcs[dir]->lower.type);
    st->upper_bct[dir] =
      gkyl_app_topology_species_bc("spacetime", app->topology, dir, 1, bcs[dir]->upper.type);
    st->lower_bc[dir] = moment_spacetime_bc_new(
      app, st->equation, dir, GKYL_LOWER_EDGE, st->lower_bct[dir], bcs[dir]->lower.func, mom_st->ctx
    );
    st->upper_bc[dir] = moment_spacetime_bc_new(
      app, st->equation, dir, GKYL_UPPER_EDGE, st->upper_bct[dir], bcs[dir]->upper.func, mom_st->ctx
    );
    if ((st->lower_bct[dir] == GKYL_SPECIES_FIXED_FUNC ||
         st->upper_bct[dir] == GKYL_SPECIES_FIXED_FUNC) &&
        !st->fixed_bc_state) {
      st->fixed_bc_state = mkarr(false, meqn, app->local_ext.volume);
    }
  }

  // allocate buffer for applying BCs (used for periodic BCs)
  long buff_sz = 0;
  // compute buffer size needed
  for (int d = 0; d < app->ndim; ++d) {
    long vol = app->skin_ghost.lower_skin[d].volume;
    buff_sz = buff_sz > vol ? buff_sz : vol;
  }
  st->bc_buffer = mkarr(false, meqn, buff_sz);

  st->integ_q = gkyl_dynvec_new(GKYL_DOUBLE, st->equation->num_diag);
  st->is_first_q_write_call = true;
}

// apply BCs to the state of an evolved spacetime
void
moment_spacetime_apply_bc(
  gkyl_moment_app *app, double tcurr, const struct moment_spacetime *st, struct gkyl_array *f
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
      if (st->lower_bct[d] != GKYL_SPECIES_WEDGE) {
        gkyl_wv_apply_bc_advance(st->lower_bc[d], tcurr, &app->local, f);
      }
      if (st->upper_bct[d] != GKYL_SPECIES_WEDGE) {
        gkyl_wv_apply_bc_advance(st->upper_bc[d], tcurr, &app->local, f);
      }
      // Edges with a fixed boundary condition hold their fixed state.
      if (st->lower_bct[d] == GKYL_SPECIES_FIXED_FUNC) {
        gkyl_array_copy_range(f, st->fixed_bc_state, &app->skin_ghost.lower_ghost[d]);
      }
      if (st->upper_bct[d] == GKYL_SPECIES_FIXED_FUNC) {
        gkyl_array_copy_range(f, st->fixed_bc_state, &app->skin_ghost.upper_ghost[d]);
      }

      // wedge BCs for upper/lower must be handled in one shot
      if (st->lower_bct[d] == GKYL_SPECIES_WEDGE) {
        moment_apply_wedge_bc(
          app, tcurr, &app->local, st->bc_buffer, d, st->lower_bc[d], st->upper_bc[d], f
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

  app->stat.spacetime_bc_tm += gkyl_time_diff_now_sec(wst);
}

double
moment_spacetime_max_dt(const gkyl_moment_app *app, const struct moment_spacetime *st)
{
  double max_dt = DBL_MAX;
  if (st->evolve) {
    for (int d = 0; d < app->ndim; ++d) {
      max_dt = fmin(max_dt, gkyl_wave_prop_max_dt(st->slvr[d], &app->local, st->f[0]));
    }
  }
  return max_dt;
}

struct gkyl_update_status
moment_spacetime_update(
  gkyl_moment_app *app, enum gkyl_moment_step_part part, struct moment_spacetime *st, double tcurr,
  double dt
)
{
  if (!st->evolve) {
    return (struct gkyl_update_status){.success = true, .dt_suggested = DBL_MAX};
  }
  // No cell is masked: the equation object excises those whose lapse falls below its threshold.
  struct gkyl_wave_prop_status stat =
    moment_wave_prop_sweeps(app, part, tcurr, dt, st->slvr, 0, st->f, 0, 0, st);
  st->fcurr = st->f[part == GKYL_MOMENT_STEP_FIRST_HALF ? app->num_sweeps / 2 : 0];
  return (struct gkyl_update_status){.success = stat.success, .dt_suggested = stat.dt_suggested};
}

void
moment_spacetime_source_update(
  gkyl_moment_app *app, struct moment_spacetime *st, double tout, double dt
)
{
  gkyl_wv_eqn_src_advance(st->src, dt, &app->local, st->fcurr);
  moment_spacetime_apply_bc(app, tout, st, st->fcurr);
}

// free spacetime
void
moment_spacetime_release(const struct moment_spacetime *st)
{
  if (st->metric) {
    gkyl_gr_spacetime_release(st->metric);
  }
  if (!st->evolve) {
    return;
  }

  gkyl_wv_eqn_release(st->equation);
  if (st->init_ctx.metric) {
    gkyl_gr_spacetime_release(st->init_ctx.metric);
  }
  gkyl_wv_eqn_src_release(st->src);

  for (int d = 0; d < st->ndim; ++d) {
    if (st->lower_bc[d]) {
      gkyl_wv_apply_bc_release(st->lower_bc[d]);
    }
    if (st->upper_bc[d]) {
      gkyl_wv_apply_bc_release(st->upper_bc[d]);
    }
  }

  for (int d = 0; d < st->ndim; ++d) {
    gkyl_wave_prop_release(st->slvr[d]);
  }
  gkyl_array_release(st->fdup);
  for (int d = 0; d < st->ndim + 1; ++d) {
    gkyl_array_release(st->f[d]);
  }

  if (st->fixed_bc_state) {
    gkyl_array_release(st->fixed_bc_state);
  }
  gkyl_array_release(st->bc_buffer);

  gkyl_dynvec_release(st->integ_q);
}
