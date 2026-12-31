#include <gkyl_moment_priv.h>
#include <gkyl_vacuum_einstein_frame.h>
#include <gkyl_wv_vacuum_einstein.h>
#include <gkyl_wv_vacuum_einstein_conformal.h>

// Mapping of a grid without one: the coordinates of the grid are those of the spacetime.
static void
moment_spacetime_mapc2p_identity(double t, const double *xc, double *xp, void *ctx)
{
  int ndim = *(const int *)ctx;
  for (int d = 0; d < ndim; ++d) {
    xp[d] = xc[d];
  }
}

// Initial data of an evolved spacetime from a spacetime object (ctx: a struct
// moment_spacetime_init_ctx), cell by cell, at the point xn of the coordinates of the grid: the
// zero state at every point of a cell whose centre lies in the excision region of the spacetime,
// the state of the equation object at the point otherwise (so that no cell mixes the data with the
// zero state). The point and the centre of its cell are mapped to the coordinates of the
// spacetime.
static void
moment_spacetime_init_from_metric(double t, const double *xn, double *fout, void *ctx)
{
  const struct moment_spacetime_init_ctx *init_ctx = ctx;
  double xp[3] = {0.0, 0.0, 0.0}, xc[3] = {0.0, 0.0, 0.0}, xn_cell[3] = {0.0, 0.0, 0.0};
  for (int d = 0; d < init_ctx->ndim; ++d) {
    double cell = floor((xn[d] - init_ctx->lower[d]) / init_ctx->dx[d]);
    xn_cell[d] = init_ctx->lower[d] + ((cell + 0.5) * init_ctx->dx[d]);
  }
  init_ctx->mapc2p(t, xn, xp, init_ctx->c2p_ctx);
  init_ctx->mapc2p(t, xn_cell, xc, init_ctx->c2p_ctx);
  for (int m = 0; m < init_ctx->num_equations; ++m) {
    fout[m] = 0.0;
  }
  bool in_excision_region = false;
  init_ctx->metric->excision_region_func(
    init_ctx->metric, t, xc[0], xc[1], xc[2], &in_excision_region
  );
  if (!in_excision_region) {
    init_ctx->data_func(init_ctx->metric, t, xp, fout);
  }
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
    .shift_condition = mom_st->shift_condition,
    .shift_driver_c = mom_st->shift_driver_c == 0.0 ? 0.375 : mom_st->shift_driver_c,
    .shift_driver_eta = mom_st->shift_driver_eta,
    .z4_kappa1 = mom_st->z4_kappa1,
    .z4_kappa2 = mom_st->z4_kappa2,
    .z4_kappa1_over_lapse = mom_st->z4_kappa1_over_lapse,
    .rp_type = mom_st->rp_type,
    .use_joint_limiter = mom_st->use_joint_limiter,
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
  // Deferred, not fundamental: the flux function of the conformal system, which the terms of the
  // variation of the geometry of the wave-propagation scheme take.
  if (app->has_mapc2p && mom_st->use_conformal) {
    gkyl_exit("moment_spacetime: the conformal system takes no mapping of the grid (deferred, not "
              "fundamental).");
  }
  // Deferred, not fundamental: the Gamma-driver of the conformal system.
  if (mom_st->use_conformal && mom_st->shift_condition != GKYL_HELD_SHIFT) {
    gkyl_exit("moment_spacetime: the conformal system takes the held shift only (deferred, not "
              "fundamental).");
  }
  // Fundamental: the shift speed of the Gamma-driver is a multiple of the gauge speed.
  if (mom_st->shift_condition == GKYL_GAMMA_DRIVER_SHIFT &&
      mom_st->spacetime_slicing == GKYL_GEODESIC_SLICING) {
    gkyl_exit("moment_spacetime: the Gamma-driver takes harmonic or 1+log slicing (its shift speed "
              "is a multiple of the gauge speed, zero under geodesic slicing).");
  }
  // Deferred, not fundamental: the Z4 evolution of the conformal system.
  if (mom_st->use_conformal && mom_st->spacetime_evolution == GKYL_Z4_EVOLUTION) {
    gkyl_exit("moment_spacetime: the conformal system takes the Ricci or Einstein evolution "
              "(deferred, not fundamental: Z4).");
  }
  // The damping of the constraints is that of the Z4 evolution.
  bool has_damping = mom_st->z4_kappa1 != 0.0 || mom_st->z4_kappa2 != 0.0 ||
                     mom_st->z4_kappa1_over_lapse || mom_st->z4_kappa_d != 0.0;
  if (has_damping && mom_st->spacetime_evolution != GKYL_Z4_EVOLUTION) {
    gkyl_exit("moment_spacetime: the damping of the constraints (z4_kappa1, z4_kappa2, "
              "z4_kappa1_over_lapse, z4_kappa_d) takes the Z4 evolution.");
  }
  // Fundamental: the one-sided difference of the metric at a physical boundary takes three cells.
  for (int d = 0; d < mom->ndim; ++d) {
    bool has_physical_edge = app->topology[d].lower == GKYL_TOPOLOGY_PHYSICAL ||
                             app->topology[d].upper == GKYL_TOPOLOGY_PHYSICAL;
    if (mom_st->z4_kappa_d != 0.0 && has_physical_edge && mom->cells[d] < 3) {
      gkyl_exit("moment_spacetime: the damping z4_kappa_d takes at least three cells in a "
                "direction with a physical edge.");
    }
  }
  // Deferred, not fundamental: the characteristic decomposition of the conformal system.
  if (mom_st->use_conformal && mom_st->rp_type == WV_VACUUM_EINSTEIN_RP_ROE) {
    gkyl_exit("moment_spacetime: the Roe solver takes the plain system only (deferred, not "
              "fundamental).");
  }
  // Fundamental: geodesic slicing has no gauge speed, and the system is not strongly hyperbolic.
  if (mom_st->rp_type == WV_VACUUM_EINSTEIN_RP_ROE &&
      mom_st->spacetime_slicing == GKYL_GEODESIC_SLICING) {
    gkyl_exit("moment_spacetime: the Roe solver takes harmonic or 1+log slicing (the system under "
              "geodesic slicing has no complete set of characteristic fields).");
  }
  const struct gkyl_moment_species_bcs *bcs[3] = {&mom_st->bcx, &mom_st->bcy, &mom_st->bcz};
  bool has_radiative = false;
  for (int d = 0; d < 3; ++d) {
    has_radiative = has_radiative || bcs[d]->lower.type == GKYL_SPECIES_RADIATIVE ||
                    bcs[d]->upper.type == GKYL_SPECIES_RADIATIVE;
  }
  // Fundamental: the radiative edge extrapolates the fall-off of an isolated source in three
  // dimensions.
  if (has_radiative && mom->ndim != 3) {
    gkyl_exit("moment_spacetime: a radiative edge takes a three-dimensional spacetime (the fall-off "
              "of an isolated source).");
  }
  // Deferred, not fundamental: the flat state and the fall-off of the conformal variables.
  if (has_radiative && mom_st->use_conformal) {
    gkyl_exit("moment_spacetime: a radiative edge takes the plain system only (deferred, not "
              "fundamental).");
  }
  // Deferred, not fundamental: the characteristic fields of the conformal system.
  bool has_outflow = false;
  for (int d = 0; d < 3; ++d) {
    has_outflow = has_outflow || bcs[d]->lower.type == GKYL_SPECIES_OUTFLOW ||
                  bcs[d]->upper.type == GKYL_SPECIES_OUTFLOW;
  }
  if (has_outflow && mom_st->use_conformal) {
    gkyl_exit("moment_spacetime: an outflow edge takes the plain system only (deferred, not "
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

    case GKYL_SPECIES_RADIATIVE:
    case GKYL_SPECIES_OUTFLOW:
      // Fundamental: these edges set the ghost state field by characteristic field.
      if (!gkyl_wv_vacuum_einstein_has_char_decomp(eqn)) {
        gkyl_exit("moment_spacetime: a radiative or outflow edge takes harmonic or 1+log slicing "
                  "and, with the Gamma-driver, 0 < shift_driver_c < 1 (it needs the complete set "
                  "of characteristic fields).");
      }
      break;

    case GKYL_SPECIES_COPY:
    case GKYL_SPECIES_FIXED_FUNC:
    case GKYL_SPECIES_WEDGE:
      break;

    default:
      gkyl_exit("moment_spacetime: the edges of an evolved spacetime take copy, reflect, function, "
                "fixed-function, skip, wedge, radiative or outflow boundary conditions.");
      break;
  }
  int nghost[3] = {2, 2, 2};
  return gkyl_wv_apply_bc_new(&app->grid, eqn, app->geom, dir, edge, nghost, bc_func, bc_ctx);
}

// Update of the state by the damping of the constraint of the derivatives of the metric.
static void
moment_spacetime_der_damp_update(
  gkyl_moment_app *app, const struct moment_spacetime *st, double tout, double dt
)
{
  struct timespec wst = gkyl_wall_clock();
  gkyl_vacuum_einstein_der_damp_advance(st->der_damp, dt, st->fcurr);
  app->stat.sources_tm += gkyl_time_diff_now_sec(wst);
  moment_spacetime_apply_bc(app, tout, st, st->fcurr);
}

static void
moment_spacetime_der_damp_update_none(
  gkyl_moment_app *app, const struct moment_spacetime *st, double tout, double dt
)
{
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
  st->der_damp = 0;
  st->der_damp_update = moment_spacetime_der_damp_update_none;

  if (!st->evolve) {
    bool has_equation = mom_st->excision_threshold != 0.0 || mom_st->spacetime_slicing ||
                        mom_st->spacetime_evolution || mom_st->shift_condition ||
                        mom_st->shift_driver_c != 0.0 || mom_st->shift_driver_eta != 0.0 ||
                        mom_st->z4_kappa1 != 0.0 || mom_st->z4_kappa2 != 0.0 ||
                        mom_st->z4_kappa1_over_lapse || mom_st->z4_kappa_d != 0.0 ||
                        mom_st->use_conformal || mom_st->rp_type || mom_st->use_joint_limiter;
    if (has_equation || mom_st->init || mom_st->proj_id != GKYL_PROJ_FUNC) {
      gkyl_exit("moment_spacetime: the equation object (excision_threshold, spacetime_slicing, "
                "spacetime_evolution, shift_condition, shift_driver_c, shift_driver_eta, "
                "z4_kappa1, z4_kappa2, z4_kappa1_over_lapse, z4_kappa_d, "
                "use_conformal, rp_type, use_joint_limiter) and the initial condition of a "
                "spacetime are those of an "
                "evolved spacetime (spacetime.evolve).");
    }
    st->metric = mom_st->metric ? gkyl_gr_spacetime_acquire(mom_st->metric) : 0;
    return;
  }

  moment_spacetime_check_evolved(mom, mom_st, app);

  // The metric of an evolved spacetime is that of its initial data only.
  st->metric = 0;
  st->bc_mapc2p = app->has_mapc2p ? app->mapc2p : moment_spacetime_mapc2p_identity;
  st->bc_c2p_ctx = app->has_mapc2p ? app->c2p_ctx : &st->ndim;
  st->equation = moment_spacetime_equation_new(mom_st);
  int meqn = st->num_equations = st->equation->num_equations;

  st->ctx = mom_st->ctx;
  st->init = mom_st->init;
  st->init_ctx = (struct moment_spacetime_init_ctx){};
  if (mom_st->proj_id == GKYL_PROJ_GR_SPACETIME) {
    st->init_ctx = (struct moment_spacetime_init_ctx){
      .metric = gkyl_gr_spacetime_acquire(mom_st->metric),
      .ndim = app->ndim,
      .num_equations = meqn,
      .data_func = mom_st->use_conformal ? gkyl_wv_vacuum_einstein_conformal_data_from_spacetime :
                                           gkyl_wv_vacuum_einstein_data_from_spacetime,
    };
    for (int d = 0; d < app->ndim; ++d) {
      st->init_ctx.lower[d] = app->grid.lower[d];
      st->init_ctx.dx[d] = app->grid.dx[d];
    }
    st->init_ctx.mapc2p = app->has_mapc2p ? app->mapc2p : moment_spacetime_mapc2p_identity;
    st->init_ctx.c2p_ctx = app->has_mapc2p ? app->c2p_ctx : &st->ndim;
    st->init = moment_spacetime_init_from_metric;
    st->ctx = &st->init_ctx;
  }
  moment_phys_func_init(app, st->init, st->ctx, &st->init_func);
  // The data from a spacetime object take the coordinates of the grid, and map them.
  if (mom_st->proj_id == GKYL_PROJ_GR_SPACETIME) {
    st->init_func.eval = st->init;
    st->init_func.eval_ctx = st->ctx;
  }

  st->src = gkyl_wv_eqn_src_inew(&(struct gkyl_wv_eqn_src_inp){.equation = st->equation});

  // choose default limiter
  enum gkyl_wave_limiter limiter = mom_st->limiter == 0 ? GKYL_MONOTONIZED_CENTERED :
                                                          mom_st->limiter;

  int ndim = mom->ndim;
  if (app->is_geom_varying && !st->equation->char_parts_func && !st->equation->flux_jac_vec_func) {
    gkyl_exit(
      "moment_spacetime: on a map (geometry.mapc2p) the wave-propagation scheme needs the "
      "characteristic fields of the equations of the spacetime (char_parts_func or flux_jac_vec_func), which "
      "this equation object does not give."
    );
  }
  // create updaters for each directional update
  const struct gkyl_moment_species_bcs *bcs[3] = {&mom_st->bcx, &mom_st->bcy, &mom_st->bcz};
  for (int d = 0; d < ndim; ++d) {
    // The two edges of a direction are the same faces if it is periodic or a wedge.
    bool is_periodic = app->topology[d].lower == GKYL_TOPOLOGY_PERIODIC ||
                       app->topology[d].lower == GKYL_TOPOLOGY_WEDGE;
    // The ghost cells of a wall hold the mirror image of the cells. A wall is on a physical
    // edge; on a mirror edge the geometry beyond the edge is the mirror image too.
    bool is_physical_lo = app->topology[d].lower == GKYL_TOPOLOGY_PHYSICAL;
    bool is_physical_up = app->topology[d].upper == GKYL_TOPOLOGY_PHYSICAL;
    struct gkyl_wave_prop_inp slvr_inp = {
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
      .is_geom_varying = app->is_geom_varying,
      .geom = app->geom,
      .comm = app->comm,
    };
    slvr_inp.is_wall_edge[d][0] = is_physical_lo && bcs[d]->lower.type == GKYL_SPECIES_REFLECT;
    slvr_inp.is_wall_edge[d][1] = is_physical_up && bcs[d]->upper.type == GKYL_SPECIES_REFLECT;
    slvr_inp.is_physical_edge[d][0] = is_physical_lo;
    slvr_inp.is_physical_edge[d][1] = is_physical_up;
    st->slvr[d] = gkyl_wave_prop_new(&slvr_inp);
  }

  if (mom_st->z4_kappa_d != 0.0) {
    struct gkyl_vacuum_einstein_der_damp_inp damp_inp = {
      .grid = &app->grid,
      .range = &app->local,
      .range_ext = &app->local_ext,
      .geom = app->geom,
      .excision_threshold = mom_st->excision_threshold,
      .kappa = mom_st->z4_kappa_d,
    };
    for (int d = 0; d < ndim; ++d) {
      damp_inp.is_physical_edge[d][0] = app->topology[d].lower == GKYL_TOPOLOGY_PHYSICAL;
      damp_inp.is_physical_edge[d][1] = app->topology[d].upper == GKYL_TOPOLOGY_PHYSICAL;
    }
    st->der_damp = gkyl_vacuum_einstein_der_damp_inew(&damp_inp);
    st->der_damp_update = moment_spacetime_der_damp_update;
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

// Radiative or outflow edge of an evolved spacetime (plain system), field by characteristic field
// in the frame of the face of the edge (gkyl_wv_vacuum_einstein_characteristic_ghost): the fields
// that leave the domain take, in each ghost cell, the departure from flat space (unit metric and
// lapse, all else zero) that is w_g^-1 times the linear extrapolation, along the direction of the
// edge, of w (q - q_flat) from the boundary cell and the cell inside it; the fields that enter
// take w_g^-1 times w (q - q_flat) of the boundary cell; the fields of speed 0 keep their values
// in the boundary cell. The weight w of a cell is r^n at a radiative edge (has_falloff 1), with r
// the distance of the centre of the cell from the origin of the coordinates of the spacetime,
// where the isolated source lies, n = 1 for the metric, the lapse and the shift, and n = 2 for the
// extrinsic curvature and the derivative variables; it is 1 at an outflow edge (has_falloff 0),
// where the fields that leave take the linear extrapolation of the state and those that enter the
// state of the boundary cell.
static void
moment_spacetime_apply_characteristic_bc(
  const gkyl_moment_app *app, const struct moment_spacetime *st, int dir, enum gkyl_edge_loc edge,
  int has_falloff, struct gkyl_array *f
)
{
  bool at_edge = edge == GKYL_LOWER_EDGE ? app->local.lower[dir] == app->global.lower[dir] :
                                           app->local.upper[dir] == app->global.upper[dir];
  if (!at_edge) {
    return;
  }
  const struct gkyl_range *ghost = edge == GKYL_LOWER_EDGE ? &app->skin_ghost.lower_ghost[dir] :
                                                             &app->skin_ghost.upper_ghost[dir];
  int inward = edge == GKYL_LOWER_EDGE ? 1 : -1;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, ghost);
  while (gkyl_range_iter_next(&iter)) {
    // Boundary cell of the ghost cell (its index clamped into the local range), and the cell
    // inside it.
    int skin[3] = {0, 0, 0}, next[3] = {0, 0, 0};
    for (int d = 0; d < 3; ++d) {
      skin[d] = iter.idx[d] < app->local.lower[d] ?
                  app->local.lower[d] :
                  (iter.idx[d] > app->local.upper[d] ? app->local.upper[d] : iter.idx[d]);
      next[d] = skin[d];
    }
    next[dir] = skin[dir] + inward;
    int layer = abs(iter.idx[dir] - skin[dir]);
    double xcg[3] = {0.0, 0.0, 0.0}, xcs[3] = {0.0, 0.0, 0.0}, xcn[3] = {0.0, 0.0, 0.0};
    double xg[3] = {0.0, 0.0, 0.0}, xs[3] = {0.0, 0.0, 0.0}, xn[3] = {0.0, 0.0, 0.0};
    gkyl_rect_grid_cell_center(&app->grid, iter.idx, xcg);
    gkyl_rect_grid_cell_center(&app->grid, skin, xcs);
    gkyl_rect_grid_cell_center(&app->grid, next, xcn);
    st->bc_mapc2p(0.0, xcg, xg, st->bc_c2p_ctx);
    st->bc_mapc2p(0.0, xcs, xs, st->bc_c2p_ctx);
    st->bc_mapc2p(0.0, xcn, xn, st->bc_c2p_ctx);
    double rg = sqrt(xg[0] * xg[0] + xg[1] * xg[1] + xg[2] * xg[2]);
    double rs = sqrt(xs[0] * xs[0] + xs[1] * xs[1] + xs[2] * xs[2]);
    double rn = sqrt(xn[0] * xn[0] + xn[1] * xn[1] + xn[2] * xn[2]);
    // Weights of the three cells: 1, or the fall-off r^n, n = 1 and n = 2.
    double wg_all[2][2] = {{1.0, 1.0}, {rg, rg * rg}}, ws_all[2][2] = {{1.0, 1.0}, {rs, rs * rs}};
    double wn_all[2][2] = {{1.0, 1.0}, {rn, rn * rn}};
    const double *wg = wg_all[has_falloff], *ws = ws_all[has_falloff], *wn = wn_all[has_falloff];
    const double *qs = gkyl_array_cfetch(f, gkyl_range_idx(&app->local_ext, skin));
    const double *qn = gkyl_array_cfetch(f, gkyl_range_idx(&app->local_ext, next));
    double *qg = gkyl_array_fetch(f, gkyl_range_idx(&app->local_ext, iter.idx));
    // Ghost states of the outgoing fields (linear extrapolation of the fall-off) and of the
    // incoming fields (the fall-off of the boundary cell).
    double q_out[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN], q_in[GKYL_VACUUM_EINSTEIN_FRAME_MAX_EQN];
    for (int c = 0; c < st->num_equations; ++c) {
      double q_flat = (c == 0 || c == 4 || c == 8 || c == 9) ? 1.0 : 0.0;
      int n = (c <= 9 || (c >= 52 && c <= 54)) ? 0 : 1; // Index of the weight: n - 1.
      double fs = ws[n] * (qs[c] - q_flat);
      double fn = wn[n] * (qn[c] - q_flat);
      q_out[c] = q_flat + ((fs + (layer * (fs - fn))) / wg[n]);
      q_in[c] = q_flat + (fs / wg[n]);
    }
    // The face of the edge is the lower face of the boundary cell, or of the first ghost cell.
    int face[3] = {skin[0], skin[1], skin[2]};
    face[dir] = skin[dir] + (edge == GKYL_LOWER_EDGE ? 0 : 1);
    const struct gkyl_wave_cell_geom *cg = gkyl_wave_geom_get(app->geom, face);
    gkyl_wv_vacuum_einstein_characteristic_ghost(
      st->equation, cg->tau1[dir], cg->tau2[dir], cg->norm[dir], (double)-inward, qs, q_out, q_in,
      qg
    );
  }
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
      if (st->lower_bct[d] == GKYL_SPECIES_RADIATIVE) {
        moment_spacetime_apply_characteristic_bc(app, st, d, GKYL_LOWER_EDGE, 1, f);
      }
      if (st->upper_bct[d] == GKYL_SPECIES_RADIATIVE) {
        moment_spacetime_apply_characteristic_bc(app, st, d, GKYL_UPPER_EDGE, 1, f);
      }
      if (st->lower_bct[d] == GKYL_SPECIES_OUTFLOW) {
        moment_spacetime_apply_characteristic_bc(app, st, d, GKYL_LOWER_EDGE, 0, f);
      }
      if (st->upper_bct[d] == GKYL_SPECIES_OUTFLOW) {
        moment_spacetime_apply_characteristic_bc(app, st, d, GKYL_UPPER_EDGE, 0, f);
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

bool
moment_spacetime_source_update(
  gkyl_moment_app *app, struct moment_spacetime *st, double tout, double dt
)
{
  // The checked source step of every cell: a cell whose evolved state is invalid fails the update.
  bool (*step)(const struct gkyl_wv_eqn *, double, double *) =
    st->equation->type == GKYL_EQN_VACUUM_EINSTEIN_CONFORMAL ?
      gkyl_wv_vacuum_einstein_conformal_source_step_checked :
      gkyl_wv_vacuum_einstein_source_step_checked;
  bool success = true;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local);
  while (gkyl_range_iter_next(&iter)) {
    double *q = gkyl_array_fetch(st->fcurr, gkyl_range_idx(&app->local, iter.idx));
    success = step(st->equation, dt, q) && success;
  }
  // A cell that fails on one rank fails the update on every rank.
  double has_failed = success ? 0.0 : 1.0, has_failed_global = 0.0;
  gkyl_comm_allreduce(app->comm, GKYL_DOUBLE, GKYL_MAX, 1, &has_failed, &has_failed_global);
  success = !(has_failed_global > 0.0);
  moment_spacetime_apply_bc(app, tout, st, st->fcurr);

  return success;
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
  if (st->der_damp) {
    gkyl_vacuum_einstein_der_damp_release(st->der_damp);
  }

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
