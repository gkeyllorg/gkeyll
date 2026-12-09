#include <assert.h>
#include <gkyl_gyrokinetic_priv.h>
#include <gkyl_util.h>
#include <gkyl_gk_fluid_moments.h>

/**
 * Read a configuration-space moment array from a file when import is enabled.
 *
 * @param app Gyrokinetic app object.
 * @param arr Output moment array.
 * @param inp Import settings; NULL or GKYL_IC_IMPORT_NONE leaves arr unchanged.
 */
static void
load_projection_moment_from_file(
  struct gkyl_gyrokinetic_app *app, struct gkyl_array *arr,
  const struct gkyl_gyrokinetic_ic_import *inp
)
{
  if (inp == NULL || inp->type == GKYL_IC_IMPORT_NONE) {
    return;
  }

  struct gkyl_array *arr_host = app->use_gpu ? mkarr(false, arr->ncomp, arr->size) :
                                               gkyl_array_acquire(arr);

  struct gkyl_app_restart_status rstat = {.io_status = GKYL_ARRAY_RIO_FOPEN_FAILED};
  rstat.io_status =
    gkyl_comm_array_read(app->comm, &app->grid, &app->local, arr_host, inp->file_name);
  assert(rstat.io_status == GKYL_ARRAY_RIO_SUCCESS);

  gkyl_array_copy(arr, arr_host);
  gkyl_array_release(arr_host);
}

/**
 * Map computational phase-space coordinates using the position and velocity maps.
 *
 * @param xcomp Input computational phase-space coordinates.
 * @param xphys Output mapped position and velocity coordinates.
 * @param ctx Mapping context of type gk_proj_on_basis_c2p_func_ctx.
 */
static void
proj_on_basis_c2p_phase_func(const double *xcomp, double *xphys, void *ctx)
{
  struct gk_proj_on_basis_c2p_func_ctx *c2p_ctx = ctx;
  int cdim = c2p_ctx->cdim; // Assumes update range is a phase range.
  gkyl_position_map_eval_mc2nu(c2p_ctx->pos_map, xcomp, xphys);
  gkyl_velocity_map_eval_c2p(c2p_ctx->vel_map, &xcomp[cdim], &xphys[cdim]);
}

/**
 * Map computational configuration-space coordinates using the position map.
 *
 * @param xcomp Input computational configuration-space coordinates.
 * @param xphys Output mapped configuration-space coordinates.
 * @param ctx Mapping context of type gk_proj_on_basis_c2p_func_ctx.
 */
static void
proj_on_basis_c2p_position_func(const double *xcomp, double *xphys, void *ctx)
{
  struct gk_proj_on_basis_c2p_func_ctx *c2p_ctx = ctx;
  gkyl_position_map_eval_mc2nu(c2p_ctx->pos_map, xcomp, xphys);
}

struct func_gaussian_ctx {
  int cdim; // Configuration space dimension.
  bool is_dir_periodic[GKYL_MAX_CDIM]; // Periodicity in configuration space.
  double box_size[GKYL_MAX_CDIM]; // Size of the box in each direction
  double gaussian_mean[GKYL_MAX_CDIM]; // Center in configuration space.
  double gaussian_std_dev
    [GKYL_MAX_CDIM]; // Sigma in configuration space, function is constant if sigma is 0.
  double f_floor; // Floor value of the distribution.
};

/**
 * Evaluate a Gaussian envelope plus a floor, wrapping distances in periodic directions.
 *
 * @param t Evaluation time.
 * @param xn Configuration-space coordinates.
 * @param fout Output profile value in fout[0].
 * @param ctx Gaussian parameters and periodicity, of type func_gaussian_ctx.
 */
static void
func_gaussian(double t, const double *xn, double *GKYL_RESTRICT fout, void *ctx)
{
  struct func_gaussian_ctx *inp = ctx;
  double envelope = 1.0;
  for (int dir = 0; dir < inp->cdim; ++dir) {
    double dx = xn[dir] - inp->gaussian_mean[dir];
    double sigma = inp->gaussian_std_dev[dir];
    double L = inp->box_size[dir];
    if (inp->is_dir_periodic[dir]) {
      // Periodic wrapping
      dx = fmod(dx + L / 2.0, L);
      if (dx < 0) {
        dx += L;
      }
      dx -= L / 2.0;
    }
    if (sigma > 0.0) {
      envelope *= exp(-dx * dx / (2.0 * sigma * sigma));
    }
  }
  fout[0] = envelope + inp->f_floor;
}

/**
 * Project a prescribed distribution (multiplied by bmag and jacobvel).
 *
 * @param app Gyrokinetic app object.
 * @param gks Species being projected.
 * @param proj Projection object.
 * @param f Output distribution.
 * @param tm Simulation time.
 */
static void
gk_species_projection_calc_proj_func(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_proj *proj, struct gkyl_array *f,
  double tm
)
{
  if (app->use_gpu) {
    gkyl_proj_on_basis_advance(proj->proj_func, tm, &gks->local, proj->proj_host);
    gkyl_array_copy(f, proj->proj_host);
  } else {
    gkyl_proj_on_basis_advance(proj->proj_func, tm, &gks->local, f);
  }
  // Multiply by the gyrocenter coord jacobian (bmag).
  gkyl_dg_mul_conf_phase_op_range(
    &app->basis, &gks->basis, f, app->gk_geom->geo_corn.bmag, f, &app->local, &gks->local
  );
  // Multiply by the velocity-space jacobian.
  gkyl_array_scale_by_cell(f, gks->vel_map->jacobvel);
}

/**
 * Project and scale a moment unless its values were already imported.
 *
 * @param from_file Whether the moment was imported.
 * @param proj_op Moment projection operator.
 * @param tm Simulation time.
 * @param conf_range Configuration-space range.
 * @param arr Output moment array.
 * @param scale_fac Multiplicative factor applied after projection.
 */
static void
project_moment_if_needed(
  bool from_file, struct gkyl_proj_on_basis *proj_op, double tm,
  const struct gkyl_range *conf_range, struct gkyl_array *arr, double scale_fac
)
{
  if (from_file) {
    return;
  }

  gkyl_proj_on_basis_advance(proj_op, tm, conf_range, arr);
  if (scale_fac != 1.0) {
    gkyl_array_scale(arr, scale_fac);
  }
}

/**
 * Import and scale a moment, or create an operator to project it later.
 *
 * @param app Gyrokinetic app object.
 * @param proj Projection data providing the position-map context.
 * @param from_file Whether to import the moment instead of creating a projection operator.
 * @param arr Output moment array for an imported moment.
 * @param import_inp File-import settings, used when from_file is true.
 * @param eval Moment evaluation callback, used when from_file is false.
 * @param ctx Context passed to the evaluation.
 * @param scale_fac Multiplicative factor applied to imported values.
 * @param proj_on_basis Output projection operator, set only when from_file is false.
 */
static void
init_moment_from_import_or_proj(
  struct gkyl_gyrokinetic_app *app, struct gk_proj *proj, bool from_file, struct gkyl_array *arr,
  const struct gkyl_gyrokinetic_ic_import *import_inp, evalf_t eval, void *ctx, double scale_fac,
  struct gkyl_proj_on_basis **proj_on_basis
)
{
  if (from_file) {
    load_projection_moment_from_file(app, arr, import_inp);
    if (scale_fac != 1.0) {
      gkyl_array_scale(arr, scale_fac);
    }
    return;
  }

  *proj_on_basis = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &app->grid,
    .basis = &app->basis,
    .qtype = GKYL_GAUSS_QUAD,
    .num_quad = app->basis.poly_order + 1,
    .num_ret_vals = 1,
    .eval = eval,
    .ctx = ctx,
    .c2p_func = proj_on_basis_c2p_position_func,
    .c2p_func_ctx = &proj->proj_on_basis_c2p_ctx,
  });
}

/**
 * Project a Maxwellian or bi-Maxwellian distribution from primitive moments.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species being projected.
 * @param proj Projection object.
 * @param f Output distribution.
 * @param tm Evaluation time.
 */
static void
gk_species_projection_from_prim_moms_kinetic(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_proj *proj, struct gkyl_array *f,
  double tm
)
{
  if (!proj->proj_max) {
    struct gkyl_gk_maxwellian_proj_on_basis_inp inp_proj = {
      .phase_grid = &gks->grid,
      .conf_basis = &app->basis,
      .phase_basis = &gks->basis,
      .conf_range = &app->local,
      .conf_range_ext = &app->local_ext,
      .vel_range = &gks->local_vel,
      .gk_geom = app->gk_geom,
      .vel_map = gks->vel_map,
      .quad_type = proj->quad_type,
      .mass = gks->info.mass,
      .bimaxwellian = proj->bimaxwellian,
      .divide_jacobgeo = false, // final Jacobian multiplication will be handled in advance
      .use_gpu = app->use_gpu,
    };
    proj->proj_max = gkyl_gk_maxwellian_proj_on_basis_inew(&inp_proj);
  }
  gkyl_gk_maxwellian_proj_on_basis_advance(
    proj->proj_max, &gks->local, &app->local, proj->prim_moms, false, f
  );
}

/**
 * Convert primitive moments to J*(rho, M_parallel, E, p_perp/B), using T_perp=T for isotropy.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species being projected.
 * @param proj Projection data and selected operators.
 * @param f Output configuration-space array of Jacobian-weighted conservative moments.
 * @param tm Evaluation time.
 */
static void
gk_species_projection_from_prim_moms_fluid(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_proj *proj, struct gkyl_array *f,
  double tm
)
{
  int nb = app->basis.num_basis;
  gkyl_array_clear(f, 0.0);
  gkyl_array_clear(proj->fluid_prim, 0.0);
  gkyl_array_set_offset_ncoeff_range(
    proj->fluid_prim, 1.0, proj->prim_moms, 3 * nb, 0, 0, &app->local
  );
  // Supply Tperp from T for an isotropic input.
  int tperp = proj->proj_id == GKYL_PROJ_MAXWELLIAN_PRIM ? 2 : 3;
  gkyl_array_set_offset_ncoeff_range(
    proj->fluid_prim, 1.0, proj->prim_moms, nb, tperp * nb, 3 * nb, &app->local
  );
  gkyl_gk_fluid_moments_from_prim(
    gks->m0.gf_moms, &app->local, proj->fluid_prim, app->gk_geom->geo_int.jacobgeo, f
  );
}

/**
 * Prepare density, parallel flow, and T/m, then construct the (Maxwellian) kinetic or fluid state.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species being projected.
 * @param proj Projection object.
 * @param f Output distribution or conservative fluid moments.
 * @param tm Simulation time.
 */
static void
gk_species_projection_calc_max_prim(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_proj *proj, struct gkyl_array *f,
  double tm
)
{
  if (proj->maxwellian_moms_from_file) {
    gkyl_array_copy(proj->prim_moms, proj->prim_moms_host);
    proj->from_moms_func(app, gks, proj, f, tm);
    return;
  }

  project_moment_if_needed(proj->dens_from_file, proj->proj_dens, tm, &app->local, proj->dens, 1.0);
  project_moment_if_needed(proj->upar_from_file, proj->proj_upar, tm, &app->local, proj->upar, 1.0);
  project_moment_if_needed(
    proj->temp_from_file, proj->proj_temp, tm, &app->local, proj->vtsq, 1.0 / gks->info.mass
  );

  // proj_maxwellian expects the primitive moments as a single array.
  gkyl_array_set_offset(proj->prim_moms_host, 1.0, proj->dens, 0 * app->basis.num_basis);
  gkyl_array_set_offset(proj->prim_moms_host, 1.0, proj->upar, 1 * app->basis.num_basis);
  gkyl_array_set_offset(proj->prim_moms_host, 1.0, proj->vtsq, 2 * app->basis.num_basis);

  // Copy the contents into the array we will use (potentially on GPUs).
  gkyl_array_copy(proj->prim_moms, proj->prim_moms_host);
  proj->from_moms_func(app, gks, proj, f, tm);
}

/**
 * Prepare density, parallel flow, T_parallel/m, and T_perp/m, then construct the state.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species being projected.
 * @param proj Projection object.
 * @param f Output distribution or conservative fluid moments.
 * @param tm Simulation time.
 */
static void
gk_species_projection_calc_bimax(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_proj *proj, struct gkyl_array *f,
  double tm
)
{
  if (proj->bimaxwellian_moms_from_file) {
    gkyl_array_copy(proj->prim_moms, proj->prim_moms_host);
    proj->from_moms_func(app, gks, proj, f, tm);
    return;
  }

  project_moment_if_needed(proj->dens_from_file, proj->proj_dens, tm, &app->local, proj->dens, 1.0);
  project_moment_if_needed(proj->upar_from_file, proj->proj_upar, tm, &app->local, proj->upar, 1.0);
  project_moment_if_needed(
    proj->temppar_from_file, proj->proj_temppar, tm, &app->local, proj->vtsqpar,
    1.0 / gks->info.mass
  );
  project_moment_if_needed(
    proj->tempperp_from_file, proj->proj_tempperp, tm, &app->local, proj->vtsqperp,
    1.0 / gks->info.mass
  );

  // proj_bimaxwellian expects the primitive moments as a single array.
  gkyl_array_set_offset(proj->prim_moms_host, 1.0, proj->dens, 0 * app->basis.num_basis);
  gkyl_array_set_offset(proj->prim_moms_host, 1.0, proj->upar, 1 * app->basis.num_basis);
  gkyl_array_set_offset(proj->prim_moms_host, 1.0, proj->vtsqpar, 2 * app->basis.num_basis);
  gkyl_array_set_offset(proj->prim_moms_host, 1.0, proj->vtsqperp, 3 * app->basis.num_basis);

  // Copy the contents into the array we will use (potentially on GPUs).
  gkyl_array_copy(proj->prim_moms, proj->prim_moms_host);
  proj->from_moms_func(app, gks, proj, f, tm);
}

/**
 * Construct a Maxwellian from Gaussian-profile moments, temporarily disabling LTE correction.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species being projected.
 * @param proj Projection data and selected operators.
 * @param f Output Maxwellian distribution copied from the LTE array.
 * @param tm Simulation time.
 */
static void
gk_species_projection_calc_max_gauss(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_proj *proj, struct gkyl_array *f,
  double tm
)
{
  bool correct_mom_setting = gks->lte.correct_all_moms;
  gks->lte.correct_all_moms = false; // Turn off moment correction for the max gauss projection.
  const struct gkyl_array *f_max = gk_species_lte_from_moms(app, gks, &gks->lte, proj->prim_moms);
  gkyl_array_copy(f, f_max);
  gks->lte.correct_all_moms = correct_mom_setting; // Reset to original setting.
}

static void
gk_species_projection_calc_disabled(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_proj *proj, struct gkyl_array *f,
  double tm
)
{
}

/**
 * Correct the projected distribution to match the requested primitive moments.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species being projected.
 * @param proj Projection object.
 * @param f Distribution to correct in place.
 * @param tm Simulation time.
 */
static void
gk_species_projection_correct_all_moms(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_proj *proj, struct gkyl_array *f,
  double tm
)
{
  struct gkyl_gk_maxwellian_correct_status status_corr;
  status_corr = gkyl_gk_maxwellian_correct_all_moments(
    proj->corr_max, f, proj->prim_moms, &gks->local, &app->local
  );
}

static void
gk_species_projection_correct_all_moms_disabled(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_proj *proj, struct gkyl_array *f,
  double tm
)
{
}

static void
gk_species_projection_zero(double tm, const double *xn, double *out, void *ctx)
{
  out[0] = 0.0;
}

/**
 * Initialize primitive-moment imports or projections and kinetic or fluid conversion data.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param inp Projection inputs.
 * @param proj Projection object to initialize.
 */
static void
init_maxwellian_bimaxwellian(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gkyl_gyrokinetic_projection inp,
  struct gk_proj *proj
)
{
  if (gks->is_fluid) {
    if (!inp.upar) {
      inp.upar = gk_species_projection_zero;
    }
  }
  bool maxwellian_moms_from_file = proj->proj_id == GKYL_PROJ_MAXWELLIAN_PRIM &&
                                   inp.maxwellian_moms_import.type != GKYL_IC_IMPORT_NONE;
  proj->maxwellian_moms_from_file = maxwellian_moms_from_file;
  bool bimaxwellian_moms_from_file = proj->proj_id == GKYL_PROJ_BIMAXWELLIAN &&
                                     inp.bimaxwellian_moms_import.type != GKYL_IC_IMPORT_NONE;
  proj->bimaxwellian_moms_from_file = bimaxwellian_moms_from_file;

  // Determine whether we import the primitive moments from files or compute them from functions.
  proj->dens_from_file = inp.density_import.type != GKYL_IC_IMPORT_NONE;
  proj->upar_from_file = inp.upar_import.type != GKYL_IC_IMPORT_NONE;
  proj->temp_from_file = inp.temp_import.type != GKYL_IC_IMPORT_NONE;
  proj->temppar_from_file = inp.temppar_import.type != GKYL_IC_IMPORT_NONE;
  proj->tempperp_from_file = inp.tempperp_import.type != GKYL_IC_IMPORT_NONE;

  if (maxwellian_moms_from_file) {
    proj->dens_from_file = true;
    proj->upar_from_file = true;
    proj->temp_from_file = true;
  } else if (bimaxwellian_moms_from_file) {
    proj->dens_from_file = true;
    proj->upar_from_file = true;
    proj->temppar_from_file = true;
    proj->tempperp_from_file = true;
  }

  // prim_moms_host is a combined array of all the projected moments
  int prim_moms_ncomp = proj->proj_id == GKYL_PROJ_MAXWELLIAN_PRIM ? 3 : 4;
  proj->prim_moms_host =
    mkarr(false, prim_moms_ncomp * app->basis.num_basis, app->local_ext.volume);
  proj->prim_moms = mkarr(app->use_gpu, proj->prim_moms_host->ncomp, proj->prim_moms_host->size);

  proj->dens = mkarr(false, app->basis.num_basis, app->local_ext.volume);
  proj->upar = mkarr(false, app->basis.num_basis, app->local_ext.volume);
  if (proj->proj_id == GKYL_PROJ_MAXWELLIAN_PRIM) {
    proj->vtsq = mkarr(false, app->basis.num_basis, app->local_ext.volume);
  } else if (proj->proj_id == GKYL_PROJ_BIMAXWELLIAN) {
    proj->vtsqpar = mkarr(false, app->basis.num_basis, app->local_ext.volume);
    proj->vtsqperp = mkarr(false, app->basis.num_basis, app->local_ext.volume);
  }

  bool bimaxwellian = false;
  if (maxwellian_moms_from_file) {
    load_projection_moment_from_file(app, proj->prim_moms_host, &inp.maxwellian_moms_import);
  } else if (bimaxwellian_moms_from_file) {
    bimaxwellian = true;
    load_projection_moment_from_file(app, proj->prim_moms_host, &inp.bimaxwellian_moms_import);
  } else {
    init_moment_from_import_or_proj(
      app, proj, proj->dens_from_file, proj->dens, &inp.density_import, inp.density,
      inp.ctx_density, 1.0, &proj->proj_dens
    );
    init_moment_from_import_or_proj(
      app, proj, proj->upar_from_file, proj->upar, &inp.upar_import, inp.upar, inp.ctx_upar, 1.0,
      &proj->proj_upar
    );
    if (proj->proj_id == GKYL_PROJ_MAXWELLIAN_PRIM) {
      init_moment_from_import_or_proj(
        app, proj, proj->temp_from_file, proj->vtsq, &inp.temp_import, inp.temp, inp.ctx_temp,
        1.0 / gks->info.mass, &proj->proj_temp
      );
    } else {
      bimaxwellian = true;
      init_moment_from_import_or_proj(
        app, proj, proj->temppar_from_file, proj->vtsqpar, &inp.temppar_import, inp.temppar,
        inp.ctx_temppar, 1.0 / gks->info.mass, &proj->proj_temppar
      );
      init_moment_from_import_or_proj(
        app, proj, proj->tempperp_from_file, proj->vtsqperp, &inp.tempperp_import, inp.tempperp,
        inp.ctx_tempperp, 1.0 / gks->info.mass, &proj->proj_tempperp
      );
    }
  }

  proj->proj_max = 0;
  proj->correct_all_moms = false;
  if (gks->is_fluid) {
    proj->fluid_prim = mkarr(app->use_gpu, 4 * app->basis.num_basis, app->local_ext.volume);
    return;
  }

  // Maxwellian (or bi-Maxwellian) projection updater is allocated lazily on first projection so
  // static IC/source projections can reclaim generic GPU buffers right after projection.
  proj->bimaxwellian = bimaxwellian;
  proj->quad_type = inp.quad_type;
  proj->proj_max = 0;

  proj->correct_all_moms = false;
  if (inp.correct_all_moms) {
    proj->correct_all_moms = true;

    int max_iter = inp.max_iter > 0 ? inp.max_iter : 100;
    double iter_eps = inp.iter_eps > 0 ? inp.iter_eps : 1e-12;
    bool use_last_converged = inp.use_last_converged;

    // Maxwellian correction updater
    struct gkyl_gk_maxwellian_correct_inp inp_corr = {
      .phase_grid = &gks->grid,
      .conf_basis = &app->basis,
      .phase_basis = &gks->basis,
      .conf_range = &app->local,
      .conf_range_ext = &app->local_ext,
      .vel_range = &gks->local_vel,
      .gk_geom = app->gk_geom,
      .vel_map = gks->vel_map,
      .mass = gks->info.mass,
      .bimaxwellian = bimaxwellian,
      .divide_jacobgeo = false, // final Jacobian multiplication will be handled in advance
      .max_iter = max_iter,
      .eps = iter_eps,
      .use_last_converged = use_last_converged,
      .use_gpu = app->use_gpu,
    };
    proj->corr_max = gkyl_gk_maxwellian_correct_inew(&inp_corr);
  }
}

/**
 * Initialize a normalized Gaussian density profile and its Maxwellian primitive moments.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species object.
 * @param inp Projection inputs.
 * @param proj Projection object to initialize.
 */
static void
init_maxwellian_gaussian(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gkyl_gyrokinetic_projection inp,
  struct gk_proj *proj
)
{
  // Fill the box_size attribute of the projection (used for periodicity).
  struct func_gaussian_ctx fg_ctx;
  fg_ctx.cdim = app->cdim;
  fg_ctx.f_floor = inp.f_floor;
  for (int dir = 0; dir < app->cdim; ++dir) {
    fg_ctx.gaussian_mean[dir] = inp.gaussian_mean[dir];
    fg_ctx.gaussian_std_dev[dir] = inp.gaussian_std_dev[dir];
    fg_ctx.box_size[dir] = app->grid.upper[dir] - app->grid.lower[dir];
  }
  // By default, set all directions to non-periodic.
  for (int dir = 0; dir < GKYL_MAX_CDIM; ++dir) {
    fg_ctx.is_dir_periodic[dir] = false;
  }

  // Set periodicity for last dim if we are in IWL, and all other directions defined by the user.
  // First recover the BCs of the last config. space dimension for this species from the user input.
  struct gkyl_gyrokinetic_bc *bc_lo =
    gk_fetch_bc_with_dir_edge(gks->info.bcs, 2 * app->cdim, app->cdim - 1, GKYL_LOWER_EDGE);
  struct gkyl_gyrokinetic_bc *bc_up =
    gk_fetch_bc_with_dir_edge(gks->info.bcs, 2 * app->cdim, app->cdim - 1, GKYL_UPPER_EDGE);
  if (bc_lo != 0 && bc_up != 0) {
    // Apply periodicity condition if both edges are IWL.
    fg_ctx.is_dir_periodic[app->cdim - 1] = app->gk_geom->has_LCFS ||
                                            (bc_lo->type == GKYL_BC_GK_SPECIES_TWISTSHIFT &&
                                             bc_up->type == GKYL_BC_GK_SPECIES_TWISTSHIFT);
  }

  // Set periodicity also according to the global app settings.
  for (int i = 0; i < app->num_periodic_dir; ++i) {
    fg_ctx.is_dir_periodic[app->periodic_dirs[i]] = true;
  }

  struct gkyl_array *shape_ho = mkarr(false, app->basis.num_basis, app->local_ext.volume);
  struct gkyl_proj_on_basis *proj_gaussian = gkyl_proj_on_basis_new(
    &app->grid, &app->basis, app->poly_order + 1, 1,
    inp.configuration_profile ? inp.configuration_profile : func_gaussian,
    inp.configuration_profile ? inp.configuration_profile_ctx : &fg_ctx
  );
  proj->gaussian_profile = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);

  gkyl_proj_on_basis_advance(proj_gaussian, 0, &app->local, shape_ho);
  gkyl_array_copy(proj->gaussian_profile, shape_ho);

  gkyl_proj_on_basis_release(proj_gaussian);
  gkyl_array_release(shape_ho);

  // Build the integrant Jacobian * s(x), to normalize the shape function, and integrate it.
  struct gkyl_array *integrant = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
  double *integral = gkyl_calloc_hodev(app->use_gpu, 1, sizeof(double));
  double *red_integral = gkyl_calloc_hodev(app->use_gpu, 1, sizeof(double));
  struct gkyl_array_integrate *int_op = gkyl_array_integrate_new(
    &app->grid, &app->basis, 1, GKYL_ARRAY_INTEGRATE_OP_NONE, app->use_gpu
  );
  double red_integral_ho[1];

  gkyl_dg_mul_op_range(
    &app->basis, 0, integrant, 0, app->gk_geom->geo_int.jacobgeo, 0, proj->gaussian_profile,
    &app->local
  );
  gkyl_array_integrate_advance(int_op, integrant, 1.0, NULL, &app->local, NULL, integral);
  gkyl_comm_allreduce(app->comm, GKYL_DOUBLE, GKYL_SUM, 1, integral, red_integral);

  if (app->use_gpu) {
    gkyl_cu_memcpy(red_integral_ho, red_integral, sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(red_integral_ho, red_integral, sizeof(double));
  }
  gkyl_free_hodev(app->use_gpu, integral);
  gkyl_free_hodev(app->use_gpu, red_integral);
  gkyl_array_release(integrant);
  gkyl_array_integrate_release(int_op);
  // Scale the shape configuration function
  gkyl_array_scale(proj->gaussian_profile, 1.0 / red_integral_ho[0]);
  // We can now build the moments of the projection.
  proj->prim_moms = mkarr(app->use_gpu, 4 * app->basis.num_basis, app->local_ext.volume);
  // Density
  gkyl_array_set_offset(
    proj->prim_moms, inp.total_num_particles + inp.f_floor, proj->gaussian_profile,
    0 * app->basis.num_basis
  );
  // Parallel velocity
  gkyl_array_set_offset(proj->prim_moms, 0.0, proj->gaussian_profile, 1 * app->basis.num_basis);
  // Temperature
  assert(inp.temp_max > 0);
  double vdim_phys = gks->info.vdim == 1 ? 1.0 : 3.0;
  double temp = inp.total_num_particles == 0 ?
                  inp.temp_max / 2.0 :
                  2. / vdim_phys * inp.total_kin_energy / inp.total_num_particles;
  temp = temp > inp.temp_max ? inp.temp_max : temp; // saturate to max temperature.
  double dg_norm = pow(sqrt(2.0), app->cdim);
  gkyl_array_shiftc(proj->prim_moms, dg_norm * temp / gks->info.mass, 2 * app->basis.num_basis);
  // Moment correction
  proj->correct_all_moms = inp.correct_all_moms;
}

/**
 * Project a distribution, apply optional moment correction, and multiply by the configuration Jacobian.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species being projected.
 * @param proj Projection data and selected operators.
 * @param f Output Jacobian-weighted phase-space distribution.
 * @param tm Time at which to evaluate the projection.
 */
static void
gk_species_projection_calc_kinetic(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_proj *proj, struct gkyl_array *f,
  double tm
)
{
  proj->projection_calc(app, gks, proj, f, tm);
  proj->moms_correct(app, gks, proj, f, tm);
  // Multiply by the configuration space jacobian.
  gkyl_dg_mul_conf_phase_op_range(
    &app->basis, &gks->basis, f, app->gk_geom->geo_int.jacobgeo, f, &app->local, &gks->local
  );
}

/**
 * Release arrays and operators allocated for the selected projection.
 *
 * @param app Gyrokinetic app object.
 * @param proj Projection object whose resources are released.
 */
static void
gk_species_projection_release_impl(
  const struct gkyl_gyrokinetic_app *app, const struct gk_proj *proj
)
{
  if (proj->proj_id == GKYL_PROJ_FUNC) {
    gkyl_proj_on_basis_release(proj->proj_func);
    if (app->use_gpu) {
      gkyl_array_release(proj->proj_host);
    }
  } else if (proj->proj_id == GKYL_PROJ_MAXWELLIAN_PRIM ||
             proj->proj_id == GKYL_PROJ_BIMAXWELLIAN) {
    gkyl_array_release(proj->dens);
    gkyl_array_release(proj->upar);
    gkyl_array_release(proj->prim_moms_host);
    gkyl_array_release(proj->prim_moms);
    if (!proj->dens_from_file) {
      gkyl_proj_on_basis_release(proj->proj_dens);
    }
    if (!proj->upar_from_file) {
      gkyl_proj_on_basis_release(proj->proj_upar);
    }
    if (proj->proj_max) {
      gkyl_gk_maxwellian_proj_on_basis_release(proj->proj_max);
    }
    if (proj->fluid_prim) {
      gkyl_array_release(proj->fluid_prim);
    }

    if (proj->proj_id == GKYL_PROJ_MAXWELLIAN_PRIM) {
      gkyl_array_release(proj->vtsq);
      if (!proj->temp_from_file) {
        gkyl_proj_on_basis_release(proj->proj_temp);
      }
    } else if (proj->proj_id == GKYL_PROJ_BIMAXWELLIAN) {
      gkyl_array_release(proj->vtsqpar);
      gkyl_array_release(proj->vtsqperp);
      if (!proj->temppar_from_file) {
        gkyl_proj_on_basis_release(proj->proj_temppar);
      }
      if (!proj->tempperp_from_file) {
        gkyl_proj_on_basis_release(proj->proj_tempperp);
      }
    }

    if (proj->correct_all_moms) {
      gkyl_gk_maxwellian_correct_release(proj->corr_max);
    }
  } else if (proj->proj_id == GKYL_PROJ_MAXWELLIAN_GAUSSIAN) {
    gkyl_array_release(proj->gaussian_profile);
    gkyl_array_release(proj->prim_moms);
  }
}

/**
 * Apply the selected projection to produce Jacobian-weighted conservative fluid moments.
 *
 * @param app Gyrokinetic app object.
 * @param gks Species being projected.
 * @param proj Projection data and selected operators.
 * @param f Output configuration-space array of conservative moments.
 * @param tm Time at which to evaluate the projection.
 */
static void
gk_species_projection_calc_fluid(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_proj *proj, struct gkyl_array *f,
  double tm
)
{
  proj->projection_calc(app, gks, proj, f, tm);
}

void
gk_species_projection_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gkyl_gyrokinetic_projection inp,
  struct gk_proj *proj
)
{
  *proj = (struct gk_proj){0};
  proj->proj_id = inp.proj_id;

  if (gks->is_fluid && inp.proj_id != GKYL_PROJ_MAXWELLIAN_PRIM &&
      inp.proj_id != GKYL_PROJ_BIMAXWELLIAN) {
    gkyl_exit("Fluid charged species require Maxwellian or bi-Maxwellian primitive projection.");
  }

  proj->calc_func = gks->is_fluid ? gk_species_projection_calc_fluid :
                                    gk_species_projection_calc_kinetic;
  proj->from_moms_func = gks->is_fluid ? gk_species_projection_from_prim_moms_fluid :
                                         gk_species_projection_from_prim_moms_kinetic;
  proj->release_func = gk_species_projection_release_impl;

  // Context for c2p function passed to proj_on_basis.
  proj->proj_on_basis_c2p_ctx.cdim = app->cdim;
  proj->proj_on_basis_c2p_ctx.vdim = gks->local_vel.ndim;
  proj->proj_on_basis_c2p_ctx.vel_map = gks->vel_map;
  proj->proj_on_basis_c2p_ctx.pos_map = app->position_map;
  if (proj->proj_id == GKYL_PROJ_FUNC) {
    proj->proj_func = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
      .grid = &gks->grid,
      .basis = &gks->basis,
      .qtype = GKYL_GAUSS_QUAD,
      .num_quad = app->basis.poly_order + 1,
      .num_ret_vals = 1,
      .eval = inp.func,
      .ctx = inp.ctx_func,
      .c2p_func = proj_on_basis_c2p_phase_func,
      .c2p_func_ctx = &proj->proj_on_basis_c2p_ctx,
    });
    if (app->use_gpu) {
      proj->proj_host = mkarr(false, gks->basis.num_basis, gks->local_ext.volume);
    }

    proj->projection_calc = gk_species_projection_calc_proj_func;
    proj->moms_correct = gk_species_projection_correct_all_moms_disabled;
  } else {
    if (proj->proj_id == GKYL_PROJ_MAXWELLIAN_PRIM || proj->proj_id == GKYL_PROJ_BIMAXWELLIAN) {
      init_maxwellian_bimaxwellian(app, gks, inp, proj);
      proj->projection_calc = proj->proj_id == GKYL_PROJ_MAXWELLIAN_PRIM ?
                                gk_species_projection_calc_max_prim :
                                gk_species_projection_calc_bimax;
    } else if (proj->proj_id == GKYL_PROJ_MAXWELLIAN_GAUSSIAN) {
      init_maxwellian_gaussian(app, gks, inp, proj);
      proj->projection_calc = gk_species_projection_calc_max_gauss;
    }
    proj->moms_correct = proj->correct_all_moms ? gk_species_projection_correct_all_moms :
                                                  gk_species_projection_correct_all_moms_disabled;
  }
}

void
gk_species_projection_calc(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_proj *proj, struct gkyl_array *f,
  double tm
)
{
  proj->calc_func(app, gks, proj, f, tm);
}

void
gk_species_projection_reclaim(struct gk_proj *proj)
{
  if ((proj->proj_id == GKYL_PROJ_MAXWELLIAN_PRIM || proj->proj_id == GKYL_PROJ_BIMAXWELLIAN) &&
      proj->proj_max) {
    gkyl_gk_maxwellian_proj_on_basis_release(proj->proj_max);
    proj->proj_max = 0;
  }
}

void
gk_species_projection_release(const struct gkyl_gyrokinetic_app *app, const struct gk_proj *proj)
{
  proj->release_func(app, proj);
}
