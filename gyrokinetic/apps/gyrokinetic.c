#include <gkyl_gyrokinetic_geometry_diag_priv.h>
#include <gkyl_tok_geo_wall_trial_priv.h>
#include <gkyl_gk_geometry_priv.h>
#include <stdarg.h>
#include <stdint.h>

#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_rio_priv.h>
#include <gkyl_basis.h>
#include <gkyl_comm_io.h>
#include <gkyl_dflt.h>
#include <gkyl_dynvec.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_null_comm.h>
#include <gkyl_nodal_ops.h>
#include <gkyl_translate_dim.h>
#include <gkyl_util.h>

#include <gkyl_gyrokinetic_priv.h>
#include <gkyl_app_priv.h>

#include <mpack.h>

// These keys select internal app behavior or describe provenance, not user data.
static void
gyrokinetic_check_input_metadata(const struct gkyl_gyrokinetic_metadata_inp *input)
{
  for (int i = 0; i < input->num_attributes; ++i) {
    const char *key = input->attributes[i].key;
    if (strcmp(key, "is_multib") == 0 || strcmp(key, "input_metadata_keys") == 0 ||
        strcmp(key, "block") == 0) {
      int size = gkyl_calc_strlen("Input metadata key \"%s\" is reserved by Gkeyll.", key) + 1;
      char message[size];
      snprintf(message, size, "Input metadata key \"%s\" is reserved by Gkeyll.", key);
      gkyl_exit(message);
    }
  }
}

struct gkyl_msgpack_map_elem *
gyrokinetic_app_input_metadata(
  int num_defaults, const struct gkyl_msgpack_map_elem *defaults,
  const struct gkyl_gyrokinetic_metadata_inp *input, int *num_metadata
)
{
  gyrokinetic_check_input_metadata(input);
  const char *keys[input->num_attributes > 0 ? input->num_attributes : 1];
  for (int i = 0; i < input->num_attributes; ++i) {
    keys[i] = input->attributes[i].key;
  }
  struct gkyl_msgpack_map_elem origin = {
    .key = "input_metadata_keys",
    .elem_type = GKYL_MP_STRING_ARRAY,
    .sarray = {.size = input->num_attributes, .data = keys},
  };
  int lengths[] = {num_defaults, input->num_attributes, 1};
  const struct gkyl_msgpack_map_elem *lists[] = {defaults, input->attributes, &origin};
  return gkyl_msgpack_map_elem_union(3, lengths, lists, num_metadata);
}

void
gyrokinetic_cuts_check(
  struct gkyl_gyrokinetic_app *app, struct gkyl_comm *comm, const int *cuts, FILE *iostream
)
{
  // A temporary function that checks the consistency of the communicator and
  // cuts provided for a simulation (e.g at the moment we only decompose along
  // z, and we need to check that cuts meets that requirement).
  int cdim = app->cdim;

  // Create decomposition.
  int cuts_used[cdim];
#ifdef GKYL_HAVE_MPI
  for (int d = 0; d < cdim; d++) {
    cuts_used[d] = cuts[d];
  }
#else
  for (int d = 0; d < cdim; d++) {
    cuts_used[d] = 1;
  }
#endif

  int comm_rank, comm_size;
  gkyl_comm_get_rank(comm, &comm_rank);
  gkyl_comm_get_size(comm, &comm_size);

  int ncuts = 1;
  for (int d = 0; d < cdim; d++) {
    ncuts *= cuts_used[d];
  }

  if (ncuts != comm_size) {
    if (comm_rank == 0) {
      fprintf(
        iostream, "\n*** Number of ranks, %d, does not match total cuts, %d!\n\n", comm_size, ncuts
      );
    }
    assert(false);
  }

  for (int d = 0; d < cdim - 1; d++) {
    if (cuts_used[d] > 1) {
      if (comm_rank == 0) {
        fprintf(
          iostream,
          "\n*** Parallelization only allowed in z. Number of ranks, %d, in direction %d cannot be "
          "> 1!\n\n",
          cuts_used[d], d
        );
      }
      assert(false);
    }
  }

  if (app->grid.cells[cdim - 1] % cuts_used[cdim - 1] != 0) {
    if (comm_rank == 0) {
      fprintf(
        iostream, "\n*** Number of cells in z, %d, not divisible by number of cuts, %d!\n\n",
        app->grid.cells[cdim - 1], cuts_used[cdim - 1]
      );
    }
    assert(false);
  }
}

void
gyrokinetic_deflate_delta_ts(
  struct gkyl_gyrokinetic_app *app, struct gkyl_array *delta_ts, const struct gkyl_range *lower,
  const struct gkyl_range *upper
)
{
  // Deflate the array that holds the shift for TS BCs from 3D to 1D.
  if (app->cdim < 3) {
    return; // Nothing to deflate.
  }

  // First copy the surface delta_ts from its 3D array to a 2D array.
  struct gkyl_range local_skin_perp;
  struct gkyl_translate_dim *transd_2d_1d;
  struct gkyl_array *buffer_perp;

  struct gkyl_array *delta_ts_x_dev =
    mkarr(app->use_gpu, app->delta_ts_x_lo->ncomp, app->delta_ts_x_lo->size);

  // Lower z boundary.
  gkyl_range_init(&local_skin_perp, app->cdim - 1, lower->lower, lower->upper);
  buffer_perp = mkarr(app->use_gpu, delta_ts->ncomp, local_skin_perp.volume);
  gkyl_array_copy_range_to_range(buffer_perp, delta_ts, &local_skin_perp, lower);

  transd_2d_1d = gkyl_translate_dim_new(
    app->cdim - 1, app->gk_geom->surf_basis, 1, app->delta_ts_x_basis, 1, GKYL_NO_EDGE, app->use_gpu
  );
  gkyl_translate_dim_advance(
    transd_2d_1d, &local_skin_perp, &app->delta_ts_x_rng, buffer_perp, 1, delta_ts_x_dev
  );
  gkyl_translate_dim_release(transd_2d_1d);
  gkyl_array_release(buffer_perp);
  gkyl_array_copy(app->delta_ts_x_lo, delta_ts_x_dev);

  // Upper z boundary.
  gkyl_range_init(&local_skin_perp, app->cdim - 1, upper->lower, upper->upper);
  buffer_perp = mkarr(app->use_gpu, delta_ts->ncomp, local_skin_perp.volume);
  gkyl_array_copy_range_to_range(buffer_perp, delta_ts, &local_skin_perp, upper);

  transd_2d_1d = gkyl_translate_dim_new(
    app->cdim - 1, app->gk_geom->surf_basis, 1, app->delta_ts_x_basis, 1, GKYL_NO_EDGE, app->use_gpu
  );
  gkyl_translate_dim_advance(
    transd_2d_1d, &local_skin_perp, &app->delta_ts_x_rng, buffer_perp, 1, delta_ts_x_dev
  );
  gkyl_translate_dim_release(transd_2d_1d);
  gkyl_array_release(buffer_perp);
  gkyl_array_copy(app->delta_ts_x_up, delta_ts_x_dev);
  gkyl_array_release(delta_ts_x_dev);

  // The shift for TSBCs must come from the physical ends.
  int comm_size;
  gkyl_comm_get_size(app->comm, &comm_size);
  gkyl_comm_array_bcast_host(app->comm, app->delta_ts_x_lo, app->delta_ts_x_lo, 0);
  gkyl_comm_array_bcast_host(app->comm, app->delta_ts_x_up, app->delta_ts_x_up, comm_size - 1);
}

/**
 * Derive periodic twist shifts from the two physical endpoint phases.
 * Deflation is linear, so subtracting after projection avoids modifying any
 * geometry and works even when a rank has only one parallel cell.
 *
 * @param app Single-block app with raw geometry and 1D shift storage initialized.
 */
void
gyrokinetic_calc_periodic_ts_shift(struct gkyl_gyrokinetic_app *app)
{
  int par_dir = app->cdim - 1;
  const struct gkyl_range *lower = app->gk_geom->has_LCFS ? &app->local_lower_skin_par_core :
                                                            &app->local_lower_skin[par_dir];
  const struct gkyl_range *upper = app->gk_geom->has_LCFS ? &app->local_upper_ghost_par_core :
                                                            &app->local_upper_ghost[par_dir];
  gyrokinetic_deflate_delta_ts(app, app->gk_geom->geo_surf[par_dir].deltats, lower, upper);

  // Lower receives upper-minus-lower; upper receives its negative.
  gkyl_array_accumulate(app->delta_ts_x_up, -1.0, app->delta_ts_x_lo);
  gkyl_array_set(app->delta_ts_x_lo, 1.0, app->delta_ts_x_up);
  gkyl_array_scale(app->delta_ts_x_up, -1.0);
}

// Resolve the generated equilibrium before constructing any configuration grid.
// The caller's mutable input is normalized in place.
static bool
gyrokinetic_prepare_miller(struct gkyl_gk *gk)
{
  if (gk->geometry.geometry_id != GKYL_GEOMETRY_MILLER) {
    return true;
  }

  struct gkyl_comm *comm = gk->parallelism.comm;
  int rank = 0, failure = 0, global_failure = 0;
  if (comm) {
    gkyl_comm_get_rank(comm, &rank);
  }

  struct gkyl_gen_miller_eqdsk_inp inp = gk->geometry.miller_grid_info;

  // Perform basic checks.
  const char *error = NULL;
  if (gk->cdim < 2 || gk->cdim > 3 || gk->cells[0] <= 0 ||
      gkyl_msgpack_map_elem_get_uint(
        gk->metadata.num_attributes, gk->metadata.attributes, "is_multib"
      )) {
    error = "Miller initialization supports single-block 2x/3x simulations";
  } else if (gk->geometry.efit_info.eqdsk_cocos_index != 0 &&
             gk->geometry.efit_info.eqdsk_cocos_index != 3) {
    error = "GKYL_GEOMETRY_MILLER generates COCOS 3 equilibria; "
            "eqdsk_cocos_index must be 0 (default) or 3";
  } else if (inp.input_coord_limits_type[1] == GKYL_GK_GEOMETRY_COORD_BINORMAL_LENGTH &&
             gk->cdim != 3) {
    error = "Miller binormal length bounds require a 3x simulation";
  } else if (inp.input_coord_limits_type[2] == GKYL_GK_GEOMETRY_COORD_PARALLEL_THETA_MILLER &&
             gk->cdim != 3) {
    error = "Miller theta bounds require a 3x simulation";
  } else if (inp.input_coord_limits_type[2] != GKYL_GK_GEOMETRY_COORD_UNSPECIFIED &&
             inp.input_coord_limits_type[2] != GKYL_GK_GEOMETRY_COORD_PARALLEL_THETA &&
             inp.input_coord_limits_type[2] != GKYL_GK_GEOMETRY_COORD_PARALLEL_THETA_MILLER) {
    error = "invalid Miller parallel coordinate type";
  }
  double x_bounds[2] = {gk->lower[0], gk->upper[0]}, psi_bounds[2];
  gkyl_gen_miller_eqdsk *generator =
    error ? NULL : gkyl_gen_miller_eqdsk_inew_for_domain(&inp, x_bounds, psi_bounds);
  failure = generator == NULL;

  if (comm) {
    gkyl_comm_allreduce_host(comm, GKYL_INT, GKYL_MAX, 1, &failure, &global_failure);
  } else {
    global_failure = failure;
  }
  if (global_failure) {
    goto fail;
  }

  const struct gkyl_gen_miller_eqdsk_info *info = gkyl_gen_miller_eqdsk_get_info(generator);

  double psi_lower = psi_bounds[0], psi_upper = psi_bounds[1];
  struct gkyl_gen_miller_eqdsk_binormal_extent binormal;
  if (inp.input_coord_limits_type[1] == GKYL_GK_GEOMETRY_COORD_BINORMAL_LENGTH) {
    double y_bounds[2] = {gk->lower[1], gk->upper[1]};
    if (!gkyl_gen_miller_eqdsk_set_binormal_extents(generator, psi_bounds, y_bounds, &binormal)) {
      error = "invalid Miller binormal length bounds or reference scale";
      failure = 1;
    }
  } else if (inp.input_coord_limits_type[1] != GKYL_GK_GEOMETRY_COORD_UNSPECIFIED &&
             inp.input_coord_limits_type[1] != GKYL_GK_GEOMETRY_COORD_BINORMAL_ALPHA) {
    error = "invalid Miller binormal extent type";
    failure = 1;
  }

  double theta_bounds[2];
  if (inp.input_coord_limits_type[2] == GKYL_GK_GEOMETRY_COORD_PARALLEL_THETA_MILLER) {
    // Use the middle minor radius as the reference surface of the binormal extent.
    double rminor_mid = 0.5 * (gkyl_gen_miller_eqdsk_r_at_psi(generator, psi_bounds[0]) +
                               gkyl_gen_miller_eqdsk_r_at_psi(generator, psi_bounds[1]));
    theta_bounds[0] = gkyl_gen_miller_eqdsk_theta_tok_at_theta(&inp, rminor_mid, gk->lower[2]);
    theta_bounds[1] = gkyl_gen_miller_eqdsk_theta_tok_at_theta(&inp, rminor_mid, gk->upper[2]);
    if (gk->lower[2] < gk->upper[2] && theta_bounds[0] > theta_bounds[1]) {
      double swap = theta_bounds[0];
      theta_bounds[0] = theta_bounds[1];
      theta_bounds[1] = swap;
    }
    if (gk->lower[2] >= gk->upper[2] || !gkyl_is_dfinite(theta_bounds[0]) ||
        !gkyl_is_dfinite(theta_bounds[1]) || theta_bounds[0] >= theta_bounds[1]) {
      error = "invalid Miller theta bounds or failed parallel coordinate conversion";
      failure = 1;
    }
  }

  // Use the serialized boundary value, exactly as the EFIT reader will see it.
  char boundary_text[32];
  snprintf(boundary_text, sizeof boundary_text, "%.9E", info->psi_boundary);
  double psi_lcfs = strtod(boundary_text, 0);
  bool crossing = psi_lower < psi_lcfs && psi_upper > psi_lcfs;

  if (crossing) {
    double boundary_cell = (psi_lcfs - psi_lower) / (psi_upper - psi_lower) * gk->cells[0];
    // GEQDSK carries ten significant digits. Check alignment at that precision,
    // then reject rather than move the user-requested surfaces.
    if (fabs(boundary_cell - round(boundary_cell)) > 1e-8 || round(boundary_cell) < 1 ||
        round(boundary_cell) >= gk->cells[0]) {
      fprintf(
        stderr,
        "Miller initialization (rank %d): LCFS must be at a psi cell boundary: "
        "index %.16g for psi bounds [%.16g, %.16g]\n",
        rank, boundary_cell, psi_lower, psi_upper
      );
      failure = 1;
    }
  }

  if (comm) {
    gkyl_comm_allreduce_host(comm, GKYL_INT, GKYL_MAX, 1, &failure, &global_failure);
  } else {
    global_failure = failure;
  }
  if (global_failure) {
    goto fail;
  }

  struct gkyl_efit_inp efit = gk->geometry.efit_info;
  efit.eqdsk_cocos_index = 3;
  if (!efit.filepath[0]) {
    snprintf(efit.filepath, sizeof efit.filepath, "%s-miller.geqdsk", gk->name);
  }
  if (rank == 0 && !failure) {
    failure = !gkyl_gen_miller_eqdsk_advance(generator) ||
              !gkyl_gen_miller_eqdsk_write(generator, efit.filepath);
  }

  if (comm) {
    gkyl_comm_allreduce_host(comm, GKYL_INT, GKYL_MAX, 1, &failure, &global_failure);
  } else {
    global_failure = failure;
  }
  if (global_failure) {
    goto fail;
  }

  if (comm) {
    gkyl_comm_barrier(comm);
  }

  efit.reflect = false;
  if (!efit.rz_poly_order) {
    efit.rz_poly_order = 2;
  }
  if (!efit.flux_poly_order) {
    efit.flux_poly_order = 1;
  }

  struct gkyl_tok_geo_grid_inp tok = gk->geometry.tok_grid_info;
  tok.ftype = GKYL_GEOMETRY_TOKAMAK_IWL;
  tok.rmin = info->RmajorZvert_bounds[0];
  tok.rmax = info->RmajorZvert_bounds[1];
  tok.rleft = tok.rmin;
  tok.rright = tok.rmax;
  tok.rclose = inp.Rmajor_LCFS;
  tok.zmin = info->RmajorZvert_bounds[2];
  tok.zmax = info->RmajorZvert_bounds[3];

  gk->lower[0] = psi_lower;
  gk->upper[0] = psi_upper;
  if (inp.input_coord_limits_type[1] == GKYL_GK_GEOMETRY_COORD_BINORMAL_LENGTH) {
    gk->lower[1] = binormal.alpha_bounds[0];
    gk->upper[1] = binormal.alpha_bounds[1];
  }
  if (inp.input_coord_limits_type[2] == GKYL_GK_GEOMETRY_COORD_PARALLEL_THETA_MILLER) {
    gk->lower[2] = theta_bounds[0];
    gk->upper[2] = theta_bounds[1];
  }
  gk->geometry.geometry_id = GKYL_GEOMETRY_TOKAMAK;
  gk->geometry.efit_info = efit;
  gk->geometry.tok_grid_info = tok;
  gk->geometry.miller_grid_info = inp;
  gk->geometry.has_LCFS = crossing;
  // Existing range splitting uses near machine precision. Preserve its index
  // while the geometric wall cutoff uses the serialized EFIT boundary.
  gk->geometry.x_LCFS =
    crossing ? psi_lower + round((psi_lcfs - psi_lower) / (psi_upper - psi_lower) * gk->cells[0]) *
                             (psi_upper - psi_lower) / gk->cells[0] :
               psi_lcfs;

  gkyl_gen_miller_eqdsk_release(generator);

  return true;

fail:
  if (error) {
    fprintf(stderr, "Miller initialization (rank %d): %s\n", rank, error);
  }
  gkyl_gen_miller_eqdsk_release(generator);
  return false;
}

/**
 * Release initialization resources when disposable geometry construction refuses.
 *
 * @param app Partially initialized app; no geometry, DG geometry or solver arrays are owned yet.
 */
static void
gyrokinetic_app_release_geom_setup(gkyl_gyrokinetic_app *app)
{
  gkyl_position_map_release(app->position_map);
  for (int d = 0; d < app->cdim; ++d) {
    gkyl_rect_decomp_release(app->decomp_plane[d]);
    gkyl_comm_release(app->comm_plane[d]);
    gkyl_rect_decomp_release(app->decomp_line[d]);
    gkyl_comm_release(app->comm_line[d]);
  }
  gkyl_comm_release(app->comm);
  gkyl_rect_decomp_release(app->decomp);
  if (app->use_gpu) {
    gkyl_cu_free(app->basis_on_dev);
  }
  gkyl_free(app);
}

gkyl_gyrokinetic_app *
gyrokinetic_app_new_geom_for_multib(
  struct gkyl_gk *gk, int multib_bid, bool write_geometry, struct tok_wall_trial *trial,
  const struct gkyl_gyrokinetic_app *prepared
)
{
  if (multib_bid < 0) {
    gyrokinetic_check_input_metadata(&gk->metadata);
  }
  if (!gyrokinetic_prepare_miller(gk)) {
    return 0;
  }
  disable_denorm_float();

  assert(gk->num_species <= GKYL_MAX_SPECIES);

  gkyl_gyrokinetic_app *app = gkyl_malloc(sizeof(gkyl_gyrokinetic_app));
  app->fdot_args = (struct gkyl_gyrokinetic_fdot_args){0};

  app->multib_bid = multib_bid;

  int cdim = app->cdim = gk->cdim;
  int poly_order = app->poly_order = gk->poly_order;

  // Closed flux surface BCs (filter defaults are set in bc_twistshift).
  app->core_parallel_bcs = gk->geometry.core_parallel_bcs;

  int ns = app->num_species = gk->num_species;
  int neuts = app->num_neut_species = gk->num_neut_species;

  // Fluid neutrals have no velocity cells (see gk_neut_species_init).
  app->has_kinetic_neut = false;
  for (int i = 0; i < neuts; ++i) {
    app->has_kinetic_neut = app->has_kinetic_neut || gk->neut_species[i].cells[0] != 0;
  }

  double cfl_frac = gk->cfl_frac == 0 ? 1.0 : gk->cfl_frac;
  app->cfl = cfl_frac;

  // The value 1.7 here is based on figure 2.4a in Durran's "Numerical methods
  // for fluid dynamics" textbook for a purely oscillatory mode and RK3.
  double cfl_frac_omegaH = fabs(gk->cfl_frac_omegaH) < 1e-16 ? 1.7 : gk->cfl_frac_omegaH;
  app->cfl_omegaH = cfl_frac_omegaH;
  app->omegaH_es_only = gk->omegaH_es_only;

#ifdef GKYL_HAVE_CUDA
  app->use_gpu = gk->parallelism.use_gpu;
#else
  app->use_gpu = false; // can't use GPUs if we don't have them!
#endif

  app->num_periodic_dir = gk->num_periodic_dir;
  for (int d = 0; d < cdim; ++d) {
    app->periodic_dirs[d] = gk->periodic_dirs[d];
  }

  strcpy(app->name, gk->name);
  if (app->multib_bid >= 0) {
    snprintf(app->io_prefix, sizeof app->io_prefix, "%s-b%d_", app->name, app->multib_bid);
  } else {
    snprintf(app->io_prefix, sizeof app->io_prefix, "%s-", app->name);
  }
  app->tcurr = 0.0; // reset on init

  if (app->use_gpu) {
    // allocate device basis if we are using GPUs
    app->basis_on_dev = gkyl_cu_malloc(sizeof(struct gkyl_basis));
  } else {
    app->basis_on_dev = &app->basis;
  }

  // basis functions
  switch (gk->basis_type) {
    case GKYL_BASIS_MODAL_SERENDIPITY:
      gkyl_cart_modal_serendip(&app->basis, cdim, poly_order);
      if (app->use_gpu) {
        gkyl_cart_modal_serendip_cu_dev(app->basis_on_dev, cdim, poly_order);
      }
      break;
    default:
      assert(false);
      break;
  }

  gkyl_rect_grid_init(&app->grid, cdim, gk->lower, gk->upper, gk->cells);

  int ghost[] = {1, 1, 1};
  gkyl_create_grid_ranges(&app->grid, ghost, &app->global_ext, &app->global);

  if (gk->parallelism.comm == 0) {
    int cuts[3] = {1, 1, 1};
    app->decomp = gkyl_rect_decomp_new_from_cuts(cdim, cuts, &app->global);

    app->comm = gkyl_null_comm_inew(&(struct gkyl_null_comm_inp){
      .decomp = app->decomp,
      .use_gpu = app->use_gpu,
    });

    // Global and local ranges are same, and so just copy them.
    memcpy(&app->local, &app->global, sizeof(struct gkyl_range));
    memcpy(&app->local_ext, &app->global_ext, sizeof(struct gkyl_range));
  } else {
    gyrokinetic_cuts_check(app, gk->parallelism.comm, gk->parallelism.cuts, stdout);

    // Create decomp.
    app->decomp = gkyl_rect_decomp_new_from_cuts(app->cdim, gk->parallelism.cuts, &app->global);

    // Create a new communicator with the decomposition in it.
    app->comm = gkyl_comm_split_comm(gk->parallelism.comm, 0, app->decomp);

    // Create local and local_ext.
    int rank;
    gkyl_comm_get_rank(app->comm, &rank);
    gkyl_create_ranges(&app->decomp->ranges[rank], ghost, &app->local_ext, &app->local);
  }

  // Create plane communicators.
  for (int dir = 0; dir < app->cdim; ++dir) {
    // Identify ranks on the same plane as this one.
    int num_ranks_plane = 0;
    int ranks_plane[app->decomp->ndecomp];
    for (int i = 0; i < app->decomp->ndecomp; i++) {
      if (app->decomp->ranges[i].lower[dir] == app->local.lower[dir]) {
        ranks_plane[num_ranks_plane] = i;
        num_ranks_plane++;
      }
    }
    // Create a range global in perpendicular directions, and local in parallel direction.
    int lower_plane[app->cdim], upper_plane[app->cdim];
    for (int d = 0; d < app->cdim; ++d) {
      lower_plane[d] = app->global.lower[d];
      upper_plane[d] = app->global.upper[d];
    }
    lower_plane[dir] = app->local.lower[dir];
    upper_plane[dir] = app->local.upper[dir];
    struct gkyl_range range_plane;
    gkyl_range_init(&range_plane, app->cdim, lower_plane, upper_plane);

    // Create decomp.
    int cuts_plane[GKYL_MAX_CDIM];
    for (int d = 0; d < app->cdim; ++d) {
      cuts_plane[d] = gk->parallelism.cuts[d];
    }
    cuts_plane[dir] = 1;
    app->decomp_plane[dir] = gkyl_rect_decomp_new_from_cuts(app->cdim, cuts_plane, &range_plane);

    // Create a new communicator with ranks on plane.
    bool is_comm_valid;
    app->comm_plane[dir] = gkyl_comm_create_comm_from_ranks(
      app->comm, num_ranks_plane, ranks_plane, app->decomp_plane[dir], &is_comm_valid
    );
    assert(is_comm_valid);
  }

  // Create line communicators: global in dir, local in all other directions.
  for (int dir = 0; dir < app->cdim; ++dir) {
    int num_ranks_line = 0;
    int ranks_line[app->decomp->ndecomp];
    for (int r = 0; r < app->decomp->ndecomp; ++r) {
      const struct gkyl_range *range = &app->decomp->ranges[r];
      bool same_line = true;
      for (int d = 0; d < app->cdim; ++d) {
        if (d != dir) {
          same_line = same_line && range->lower[d] == app->local.lower[d] &&
                      range->upper[d] == app->local.upper[d];
        }
      }
      if (same_line) {
        ranks_line[num_ranks_line++] = r;
      }
    }

    int lower_line[GKYL_MAX_CDIM], upper_line[GKYL_MAX_CDIM], cuts_line[GKYL_MAX_CDIM];
    for (int d = 0; d < app->cdim; ++d) {
      lower_line[d] = app->local.lower[d];
      upper_line[d] = app->local.upper[d];
      cuts_line[d] = 1;
    }
    lower_line[dir] = app->global.lower[dir];
    upper_line[dir] = app->global.upper[dir];
    cuts_line[dir] = num_ranks_line;
    struct gkyl_range range_line;
    gkyl_range_init(&range_line, app->cdim, lower_line, upper_line);
    app->decomp_line[dir] = gkyl_rect_decomp_new_from_cuts(app->cdim, cuts_line, &range_line);

    // Parent rank order matches the subdomain order along this line.
    bool is_comm_valid;
    app->comm_line[dir] = gkyl_comm_create_comm_from_ranks(
      app->comm, num_ranks_line, ranks_line, app->decomp_line[dir], &is_comm_valid
    );
    assert(is_comm_valid);
  }

  // Skin and ghost ranges for configuration space fields.
  for (int dir = 0; dir < cdim; ++dir) {
    gkyl_skin_ghost_ranges(
      &app->local_lower_skin[dir], &app->local_lower_ghost[dir], dir, GKYL_LOWER_EDGE,
      &app->local_ext, ghost
    );
    gkyl_skin_ghost_ranges(
      &app->local_upper_skin[dir], &app->local_upper_ghost[dir], dir, GKYL_UPPER_EDGE,
      &app->local_ext, ghost
    );
    gkyl_skin_ghost_ranges(
      &app->global_lower_skin[dir], &app->global_lower_ghost[dir], dir, GKYL_LOWER_EDGE,
      &app->global_ext, ghost
    );
    gkyl_skin_ghost_ranges(
      &app->global_upper_skin[dir], &app->global_upper_ghost[dir], dir, GKYL_UPPER_EDGE,
      &app->global_ext, ghost
    );
  }

  int comm_sz;
  gkyl_comm_get_size(app->comm, &comm_sz);

  // Configuration space geometry initialization
  app->position_map = prepared ? gkyl_position_map_acquire(prepared->position_map) :
                                 gkyl_position_map_new(
                                   gk->geometry.position_map_info, app->grid, app->local,
                                   app->local_ext, app->global, app->global_ext, app->basis
                                 );

  // Twist-shift BCs (3x only) are used in the core of a geometry with an LCFS, or
  // as a species BC.
  bool uses_twistshift = false;
  if (gk->cdim == 3) {
    uses_twistshift = gk->geometry.has_LCFS;
    for (int s = 0; s < gk->num_species; s++) {
      for (int i = 0; i < 2 * gk->cdim; i++) {
        if (gk->species[s].bcs[i].dir == gk->cdim - 1 &&
            gk->species[s].bcs[i].type == GKYL_BC_GK_SPECIES_TWISTSHIFT) {
          uses_twistshift = true;
        }
      }
    }
  }
  // User-provided twist-shift functions override the shift computed from the geometry.
  const struct gkyl_gyrokinetic_core_parallel_bcs *cpbcs = &gk->geometry.core_parallel_bcs;
  bool user_ts_shift = cpbcs->lower_shift_func != NULL;
  assert(user_ts_shift == (cpbcs->upper_shift_func != NULL));

  // Initialize the input struct from user side input struct
  struct gkyl_gk_geometry_inp geometry_inp = {
    .geometry_id = gk->geometry.geometry_id,
    .write_diagnostics = gk->geometry.write_diagnostics,
    .miller_grid_info = gk->geometry.miller_grid_info,
    .c2p_ctx = gk->geometry.c2p_ctx,
    .mapc2p = gk->geometry.mapc2p,
    .bfield_ctx = gk->geometry.bfield_ctx,
    .bfield_func = gk->geometry.bfield_func,
    .efit_info = gk->geometry.efit_info,
    .tok_grid_info = gk->geometry.tok_grid_info,
    .mirror_grid_info = gk->geometry.mirror_grid_info,
    .position_map = app->position_map,
    .grid = app->grid,
    .local = app->local,
    .local_ext = app->local_ext,
    .global = app->global,
    .global_ext = app->global_ext,
    .basis = app->basis,
    .comm = app->comm,
    .has_LCFS = gk->geometry.has_LCFS,
    .x_LCFS = gk->geometry.x_LCFS,
  };
  strcpy(geometry_inp.geometry_path, gk->geometry.geometry_path);
  for (int i = 0; i < 3; i++) {
    geometry_inp.world[i] = gk->geometry.world[i];
  }
  geometry_inp.efit_info.is_verbose = gk->geometry.is_verbose;
  geometry_inp.tok_grid_info.is_verbose = gk->geometry.is_verbose;

  // Pass periodicity to the geometry input to avoid asymmetry at periodic boundaries.
  for (int d = 0; d < 3; d++) {
    geometry_inp.geo_is_periodic[d] = false;
  }

  for (int d = 0; d < app->num_periodic_dir; d++) {
    int dir = app->periodic_dirs[d];
    int geo_dir = app->cdim == 3 ? dir : (app->cdim == 2 ? (dir == 0 ? 0 : 2) : 2);
    geometry_inp.geo_is_periodic[geo_dir] = true;
  }

  if (app->cdim < 3) {
    geometry_inp.geo_grid = gkyl_gk_geometry_augment_grid(app->grid, geometry_inp);
    switch (gk->basis_type) {
      case GKYL_BASIS_MODAL_SERENDIPITY:
        gkyl_cart_modal_serendip(&geometry_inp.geo_basis, 3, poly_order);
        break;
      default:
        assert(false);
        break;
    }

    int ghost[] = {1, 1, 1};
    gkyl_create_grid_ranges(
      &geometry_inp.geo_grid, ghost, &geometry_inp.geo_global_ext, &geometry_inp.geo_global
    );
    if (comm_sz > 1) {
      // Create local and local_ext from user-supplied local range.
      gkyl_gk_geometry_augment_local(
        &app->local, ghost, &geometry_inp.geo_local_ext, &geometry_inp.geo_local
      );
    } else {
      // Global and local ranges are same, and so just copy.
      memcpy(&geometry_inp.geo_local, &geometry_inp.geo_global, sizeof(struct gkyl_range));
      memcpy(&geometry_inp.geo_local_ext, &geometry_inp.geo_global_ext, sizeof(struct gkyl_range));
    }
  } else {
    geometry_inp.geo_grid = app->grid;
    geometry_inp.geo_local = app->local;
    geometry_inp.geo_local_ext = app->local_ext;
    geometry_inp.geo_global = app->global;
    geometry_inp.geo_global_ext = app->global_ext;
    geometry_inp.geo_basis = app->basis;
  }

  // Like tokamak geometries, mapc2p ones get the twist-shift shift from deltats, which needs
  // z_lo and z_up to be the same poloidal location. With user-provided shift functions
  // deltats is only a diagnostic, computed if possible.
  if (gk->geometry.geometry_id == GKYL_GEOMETRY_MAPC2P && uses_twistshift) {
    // The multiblock app uses the tokamak geometry path to get the shift.
    assert(app->multib_bid < 0 || user_ts_shift);
    if (app->multib_bid < 0) {
      geometry_inp.calc_deltats_mapc2p = gkyl_gk_geometry_mapc2p_z_ends_match(&geometry_inp);
      if (!geometry_inp.calc_deltats_mapc2p) {
        if (!user_ts_shift) {
          gkyl_gyrokinetic_app_cout(
            app, stderr,
            "*** Cannot compute the twist-shift shift from mapc2p because the z boundaries "
            "are not the same poloidal location. Provide the shift functions.\n"
          );
          assert(false);
        }
        gkyl_gyrokinetic_app_cout(
          app, stderr,
          "Warning: deltats is not computed from mapc2p (left zero) because the z boundaries "
          "are not the same poloidal location.\n"
        );
      }
    }
  }

  if (prepared) {
    // Reuse the validated host map; device objects are populated below by the
    // same copy routines used for ordinary initialization.
    assert(!prepared->use_gpu);
    app->gk_geom = gkyl_gk_geometry_acquire(prepared->gk_geom);
  } else {
    struct gk_geometry *gk_geom_3d;
    switch (geometry_inp.geometry_id) {
      case GKYL_GEOMETRY_MILLER:
        // geometry_id should've been set to tokamak by gyrokinetic_prepare_miller.
        assert(false);
        abort();
      case GKYL_GEOMETRY_FROMFILE:
        gk_geom_3d = gkyl_gk_geometry_new(NULL, &geometry_inp, false);
        break;
      case GKYL_GEOMETRY_TOKAMAK:
        gk_geom_3d = tok_geometry_new_trial(&geometry_inp, trial);
        break;
      case GKYL_GEOMETRY_MIRROR:
        gk_geom_3d = gkyl_gk_geometry_mirror_new(&geometry_inp);
        break;
      case GKYL_GEOMETRY_MAPC2P:
      case GKYL_GEOMETRY_NONE:
        gk_geom_3d = gkyl_gk_geometry_mapc2p_new(&geometry_inp);
        break;
    }

    if (!gk_geom_3d) {
      gyrokinetic_app_release_geom_setup(app);
      return NULL;
    }

    if (geometry_inp.geometry_id != GKYL_GEOMETRY_FROMFILE) {
      // Deflate geometry if necessary.
      if (app->cdim < 3) {
        app->gk_geom = gk_geometry_deflate_trial(gk_geom_3d, &geometry_inp, trial);
      } else {
        app->gk_geom = gkyl_gk_geometry_acquire(gk_geom_3d);
      }
    } else {
      app->gk_geom = gkyl_gk_geometry_acquire(gk_geom_3d);
      gkyl_gyrokinetic_app_read_geometry(app, &geometry_inp);
      gkyl_gk_geometry_populate_nodal(app->gk_geom);
    }

    gkyl_gk_geometry_release(gk_geom_3d); // Release temporary 3d geometry.
    if (!app->gk_geom) {
      gyrokinetic_app_release_geom_setup(app);
      return NULL;
    }
  }

  // Twist-shift BCs get their shift either from the user or from mapc2p/tokamak geometry.
  bool has_ts_shift =
    app->cdim == 3 &&
    (app->gk_geom->geometry_id == GKYL_GEOMETRY_TOKAMAK ||
     ((app->gk_geom->geometry_id == GKYL_GEOMETRY_MAPC2P || user_ts_shift) && uses_twistshift));
  assert(!uses_twistshift || has_ts_shift);

  double bmag_min_local, bmag_min_global;
  bmag_min_local = gkyl_gk_geometry_reduce_bmag(app->gk_geom, GKYL_MIN);
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MIN, 1, &bmag_min_local, &bmag_min_global);

  double bmag_max_local, bmag_max_global;
  bmag_max_local = gkyl_gk_geometry_reduce_bmag(app->gk_geom, GKYL_MAX);
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MAX, 1, &bmag_max_local, &bmag_max_global);

  app->bmag_ref = (bmag_max_global + bmag_min_global) / 2.0;

  gkyl_position_map_set_mc2nu(app->position_map, app->gk_geom->geo_corn.mc2nu_pos);

  const struct gkyl_dg_geom_inp dg_geom_inp = {
    .grid = &app->grid,
    .range = &app->local_ext,
    .nquad = 2,
  };

  const struct gkyl_gk_dg_geom_inp gk_dg_geom_inp = {
    .grid = &app->grid,
    .range = &app->local_ext,
    .nquad = 2,
  };

  // Populate dg_geom and gk_dg_geom objects with geometric quantities
  app->dg_geom = gkyl_dg_geom_new(&dg_geom_inp);
  app->gk_dg_geom = gkyl_gk_dg_geom_new(&gk_dg_geom_inp);

  gkyl_gk_dg_geom_populate_vol(app->dg_geom, app->gk_dg_geom, app->gk_geom);
  gkyl_gk_dg_geom_populate_surf(app->dg_geom, app->gk_dg_geom, app->gk_geom);

  // Retain the host geometry before a possible device replacement.
  app->gk_geom_ho =
    (gk->geometry.set_gk_geometry || prepared) ? gkyl_gk_geometry_acquire(app->gk_geom) : NULL;

  // If we are on the gpu, copy from host.
  if (app->use_gpu) {
    struct gkyl_dg_geom *dg_geom_dev = gkyl_dg_geom_new_from_host(&dg_geom_inp, app->dg_geom, true);
    struct gkyl_gk_dg_geom *gk_dg_geom_dev =
      gkyl_gk_dg_geom_new_from_host(&gk_dg_geom_inp, app->gk_dg_geom, true);
    struct gk_geometry *gk_geom_dev =
      gkyl_gk_geometry_new(app->gk_geom, &geometry_inp, app->use_gpu);

    gkyl_gk_geometry_release(app->gk_geom);
    app->gk_geom = gkyl_gk_geometry_acquire(gk_geom_dev);
    gkyl_gk_geometry_release(gk_geom_dev);

    gkyl_dg_geom_release(app->dg_geom);
    app->dg_geom = gkyl_dg_geom_acquire(dg_geom_dev);
    gkyl_dg_geom_release(dg_geom_dev);

    gkyl_gk_dg_geom_release(app->gk_dg_geom);
    app->gk_dg_geom = gkyl_gk_dg_geom_acquire(gk_dg_geom_dev);
    gkyl_gk_dg_geom_release(gk_dg_geom_dev);
  }

  // Basic metadata for I/O (including metadata optional from user).
  const char *build_id = GIT_COMMIT_ID;
  const char *build_date = GKYL_BUILD_DATE;
  if (app->multib_bid >= 0) {
    app->io_meta_basic_len = gk->metadata.num_attributes;
    app->io_meta_basic =
      gkyl_msgpack_map_elem_clone(app->io_meta_basic_len, gk->metadata.attributes);
  } else {
    struct gkyl_msgpack_map_elem io_meta_basic_default[] = {
      {.key = "changeset", .elem_type = GKYL_MP_STRING, .cval = (char *)build_id},
      {.key = "builddate", .elem_type = GKYL_MP_STRING, .cval = (char *)build_date},
    };
    app->io_meta_basic = gyrokinetic_app_input_metadata(
      sizeof(io_meta_basic_default) / sizeof(io_meta_basic_default[0]), io_meta_basic_default,
      &gk->metadata, &app->io_meta_basic_len
    );
  }

  // Metadata for grid quantities (including metadata optional from user).
  struct gkyl_msgpack_map_elem io_meta_dg[] = {
    {.key = "value_form", .elem_type = GKYL_MP_STRING, .cval = "modal"},
    {.key = "time", .elem_type = GKYL_MP_DOUBLE, .dval = 0.0},
    {.key = "frame", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = 0},
    {.key = "poly_order", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = app->basis.poly_order},
    {.key = "basis_type", .elem_type = GKYL_MP_STRING, .cval = app->basis.id},
  };
  const struct gkyl_msgpack_map_elem *io_meta_dg_union[] = {app->io_meta_basic, io_meta_dg};
  int io_meta_dg_union_len[] = {app->io_meta_basic_len, sizeof(io_meta_dg) / sizeof(io_meta_dg[0])};
  app->io_meta_dg = gkyl_msgpack_map_elem_union(
    sizeof(io_meta_dg_union) / sizeof(io_meta_dg_union[0]), io_meta_dg_union_len, io_meta_dg_union,
    &app->io_meta_dg_len
  );

  // Allocate 1/(J.B) using weak mul/div.
  struct gkyl_array *tmp = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
  app->jacobtot_inv_weak = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
  gkyl_dg_mul_op_range(
    &app->basis, 0, tmp, 0, app->gk_geom->geo_int.bmag, 0, app->gk_geom->geo_int.jacobgeo,
    &app->local
  );
  gkyl_dg_inv_op_range(&app->basis, 0, app->jacobtot_inv_weak, 0, tmp, &app->local);
  gkyl_array_release(tmp);

  // Create a global and local ranges, extended in the BC dir.
  int ndim = app->cdim;
  int par_dir = ndim - 1;
  int lower_bcdir_ext[ndim], upper_bcdir_ext[ndim];
  for (int i = 0; i < ndim; i++) {
    lower_bcdir_ext[i] = app->global.lower[i];
    upper_bcdir_ext[i] = app->global.upper[i];
  }
  lower_bcdir_ext[par_dir] = app->global_ext.lower[par_dir];
  upper_bcdir_ext[par_dir] = app->global_ext.upper[par_dir];
  gkyl_sub_range_init(&app->global_par_ext, &app->global_ext, lower_bcdir_ext, upper_bcdir_ext);

  for (int i = 0; i < ndim; i++) {
    lower_bcdir_ext[i] = app->local.lower[i];
    upper_bcdir_ext[i] = app->local.upper[i];
  }
  lower_bcdir_ext[par_dir] = app->local_ext.lower[par_dir];
  upper_bcdir_ext[par_dir] = app->local_ext.upper[par_dir];
  gkyl_sub_range_init(&app->local_par_ext, &app->local_ext, lower_bcdir_ext, upper_bcdir_ext);

  if (gk->geometry.has_LCFS) {
    // Simulation spans the last-closed flux surface (LCFS). Create core and SOL global ranges.
    int idx_LCFS_lo = app->gk_geom->idx_LCFS_lo;
    // Length of lower and upper x ranges (one is core, the other SOL).
    int len_lo = idx_LCFS_lo;
    int len_up = app->global.upper[0] - len_lo;
    // Lower and upper x ranges.
    struct gkyl_range *global_lo_r, *global_up_r, *global_ext_lo_r, *global_ext_up_r;
    struct gkyl_range *global_lower_skin_par_lo_r, *global_upper_skin_par_lo_r,
      *global_lower_ghost_par_lo_r, *global_upper_ghost_par_lo_r;
    struct gkyl_range *global_lower_skin_par_up_r, *global_upper_skin_par_up_r,
      *global_lower_ghost_par_up_r, *global_upper_ghost_par_up_r;
    struct gkyl_range *local_lo_r, *local_up_r, *local_ext_lo_r, *local_ext_up_r;
    struct gkyl_range *local_lower_skin_par_lo_r, *local_upper_skin_par_lo_r,
      *local_lower_ghost_par_lo_r, *local_upper_ghost_par_lo_r;
    struct gkyl_range *local_lower_skin_par_up_r, *local_upper_skin_par_up_r,
      *local_lower_ghost_par_up_r, *local_upper_ghost_par_up_r;
    if (app->gk_geom->geqdsk_sign_convention == 0) {
      // x increases towards SOL.
      global_lo_r = &app->global_core;
      global_up_r = &app->global_sol;
      global_ext_lo_r = &app->global_ext_core;
      global_ext_up_r = &app->global_ext_sol;
      global_lower_skin_par_lo_r = &app->global_lower_skin_par_core;
      global_lower_ghost_par_lo_r = &app->global_lower_ghost_par_core;
      global_lower_skin_par_up_r = &app->global_lower_skin_par_sol;
      global_lower_ghost_par_up_r = &app->global_lower_ghost_par_sol;
      global_upper_skin_par_lo_r = &app->global_upper_skin_par_core;
      global_upper_ghost_par_lo_r = &app->global_upper_ghost_par_core;
      global_upper_skin_par_up_r = &app->global_upper_skin_par_sol;
      global_upper_ghost_par_up_r = &app->global_upper_ghost_par_sol;
      local_lo_r = &app->local_core;
      local_up_r = &app->local_sol;
      local_ext_lo_r = &app->local_ext_core;
      local_ext_up_r = &app->local_ext_sol;
      local_lower_skin_par_lo_r = &app->local_lower_skin_par_core;
      local_lower_ghost_par_lo_r = &app->local_lower_ghost_par_core;
      local_lower_skin_par_up_r = &app->local_lower_skin_par_sol;
      local_lower_ghost_par_up_r = &app->local_lower_ghost_par_sol;
      local_upper_skin_par_lo_r = &app->local_upper_skin_par_core;
      local_upper_ghost_par_lo_r = &app->local_upper_ghost_par_core;
      local_upper_skin_par_up_r = &app->local_upper_skin_par_sol;
      local_upper_ghost_par_up_r = &app->local_upper_ghost_par_sol;
    } else {
      // x increases towards core.
      global_lo_r = &app->global_sol;
      global_up_r = &app->global_core;
      global_ext_lo_r = &app->global_ext_sol;
      global_ext_up_r = &app->global_ext_core;
      global_lower_skin_par_lo_r = &app->global_lower_skin_par_sol;
      global_lower_ghost_par_lo_r = &app->global_lower_ghost_par_sol;
      global_lower_skin_par_up_r = &app->global_lower_skin_par_core;
      global_lower_ghost_par_up_r = &app->global_lower_ghost_par_core;
      global_upper_skin_par_lo_r = &app->global_upper_skin_par_sol;
      global_upper_ghost_par_lo_r = &app->global_upper_ghost_par_sol;
      global_upper_skin_par_up_r = &app->global_upper_skin_par_core;
      global_upper_ghost_par_up_r = &app->global_upper_ghost_par_core;
      local_lo_r = &app->local_sol;
      local_up_r = &app->local_core;
      local_ext_lo_r = &app->local_ext_sol;
      local_ext_up_r = &app->local_ext_core;
      local_lower_skin_par_lo_r = &app->local_lower_skin_par_sol;
      local_lower_ghost_par_lo_r = &app->local_lower_ghost_par_sol;
      local_lower_skin_par_up_r = &app->local_lower_skin_par_core;
      local_lower_ghost_par_up_r = &app->local_lower_ghost_par_core;
      local_upper_skin_par_lo_r = &app->local_upper_skin_par_sol;
      local_upper_ghost_par_lo_r = &app->local_upper_ghost_par_sol;
      local_upper_skin_par_up_r = &app->local_upper_skin_par_core;
      local_upper_ghost_par_up_r = &app->local_upper_ghost_par_core;
    }

    // Lower and upper x ranges.
    gkyl_range_shorten_from_above(global_lo_r, &app->global, 0, len_lo);
    gkyl_range_shorten_from_below(global_up_r, &app->global, 0, len_up);
    gkyl_range_shorten_from_above(local_lo_r, &app->local, 0, len_lo);
    gkyl_range_shorten_from_below(local_up_r, &app->local, 0, len_up);

    // Extended lower and upper x ranges.
    int len_lo_ext = idx_LCFS_lo + 1;
    int len_up_ext = app->global_ext.upper[0] - len_lo;
    gkyl_range_shorten_from_above(global_ext_lo_r, &app->global_ext, 0, len_lo_ext);
    gkyl_range_shorten_from_below(global_ext_up_r, &app->global_ext, 0, len_up_ext);
    gkyl_range_shorten_from_above(local_ext_lo_r, &app->local_ext, 0, len_lo_ext);
    gkyl_range_shorten_from_below(local_ext_up_r, &app->local_ext, 0, len_up_ext);

    // Parallel skin and ghost ranges, limited to the lower and upper x range.
    int par_dir = app->cdim - 1;
    for (int e = 0; e < 2; e++) {
      gkyl_range_shorten_from_above(
        e == 0 ? global_lower_skin_par_lo_r : global_upper_skin_par_lo_r,
        e == 0 ? &app->global_lower_skin[par_dir] : &app->global_upper_skin[par_dir], 0, len_lo
      );
      gkyl_range_shorten_from_above(
        e == 0 ? global_lower_ghost_par_lo_r : global_upper_ghost_par_lo_r,
        e == 0 ? &app->global_lower_ghost[par_dir] : &app->global_upper_ghost[par_dir], 0, len_lo
      );
      gkyl_range_shorten_from_below(
        e == 0 ? global_lower_skin_par_up_r : global_upper_skin_par_up_r,
        e == 0 ? &app->global_lower_skin[par_dir] : &app->global_upper_skin[par_dir], 0, len_up
      );
      gkyl_range_shorten_from_below(
        e == 0 ? global_lower_ghost_par_up_r : global_upper_ghost_par_up_r,
        e == 0 ? &app->global_lower_ghost[par_dir] : &app->global_upper_ghost[par_dir], 0, len_up
      );
      gkyl_range_shorten_from_above(
        e == 0 ? local_lower_skin_par_lo_r : local_upper_skin_par_lo_r,
        e == 0 ? &app->local_lower_skin[par_dir] : &app->local_upper_skin[par_dir], 0, len_lo
      );
      gkyl_range_shorten_from_above(
        e == 0 ? local_lower_ghost_par_lo_r : local_upper_ghost_par_lo_r,
        e == 0 ? &app->local_lower_ghost[par_dir] : &app->local_upper_ghost[par_dir], 0, len_lo
      );
      gkyl_range_shorten_from_below(
        e == 0 ? local_lower_skin_par_up_r : local_upper_skin_par_up_r,
        e == 0 ? &app->local_lower_skin[par_dir] : &app->local_upper_skin[par_dir], 0, len_up
      );
      gkyl_range_shorten_from_below(
        e == 0 ? local_lower_ghost_par_up_r : local_upper_ghost_par_up_r,
        e == 0 ? &app->local_lower_ghost[par_dir] : &app->local_upper_ghost[par_dir], 0, len_up
      );
    }

    // Core range extended in the parallel direction.
    int ndim = app->cdim;
    int lower_bcdir_ext[ndim], upper_bcdir_ext[ndim];
    for (int i = 0; i < ndim; i++) {
      lower_bcdir_ext[i] = app->global_core.lower[i];
      upper_bcdir_ext[i] = app->global_core.upper[i];
    }
    lower_bcdir_ext[par_dir] = app->global_ext_core.lower[par_dir];
    upper_bcdir_ext[par_dir] = app->global_ext_core.upper[par_dir];
    gkyl_sub_range_init(
      &app->global_par_ext_core, &app->global_ext_core, lower_bcdir_ext, upper_bcdir_ext
    );

    for (int i = 0; i < ndim; i++) {
      lower_bcdir_ext[i] = app->local_core.lower[i];
      upper_bcdir_ext[i] = app->local_core.upper[i];
    }
    lower_bcdir_ext[par_dir] = app->local_ext_core.lower[par_dir];
    upper_bcdir_ext[par_dir] = app->local_ext_core.upper[par_dir];
    gkyl_sub_range_init(
      &app->local_par_ext_core, &app->local_ext_core, lower_bcdir_ext, upper_bcdir_ext
    );
  }

  // 1D shift for twist-shift BCs (NULL if the geometry does not provide one).
  app->delta_ts_x_lo = app->delta_ts_x_up = NULL;
  if (has_ts_shift) {
    // Create grid, range and basis on which the 1D shift will be defined.
    gkyl_rect_grid_init(&app->delta_ts_x_grid, 1, app->grid.lower, app->grid.upper, app->grid.cells);
    struct gkyl_range *ts_s_rng = gk->geometry.has_LCFS ? &app->local_core : &app->local;
    gkyl_range_init(&app->delta_ts_x_rng, 1, ts_s_rng->lower, ts_s_rng->upper);
    gkyl_cart_modal_serendip(&app->delta_ts_x_basis, 1, app->basis.poly_order);
    // Here we define the deflated shift on the global/local range (not the
    // extended range) because that's what the updater expects.
    app->delta_ts_x_lo = mkarr(false, app->delta_ts_x_basis.num_basis, app->delta_ts_x_rng.volume);
    app->delta_ts_x_up = mkarr(false, app->delta_ts_x_basis.num_basis, app->delta_ts_x_rng.volume);

    if (user_ts_shift) {
      // Project the user-provided shift functions.
      evalf_t shift_func[] = {cpbcs->lower_shift_func, cpbcs->upper_shift_func};
      void *shift_ctx[] = {cpbcs->lower_shift_ctx, cpbcs->upper_shift_ctx};
      struct gkyl_array *delta_ts_x[] = {app->delta_ts_x_lo, app->delta_ts_x_up};
      for (int e = 0; e < 2; e++) {
        gkyl_eval_on_nodes *ev = gkyl_eval_on_nodes_new(
          &app->delta_ts_x_grid, &app->delta_ts_x_basis, 1, shift_func[e], shift_ctx[e]
        );
        gkyl_eval_on_nodes_advance(ev, 0.0, &app->delta_ts_x_rng, delta_ts_x[e]);
        gkyl_eval_on_nodes_release(ev);
      }
    } else if (app->multib_bid < 0) {
      gyrokinetic_calc_periodic_ts_shift(app);
    }
  }

  if (write_geometry) {
    gkyl_gyrokinetic_app_write_geometry(app, &geometry_inp);
  }

  if (gk->geometry.set_gk_geometry) {
    gk->geometry.set_gk_geometry(app->gk_geom_ho, gk->geometry.set_gk_geometry_ctx);
  }

  return app;
}

gkyl_gyrokinetic_app *
gkyl_gyrokinetic_app_new_geom(struct gkyl_gk *gk)
{
  return gyrokinetic_app_new_geom_for_multib(gk, -1, true, NULL, NULL);
}

static void
gyrokinetic_calc_field_enabled(
  gkyl_gyrokinetic_app *app, double tcurr, const struct gkyl_array *fin[]
)
{
  struct timespec wtm = gkyl_wall_clock();
  // Compute electrostatic potential from gyrokinetic Poisson's equation.
  gk_field_accumulate_rho_c(app, app->field, fin);

  // Solve the field equation.
  gk_field_rhs(app, app->field, tcurr, fin);
  app->stat.field_tm += gkyl_time_diff_now_sec(wtm);
}

static void
gyrokinetic_calc_field_disabled(
  gkyl_gyrokinetic_app *app, double tcurr, const struct gkyl_array *fin[]
)
{
  // Do nothing.
}

// Compute the geometric and field-model dependent part of omega_H.
// Each species computes its own omega_H as:
//   omega_H = q_e*sqrt(n_{s0}/m_s) * omegaH_gf
// where
//   - n_{s0} is either a reference, average or max density.
//   - omegaH_gf = (cmag/(jacobgeo*B^_\parallel))*kpar_max /
//                 min(sqrt(k_x^2*eps_xx+k_x*k_y*eps_xy+k_y^2*eps_yy+)).
// and k_x,k_y,k_par are wavenumbers in computational space, and eps_ij is
// the polarization weight in our field equation.
//
// With EM fields the inductive term in Ohm's law lowers this frequency to
//   omega_H^2 = omega_H,ES^2 / (1 + kSq/(k_x^2*w_xx+k_x*k_y*w_xy+k_y^2*w_yy)),
// with kSq = sum_s q_s^2*jacobgeo*n_s/m_s and w_ij = jacobgeo*g^ij/mu0, i.e.
//   omega_H^2 = k_par^2 v_te^2 / (k_perp^2 rho_s^2 + beta_e m_i/(2 m_e)).
// kSq evolves in time, so here we store the time-independent cell values and
// the species evaluate omega_H cell by cell (see gk_species_omegaH_dt).
static void
gkyl_gyrokinetic_app_omegaH_init(gkyl_gyrokinetic_app *app)
{
  app->omegaH_gf = 1.0 / DBL_MAX;
  app->omegaH_em = false;

  if (!(gk_field_is_boltzmann(app->field->gkfield_id) || app->field->has_adiabatic_species)) {
    // Compute parfac = (cmag/(jacobgeo*B^_\parallel))*kpar_max.
    struct gkyl_array *parfac = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    gkyl_dg_mul_op_range(
      &app->basis, 0, parfac, 0, app->gk_geom->geo_int.cmag, 0, app->gk_geom->geo_int.jacobtot_inv,
      &app->local
    );
    double kpar_max = M_PI * (app->poly_order + 1) / app->grid.dx[app->cdim - 1];
    gkyl_array_scale_range(parfac, kpar_max, &app->local);

    // Compute perpfac_inv = 1/sqrt(k_x^2*eps_xx+k_x*k_y*eps_xy+k_y^2*eps_yy+)).
    app->omegaH_em = app->field->is_em && !app->omegaH_es_only;
    struct gkyl_array *perpfac = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    struct gkyl_array *perpfac_inv =
      mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    struct gkyl_array *ampfac =
      app->omegaH_em ? mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume) : 0;
    double kx_min = M_PI / (app->grid.upper[0] - app->grid.lower[0]);
    double kx_sq = app->cdim == 1 ? 1.0 :
                                    pow(kx_min, 2); // kperp_sq included in epsilon for cdim=1.
    gkyl_array_accumulate_offset_range(
      perpfac, kx_sq, app->field->epsilon, 0 * app->basis.num_basis, &app->local
    );
    if (app->omegaH_em) {
      gkyl_array_accumulate_offset_range(
        ampfac, kx_sq, app->field->ampere_weight, 0 * app->basis.num_basis, &app->local
      );
    }
    if (app->cdim > 2) {
      double ky_min = M_PI / (app->grid.upper[1] - app->grid.lower[1]);
      gkyl_array_accumulate_offset_range(
        perpfac, kx_min * ky_min, app->field->epsilon, 1 * app->basis.num_basis, &app->local
      );
      gkyl_array_accumulate_offset_range(
        perpfac, pow(ky_min, 2), app->field->epsilon, 2 * app->basis.num_basis, &app->local
      );
      if (app->omegaH_em) {
        gkyl_array_accumulate_offset_range(
          ampfac, kx_min * ky_min, app->field->ampere_weight, 1 * app->basis.num_basis, &app->local
        );
        gkyl_array_accumulate_offset_range(
          ampfac, pow(ky_min, 2), app->field->ampere_weight, 2 * app->basis.num_basis, &app->local
        );
      }
    }
    gkyl_proj_powsqrt_on_basis *proj_sqrt =
      gkyl_proj_powsqrt_on_basis_new(&app->basis, app->poly_order + 1, app->use_gpu);
    gkyl_proj_powsqrt_on_basis_advance(proj_sqrt, &app->local, -1.0, perpfac, perpfac_inv);
    gkyl_proj_powsqrt_on_basis_release(proj_sqrt);

    // Compute max(parfac*perpfac_inv) (using cell centers).
    struct gkyl_array *omegaH_gf_grid =
      mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    gkyl_dg_mul_op_range(&app->basis, 0, omegaH_gf_grid, 0, parfac, 0, perpfac_inv, &app->local);
    double *omegaH_gf_red;
    omegaH_gf_red = gkyl_calloc_hodev(app->use_gpu, app->basis.num_basis, sizeof(double));

    gkyl_array_reduce_range(omegaH_gf_red, omegaH_gf_grid, GKYL_MAX, &app->local);

    if (app->use_gpu) {
      gkyl_cu_memcpy(&app->omegaH_gf, omegaH_gf_red, sizeof(double), GKYL_CU_MEMCPY_D2H);
    } else {
      app->omegaH_gf = omegaH_gf_red[0];
    }
    app->omegaH_gf *= 1.0 / pow(sqrt(2.0), app->cdim);

    double omegaH_gf_local = app->omegaH_gf;
    gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MAX, 1, &omegaH_gf_local, &app->omegaH_gf);

    gkyl_free_hodev(app->use_gpu, omegaH_gf_red);

    if (app->omegaH_em) {
      double avg_fac = 1.0 / pow(sqrt(2.0), app->cdim); // DG coefficient 0 -> cell average.

      // Cell values of A = ampfac (set to 1 in ghosts so dividing by A+kSq is safe everywhere).
      app->omegaH_A = mkarr(app->use_gpu, 1, app->local_ext.volume);
      gkyl_array_clear(app->omegaH_A, 1.0);
      gkyl_array_set_offset_range(app->omegaH_A, avg_fac, ampfac, 0, &app->local);
      gkyl_array_release(ampfac);

      // Cell values of omegaH_gf^2 * A (0 in ghosts).
      app->omegaH_GA = mkarr(app->use_gpu, 1, app->local_ext.volume);
      gkyl_array_set_offset_range(app->omegaH_GA, avg_fac, omegaH_gf_grid, 0, &app->local);
      gkyl_array_scale_by_cell(app->omegaH_GA, app->omegaH_GA);
      gkyl_array_scale_by_cell(app->omegaH_GA, app->omegaH_A);

      app->omegaH_num = mkarr(app->use_gpu, 1, app->local_ext.volume);
      app->omegaH_den = mkarr(app->use_gpu, 1, app->local_ext.volume);
      if (app->use_gpu) {
        app->omegaH_red = gkyl_cu_malloc(sizeof(double));
      } else {
        app->omegaH_red = gkyl_malloc(sizeof(double));
      }
    }

    gkyl_array_release(omegaH_gf_grid);
    gkyl_array_release(perpfac_inv);
    gkyl_array_release(perpfac);
    gkyl_array_release(parfac);
  }
}

static void
gyrokinetic_post_positivity_quasineut_disabled(gkyl_gyrokinetic_app *app, struct gkyl_array *fout[])
{
  // Empty.
}

static void
gyrokinetic_post_positivity_quasineut_enabled(gkyl_gyrokinetic_app *app, struct gkyl_array *fout[])
{
  struct timespec wst = gkyl_wall_clock();
  // Enforce quasineutrality after applying positivity shift to charged species.
  gkyl_array_clear(app->ps_delta_m0_ions, 0.0);
  gkyl_array_clear(app->ps_delta_m0_elcs, 0.0);
  for (int i = 0; i < app->num_species; ++i) {
    // Accumulate the shift density of all like-species:
    struct gk_species *gks = &app->species[i];
    struct gk_positivity *pos = &gks->positivity;
    if (pos->quasineut_rescale) {
      gkyl_array_accumulate(pos->delta_m0s_tot, 1.0, pos->delta_m0);
    }
  }
  // Rescale each species to enforce quasineutrality.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    struct gk_positivity *pos = &gks->positivity;
    if (pos->quasineut_rescale) {
      gkyl_positivity_shift_gyrokinetic_quasineutrality_scale(
        pos->shift_op_gk, &app->local, &gks->local, pos->delta_m0, pos->delta_m0s_tot,
        pos->delta_m0r_tot, gks->m0.marr, fout[i]
      );

      gkyl_array_accumulate(pos->fbuffer_ptr, 1.0, fout[i]);
    }
  }
  app->stat.pos_shift_quasineut_tm += gkyl_time_diff_now_sec(wst);
}

void
gyrokinetic_post_positivity_quasineut_init(gkyl_gyrokinetic_app *app)
{
  int num_quasineut_rescale = gk_species_positivity_num_species_in_quasineut(app);
  if (num_quasineut_rescale > 1) {
    app->post_positivity_quasineut = true;

    // Number density of the positivity shift added over all the ions.
    // Needed before species_init because species store pointers to these.
    app->ps_delta_m0_ions = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
    app->ps_delta_m0_elcs = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);

    app->post_pos_quasineut_func = gyrokinetic_post_positivity_quasineut_enabled;
  }
}

void
gyrokinetic_post_positivity_quasineut(gkyl_gyrokinetic_app *app, struct gkyl_array *fout[])
{
  app->post_pos_quasineut_func(app, fout);
}

void
gyrokinetic_post_positivity_quasineut_release(gkyl_gyrokinetic_app *app)
{
  if (app->post_positivity_quasineut) {
    gkyl_array_release(app->ps_delta_m0_ions);
    gkyl_array_release(app->ps_delta_m0_elcs);
  }
  app->post_positivity_quasineut = false;
  app->post_pos_quasineut_func = gyrokinetic_post_positivity_quasineut_disabled;
}

static void
gyrokinetic_fdot_args_init(struct gkyl_gyrokinetic_app *app)
{
  // Allocate the top-level pointer arrays; all data is owned by other modules.
  struct gkyl_gyrokinetic_fdot_args *args = &app->fdot_args;

  args->num_species = app->num_species;
  args->num_neut_species = app->num_neut_species;

  size_t num_charged = app->num_species;
  args->fin = num_charged ? gkyl_calloc(num_charged, sizeof(*args->fin)) : NULL;
  args->fout = num_charged ? gkyl_calloc(num_charged, sizeof(*args->fout)) : NULL;
  args->smom_in = num_charged ? gkyl_calloc(num_charged, sizeof(*args->smom_in)) : NULL;
  args->smom_out = num_charged ? gkyl_calloc(num_charged, sizeof(*args->smom_out)) : NULL;

  size_t num_neut = app->num_neut_species;
  args->fin_neut = num_neut ? gkyl_calloc(num_neut, sizeof(*args->fin_neut)) : NULL;
  args->fout_neut = num_neut ? gkyl_calloc(num_neut, sizeof(*args->fout_neut)) : NULL;
  args->smom_in_neut = num_neut ? gkyl_calloc(num_neut, sizeof(*args->smom_in_neut)) : NULL;
  args->smom_out_neut = num_neut ? gkyl_calloc(num_neut, sizeof(*args->smom_out_neut)) : NULL;
}

static void
gyrokinetic_fdot_args_release(struct gkyl_gyrokinetic_fdot_args *args)
{
  // Release pointer storage without releasing any borrowed state arrays.
  gkyl_free(args->fin);
  gkyl_free(args->fout);
  gkyl_free(args->smom_in);
  gkyl_free(args->smom_out);

  gkyl_free(args->fin_neut);
  gkyl_free(args->fout_neut);
  gkyl_free(args->smom_in_neut);
  gkyl_free(args->smom_out_neut);
}

void
gkyl_gyrokinetic_app_new_solver(struct gkyl_gk *gk, gkyl_gyrokinetic_app *app)
{
  int ns = app->num_species = gk->num_species;
  int neuts = app->num_neut_species = gk->num_neut_species;

  // Allocate space to store species and neutral species objects
  app->species = ns > 0 ? gkyl_malloc(sizeof(struct gk_species[ns])) : 0;
  app->neut_species = neuts > 0 ? gkyl_malloc(sizeof(struct gk_neut_species[neuts])) : 0;

  // Copy input parameters for each species
  for (int i = 0; i < ns; ++i) {
    app->species[i].info = gk->species[i];
  }

  for (int i = 0; i < neuts; ++i) {
    app->neut_species[i].info = gk->neut_species[i];
  }

  app->field = gk_field_new(gk, app); // Initialize field, even if we are  skipping field updates.

  // Balance diagnostics summed over species, whose terms the species and the field compute.
  gk_app_balance_init(app, &app->gkbal, &gk->diagnostics);

  // Choose the function that updates the fields in time.
  app->calc_field_func = app->field->update_field ? gyrokinetic_calc_field_enabled :
                                                    gyrokinetic_calc_field_disabled;

  // Initialize the post-positivity quasineutrality enforcement.
  app->post_positivity_quasineut = false;
  app->post_pos_quasineut_func = gyrokinetic_post_positivity_quasineut_disabled;
  gyrokinetic_post_positivity_quasineut_init(app);

  // Initialize each species.
  for (int i = 0; i < ns; ++i) {
    gk_species_init(gk, app, &app->species[i]);
  }

  for (int i = 0; i < neuts; ++i) {
    gk_neut_species_init(gk, app, &app->neut_species[i]);
  }

  if (gk_field_is_boltzmann(app->field->gkfield_id)) {
    gk_field_boltzmann_init(app, app->field);
  }

  // Initialize each species cross-collisions terms.
  for (int i = 0; i < ns; ++i) {
    struct gk_species *gk_s = &app->species[i];

    // Initialize cross-species elastic collisions.
    gk_species_lbo_cross_init(app, &app->species[i], &gk_s->lbo);
    gk_species_bgk_cross_init(app, &app->species[i], &gk_s->bgk);

    // Initialize cross-species reactions (ionization, recombination, charge exchange) with charged species.
    gk_species_react_cross_init(app, &app->species[i], &gk_s->react);

    // Initialize cross-species reactions (ionization, recombination, charge exchange) with neutral species.
    gk_species_react_cross_init(app, &app->species[i], &gk_s->react_neut);

    // Initialize line radiation.
    gk_species_radiation_init(app, &app->species[i], &gk_s->rad);

    // Initialize cross-species part of the object that scales the species.
    gk_species_scaling_cross_init(app, gk_s, &gk_s->sca);
  }

  for (int i = 0; i < neuts; ++i) {
    // Initialize neutral species cross-species reactions with charged species.
    struct gk_neut_species *gkns = &app->neut_species[i];

    gk_neut_species_react_cross_init(app, gkns, &gkns->react_neut);

    // Initialize cross-species part of the object that scales the species.
    gk_neut_species_scaling_cross_init(app, gkns, &gkns->sca);

    // Initialize wall emission terms.
    for (int d = 0; d < app->cdim; ++d) {
      if (gkns->bc_is_np[d]) {
        if (gkns->lower_bc[d].type == GKYL_BC_GK_SPECIES_RECYCLE) {
          gk_neut_species_recycle_cross_init(app, gkns, &gkns->bc_recycle_lo);
        }
        if (gkns->upper_bc[d].type == GKYL_BC_GK_SPECIES_RECYCLE) {
          gk_neut_species_recycle_cross_init(app, gkns, &gkns->bc_recycle_up);
        }
      }
    }
  }

  // Initialize source terms. Done here as sources may initialize
  // a boundary flux updater for their source species.
  for (int i = 0; i < ns; ++i) {
    gk_species_source_init(app, &app->species[i], &app->species[i].src);
  }
  for (int i = 0; i < neuts; ++i) {
    gk_neut_species_source_init(app, &app->neut_species[i], &app->neut_species[i].src);
  }

  // Use implicit BGK collisions if specified
  bool has_implicit_coll_scheme = false;
  for (int i = 0; i < ns; ++i) {
    if (gk->species[i].collisions.is_implicit) {
      has_implicit_coll_scheme = true;
    }
  }
  for (int i = 0; i < neuts; ++i) {
    if (gk->neut_species[i].collisions.is_implicit) {
      has_implicit_coll_scheme = true;
    }
  }

  // Initialize EIRENE.
  app->eirene = gk_eirene_init(app, gk);

  // Set the appropriate update function for taking a single time step
  // If we have implicit BGK collisions for either the gyrokinetic or neutral species,
  // we perform a first-order operator split and treat those terms implicitly.
  // Otherwise, we default to an SSP-RK3 method.
  if (has_implicit_coll_scheme) {
    app->update_func = gyrokinetic_update_op_split;
  } else {
    app->update_func = gyrokinetic_update_ssp_rk3;
  }

  // Pre-compute time-independent factors in omega_H.
  gkyl_gyrokinetic_app_omegaH_init(app);

  // Initialize stat object.
  app->stat = (struct gkyl_gyrokinetic_stat){
    .use_gpu = app->use_gpu,
    .stage_2_dt_diff = {DBL_MAX, 0.0},
    .stage_3_dt_diff = {DBL_MAX, 0.0},
  };

  app->dts = gkyl_dynvec_new(GKYL_DOUBLE, 1); // Dynvector to store time steps.
  app->is_first_dt_write_call = true;
  app->dt_suggested_last = -1.0;

  gyrokinetic_fdot_args_init(app);
}

gkyl_gyrokinetic_app *
gkyl_gyrokinetic_app_new(struct gkyl_gk *gk)
{
  gkyl_gyrokinetic_app *app = gkyl_gyrokinetic_app_new_geom(gk);
  if (!app) {
    return 0;
  }
  gkyl_gyrokinetic_app_new_solver(gk, app);

  return app;
}

void
gyrokinetic_calc_field(gkyl_gyrokinetic_app *app, double tcurr, const struct gkyl_array *fin[])
{
  app->calc_field_func(app, tcurr, fin);
}

void
gyrokinetic_calc_field_and_apply_bc(
  gkyl_gyrokinetic_app *app, double tcurr, struct gkyl_array *distf[],
  struct gkyl_array *distf_neut[]
)
{
  // Compute fields and apply BCs.

  // Compute the field.
  // MF 2024/09/27/: Need the cast here for consistency. Fixing
  // this may require removing 'const' from a lot of places.
  gyrokinetic_calc_field(app, tcurr, (const struct gkyl_array **)distf);

  // Apply boundary conditions.
  struct timespec wst = gkyl_wall_clock();
  for (int i = 0; i < app->num_species; ++i) {
    gk_species_apply_bc(app, &app->species[i], tcurr, distf[i]);
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    gk_neut_species_apply_bc(app, &app->neut_species[i], distf_neut[i]);
  }
  app->stat.bc_tm += gkyl_time_diff_now_sec(wst);
}

struct gk_species *
gk_find_species(const gkyl_gyrokinetic_app *app, const char *nm)
{
  for (int i = 0; i < app->num_species; ++i) {
    if (strcmp(nm, app->species[i].info.name) == 0) {
      return &app->species[i];
    }
  }
  return 0;
}

int
gk_find_species_idx(const gkyl_gyrokinetic_app *app, const char *nm)
{
  for (int i = 0; i < app->num_species; ++i) {
    if (strcmp(nm, app->species[i].info.name) == 0) {
      return i;
    }
  }
  return -1;
}

struct gk_neut_species *
gk_find_neut_species(const gkyl_gyrokinetic_app *app, const char *nm)
{
  for (int i = 0; i < app->num_neut_species; ++i) {
    if (strcmp(nm, app->neut_species[i].info.name) == 0) {
      return &app->neut_species[i];
    }
  }
  return 0;
}

int
gk_find_neut_species_idx(const gkyl_gyrokinetic_app *app, const char *nm)
{
  for (int i = 0; i < app->num_neut_species; ++i) {
    if (strcmp(nm, app->neut_species[i].info.name) == 0) {
      return i;
    }
  }
  return -1;
}

void
gkyl_gyrokinetic_app_apply_ic(gkyl_gyrokinetic_app *app, double t0)
{
  app->tcurr = t0;
  // Apply ICs that don't depend on other species.
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_app_apply_ic_species(app, i, t0);
  }

  // Set up the response of the adiabatic species from their t=0 moments.
  if (app->field->has_adiabatic_species) {
    gk_field_adiabatic_init(app, app->field);
  }

  for (int i = 0; i < app->num_neut_species; ++i) {
    gkyl_gyrokinetic_app_apply_ic_neut_species(app, i, t0);
  }

  // Apply ICs that depend on other species.
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_app_apply_ic_cross_species(app, i, t0);
  }

  for (int i = 0; i < app->num_neut_species; ++i) {
    gkyl_gyrokinetic_app_apply_ic_cross_neut_species(app, i, t0);
  }

  // Compute the fields and apply BCs.
  struct gkyl_array *distf[app->num_species];
  struct gkyl_array **bflux[app->num_species];
  struct gkyl_array *distf_neut[app->num_neut_species];
  for (int i = 0; i < app->num_species; ++i) {
    distf[i] = app->species[i].f;
    bflux[i] = app->species[i].step_moms.rate;
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    distf_neut[i] = app->neut_species[i].f;
  }
  if (app->field->calc_init_field) {
    if (app->field->info.init_from_file.type == 0 && app->field->info.init_field_profile == 0) {
      // Compute the field.
      // MF 2024/09/27/: Need the cast here for consistency. Fixing
      // this may require removing 'const' from a lot of places.
      gyrokinetic_calc_field_enabled(app, t0, (const struct gkyl_array **)distf);

      // Initial A_parallel from Ampere's law. dApar/dt is zero in the t=0 output.
      if (app->field->is_em) {
        gk_field_accumulate_current_dens(app, app->field, (const struct gkyl_array **)distf);
        gk_field_calc_apar_ic(app, app->field, app->field->apar);
      }
    } else {
      if (app->field->info.init_field_profile == 0) {
        // Read the field.
        gk_field_file_import_init(app, app->field->info.init_from_file);
      } else {
        // Project the field.
        gk_field_project_init(app);
      }
    }
  }

  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    // Scale the adiabatic species to set its density.
    gk_species_scaling_apply(app, gks, &gks->sca, gks->f, bflux);
  }

  // Apply boundary conditions.
  for (int i = 0; i < app->num_species; ++i) {
    gk_species_apply_bc(app, &app->species[i], t0, distf[i]);
  }

  // Compute the boundary fluxes (in the ghost cell of f1) as t=0 diagnostics
  // and recycling BCs need them. The surface fluxes use the ghost cells of f.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    gks->gyroaverage(app, gks, app->field->phi_smooth, gks->gyro_phi);
    gk_species_collisionless_flux(app, gks, &gks->collisionless, distf[i]);
    gk_species_bflux_rhs(app, &gks->bflux, distf[i], gks->f1);
    gk_species_bflux_calc_moms(app, &gks->bflux, gks->f1, bflux[i]);
  }

  for (int i = 0; i < app->num_neut_species; ++i) {
    if (!app->neut_species[i].info.is_static) {
      gk_neut_species_apply_bc(app, &app->neut_species[i], distf_neut[i]);
    }
  }
}

void
gkyl_gyrokinetic_app_apply_ic_species(gkyl_gyrokinetic_app *app, int sidx, double t0)
{
  assert(sidx < app->num_species);

  struct gk_species *gk_s = &app->species[sidx];

  app->tcurr = t0;
  struct timespec wtm = gkyl_wall_clock();
  gk_species_apply_ic(app, gk_s, t0);
  app->stat.init_species_tm += gkyl_time_diff_now_sec(wtm);
}

void
gkyl_gyrokinetic_app_apply_ic_neut_species(gkyl_gyrokinetic_app *app, int sidx, double t0)
{
  assert(sidx < app->num_neut_species);

  struct gk_neut_species *gkns = &app->neut_species[sidx];

  app->tcurr = t0;
  struct timespec wtm = gkyl_wall_clock();
  gk_neut_species_apply_ic(app, gkns, t0);
  app->stat.init_neut_species_tm += gkyl_time_diff_now_sec(wtm);
}

void
gkyl_gyrokinetic_app_apply_ic_cross_species(gkyl_gyrokinetic_app *app, int sidx, double t0)
{
  assert(sidx < app->num_species);

  struct gk_species *gk_s = &app->species[sidx];

  app->tcurr = t0;
  struct timespec wtm = gkyl_wall_clock();
  gk_species_apply_ic_cross(app, gk_s, t0);
  app->stat.init_species_tm += gkyl_time_diff_now_sec(wtm);
}

void
gkyl_gyrokinetic_app_apply_ic_cross_neut_species(gkyl_gyrokinetic_app *app, int sidx, double t0)
{
  assert(sidx < app->num_neut_species);

  struct gk_neut_species *gkns = &app->neut_species[sidx];

  app->tcurr = t0;
  struct timespec wtm = gkyl_wall_clock();
  gk_neut_species_apply_ic_cross(app, gkns, t0);
  app->stat.init_species_tm += gkyl_time_diff_now_sec(wtm);
}

//
// ............. Geometry outputs ............... //
//
static int
gyrokinetic_app_geometry_copy_and_write(
  gkyl_gyrokinetic_app *app, struct gkyl_array *arr, struct gkyl_array *arr_host, char *varNm,
  const char *description
)
{
  gkyl_array_copy(arr_host, arr);

  const char *fmt = "%s%s.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->io_prefix, varNm);
  char fileNm[sz + 1]; // ensures no buffer overflow
  snprintf(fileNm, sizeof fileNm, fmt, app->io_prefix, varNm);

  struct gkyl_msgpack_map_elem desc_elem[] = {
    {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = (char *)description},
  };
  int io_meta_len[] = {app->io_meta_dg_len, app->gk_geom->io_meta_basic_len, 1};
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    app->io_meta_dg, app->gk_geom->io_meta_basic, desc_elem
  };
  struct gkyl_msgpack_data *mt =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

  int status = gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, arr_host, fileNm);
  if (status) {
    fprintf(stderr, "Required geometry output failed: %s (status %d)\n", fileNm, status);
  }
  gkyl_msgpack_data_release(mt);
  return status;
}

/**
 * Write q on the radial grid in 2x/3x or the distributed theta grid at fixed flux in 1x.
 *
 * @param app App whose ranks collectively enter this writer.
 * @param q_host Borrowed host copy of the volume-modal q profile.
 * @return Local output status, or zero if no file is written on this rank.
 */
static int
gyrokinetic_app_write_qsafety(gkyl_gyrokinetic_app *app, const struct gkyl_array *q_host)
{
  if (app->gk_geom->geometry_id != GKYL_GEOMETRY_TOKAMAK) {
    return 0;
  }
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  if (app->cdim > 1 && rank != 0) {
    return 0;
  }

  struct gkyl_rect_grid grid;
  struct gkyl_range range;
  struct gkyl_basis basis;
  struct gkyl_array *profile;
  if (app->cdim == 1) {
    // Retain the existing theta-grid layout, writing each rank's owned cells.
    grid = app->grid;
    range = app->local;
    basis = app->basis;
    profile = gkyl_array_acquire(q_host);
  } else {
    gkyl_rect_grid_init(&grid, 1, app->grid.lower, app->grid.upper, app->grid.cells);
    gkyl_range_init_from_shape(&range, 1, grid.cells);
    gkyl_cart_modal_serendip(&basis, 1, app->basis.poly_order);
    profile = gkyl_array_new(GKYL_DOUBLE, basis.num_basis, range.volume);
    gkyl_array_clear(profile, 0.0);
    int nquad = basis.poly_order + 1;
    int idx[GKYL_MAX_CDIM];
    for (int d = 0; d < app->cdim; ++d) {
      idx[d] = app->local.lower[d];
    }
    for (int cell = 0; cell < grid.cells[0]; ++cell) {
      idx[0] = app->local.lower[0] + cell;
      const double *coeff = gkyl_array_cfetch(q_host, gkyl_range_idx(&app->local, idx));
      double *out = gkyl_array_fetch(profile, cell);
      for (int node = 0; node < nquad; ++node) {
        double eta[GKYL_MAX_CDIM] = {gkyl_gauss_ordinates[nquad][node]};
        double qval = app->basis.eval_expand(eta, coeff), values[basis.num_basis];
        basis.eval(eta, values);
        for (int k = 0; k < basis.num_basis; ++k) {
          out[k] += gkyl_gauss_weights[nquad][node] * qval * values[k];
        }
      }
    }
  }

  struct gkyl_msgpack_map_elem extra[] = {
    {
      .key = "Description",
      .elem_type = GKYL_MP_STRING,
      .cval = "Field-derived COCOS 3 q (closed); full-connection winding (open).",
    },
  };
  struct gkyl_msgpack_map_elem *profile_meta =
    gkyl_msgpack_map_elem_clone(app->io_meta_dg_len, app->io_meta_dg);
  gkyl_msgpack_map_elem_set_string(app->io_meta_dg_len, profile_meta, "basis_type", basis.id);
  int lengths[] = {app->io_meta_dg_len, app->gk_geom->io_meta_basic_len, 1};
  const struct gkyl_msgpack_map_elem *lists[] = {profile_meta, app->gk_geom->io_meta_basic, extra};
  struct gkyl_msgpack_data *meta = gkyl_msgpack_create_union(3, lengths, lists);
  gkyl_msgpack_map_elem_release(app->io_meta_dg_len, profile_meta);
  cstr name = cstr_from_fmt("%sqsafety.gkyl", app->io_prefix);
  int status = app->cdim == 1 ?
                 gkyl_comm_array_write(app->comm, &grid, &range, meta, profile, name.str) :
                 gkyl_grid_sub_array_write(&grid, &range, meta, profile, name.str);
  if (status) {
    fprintf(stderr, "Required geometry output failed: %s (status %d)\n", name.str, status);
  }
  cstr_drop(&name);
  gkyl_msgpack_data_release(meta);
  gkyl_array_release(profile);
  return status;
}

static int
gyrokinetic_app_geometry_copy_and_write_surf(
  gkyl_gyrokinetic_app *app, struct gkyl_array *arr, struct gkyl_array *arr_host,
  struct gkyl_array *arr_host_doubled, char *varNm, int dir, const char *description
)
{
  gkyl_array_copy(arr_host, arr);

  // Upper faces lie one cell ahead of the corresponding lower faces.
  int lower[GKYL_MAX_CDIM], upper[GKYL_MAX_CDIM];
  gkyl_copy_int_arr(app->cdim, app->local.lower, lower);
  gkyl_copy_int_arr(app->cdim, app->local.upper, upper);
  lower[dir] += 1;
  upper[dir] += 1;
  struct gkyl_range upper_faces;
  gkyl_sub_range_init(&upper_faces, &app->local_ext, lower, upper);

  // Stage upper faces in the first component block, move them to the second,
  // then fill the first block with lower faces. The host input stays unchanged.
  gkyl_array_copy_range_to_range(arr_host_doubled, arr_host, &app->local, &upper_faces);
  gkyl_array_set_offset_ncoeff_range(
    arr_host_doubled, 1.0, arr_host_doubled, arr_host->ncomp, 0, arr_host->ncomp, &app->local
  );
  gkyl_array_copy_range(arr_host_doubled, arr_host, &app->local);

  const char *fmt = "%sgeo_surf%d_%s.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->io_prefix, dir, varNm);
  char fileNm[sz + 1]; // ensures no buffer overflow
  snprintf(fileNm, sizeof fileNm, fmt, app->io_prefix, dir, varNm);

  char value_form[32];
  snprintf(value_form, sizeof value_form, "modal_surf%d", dir);
  struct gkyl_msgpack_map_elem io_meta_surf[app->io_meta_dg_len];
  for (int i = 0; i < app->io_meta_dg_len; i++) {
    io_meta_surf[i] = app->io_meta_dg[i];
    if (strcmp(io_meta_surf[i].key, "value_form") == 0) {
      io_meta_surf[i].cval = value_form;
    }
  }
  struct gkyl_msgpack_map_elem desc_elem[] = {
    {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = (char *)description},
  };
  int io_meta_len[] = {app->io_meta_dg_len, app->gk_geom->io_meta_basic_len, 1};
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    io_meta_surf, app->gk_geom->io_meta_basic, desc_elem
  };
  struct gkyl_msgpack_data *mt =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

  int status =
    gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, arr_host_doubled, fileNm);
  if (status) {
    fprintf(stderr, "Required geometry output failed: %s (status %d)\n", fileNm, status);
  }
  gkyl_msgpack_data_release(mt);
  return status;
}

// Temporary I/O indexing for one surface direction; no global field buffer is needed.
struct gyrokinetic_surf_io {
  struct gkyl_comm *comm; // Owned communicator with the nodal decomposition.
  struct gkyl_rect_grid grid; // Global nodal lattice, with computational domain bounds.
  struct gkyl_range local; // Local nodal storage indexed by global node indices.
  struct gkyl_range owned; // Nonoverlapping portion written by this rank.
};

/**
 * Construct surface-node ownership from the existing cell decomposition.
 *
 * @param app App with its configuration decomposition and geometry initialized.
 * @param dir Surface-normal computational direction.
 * @return Temporary I/O context; its communicator must be released by the caller.
 */
static struct gyrokinetic_surf_io
gyrokinetic_surf_io_new(struct gkyl_gyrokinetic_app *app, int dir)
{
  struct gyrokinetic_surf_io io;
  int cuts[GKYL_MAX_CDIM], nodes[GKYL_MAX_CDIM], rank;
  gkyl_rect_decomp_get_cuts(app->decomp, cuts);
  gkyl_comm_get_rank(app->comm, &rank);
  struct gkyl_rect_decomp *decomp = gkyl_rect_decomp_new_from_cuts(app->cdim, cuts, &app->global);
  for (int d = 0; d < app->cdim; ++d) {
    nodes[d] = d == dir ? app->grid.cells[d] + 1 : (app->basis.poly_order + 1) * app->grid.cells[d];
  }
  gkyl_range_init_from_shape1(&decomp->parent_range, app->cdim, nodes);

  // The rank on the upper side owns a shared face; the last rank also owns
  // the global upper endpoint. Tangential Gauss nodes are never duplicated.
  for (int r = 0; r < decomp->ndecomp; ++r) {
    int lower[GKYL_MAX_CDIM], upper[GKYL_MAX_CDIM];
    const struct gkyl_range *cells = &app->decomp->ranges[r];
    for (int d = 0; d < app->cdim; ++d) {
      int stride = d == dir ? 1 : app->basis.poly_order + 1;
      lower[d] = stride * (cells->lower[d] - app->global.lower[d]) + 1;
      upper[d] = stride * (cells->upper[d] - app->global.lower[d] + 1);
      if (d == dir && cells->upper[d] == app->global.upper[d]) {
        upper[d] += 1;
      }
    }
    gkyl_range_init(&decomp->ranges[r], app->cdim, lower, upper);
  }
  gkyl_range_reset_lower(&io.local, &app->gk_geom->nrange_surf[dir], decomp->ranges[rank].lower);
  gkyl_sub_range_init(&io.owned, &io.local, decomp->ranges[rank].lower, decomp->ranges[rank].upper);
  gkyl_rect_grid_init(&io.grid, app->cdim, app->grid.lower, app->grid.upper, nodes);
  int ranks[decomp->ndecomp];
  for (int r = 0; r < decomp->ndecomp; ++r) {
    ranks[r] = r;
  }
  bool valid;
  // Nodal diagnostics reside on the host; avoid constructing a device communicator for I/O.
  struct gkyl_comm *host = gkyl_comm_acquire_host(app->comm);
  io.comm = gkyl_comm_create_comm_from_ranks(host, decomp->ndecomp, ranks, decomp, &valid);
  gkyl_comm_release(host);
  assert(valid);
  gkyl_rect_decomp_release(decomp);
  return io;
}

/**
 * Check shared nodal faces before assigning a single writer to each face.
 * Gyrokinetic decomposes only the last configuration direction.
 *
 * @param app App supplying the block communicator.
 * @param io Global nodal indexing for this surface.
 * @param arr Host nodal values, including the duplicated upper face.
 * @param dir Surface-normal direction.
 * @return True when every duplicated face agrees to floating-point roundoff.
 */
static bool
gyrokinetic_surf_nodes_match(
  struct gkyl_gyrokinetic_app *app, const struct gyrokinetic_surf_io *io,
  const struct gkyl_array *arr, int dir
)
{
  int rank, size;
  gkyl_comm_get_rank(app->comm, &rank);
  gkyl_comm_get_size(app->comm, &size);
  if (dir != app->cdim - 1 || size == 1) {
    return true;
  }

  int lower[GKYL_MAX_CDIM], upper[GKYL_MAX_CDIM];
  gkyl_copy_int_arr(app->cdim, io->local.lower, lower);
  gkyl_copy_int_arr(app->cdim, io->local.upper, upper);
  upper[dir] = lower[dir];
  struct gkyl_range face;
  gkyl_sub_range_init(&face, &io->local, lower, upper);
  struct gkyl_array *send = mkarr(false, arr->ncomp, face.volume);
  struct gkyl_array *recv = mkarr(false, arr->ncomp, face.volume);
  gkyl_array_copy_to_buffer(send->data, arr, &face);
  lower[dir] = upper[dir] = io->local.upper[dir];
  gkyl_sub_range_init(&face, &io->local, lower, upper);
  int mismatch = 0, any_mismatch;
  for (int r = 1; r < size; ++r) {
    gkyl_array_copy(recv, send);
    gkyl_comm_array_bcast_host(app->comm, recv, recv, r);
    if (rank != r - 1) {
      continue;
    }
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &face);
    long node = 0;
    while (gkyl_range_iter_next(&iter)) {
      const double *own = gkyl_array_cfetch(arr, gkyl_range_idx(&face, iter.idx));
      const double *other = gkyl_array_cfetch(recv, node++);
      for (int k = 0; k < arr->ncomp; ++k) {
        uint64_t a, b;
        memcpy(&a, &own[k], sizeof a);
        memcpy(&b, &other[k], sizeof b);
        if (a == b) {
          continue; // Includes identical unavailable NaN markers.
        }
        bool finite = ((a >> 52) & 0x7ff) != 0x7ff && ((b >> 52) & 0x7ff) != 0x7ff;
        if (!finite || fabs(own[k] - other[k]) >
                         128 * DBL_EPSILON * fmax(1.0, fmax(fabs(own[k]), fabs(other[k])))) {
          mismatch = 1;
        }
      }
    }
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_INT, GKYL_MAX, 1, &mismatch, &any_mismatch);
  gkyl_array_release(send);
  gkyl_array_release(recv);
  return !any_mismatch;
}

/**
 * Write complete surface-node data, checking duplicated partition faces.
 *
 * @param app App supplying metadata and the block communicator.
 * @param io Global nodal lattice and this rank's uniquely owned nodes.
 * @param arr Host or device nodal data, including shared faces.
 * @param varNm Variable suffix used in the output filename.
 * @param dir Surface-normal direction.
 * @param description Physical meaning of the output values.
 * @return Zero on success, nonzero if shared nodes disagree or output fails.
 */
static int
gyrokinetic_app_geometry_write_surf_nodal(
  gkyl_gyrokinetic_app *app, const struct gyrokinetic_surf_io *io, struct gkyl_array *arr,
  char *varNm, int dir, const char *description
)
{
  const char *fmt = "%sgeo_surf%d_%s.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->io_prefix, dir, varNm);
  char fileNm[sz + 1];
  snprintf(fileNm, sizeof fileNm, fmt, app->io_prefix, dir, varNm);

  struct gkyl_msgpack_map_elem nodal_meta[app->io_meta_dg_len];
  for (int i = 0; i < app->io_meta_dg_len; ++i) {
    nodal_meta[i] = app->io_meta_dg[i];
    if (strcmp(nodal_meta[i].key, "value_form") == 0) {
      nodal_meta[i].cval = "nodal";
    }
  }
  struct gkyl_msgpack_map_elem desc_elem[] = {
    {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = (char *)description},
    {.key = "surface_direction", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = dir},
    {
      .key = "node_layout",
      .elem_type = GKYL_MP_STRING,
      .cval =
        "Normal cell endpoints; tangential Gauss nodes, cell-major order. Grid bounds describe the computational domain, not uniform sample centers.",
    },
  };
  int io_meta_len[] = {app->io_meta_dg_len, app->gk_geom->io_meta_basic_len, 3};
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    nodal_meta, app->gk_geom->io_meta_basic, desc_elem
  };
  struct gkyl_msgpack_data *mt =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

  // In GPU runs the geometry arrays live on the device; the writer reads host memory.
  struct gkyl_array *arr_ho = mkarr(false, arr->ncomp, arr->size);
  gkyl_array_copy(arr_ho, arr);
  if (!gyrokinetic_surf_nodes_match(app, io, arr_ho, dir)) {
    gkyl_gyrokinetic_app_cout(
      app, stderr, "*** Inconsistent shared surface nodes in %s; refusing ambiguous output.\n",
      fileNm
    );
    gkyl_array_release(arr_ho);
    gkyl_msgpack_data_release(mt);
    return 1;
  }
  int status = gkyl_comm_array_write(io->comm, &io->grid, &io->owned, mt, arr_ho, fileNm);
  gkyl_array_release(arr_ho);
  if (status) {
    fprintf(stderr, "Required geometry output failed: %s (status %d)\n", fileNm, status);
  }
  gkyl_msgpack_data_release(mt);
  return status;
}

int
gyrokinetic_app_write_ts_shift(gkyl_gyrokinetic_app *app)
{
  int status = 0;
  int par_dir = app->cdim - 1;

  if (app->cdim < 3) {
    return 0; // Nothing to write.
  }

  if (app->delta_ts_x_lo) {
    int comm_rank, comm_size;
    ;
    gkyl_comm_get_rank(app->comm, &comm_rank);
    gkyl_comm_get_size(app->comm, &comm_size);

    // Write the shift for TS BCs.
    struct gkyl_msgpack_map_elem io_meta_x[] = {
      {.key = "value_form", .elem_type = GKYL_MP_STRING, .cval = "modal"},
      {
        .key = "poly_order",
        .elem_type = GKYL_MP_UNSIGNED_INT,
        .uval = app->delta_ts_x_basis.poly_order,
      },
      {.key = "basis_type", .elem_type = GKYL_MP_STRING, .cval = app->delta_ts_x_basis.id},
    };
    int io_meta_x_len = sizeof(io_meta_x) / sizeof(io_meta_x[0]);

    int io_meta_ts_len[] = {app->io_meta_basic_len, io_meta_x_len, app->gk_geom->io_meta_basic_len};
    const struct gkyl_msgpack_map_elem *io_meta_ts[] = {
      app->io_meta_basic, io_meta_x, app->gk_geom->io_meta_basic
    };
    struct gkyl_msgpack_data *mt_x =
      gkyl_msgpack_create_union(sizeof(io_meta_ts_len) / sizeof(int), io_meta_ts_len, io_meta_ts);

    const char *vars[] = {"x", "y", "z"};
    const char *edge[] = {"lower", "upper"};
    const char *fmt = "%sbc_%s%s_twistshift.gkyl";

    bool has_LCFS = app->gk_geom->has_LCFS;
    struct gkyl_rect_grid delta_ts_x_grid_core;
    if (has_LCFS) {
      // Twistshift updater stores the shift on a restricted range (the core)
      // but on a full grid. Create a restricted grid for I/O.
      double lower[1], upper[1];
      int cells[] = {app->delta_ts_x_rng.volume};
      if (app->gk_geom->geqdsk_sign_convention == 0) {
        // x increases towards SOL.
        lower[0] = app->delta_ts_x_grid.lower[0];
        upper[0] = app->delta_ts_x_grid.lower[0] + app->delta_ts_x_grid.dx[0] * cells[0];
        gkyl_rect_grid_init(&delta_ts_x_grid_core, app->delta_ts_x_grid.ndim, lower, upper, cells);
      } else {
        // x increases towards SOL.
        lower[0] = app->delta_ts_x_grid.upper[0] - app->delta_ts_x_grid.dx[0] * cells[0];
        upper[0] = app->delta_ts_x_grid.upper[0];
        gkyl_rect_grid_init(&delta_ts_x_grid_core, app->delta_ts_x_grid.ndim, lower, upper, cells);
      }
    } else {
      delta_ts_x_grid_core = app->delta_ts_x_grid;
    }

    if (comm_rank == 0) {
      int sz = gkyl_calc_strlen(fmt, app->io_prefix, vars[par_dir], edge[0]);
      char fileNm[sz + 1]; // ensures no buffer overflow
      sprintf(fileNm, fmt, app->io_prefix, vars[par_dir], edge[0]);
      status |= gkyl_grid_sub_array_write(
        &delta_ts_x_grid_core, &app->delta_ts_x_rng, mt_x, app->delta_ts_x_lo, fileNm
      );
    }

    if (comm_rank == comm_size - 1) {
      int sz = gkyl_calc_strlen(fmt, app->io_prefix, vars[par_dir], edge[1]);
      char fileNm[sz + 1]; // ensures no buffer overflow
      sprintf(fileNm, fmt, app->io_prefix, vars[par_dir], edge[1]);
      status |= gkyl_grid_sub_array_write(
        &delta_ts_x_grid_core, &app->delta_ts_x_rng, mt_x, app->delta_ts_x_up, fileNm
      );
    }
    gkyl_msgpack_data_release(mt_x);
  }
  int64_t failed = status != 0, any_failed;
  gkyl_comm_allreduce_host(app->comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);
  return any_failed;
}

int
gyrokinetic_app_write_geometry(gkyl_gyrokinetic_app *app, struct gkyl_gk_geometry_inp *geometry_inp)
{
  int status = 0;
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  if (rank == 0 && geometry_inp->geometry_id == GKYL_GEOMETRY_TOKAMAK) {
    if (app->multib_bid <= 0) {
      // All blocks share the simulation's discrete equilibrium file.
      cstr file_name = cstr_from_fmt("%s-psi.gkyl", app->name);
      struct gkyl_msgpack_map_elem shared_meta[app->io_meta_basic_len];
      int num_shared = 0;
      for (int i = 0; i < app->io_meta_basic_len; ++i) {
        if (strcmp(app->io_meta_basic[i].key, "block") != 0) {
          shared_meta[num_shared++] = app->io_meta_basic[i];
        }
      }
      status |= gkyl_gk_geometry_write_efit(geometry_inp, shared_meta, num_shared, file_name.str);
      cstr_drop(&file_name);
    }
  }

  // Gather geo into a global array
  struct gkyl_array *arr_ho1 = mkarr(false, app->basis.num_basis, app->local_ext.volume);
  struct gkyl_array *arr_hocdim =
    mkarr(false, app->cdim * app->basis.num_basis, app->local_ext.volume);
  struct gkyl_array *arr_ho3 = mkarr(false, 3 * app->basis.num_basis, app->local_ext.volume);
  struct gkyl_array *arr_ho6 = mkarr(false, 6 * app->basis.num_basis, app->local_ext.volume);
  struct gkyl_array *arr_ho9 = mkarr(false, 9 * app->basis.num_basis, app->local_ext.volume);
  struct gkyl_array *arr_ho27 = mkarr(false, 27 * app->basis.num_basis, app->local_ext.volume);

  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_corn.mc2p, arr_ho3, "geo_corn_mapc2p",
    "Coord map: 3x computational to physical."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_corn.mc2nu_pos, arr_ho3, "geo_corn_mc2nu_pos",
    "Coord map: 3x computational to non-uniform position. "
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_corn.bmag, arr_ho1, "geo_corn_bmag", "Magnetic field magnitude. "
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_corn.bmag_inv, arr_ho1, "geo_corn_bmag_inv",
    "Reciprocal magnetic field magnitude."
  );
  if (app->cdim < 3) {
    if (geometry_inp->geometry_id == GKYL_GEOMETRY_MIRROR ||
        geometry_inp->geometry_id == GKYL_GEOMETRY_TOKAMAK) {
      status |= gyrokinetic_app_geometry_copy_and_write(
        app, app->gk_geom->geo_corn.mc2p_deflated, arr_hocdim, "geo_corn_mapc2p_deflated",
        "Coord map: deflated computational to physical. "
      );
    }

    status |= gyrokinetic_app_geometry_copy_and_write(
      app, app->gk_geom->geo_corn.mc2nu_pos_deflated, arr_hocdim, "geo_corn_mc2nu_pos_deflated",
      "Coord map: deflated computational to non-uniform position."
    );
  }

  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.mc2p, arr_ho3, "geo_int_mapc2p",
    "Coord map: computational to physical."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.bmag, arr_ho1, "geo_int_bmag", "Magnetic field magnitude."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.g_ij, arr_ho6, "geo_int_g_ij", "Covariant metric tensor."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.g_ij_neut, arr_ho6, "geo_int_g_ij_neut",
    "Covariant metric tensor for neutral species."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.dxdz, arr_ho9, "geo_int_dxdz",
    "Cartesian components of tangent vectors."
  );
  if (app->cdim < 3 && app->has_kinetic_neut && app->gk_geom->has_dxdz_grad) {
    // Tangent gradients along all three field-aligned coordinates. Only
    // kinetic neutrals use them (also when reading this geometry back from
    // file), so other runs do not write them.
    status |= gyrokinetic_app_geometry_copy_and_write(
      app, app->gk_geom->geo_int.dxdz_grad, arr_ho27, "geo_int_dxdz_grad",
      "Gradients of the Cartesian tangent vectors along the three field-aligned coordinates."
    );
  }
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.dzdx, arr_ho9, "geo_int_dzdx",
    "Cartesian components of dual vectors."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.normals, arr_ho9, "geo_int_normals",
    "Cartesian components of normal vectors."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.jacobgeo, arr_ho1, "geo_int_jacobgeo", "Conf-space Jacobian."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.jacobgeo_inv, arr_ho1, "geo_int_jacobgeo_inv",
    "Reciprocal of conf-space Jacobian."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.gij, arr_ho6, "geo_int_gij", "Contravariant metric tensor."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.gij_neut, arr_ho6, "geo_int_gij_neut",
    "Contravariant metric tensor for neutral species."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.b_i, arr_ho3, "geo_int_b_i",
    "Covariant components of the magnetic unit vector."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.bcart, arr_ho3, "geo_int_bcart",
    "Cartesian components of the magnetic unit vector."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.cmag, arr_ho1, "geo_int_cmag",
    "Ratio of (Clebsch) magnetic field to the volume element."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.jacobtot, arr_ho1, "geo_int_jacobtot",
    "Conf-space Jacobian times guiding center Jacobian."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.jacobtot_inv, arr_ho1, "geo_int_jacobtot_inv",
    "Reciprocal of jacobtot."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.gxxj, arr_ho1, "geo_int_gxxj",
    "Contravariant metric xx component times conf-space Jacobian."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.gxyj, arr_ho1, "geo_int_gxyj",
    "Contravariant metric xy component times conf-space Jacobian."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.gyyj, arr_ho1, "geo_int_gyyj",
    "Contravariant metric yy component times conf-space Jacobian."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.gxzj, arr_ho1, "geo_int_gxzj",
    "Contravariant metric xz component times conf-space Jacobian."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.eps2, arr_ho1, "geo_int_eps2",
    "Polarization weight quasineutrality equation."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.qprofile, arr_ho1, "geo_int_qprofile", "Safety factor."
  );
  status |= gyrokinetic_app_write_qsafety(app, arr_ho1);
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.B3overB, arr_ho1, "geo_int_B3overB",
    "Reciprocal square root of the zz covariant metric component."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.dualcurlbhatoverB, arr_ho3, "geo_int_dualcurlbhatoverB",
    "Contravariant component of curl of the B-field unit vector divided by bmag."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.dualcurlbhat, arr_ho3, "geo_int_dualcurlbhat",
    "Contravariant component of curl of the B-field unit vector."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.bioverJB, arr_ho3, "geo_int_bioverJB",
    "Covariant components of magnetic unit vector divided by conf-space Jacobian and bmag."
  );
  status |= gyrokinetic_app_geometry_copy_and_write(
    app, app->gk_geom->geo_int.B3, arr_ho1, "geo_int_B3",
    "Contravariant z component of magnetic field. "
  );

  // Describe positions using the coordinate convention of this geometry.
  const char *position_components = app->gk_geom->geometry_id == GKYL_GEOMETRY_TOKAMAK ||
                                        app->gk_geom->geometry_id == GKYL_GEOMETRY_MIRROR ?
                                      "(R, Z, phi)" :
                                      "(X, Y, Z)";
  cstr nodes_description = cstr_from_fmt(
    "Physical positions %s at normal cell endpoints and tangential Gauss nodes.",
    position_components
  );

  // Write surface quantities
  struct gkyl_array *arr_surf_ho1 =
    mkarr(false, app->gk_geom->num_surf_basis, app->local_ext.volume);
  struct gkyl_array *arr_surf_ho2 =
    mkarr(false, 2 * app->gk_geom->num_surf_basis, app->local_ext.volume);
  struct gkyl_array *arr_surf_ho3 =
    mkarr(false, 3 * app->gk_geom->num_surf_basis, app->local_ext.volume);
  struct gkyl_array *arr_surf_ho6 =
    mkarr(false, 6 * app->gk_geom->num_surf_basis, app->local_ext.volume);
  struct gkyl_array *arr_surf_ho9 =
    mkarr(false, 9 * app->gk_geom->num_surf_basis, app->local_ext.volume);
  struct gkyl_array *arr_surf_ho18 =
    mkarr(false, 18 * app->gk_geom->num_surf_basis, app->local_ext.volume);
  for (int dir = 0; dir < app->cdim; dir++) {
    struct gyrokinetic_surf_io io = gyrokinetic_surf_io_new(app, dir);
    if (app->has_kinetic_neut) {
      status |= gyrokinetic_app_geometry_copy_and_write_surf(
        app, app->gk_geom->geo_surf[dir].dxdz, arr_surf_ho9, arr_surf_ho18, "dxdz", dir,
        "Cartesian tangent vectors at faces."
      );
    }
    status |= gyrokinetic_app_geometry_copy_and_write_surf(
      app, app->gk_geom->geo_surf[dir].jacobgeo, arr_surf_ho1, arr_surf_ho2, "jacobgeo", dir,
      "Conf-space Jacobian."
    );
    if (app->gk_geom->geometry_id == GKYL_GEOMETRY_TOKAMAK) {
      status |= gyrokinetic_app_geometry_copy_and_write_surf(
        app, app->gk_geom->geo_surf[dir].jacobgeo_signed, arr_surf_ho1, arr_surf_ho2,
        "jacobgeo_signed", dir, "Signed tokamak R-Z determinant."
      );
    }
    // FD stencils remain internal; ordinary nodes contain all output positions.
    // Tokamak stores its base position in FD storage; other maps also
    // populate the ordinary position array, which MIRROR uses exclusively.
    {
      bool tokamak = app->gk_geom->geometry_id == GKYL_GEOMETRY_TOKAMAK;
      struct gkyl_array *source = tokamak ? app->gk_geom->geo_surf[dir].mc2p_nodal_fd :
                                            app->gk_geom->geo_surf[dir].mc2p_nodal;
      struct gkyl_array *pos = mkarr(app->use_gpu, 3, source->size);
      gkyl_array_set_offset(pos, 1.0, source, 0);
      status |= gyrokinetic_app_geometry_write_surf_nodal(
        app, &io, pos, "nodes", dir, nodes_description.str
      );
      gkyl_array_release(pos);
    }
    status |= gyrokinetic_app_geometry_write_surf_nodal(
      app, &io, app->gk_geom->geo_surf[dir].g_ij_nodal, "g_ij_nodal", dir,
      "Covariant metric tensor at surface quadrature nodes."
    );
    status |= gyrokinetic_app_geometry_write_surf_nodal(
      app, &io, app->gk_geom->geo_surf[dir].lenr_nodal, "lenr_nodal", dir,
      "Length ratios for coordinate surface integrals at surface quadrature nodes."
    );
    status |= gyrokinetic_app_geometry_write_surf_nodal(
      app, &io, app->gk_geom->geo_surf[dir].cmag_nodal, "cmag_nodal", dir,
      "Ratio of (Clebsch) magnetic field to the volume element at surface quadrature nodes."
    );
    status |= gyrokinetic_app_geometry_write_surf_nodal(
      app, &io, app->gk_geom->geo_surf[dir].jacobtot_inv_nodal, "jacobtot_inv_nodal", dir,
      "Reciprocal of conf-space Jacobian times magnetic field at surface quadrature nodes."
    );
    status |= gyrokinetic_app_geometry_write_surf_nodal(
      app, &io, app->gk_geom->geo_surf[dir].B3_nodal, "B3_nodal", dir,
      "Contravariant z component of the magnetic field at surface quadrature nodes."
    );
    status |= gyrokinetic_app_geometry_copy_and_write_surf(
      app, app->gk_geom->geo_surf[dir].jacobtot_inv, arr_surf_ho1, arr_surf_ho2, "jacobtot_inv",
      dir, "Reciprocal of conf-space Jacobian."
    );
    status |= gyrokinetic_app_geometry_copy_and_write_surf(
      app, app->gk_geom->geo_surf[dir].b_i, arr_surf_ho3, arr_surf_ho6, "b_i", dir,
      "Covariant components of the magnetic unit vector."
    );
    status |= gyrokinetic_app_geometry_copy_and_write_surf(
      app, app->gk_geom->geo_surf[dir].cmag, arr_surf_ho1, arr_surf_ho2, "cmag", dir,
      "Ratio of (Clebsch) magnetic field to the volume element."
    );
    status |= gyrokinetic_app_geometry_copy_and_write_surf(
      app, app->gk_geom->geo_surf[dir].bmag, arr_surf_ho1, arr_surf_ho2, "bmag", dir,
      "Magnetic field magnitude."
    );
    status |= gyrokinetic_app_geometry_copy_and_write_surf(
      app, app->gk_geom->geo_surf[dir].B3, arr_surf_ho1, arr_surf_ho2, "B3", dir,
      "Contravariant z component of the magnetic field."
    );
    status |= gyrokinetic_app_geometry_copy_and_write_surf(
      app, app->gk_geom->geo_surf[dir].normcurlbhat, arr_surf_ho1, arr_surf_ho2, "normcurlbhat",
      dir, "Normal component of the curl of the magnetic unit vector. "
    );
    status |= gyrokinetic_app_geometry_copy_and_write_surf(
      app, app->gk_geom->geo_surf[dir].normals, arr_surf_ho9, arr_surf_ho18, "normals", dir,
      "Unit normal vectors. "
    );
    status |= gyrokinetic_app_geometry_copy_and_write_surf(
      app, app->gk_geom->geo_surf[dir].lenr, arr_surf_ho1, arr_surf_ho2, "lenr", dir,
      "Length ratios for coordinate surface integrals. "
    );
    status |= gyrokinetic_app_geometry_copy_and_write_surf(
      app, app->gk_geom->geo_surf[dir].bimpactangle, arr_surf_ho1, arr_surf_ho2, "bimpactangle",
      dir, "Impact angle of the magnetic field."
    );
    status |= gyrokinetic_app_geometry_copy_and_write_surf(
      app, app->gk_geom->geo_surf[dir].deltats, arr_surf_ho1, arr_surf_ho2, "deltats", dir,
      "Raw binormal phase offset relative to y=varphi; not a boundary twist-shift jump."
    );
    gkyl_comm_release(io.comm);
  }
  cstr_drop(&nodes_description);

  // Write out nodes. This has to be done from rank 0 so we need to gather mc2p.
  struct gkyl_array *mc2p_global =
    mkarr(app->use_gpu, app->gk_geom->geo_corn.mc2p->ncomp, app->global_ext.volume);
  gkyl_comm_array_allgather(
    app->comm, &app->local, &app->global, app->gk_geom->geo_corn.mc2p, mc2p_global
  );
  struct gkyl_array *mc2p_global_ho = mkarr(false, mc2p_global->ncomp, mc2p_global->size);
  gkyl_array_copy(mc2p_global_ho, mc2p_global);

  struct gkyl_array *mc2pint_global =
    mkarr(app->use_gpu, app->gk_geom->geo_int.mc2p->ncomp, app->global_ext.volume);
  gkyl_comm_array_allgather(
    app->comm, &app->local, &app->global, app->gk_geom->geo_int.mc2p, mc2pint_global
  );
  struct gkyl_array *mc2pint_global_ho = mkarr(false, mc2pint_global->ncomp, mc2pint_global->size);
  gkyl_array_copy(mc2pint_global_ho, mc2pint_global);

  if (rank == 0) {
    // Create Nodal Range and Grid and Write Nodal Coordinates
    struct gkyl_range nrange;
    gkyl_gk_geometry_init_nodal_range(&nrange, &app->global, app->poly_order);
    struct gkyl_array *mc2p_nodal = mkarr(false, 3, nrange.volume);
    struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&app->basis, &app->grid, false);
    gkyl_nodal_ops_m2n(
      n2m, &app->basis, &app->grid, &nrange, &app->global, 3, mc2p_nodal, mc2p_global_ho, false
    );
    struct gkyl_rect_grid ngrid;
    gkyl_gk_geometry_init_nodal_grid(&ngrid, &app->grid, &nrange);

    const char *fmt = "%s%s.gkyl";
    int sz = gkyl_calc_strlen(fmt, app->io_prefix, "geo_corn_nodes");
    char fileNm[sz + 1]; // ensures no buffer overflow
    sprintf(fileNm, fmt, app->io_prefix, "geo_corn_nodes");

    // Package metadata for node file.
    struct gkyl_msgpack_map_elem desc_nodes[] = {
      {
        .key = "Description",
        .elem_type = GKYL_MP_STRING,
        .cval = "Physical coordinates of grid corner nodes.",
      },
      {.key = "value_form", .elem_type = GKYL_MP_STRING, .cval = "nodal"},
    };
    int io_meta_nodes_len[] = {app->io_meta_dg_len, app->gk_geom->io_meta_basic_len, 1};
    const struct gkyl_msgpack_map_elem *io_meta_nodes[] = {
      app->io_meta_dg, app->gk_geom->io_meta_basic, desc_nodes
    };
    struct gkyl_msgpack_data *mt_nodes = gkyl_msgpack_create_union(
      sizeof(io_meta_nodes_len) / sizeof(int), io_meta_nodes_len, io_meta_nodes
    );

    status |= gkyl_grid_sub_array_write(&ngrid, &nrange, mt_nodes, mc2p_nodal, fileNm);

    gkyl_msgpack_data_release(mt_nodes);
    gkyl_nodal_ops_release(n2m);
    gkyl_array_release(mc2p_nodal);
  }

  if (rank == 0) {
    // Create Interior Nodal Range and Grid and Write Nodal Coordinates
    // nrange_int must be sized from app->global (not the per-rank local nrange_int)
    int num_quad_points_int = app->poly_order + 1;
    int num_nodes_int[GKYL_MAX_CDIM];
    for (int d = 0; d < app->grid.ndim; ++d) {
      num_nodes_int[d] = gkyl_range_shape(&app->global, d) * num_quad_points_int;
    }
    struct gkyl_range nrange_int_global;
    gkyl_range_init_from_shape(&nrange_int_global, app->grid.ndim, num_nodes_int);
    struct gkyl_array *mc2pint_nodal = mkarr(false, 3, nrange_int_global.volume);
    struct gkyl_nodal_ops *n2m = gkyl_nodal_ops_new(&app->basis, &app->grid, false);
    gkyl_nodal_ops_m2n(
      n2m, &app->basis, &app->grid, &nrange_int_global, &app->global, 3, mc2pint_nodal,
      mc2pint_global_ho, true
    );

    struct gkyl_rect_grid ngrid_quad;
    gkyl_gk_geometry_init_nodal_grid(&ngrid_quad, &app->grid, &nrange_int_global);

    const char *fmt = "%s%s.gkyl";
    int sz = gkyl_calc_strlen(fmt, app->io_prefix, "geo_int_nodes");
    char fileNm[sz + 1]; // ensures no buffer overflow
    sprintf(fileNm, fmt, app->io_prefix, "geo_int_nodes");

    struct gkyl_msgpack_map_elem desc_nodesint[] = {
      {
        .key = "Description",
        .elem_type = GKYL_MP_STRING,
        .cval = "Physical coordinates of grid interior nodes.",
      },
      {.key = "value_form", .elem_type = GKYL_MP_STRING, .cval = "quad"},
      {.key = "poly_order", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = app->basis.poly_order},
      {.key = "basis_type", .elem_type = GKYL_MP_STRING, .cval = app->basis.id},
      {.key = "time", .elem_type = GKYL_MP_DOUBLE, .dval = 0.0},
      {.key = "frame", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = 0},
    };
    int io_meta_nodesint_len[] = {
      app->io_meta_basic_len, app->gk_geom->io_meta_basic_len,
      sizeof(desc_nodesint) / sizeof(desc_nodesint[0])
    };
    const struct gkyl_msgpack_map_elem *io_meta_nodesint[] = {
      app->io_meta_basic, app->gk_geom->io_meta_basic, desc_nodesint
    };
    struct gkyl_msgpack_data *mt_nodesint = gkyl_msgpack_create_union(
      sizeof(io_meta_nodesint_len) / sizeof(int), io_meta_nodesint_len, io_meta_nodesint
    );

    status |= gkyl_grid_sub_array_write(
      &ngrid_quad, &nrange_int_global, mt_nodesint, mc2pint_nodal, fileNm
    );
    gkyl_msgpack_data_release(mt_nodesint);

    gkyl_nodal_ops_release(n2m);
    gkyl_array_release(mc2pint_nodal);
  }

  // Write twistshift shift.
  if (app->multib_bid < 0) {
    status |= gyrokinetic_app_write_ts_shift(app);
  }

  gkyl_array_release(mc2p_global);
  gkyl_array_release(mc2p_global_ho);
  gkyl_array_release(mc2pint_global);
  gkyl_array_release(mc2pint_global_ho);
  gkyl_array_release(arr_ho1);
  gkyl_array_release(arr_hocdim);
  gkyl_array_release(arr_ho3);
  gkyl_array_release(arr_ho6);
  gkyl_array_release(arr_ho9);
  gkyl_array_release(arr_ho27);
  gkyl_array_release(arr_surf_ho1);
  gkyl_array_release(arr_surf_ho2);
  gkyl_array_release(arr_surf_ho3);
  gkyl_array_release(arr_surf_ho6);
  gkyl_array_release(arr_surf_ho9);
  gkyl_array_release(arr_surf_ho18);
  int64_t failed = status != 0, any_failed;
  gkyl_comm_allreduce_host(app->comm, GKYL_INT_64, GKYL_MAX, 1, &failed, &any_failed);
  if (!any_failed) {
    gyrokinetic_app_write_geometry_diagnostics(app);
  }
  return any_failed;
}

void
gkyl_gyrokinetic_app_write_geometry(
  gkyl_gyrokinetic_app *app, struct gkyl_gk_geometry_inp *geometry_inp
)
{
  if (gyrokinetic_app_write_geometry(app, geometry_inp)) {
    gkyl_exit("Required geometry output failed on one or more block ranks.");
  }
}

//
// ............. Field outputs ............... //
//
static void
write_field_with_metadata(
  struct gkyl_gyrokinetic_app *app, int frame, const char *field_suffix, const char *description,
  struct gkyl_array *field_host
)
{
  struct gkyl_msgpack_map_elem custom_meta[] = {
    {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = description},
  };
  int io_meta_len[] = {app->io_meta_dg_len, app->gk_geom->io_meta_basic_len, 1};
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    app->io_meta_dg, app->gk_geom->io_meta_basic, custom_meta
  };

  struct gkyl_msgpack_data *mt_data =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);
  const char *fmt = "%s%s_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->io_prefix, field_suffix, frame);
  char fileNm[sz + 1];
  snprintf(fileNm, sizeof(fileNm), fmt, app->io_prefix, field_suffix, frame);
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt_data, field_host, fileNm);
  gkyl_msgpack_data_release(mt_data);
}

void
gkyl_gyrokinetic_app_write_field(gkyl_gyrokinetic_app *app, double tm, int frame)
{
  if (app->field->update_field || frame == 0) {
    struct timespec wtm = gkyl_wall_clock();
    // Copy data from device to host before writing it out.
    if (app->use_gpu) {
      gkyl_array_copy(app->field->phi_host, app->field->phi_smooth);
    }

    // Update metadata for the fields being written out.
    gkyl_msgpack_map_elem_set_double(app->io_meta_dg_len, app->io_meta_dg, "time", tm);
    gkyl_msgpack_map_elem_set_uint(app->io_meta_dg_len, app->io_meta_dg, "frame", frame);

    write_field_with_metadata(app, frame, "field", "Electrostatic potential.", app->field->phi_host);

    if (app->field->is_em) {
      // Copy data from device to host before writing it out.
      if (app->use_gpu) {
        gkyl_array_copy(app->field->apar_host, app->field->apar);
        gkyl_array_copy(app->field->apardot_host, app->field->apardot);
      }

      write_field_with_metadata(
        app, frame, "apar", "Stepped parallel component of the magnetic vector potential.",
        app->field->apar_host
      );

      write_field_with_metadata(
        app, frame, "apardot",
        "Time derivative of the parallel component of the magnetic vector potential obtained with Ohm's law.",
        app->field->apardot_host
      );

      if (app->field->info.em_debug_diagnostics) {
        struct gkyl_array *distf[app->num_species];
        for (int i = 0; i < app->num_species; ++i) {
          distf[i] = app->species[i].f;
        }
        gk_field_accumulate_current_dens(app, app->field, (const struct gkyl_array **)distf);
        gk_field_calc_apar_ic(app, app->field, app->field->apar_ampere);
        if (app->use_gpu) {
          gkyl_array_copy(app->field->apar_ampere_host, app->field->apar_ampere);
        }
        write_field_with_metadata(
          app, frame, "amperesol", "Solution of the Ampere's law.", app->field->apar_ampere_host
        );
      }
    }

    app->stat.field_io_tm += gkyl_time_diff_now_sec(wtm);
    app->stat.n_field_io += 1;
  }
}

void
gkyl_gyrokinetic_app_calc_field_energy(gkyl_gyrokinetic_app *app, double tm)
{
  if (app->field->update_field) {
    struct timespec wst = gkyl_wall_clock();

    gk_field_calc_energy(app, tm, app->field);

    app->stat.field_diag_calc_tm += gkyl_time_diff_now_sec(wst);
    app->stat.n_field_diag += 1;
  }
}

// Metadata for an integrated A_parallel diagnostic with the given description.
static struct gkyl_msgpack_data *
field_apar_energy_metadata(gkyl_gyrokinetic_app *app, const char *description)
{
  struct gkyl_msgpack_map_elem custom_meta[] = {
    {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = description},
  };
  int io_meta_len[] = {app->io_meta_basic_len, app->gk_geom->io_meta_basic_len, 1};
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    app->io_meta_basic, app->gk_geom->io_meta_basic, custom_meta
  };
  return gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);
}

void
gkyl_gyrokinetic_app_write_field_energy(gkyl_gyrokinetic_app *app)
{
  if (app->field->update_field) {
    struct timespec wtm = gkyl_wall_clock();
    // Write out the field energy.
    const char *fmt0 = "%sfield_energy.gkyl";
    int sz0 = gkyl_calc_strlen(fmt0, app->io_prefix);
    char fileNm0[sz0 + 1]; // ensures no buffer overflow
    snprintf(fileNm0, sizeof fileNm0, fmt0, app->io_prefix);

    const char *fmt0_apar = "%sapar_energy.gkyl";
    int sz0_apar = gkyl_calc_strlen(fmt0_apar, app->io_prefix);
    char fileNm0_apar[sz0_apar + 1]; // ensures no buffer overflow
    snprintf(fileNm0_apar, sizeof fileNm0_apar, fmt0_apar, app->io_prefix);

    const char *fmt0_apardot = "%sapardot_energy.gkyl";
    int sz0_apardot = gkyl_calc_strlen(fmt0_apardot, app->io_prefix);
    char fileNm0_apardot[sz0_apardot + 1]; // ensures no buffer overflow
    snprintf(fileNm0_apardot, sizeof fileNm0_apardot, fmt0_apardot, app->io_prefix);

    int rank;
    gkyl_comm_get_rank(app->comm, &rank);

    bool write_em = app->field->is_em;
    bool write_em_debug = write_em && app->field->info.em_debug_diagnostics;
    if (rank == 0) {
      if (app->field->is_first_energy_write_call) {
        // Write to a new file (this ensure previous output is removed).
        struct gkyl_msgpack_map_elem io_meta_phi[] = {
          {
            .key = "Description",
            .elem_type = GKYL_MP_STRING,
            .cval = "Electrostatic field energy.",
          },
        };
        int io_meta_len[] = {app->io_meta_basic_len, app->gk_geom->io_meta_basic_len, 1};
        const struct gkyl_msgpack_map_elem *io_meta[] = {
          app->io_meta_basic, app->gk_geom->io_meta_basic, io_meta_phi
        };
        struct gkyl_msgpack_data *mt =
          gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

        gkyl_dynvec_write_wmeta(app->field->integ_energy, fileNm0, mt);

        if (write_em) {
          struct gkyl_msgpack_data *mt_apar =
            field_apar_energy_metadata(app, "A_parallel field energy.");
          gkyl_dynvec_write_wmeta(app->field->integ_apar_energy, fileNm0_apar, mt_apar);
          gkyl_msgpack_data_release(mt_apar);
        }
        if (write_em_debug) {
          struct gkyl_msgpack_data *mt_apardot = field_apar_energy_metadata(
            app, "A_parallel field energy integral applied to dA_parallel/dt."
          );
          gkyl_dynvec_write_wmeta(app->field->integ_apardot_energy, fileNm0_apardot, mt_apardot);
          gkyl_msgpack_data_release(mt_apardot);
        }
        app->field->is_first_energy_write_call = false;
        gkyl_msgpack_data_release(mt);
      } else {
        // Append to existing file.
        gkyl_dynvec_awrite(app->field->integ_energy, fileNm0);
        if (write_em) {
          gkyl_dynvec_awrite(app->field->integ_apar_energy, fileNm0_apar);
        }
        if (write_em_debug) {
          gkyl_dynvec_awrite(app->field->integ_apardot_energy, fileNm0_apardot);
        }
      }
      app->stat.n_field_diag_io += 1;
    }
    gkyl_dynvec_clear(app->field->integ_energy);
    if (write_em) {
      gkyl_dynvec_clear(app->field->integ_apar_energy);
    }
    if (write_em_debug) {
      gkyl_dynvec_clear(app->field->integ_apardot_energy);
    }

    if (app->field->time_rate_diags) {
      // Write out the time rate of change of the field energy.
      const char *fmt1 = "%sfield_energy_dot.gkyl";
      int sz1 = gkyl_calc_strlen(fmt1, app->io_prefix);
      char fileNm1[sz1 + 1]; // ensures no buffer overflow
      snprintf(fileNm1, sizeof fileNm1, fmt1, app->io_prefix);

      if (rank == 0) {
        if (app->field->is_first_energy_dot_write_call) {
          // Write to a new file (this ensure previous output is removed).
          struct gkyl_msgpack_map_elem io_meta_phi[] = {
            {
              .key = "Description",
              .elem_type = GKYL_MP_STRING,
              .cval = "Electrostatic field energy rate of change.",
            },
          };
          int io_meta_len[] = {app->io_meta_basic_len, app->gk_geom->io_meta_basic_len, 1};
          const struct gkyl_msgpack_map_elem *io_meta[] = {
            app->io_meta_basic, app->gk_geom->io_meta_basic, io_meta_phi
          };
          struct gkyl_msgpack_data *mt =
            gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

          gkyl_dynvec_write_wmeta(app->field->integ_energy_dot, fileNm1, mt);

          app->field->is_first_energy_dot_write_call = false;
          gkyl_msgpack_data_release(mt);
        } else {
          // Append to existing file.
          gkyl_dynvec_awrite(app->field->integ_energy_dot, fileNm1);
        }
        app->stat.n_field_diag_io += 1;
      }
      gkyl_dynvec_clear(app->field->integ_energy_dot);
      if (write_em) {
        // Write out the time rate of change of the field energy.
        const char *fmt2 = "%sapar_energy_dot.gkyl";
        int sz2 = gkyl_calc_strlen(fmt2, app->io_prefix);
        char fileNm2[sz2 + 1]; // ensures no buffer overflow
        snprintf(fileNm2, sizeof fileNm2, fmt2, app->io_prefix);

        if (rank == 0) {
          if (app->field->is_first_apar_energy_dot_write_call) {
            // Write to a new file (this ensure previous output is removed).
            struct gkyl_msgpack_data *mt_apar_dot =
              field_apar_energy_metadata(app, "A_parallel field energy rate of change.");
            gkyl_dynvec_write_wmeta(app->field->integ_apar_energy_dot, fileNm2, mt_apar_dot);
            gkyl_msgpack_data_release(mt_apar_dot);
            app->field->is_first_apar_energy_dot_write_call = false;
          } else {
            // Append to existing file.
            gkyl_dynvec_awrite(app->field->integ_apar_energy_dot, fileNm2);
          }
          app->stat.n_field_diag_io += 1;
        }
        gkyl_dynvec_clear(app->field->integ_apar_energy_dot);
      }
    }

    app->stat.field_diag_io_tm += gkyl_time_diff_now_sec(wtm);
  }
}

//
// ............. Species outputs ............... //
//
void
gkyl_gyrokinetic_app_write_species(gkyl_gyrokinetic_app *app, int sidx, double tm, int frame)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_write(app, gks, tm, frame);
}

void
gkyl_gyrokinetic_app_write_neut_species(gkyl_gyrokinetic_app *app, int sidx, double tm, int frame)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  gk_neut_species_write(app, gkns, tm, frame);
}

void
gkyl_gyrokinetic_app_write_species_mom(gkyl_gyrokinetic_app *app, int sidx, double tm, int frame)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_write_mom(app, gks, tm, frame);
}

void
gkyl_gyrokinetic_app_write_neut_species_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  gk_neut_species_write_mom(app, gkns, tm, frame);
}

void
gkyl_gyrokinetic_app_calc_species_integrated_mom(gkyl_gyrokinetic_app *app, int sidx, double tm)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_calc_integrated_mom(app, gks, tm);
}

void
gkyl_gyrokinetic_app_calc_neut_species_integrated_mom(gkyl_gyrokinetic_app *app, int sidx, double tm)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  gk_neut_species_calc_integrated_mom(app, gkns, tm);
}

void
gkyl_gyrokinetic_app_calc_species_boundary_flux_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm
)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_bflux_calc_integrated_mom(app, gks, &gks->bflux, tm);
}

void
gkyl_gyrokinetic_app_calc_neut_species_boundary_flux_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm
)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  gk_neut_species_bflux_calc_integrated_mom(app, gkns, &gkns->bflux, tm);
}

void
gkyl_gyrokinetic_app_write_species_integrated_mom(gkyl_gyrokinetic_app *app, int sidx)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_write_integrated_mom(app, gks);
}

void
gkyl_gyrokinetic_app_write_neut_species_integrated_mom(gkyl_gyrokinetic_app *app, int sidx)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  gk_neut_species_write_integrated_mom(app, gkns);
}

void
gkyl_gyrokinetic_app_calc_species_L2norm(gkyl_gyrokinetic_app *app, int sidx, double tm)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_calc_L2norm(app, gks, tm);
}

void
gkyl_gyrokinetic_app_write_species_L2norm(gkyl_gyrokinetic_app *app, int sidx)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_write_L2norm(app, gks);
}

void
gkyl_gyrokinetic_app_write_species_boundary_flux_integrated_mom(gkyl_gyrokinetic_app *app, int sidx)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_bflux_write_integrated_mom(app, gks, &gks->bflux);
}

void
gkyl_gyrokinetic_app_write_species_boundary_flux_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_bflux_write_mom(app, gks, &gks->bflux, tm, frame);
}

void
gkyl_gyrokinetic_app_write_neut_species_boundary_flux_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx
)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  gk_neut_species_bflux_write_integrated_mom(app, gkns, &gkns->bflux);
}

void
gkyl_gyrokinetic_app_write_neut_species_boundary_flux_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  gk_neut_species_bflux_write_mom(app, gkns, &gkns->bflux, tm, frame);
}

//
// ............. Source outputs ............... //
//
void
gkyl_gyrokinetic_app_write_species_source(gkyl_gyrokinetic_app *app, int sidx, double tm, int frame)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_source_write(app, gks, tm, frame);
}

void
gkyl_gyrokinetic_app_write_neut_species_source(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  gk_neut_species_source_write(app, gkns, tm, frame);
}

void
gkyl_gyrokinetic_app_write_species_source_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_source_write_mom(app, gks, tm, frame);
}

void
gkyl_gyrokinetic_app_write_neut_species_source_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  gk_neut_species_source_write_mom(app, gkns, tm, frame);
}

void
gkyl_gyrokinetic_app_calc_species_source_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm
)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_source_calc_integrated_mom(app, gks, tm);
}

void
gkyl_gyrokinetic_app_calc_neut_species_source_integrated_mom(
  gkyl_gyrokinetic_app *app, int sidx, double tm
)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  gk_neut_species_source_calc_integrated_mom(app, gkns, tm);
}

void
gkyl_gyrokinetic_app_calc_species_balance(gkyl_gyrokinetic_app *app, int sidx, double tm, double dt)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_balance_calc(app, gks, &gks->gksbal, tm, dt);
}

void
gkyl_gyrokinetic_app_write_species_balance(gkyl_gyrokinetic_app *app, int sidx)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_balance_write(app, gks, &gks->gksbal);
}

void
gkyl_gyrokinetic_app_calc_neut_species_balance(
  gkyl_gyrokinetic_app *app, int sidx, double tm, double dt
)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  gk_neut_species_balance_calc(app, gkns, tm, dt);
}

void
gkyl_gyrokinetic_app_write_neut_species_balance(gkyl_gyrokinetic_app *app, int sidx)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  gk_neut_species_balance_write(app, gkns, &gkns->gksbal);
}

void
gkyl_gyrokinetic_app_calc_balance(gkyl_gyrokinetic_app *app, double tm, double dt)
{
  gk_app_balance_calc(app, &app->gkbal, tm, dt);
}

void
gkyl_gyrokinetic_app_write_balance(gkyl_gyrokinetic_app *app)
{
  gk_app_balance_write(app, &app->gkbal);
}

void
gkyl_gyrokinetic_app_write_species_source_integrated_mom(gkyl_gyrokinetic_app *app, int sidx)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_source_write_integrated_mom(app, gks);
}

void
gkyl_gyrokinetic_app_write_neut_species_source_integrated_mom(gkyl_gyrokinetic_app *app, int sidx)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  gk_neut_species_source_write_integrated_mom(app, gkns);
}

//
// ............. Damping outputs ............... //
//
void
gkyl_gyrokinetic_app_write_species_damping(gkyl_gyrokinetic_app *app, int sidx, double tm, int frame)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_damping_write(app, gks, tm, frame);
}

//
// ............. df/dt multiplier outputs ............... //
//
void
gkyl_gyrokinetic_app_write_species_fdot_multiplier(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_fdot_multiplier_write(app, gks, &gks->fdot_mult, tm, frame);
}

//
// ............. BGK Source outputs ............... //
//
void
gkyl_gyrokinetic_app_write_species_source_bgk_diagnostics(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_source_bgk_write_diags(app, gks, &gks->bgk_src, tm, frame);
}

void
gkyl_gyrokinetic_app_calc_species_source_bgk_integrated_diagnostics(
  gkyl_gyrokinetic_app *app, int sidx, double tm
)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_source_bgk_calc_integrated_diags(app, gks, &gks->bgk_src, tm);
}

void
gkyl_gyrokinetic_app_write_species_source_bgk_integrated_diagnostics(
  gkyl_gyrokinetic_app *app, int sidx
)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_source_bgk_write_integrated_diags(app, gks, &gks->bgk_src);
}

//
// ............. EIRENE outputs ............... //
//
void
gkyl_gyrokinetic_app_write_eirene_diagnostics(gkyl_gyrokinetic_app *app, double tm, int frame)
{
  gk_eirene_write(app, tm, frame);
}

void
gkyl_gyrokinetic_app_calc_eirene_integrated_diagnostics(gkyl_gyrokinetic_app *app, double tm)
{
  gk_eirene_calc_integrated_diagnostics(app, tm);
}

void
gkyl_gyrokinetic_app_write_eirene_integrated_diagnostics(gkyl_gyrokinetic_app *app)
{
  gk_eirene_write_integrated_diagnostics(app);
}

// ............. Collisionless outputs ............... //
//
void
gkyl_gyrokinetic_app_write_species_collisionless_diagnostics(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_collisionless_write_diags(app, gks, &gks->collisionless, tm, frame);
}

// ............. Positivity outputs ............... //
//
void
gkyl_gyrokinetic_app_write_species_positivity_diagnostics(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_positivity_write_diags(app, gks, &gks->positivity, tm, frame);
}

void
gkyl_gyrokinetic_app_calc_species_positivity_integrated_diagnostics(
  gkyl_gyrokinetic_app *app, int sidx, double tm
)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_positivity_calc_integrated_diags(app, gks, &gks->positivity, tm);
}

void
gkyl_gyrokinetic_app_write_species_positivity_integrated_diagnostics(
  gkyl_gyrokinetic_app *app, int sidx
)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_positivity_write_integrated_diags(app, gks, &gks->positivity);
}

//
// ............. LTE outputs ............... //
//

void
gkyl_gyrokinetic_app_write_species_lte_max_corr_status(gkyl_gyrokinetic_app *app, int sidx)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_lte_write_max_corr_status(app, gks);
}

void
gkyl_gyrokinetic_app_write_neut_species_lte_max_corr_status(gkyl_gyrokinetic_app *app, int sidx)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  gk_neut_species_lte_write_max_corr_status(app, gkns);
}

//
// ............. Collision outputs ............... //
//
void
gkyl_gyrokinetic_app_write_species_lbo_mom(gkyl_gyrokinetic_app *app, int sidx, double tm, int frame)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_lbo_write_mom(app, gks, tm, frame);
}

void
gkyl_gyrokinetic_app_write_species_bgk_mom(gkyl_gyrokinetic_app *app, int sidx, double tm, int frame)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_bgk_write_mom(app, gks, tm, frame);
}

//
// ............. Radiation outputs ............... //
//
void
gkyl_gyrokinetic_app_write_species_rad_drag(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_radiation_write_drag(app, gks, tm, frame);
}

void
gkyl_gyrokinetic_app_write_species_rad_emissivity(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_radiation_write_emissivity(app, gks, tm, frame);
}

void
gkyl_gyrokinetic_app_calc_species_rad_integrated_mom(gkyl_gyrokinetic_app *app, int sidx, double tm)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_radiation_calc_integrated_mom(app, gks, tm);
}

void
gkyl_gyrokinetic_app_write_species_rad_integrated_mom(gkyl_gyrokinetic_app *app, int sidx)
{
  struct gk_species *gks = &app->species[sidx];
  gk_species_radiation_write_integrated_mom(app, gks);
}

//
// ............. Neutral reaction outputs ............... //
//
void
gkyl_gyrokinetic_app_write_species_react(
  gkyl_gyrokinetic_app *app, int sidx, int ridx, double tm, int frame
)
{
  struct gk_species *gks = &app->species[sidx];
  struct gk_react *gkr = &gks->react;
  gk_species_react_write(app, gks, gkr, ridx, tm, frame);
}

void
gkyl_gyrokinetic_app_write_species_react_neut(
  gkyl_gyrokinetic_app *app, int sidx, int ridx, double tm, int frame
)
{
  struct gk_species *gks = &app->species[sidx];
  struct gk_react *gkr = &gks->react_neut;
  gk_species_react_write(app, gks, gkr, ridx, tm, frame);
}

void
gkyl_gyrokinetic_app_write_neut_species_react_neut(
  gkyl_gyrokinetic_app *app, int sidx, int ridx, double tm, int frame
)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];
  struct gk_react *gkr = &gkns->react_neut;
  gk_neut_species_react_write(app, gkns, gkr, ridx, tm, frame);
}

//
// ............. Functions that group several outputs for a single species ............... //
//
void
gkyl_gyrokinetic_app_write_species_phase(gkyl_gyrokinetic_app *app, int sidx, double tm, int frame)
{
  gkyl_gyrokinetic_app_write_species(app, sidx, tm, frame);

  gkyl_gyrokinetic_app_write_species_source(app, sidx, tm, frame);

  gkyl_gyrokinetic_app_write_species_damping(app, sidx, tm, frame);

  gkyl_gyrokinetic_app_write_species_fdot_multiplier(app, sidx, tm, frame);

  gkyl_gyrokinetic_app_write_species_rad_drag(app, sidx, tm, frame);

  gkyl_gyrokinetic_app_write_species_collisionless_diagnostics(app, sidx, tm, frame);
}

void
gkyl_gyrokinetic_app_write_neut_species_phase(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
)
{
  gkyl_gyrokinetic_app_write_neut_species(app, sidx, tm, frame);

  gkyl_gyrokinetic_app_write_neut_species_source(app, sidx, tm, frame);
}

void
gkyl_gyrokinetic_app_write_species_conf(gkyl_gyrokinetic_app *app, int sidx, double tm, int frame)
{
  gkyl_gyrokinetic_app_write_species_mom(app, sidx, tm, frame);

  gkyl_gyrokinetic_app_write_species_source_mom(app, sidx, tm, frame);

  gkyl_gyrokinetic_app_write_species_source_bgk_diagnostics(app, sidx, tm, frame);

  gkyl_gyrokinetic_app_write_species_positivity_diagnostics(app, sidx, tm, frame);

  gkyl_gyrokinetic_app_write_species_lbo_mom(app, sidx, tm, frame);

  gkyl_gyrokinetic_app_write_species_bgk_mom(app, sidx, tm, frame);

  gkyl_gyrokinetic_app_write_species_rad_emissivity(app, sidx, tm, frame);

  struct gk_species *gks = &app->species[sidx];
  for (int j = 0; j < gks->react.num_react; ++j) {
    gkyl_gyrokinetic_app_write_species_react(app, sidx, j, tm, frame);
  }
  for (int j = 0; j < gks->react_neut.num_react; ++j) {
    gkyl_gyrokinetic_app_write_species_react_neut(app, sidx, j, tm, frame);
  }

  gkyl_gyrokinetic_app_write_species_boundary_flux_mom(app, sidx, tm, frame);
}

void
gkyl_gyrokinetic_app_write_neut_species_conf(
  gkyl_gyrokinetic_app *app, int sidx, double tm, int frame
)
{
  gkyl_gyrokinetic_app_write_neut_species_mom(app, sidx, tm, frame);

  gkyl_gyrokinetic_app_write_neut_species_source_mom(app, sidx, tm, frame);

  struct gk_neut_species *gkns = &app->neut_species[sidx];

  for (int j = 0; j < gkns->react_neut.num_react; ++j) {
    gkyl_gyrokinetic_app_write_neut_species_react_neut(app, sidx, j, tm, frame);
  }

  if (gkns->lower_bc[app->cdim - 1].type == GKYL_BC_GK_SPECIES_RECYCLE) {
    gk_neut_species_recycle_write_flux(app, gkns, &gkns->bc_recycle_lo, tm, frame);
  }
  if (gkns->upper_bc[app->cdim - 1].type == GKYL_BC_GK_SPECIES_RECYCLE) {
    gk_neut_species_recycle_write_flux(app, gkns, &gkns->bc_recycle_up, tm, frame);
  }

  gkyl_gyrokinetic_app_write_neut_species_boundary_flux_mom(app, sidx, tm, frame);
}

//
// ............. Functions that group several species outputs ............... //
//
void
gkyl_gyrokinetic_app_write_mom(gkyl_gyrokinetic_app *app, double tm, int frame)
{
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_app_write_species_mom(app, i, tm, frame);
    gkyl_gyrokinetic_app_write_species_source_mom(app, i, tm, frame);
    gkyl_gyrokinetic_app_write_species_source_bgk_diagnostics(app, i, tm, frame);
    gkyl_gyrokinetic_app_write_species_positivity_diagnostics(app, i, tm, frame);
    gkyl_gyrokinetic_app_write_species_lbo_mom(app, i, tm, frame);
    gkyl_gyrokinetic_app_write_species_bgk_mom(app, i, tm, frame);
    gkyl_gyrokinetic_app_write_species_rad_emissivity(app, i, tm, frame);
    gkyl_gyrokinetic_app_write_species_boundary_flux_mom(app, i, tm, frame);
  }

  for (int i = 0; i < app->num_neut_species; ++i) {
    gkyl_gyrokinetic_app_write_neut_species_mom(app, i, tm, frame);
    gkyl_gyrokinetic_app_write_neut_species_source_mom(app, i, tm, frame);
    gkyl_gyrokinetic_app_write_neut_species_boundary_flux_mom(app, i, tm, frame);
  }
}

void
gkyl_gyrokinetic_app_calc_integrated_mom(gkyl_gyrokinetic_app *app, double tm, double dt)
{
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_app_calc_species_integrated_mom(app, i, tm);
    gkyl_gyrokinetic_app_calc_species_rad_integrated_mom(app, i, tm);
    gkyl_gyrokinetic_app_calc_species_boundary_flux_integrated_mom(app, i, tm);
    gkyl_gyrokinetic_app_calc_species_source_integrated_mom(app, i, tm);
    gkyl_gyrokinetic_app_calc_species_source_bgk_integrated_diagnostics(app, i, tm);
    gkyl_gyrokinetic_app_calc_species_positivity_integrated_diagnostics(app, i, tm);
    gkyl_gyrokinetic_app_calc_species_balance(app, i, tm, dt);
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    gkyl_gyrokinetic_app_calc_neut_species_integrated_mom(app, i, tm);
    gkyl_gyrokinetic_app_calc_neut_species_source_integrated_mom(app, i, tm);
    gkyl_gyrokinetic_app_calc_neut_species_boundary_flux_integrated_mom(app, i, tm);
    gkyl_gyrokinetic_app_calc_neut_species_balance(app, i, tm, dt);
  }

  gkyl_gyrokinetic_app_calc_balance(app, tm, dt);

  gkyl_gyrokinetic_app_calc_eirene_integrated_diagnostics(app, tm);
}

void
gkyl_gyrokinetic_app_calc_L2norm(gkyl_gyrokinetic_app *app, double tm)
{
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_app_calc_species_L2norm(app, i, tm);
  }
}

void
gkyl_gyrokinetic_app_write_integrated_mom(gkyl_gyrokinetic_app *app)
{
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_app_write_species_integrated_mom(app, i);
    gkyl_gyrokinetic_app_write_species_source_integrated_mom(app, i);
    gkyl_gyrokinetic_app_write_species_source_bgk_integrated_diagnostics(app, i);
    gkyl_gyrokinetic_app_write_species_positivity_integrated_diagnostics(app, i);
    gkyl_gyrokinetic_app_write_species_lte_max_corr_status(app, i);
    gkyl_gyrokinetic_app_write_species_rad_integrated_mom(app, i);
    gkyl_gyrokinetic_app_write_species_boundary_flux_integrated_mom(app, i);
    gkyl_gyrokinetic_app_write_species_balance(app, i);
  }
  gkyl_gyrokinetic_app_write_balance(app);

  for (int i = 0; i < app->num_neut_species; ++i) {
    gkyl_gyrokinetic_app_write_neut_species_integrated_mom(app, i);
    gkyl_gyrokinetic_app_write_neut_species_source_integrated_mom(app, i);
    gkyl_gyrokinetic_app_write_neut_species_lte_max_corr_status(app, i);
    gkyl_gyrokinetic_app_write_neut_species_boundary_flux_integrated_mom(app, i);
    gkyl_gyrokinetic_app_write_neut_species_balance(app, i);
  }

  gkyl_gyrokinetic_app_write_eirene_integrated_diagnostics(app);
}

void
gkyl_gyrokinetic_app_write_L2norm(gkyl_gyrokinetic_app *app)
{
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_app_write_species_L2norm(app, i);
  }
}

void
gkyl_gyrokinetic_app_write_conf(gkyl_gyrokinetic_app *app, double tm, int frame)
{
  gkyl_gyrokinetic_app_write_field(app, tm, frame);

  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_app_write_species_conf(app, i, tm, frame);
  }

  for (int i = 0; i < app->num_neut_species; ++i) {
    gkyl_gyrokinetic_app_write_neut_species_conf(app, i, tm, frame);
  }

  gkyl_gyrokinetic_app_write_eirene_diagnostics(app, tm, frame);
}

void
gkyl_gyrokinetic_app_write_phase(gkyl_gyrokinetic_app *app, double tm, int frame)
{
  for (int i = 0; i < app->num_species; ++i) {
    gkyl_gyrokinetic_app_write_species_phase(app, i, tm, frame);
  }

  for (int i = 0; i < app->num_neut_species; ++i) {
    gkyl_gyrokinetic_app_write_neut_species_phase(app, i, tm, frame);
  }
}

void
gkyl_gyrokinetic_app_write(gkyl_gyrokinetic_app *app, double tm, int frame)
{
  gkyl_gyrokinetic_app_write_phase(app, tm, frame);

  gkyl_gyrokinetic_app_write_conf(app, tm, frame);
}
//
// ............. End of write functions ............... //
//

double
gyrokinetic_dfdt(
  gkyl_gyrokinetic_app *app, double tcurr, struct gkyl_gyrokinetic_fdot_args *fdot_args
)
{
  const struct gkyl_array **fin = fdot_args->fin;
  const struct gkyl_array **fin_neut = fdot_args->fin_neut;
  struct gkyl_array **fout = fdot_args->fout;
  struct gkyl_array **fout_neut = fdot_args->fout_neut;
  struct gkyl_array ***smom_out = fdot_args->smom_out;
  struct gkyl_array ***smom_out_neut = fdot_args->smom_out_neut;

  double dtmin = DBL_MAX;

  // Compute moments needed by various modules.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gk_s = &app->species[i];
    gk_species_lbo_moms(app, gk_s, &gk_s->lbo, fin[i]);
    gk_species_bgk_moms(app, gk_s, &gk_s->bgk, fin[i]);
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    struct gk_neut_species *gkns = &app->neut_species[i];
    gk_neut_species_bgk_moms(app, gkns, &gkns->bgk, fin_neut[i]);
  }

  // Compute cross-species moments needed by various modules.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gk_s = &app->species[i];

    // Elastic collisions.
    gk_species_lbo_cross_moms(app, gk_s, &gk_s->lbo, fin[i]);
    gk_species_bgk_cross_moms(app, gk_s, &gk_s->bgk, fin[i]);

    // Reactions (e.g. ionization, recombination charge exchange).
    gk_species_react_cross_moms(app, gk_s, &gk_s->react, fin, fin_neut);
    gk_species_react_cross_moms(app, gk_s, &gk_s->react_neut, fin, fin_neut);

    // Line radiation.
    gk_species_radiation_moms(app, gk_s, &gk_s->rad, fin, fin_neut);

    // Scaling.
    gk_species_scaling_cross_moms(app, gk_s, &gk_s->sca, fin, fin_neut);
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    struct gk_neut_species *gkns = &app->neut_species[i];

    // Reactions (e.g. ionization, recombination charge exchange).
    gk_neut_species_react_cross_moms(app, gkns, &gkns->react_neut, fin, fin_neut);

    // Scaling.
    gk_neut_species_scaling_cross_moms(app, gkns, &gkns->sca, fin, fin_neut);
  }

  // Build the GK RHS in two steps.
  // 1. Configuration space surface fluxes and ES (+ Apar) volume terms.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gk_s = &app->species[i];
    gk_species_rhs(app, gk_s, fin[i], fout[i], smom_out[i]);
  }
  // Compute Apardot (solves Ohm's law using the current state of the RHS).
  gk_field_em_rhs(app, app->field, fin, fout);
  // Update aparout.
  gk_field_em_copy_range(app->field, fdot_args->aparout, app->field->apardot, &app->local_ext);

  // 2. Finish building the EM GK RHS (vpar surface flux and Apardot volume term).
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gk_s = &app->species[i];
    gk_species_rhs_em_complete(app, gk_s, fin[i], fout[i], smom_out[i]);
    gk_species_update_bflux(app, gk_s, fin[i], fout[i], smom_out[i]);
  }

  for (int i = 0; i < app->num_neut_species; ++i) {
    struct gk_neut_species *gkns = &app->neut_species[i];
    double dt1 = gk_neut_species_rhs(app, gkns, fin_neut[i], fout_neut[i], smom_out_neut[i]);
    dtmin = fmin(dtmin, dt1);
  }

  gk_eirene_rhs(app, fin, fout, smom_out);

  // Sources. Done after df/dt in case boundary fluxes are needed.
  for (int i = 0; i < app->num_species; ++i) {
    gk_species_source_rhs(app, &app->species[i], &app->species[i].src, fin[i], fout[i]);
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    gk_neut_species_source_rhs(
      app, &app->neut_species[i], &app->neut_species[i].src, fin_neut[i], fout_neut[i]
    );
  }

  // Compute the CFL condition. Done after Eirene, whose BGK source adds to the species cflrate.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gk_s = &app->species[i];
    double dt1 = gk_species_get_cfl(app, gk_s, fin[i], fout[i], smom_out[i]);
    dtmin = fmin(dtmin, dt1);
  }

  // Multiply dfdt (fout) by a factor.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gks = &app->species[i];
    gk_species_fdot_multiplier_advance_times_rate(
      app, gks, &gks->fdot_mult, app->field->phi_smooth, fin[i], fout[i]
    );
  }

  return dtmin;
}

void
gyrokinetic_rhs(
  gkyl_gyrokinetic_app *app, double tcurr, double dt, struct gkyl_gyrokinetic_fdot_args *fdot_args,
  struct gkyl_update_status *st
)
{
  double dtmin = gyrokinetic_dfdt(app, tcurr, fdot_args);

  struct timespec wtm = gkyl_wall_clock();
  double dt_max_rel_diff = 0.01;
  // Check if dtmin is slightly smaller than dt. Use dt if it is
  // (avoids retaking steps if dt changes are very small).
  double dt_rel_diff = (dt - dtmin) / dt;
  if (dt_rel_diff > 0 && dt_rel_diff < dt_max_rel_diff) {
    dtmin = dt;
  }

  // Compute minimum time-step across all processors.
  double dtmin_local = dtmin, dtmin_global;
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MIN, 1, &dtmin_local, &dtmin_global);
  dtmin = dtmin_global;

  // Don't take a time-step larger that input dt.
  double dta = st->dt_actual = dt < dtmin ? dt : dtmin;
  st->dt_suggested = dtmin;
  app->stat.dfdt_dt_reduce_tm += gkyl_time_diff_now_sec(wtm);
}

void
gyrokinetic_rhs_implicit(
  gkyl_gyrokinetic_app *app, double tcurr, double dt, struct gkyl_gyrokinetic_fdot_args *fdot_args,
  struct gkyl_update_status *st
)
{
  const struct gkyl_array **fin = fdot_args->fin;
  const struct gkyl_array **fin_neut = fdot_args->fin_neut;
  struct gkyl_array **fout = fdot_args->fout;
  struct gkyl_array **fout_neut = fdot_args->fout_neut;
  struct gkyl_array ***smom_out = fdot_args->smom_out;
  struct gkyl_array ***smom_out_neut = fdot_args->smom_out_neut;

  // Compute moments needed by various modules.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gk_s = &app->species[i];
    gk_species_bgk_moms_implicit(app, gk_s, &gk_s->bgk, fin[i]);
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    struct gk_neut_species *gkns = &app->neut_species[i];
    gk_neut_species_bgk_moms_implicit(app, gkns, &gkns->bgk, fin_neut[i]);
  }

  // Compute cross-species moments needed by various modules.
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gk_s = &app->species[i];
    // Elastic collisions.
    gk_species_bgk_cross_moms_implicit(app, gk_s, &gk_s->bgk, fin[i]);
  }

  // Compute df/dt from implicit terms (not including sources).
  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gk_s = &app->species[i];
    gk_species_rhs_implicit(app, gk_s, fin[i], fout[i], smom_out[i], dt);
  }
  for (int i = 0; i < app->num_neut_species; ++i) {
    struct gk_neut_species *gkns = &app->neut_species[i];
    gk_neut_species_rhs_implicit(app, gkns, fin_neut[i], fout_neut[i], smom_out_neut[i], dt);
  }
}

struct gkyl_update_status
gkyl_gyrokinetic_update(gkyl_gyrokinetic_app *app, double dt)
{
  app->stat.nup += 1;
  struct timespec wst = gkyl_wall_clock();

  struct gkyl_update_status status = app->update_func(app, dt);
  app->tcurr += status.dt_actual;

  app->stat.time_loop_tm += gkyl_time_diff_now_sec(wst);
  // Check for any CUDA errors during time step
  if (app->use_gpu) {
    checkCuda(cudaGetLastError());
  }
  return status;
}

struct gkyl_gyrokinetic_stat
gkyl_gyrokinetic_app_stat(gkyl_gyrokinetic_app *app)
{
  struct gkyl_gyrokinetic_stat *stat = &app->stat;

  // Timers not yet computed in app directly.
  stat->time_rate_diags_tm = stat->fdot_tm + stat->phidot_tm;
  stat->pos_shift_tm =
    stat->species_pos_shift_tm + stat->neut_species_pos_shift_tm + stat->pos_shift_quasineut_tm;
  stat->io_tm = stat->species_io_tm + stat->species_diag_calc_tm + stat->species_diag_io_tm +
                stat->neut_species_io_tm + stat->neut_species_diag_calc_tm +
                stat->neut_species_diag_io_tm + stat->field_io_tm + stat->field_diag_calc_tm +
                stat->field_diag_io_tm + stat->app_io_tm;

  // Additions of several timers.
  stat->fwd_euler_sum_tm =
    stat->species_coll_mom_tm + stat->species_react_mom_tm + stat->neut_species_coll_mom_tm +
    stat->neut_species_react_mom_tm + stat->species_rad_mom_tm + stat->species_gyroavg_tm +
    stat->species_collisionless_tm + stat->species_coll_tm + stat->species_damp_tm +
    stat->species_fdot_mult_tm + stat->species_diffusion_tm + stat->species_rad_tm +
    stat->species_react_tm + stat->species_bflux_calc_tm + stat->species_bflux_moms_tm +
    stat->species_omega_cfl_tm + stat->species_src_tm + stat->species_source_bgk_tm +
    stat->neut_species_collisionless_tm + stat->neut_species_coll_tm + stat->neut_species_react_tm +
    stat->neut_species_omega_cfl_tm + stat->neut_species_src_tm + stat->dfdt_dt_reduce_tm +
    stat->fwd_euler_step_f_tm;
  stat->field_sum_tm = stat->field_phi_rhs_tm + stat->field_phi_solve_tm + stat->field_apar_rhs_tm +
                       stat->field_apar_solve_tm;
  stat->bc_sum_tm = stat->species_bc_tm + stat->neut_species_bc_tm;
  stat->time_rate_diags_sum_tm = stat->fdot_tm + stat->phidot_tm;
  stat->pos_shift_sum_tm =
    stat->species_pos_shift_tm + stat->neut_species_pos_shift_tm + stat->pos_shift_quasineut_tm;
  stat->time_stepper_sum_tm = stat->fwd_euler_tm + stat->field_tm + stat->bc_tm +
                              stat->time_rate_diags_tm + stat->pos_shift_tm +
                              stat->time_stepper_arithmetic_tm;
  stat->io_sum_tm = stat->species_io_tm + stat->species_diag_calc_tm + stat->species_diag_io_tm +
                    stat->neut_species_io_tm + stat->neut_species_diag_calc_tm +
                    stat->neut_species_diag_io_tm + stat->field_io_tm + stat->field_diag_calc_tm +
                    stat->field_diag_io_tm + stat->app_io_tm;

  return *stat;
}

static inline double
ratio_to_percent(double num, double den, double alt)
{
  return den > 1e-12 ? 100. * num / den : alt;
}

void
gkyl_gyrokinetic_app_print_timings(gkyl_gyrokinetic_app *app, FILE *iostream)
{
  struct gkyl_gyrokinetic_stat *stat = &app->stat;

  double bflux_tm = stat->species_bflux_calc_tm + stat->species_bflux_moms_tm;

  gkyl_gyrokinetic_app_cout(app, iostream, "Timing:\n");
  gkyl_gyrokinetic_app_cout(
    app, iostream, "  - Time loop:                         %.4e sec.\n", stat->time_loop_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Forward Euler:                   %.4e sec. / %4.2f %%.\n",
    stat->fwd_euler_tm, ratio_to_percent(stat->fwd_euler_tm, stat->time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Collision moments (charged):   %.4e sec. / %4.2f %%.\n",
    stat->species_coll_mom_tm, ratio_to_percent(stat->species_coll_mom_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Reaction moments (charged):    %.4e sec. / %4.2f %%.\n",
    stat->species_react_mom_tm,
    ratio_to_percent(stat->species_react_mom_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Collision moments (neutral):   %.4e sec. / %4.2f %%.\n",
    stat->neut_species_coll_mom_tm,
    ratio_to_percent(stat->neut_species_coll_mom_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Reaction moments (neutral):    %.4e sec. / %4.2f %%.\n",
    stat->neut_species_react_mom_tm,
    ratio_to_percent(stat->neut_species_react_mom_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Radiation moments:             %.4e sec. / %4.2f %%.\n",
    stat->species_rad_mom_tm, ratio_to_percent(stat->species_rad_mom_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Species gyroaverage:           %.4e sec. / %4.2f %%.\n",
    stat->species_gyroavg_tm, ratio_to_percent(stat->species_gyroavg_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Species LTE:                   %.4e sec. / %4.2f %%.\n",
    stat->species_lte_tm, ratio_to_percent(stat->species_lte_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Collisionless terms (charged): %.4e sec. / %4.2f %%.\n",
    stat->species_collisionless_tm,
    ratio_to_percent(stat->species_collisionless_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Collision terms (charged):     %.4e sec. / %4.2f %%.\n",
    stat->species_coll_tm, ratio_to_percent(stat->species_coll_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Damping (charged):             %.4e sec. / %4.2f %%.\n",
    stat->species_damp_tm, ratio_to_percent(stat->species_damp_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ df/dt multiplier (charged):    %.4e sec. / %4.2f %%.\n",
    stat->species_fdot_mult_tm,
    ratio_to_percent(stat->species_fdot_mult_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Diffusion (charged):           %.4e sec. / %4.2f %%.\n",
    stat->species_diffusion_tm,
    ratio_to_percent(stat->species_diffusion_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Radiation terms:               %.4e sec. / %4.2f %%.\n",
    stat->species_rad_tm, ratio_to_percent(stat->species_rad_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Reaction terms (charged):      %.4e sec. / %4.2f %%.\n",
    stat->species_react_tm, ratio_to_percent(stat->species_react_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Boundary fluxes (charged):     %.4e sec. / %4.2f %%.\n", bflux_tm,
    ratio_to_percent(bflux_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ omega_cfl (charged):           %.4e sec. / %4.2f %%.\n",
    stat->species_omega_cfl_tm,
    ratio_to_percent(stat->species_omega_cfl_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Sources (charged):             %.4e sec. / %4.2f %%.\n",
    stat->species_src_tm, ratio_to_percent(stat->species_src_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ BGK Sources (charged):             %.4e sec. / %4.2f %%.\n",
    stat->species_source_bgk_tm,
    ratio_to_percent(stat->species_source_bgk_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Collisionless terms (neutral): %.4e sec. / %4.2f %%.\n",
    stat->neut_species_collisionless_tm,
    ratio_to_percent(stat->neut_species_collisionless_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Species LTE (neutral):         %.4e sec. / %4.2f %%.\n",
    stat->neut_species_lte_tm, ratio_to_percent(stat->neut_species_lte_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Boundary fluxes (neutral):     %.4e sec. / %4.2f %%.\n",
    stat->neut_species_bflux_calc_tm + stat->neut_species_bflux_moms_tm,
    ratio_to_percent(
      stat->neut_species_bflux_calc_tm + stat->neut_species_bflux_moms_tm, stat->fwd_euler_tm, 0.0
    )
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Collision terms (neutral):     %.4e sec. / %4.2f %%.\n",
    stat->neut_species_coll_tm,
    ratio_to_percent(stat->neut_species_coll_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Reaction terms (neutral):      %.4e sec. / %4.2f %%.\n",
    stat->neut_species_react_tm,
    ratio_to_percent(stat->neut_species_react_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ omega_cfl (neutral):           %.4e sec. / %4.2f %%.\n",
    stat->neut_species_omega_cfl_tm,
    ratio_to_percent(stat->neut_species_omega_cfl_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Sources (neutral):             %.4e sec. / %4.2f %%.\n",
    stat->neut_species_src_tm, ratio_to_percent(stat->neut_species_src_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Time step reduction:           %.4e sec. / %4.2f %%.\n",
    stat->dfdt_dt_reduce_tm, ratio_to_percent(stat->dfdt_dt_reduce_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Step f:                        %.4e sec. / %4.2f %%.\n",
    stat->fwd_euler_step_f_tm, ratio_to_percent(stat->fwd_euler_step_f_tm, stat->fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Accounted for:                 %4.2f %%.\n",
    ratio_to_percent(stat->fwd_euler_sum_tm, stat->fwd_euler_tm, 100.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Field solves:                    %.4e sec. / %4.2f %%.\n", stat->field_tm,
    ratio_to_percent(stat->field_tm, stat->time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Phi eqn RHS:                   %.4e sec. / %4.2f %%.\n",
    stat->field_phi_rhs_tm, ratio_to_percent(stat->field_phi_rhs_tm, stat->field_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Phi eqn solve:                 %.4e sec. / %4.2f %%.\n",
    stat->field_phi_solve_tm, ratio_to_percent(stat->field_phi_solve_tm, stat->field_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Apar eqn RHS:                  %.4e sec. / %4.2f %%.\n",
    stat->field_apar_rhs_tm, ratio_to_percent(stat->field_apar_rhs_tm, stat->field_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Apar eqn solve:                %.4e sec. / %4.2f %%.\n",
    stat->field_apar_solve_tm, ratio_to_percent(stat->field_apar_solve_tm, stat->field_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Accounted for:                 %4.2f %%.\n",
    ratio_to_percent(stat->field_sum_tm, stat->field_tm, 100.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Boundary conditions::            %.4e sec. / %4.2f %%.\n", stat->bc_tm,
    ratio_to_percent(stat->bc_tm, stat->time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Species (charged):             %.4e sec. / %4.2f %%.\n",
    stat->species_bc_tm, ratio_to_percent(stat->species_bc_tm, stat->bc_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Species (neutral):             %.4e sec. / %4.2f %%.\n",
    stat->neut_species_bc_tm, ratio_to_percent(stat->neut_species_bc_tm, stat->bc_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Accounted for:                 %4.2f %%.\n",
    ratio_to_percent(stat->bc_sum_tm, stat->bc_tm, 100.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Time rate diagnostics:           %.4e sec. / %4.2f %%.\n",
    stat->time_rate_diags_tm, ratio_to_percent(stat->time_rate_diags_tm, stat->time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Charged species:               %.4e sec. / %4.2f %%.\n", stat->fdot_tm,
    ratio_to_percent(stat->fdot_tm, stat->time_rate_diags_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Phi:                           %.4e sec. / %4.2f %%.\n",
    stat->phidot_tm, ratio_to_percent(stat->phidot_tm, stat->time_rate_diags_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Accounted for:                 %4.2f %%.\n",
    ratio_to_percent(stat->time_rate_diags_sum_tm, stat->time_rate_diags_tm, 100.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Positivity:                      %.4e sec. / %4.2f %%.\n",
    stat->pos_shift_tm, ratio_to_percent(stat->pos_shift_tm, stat->time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Species (charged):             %.4e sec. / %4.2f %%.\n",
    stat->species_pos_shift_tm,
    ratio_to_percent(stat->species_pos_shift_tm, stat->pos_shift_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Species (neutral):             %.4e sec. / %4.2f %%.\n",
    stat->neut_species_pos_shift_tm,
    ratio_to_percent(stat->neut_species_pos_shift_tm, stat->pos_shift_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Quasineutrality:               %.4e sec. / %4.2f %%.\n",
    stat->pos_shift_quasineut_tm,
    ratio_to_percent(stat->pos_shift_quasineut_tm, stat->pos_shift_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "      ^ Accounted for:                 %4.2f %%.\n",
    ratio_to_percent(stat->pos_shift_sum_tm, stat->pos_shift_tm, 100.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Time stepper arithmetic:         %.4e sec. / %4.2f %%.\n",
    stat->time_stepper_arithmetic_tm,
    ratio_to_percent(stat->time_stepper_arithmetic_tm, stat->time_loop_tm, 0.0)
  );

  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Accounted for:                   %4.2f %%.\n",
    ratio_to_percent(stat->time_stepper_sum_tm, stat->time_loop_tm, 100.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "  - I/O:                               %.4e sec.\n", stat->io_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * f write (charged):               %.4e sec. / %4.2f %%.\n",
    stat->species_io_tm, ratio_to_percent(stat->species_io_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Species diag calc (charged):     %.4e sec. / %4.2f %%.\n",
    stat->species_diag_calc_tm, ratio_to_percent(stat->species_diag_calc_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Species diag write (charged):    %.4e sec. / %4.2f %%.\n",
    stat->species_diag_io_tm, ratio_to_percent(stat->species_diag_io_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * f write (neutral):               %.4e sec. / %4.2f %%.\n",
    stat->neut_species_io_tm, ratio_to_percent(stat->neut_species_io_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Species diag calc (neutral):     %.4e sec. / %4.2f %%.\n",
    stat->neut_species_diag_calc_tm,
    ratio_to_percent(stat->neut_species_diag_calc_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Species diag write (neutral):    %.4e sec. / %4.2f %%.\n",
    stat->neut_species_diag_io_tm, ratio_to_percent(stat->neut_species_diag_io_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Field write:                     %.4e sec. / %4.2f %%.\n",
    stat->field_io_tm, ratio_to_percent(stat->field_io_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Field diag calc:                 %.4e sec. / %4.2f %%.\n",
    stat->field_diag_calc_tm, ratio_to_percent(stat->field_diag_calc_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Field diag write:                %.4e sec. / %4.2f %%.\n",
    stat->field_diag_io_tm, ratio_to_percent(stat->field_diag_io_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Common write:                    %.4e sec. / %4.2f %%.\n",
    stat->app_io_tm, ratio_to_percent(stat->app_io_tm, stat->io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, iostream, "    * Accounted for:                   %4.2f %%.\n",
    ratio_to_percent(stat->io_sum_tm, stat->io_tm, 100.0)
  );
}

static void
range_stat_write(gkyl_gyrokinetic_app *app, const char *nm, const struct gkyl_range *r, FILE *fp)
{
  gkyl_gyrokinetic_app_cout(app, fp, " %s_cells : [ ", nm);
  for (int i = 0; i < r->ndim; ++i) {
    gkyl_gyrokinetic_app_cout(app, fp, " %d, ", gkyl_range_shape(r, i));
  }
  gkyl_gyrokinetic_app_cout(app, fp, " ],\n");
}

// ensure stats across processors are made consistent
static void
comm_reduce_app_stat(
  const gkyl_gyrokinetic_app *app, const struct gkyl_gyrokinetic_stat *local,
  struct gkyl_gyrokinetic_stat *global
)
{
  int comm_sz;
  gkyl_comm_get_size(app->comm, &comm_sz);
  if (comm_sz == 1) {
    memcpy(global, local, sizeof(struct gkyl_gyrokinetic_stat));
    return;
  }

  global->use_gpu = local->use_gpu;

  enum { NUP, NFEULER, NSTAGE_2_FAIL, NSTAGE_3_FAIL, L_END };
  int64_t l_red[] = {
    [NUP] = local->nup,
    [NFEULER] = local->nfeuler,
    [NSTAGE_2_FAIL] = local->nstage_2_fail,
    [NSTAGE_3_FAIL] = local->nstage_3_fail,
  };

  int64_t l_red_global[L_END];
  gkyl_comm_allreduce_host(app->comm, GKYL_INT_64, GKYL_MAX, L_END, l_red, l_red_global);

  global->nup = l_red_global[NUP];
  global->nfeuler = l_red_global[NFEULER];
  global->nstage_2_fail = l_red_global[NSTAGE_2_FAIL];
  global->nstage_3_fail = l_red_global[NSTAGE_3_FAIL];

  int64_t l_red_n_iter_corr[app->num_species];
  int64_t l_red_num_corr[app->num_species];
  for (int s = 0; s < app->num_species; ++s) {
    l_red_n_iter_corr[s] = local->n_iter_corr[s];
    l_red_num_corr[s] = local->num_corr[s];
  }

  int64_t l_red_global_n_iter_corr[app->num_species];
  int64_t l_red_global_num_corr[app->num_species];
  gkyl_comm_allreduce_host(
    app->comm, GKYL_INT_64, GKYL_MAX, app->num_species, l_red_n_iter_corr, l_red_global_n_iter_corr
  );
  gkyl_comm_allreduce_host(
    app->comm, GKYL_INT_64, GKYL_MAX, app->num_species, l_red_num_corr, l_red_global_num_corr
  );

  for (int s = 0; s < app->num_species; ++s) {
    global->n_iter_corr[s] = l_red_global_n_iter_corr[s];
    global->num_corr[s] = l_red_global_num_corr[s];
  }

  if (app->num_neut_species > 0) {
    int64_t l_red_neut_n_iter_corr[app->num_neut_species];
    int64_t l_red_neut_num_corr[app->num_neut_species];
    for (int s = 0; s < app->num_neut_species; ++s) {
      l_red_neut_n_iter_corr[s] = local->neut_n_iter_corr[s];
      l_red_neut_num_corr[s] = local->neut_num_corr[s];
    }

    int64_t l_red_global_neut_n_iter_corr[app->num_neut_species];
    int64_t l_red_global_neut_num_corr[app->num_neut_species];
    gkyl_comm_allreduce_host(
      app->comm, GKYL_INT_64, GKYL_MAX, app->num_neut_species, l_red_neut_n_iter_corr,
      l_red_global_neut_n_iter_corr
    );
    gkyl_comm_allreduce_host(
      app->comm, GKYL_INT_64, GKYL_MAX, app->num_neut_species, l_red_neut_num_corr,
      l_red_global_neut_num_corr
    );

    for (int s = 0; s < app->num_neut_species; ++s) {
      global->neut_n_iter_corr[s] = l_red_global_neut_n_iter_corr[s];
      global->neut_num_corr[s] = l_red_global_neut_num_corr[s];
    }
  }

  enum {
    INIT_SPECIES_TM,
    INIT_NEUT_SPECIES_TM,
    TIME_LOOP_TM,
    FWD_EULER_TM,
    FWD_EULER_STEP_F_TM,
    DFDT_DT_REDUCE_TM,
    SPECIES_COLLISIONLESS_TM,
    SPECIES_LTE_TM,
    SPECIES_GYROAVG_TM,
    SPECIES_BFLUX_CALC_TM,
    SPECIES_BFLUX_MOMS_TM,
    SPECIES_DAMP_TM,
    SPECIES_FDOT_MULT_TM,
    SPECIES_DIFFUSION_TM,
    SPECIES_COLL_MOM_TM,
    SPECIES_COLL_TM,
    SPECIES_RAD_MOM_TM,
    SPECIES_RAD_TM,
    SPECIES_REACT_MOM_TM,
    SPECIES_REACT_TM,
    SPECIES_SRC_TM,
    SPECIES_SOURCE_BGK_TM,
    SPECIES_OMEGA_CFL_TM,
    NEUT_SPECIES_COLLISIONLESS_TM,
    NEUT_SPECIES_LTE_TM,
    NEUT_SPECIES_BFLUX_CALC_TM,
    NEUT_SPECIES_BFLUX_MOMS_TM,
    NEUT_SPECIES_COLL_MOM_TM,
    NEUT_SPECIES_COLL_TM,
    NEUT_SPECIES_REACT_MOM_TM,
    NEUT_SPECIES_REACT_TM,
    NEUT_SPECIES_SRC_TM,
    NEUT_SPECIES_OMEGA_CFL_TM,
    FDOT_TM,
    PHIDOT_TM,
    FIELD_TM,
    FIELD_PHI_RHS_TM,
    FIELD_PHI_SOLVE_TM,
    BC_TM,
    SPECIES_BC_TM,
    NEUT_SPECIES_BC_TM,
    TIME_STEPPER_ARITHMETIC_TM,
    SPECIES_POS_SHIFT_TM,
    NEUT_SPECIES_POS_SHIFT_TM,
    POS_SHIFT_QUASINEUT_TM,
    SPECIES_IO_TM,
    SPECIES_DIAG_CALC_TM,
    SPECIES_DIAG_IO_TM,
    NEUT_SPECIES_IO_TM,
    NEUT_SPECIES_DIAG_CALC_TM,
    NEUT_SPECIES_DIAG_IO_TM,
    FIELD_IO_TM,
    FIELD_DIAG_CALC_TM,
    FIELD_DIAG_IO_TM,
    APP_IO_TM,
    IO_TM,
    D_END
  };

  double d_red[D_END] = {
    [INIT_SPECIES_TM] = local->init_species_tm,
    [INIT_NEUT_SPECIES_TM] = local->init_neut_species_tm,
    [TIME_LOOP_TM] = local->time_loop_tm,
    [FWD_EULER_STEP_F_TM] = local->fwd_euler_step_f_tm,
    [DFDT_DT_REDUCE_TM] = local->dfdt_dt_reduce_tm,
    [SPECIES_COLLISIONLESS_TM] = local->species_collisionless_tm,
    [SPECIES_LTE_TM] = local->species_lte_tm,
    [SPECIES_GYROAVG_TM] = local->species_gyroavg_tm,
    [SPECIES_BFLUX_CALC_TM] = local->species_bflux_calc_tm,
    [SPECIES_BFLUX_MOMS_TM] = local->species_bflux_moms_tm,
    [SPECIES_DAMP_TM] = local->species_damp_tm,
    [SPECIES_FDOT_MULT_TM] = local->species_fdot_mult_tm,
    [SPECIES_DIFFUSION_TM] = local->species_diffusion_tm,
    [SPECIES_COLL_MOM_TM] = local->species_coll_mom_tm,
    [SPECIES_COLL_TM] = local->species_coll_tm,
    [SPECIES_RAD_MOM_TM] = local->species_rad_mom_tm,
    [SPECIES_RAD_TM] = local->species_rad_tm,
    [SPECIES_REACT_MOM_TM] = local->species_react_mom_tm,
    [SPECIES_REACT_TM] = local->species_react_tm,
    [SPECIES_SRC_TM] = local->species_src_tm,
    [SPECIES_SOURCE_BGK_TM] = local->species_source_bgk_tm,
    [SPECIES_OMEGA_CFL_TM] = local->species_omega_cfl_tm,
    [NEUT_SPECIES_COLLISIONLESS_TM] = local->neut_species_collisionless_tm,
    [NEUT_SPECIES_LTE_TM] = local->neut_species_lte_tm,
    [NEUT_SPECIES_BFLUX_CALC_TM] = local->neut_species_bflux_calc_tm,
    [NEUT_SPECIES_BFLUX_MOMS_TM] = local->neut_species_bflux_moms_tm,
    [NEUT_SPECIES_COLL_MOM_TM] = local->neut_species_coll_mom_tm,
    [NEUT_SPECIES_COLL_TM] = local->neut_species_coll_tm,
    [NEUT_SPECIES_REACT_MOM_TM] = local->neut_species_react_mom_tm,
    [NEUT_SPECIES_REACT_TM] = local->neut_species_react_tm,
    [NEUT_SPECIES_SRC_TM] = local->neut_species_src_tm,
    [NEUT_SPECIES_OMEGA_CFL_TM] = local->neut_species_omega_cfl_tm,
    [FDOT_TM] = local->fdot_tm,
    [PHIDOT_TM] = local->phidot_tm,
    [FIELD_TM] = local->field_tm,
    [FIELD_PHI_RHS_TM] = local->field_phi_rhs_tm,
    [FIELD_PHI_SOLVE_TM] = local->field_phi_solve_tm,
    [BC_TM] = local->bc_tm,
    [SPECIES_BC_TM] = local->species_bc_tm,
    [NEUT_SPECIES_BC_TM] = local->neut_species_bc_tm,
    [TIME_STEPPER_ARITHMETIC_TM] = local->time_stepper_arithmetic_tm,
    [SPECIES_POS_SHIFT_TM] = local->species_pos_shift_tm,
    [NEUT_SPECIES_POS_SHIFT_TM] = local->neut_species_pos_shift_tm,
    [POS_SHIFT_QUASINEUT_TM] = local->pos_shift_quasineut_tm,
    [SPECIES_IO_TM] = local->species_io_tm,
    [SPECIES_DIAG_CALC_TM] = local->species_diag_calc_tm,
    [SPECIES_DIAG_IO_TM] = local->species_diag_io_tm,
    [NEUT_SPECIES_IO_TM] = local->neut_species_io_tm,
    [NEUT_SPECIES_DIAG_CALC_TM] = local->neut_species_diag_calc_tm,
    [NEUT_SPECIES_DIAG_IO_TM] = local->neut_species_diag_io_tm,
    [FIELD_IO_TM] = local->field_io_tm,
    [FIELD_DIAG_CALC_TM] = local->field_diag_calc_tm,
    [FIELD_DIAG_IO_TM] = local->field_diag_io_tm,
    [APP_IO_TM] = local->app_io_tm,
    [IO_TM] = local->io_tm,
  };

  double d_red_global[D_END];
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MAX, D_END, d_red, d_red_global);

  global->init_species_tm = d_red_global[INIT_SPECIES_TM];
  global->init_neut_species_tm = d_red_global[INIT_NEUT_SPECIES_TM];

  global->time_loop_tm = d_red_global[TIME_LOOP_TM];
  global->fwd_euler_step_f_tm = d_red_global[FWD_EULER_STEP_F_TM];
  global->dfdt_dt_reduce_tm = d_red_global[DFDT_DT_REDUCE_TM];

  global->species_collisionless_tm = d_red_global[SPECIES_COLLISIONLESS_TM];
  global->species_lte_tm = d_red_global[SPECIES_LTE_TM];
  global->species_gyroavg_tm = d_red_global[SPECIES_GYROAVG_TM];
  global->species_bflux_calc_tm = d_red_global[SPECIES_BFLUX_CALC_TM];
  global->species_bflux_moms_tm = d_red_global[SPECIES_BFLUX_MOMS_TM];
  global->species_damp_tm = d_red_global[SPECIES_DAMP_TM];
  global->species_fdot_mult_tm = d_red_global[SPECIES_FDOT_MULT_TM];
  global->species_diffusion_tm = d_red_global[SPECIES_DIFFUSION_TM];
  global->species_coll_mom_tm = d_red_global[SPECIES_COLL_MOM_TM];
  global->species_coll_tm = d_red_global[SPECIES_COLL_TM];
  global->species_rad_mom_tm = d_red_global[SPECIES_RAD_MOM_TM];
  global->species_rad_tm = d_red_global[SPECIES_RAD_TM];
  global->species_react_mom_tm = d_red_global[SPECIES_REACT_MOM_TM];
  global->species_react_tm = d_red_global[SPECIES_REACT_TM];
  global->species_src_tm = d_red_global[SPECIES_SRC_TM];
  global->species_source_bgk_tm = d_red_global[SPECIES_SOURCE_BGK_TM];
  global->species_omega_cfl_tm = d_red_global[SPECIES_OMEGA_CFL_TM];

  global->neut_species_collisionless_tm = d_red_global[NEUT_SPECIES_COLLISIONLESS_TM];
  global->neut_species_lte_tm = d_red_global[NEUT_SPECIES_LTE_TM];
  global->neut_species_bflux_calc_tm = d_red_global[NEUT_SPECIES_BFLUX_CALC_TM];
  global->neut_species_bflux_moms_tm = d_red_global[NEUT_SPECIES_BFLUX_MOMS_TM];
  global->neut_species_coll_mom_tm = d_red_global[NEUT_SPECIES_COLL_MOM_TM];
  global->neut_species_coll_tm = d_red_global[NEUT_SPECIES_COLL_TM];
  global->neut_species_react_mom_tm = d_red_global[NEUT_SPECIES_REACT_MOM_TM];
  global->neut_species_react_tm = d_red_global[NEUT_SPECIES_REACT_TM];
  global->neut_species_src_tm = d_red_global[NEUT_SPECIES_SRC_TM];
  global->neut_species_omega_cfl_tm = d_red_global[NEUT_SPECIES_OMEGA_CFL_TM];

  global->fdot_tm = d_red_global[FDOT_TM];
  global->phidot_tm = d_red_global[PHIDOT_TM];
  global->field_tm = d_red_global[FIELD_TM];
  global->field_phi_rhs_tm = d_red_global[FIELD_PHI_RHS_TM];
  global->field_phi_solve_tm = d_red_global[FIELD_PHI_SOLVE_TM];

  global->bc_tm = d_red_global[BC_TM];
  global->species_bc_tm = d_red_global[SPECIES_BC_TM];
  global->neut_species_bc_tm = d_red_global[NEUT_SPECIES_BC_TM];

  global->fdot_tm = d_red_global[FDOT_TM];
  global->phidot_tm = d_red_global[PHIDOT_TM];

  global->species_pos_shift_tm = d_red_global[SPECIES_POS_SHIFT_TM];
  global->neut_species_pos_shift_tm = d_red_global[NEUT_SPECIES_POS_SHIFT_TM];
  global->pos_shift_quasineut_tm = d_red_global[POS_SHIFT_QUASINEUT_TM];

  global->time_stepper_arithmetic_tm = d_red_global[TIME_STEPPER_ARITHMETIC_TM];

  global->species_io_tm = d_red_global[SPECIES_IO_TM];
  global->species_diag_calc_tm = d_red_global[SPECIES_DIAG_CALC_TM];
  global->species_diag_io_tm = d_red_global[SPECIES_DIAG_IO_TM];

  global->neut_species_io_tm = d_red_global[NEUT_SPECIES_IO_TM];
  global->neut_species_diag_calc_tm = d_red_global[NEUT_SPECIES_DIAG_CALC_TM];
  global->neut_species_diag_io_tm = d_red_global[NEUT_SPECIES_DIAG_IO_TM];

  global->field_io_tm = d_red_global[FIELD_IO_TM];
  global->field_diag_calc_tm = d_red_global[FIELD_DIAG_CALC_TM];
  global->field_diag_io_tm = d_red_global[FIELD_DIAG_IO_TM];

  global->app_io_tm = d_red_global[APP_IO_TM];
  global->io_tm = d_red_global[IO_TM];

  // misc data needing reduction

  gkyl_comm_allreduce_host(
    app->comm, GKYL_DOUBLE, GKYL_MAX, 2, local->stage_2_dt_diff, global->stage_2_dt_diff
  );
  gkyl_comm_allreduce_host(
    app->comm, GKYL_DOUBLE, GKYL_MAX, 2, local->stage_3_dt_diff, global->stage_3_dt_diff
  );
}

void
gkyl_gyrokinetic_app_stat_write(gkyl_gyrokinetic_app *app)
{
  const char *fmt = "%s%s";
  int sz = gkyl_calc_strlen(fmt, app->io_prefix, "stat.json");
  char fileNm[sz + 1]; // ensures no buffer overflow
  snprintf(fileNm, sizeof fileNm, fmt, app->io_prefix, "stat.json");

  int num_ranks;
  gkyl_comm_get_size(app->comm, &num_ranks);

  char buff[70];
  time_t t = time(NULL);
  struct tm curr_tm = *localtime(&t);

  for (int i = 0; i < app->num_species; ++i) {
    struct gk_species *gk_s = &app->species[i];
    gk_species_n_iter_corr(app, gk_s, i);
  }

  for (int i = 0; i < app->num_neut_species; ++i) {
    struct gk_neut_species *gkns = &app->neut_species[i];
    gk_neut_species_n_iter_corr(app, gkns, i);
  }

  struct gkyl_gyrokinetic_stat stat = {};
  comm_reduce_app_stat(app, &app->stat, &stat);

  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  // append to existing file so we have a history of different runs
  FILE *fp = 0;
  if (rank == 0) {
    fp = fopen(fileNm, "a");
  }

  gkyl_gyrokinetic_app_cout(app, fp, "{\n");

  if (strftime(buff, sizeof buff, "%c", &curr_tm)) {
    gkyl_gyrokinetic_app_cout(app, fp, " date : %s,\n", buff);
  }

  gkyl_gyrokinetic_app_cout(app, fp, " use_gpu : %d,\n", stat.use_gpu);
  gkyl_gyrokinetic_app_cout(app, fp, " num_ranks : %d,\n", num_ranks);

  for (int s = 0; s < app->num_species; ++s) {
    range_stat_write(app, app->species[s].info.name, &app->species[s].global, fp);
  }

  gkyl_gyrokinetic_app_cout(app, fp, " nup : %ld,\n", stat.nup);
  gkyl_gyrokinetic_app_cout(app, fp, " nfeuler : %ld,\n", stat.nfeuler);
  gkyl_gyrokinetic_app_cout(app, fp, " nstage_2_fail : %ld,\n", stat.nstage_2_fail);
  gkyl_gyrokinetic_app_cout(app, fp, " nstage_3_fail : %ld,\n", stat.nstage_3_fail);

  gkyl_gyrokinetic_app_cout(
    app, fp, " stage_2_dt_diff : [ %lg, %lg ],\n", stat.stage_2_dt_diff[0], stat.stage_2_dt_diff[1]
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " stage_3_dt_diff : [ %lg, %lg ],\n", stat.stage_3_dt_diff[0], stat.stage_3_dt_diff[1]
  );

  gkyl_gyrokinetic_app_cout(app, fp, " init_species_tm : %lg,\n", stat.init_species_tm);
  gkyl_gyrokinetic_app_cout(app, fp, " init_neut_species_tm : %lg,\n", stat.init_neut_species_tm);

  for (int s = 0; s < app->num_species; ++s) {
    gkyl_gyrokinetic_app_cout(app, fp, " n_iter_corr[%d] : %ld,\n", s, stat.n_iter_corr[s]);
    gkyl_gyrokinetic_app_cout(app, fp, " num_corr[%d] : %ld,\n", s, stat.num_corr[s]);
  }
  for (int s = 0; s < app->num_neut_species; ++s) {
    gkyl_gyrokinetic_app_cout(
      app, fp, " neut_n_iter_corr[%d] : %ld,\n", s, stat.neut_n_iter_corr[s]
    );
    gkyl_gyrokinetic_app_cout(app, fp, " neut_num_corr[%d] : %ld,\n", s, stat.neut_num_corr[s]);
  }

  double bflux_tm = stat.species_bflux_calc_tm + stat.species_bflux_moms_tm;

  // Timers for the time-stepping loop
  gkyl_gyrokinetic_app_cout(app, fp, " time_loop_tm : %.4e,\n", stat.time_loop_tm);
  gkyl_gyrokinetic_app_cout(app, fp, " fwd_euler_tm : %.4e,\n", stat.fwd_euler_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " fwd_euler_pct : %.2f,\n", ratio_to_percent(stat.fwd_euler_tm, stat.time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_coll_mom_tm : %.4e,\n", stat.species_coll_mom_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_coll_mom_pct : %.2f,\n",
    ratio_to_percent(stat.species_coll_mom_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_react_mom_tm : %.4e,\n", stat.species_react_mom_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_react_mom_pct : %.2f,\n",
    ratio_to_percent(stat.species_react_mom_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_coll_mom_tm : %.4e,\n", stat.neut_species_coll_mom_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_coll_mom_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_coll_mom_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_react_mom_tm : %.4e,\n", stat.neut_species_react_mom_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_react_mom_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_react_mom_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_rad_mom_tm : %.4e,\n", stat.species_rad_mom_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_rad_mom_pct : %.2f,\n",
    ratio_to_percent(stat.species_rad_mom_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_gyroavg_tm : %.4e,\n", stat.species_gyroavg_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_gyroavg_pct : %.2f,\n",
    ratio_to_percent(stat.species_gyroavg_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_lte_tm : %.4e,\n", stat.species_lte_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_lte_pct : %.2f,\n",
    ratio_to_percent(stat.species_lte_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_collisionless_tm : %.4e,\n", stat.species_collisionless_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_collisionless_pct : %.2f,\n",
    ratio_to_percent(stat.species_collisionless_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_coll_tm : %.4e,\n", stat.species_coll_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_coll_pct : %.2f,\n",
    ratio_to_percent(stat.species_coll_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_diffusion_tm : %.4e,\n", stat.species_diffusion_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_diffusion_pct : %.2f,\n",
    ratio_to_percent(stat.species_diffusion_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_rad_tm : %.4e,\n", stat.species_rad_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_rad_pct : %.2f,\n",
    ratio_to_percent(stat.species_rad_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_react_tm : %.4e,\n", stat.species_react_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_react_pct : %.2f,\n",
    ratio_to_percent(stat.species_react_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_damp_tm : %.4e,\n", stat.species_damp_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_damp_pct : %.2f,\n",
    ratio_to_percent(stat.species_damp_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_fdot_mult_tm : %.4e,\n", stat.species_fdot_mult_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_fdot_mult_pct : %.2f,\n",
    ratio_to_percent(stat.species_fdot_mult_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_bflux_calc_tm : %.4e,\n", stat.species_bflux_calc_tm);
  gkyl_gyrokinetic_app_cout(app, fp, " species_bflux_moms_tm : %.4e,\n", stat.species_bflux_moms_tm);
  gkyl_gyrokinetic_app_cout(app, fp, " species_bflux_tm : %.4e,\n", bflux_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_bflux_pct : %.2f,\n", ratio_to_percent(bflux_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_omega_cfl_tm : %.4e,\n", stat.species_omega_cfl_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_omega_cfl_pct : %.2f,\n",
    ratio_to_percent(stat.species_omega_cfl_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_src_tm : %.4e,\n", stat.species_src_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_src_pct : %.2f,\n",
    ratio_to_percent(stat.species_src_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_source_bgk_tm : %.4e,\n", stat.species_source_bgk_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_source_bgk_pct : %.2f,\n",
    ratio_to_percent(stat.species_source_bgk_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_collisionless_tm : %.4e,\n", stat.neut_species_collisionless_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_collisionless_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_collisionless_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " neut_species_lte_tm : %.4e,\n", stat.neut_species_lte_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_lte_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_lte_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_bflux_calc_tm : %.4e,\n", stat.neut_species_bflux_calc_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_bflux_moms_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_bflux_calc_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_bflux_moms_tm : %.4e,\n", stat.neut_species_bflux_moms_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_bflux_moms_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_bflux_moms_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " neut_species_coll_tm : %.4e,\n", stat.neut_species_coll_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_coll_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_coll_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " neut_species_react_tm : %.4e,\n", stat.neut_species_react_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_react_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_react_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_omega_cfl_tm : %.4e,\n", stat.neut_species_omega_cfl_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_omega_cfl_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_omega_cfl_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " neut_species_src_tm : %.4e,\n", stat.neut_species_src_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_src_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_src_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " dfdt_dt_reduce_tm : %.4e,\n", stat.dfdt_dt_reduce_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " dfdt_dt_reduce_pct : %.2f,\n",
    ratio_to_percent(stat.dfdt_dt_reduce_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " fwd_euler_step_f_tm : %.4e,\n", stat.fwd_euler_step_f_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " fwd_euler_step_f_pct : %.2f,\n",
    ratio_to_percent(stat.fwd_euler_step_f_tm, stat.fwd_euler_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " fwd_euler_sum_tm : %.4e,\n", stat.fwd_euler_sum_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " fwd_euler_accounted_pct : %.2f,\n",
    ratio_to_percent(stat.fwd_euler_sum_tm, stat.fwd_euler_tm, 100.0)
  );

  // Field solve timers
  gkyl_gyrokinetic_app_cout(app, fp, " field_tm : %.4e,\n", stat.field_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " field_pct : %.2f,\n", ratio_to_percent(stat.field_tm, stat.time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " field_phi_rhs_tm : %.4e,\n", stat.field_phi_rhs_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " field_phi_rhs_pct : %.2f,\n",
    ratio_to_percent(stat.field_phi_rhs_tm, stat.field_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " field_phi_solve_tm : %.4e,\n", stat.field_phi_solve_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " field_phi_solve_pct : %.2f,\n",
    ratio_to_percent(stat.field_phi_solve_tm, stat.field_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " field_sum_tm : %.4e,\n", stat.field_sum_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " field_accounted_pct : %.2f,\n",
    ratio_to_percent(stat.field_sum_tm, stat.field_tm, 100.0)
  );

  // Boundary condition timers
  gkyl_gyrokinetic_app_cout(app, fp, " bc_tm : %.4e,\n", stat.bc_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " bc_pct : %.2f,\n", ratio_to_percent(stat.bc_tm, stat.time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_bc_tm : %.4e,\n", stat.species_bc_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_bc_pct : %.2f,\n", ratio_to_percent(stat.species_bc_tm, stat.bc_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " neut_species_bc_tm : %.4e,\n", stat.neut_species_bc_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_bc_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_bc_tm, stat.bc_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " bc_sum_tm : %.4e,\n", stat.bc_sum_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " bc_accounted_pct : %.2f,\n", ratio_to_percent(stat.bc_sum_tm, stat.bc_tm, 100.0)
  );

  // Time rate diagnostic timers
  gkyl_gyrokinetic_app_cout(app, fp, " time_rate_diags_tm : %.4e,\n", stat.time_rate_diags_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " time_rate_diags_pct : %.2f,\n",
    ratio_to_percent(stat.time_rate_diags_tm, stat.time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " fdot_tm : %.4e,\n", stat.fdot_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " fdot_pct : %.2f,\n", ratio_to_percent(stat.fdot_tm, stat.time_rate_diags_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " phidot_tm : %.4e,\n", stat.phidot_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " phidot_pct : %.2f,\n", ratio_to_percent(stat.phidot_tm, stat.time_rate_diags_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " time_rate_diags_sum_tm : %.4e,\n", stat.time_rate_diags_sum_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " time_rate_diags_accounted_pct : %.2f,\n",
    ratio_to_percent(stat.time_rate_diags_sum_tm, stat.time_rate_diags_tm, 100.0)
  );

  // Position shift timers
  gkyl_gyrokinetic_app_cout(app, fp, " pos_shift_tm : %.4e,\n", stat.pos_shift_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " pos_shift_pct : %.2f,\n", ratio_to_percent(stat.pos_shift_tm, stat.time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_pos_shift_tm : %.4e,\n", stat.species_pos_shift_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_pos_shift_pct : %.2f,\n",
    ratio_to_percent(stat.species_pos_shift_tm, stat.pos_shift_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_pos_shift_tm : %.4e,\n", stat.neut_species_pos_shift_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_pos_shift_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_pos_shift_tm, stat.pos_shift_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " pos_shift_quasineut_tm : %.4e,\n", stat.pos_shift_quasineut_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " pos_shift_quasineut_pct : %.2f,\n",
    ratio_to_percent(stat.pos_shift_quasineut_tm, stat.pos_shift_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " pos_shift_sum_tm : %.4e,\n", stat.pos_shift_sum_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " pos_shift_accounted_pct : %.2f,\n",
    ratio_to_percent(stat.pos_shift_sum_tm, stat.pos_shift_tm, 100.0)
  );

  // Time stepper arithmetic timers
  gkyl_gyrokinetic_app_cout(
    app, fp, " time_stepper_arithmetic_tm : %.4e,\n", stat.time_stepper_arithmetic_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " time_stepper_arithmetic_pct : %.2f,\n",
    ratio_to_percent(stat.time_stepper_arithmetic_tm, stat.time_loop_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " time_stepper_sum_tm : %.4e,\n", stat.time_stepper_sum_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " time_stepper_accounted_pct : %.2f,\n",
    ratio_to_percent(stat.time_stepper_sum_tm, stat.time_loop_tm, 100.0)
  );

  // I/O timers
  gkyl_gyrokinetic_app_cout(app, fp, " io_tm : %.4e,\n", stat.io_tm);
  gkyl_gyrokinetic_app_cout(app, fp, " species_io_tm : %.4e,\n", stat.species_io_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_io_pct : %.2f,\n", ratio_to_percent(stat.species_io_tm, stat.io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_diag_calc_tm : %.4e,\n", stat.species_diag_calc_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_diag_calc_pct : %.2f,\n",
    ratio_to_percent(stat.species_diag_calc_tm, stat.io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " species_diag_io_tm : %.4e,\n", stat.species_diag_io_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " species_diag_io_pct : %.2f,\n",
    ratio_to_percent(stat.species_diag_io_tm, stat.io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " neut_species_io_tm : %.4e,\n", stat.neut_species_io_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_io_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_io_tm, stat.io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_diag_calc_tm : %.4e,\n", stat.neut_species_diag_calc_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_diag_calc_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_diag_calc_tm, stat.io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_diag_io_tm : %.4e,\n", stat.neut_species_diag_io_tm
  );
  gkyl_gyrokinetic_app_cout(
    app, fp, " neut_species_diag_io_pct : %.2f,\n",
    ratio_to_percent(stat.neut_species_diag_io_tm, stat.io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " field_io_tm : %.4e,\n", stat.field_io_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " field_io_pct : %.2f,\n", ratio_to_percent(stat.field_io_tm, stat.io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " field_diag_calc_tm : %.4e,\n", stat.field_diag_calc_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " field_diag_calc_pct : %.2f,\n",
    ratio_to_percent(stat.field_diag_calc_tm, stat.io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " field_diag_io_tm : %.4e,\n", stat.field_diag_io_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " field_diag_io_pct : %.2f,\n",
    ratio_to_percent(stat.field_diag_io_tm, stat.io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " app_io_tm : %.4e,\n", stat.app_io_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " app_io_pct : %.2f,\n", ratio_to_percent(stat.app_io_tm, stat.io_tm, 0.0)
  );
  gkyl_gyrokinetic_app_cout(app, fp, " io_sum_tm : %.4e,\n", stat.io_sum_tm);
  gkyl_gyrokinetic_app_cout(
    app, fp, " io_accounted_pct : %.2f,\n", ratio_to_percent(stat.io_sum_tm, stat.io_tm, 100.0)
  );

  gkyl_gyrokinetic_app_cout(app, fp, " n_species_omega_cfl : %ld,\n", stat.n_species_omega_cfl);
  gkyl_gyrokinetic_app_cout(app, fp, " n_mom : %ld,\n", stat.n_mom);
  gkyl_gyrokinetic_app_cout(app, fp, " n_diag : %ld,\n", stat.n_diag);
  gkyl_gyrokinetic_app_cout(app, fp, " n_io : %ld,\n", stat.n_io);
  gkyl_gyrokinetic_app_cout(app, fp, " n_diag_io : %ld,\n", stat.n_diag_io);

  gkyl_gyrokinetic_app_cout(
    app, fp, " n_neut_species_omega_cfl : %ld,\n", stat.n_neut_species_omega_cfl
  );
  gkyl_gyrokinetic_app_cout(app, fp, " n_neut_mom : %ld,\n", stat.n_neut_mom);
  gkyl_gyrokinetic_app_cout(app, fp, " n_neut_diag : %ld,\n", stat.n_neut_diag);
  gkyl_gyrokinetic_app_cout(app, fp, " n_neut_io : %ld,\n", stat.n_neut_io);
  gkyl_gyrokinetic_app_cout(app, fp, " n_neut_diag_io : %ld,\n", stat.n_neut_diag_io);

  gkyl_gyrokinetic_app_cout(app, fp, " n_field_diag : %ld,\n", stat.n_field_diag);
  gkyl_gyrokinetic_app_cout(app, fp, " n_field_io : %ld,\n", stat.n_field_io);
  gkyl_gyrokinetic_app_cout(app, fp, " n_field_diag_io : %ld,\n", stat.n_field_diag_io);

  gkyl_gyrokinetic_app_cout(app, fp, "}\n");

  if (rank == 0) {
    fclose(fp);
  }
}

void
gkyl_gyrokinetic_app_save_dt(gkyl_gyrokinetic_app *app, double tm, double dt)
{
  gkyl_dynvec_append(app->dts, tm, &dt);
}

void
gkyl_gyrokinetic_app_set_dt_suggested(gkyl_gyrokinetic_app *app, double dt_suggested)
{
  app->dt_suggested_last = dt_suggested;
}

void
gkyl_gyrokinetic_app_write_dt(gkyl_gyrokinetic_app *app)
{
  struct timespec wtm = gkyl_wall_clock();
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);

  if (rank == 0) {
    // Write integrated diagnostic moments.
    const char *fmt = "%s%s.gkyl";
    int sz = gkyl_calc_strlen(fmt, app->io_prefix, "dt");
    char fileNm[sz + 1]; // ensures no buffer overflow
    snprintf(fileNm, sizeof fileNm, fmt, app->io_prefix, "dt");

    if (app->is_first_dt_write_call) {
      struct gkyl_msgpack_map_elem io_meta_phi[] = {
        {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = "Time step size."},
      };
      int io_meta_len[] = {app->io_meta_basic_len, app->gk_geom->io_meta_basic_len, 1};
      const struct gkyl_msgpack_map_elem *io_meta[] = {
        app->io_meta_basic, app->gk_geom->io_meta_basic, io_meta_phi
      };
      struct gkyl_msgpack_data *mt =
        gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

      gkyl_dynvec_write_wmeta(app->dts, fileNm, mt);
      app->is_first_dt_write_call = false;
      gkyl_msgpack_data_release(mt);
    } else {
      gkyl_dynvec_awrite(app->dts, fileNm);
    }
  }
  gkyl_dynvec_clear(app->dts);

  app->stat.app_io_tm += gkyl_time_diff_now_sec(wtm);
  app->stat.n_diag_io += 1;
}

static struct gkyl_app_restart_status
header_from_file(gkyl_gyrokinetic_app *app, const char *fname)
{
  struct gkyl_app_restart_status rstat = {.io_status = GKYL_ARRAY_RIO_FOPEN_FAILED};

  FILE *fp = 0;
  with_file(fp, fname, "r")
  {
    struct gkyl_rect_grid grid;
    struct gkyl_array_header_info hdr = {0};
    rstat.io_status = gkyl_grid_sub_array_header_read_fp(&grid, &hdr, fp);

    if (rstat.io_status != GKYL_ARRAY_RIO_SUCCESS) {
      continue; // with_file closes fp; failed headers must not be parsed.
    }

    if (GKYL_ARRAY_RIO_SUCCESS == rstat.io_status) {
      if (hdr.etype != GKYL_DOUBLE) {
        rstat.io_status = GKYL_ARRAY_RIO_DATA_MISMATCH;
      }
    }

    struct gkyl_msgpack_map_elem elem_list[] = {
      {.key = "frame", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = 0},
      {.key = "time", .elem_type = GKYL_MP_DOUBLE, .cval = 0},
    };
    int elem_list_len = sizeof(elem_list) / sizeof(elem_list[0]);
    gkyl_msgpack_to_map_elem_list(
      &(struct gkyl_msgpack_data){.meta = hdr.meta, .meta_sz = hdr.meta_size}, elem_list_len,
      elem_list
    );

    rstat.frame = gkyl_msgpack_map_elem_get_uint(elem_list_len, elem_list, "frame");
    rstat.stime = gkyl_msgpack_map_elem_get_double(elem_list_len, elem_list, "time");

    // dt_suggested is optional: older restart files written before this field
    // existed won't have it, so it must be probed for rather than assumed present.
    rstat.dt_suggested = -1.0;
    if (hdr.meta_size > 0) {
      mpack_tree_t tree;
      mpack_tree_init_data(&tree, hdr.meta, hdr.meta_size);
      mpack_tree_parse(&tree);
      mpack_node_t root = mpack_tree_root(&tree);
      if (mpack_node_type(root) == mpack_type_map &&
          mpack_node_map_contains_cstr(root, "dt_suggested")) {
        rstat.dt_suggested = mpack_node_double(mpack_node_map_cstr(root, "dt_suggested"));
      }
      mpack_tree_destroy(&tree);
    }

    gkyl_grid_sub_array_header_release(&hdr);
  }

  return rstat;
}

//
// ............. Reading functions ............... //
//
static void
gyrokinetic_app_geometry_read_and_copy(
  gkyl_gyrokinetic_app *app, struct gkyl_array *arr, struct gkyl_array *arr_host, char *path,
  char *varNm
)
{
  cstr fileNm = cstr_from_fmt("%s%s%s.gkyl", path, app->io_prefix, varNm);

  struct gkyl_app_restart_status rstat = header_from_file(app, fileNm.str);

  if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    rstat.io_status =
      gkyl_comm_array_read(app->comm, &app->grid, &app->local, arr_host, fileNm.str);
    gkyl_array_copy(arr, arr_host);
  } else {
    gkyl_gyrokinetic_app_cout(
      app, stderr, "*** Failed to read geometry file! (%s)\n",
      gkyl_array_rio_status_msg(rstat.io_status)
    );
    assert(false);
  }
  cstr_drop(&fileNm);
}

/**
 * Reload an optional nodal diagnostic using its global surface-node indices.
 *
 * @param app Geometry-only app being initialized.
 * @param io Surface-node indexing matching the current decomposition.
 * @param arr Destination nodal array, left unavailable if the file is absent.
 * @param path Directory containing geometry files.
 * @param name Diagnostic variable name.
 * @param dir Surface-normal direction.
 * @return True if a current, complete diagnostic was read.
 */
static bool
gyrokinetic_app_geometry_read_surf_nodal(
  struct gkyl_gyrokinetic_app *app, const struct gyrokinetic_surf_io *io, struct gkyl_array *arr,
  const char *path, const char *name, int dir
)
{
  cstr filename = cstr_from_fmt("%s%sgeo_surf%d_%s.gkyl", path, app->io_prefix, dir, name);
  gkyl_array_clear(arr, gkyl_get_dnan());
  bool available = gkyl_check_file_exists(filename.str);
  if (available) {
    struct gkyl_array *host = mkarr(false, arr->ncomp, arr->size);
    // Read all local nodes, including the upper face owned by the next rank.
    int status = gkyl_comm_array_read(io->comm, &io->grid, &io->local, host, filename.str);
    if (status != GKYL_ARRAY_RIO_SUCCESS) {
      gkyl_gyrokinetic_app_cout(
        app, stderr, "*** Failed to reload nodal geometry %s.\n", filename.str
      );
      gkyl_exit("Invalid surface nodal geometry file.");
    }
    gkyl_array_copy(arr, host);
    gkyl_array_release(host);
  }
  cstr_drop(&filename);
  return available;
}

static void
gyrokinetic_app_geometry_read_and_copy_surf(
  gkyl_gyrokinetic_app *app, struct gkyl_array *arr, struct gkyl_array *arr_host,
  struct gkyl_array *arr_host_doubled, char *path, char *varNm, int dir
)
{
  cstr fileNm = cstr_from_fmt("%s%sgeo_surf%d_%s.gkyl", path, app->io_prefix, dir, varNm);

  struct gkyl_app_restart_status rstat = header_from_file(app, fileNm.str);

  if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    rstat.io_status =
      gkyl_comm_array_read(app->comm, &app->grid, &app->local, arr_host_doubled, fileNm.str);
    if (rstat.io_status != GKYL_ARRAY_RIO_SUCCESS) {
      gkyl_exit("Invalid surface geometry file.");
    }
    gkyl_array_set_offset_range(arr_host, 1.0, arr_host_doubled, 0, &app->local);
    gkyl_array_copy_range_to_range(
      arr_host_doubled, arr_host_doubled, &app->local_upper_ghost[dir], &app->local_upper_skin[dir]
    );
    gkyl_array_set_offset_range(
      arr_host, 1.0, arr_host_doubled, arr_host->ncomp, &app->local_upper_ghost[dir]
    );
    gkyl_array_copy(arr, arr_host);

  } else {
    gkyl_gyrokinetic_app_cout(
      app, stderr, "*** Failed to read geometry file! (%s)\n",
      gkyl_array_rio_status_msg(rstat.io_status)
    );
    assert(false);
  }
  cstr_drop(&fileNm);
}

void
gkyl_gyrokinetic_app_read_geometry(
  gkyl_gyrokinetic_app *app, struct gkyl_gk_geometry_inp *geometry_inp
)
{
  struct gkyl_array *arr_ho1 = mkarr(false, app->basis.num_basis, app->local_ext.volume);
  struct gkyl_array *arr_ho3 = mkarr(false, 3 * app->basis.num_basis, app->local_ext.volume);
  struct gkyl_array *arr_ho6 = mkarr(false, 6 * app->basis.num_basis, app->local_ext.volume);
  struct gkyl_array *arr_ho9 = mkarr(false, 9 * app->basis.num_basis, app->local_ext.volume);
  struct gkyl_array *arr_ho27 = mkarr(false, 27 * app->basis.num_basis, app->local_ext.volume);

  cstr fileNm =
    cstr_from_fmt("%s%s%s.gkyl", geometry_inp->geometry_path, app->io_prefix, "geo_int_jacobgeo");
  struct gkyl_array_header_info hdr;

  FILE *fp;
  with_file(fp, fileNm.str, "r")
  {
    int status = gkyl_grid_sub_array_header_read_fp(&app->grid, &hdr, fp);

    // Read geometry ID from header.
    struct gkyl_msgpack_map_elem elem_list[] = {
      {.key = "geometry_type", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = 0},
    };
    int elem_list_len = sizeof(elem_list) / sizeof(elem_list[0]);
    gkyl_msgpack_to_map_elem_list(
      &(struct gkyl_msgpack_data){.meta = hdr.meta, .meta_sz = hdr.meta_size}, elem_list_len,
      elem_list
    );
    app->gk_geom->geometry_id =
      gkyl_msgpack_map_elem_get_uint(elem_list_len, elem_list, "geometry_type");

    if ((app->gk_geom->geometry_id == GKYL_GEOMETRY_TOKAMAK) ||
        (app->gk_geom->geometry_id == GKYL_GEOMETRY_MIRROR)) {
      // Read other metadata for numerical equilibrium from header.
      struct gkyl_msgpack_map_elem elem_list_numeq[] = {
        {.key = "geqdsk_sign_convention", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = 0},
      };
      int elem_list_numeq_len = sizeof(elem_list_numeq) / sizeof(elem_list_numeq[0]);
      gkyl_msgpack_to_map_elem_list(
        &(struct gkyl_msgpack_data){.meta = hdr.meta, .meta_sz = hdr.meta_size},
        elem_list_numeq_len, elem_list_numeq
      );
      app->gk_geom->geqdsk_sign_convention = gkyl_msgpack_map_elem_get_uint(
        elem_list_numeq_len, elem_list_numeq, "geqdsk_sign_convention"
      );
    }

    if (app->gk_geom->geometry_id == GKYL_GEOMETRY_TOKAMAK) {
      // Read other metadata for numerical equilibrium from header.
      struct gkyl_msgpack_map_elem elem_list_numeq[] = {
        {.key = "half_domain", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = 0},
      };
      int elem_list_numeq_len = sizeof(elem_list_numeq) / sizeof(elem_list_numeq[0]);
      gkyl_msgpack_to_map_elem_list(
        &(struct gkyl_msgpack_data){.meta = hdr.meta, .meta_sz = hdr.meta_size},
        elem_list_numeq_len, elem_list_numeq
      );
      app->gk_geom->half_domain =
        gkyl_msgpack_map_elem_get_uint(elem_list_numeq_len, elem_list_numeq, "half_domain");
    }

    if (app->gk_geom->geometry_id == GKYL_GEOMETRY_TOKAMAK) {
      struct gkyl_msgpack_map_elem convention[] = {
        {.key = "equilibrium_cocos", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = 0},
        {.key = "parallel_coordinate", .elem_type = GKYL_MP_STRING, .cval = NULL},
      };
      gkyl_msgpack_to_map_elem_list(
        &(struct gkyl_msgpack_data){.meta = hdr.meta, .meta_sz = hdr.meta_size}, 2, convention
      );
      // Stored metric and field arrays cannot be converted by changing their labels.
      if (convention[0].uval != 3 || !convention[1].cval ||
          strcmp(convention[1].cval, "field_aligned_theta") != 0) {
        gkyl_exit("TOKAMAK geometry reload requires COCOS 3 and field-aligned theta metadata.");
      }
      struct gkyl_msgpack_map_elem theta_meta[] = {
        {.key = "equilibrium_cocos", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = convention[0].uval},
        {.key = "parallel_coordinate", .elem_type = GKYL_MP_STRING, .cval = convention[1].cval},
      };
      // Existing geometry owns its strings. Replace those values explicitly;
      // only new keys may be appended by a metadata union.
      int num_missing = 0;
      for (int i = 0; i < 2; ++i) {
        if (gkyl_msgpack_map_elem_has_key(
              app->gk_geom->io_meta_basic_len, app->gk_geom->io_meta_basic, theta_meta[i].key
            )) {
          if (i == 0) {
            gkyl_msgpack_map_elem_set_uint(
              app->gk_geom->io_meta_basic_len, app->gk_geom->io_meta_basic, theta_meta[i].key,
              theta_meta[i].uval
            );
          } else {
            gkyl_msgpack_map_elem_set_string(
              app->gk_geom->io_meta_basic_len, app->gk_geom->io_meta_basic, theta_meta[i].key,
              theta_meta[i].cval
            );
          }
        } else {
          theta_meta[num_missing++] = theta_meta[i];
        }
      }
      int lengths[] = {app->gk_geom->io_meta_basic_len, num_missing};
      const struct gkyl_msgpack_map_elem *lists[] = {app->gk_geom->io_meta_basic, theta_meta};
      int new_len;
      struct gkyl_msgpack_map_elem *metadata =
        gkyl_msgpack_map_elem_union(2, lengths, lists, &new_len);
      gkyl_msgpack_map_elem_release(app->gk_geom->io_meta_basic_len, app->gk_geom->io_meta_basic);
      app->gk_geom->io_meta_basic = metadata;
      app->gk_geom->io_meta_basic_len = new_len;
      gkyl_free((void *)convention[1].cval);
    }

    gkyl_grid_sub_array_header_release(&hdr);
  }
  cstr_drop(&fileNm);

  gkyl_gk_geometry_reset_io_meta(app->gk_geom); // Update metadata inside geo object.

  // Read corner geo.
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_corn.mc2p, arr_ho3, geometry_inp->geometry_path, "geo_corn_mapc2p"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_corn.mc2nu_pos, arr_ho3, geometry_inp->geometry_path,
    "geo_corn_mc2nu_pos"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_corn.bmag, arr_ho1, geometry_inp->geometry_path, "geo_corn_bmag"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_corn.bmag_inv, arr_ho1, geometry_inp->geometry_path, "geo_corn_bmag_inv"
  );

  // Read interior geo.
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.mc2p, arr_ho3, geometry_inp->geometry_path, "geo_int_mapc2p"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.bmag, arr_ho1, geometry_inp->geometry_path, "geo_int_bmag"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.g_ij, arr_ho6, geometry_inp->geometry_path, "geo_int_g_ij"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.dxdz, arr_ho9, geometry_inp->geometry_path, "geo_int_dxdz"
  );
  if (app->cdim < 3) {
    // Tangent gradients along the three field-aligned coordinates: written
    // only by runs with kinetic neutrals. Only kinetic neutrals need them, so
    // their absence is recorded rather than fatal.
    cstr gradNm = cstr_from_fmt(
      "%s%s%s.gkyl", geometry_inp->geometry_path, app->io_prefix, "geo_int_dxdz_grad"
    );
    FILE *fp_grad = fopen(gradNm.str, "r");
    app->gk_geom->has_dxdz_grad = fp_grad != NULL;
    if (fp_grad) {
      fclose(fp_grad);
      gyrokinetic_app_geometry_read_and_copy(
        app, app->gk_geom->geo_int.dxdz_grad, arr_ho27, geometry_inp->geometry_path,
        "geo_int_dxdz_grad"
      );
    }
    cstr_drop(&gradNm);
  }
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.dzdx, arr_ho9, geometry_inp->geometry_path, "geo_int_dzdx"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.normals, arr_ho9, geometry_inp->geometry_path, "geo_int_normals"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.jacobgeo, arr_ho1, geometry_inp->geometry_path, "geo_int_jacobgeo"
  );
  gkyl_array_copy(app->gk_geom->geo_int.jacobgeo_ghost, app->gk_geom->geo_int.jacobgeo);
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.jacobgeo_inv, arr_ho1, geometry_inp->geometry_path,
    "geo_int_jacobgeo_inv"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.gij, arr_ho6, geometry_inp->geometry_path, "geo_int_gij"
  );
  if (app->num_neut_species > 0) {
    // Neutral metrics (alpha = phi): only neutral species use them, and geometry
    // files from runs without neutrals (e.g. gyrokinetic/data/eirene) lack them.
    gyrokinetic_app_geometry_read_and_copy(
      app, app->gk_geom->geo_int.g_ij_neut, arr_ho6, geometry_inp->geometry_path,
      "geo_int_g_ij_neut"
    );
    gyrokinetic_app_geometry_read_and_copy(
      app, app->gk_geom->geo_int.gij_neut, arr_ho6, geometry_inp->geometry_path, "geo_int_gij_neut"
    );
  }
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.b_i, arr_ho3, geometry_inp->geometry_path, "geo_int_b_i"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.bcart, arr_ho3, geometry_inp->geometry_path, "geo_int_bcart"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.cmag, arr_ho1, geometry_inp->geometry_path, "geo_int_cmag"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.jacobtot, arr_ho1, geometry_inp->geometry_path, "geo_int_jacobtot"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.jacobtot_inv, arr_ho1, geometry_inp->geometry_path,
    "geo_int_jacobtot_inv"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.gxxj, arr_ho1, geometry_inp->geometry_path, "geo_int_gxxj"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.gxyj, arr_ho1, geometry_inp->geometry_path, "geo_int_gxyj"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.gyyj, arr_ho1, geometry_inp->geometry_path, "geo_int_gyyj"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.gxzj, arr_ho1, geometry_inp->geometry_path, "geo_int_gxzj"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.eps2, arr_ho1, geometry_inp->geometry_path, "geo_int_eps2"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.qprofile, arr_ho1, geometry_inp->geometry_path, "geo_int_qprofile"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.B3overB, arr_ho1, geometry_inp->geometry_path, "geo_int_B3overB"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.dualcurlbhatoverB, arr_ho3, geometry_inp->geometry_path,
    "geo_int_dualcurlbhatoverB"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.dualcurlbhat, arr_ho3, geometry_inp->geometry_path,
    "geo_int_dualcurlbhat"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.bioverJB, arr_ho3, geometry_inp->geometry_path, "geo_int_bioverJB"
  );
  gyrokinetic_app_geometry_read_and_copy(
    app, app->gk_geom->geo_int.B3, arr_ho1, geometry_inp->geometry_path, "geo_int_B3"
  );

  // Read surf geo.
  struct gkyl_array *arr_surf_ho1 =
    mkarr(false, app->gk_geom->num_surf_basis, app->local_ext.volume);
  struct gkyl_array *arr_surf_ho2 =
    mkarr(false, 2 * app->gk_geom->num_surf_basis, app->local_ext.volume);
  struct gkyl_array *arr_surf_ho3 =
    mkarr(false, 3 * app->gk_geom->num_surf_basis, app->local_ext.volume);
  struct gkyl_array *arr_surf_ho6 =
    mkarr(false, 6 * app->gk_geom->num_surf_basis, app->local_ext.volume);
  struct gkyl_array *arr_surf_ho9 =
    mkarr(false, 9 * app->gk_geom->num_surf_basis, app->local_ext.volume);
  struct gkyl_array *arr_surf_ho18 =
    mkarr(false, 18 * app->gk_geom->num_surf_basis, app->local_ext.volume);
  for (int dir = 0; dir < app->cdim; dir++) {
    if (app->has_kinetic_neut) {
      gyrokinetic_app_geometry_read_and_copy_surf(
        app, app->gk_geom->geo_surf[dir].dxdz, arr_surf_ho9, arr_surf_ho18,
        geometry_inp->geometry_path, "dxdz", dir
      );
    }
    gyrokinetic_app_geometry_read_and_copy_surf(
      app, app->gk_geom->geo_surf[dir].jacobgeo, arr_surf_ho1, arr_surf_ho2,
      geometry_inp->geometry_path, "jacobgeo", dir
    );
    // Older geometry files lack this optional diagnostic. Keep its unavailable
    // value instead of inferring orientation from the positive physical volume.
    cstr signed_name = cstr_from_fmt(
      "%s%sgeo_surf%d_jacobgeo_signed.gkyl", geometry_inp->geometry_path, app->io_prefix, dir
    );
    if (gkyl_check_file_exists(signed_name.str)) {
      gyrokinetic_app_geometry_read_and_copy_surf(
        app, app->gk_geom->geo_surf[dir].jacobgeo_signed, arr_surf_ho1, arr_surf_ho2,
        geometry_inp->geometry_path, "jacobgeo_signed", dir
      );
    }
    cstr_drop(&signed_name);
    gyrokinetic_app_geometry_read_and_copy_surf(
      app, app->gk_geom->geo_surf[dir].jacobtot_inv, arr_surf_ho1, arr_surf_ho2,
      geometry_inp->geometry_path, "jacobtot_inv", dir
    );
    gyrokinetic_app_geometry_read_and_copy_surf(
      app, app->gk_geom->geo_surf[dir].b_i, arr_surf_ho3, arr_surf_ho6, geometry_inp->geometry_path,
      "b_i", dir
    );
    gyrokinetic_app_geometry_read_and_copy_surf(
      app, app->gk_geom->geo_surf[dir].cmag, arr_surf_ho1, arr_surf_ho2,
      geometry_inp->geometry_path, "cmag", dir
    );
    gyrokinetic_app_geometry_read_and_copy_surf(
      app, app->gk_geom->geo_surf[dir].bmag, arr_surf_ho1, arr_surf_ho2,
      geometry_inp->geometry_path, "bmag", dir
    );
    gyrokinetic_app_geometry_read_and_copy_surf(
      app, app->gk_geom->geo_surf[dir].normcurlbhat, arr_surf_ho1, arr_surf_ho2,
      geometry_inp->geometry_path, "normcurlbhat", dir
    );
    gyrokinetic_app_geometry_read_and_copy_surf(
      app, app->gk_geom->geo_surf[dir].B3, arr_surf_ho1, arr_surf_ho2, geometry_inp->geometry_path,
      "B3", dir
    );
    gyrokinetic_app_geometry_read_and_copy_surf(
      app, app->gk_geom->geo_surf[dir].normals, arr_surf_ho9, arr_surf_ho18,
      geometry_inp->geometry_path, "normals", dir
    );
    gyrokinetic_app_geometry_read_and_copy_surf(
      app, app->gk_geom->geo_surf[dir].lenr, arr_surf_ho1, arr_surf_ho2,
      geometry_inp->geometry_path, "lenr", dir
    );
    gyrokinetic_app_geometry_read_and_copy_surf(
      app, app->gk_geom->geo_surf[dir].bimpactangle, arr_surf_ho1, arr_surf_ho2,
      geometry_inp->geometry_path, "bimpactangle", dir
    );
    gyrokinetic_app_geometry_read_and_copy_surf(
      app, app->gk_geom->geo_surf[dir].deltats, arr_surf_ho1, arr_surf_ho2,
      geometry_inp->geometry_path, "deltats", dir
    );
    struct gyrokinetic_surf_io io = gyrokinetic_surf_io_new(app, dir);
    bool have_fd = gyrokinetic_app_geometry_read_surf_nodal(
      app, &io, app->gk_geom->geo_surf[dir].mc2p_nodal_fd, geometry_inp->geometry_path,
      "mc2p_nodal_fd", dir
    );
    bool have_nodes = gyrokinetic_app_geometry_read_surf_nodal(
      app, &io, app->gk_geom->geo_surf[dir].mc2p_nodal, geometry_inp->geometry_path, "nodes", dir
    );
    gyrokinetic_app_geometry_read_surf_nodal(
      app, &io, app->gk_geom->geo_surf[dir].g_ij_nodal, geometry_inp->geometry_path, "g_ij_nodal",
      dir
    );
    // Either position file can supply the base triplet when its companion
    // was omitted. Missing FD offsets remain unavailable.
    if (have_nodes && !have_fd) {
      gkyl_array_set_offset(
        app->gk_geom->geo_surf[dir].mc2p_nodal_fd, 1.0, app->gk_geom->geo_surf[dir].mc2p_nodal, 0
      );
    } else if (have_fd && !have_nodes) {
      gkyl_array_set_offset(
        app->gk_geom->geo_surf[dir].mc2p_nodal, 1.0, app->gk_geom->geo_surf[dir].mc2p_nodal_fd, 0
      );
    }
    gkyl_comm_release(io.comm);
    // jacobgeo_ratio is not used in single block.
    gkyl_array_clear(app->gk_geom->geo_surf[dir].jacobgeo_ratio, 0.0);
    gkyl_array_shiftc(app->gk_geom->geo_surf[dir].jacobgeo_ratio, pow(sqrt(2.0), app->cdim), 0);
  }

  gkyl_array_release(arr_ho1);
  gkyl_array_release(arr_ho3);
  gkyl_array_release(arr_ho6);
  gkyl_array_release(arr_ho9);
  gkyl_array_release(arr_ho27);
  gkyl_array_release(arr_surf_ho1);
  gkyl_array_release(arr_surf_ho2);
  gkyl_array_release(arr_surf_ho3);
  gkyl_array_release(arr_surf_ho6);
  gkyl_array_release(arr_surf_ho9);
  gkyl_array_release(arr_surf_ho18);
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_app_from_file_field(gkyl_gyrokinetic_app *app, const char *fname)
{
  struct gkyl_app_restart_status rstat = header_from_file(app, fname);

  if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    rstat.io_status =
      gkyl_comm_array_read(app->comm, &app->grid, &app->local, app->field->phi_host, fname);
    if (app->use_gpu) {
      gkyl_array_copy(app->field->phi_smooth, app->field->phi_host);
    }
  }

  return rstat;
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_app_from_file_em(
  gkyl_gyrokinetic_app *app, const char *fname_apar, const char *fname_apardot
)
{
  struct gkyl_app_restart_status rstat;

  rstat = header_from_file(app, fname_apar);

  if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    rstat.io_status =
      gkyl_comm_array_read(app->comm, &app->grid, &app->local, app->field->apar_host, fname_apar);
  }
  if (rstat.io_status != GKYL_ARRAY_RIO_SUCCESS) {
    // Return now so the dApar/dt read below cannot hide a failed Apar read.
    return rstat;
  }
  if (app->use_gpu) {
    gkyl_array_copy(app->field->apar, app->field->apar_host);
  }

  rstat = header_from_file(app, fname_apardot);
  if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    rstat.io_status = gkyl_comm_array_read(
      app->comm, &app->grid, &app->local, app->field->apardot_host, fname_apardot
    );
    if (app->use_gpu) {
      gkyl_array_copy(app->field->apardot, app->field->apardot_host);
    }
  }

  return rstat;
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_app_from_file_species(gkyl_gyrokinetic_app *app, int sidx, const char *fname)
{
  struct gkyl_app_restart_status rstat = header_from_file(app, fname);

  struct gk_species *gk_s = &app->species[sidx];

  if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    rstat.io_status = gk_species_read(app, gk_s, fname);

    if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
      if (gk_s->time_rate_diags) {
        gk_integ_moms_clear_dt(&gk_s->fdot_integ_moms, gk_s->fdot_mom_old, gk_s->fdot_mom_new);
      }
      gk_species_source_calc(app, gk_s, &gk_s->src, gk_s->lte.f_lte, 0.0);
    }
  }

  return rstat;
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_app_from_file_neut_species(gkyl_gyrokinetic_app *app, int sidx, const char *fname)
{
  struct gkyl_app_restart_status rstat = header_from_file(app, fname);

  struct gk_neut_species *gkns = &app->neut_species[sidx];

  if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    rstat.io_status =
      gkyl_comm_array_read(gkns->comm, &gkns->grid, &gkns->local, gkns->f_host, fname);
    if (app->use_gpu) {
      gkyl_array_copy(gkns->f, gkns->f_host);
    }

    if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
      if (gkns->time_rate_diags) {
        gk_integ_moms_clear_dt(&gkns->fdot_integ_moms, gkns->fdot_mom_old, gkns->fdot_mom_new);
      }
      gk_neut_species_source_calc(app, gkns, &gkns->src, gkns->lte.f_lte, 0.0);
    }
  }

  return rstat;
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_app_from_frame_field(gkyl_gyrokinetic_app *app, int frame)
{
  cstr fileNm = cstr_from_fmt("%s%s_%d.gkyl", app->io_prefix, "field", frame);
  struct gkyl_app_restart_status rstat = gkyl_gyrokinetic_app_from_file_field(app, fileNm.str);
  app->field->is_first_energy_write_call = false; // Append to existing diagnostic.
  app->field->is_first_energy_dot_write_call = false; // Append to existing diagnostic.
  cstr_drop(&fileNm);

  return rstat;
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_app_from_frame_em(gkyl_gyrokinetic_app *app, int frame)
{
  cstr fileNm_apar = cstr_from_fmt("%s%s_%d.gkyl", app->io_prefix, "apar", frame);
  cstr fileNm_apardot = cstr_from_fmt("%s%s_%d.gkyl", app->io_prefix, "apardot", frame);
  struct gkyl_app_restart_status rstat =
    gkyl_gyrokinetic_app_from_file_em(app, fileNm_apar.str, fileNm_apardot.str);
  app->field->is_first_energy_write_call = false; // Append to existing diagnostic.
  app->field->is_first_energy_dot_write_call = false; // Append to existing diagnostic.
  cstr_drop(&fileNm_apar);
  cstr_drop(&fileNm_apardot);

  return rstat;
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_app_from_frame_species(gkyl_gyrokinetic_app *app, int sidx, int frame)
{
  struct gk_species *gk_s = &app->species[sidx];

  cstr fileNm = cstr_from_fmt("%s%s_%d.gkyl", app->io_prefix, gk_s->info.name, frame);
  struct gkyl_app_restart_status rstat =
    gkyl_gyrokinetic_app_from_file_species(app, sidx, fileNm.str);
  cstr_drop(&fileNm);

  // Append to existing integrated diagnostics.
  app->is_first_dt_write_call = false;
  gk_s->integ_moms.is_first_write = false;
  gk_s->is_first_L2norm_write_call = false;
  for (int d = 0; d < gk_s->gksbal.num_diags; ++d) {
    gk_s->gksbal.is_first_write[d] = false;
  }
  for (int b = 0; b < gk_s->bflux.num_boundaries; ++b) {
    gk_s->bflux.is_first_intmom_write_call[b] = false;
  }
  if (gk_s->time_rate_diags) {
    gk_s->fdot_integ_moms.is_first_write = false;
  }
  if (gk_s->positivity.type) {
    gk_s->positivity.is_first_integ_write_call = false;
  }
  if (gk_s->rad.radiation_id == GKYL_GK_RADIATION) {
    gk_s->rad.is_first_integ_write_call = false;
  }
  gk_s->bgk_src.integ_moms.is_first_write = false;
  gk_s->bgk_src.is_first_diag_dynvec_write_call = false;
  if (gk_s->src.source_id) {
    gk_s->src.integ_moms.is_first_write = false;
  }
  if (gk_s->src.num_adapt_sources > 0) {
    gk_s->src.is_first_integ_write_call_adapt = false;
  }
  if (gk_s->lte.correct_all_moms) {
    gk_s->lte.is_first_corr_status_write_call = false;
  }

  return rstat;
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_app_from_frame_neut_species(gkyl_gyrokinetic_app *app, int sidx, int frame)
{
  struct gk_neut_species *gkns = &app->neut_species[sidx];

  cstr fileNm = cstr_from_fmt("%s%s_%d.gkyl", app->io_prefix, gkns->info.name, frame);
  struct gkyl_app_restart_status rstat =
    gkyl_gyrokinetic_app_from_file_neut_species(app, sidx, fileNm.str);
  cstr_drop(&fileNm);

  // Append to existing integrated diagnostics; no rate is known at restart.
  if (gkns->time_rate_diags) {
    gkns->fdot_integ_moms.is_first_write = false;
  }
  for (int d = 0; d < gkns->gksbal.num_diags; d++) {
    gkns->gksbal.is_first_write[d] = false;
  }
  if (gkns->bflux.num_calc_integ_moms > 0) {
    for (int b = 0; b < gkns->bflux.num_boundaries; b++) {
      gkns->bflux.is_first_intmom_write_call[b] = false;
    }
  }
  gkns->integ_moms.is_first_write = false;
  if (gkns->src.source_id) {
    gkns->src.integ_moms.is_first_write = false;
  }
  if (gkns->lte.correct_all_moms) {
    gkns->lte.is_first_corr_status_write_call = false;
  }

  return rstat;
}

struct gkyl_app_restart_status
gkyl_gyrokinetic_app_read_from_frame(gkyl_gyrokinetic_app *app, int frame)
{
  struct gkyl_app_restart_status rstat = {.io_status = GKYL_ARRAY_RIO_SUCCESS};
  for (int i = 0; i < app->num_neut_species; i++) {
    if (app->neut_species[i].info.is_static) {
      gk_neut_species_apply_ic(app, &app->neut_species[i], 0.0);
    } else {
      rstat = gkyl_gyrokinetic_app_from_frame_neut_species(app, i, frame);
      if (rstat.io_status != GKYL_ARRAY_RIO_SUCCESS) {
        return rstat;
      }
    }
  }
  for (int i = 0; i < app->num_species; i++) {
    if (app->species[i].info.is_static ||
        app->species[i].sca.type == GKYL_GK_SPECIES_SCALING_ADIABATIC) {
      gk_species_apply_ic(app, &app->species[i], 0.0);
    }
  }

  // Capture the adiabatic response from the initial state before loading evolved states.
  if (app->field->has_adiabatic_species) {
    gk_field_adiabatic_init(app, app->field);
  }

  for (int i = 0; i < app->num_species; ++i) {
    if (!app->species[i].info.is_static) {
      rstat = gkyl_gyrokinetic_app_from_frame_species(app, i, frame);
      if (rstat.io_status != GKYL_ARRAY_RIO_SUCCESS) {
        return rstat;
      }
    }
  }

  // Apply ICs that depend on other species.
  for (int i = 0; i < app->num_neut_species; ++i) {
    gkyl_gyrokinetic_app_apply_ic_cross_neut_species(app, i, 0.0);
  }

  if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    // Compute the fields and apply BCs.
    struct gkyl_array *distf[app->num_species];
    struct gkyl_array **bflux[app->num_species];
    struct gkyl_array *distf_neut[app->num_neut_species];
    for (int i = 0; i < app->num_species; ++i) {
      distf[i] = app->species[i].f;
      bflux[i] = app->species[i].step_moms.rate;
    }
    for (int i = 0; i < app->num_neut_species; ++i) {
      distf_neut[i] = app->neut_species[i].f;
    }
    if (app->field->update_field) {
      // Compute the field.
      // MF 2024/09/27/: Need the cast here for consistency. Fixing
      // this may require removing 'const' from a lot of places.
      gyrokinetic_calc_field(app, rstat.stime, (const struct gkyl_array **)distf);

      if (app->field->is_em) {
        if (app->field->calc_init_apar) {
          // Compute Apar.
          gk_field_accumulate_current_dens(app, app->field, (const struct gkyl_array **)distf);
          gk_field_calc_apar_ic(app, app->field, app->field->apar);
        } else {
          // Load Apar and Apardot from last frame.
          struct gkyl_app_restart_status rstat_em = gkyl_gyrokinetic_app_from_frame_em(app, frame);
          if (rstat_em.io_status != GKYL_ARRAY_RIO_SUCCESS) {
            return rstat_em;
          }
        }
      }
    } else {
      // Read the t=0 field.
      gkyl_gyrokinetic_app_from_frame_field(app, 0);
    }

    // Apply boundary conditions.
    for (int i = 0; i < app->num_species; ++i) {
      gk_species_apply_bc(app, &app->species[i], rstat.stime, distf[i]);
    }

    // Compute boundary fluxes (in the ghost cell of f1), for recycling and diagnostics
    // and adapt the source. The surface fluxes use the ghost cells of f.
    for (int i = 0; i < app->num_species; ++i) {
      struct gk_species *gks = &app->species[i];
      gks->gyroaverage(app, gks, app->field->phi_smooth, gks->gyro_phi);
      gk_species_collisionless_flux(app, gks, &gks->collisionless, distf[i]);
      gk_species_bflux_rhs(app, &gks->bflux, distf[i], gks->f1);
      gk_species_bflux_calc_moms(app, &gks->bflux, gks->f1, bflux[i]);
    }

    for (int i = 0; i < app->num_neut_species; ++i) {
      gk_neut_species_apply_bc(app, &app->neut_species[i], distf_neut[i]);
    }
  }
  app->field->is_first_energy_write_call = false; // Append to existing diagnostic.
  app->field->is_first_energy_dot_write_call = false; // Append to existing diagnostic.
  app->field->is_first_apar_energy_dot_write_call = false; // Append to existing diagnostic.
  for (int d = 0; d < app->gkbal.num_diags; ++d) {
    app->gkbal.is_first_write[d] = false;
  }
  // Append to existing EIRENE diagnostics.
  for (int i = 0; i < app->eirene->info.num_coupling_species; ++i) {
    app->eirene->bgk_src[i].integ_moms.is_first_write = false;
    app->eirene->bgk_src[i].is_first_diag_dynvec_write_call = false;
  }
  return rstat;
}

// private function to handle variable argument list for printing
static void
v_gk_app_cout(const gkyl_gyrokinetic_app *app, FILE *fp, const char *fmt, va_list argp)
{
  int rank, r = 0;
  gkyl_comm_get_rank(app->comm, &rank);
  if ((rank == 0) && fp) {
    vfprintf(fp, fmt, argp);
    fflush(fp);
  }
}

void
gkyl_gyrokinetic_app_cout(const gkyl_gyrokinetic_app *app, FILE *fp, const char *fmt, ...)
{
  va_list argp;
  va_start(argp, fmt);
  v_gk_app_cout(app, fp, fmt, argp);
  va_end(argp);
}

void
gkyl_gyrokinetic_app_release_geom(gkyl_gyrokinetic_app *app)
{
  if (!app) {
    return;
  }
  bool has_delta_ts_x = app->cdim == 3 && (app->gk_geom->geometry_id == GKYL_GEOMETRY_TOKAMAK ||
                                           (app->gk_geom->geometry_id == GKYL_GEOMETRY_MAPC2P &&
                                            (app->delta_ts_x_lo || app->delta_ts_x_up)));

  gkyl_array_release(app->jacobtot_inv_weak);
  if (has_delta_ts_x) {
    if (app->delta_ts_x_lo) {
      gkyl_array_release(app->delta_ts_x_lo);
    }
    if (app->delta_ts_x_up) {
      gkyl_array_release(app->delta_ts_x_up);
    }
  }

  if (app->gk_geom_ho) {
    gkyl_gk_geometry_release(app->gk_geom_ho);
  }
  gkyl_gk_geometry_release(app->gk_geom);
  gkyl_dg_geom_release(app->dg_geom);
  gkyl_gk_dg_geom_release(app->gk_dg_geom);
  gkyl_position_map_release(app->position_map);
  for (int dir = 0; dir < app->cdim; ++dir) {
    gkyl_rect_decomp_release(app->decomp_plane[dir]);
    gkyl_comm_release(app->comm_plane[dir]);
    gkyl_rect_decomp_release(app->decomp_line[dir]);
    gkyl_comm_release(app->comm_line[dir]);
  }
  gkyl_comm_release(app->comm);
  gkyl_rect_decomp_release(app->decomp);

  if (app->use_gpu) {
    gkyl_cu_free(app->basis_on_dev);
  }

  gkyl_msgpack_map_elem_release(app->io_meta_basic_len, app->io_meta_basic);
  gkyl_msgpack_map_elem_release(app->io_meta_dg_len, app->io_meta_dg);

  gkyl_free(app);
}

void
gkyl_gyrokinetic_app_release(gkyl_gyrokinetic_app *app)
{
  gyrokinetic_fdot_args_release(&app->fdot_args);

  gkyl_array_release(app->jacobtot_inv_weak);
  if (app->omegaH_em) {
    gkyl_array_release(app->omegaH_A);
    gkyl_array_release(app->omegaH_GA);
    gkyl_array_release(app->omegaH_num);
    gkyl_array_release(app->omegaH_den);
    if (app->use_gpu) {
      gkyl_cu_free(app->omegaH_red);
    } else {
      gkyl_free(app->omegaH_red);
    }
  }
  gkyl_array_release(app->delta_ts_x_lo);
  gkyl_array_release(app->delta_ts_x_up);
  gkyl_gk_geometry_release(app->gk_geom);
  gkyl_dg_geom_release(app->dg_geom);
  gkyl_gk_dg_geom_release(app->gk_dg_geom);
  gk_field_release(app, app->field);
  gk_eirene_release(app, app->eirene);

  gkyl_position_map_release(app->position_map);

  for (int i = 0; i < app->num_species; ++i) {
    gk_species_release(app, &app->species[i]);
  }
  if (app->num_species > 0) {
    gkyl_free(app->species);
  }
  gyrokinetic_post_positivity_quasineut_release(app);

  for (int i = 0; i < app->num_neut_species; ++i) {
    gk_neut_species_release(app, &app->neut_species[i]);
  }
  if (app->num_neut_species > 0) {
    gkyl_free(app->neut_species);
  }

  for (int dir = 0; dir < app->cdim; ++dir) {
    gkyl_rect_decomp_release(app->decomp_plane[dir]);
    gkyl_comm_release(app->comm_plane[dir]);
    gkyl_rect_decomp_release(app->decomp_line[dir]);
    gkyl_comm_release(app->comm_line[dir]);
  }
  gkyl_comm_release(app->comm);
  gkyl_rect_decomp_release(app->decomp);

  if (app->use_gpu) {
    gkyl_cu_free(app->basis_on_dev);
  }

  gkyl_dynvec_release(app->dts);
  gk_app_balance_release(&app->gkbal);

  gkyl_msgpack_map_elem_release(app->io_meta_basic_len, app->io_meta_basic);
  gkyl_msgpack_map_elem_release(app->io_meta_dg_len, app->io_meta_dg);

  if (app->gk_geom_ho) {
    gkyl_gk_geometry_release(app->gk_geom_ho);
  }
  gkyl_free(app);
}

void
gkyl_gyrokinetic_app_reset_cfl_frac_omegaH(
  gkyl_gyrokinetic_app *app, double tm, double cfl_frac_omegaH
)
{
  double new_cfl_frac_omegaH = fabs(cfl_frac_omegaH) < 1e-16 ? 1.7 : cfl_frac_omegaH;
  app->cfl_omegaH = new_cfl_frac_omegaH;
}

void
gkyl_gyrokinetic_app_reset_species_fdot_multiplier(
  gkyl_gyrokinetic_app *app, double tm, const char *species_name,
  struct gkyl_gyrokinetic_fdot_multiplier fdot_mult_inp
)
{
  struct gk_species *gks = gk_find_species(app, species_name);
  gk_species_fdot_multiplier_reset(app, tm, gks, &gks->fdot_mult, fdot_mult_inp);
}

void
gkyl_gyrokinetic_app_reset_species_collisionless(
  gkyl_gyrokinetic_app *app, double tm, const char *species_name,
  struct gkyl_gyrokinetic_collisionless gkcls_inp
)
{
  struct gk_species *gks = gk_find_species(app, species_name);
  gk_species_collisionless_reset(app, tm, gks, &gks->collisionless, gkcls_inp);
}

void
gkyl_gyrokinetic_app_reset_species_positivity(
  gkyl_gyrokinetic_app *app, double tm, const char *species_name,
  struct gkyl_gyrokinetic_positivity pos_inp
)
{
  struct gk_species *gks = gk_find_species(app, species_name);
  gk_species_positivity_reset(app, tm, gks, &gks->positivity, pos_inp);
}

void
gkyl_gyrokinetic_app_reset_field(
  gkyl_gyrokinetic_app *app, double tm, struct gkyl_gyrokinetic_field field_inp
)
{
  app->field->info.is_static = field_inp.is_static;
  app->field->update_field = !field_inp.is_static;

  app->calc_field_func = app->field->update_field ? gyrokinetic_calc_field_enabled :
                                                    gyrokinetic_calc_field_disabled;
}
