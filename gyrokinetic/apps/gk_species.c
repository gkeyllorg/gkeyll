#include <gkyl_gk_species_priv.h>
#include <gkyl_array_rio_async.h>
#include <mpack.h>

// Whether writes to 'comm' may use the asynchronous writer and still produce
// exactly the bytes of a synchronous gkyl_comm_array_write. Only the null
// communicator writes the single-block field format; MPI-IO writes a multi-range
// file even with one rank, so it stays on the synchronous path.
static bool
gk_species_async_enabled(struct gkyl_comm *comm, bool use_gpu)
{
  if (!use_gpu || !comm || strcmp(comm->id, "null_comm") != 0) {
    return false;
  }
  int nrank = 0;
  return gkyl_comm_get_size(comm, &nrank) == 0 && nrank == 1;
}

// Lazily create the writer so species that never write files pay nothing.
// Queue depth covers f, optional cflrate, and all diagnostic moments of one
// frame so moment writes do not stall waiting for f's fsync to finish.
static struct gkyl_array_rio_async *
gk_species_async_writer(struct gk_species *gks)
{
  if (!gks->async_rio) {
    int qdepth = 3 + gks->info.num_diag_moments;
    if (qdepth < 4) {
      qdepth = 4;
    }
    gks->async_rio = gkyl_array_rio_async_new(qdepth);
    if (!gks->async_rio) {
      fprintf(
        stderr, "gk_species '%s': could not create the asynchronous .gkyl writer.\n", gks->info.name
      );
      gkyl_exit("async .gkyl writer creation failed");
    }
  }
  return gks->async_rio;
}

// Snapshot and enqueue one write; metadata and data are copied by the writer.
static void
gk_species_async_write(
  struct gk_species *gks, const struct gkyl_rect_grid *grid, const struct gkyl_range *range,
  const struct gkyl_msgpack_data *mt, const struct gkyl_array *arr, const char *fname
)
{
  enum gkyl_array_rio_status status =
    gkyl_array_rio_async_write(gk_species_async_writer(gks), grid, range, mt, arr, fname);
  if (status != GKYL_ARRAY_RIO_SUCCESS) {
    fprintf(
      stderr, "gk_species '%s': asynchronous write of '%s' failed: %s.\n", gks->info.name, fname,
      gkyl_array_rio_status_msg(status)
    );
    gkyl_exit("asynchronous .gkyl write failed");
  }
  gks->n_async_writes += 1;
}

// Wait for all pending writes before any read-back or release.
enum gkyl_array_rio_status
gk_species_async_flush(const struct gk_species *gks, const char *what)
{
  if (!gks->async_rio) {
    return GKYL_ARRAY_RIO_SUCCESS;
  }
  enum gkyl_array_rio_status status = gkyl_array_rio_async_flush(gks->async_rio);
  if (status != GKYL_ARRAY_RIO_SUCCESS) {
    fprintf(
      stderr, "gk_species '%s': asynchronous writes failed before %s: %s.\n", gks->info.name, what,
      gkyl_array_rio_status_msg(status)
    );
  }
  return status;
}

// Validate supplied metadata for either species model; missing metadata is allowed.
static bool
gk_species_read_metadata(const struct gk_species *gks, const struct gkyl_array_header_info *hdr)
{
  if (hdr->meta_size == 0) {
    return true;
  }
  mpack_tree_t tree;
  mpack_tree_init_data(&tree, hdr->meta, hdr->meta_size);
  mpack_tree_parse(&tree);
  mpack_node_t root = mpack_tree_root(&tree);

  bool matches = mpack_node_type(root) == mpack_type_map;
  if (matches && mpack_node_map_contains_cstr(root, "basis_type")) {
    mpack_node_t node = mpack_node_map_cstr(root, "basis_type");
    matches = mpack_node_type(node) == mpack_type_str &&
              mpack_node_strlen(node) == strlen(gks->basis.id) &&
              memcmp(mpack_node_str(node), gks->basis.id, strlen(gks->basis.id)) == 0;
  }

  const char *int_keys[] = {"vdim", "poly_order"};
  unsigned int int_values[] = {gks->info.vdim, gks->basis.poly_order};
  for (int i = 0; matches && i < 2; ++i) {
    if (mpack_node_map_contains_cstr(root, int_keys[i])) {
      mpack_node_t node = mpack_node_map_cstr(root, int_keys[i]);
      matches = mpack_node_u64(node) == int_values[i];
    }
  }

  mpack_error_t error = mpack_tree_destroy(&tree);

  return matches && error == mpack_ok;
}

enum gkyl_array_rio_status
gk_species_read(gkyl_gyrokinetic_app *app, struct gk_species *gks, const char *fname)
{
  enum gkyl_array_rio_status async_status = gk_species_async_flush(gks, "reading a file");
  if (async_status != GKYL_ARRAY_RIO_SUCCESS) {
    return async_status;
  }

  struct gkyl_rect_grid grid;
  struct gkyl_array_header_info hdr = {0};
  enum gkyl_array_rio_status status = gkyl_grid_sub_array_header_read(&grid, &hdr, fname);
  if (status != GKYL_ARRAY_RIO_SUCCESS) {
    return status;
  }

  bool matches = grid.ndim == gks->grid.ndim && hdr.etype == GKYL_DOUBLE &&
                 hdr.esznc == gks->f->esznc;
  for (int d = 0; matches && d < grid.ndim; ++d) {
    matches = grid.cells[d] == gks->grid.cells[d] &&
              gkyl_compare(grid.lower[d], gks->grid.lower[d], 1e-12) &&
              gkyl_compare(grid.upper[d], gks->grid.upper[d], 1e-12);
  }
  matches = matches && gk_species_read_metadata(gks, &hdr);
  gkyl_array_header_info_release(&hdr);
  if (!matches) {
    return GKYL_ARRAY_RIO_DATA_MISMATCH;
  }

  // Stage the read (in a temporary host array, not the lazily allocated f_host) so that
  // a failed or truncated read leaves the live f untouched. On device the ghost cells of
  // f are cleared, as the copy of a freshly read host array did.
  return app_array_read_staged(gks->comm, &gks->grid, &gks->local, gks->f, fname);
}

struct gkyl_array *
gk_species_ensure_f_host(const struct gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  if (!gks->f_host) {
    gks->f_host = app->use_gpu ? mkarr(false, gks->f->ncomp, gks->f->size) : gks->f;
  }
  return gks->f_host;
}

void
gk_species_file_import_init(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gkyl_gyrokinetic_ic_import inp
)
{
  if (gk_species_async_flush(gks, "importing an initial condition") != GKYL_ARRAY_RIO_SUCCESS) {
    gkyl_exit("asynchronous .gkyl writes failed before an initial-condition import");
  }

  if (gks->is_fluid) {
    gk_species_fluid_file_import_init(app, gks, inp);
  } else {
    gk_species_kinetic_file_import_init(app, gks, inp);
  }
}

void
gk_species_gyroaverage_disabled(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gkyl_array *field_in,
  struct gkyl_array *field_gyroavg
)
{
  struct timespec wst = gkyl_wall_clock();
  // Don't perform gyroaveraging.
  app->stat.species_gyroavg_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_species_gyroaverage_enabled(
  gkyl_gyrokinetic_app *app, struct gk_species *species, struct gkyl_array *field_in,
  struct gkyl_array *field_gyroavg
)
{
  struct timespec wst = gkyl_wall_clock();
  // Gyroaverage input field.
  gkyl_deflated_fem_poisson_advance(species->flr_op, field_in, field_in, field_gyroavg);
  app->stat.species_gyroavg_tm += gkyl_time_diff_now_sec(wst);
}

double
gk_species_rhs_static(
  gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms
)
{
  double omega_cfl = 1 / DBL_MAX;
  return app->cfl / omega_cfl;
}

double
gk_species_rhs_implicit_static(
  gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms, double dt
)
{
  double omega_cfl = 1 / DBL_MAX;
  return app->cfl / omega_cfl;
}

static void
gk_species_phi_wall_advance_disabled(
  gkyl_gyrokinetic_app *app, const struct gk_species_wall_potential *wall, double tm
)
{
}

static void
gk_species_phi_wall_advance_enabled(
  gkyl_gyrokinetic_app *app, const struct gk_species_wall_potential *wall, double tm
)
{
  // Only the wall skin is read (the sheath BC at the skin cell along the field, the
  // loss-cone mask at the global boundary cell): evaluate and copy only there. The skin
  // is not contiguous in memory (z is the innermost direction), so it is packed for the
  // copy to the device.
  gkyl_eval_on_nodes_advance(wall->projector, tm, &wall->skin, wall->phi_host);
  if (app->use_gpu) {
    gkyl_array_copy_to_buffer(wall->skin_buff_host->data, wall->phi_host, &wall->skin);
    gkyl_array_copy(wall->skin_buff, wall->skin_buff_host);
    gkyl_array_copy_from_buffer(wall->phi, wall->skin_buff->data, &wall->skin);
  }
}

// Release what only re-evaluating the profile needs.
static void
gk_species_phi_wall_release_projector(
  const gkyl_gyrokinetic_app *app, struct gk_species_wall_potential *wall
)
{
  if (wall->projector) {
    gkyl_eval_on_nodes_release(wall->projector);
    if (app->use_gpu) {
      gkyl_array_release(wall->phi_host);
      gkyl_array_release(wall->skin_buff_host);
      gkyl_array_release(wall->skin_buff);
    }
  }
  wall->projector = 0;
  wall->phi_host = app->use_gpu ? 0 : wall->phi;
  wall->skin_buff_host = wall->skin_buff = 0;
}

void
gk_species_phi_wall_init(
  gkyl_gyrokinetic_app *app, const struct gkyl_gyrokinetic_bc *bc,
  struct gk_species_wall_potential *wall
)
{
  *wall = (struct gk_species_wall_potential){.advance_func = gk_species_phi_wall_advance_disabled};
  if (bc->type != GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING &&
      bc->type != GKYL_BC_GK_SPECIES_SHEATH_SURROGATE) {
    return;
  }

  wall->phi = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);
  gkyl_array_clear(wall->phi, 0.0);

  wall->phi_host = wall->phi;
  if (bc->aux_profile) {
    // The skin of the wall (across the whole extended range in the other directions).
    wall->skin = bc->edge == GKYL_LOWER_EDGE ? app->local_lower_skin[bc->dir] :
                                               app->local_upper_skin[bc->dir];
    if (app->use_gpu) {
      wall->phi_host = mkarr(false, wall->phi->ncomp, wall->phi->size);
      wall->skin_buff_host = mkarr(false, wall->phi->ncomp, wall->skin.volume);
      wall->skin_buff = mkarr(true, wall->phi->ncomp, wall->skin.volume);
    }

    wall->projector =
      gkyl_eval_on_nodes_new(&app->grid, &app->basis, 1, bc->aux_profile, bc->aux_ctx);
    wall->advance_func = gk_species_phi_wall_advance_enabled;
    gk_species_phi_wall_advance(app, wall, 0.0);

    // A time-independent profile (opt-in) is evaluated once.
    if (bc->aux_profile_static) {
      gk_species_phi_wall_release_projector(app, wall);
      wall->advance_func = gk_species_phi_wall_advance_disabled;
    }
  }
}

void
gk_species_phi_wall_advance(
  gkyl_gyrokinetic_app *app, struct gk_species_wall_potential *wall, double tm
)
{
  if (!wall->has_time || wall->last_time != tm) {
    wall->advance_func(app, wall, tm);
    wall->last_time = tm;
    wall->has_time = true;
  }
}

void
gk_species_phi_wall_release(
  const gkyl_gyrokinetic_app *app, const struct gk_species_wall_potential *wall
)
{
  if (!wall->phi) {
    return;
  }

  gkyl_array_release(wall->phi);
  struct gk_species_wall_potential w = *wall;
  gk_species_phi_wall_release_projector(app, &w);
}

void
gk_species_apply_bc_static(
  gkyl_gyrokinetic_app *app, struct gk_species *species, double tm, struct gkyl_array *f
)
{
  // do nothing
}

void
gk_species_step_f_dynamic(struct gkyl_array *out, double dt, const struct gkyl_array *inp)
{
  gkyl_gk_ssp_rk3_stage_forward_euler(out, dt, inp);
}

void
gk_species_step_f_static(struct gkyl_array *out, double dt, const struct gkyl_array *inp)
{
  // do nothing
}

void
gk_species_copy_range_dynamic(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
)
{
  gkyl_array_copy_range(out, inp, range);
}

void
gk_species_copy_range_static(
  struct gkyl_array *out, const struct gkyl_array *inp, const struct gkyl_range *range
)
{
  // do nothing
}

void
gk_species_rk3_stage_dynamic(
  struct gkyl_array *out, double c_prev, const struct gkyl_array *f_prev, double c_fe, double dt,
  const struct gkyl_array *rhs, const struct gkyl_array *fin
)
{
  gkyl_gk_ssp_rk3_stage_combine(out, c_prev, f_prev, c_fe, dt, rhs, fin);
}

void
gk_species_rk3_stage_static(
  struct gkyl_array *out, double c_prev, const struct gkyl_array *f_prev, double c_fe, double dt,
  const struct gkyl_array *rhs, const struct gkyl_array *fin
)
{
  // do nothing
}

void
gk_species_write_vcutsq(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gkyl_bc_sheath_gyrokinetic *bc_sheath,
  const char *dir_str, const char *edge_str, double tm, int frame
)
{
  struct timespec wst = gkyl_wall_clock();

  // Package metadata (time/frame + DG basis info).
  gkyl_msgpack_map_elem_set_double(app->io_meta_dg_len, app->io_meta_dg, "time", tm);
  gkyl_msgpack_map_elem_set_uint(app->io_meta_dg_len, app->io_meta_dg, "frame", frame);
  int vcutsq_meta_len = app->io_meta_dg_len;
  struct gkyl_msgpack_map_elem *vcutsq_meta =
    gkyl_msgpack_map_elem_clone(vcutsq_meta_len, app->io_meta_dg);
  gkyl_msgpack_map_elem_set_string(vcutsq_meta_len, vcutsq_meta, "basis_type", "serendipity");
  struct gkyl_msgpack_map_elem mpe_vcutsq[] = {
    {
      .key = "Description",
      .elem_type = GKYL_MP_STRING,
      .cval = "Square of the velocity cutoff used in the gyrokinetic sheath BC.",
    },
  };
  int mpe_vcutsq_len = sizeof(mpe_vcutsq) / sizeof(mpe_vcutsq[0]);
  int io_meta_len[] = {app->io_meta_dg_len, mpe_vcutsq_len};
  const struct gkyl_msgpack_map_elem *io_meta[] = {vcutsq_meta, mpe_vcutsq};
  struct gkyl_msgpack_data *mt =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

  const char *fmt = "%s-%s_bc_%s%s_vcutsq_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, gks->info.name, dir_str, edge_str, frame);
  char fileNm[sz + 1]; // ensures no buffer overflow
  snprintf(fileNm, sizeof fileNm, fmt, app->name, gks->info.name, dir_str, edge_str, frame);

  gkyl_bc_sheath_gyrokinetic_write_vcutsq(bc_sheath, mt, fileNm);

  gkyl_msgpack_map_elem_release(vcutsq_meta_len, vcutsq_meta);

  gkyl_msgpack_data_release(mt);
  app->stat.species_diag_io_tm += gkyl_time_diff_now_sec(wst);
  app->stat.n_diag_io += 1;
}

void
gk_species_write_dynamic(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame)
{
  struct timespec wst = gkyl_wall_clock();
  gks->write_cfl_func(app, gks, tm, frame);

  // Metadata from app and geo object.
  gkyl_msgpack_map_elem_set_double(gks->io_meta_phase_len, gks->io_meta_phase, "time", tm);
  gkyl_msgpack_map_elem_set_uint(gks->io_meta_phase_len, gks->io_meta_phase, "frame", frame);
  struct gkyl_msgpack_map_elem io_meta_f[] = {
    {
      .key = "Description",
      .elem_type = GKYL_MP_STRING,
      .cval = gks->is_fluid ? "Fluid moments: J*rho, J*Mpar, J*E, J*pperp/B." :
                              "Distribution function times Jacobians.",
    },
    {.key = "is_fluid", .elem_type = GKYL_MP_BOOL, .bval = gks->is_fluid},
  };
  int io_meta_f_len = sizeof(io_meta_f) / sizeof(io_meta_f[0]);
  int io_meta_len[] = {gks->io_meta_phase_len, app->gk_geom->io_meta_basic_len, io_meta_f_len};
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    gks->io_meta_phase, app->gk_geom->io_meta_basic, io_meta_f
  };
  struct gkyl_msgpack_data *mt =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

  const char *fmt = "%s-%s_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, gks->info.name, frame);
  char fileNm[sz + 1]; // ensures no buffer overflow
  snprintf(fileNm, sizeof fileNm, fmt, app->name, gks->info.name, frame);

  if (gk_species_async_enabled(gks->comm, app->use_gpu)) {
    // Pass the device array directly so gkyl_array_rio_async stages via its
    // pinned D2H buffer without a redundant pageable f_host copy.
    gk_species_async_write(gks, &gks->grid, &gks->local, mt, gks->f, fileNm);
  } else {
    // copy data from device to host before writing it out
    struct gkyl_array *f_host = gk_species_ensure_f_host(app, gks);
    if (app->use_gpu) {
      gkyl_array_copy(f_host, gks->f);
    }
    gkyl_comm_array_write(gks->comm, &gks->grid, &gks->local, mt, f_host, fileNm);
  }

  gkyl_msgpack_data_release(mt);

  app->stat.species_io_tm += gkyl_time_diff_now_sec(wst);
  app->stat.n_io += 1;

  // Write out the sheath BC velocity cutoff (vcutsq).
  // Every rank has local skin ranges, but only physical boundary ranks may
  // write these serial files. Decomposition is only along the parallel direction.
  int par_dir = app->cdim - 1; // Sheath BC acts in the parallel direction.
  if (gks->local.lower[par_dir] == gks->global.lower[par_dir] &&
      (gks->lower_bc[par_dir].type == GKYL_BC_GK_SPECIES_SHEATH_SURROGATE ||
       gks->lower_bc[par_dir].type == GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING)) {
    gk_species_write_vcutsq(app, gks, gks->bc_sheath_lo, "z", "lower", tm, frame);
  }
  if (gks->local.upper[par_dir] == gks->global.upper[par_dir] &&
      (gks->upper_bc[par_dir].type == GKYL_BC_GK_SPECIES_SHEATH_SURROGATE ||
       gks->upper_bc[par_dir].type == GKYL_BC_GK_SPECIES_SHEATH_CONDUCTING)) {
    gk_species_write_vcutsq(app, gks, gks->bc_sheath_up, "z", "upper", tm, frame);
  }
}

void
gk_species_write_static(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame)
{
  // do nothing
}

void
gk_species_write_cfl_enabled(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame)
{
  // The 0th frame is often wrong for this diagnostic because cflrate is computed AFTER
  // the first time step
  struct timespec wst = gkyl_wall_clock();
  // Metadata for the nodal, p0 CFL frequency.
  struct gkyl_msgpack_map_elem mpe_cfl[] = {
    {.key = "poly_order", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = 0},
    {.key = "basis_type", .elem_type = GKYL_MP_STRING, .cval = "serendipity"},
    {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = "CFL frequency."},
    {.key = "value_form", .elem_type = GKYL_MP_STRING, .cval = "nodal"},
    {.key = "time", .elem_type = GKYL_MP_DOUBLE, .dval = tm},
    {.key = "frame", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = frame},
  };
  int mpe_cfl_len = sizeof(mpe_cfl) / sizeof(mpe_cfl[0]);
  // Unionize metadata.
  int io_meta_len[] = {gks->io_meta_basic_len, mpe_cfl_len, app->gk_geom->io_meta_basic_len};
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    gks->io_meta_basic, mpe_cfl, app->gk_geom->io_meta_basic
  };
  struct gkyl_msgpack_data *mt =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

  const char *fmt = "%s-%s_cflrate_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, gks->info.name, frame);
  char fileNm[sz + 1]; // ensures no buffer overflow
  snprintf(fileNm, sizeof fileNm, fmt, app->name, gks->info.name, frame);
  if (gk_species_async_enabled(gks->comm, app->use_gpu)) {
    gk_species_async_write(gks, &gks->grid, &gks->local, mt, gks->cflrate, fileNm);
  } else {
    gkyl_array_copy(gks->cflrate_ho, gks->cflrate);
    gkyl_comm_array_write(gks->comm, &gks->grid, &gks->local, mt, gks->cflrate_ho, fileNm);
  }

  gkyl_msgpack_data_release(mt);

  app->stat.species_diag_io_tm += gkyl_time_diff_now_sec(wst);
  app->stat.n_io += 1;
}

void
gk_species_write_cfl_disabled(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame
)
{
  // do nothing
}

void
gk_species_write_mom_dynamic(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame)
{
  // Update time/frame metadata (shared fields, set once before the loop).
  gkyl_msgpack_map_elem_set_double(gks->io_meta_conf_len, gks->io_meta_conf, "time", tm);
  gkyl_msgpack_map_elem_set_uint(gks->io_meta_conf_len, gks->io_meta_conf, "frame", frame);

  for (int m = 0; m < gks->info.num_diag_moments; ++m) {
    struct timespec wtm = gkyl_wall_clock();
    gk_species_moment_calc(app, &gks->moms[m], gks->local, app->local, gks->f);
    app->stat.n_mom += 1;

    // Rescale moment by inverse of Jacobian if necessary.
    gk_species_moment_diag_jacobgeo_div(app, &gks->moms[m], gks->moms[m].marr, gks->moms[m].marr);
    app->stat.species_diag_calc_tm += gkyl_time_diff_now_sec(wtm);

    struct timespec wst = gkyl_wall_clock();
    bool use_async_mom = gk_species_async_enabled(app->comm, app->use_gpu);
    if (app->use_gpu && !use_async_mom) {
      gkyl_array_copy(gks->moms[m].marr_host, gks->moms[m].marr);
    }

    struct gkyl_msgpack_map_elem io_meta_mom[] = {
      {
        .key = "Description",
        .elem_type = GKYL_MP_STRING,
        .cval = (char *)gkyl_distribution_moments_descriptions[gks->info.diag_moments[m]],
      },
    };
    int io_meta_len[] = {gks->io_meta_conf_len, app->gk_geom->io_meta_basic_len, 1};
    const struct gkyl_msgpack_map_elem *io_meta[] = {
      gks->io_meta_conf, app->gk_geom->io_meta_basic, io_meta_mom
    };
    struct gkyl_msgpack_data *mt =
      gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

    const char *fmt = "%s-%s_%s_%d.gkyl";
    int sz = gkyl_calc_strlen(
      fmt, app->name, gks->info.name, gkyl_distribution_moments_strs[gks->info.diag_moments[m]],
      frame
    );
    char fileNm[sz + 1]; // ensures no buffer overflow
    snprintf(
      fileNm, sizeof fileNm, fmt, app->name, gks->info.name,
      gkyl_distribution_moments_strs[gks->info.diag_moments[m]], frame
    );

    if (use_async_mom) {
      gk_species_async_write(gks, &app->grid, &app->local, mt, gks->moms[m].marr, fileNm);
    } else {
      gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, gks->moms[m].marr_host, fileNm);
    }
    gkyl_msgpack_data_release(mt);
    app->stat.species_diag_io_tm += gkyl_time_diff_now_sec(wst);
    app->stat.n_diag_io += 1;
  }

  app->stat.n_diag += 1;
}

void
gk_species_write_mom_static(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame)
{
  // do nothing
}

void
gk_species_calc_integ_mom_dt_enabled(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, const struct gkyl_array *fin, double dt,
  struct gkyl_array **fdot_integ_mom
)
{
  struct timespec wst = gkyl_wall_clock();
  // Integrated moments of f/dt, at the beginning or at the end of a time step.
  gk_integ_moms_charged_calc(app, gks, &gks->fdot_integ_moms, fin);
  gk_integ_moms_save_dt(&gks->fdot_integ_moms, dt, fdot_integ_mom);
  app->stat.fdot_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_species_calc_integ_mom_dt_disabled(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, const struct gkyl_array *fin, double dt,
  struct gkyl_array **fdot_integ_mom
)
{
}

void
gk_species_calc_integ_mom_dt(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, const struct gkyl_array *fin, double dt,
  struct gkyl_array **fdot_integ_mom
)
{
  gks->calc_integ_mom_dt_func(app, gks, fin, dt, fdot_integ_mom);
}

void
gk_species_calc_integrated_mom_dynamic(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm)
{
  struct timespec wst = gkyl_wall_clock();

  gk_integ_moms_charged_calc_append(app, gks, &gks->integ_moms, gks->f, tm);

  if (gks->time_rate_diags) {
    gk_integ_moms_calc_rate(app, &gks->fdot_integ_moms, gks->fdot_mom_old, gks->fdot_mom_new, tm);
  }

  app->stat.species_diag_calc_tm += gkyl_time_diff_now_sec(wst);
  app->stat.n_diag += 1;
}

void
gk_species_calc_integrated_mom_static(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm)
{
  // do nothing
}

void
gk_species_write_integrated_mom_dynamic(gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  struct timespec wst = gkyl_wall_clock();

  gk_integ_moms_charged_write(app, gks, &gks->integ_moms, "", "Volume integrated moments.");
  if (gks->time_rate_diags) {
    gk_integ_moms_charged_write(
      app, gks, &gks->fdot_integ_moms, "fdot_", "Volume integrated moments of time rate of change."
    );
  }

  app->stat.species_diag_io_tm += gkyl_time_diff_now_sec(wst);
}

void
gk_species_write_integrated_mom_static(gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  // do nothing
}

void
gk_species_calc_L2norm_dynamic(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm)
{
  struct timespec wst = gkyl_wall_clock();

  gkyl_array_integrate_advance(
    gks->integ_wfsq_op, gks->f, (2.0 * M_PI) / gks->info.mass, app->jacobtot_inv_weak, &gks->local,
    &app->local, gks->L2norm_local
  );
  gkyl_comm_allreduce(app->comm, GKYL_DOUBLE, GKYL_SUM, 1, gks->L2norm_local, gks->L2norm_global);

  double L2norm_global[] = {0.0};
  if (app->use_gpu) {
    gkyl_cu_memcpy(L2norm_global, gks->L2norm_global, sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(L2norm_global, gks->L2norm_global, sizeof(double));
  }
  gkyl_dynvec_append(gks->L2norm, tm, L2norm_global);

  app->stat.species_diag_calc_tm += gkyl_time_diff_now_sec(wst);
  app->stat.n_diag += 1;
}

void
gk_species_calc_L2norm_static(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm)
{
  // do nothing
}

void
gk_species_write_L2norm_dynamic(gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  struct timespec wst = gkyl_wall_clock();

  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  if (rank == 0) {
    // Write the L2 norm.
    const char *fmt = "%s-%s_%s.gkyl";
    int sz = gkyl_calc_strlen(fmt, app->name, gks->info.name, "L2norm");
    char fileNm[sz + 1]; // ensures no buffer overflow
    snprintf(fileNm, sizeof fileNm, fmt, app->name, gks->info.name, "L2norm");

    if (gks->is_first_L2norm_write_call) {
      struct gkyl_msgpack_map_elem io_meta_phi[] = {
        {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = "L2 norm of the distribution."},
      };
      int io_meta_len[] = {gks->io_meta_basic_len, app->gk_geom->io_meta_basic_len, 1};
      const struct gkyl_msgpack_map_elem *io_meta[] = {
        gks->io_meta_basic, app->gk_geom->io_meta_basic, io_meta_phi
      };
      struct gkyl_msgpack_data *mt =
        gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

      gkyl_dynvec_write_wmeta(gks->L2norm, fileNm, mt);
      gks->is_first_L2norm_write_call = false;
      gkyl_msgpack_data_release(mt);
    } else {
      gkyl_dynvec_awrite(gks->L2norm, fileNm);
    }
  }
  gkyl_dynvec_clear(gks->L2norm);

  app->stat.species_diag_io_tm += gkyl_time_diff_now_sec(wst);
  app->stat.n_diag_io += 1;
}

void
gk_species_write_L2norm_static(gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  // do nothing
}

void
gk_species_release_static(const gkyl_gyrokinetic_app *app, const struct gk_species *gks)
{
}

void
gk_species_init_static(
  struct gkyl_gk *gk_app_inp, struct gkyl_gyrokinetic_app *app, struct gk_species *gks
)
{
  // Allocate distribution function arrays.
  gks->f1 = gks->f;
  gks->fnew = gks->f;

  // Set function pointers.
  gks->rhs_func = gk_species_rhs_static;
  gks->rhs_implicit_func = gk_species_rhs_implicit_static;
  gks->bc_func = gk_species_apply_bc_static;
  gks->release_func = gk_species_release_static;
  gks->step_f_func = gk_species_step_f_static;
  gks->copy_func = gk_species_copy_range_static;
  gks->rk3_stage_func = gk_species_rk3_stage_static;
  gks->write_func = gk_species_write_static;
  gks->write_cfl_func = gk_species_write_cfl_disabled;
  gks->write_mom_func = gk_species_write_mom_static;
  gks->calc_integrated_mom_func = gk_species_calc_integrated_mom_static;
  gks->write_integrated_mom_func = gk_species_write_integrated_mom_static;
  gks->calc_L2norm_func = gk_species_calc_L2norm_static;
  gks->write_L2norm_func = gk_species_write_L2norm_static;
  gks->calc_integ_mom_dt_func = gk_species_calc_integ_mom_dt_disabled;
}

void
gk_species_apply_ic(gkyl_gyrokinetic_app *app, struct gk_species *gks, double t0)
{
  if (gks->time_rate_diags) {
    gk_integ_moms_clear_dt(&gks->fdot_integ_moms, gks->fdot_mom_old, gks->fdot_mom_new);
  }

  gk_species_lte_acquire(app, gks);
  if (gks->info.init_from_file.type == 0) {
    gk_species_projection_calc(app, gks, &gks->proj_init, gks->f, t0);
    gk_species_projection_reclaim(&gks->proj_init);
  }

  // We are pre-computing source for now as it is time-independent.
  gk_species_source_calc(app, gks, &gks->src, t0);

  gk_species_lte_reclaim(app, gks);
}

void
gk_species_apply_ic_cross(gkyl_gyrokinetic_app *app, struct gk_species *gks_self, double t0)
{
  // IC setup step that depends on the IC of other species.
  if (app->field->init_phi_pol && gks_self->info.scale_with_polarization) {
    // Scale the distribution function so its guiding center density is computed
    // given the polarization density and the guiding center density of other species.

    // Compute the polarization density.
    struct gkyl_array *npol = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);

    struct gkyl_gyrokinetic_pol_density *npol_op =
      gkyl_gyrokinetic_pol_density_new(app->basis, app->grid, app->use_gpu);
    gkyl_gyrokinetic_pol_density_advance(
      npol_op, &app->local, app->field->epsilon, app->field->phi_pol, npol
    );
    gkyl_gyrokinetic_pol_density_release(npol_op);

    // Calculate the guiding center density of this species: (npol - q_other*n^G_other)/q_self.
    for (int i = 0; i < app->num_species; ++i) {
      struct gk_species *gks = &app->species[i];
      gk_species_moment_calc(app, &gks->m0, gks->local, app->local, gks->f);
      if (strcmp(gks->info.name, gks_self->info.name)) {
        gkyl_array_accumulate(npol, -gks->info.charge, gks->m0.marr);
      }
    }
    gkyl_array_scale(npol, 1. / gks_self->info.charge);

    // Scale the distribution function so it has this guiding center density.
    struct gkyl_dg_bin_op_mem *div_mem =
      app->use_gpu ? gkyl_dg_bin_op_mem_cu_dev_new(app->local.volume, app->basis.num_basis) :
                     gkyl_dg_bin_op_mem_new(app->local.volume, app->basis.num_basis);
    struct gkyl_array *den_mod = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);

    gkyl_dg_div_op_range(
      div_mem, &app->basis, 0, den_mod, 0, npol, 0, gks_self->m0.marr, &app->local
    );
    gkyl_dg_mul_conf_phase_op_range(
      &app->basis, &gks_self->basis, gks_self->f, den_mod, gks_self->f, &app->local_ext,
      &gks_self->local_ext
    );

    gkyl_array_release(den_mod);
    gkyl_dg_bin_op_mem_release(div_mem);
    gkyl_array_release(npol);
  }

  // Store initial density in scaling operator.
  gk_species_scaling_apply_ic_cross(app, gks_self, &gks_self->sca);
}

double
gk_species_rhs(
  gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms
)
{
  return species->rhs_func(app, species, fin, rhs, bflux_moms);
}

double
gk_species_rhs_implicit(
  gkyl_gyrokinetic_app *app, struct gk_species *species, const struct gkyl_array *fin,
  struct gkyl_array *rhs, struct gkyl_array **bflux_moms, double dt
)
{
  return species->rhs_implicit_func(app, species, fin, rhs, bflux_moms, dt);
}

void
gk_species_step_f(
  struct gk_species *species, struct gkyl_array *out, double a, const struct gkyl_array *inp
)
{
  species->step_f_func(out, a, inp);
}

void
gk_species_copy_range(
  struct gk_species *species, struct gkyl_array *out, const struct gkyl_array *inp,
  const struct gkyl_range *range
)
{
  species->copy_func(out, inp, range);
}

void
gk_species_rk3_stage(
  struct gk_species *species, struct gkyl_array *out, double c_prev,
  const struct gkyl_array *f_prev, double c_fe, double dt, const struct gkyl_array *rhs,
  const struct gkyl_array *fin
)
{
  species->rk3_stage_func(out, c_prev, f_prev, c_fe, dt, rhs, fin);
}

void
gk_species_apply_bc(
  gkyl_gyrokinetic_app *app, struct gk_species *species, double tm, struct gkyl_array *f
)
{
  species->bc_func(app, species, tm, f);
}

void
gk_species_n_iter_corr(gkyl_gyrokinetic_app *app, struct gk_species *gks, int sidx)
{
  gk_species_lte_flush_corr_stats(app, &gks->lte);
  app->stat.num_corr[sidx] = gks->lte.num_corr;
  app->stat.n_iter_corr[sidx] = gks->lte.n_iter;
}

void
gk_species_write(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame)
{
  if (frame == 0) {
    gk_species_write_dynamic(app, gks, tm, frame);
  } else {
    gks->write_func(app, gks, tm, frame);
  }
}

void
gk_species_write_mom(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame)
{
  if (frame == 0) {
    gk_species_write_mom_dynamic(app, gks, tm, frame);
  } else {
    gks->write_mom_func(app, gks, tm, frame);
  }
}

void
gk_species_calc_integrated_mom(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm)
{
  gks->calc_integrated_mom_func(app, gks, tm);
}

void
gk_species_write_integrated_mom(gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  gks->write_integrated_mom_func(app, gks);
}

void
gk_species_calc_L2norm(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm)
{
  gks->calc_L2norm_func(app, gks, tm);
}

void
gk_species_write_L2norm(gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  gks->write_L2norm_func(app, gks);
}

void
gk_species_init_io(struct gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  // Species properties metadata.
  struct gkyl_msgpack_map_elem io_meta_sprop[] = {
    {.key = "mass", .elem_type = GKYL_MP_DOUBLE, .dval = gks->info.mass},
    {.key = "charge", .elem_type = GKYL_MP_DOUBLE, .dval = gks->info.charge},
    {.key = "vdim", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = gks->info.vdim},
  };

  // Metadata for integrated quantities.
  const struct gkyl_msgpack_map_elem *io_meta_basic_union[] = {app->io_meta_basic, io_meta_sprop};
  int io_meta_basic_union_len[] = {
    app->io_meta_basic_len, sizeof(io_meta_sprop) / sizeof(io_meta_sprop[0])
  };
  gks->io_meta_basic = gkyl_msgpack_map_elem_union(
    sizeof(io_meta_basic_union) / sizeof(io_meta_basic_union[0]), io_meta_basic_union_len,
    io_meta_basic_union, &gks->io_meta_basic_len
  );

  // Metadata for conf-space quantities.
  struct gkyl_msgpack_map_elem io_meta_conf[] = {
    {.key = "value_form", .elem_type = GKYL_MP_STRING, .cval = "modal"},
    {.key = "poly_order", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = app->basis.poly_order},
    {.key = "basis_type", .elem_type = GKYL_MP_STRING, .cval = app->basis.id},
    {.key = "time", .elem_type = GKYL_MP_DOUBLE, .dval = 0.0},
    {.key = "frame", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = 0},
  };
  const struct gkyl_msgpack_map_elem *io_meta_conf_union[] = {
    app->io_meta_basic, io_meta_sprop, io_meta_conf
  };
  int io_meta_conf_union_len[] = {
    app->io_meta_basic_len, sizeof(io_meta_sprop) / sizeof(io_meta_sprop[0]),
    sizeof(io_meta_conf) / sizeof(io_meta_conf[0])
  };
  gks->io_meta_conf = gkyl_msgpack_map_elem_union(
    sizeof(io_meta_conf_union) / sizeof(io_meta_conf_union[0]), io_meta_conf_union_len,
    io_meta_conf_union, &gks->io_meta_conf_len
  );

  // Metadata for phase-space quantities.
  struct gkyl_msgpack_map_elem io_meta_phase[] = {
    {.key = "value_form", .elem_type = GKYL_MP_STRING, .cval = "modal"},
    {.key = "poly_order", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = gks->basis.poly_order},
    {.key = "basis_type", .elem_type = GKYL_MP_STRING, .cval = gks->basis.id},
    {.key = "time", .elem_type = GKYL_MP_DOUBLE, .dval = 0.0},
    {.key = "frame", .elem_type = GKYL_MP_UNSIGNED_INT, .uval = 0},
  };
  const struct gkyl_msgpack_map_elem *io_meta_phase_union[] = {
    app->io_meta_basic, io_meta_sprop, io_meta_phase
  };
  int io_meta_phase_union_len[] = {
    app->io_meta_basic_len, sizeof(io_meta_sprop) / sizeof(io_meta_sprop[0]),
    sizeof(io_meta_phase) / sizeof(io_meta_phase[0])
  };
  gks->io_meta_phase = gkyl_msgpack_map_elem_union(
    sizeof(io_meta_phase_union) / sizeof(io_meta_phase_union[0]), io_meta_phase_union_len,
    io_meta_phase_union, &gks->io_meta_phase_len
  );
}

void
gk_species_init_integrated_mom(struct gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  // Integrated moments requested (M0M1M2PARM2PERP by default), and those the
  // balance diagnostics need.
  int num_integ_moms = gks->info.num_integrated_diag_moments;
  enum gkyl_distribution_moments integ_mom_types[GKYL_F_MOMENT_COUNT];
  for (int m = 0; m < num_integ_moms; m++) {
    integ_mom_types[m] = gks->info.integrated_diag_moments[m];
  }
  if (num_integ_moms == 0) {
    integ_mom_types[num_integ_moms++] = GKYL_F_MOMENT_M0M1M2PARM2PERP;
  }
  gk_species_balance_add_integ_moms(
    &gks->gksbal, GK_SPECIES_BALANCE_TERM_F, &num_integ_moms, integ_mom_types
  );
  gk_integ_moms_init(app, gks, &gks->integ_moms, num_integ_moms, integ_mom_types);

  // Integrated moments of df/dt: all the integrated moments if df/dt
  // diagnostics are requested, otherwise only those the balance needs.
  gks->time_rate_diags = gks->info.time_rate_diagnostics || gks->gksbal.num_diags > 0;
  if (gks->time_rate_diags) {
    int num_fdot_moms = 0;
    enum gkyl_distribution_moments fdot_mom_types[GKYL_F_MOMENT_COUNT];
    if (gks->info.time_rate_diagnostics) {
      for (int m = 0; m < num_integ_moms; m++) {
        fdot_mom_types[num_fdot_moms++] = integ_mom_types[m];
      }
    }
    gk_species_balance_add_fdot_moms(&gks->gksbal, &num_fdot_moms, fdot_mom_types);
    gk_integ_moms_init(app, gks, &gks->fdot_integ_moms, num_fdot_moms, fdot_mom_types);

    gks->fdot_mom_old = gk_integ_moms_alloc_dt(app, &gks->fdot_integ_moms);
    gks->fdot_mom_new = gk_integ_moms_alloc_dt(app, &gks->fdot_integ_moms);
  }
}

void
gk_species_release_integrated_mom(
  const struct gkyl_gyrokinetic_app *app, const struct gk_species *gks
)
{
  gk_integ_moms_release(app, &gks->integ_moms);

  if (gks->time_rate_diags) {
    gk_integ_moms_release_dt(&gks->fdot_integ_moms, gks->fdot_mom_old);
    gk_integ_moms_release_dt(&gks->fdot_integ_moms, gks->fdot_mom_new);
    gk_integ_moms_release(app, &gks->fdot_integ_moms);
  }
}

void
gk_species_init(struct gkyl_gk *inp, struct gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  gks->time_rate_diags = false;
  gks->fdot_mom_old = gks->fdot_mom_new = 0;
  struct gkyl_gyrokinetic_species info = gks->info;
  if (info.is_static && info.scaling.type) {
    fprintf(stderr, "Static species '%s' cannot use a scaling operation.\n", info.name);
    gkyl_exit("Static species must remain unchanged in time.");
  }

  memset(gks, 0, sizeof *gks);

  gks->info = info;
  gks->is_fluid = info.cells[0] == 0;

  if (gks->is_fluid) {
    gk_species_fluid_init(inp, app, gks);
  } else {
    gk_species_kinetic_init(inp, app, gks);
  }
}

void
gk_species_release(const gkyl_gyrokinetic_app *app, const struct gk_species *gks)
{
  if (gks->async_rio) {
    // Release flushes and joins the worker; check both the explicit barrier
    // and the final status so no failed write is silently dropped.
    enum gkyl_array_rio_status flush_status = gk_species_async_flush(gks, "releasing the species");
    enum gkyl_array_rio_status release_status = gkyl_array_rio_async_release(gks->async_rio);
    if (release_status != GKYL_ARRAY_RIO_SUCCESS && flush_status == GKYL_ARRAY_RIO_SUCCESS) {
      fprintf(
        stderr, "gk_species '%s': asynchronous writer release failed: %s.\n", gks->info.name,
        gkyl_array_rio_status_msg(release_status)
      );
    }
    if (flush_status != GKYL_ARRAY_RIO_SUCCESS || release_status != GKYL_ARRAY_RIO_SUCCESS) {
      gkyl_exit("asynchronous .gkyl writes failed before species release");
    }
  }

  gks->release_species_func(app, gks);
}
