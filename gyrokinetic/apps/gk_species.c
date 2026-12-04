#include <gkyl_gk_species_priv.h>
#include <mpack.h>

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

  status = gkyl_comm_array_read(gks->comm, &gks->grid, &gks->local, gks->f_host, fname);
  if (status == GKYL_ARRAY_RIO_SUCCESS && app->use_gpu) {
    gkyl_array_copy(gks->f, gks->f_host);
  }

  return status;
}

void
gk_species_file_import_init(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gkyl_gyrokinetic_ic_import inp
)
{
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
  const struct gkyl_array *fbar_in, struct gkyl_array *rhs, struct gkyl_array **bflux_moms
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
  gkyl_eval_on_nodes_advance(wall->projector, tm, &app->local_ext, wall->phi_host);
  if (app->use_gpu) {
    gkyl_array_copy(wall->phi, wall->phi_host);
  }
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
    if (app->use_gpu) {
      wall->phi_host = mkarr(false, wall->phi->ncomp, wall->phi->size);
    }

    wall->projector =
      gkyl_eval_on_nodes_new(&app->grid, &app->basis, 1, bc->aux_profile, bc->aux_ctx);
    wall->advance_func = gk_species_phi_wall_advance_enabled;
    gk_species_phi_wall_advance(app, wall, 0.0);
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
  if (wall->projector) {
    gkyl_eval_on_nodes_release(wall->projector);
    if (app->use_gpu) {
      gkyl_array_release(wall->phi_host);
    }
  }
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
  gkyl_array_accumulate(gkyl_array_scale(out, dt), 1.0, inp);
}

void
gk_species_step_f_static(struct gkyl_array *out, double dt, const struct gkyl_array *inp)
{
  // do nothing
}

void
gk_species_combine_dynamic(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, const struct gkyl_range *rng
)
{
  gkyl_array_accumulate_range(gkyl_array_set_range(out, c1, arr1, rng), c2, arr2, rng);
}

void
gk_species_combine_static(
  struct gkyl_array *out, double c1, const struct gkyl_array *arr1, double c2,
  const struct gkyl_array *arr2, const struct gkyl_range *rng
)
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

  // copy data from device to host before writing it out
  if (app->use_gpu) {
    gkyl_array_copy(gks->f_host, gks->f);
  }
  gkyl_comm_array_write(gks->comm, &gks->grid, &gks->local, mt, gks->f_host, fileNm);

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
  if (!gks->info.is_static && gks->time_rate_diagnostics[GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT]) {
    // The matching RHS is produced by stage 1 of the next RK step. Queue its
    // metadata so it can be written before the forward-Euler update overwrites it.
    gks->fdot_io_pending = true;
    gks->fdot_io_tm = tm;
    gks->fdot_io_frame = frame;
  }
}

void
gk_species_write_fdot(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, const struct gkyl_array *fdot
)
{
  if (!gks->fdot_io_pending) {
    return;
  }

  struct timespec wst = gkyl_wall_clock();

  gkyl_msgpack_map_elem_set_double(
    gks->io_meta_phase_len, gks->io_meta_phase, "time", gks->fdot_io_tm
  );
  gkyl_msgpack_map_elem_set_uint(
    gks->io_meta_phase_len, gks->io_meta_phase, "frame", gks->fdot_io_frame
  );

  struct gkyl_msgpack_map_elem io_meta_fdot[] = {
    {
      .key = "Description",
      .elem_type = GKYL_MP_STRING,
      .cval = "Explicit SSP-RK3 stage-1 time rate of change of the distribution function.",
    },
  };
  int io_meta_len[] = {gks->io_meta_phase_len, app->gk_geom->io_meta_basic_len, 1};
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    gks->io_meta_phase, app->gk_geom->io_meta_basic, io_meta_fdot
  };
  struct gkyl_msgpack_data *mt =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

  const char *fmt = "%s-%s_fdot_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, gks->info.name, gks->fdot_io_frame);
  char fileNm[sz + 1]; // Ensures no buffer overflow.
  snprintf(fileNm, sizeof fileNm, fmt, app->name, gks->info.name, gks->fdot_io_frame);

  const struct gkyl_array *fdot_host = fdot;
  if (app->use_gpu) {
    gkyl_array_copy(gks->f_host, fdot);
    fdot_host = gks->f_host;
  }
  gkyl_comm_array_write(gks->comm, &gks->grid, &gks->local, mt, fdot_host, fileNm);

  gks->fdot_io_pending = false;
  gkyl_msgpack_data_release(mt);
  app->stat.species_diag_io_tm += gkyl_time_diff_now_sec(wst);
  app->stat.n_diag_io += 1;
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
  gkyl_array_copy(gks->cflrate_ho, gks->cflrate);
  gkyl_comm_array_write(gks->comm, &gks->grid, &gks->local, mt, gks->cflrate_ho, fileNm);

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
    if (app->use_gpu) {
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

    gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, gks->moms[m].marr_host, fileNm);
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
  gks->fdot_mom_ready = fdot_integ_mom == gks->fdot_mom_new;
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

  if (gks->fbardot_mom_old && gks->damping.type == GKYL_GK_DAMPING_LOW_PASS_FILTER) {
    gk_integ_moms_calc_rate(
      app, &gks->fbardot_integ_moms, gks->fbardot_mom_old, gks->fbardot_mom_new, tm
    );
  }
  if (!gks->is_fluid && gks->info.frequency_diagnostics) {
    gk_species_frequencies_calc(app, gks, tm);
  }

  if (gks->time_rate_diags &&
      (!gks->fdot_integ_moms.skip_signed_rate || gks->fdot_integ_moms.abs_diag)) {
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
  if (gks->fbardot_mom_old) {
    gk_integ_moms_charged_write(
      app, gks, &gks->fbardot_integ_moms, "fbardot_",
      "Volume integrated moments of time rate of change of the low-pass-filtered distribution."
    );
  }
  if (!gks->is_fluid && gks->info.frequency_diagnostics) {
    gk_species_frequencies_write(app, gks);
  }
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
gk_species_init_fbar_diagnostics(gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  if (gks->time_rate_diagnostics[GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_INTEGRATED_MOMENTS] &&
      !gks->info.is_static && gks->damping.type == GKYL_GK_DAMPING_LOW_PASS_FILTER &&
      !gks->fbardot_mom_old) {
    enum gkyl_distribution_moments types[GKYL_F_MOMENT_COUNT];
    for (int m = 0; m < gks->integ_moms.num; m++) {
      types[m] = gks->integ_moms.ops[m].type;
    }
    gk_integ_moms_init(app, gks, &gks->fbardot_integ_moms, gks->integ_moms.num, types);
    gks->fbardot_mom_old = gk_integ_moms_alloc_dt(app, &gks->fbardot_integ_moms);
    gks->fbardot_mom_new = gk_integ_moms_alloc_dt(app, &gks->fbardot_integ_moms);
  }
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
  gks->combine_func = gk_species_combine_static;
  gks->copy_func = gk_species_copy_range_static;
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
    gks->fdot_mom_ready = false;
  }
  if (gks->fbardot_mom_old) {
    gk_integ_moms_clear_dt(&gks->fbardot_integ_moms, gks->fbardot_mom_old, gks->fbardot_mom_new);
  }
  if (gks->info.init_from_file.type == 0) {
    gk_species_projection_calc(app, gks, &gks->proj_init, gks->f, t0);
  }

  // Initialize fbar for low-pass filter damping
  gk_species_damping_set_fbar_to_f(gks, &gks->damping, gks->f);

  // We are pre-computing source for now as it is time-independent.
  gk_species_source_calc(app, gks, &gks->src, gks->lte.f_lte, t0);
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
  const struct gkyl_array *fbar_in, struct gkyl_array *rhs, struct gkyl_array **bflux_moms
)
{
  return species->rhs_func(app, species, fin, fbar_in, rhs, bflux_moms);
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
gk_species_combine(
  struct gk_species *species, struct gkyl_array *out, double c1, const struct gkyl_array *arr1,
  double c2, const struct gkyl_array *arr2, const struct gkyl_range *rng
)
{
  species->combine_func(out, c1, arr1, c2, arr2, rng);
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
gk_species_apply_bc(
  gkyl_gyrokinetic_app *app, struct gk_species *species, double tm, struct gkyl_array *f
)
{
  species->bc_func(app, species, tm, f);
}

void
gk_species_n_iter_corr(gkyl_gyrokinetic_app *app, const struct gk_species *gks, int sidx)
{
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

static void
gk_species_write_one_fdot_mom(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, const struct gk_species_moment *mom, double tm,
  int frame, const char *fdot_name, const char *description
)
{
  struct timespec wst = gkyl_wall_clock();

  gkyl_msgpack_map_elem_set_double(gks->io_meta_conf_len, gks->io_meta_conf, "time", tm);
  gkyl_msgpack_map_elem_set_uint(gks->io_meta_conf_len, gks->io_meta_conf, "frame", frame);

  const char *mom_name = gkyl_distribution_moments_strs[mom->type];

  struct gkyl_msgpack_map_elem io_meta_conf[gks->io_meta_conf_len];
  memcpy(io_meta_conf, gks->io_meta_conf, sizeof io_meta_conf);
  gkyl_msgpack_map_elem_set_uint(gks->io_meta_conf_len, io_meta_conf, "poly_order", 0);
  struct gkyl_msgpack_map_elem io_meta_fdot_mom[] = {
    {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = (char *)description},
  };
  int io_meta_len[] = {
    gks->io_meta_conf_len, app->gk_geom->io_meta_basic_len,
    sizeof(io_meta_fdot_mom) / sizeof(io_meta_fdot_mom[0])
  };
  const struct gkyl_msgpack_map_elem *io_meta[] = {
    io_meta_conf, app->gk_geom->io_meta_basic, io_meta_fdot_mom
  };
  struct gkyl_msgpack_data *mt =
    gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

  const char *fmt = "%s-%s_%s_%s_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, gks->info.name, fdot_name, mom_name, frame);
  char fileNm[sz + 1]; // Ensures no buffer overflow.
  snprintf(fileNm, sizeof fileNm, fmt, app->name, gks->info.name, fdot_name, mom_name, frame);

  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, mom->marr_host, fileNm);

  gkyl_msgpack_data_release(mt);
  app->stat.species_diag_io_tm += gkyl_time_diff_now_sec(wst);
  app->stat.n_diag_io += 1;
}

static void
gk_species_write_fdot_moms(gkyl_gyrokinetic_app *app, struct gk_species *gks, double tm, int frame)
{
  bool signed_moms = gks->time_rate_diagnostics[GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_MOMENTS];
  bool abs_moms = gks->time_rate_diagnostics[GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_ABS_MOMENTS];
  if (!gks->fdot_mom_ready || !(signed_moms || abs_moms)) {
    return;
  }
  // Convert a cell integral to the orthonormal p0 coefficient of its cell average.
  double scale = 1.0;
  for (int d = 0; d < app->cdim; ++d) {
    scale *= sqrt(2.0) / app->grid.dx[d];
  }
  for (int m = 0; m < gks->fdot_integ_moms.num; ++m) {
    struct gk_species_moment *mom = &gks->fdot_integ_moms.ops[m];
    gkyl_array_copy(mom->marr, gks->fdot_mom_new[m]);
    gkyl_array_accumulate(mom->marr, -1.0, gks->fdot_mom_old[m]);
    if (app->use_gpu) {
      gkyl_array_copy(mom->marr_host, mom->marr);
    }
    gkyl_array_scale(mom->marr_host, scale);
    if (signed_moms) {
      gk_species_write_one_fdot_mom(
        app, gks, mom, tm, frame, "fdot",
        "Cell averages of Jacobian-weighted moments of (f_new-f_old)/dt (p0 DG coefficients)."
      );
    }
    if (abs_moms) {
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &app->local);
      while (gkyl_range_iter_next(&iter)) {
        double *val = gkyl_array_fetch(mom->marr_host, gkyl_range_idx(&app->local, iter.idx));
        for (int k = 0; k < mom->num_mom; ++k) {
          val[k] = fabs(val[k]);
        }
      }
      gk_species_write_one_fdot_mom(
        app, gks, mom, tm, frame, "fdot_abs",
        "Absolute cell averages of Jacobian-weighted moments of (f_new-f_old)/dt (p0 DG coefficients)."
      );
    }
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
  gk_species_write_fdot_moms(app, gks, tm, frame);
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
  bool rate_moments =
    gks->time_rate_diagnostics[GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_INTEGRATED_MOMENTS] ||
    gks->time_rate_diagnostics[GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_ABS_INTEGRATED_MOMENTS] ||
    gks->time_rate_diagnostics[GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_MOMENTS] ||
    gks->time_rate_diagnostics[GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_ABS_MOMENTS];
  gks->time_rate_diags = rate_moments || gks->gksbal.num_diags > 0;
  if (gks->time_rate_diags) {
    int num_fdot_moms = 0;
    enum gkyl_distribution_moments fdot_mom_types[GKYL_F_MOMENT_COUNT];
    if (rate_moments) {
      for (int m = 0; m < num_integ_moms; m++) {
        fdot_mom_types[num_fdot_moms++] = integ_mom_types[m];
      }
    }
    gk_species_balance_add_fdot_moms(&gks->gksbal, &num_fdot_moms, fdot_mom_types);
    gk_integ_moms_init(app, gks, &gks->fdot_integ_moms, num_fdot_moms, fdot_mom_types);

    struct gk_integ_moms *im = &gks->fdot_integ_moms;
    im->skip_signed_rate =
      !gks->time_rate_diagnostics[GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_INTEGRATED_MOMENTS] &&
      gks->gksbal.num_diags == 0;
    if (gks->time_rate_diagnostics[GKYL_GK_TIME_RATE_DIAGNOSTIC_FDOT_ABS_INTEGRATED_MOMENTS]) {
      im->abs_diag = gkyl_malloc(sizeof(gkyl_dynvec) * im->num);
      for (int m = 0; m < im->num; ++m) {
        im->abs_diag[m] = gkyl_dynvec_new(GKYL_DOUBLE, im->ops[m].num_mom);
      }
      im->is_first_abs_write = true;
    }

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
  gks->fbardot_mom_old = gks->fbardot_mom_new = 0;
  gks->time_rate_diags = false;
  gks->fdot_mom_old = gks->fdot_mom_new = 0;
  struct gkyl_gyrokinetic_species info = gks->info;
  if (info.is_static && info.scaling.type) {
    fprintf(stderr, "Static species '%s' cannot use a scaling operation.\n", info.name);
    gkyl_exit("Static species must remain unchanged in time.");
  }

  memset(gks, 0, sizeof *gks);

  gks->info = info;
  assert(
    info.num_time_rate_diagnostics >= 0 &&
    info.num_time_rate_diagnostics <= GKYL_GK_TIME_RATE_DIAGNOSTIC_NUM
  );
  for (int d = 0; d < info.num_time_rate_diagnostics; ++d) {
    enum gkyl_gyrokinetic_time_rate_diagnostic diag = info.time_rate_diagnostics[d];
    assert(diag >= 0 && diag < GKYL_GK_TIME_RATE_DIAGNOSTIC_NUM);
    gks->time_rate_diagnostics[diag] = true;
  }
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
  gks->release_species_func(app, gks);
}
