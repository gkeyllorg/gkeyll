#include <assert.h>
#include <gkyl_gyrokinetic_priv.h>

// Allocate the reduction buffers and dynvecs, once the moment calculators exist.
static void
gk_integ_moms_alloc(struct gkyl_gyrokinetic_app *app, struct gk_integ_moms *im)
{
  // The components of the moments are stored one after the other in the
  // reduction buffers.
  im->num_mom_all = 0;
  for (int m = 0; m < im->num; m++) {
    im->offset[m] = im->num_mom_all;
    im->num_mom_all += im->ops[m].num_mom;
  }

  im->red_local = gkyl_calloc_hodev(app->use_gpu, im->num_mom_all, sizeof(double));
  im->red_global = gkyl_calloc_hodev(app->use_gpu, im->num_mom_all, sizeof(double));

  im->diag = gkyl_malloc(sizeof(gkyl_dynvec[im->num]));
  for (int m = 0; m < im->num; m++) {
    im->diag[m] = gkyl_dynvec_new(GKYL_DOUBLE, im->ops[m].num_mom);
  }
  im->is_first_write = true;
}

void
gk_integ_moms_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_integ_moms *im, int num,
  const enum gkyl_distribution_moments *types
)
{
  assert(num <= GKYL_F_MOMENT_COUNT);
  *im = (struct gk_integ_moms){};
  im->num = num;
  if (num == 0) {
    return;
  }

  im->ops = gkyl_malloc(sizeof(struct gk_species_moment[num]));
  for (int m = 0; m < num; m++) {
    gk_species_moment_init(app, gks, &im->ops[m], types[m], GKYL_F_MOMENT_WEIGHT_NONE, true);
  }
  gk_integ_moms_alloc(app, im);
}

void
gk_integ_moms_neut_init(
  struct gkyl_gyrokinetic_app *app, struct gk_neut_species *gkns, struct gk_integ_moms *im, int num,
  const enum gkyl_distribution_moments *types
)
{
  assert(num <= GKYL_F_MOMENT_COUNT);
  *im = (struct gk_integ_moms){};
  im->num = num;
  if (num == 0) {
    return;
  }

  im->ops = gkyl_malloc(sizeof(struct gk_species_moment[num]));
  for (int m = 0; m < num; m++) {
    gk_neut_species_moment_init(app, gkns, &im->ops[m], types[m], true);
  }
  gk_integ_moms_alloc(app, im);
}

int
gk_integ_moms_find(const struct gk_integ_moms *im, enum gkyl_distribution_moments type)
{
  for (int m = 0; m < im->num; m++) {
    if (im->ops[m].type == type) {
      return m;
    }
  }
  return -1;
}

void
gk_integ_moms_charged_calc(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, const struct gk_integ_moms *im,
  const struct gkyl_array *fin
)
{
  for (int m = 0; m < im->num; m++) {
    gk_species_moment_calc(app, &im->ops[m], gks->local, app->local, fin);
  }
  app->stat.n_mom += 1;
}

static void
gk_integ_moms_reduce_op_append(
  gkyl_gyrokinetic_app *app, struct gk_integ_moms *im, struct gkyl_array *const *arrs,
  enum gkyl_array_op op, gkyl_dynvec *diag, double tm
)
{
  int num_mom_all = im->num_mom_all;
  // Each reduction writes the components of its moment, at an offset in red_local.
  for (int m = 0; m < im->num; m++) {
    gkyl_array_reduce_range(im->red_local + im->offset[m], arrs[m], op, &app->local);
  }
  gkyl_comm_allreduce(app->comm, GKYL_DOUBLE, GKYL_SUM, num_mom_all, im->red_local, im->red_global);

  double avals_global[num_mom_all];
  if (app->use_gpu) {
    gkyl_cu_memcpy(avals_global, im->red_global, sizeof(double[num_mom_all]), GKYL_CU_MEMCPY_D2H);
  } else {
    memcpy(avals_global, im->red_global, sizeof(double[num_mom_all]));
  }
  for (int m = 0; m < im->num; m++) {
    gkyl_dynvec_append(diag[m], tm, &avals_global[im->offset[m]]);
  }
}

void
gk_integ_moms_reduce_append(
  gkyl_gyrokinetic_app *app, struct gk_integ_moms *im, struct gkyl_array *const *arrs, double tm
)
{
  gk_integ_moms_reduce_op_append(app, im, arrs, GKYL_SUM, im->diag, tm);
}

void
gk_integ_moms_charged_calc_append(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_integ_moms *im,
  const struct gkyl_array *fin, double tm
)
{
  gk_integ_moms_charged_calc(app, gks, im, fin);
  struct gkyl_array *arrs[GKYL_MAX2(im->num, 1)];
  for (int m = 0; m < im->num; m++) {
    arrs[m] = im->ops[m].marr;
  }
  gk_integ_moms_reduce_append(app, im, arrs, tm);
}

struct gkyl_array **
gk_integ_moms_alloc_dt(const gkyl_gyrokinetic_app *app, const struct gk_integ_moms *im)
{
  struct gkyl_array **arrs = gkyl_malloc(sizeof(struct gkyl_array * [im->num]));
  for (int m = 0; m < im->num; m++) {
    const struct gkyl_array *marr = im->ops[m].marr;
    arrs[m] = mkarr(app->use_gpu, marr->ncomp, marr->size);
    gkyl_array_clear(arrs[m], 0.0);
  }
  return arrs;
}

void
gk_integ_moms_clear_dt(
  const struct gk_integ_moms *im, struct gkyl_array **mom_old, struct gkyl_array **mom_new
)
{
  for (int m = 0; m < im->num; m++) {
    gkyl_array_clear(mom_old[m], 0.0);
    gkyl_array_clear(mom_new[m], 0.0);
  }
}

void
gk_integ_moms_release_dt(const struct gk_integ_moms *im, struct gkyl_array **arrs)
{
  for (int m = 0; m < im->num; m++) {
    gkyl_array_release(arrs[m]);
  }
  gkyl_free(arrs);
}

void
gk_integ_moms_save_dt(const struct gk_integ_moms *im, double dt, struct gkyl_array **arrs)
{
  for (int m = 0; m < im->num; m++) {
    gkyl_array_set(arrs[m], 1.0 / dt, im->ops[m].marr);
  }
}

void
gk_integ_moms_calc_rate(
  gkyl_gyrokinetic_app *app, struct gk_integ_moms *im, struct gkyl_array **mom_old,
  struct gkyl_array **mom_new, double tm
)
{
  // Preserve both endpoints so repeated or infrequent diagnostics give the same rate.
  struct gkyl_array *arrs[GKYL_MAX2(im->num, 1)];
  for (int m = 0; m < im->num; m++) {
    arrs[m] = im->ops[m].marr;
    gkyl_array_copy(arrs[m], mom_new[m]);
    gkyl_array_accumulate(arrs[m], -1.0, mom_old[m]);
  }
  if (!im->skip_signed_rate) {
    gk_integ_moms_reduce_append(app, im, arrs, tm);
  }
  if (im->abs_diag) {
    gk_integ_moms_reduce_op_append(app, im, arrs, GKYL_SUM_ABS, im->abs_diag, tm);
  }
}

void
gk_integ_moms_neut_calc(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, const struct gk_integ_moms *im,
  const struct gkyl_array *fin
)
{
  for (int m = 0; m < im->num; m++) {
    gk_neut_species_moment_calc(app, &im->ops[m], gkns->local, app->local, fin);
  }
  app->stat.n_neut_mom += 1;
}

void
gk_integ_moms_neut_calc_append(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_integ_moms *im,
  const struct gkyl_array *fin, double tm
)
{
  gk_integ_moms_neut_calc(app, gkns, im, fin);
  struct gkyl_array *arrs[GKYL_MAX2(im->num, 1)];
  for (int m = 0; m < im->num; m++) {
    arrs[m] = im->ops[m].marr;
  }
  gk_integ_moms_reduce_append(app, im, arrs, tm);
}

static void
gk_integ_moms_write_meta(
  gkyl_gyrokinetic_app *app, const char *name, int num_meta,
  const struct gkyl_msgpack_map_elem *meta, struct gk_integ_moms *im, const char *tag,
  const char *description, const char *columns, gkyl_dynvec *diag, bool *is_first_write
)
{
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  for (int m = 0; m < im->num; m++) {
    if (rank == 0) {
      // File named after the moment, e.g. <name>-<species>_integrated_M0.gkyl.
      const char *fmt = "%s-%s_%sintegrated_%s.gkyl";
      const char *mom_name = gkyl_distribution_moments_strs[im->ops[m].type];
      int sz = gkyl_calc_strlen(fmt, app->name, name, tag, mom_name);
      char fileNm[sz + 1]; // ensures no buffer overflow
      snprintf(fileNm, sizeof fileNm, fmt, app->name, name, tag, mom_name);

      if (*is_first_write || !gkyl_check_file_exists(fileNm)) {
        struct gkyl_msgpack_map_elem io_meta_desc[] = {
          {.key = "Description", .elem_type = GKYL_MP_STRING, .cval = description},
          {.key = "Columns", .elem_type = GKYL_MP_STRING, .cval = columns},
        };
        int io_meta_len[] = {num_meta, app->gk_geom->io_meta_basic_len, columns ? 2 : 1};
        const struct gkyl_msgpack_map_elem *io_meta[] = {
          meta, app->gk_geom->io_meta_basic, io_meta_desc
        };
        struct gkyl_msgpack_data *mt =
          gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

        gkyl_dynvec_write_wmeta(diag[m], fileNm, mt);
        gkyl_msgpack_data_release(mt);
      } else {
        gkyl_dynvec_awrite(diag[m], fileNm);
      }
    }
    gkyl_dynvec_clear(diag[m]);
  }
  *is_first_write = false;
}

void
gk_integ_moms_charged_write(
  gkyl_gyrokinetic_app *app, const struct gk_species *gks, struct gk_integ_moms *im,
  const char *tag, const char *description
)
{
  if (!im->skip_signed_rate) {
    gk_integ_moms_write_meta(
      app, gks->info.name, gks->io_meta_basic_len, gks->io_meta_basic, im, tag, description, 0,
      im->diag, &im->is_first_write
    );
    app->stat.n_diag_io += im->num;
  }
  if (im->abs_diag) {
    gk_integ_moms_write_meta(
      app, gks->info.name, gks->io_meta_basic_len, gks->io_meta_basic, im, "fdot_abs_",
      "Volume integral of absolute cell moments of the time rate of change.", 0, im->abs_diag,
      &im->is_first_abs_write
    );
    app->stat.n_diag_io += im->num;
  }
}

void
gk_integ_moms_neut_write(
  gkyl_gyrokinetic_app *app, const struct gk_neut_species *gkns, struct gk_integ_moms *im,
  const char *tag, const char *description
)
{
  // Fluid neutrals retain their native mass, momentum and energy components.
  const char *columns = gkns->is_fluid ? "mass, momentum, flow_energy, thermal_energy" :
                                         "M0, M1, M2";
  gk_integ_moms_write_meta(
    app, gkns->info.name, gkns->io_meta_basic_len, gkns->io_meta_basic, im, tag, description,
    columns, im->diag, &im->is_first_write
  );
  app->stat.n_neut_diag_io += im->num;
}

void
gk_integ_moms_release(const struct gkyl_gyrokinetic_app *app, const struct gk_integ_moms *im)
{
  if (im->num == 0) {
    return;
  }

  for (int m = 0; m < im->num; m++) {
    gk_species_moment_release(app, &im->ops[m]);
    gkyl_dynvec_release(im->diag[m]);
  }
  if (im->abs_diag) {
    for (int m = 0; m < im->num; ++m) {
      gkyl_dynvec_release(im->abs_diag[m]);
    }
    gkyl_free(im->abs_diag);
  }
  gkyl_free(im->ops);
  gkyl_free(im->diag);
  gkyl_free_hodev(app->use_gpu, im->red_local);
  gkyl_free_hodev(app->use_gpu, im->red_global);
}
