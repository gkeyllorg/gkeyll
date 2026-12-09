#include <assert.h>
#include <gkyl_gyrokinetic_priv.h>

static struct gkyl_gk_maxwellian_proj_on_basis *
gk_species_lte_ensure_proj_max(
  const struct gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_lte *lte
)
{
  if (!lte->proj_max) {
    struct gkyl_gk_maxwellian_proj_on_basis_inp inp_proj = {
      .phase_grid = &species->grid,
      .conf_basis = &app->basis,
      .phase_basis = &species->basis,
      .conf_range = &app->local,
      .conf_range_ext = &app->local_ext,
      .vel_range = &species->local_vel,
      .gk_geom = app->gk_geom,
      .vel_map = species->vel_map,
      .mass = species->info.mass,
      .use_gpu = app->use_gpu,
    };
    lte->proj_max = gkyl_gk_maxwellian_proj_on_basis_inew(&inp_proj);
  }
  return lte->proj_max;
}

void
gk_species_lte_init(
  struct gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_lte *lte,
  struct correct_all_moms_inp corr_inp
)
{
  // Allocate moments needed for Maxwellian (LTE=local thermodynamic equilibrium) update.
  gk_species_moment_init(
    app, gks, &lte->moms, GKYL_F_MOMENT_MAXWELLIAN, GKYL_F_MOMENT_WEIGHT_NONE, false
  );

  // proj_max and f_lte are allocated lazily (or at the end of app_new_solver if in use during
  // time stepping) so pure-LBO / unused-LTE species do not spike app_new peak GPU memory.
  lte->proj_max = 0;

  lte->correct_all_moms = corr_inp.correct_all_moms;
  int max_iter = corr_inp.max_iter > 0 ? corr_inp.max_iter : 50;
  double iter_eps = corr_inp.iter_eps > 0 ? corr_inp.iter_eps : 1e-10;
  bool use_last_converged = corr_inp.use_last_converged;

  if (lte->correct_all_moms) {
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
      .max_iter = max_iter,
      .eps = iter_eps,
      .use_last_converged = use_last_converged,
      .use_gpu = app->use_gpu,
    };
    lte->n_iter = 0; // Total number of iterations from correcting moments.
    lte->num_corr = 0; // Total number of times the correction updater is called.
    lte->corr_max = gkyl_gk_maxwellian_correct_inew(&inp_corr);

    lte->corr_stat = gkyl_dynvec_new(GKYL_DOUBLE, 5);
    lte->is_first_corr_status_write_call = true;
  }

  lte->f_lte = 0;
}

struct gkyl_array *
gk_species_lte_f_lte(
  const struct gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_lte *lte
)
{
  if (!lte->f_lte) {
    gkyl_gyrokinetic_app_cout(
      app, stderr,
      "gyrokinetic: species %s uses f_lte after it was reclaimed; allocating it again. A use "
      "during time stepping belongs in gk_species_lte_f_lte_in_use; an init-time use outside "
      "the initial-condition and restart steps must call gk_species_lte_acquire first.\n",
      species->info.name
    );
    lte->f_lte = mkarr(app->use_gpu, species->basis.num_basis, species->local_ext.volume);
  }
  return lte->f_lte;
}

void
gk_species_lte_acquire(const struct gkyl_gyrokinetic_app *app, struct gk_species *species)
{
  // Fluid species have no f_lte.
  if (!species->is_fluid && !species->lte.f_lte) {
    species->lte.f_lte = mkarr(app->use_gpu, species->basis.num_basis, species->local_ext.volume);
  }
}

// Whether an operator evaluated during time stepping uses the species' f_lte: user-input damping,
// adaptive sources, BGK collisions, BGK sources (the species' own and EIRENE's), and reactions
// that project a Maxwellian into this species' f_lte.
static bool
gk_species_lte_f_lte_in_use(const struct gkyl_gyrokinetic_app *app, const struct gk_species *species)
{
  bool in_use = species->damping.type == GKYL_GK_DAMPING_USER_INPUT ||
                species->info.source.num_adapt_sources > 0 ||
                species->bgk.collision_id == GKYL_BGK_COLLISIONS ||
                species->bgk_src.source_bgk_id != GKYL_NO_SOURCE_BGK;
  for (int i = 0; i < app->eirene->info.num_coupling_species; ++i) {
    in_use = in_use || app->eirene->coupling_species[i] == species;
  }
  for (int i = 0; i < app->num_species; ++i) {
    const struct gk_species *s = &app->species[i];
    in_use = in_use || gk_species_react_uses_f_lte(app, s, &s->react, species) ||
             gk_species_react_uses_f_lte(app, s, &s->react_neut, species);
  }
  return in_use;
}

void
gk_species_lte_acquire_if_in_use(const struct gkyl_gyrokinetic_app *app, struct gk_species *species)
{
  // Fluid species have no f_lte. Must be called only after all species, reactions, and EIRENE
  // have finished initializing.
  if (!species->is_fluid && gk_species_lte_f_lte_in_use(app, species)) {
    gk_species_lte_acquire(app, species);
    gk_species_lte_ensure_proj_max(app, species, &species->lte);
  }
}

void
gk_species_lte_reclaim(const struct gkyl_gyrokinetic_app *app, struct gk_species *species)
{
  // Fluid species have no f_lte.
  if (!species->is_fluid && !gk_species_lte_f_lte_in_use(app, species)) {
    gkyl_array_release(species->lte.f_lte);
    species->lte.f_lte = 0;
    gkyl_gk_maxwellian_proj_on_basis_release(species->lte.proj_max);
    species->lte.proj_max = 0;
  }
}

// Compute f_lte from input Maxwellian (LTE=local thermodynamic equilibrium) moments
struct gkyl_array *
gk_species_lte_from_moms(
  gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_lte *lte,
  const struct gkyl_array *moms_lte
)
{
  struct timespec wst = gkyl_wall_clock();

  struct gkyl_array *f_lte = gk_species_lte_f_lte(app, species, lte);
  gkyl_array_clear(f_lte, 0.0);

  // Project the Maxwellian distribution function to obtain f_lte.
  // Projection routine also corrects the density of the projected distribution function.
  gkyl_gk_maxwellian_proj_on_basis_advance(
    gk_species_lte_ensure_proj_max(app, species, lte), &species->local, &app->local, moms_lte,
    false, f_lte
  );

  // Correct all the moments of the projected Maxwellian distribution function.
  if (lte->correct_all_moms) {
    struct gkyl_gk_maxwellian_correct_status status_corr;
    status_corr = gkyl_gk_maxwellian_correct_all_moments(
      lte->corr_max, f_lte, moms_lte, &species->local, &app->local
    );
    double corr_vec[5] = {0.0};
    corr_vec[0] = status_corr.num_iter;
    corr_vec[1] = status_corr.iter_converged;
    corr_vec[2] = status_corr.error[0];
    corr_vec[3] = status_corr.error[1];
    corr_vec[4] = status_corr.error[2];
    double corr_vec_global[5] = {0.0};
    gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MAX, 5, corr_vec, corr_vec_global);
    gkyl_dynvec_append(lte->corr_stat, app->tcurr, corr_vec_global);

    lte->n_iter += status_corr.num_iter;
    lte->num_corr += 1;
  }

  app->stat.species_lte_tm += gkyl_time_diff_now_sec(wst);
  return f_lte;
}

void
gk_species_lte(
  gkyl_gyrokinetic_app *app, const struct gk_species *species, struct gk_lte *lte,
  const struct gkyl_array *fin
)
{
  struct timespec wst = gkyl_wall_clock();
  // Compute needed Maxwellian moments (J*n, u_par, T/m).
  gk_species_moment_calc(app, &lte->moms, species->local, app->local, fin);

  // Divide out the Jacobian from the density.
  gkyl_dg_div_op_range(
    lte->moms.mem_geo, &app->basis, 0, lte->moms.marr, 0, lte->moms.marr, 0,
    app->gk_geom->geo_int.jacobgeo, &app->local
  );
  app->stat.species_lte_tm += gkyl_time_diff_now_sec(wst);

  gk_species_lte_from_moms(app, species, lte, lte->moms.marr);
}

void
gk_species_lte_write_max_corr_status(gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  if (gks->lte.correct_all_moms) {
    struct timespec wst = gkyl_wall_clock();

    int rank;
    gkyl_comm_get_rank(app->comm, &rank);
    if (rank == 0) {
      // Write out correction status.
      const char *fmt = "%s-%s_lte_%s.gkyl";
      int sz = gkyl_calc_strlen(fmt, app->name, gks->info.name, "corr_max_stat");
      char fileNm[sz + 1]; // ensures no buffer overflow
      snprintf(fileNm, sizeof fileNm, fmt, app->name, gks->info.name, "corr_max_stat");

      if (gks->lte.is_first_corr_status_write_call) {
        // Write to a new file (this ensure previous output is removed).
        struct gkyl_msgpack_map_elem io_meta_phi[] = {
          {
            .key = "Description",
            .elem_type = GKYL_MP_STRING,
            .cval = "Statistics on the Maxwellian correction.",
          },
        };
        int io_meta_len[] = {gks->io_meta_basic_len, app->gk_geom->io_meta_basic_len, 1};
        const struct gkyl_msgpack_map_elem *io_meta[] = {
          gks->io_meta_basic, app->gk_geom->io_meta_basic, io_meta_phi
        };
        struct gkyl_msgpack_data *mt =
          gkyl_msgpack_create_union(sizeof(io_meta_len) / sizeof(int), io_meta_len, io_meta);

        gkyl_dynvec_write_wmeta(gks->lte.corr_stat, fileNm, mt);
        gks->lte.is_first_corr_status_write_call = false;
        gkyl_msgpack_data_release(mt);
      } else {
        // Append to existing file.
        gkyl_dynvec_awrite(gks->lte.corr_stat, fileNm);
      }
    }
    gkyl_dynvec_clear(gks->lte.corr_stat);

    app->stat.species_diag_io_tm += gkyl_time_diff_now_sec(wst);
    app->stat.n_diag_io += 1;
  }
}

void
gk_species_lte_release(const struct gkyl_gyrokinetic_app *app, const struct gk_lte *lte)
{
  gkyl_array_release(lte->f_lte);

  gk_species_moment_release(app, &lte->moms);

  gkyl_gk_maxwellian_proj_on_basis_release(lte->proj_max);
  if (lte->correct_all_moms) {
    gkyl_gk_maxwellian_correct_release(lte->corr_max);
    gkyl_dynvec_release(lte->corr_stat);
  }
}
