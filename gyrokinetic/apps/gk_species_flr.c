#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_bin_ops.h>
#include <gkyl_gk_species_priv.h>
#include <gkyl_gyrokinetic_priv.h>

#include <assert.h>
#include <math.h>

// Finite Larmor radius (FLR) model of a species, chosen in the field input:
// - none: nothing is gyroaveraged.
// - Pade of each mu cell: fields and moments are gyroaveraged in each mu cell with the Pade
//   approximant (1 - div_perp((rho_j^2/4) grad_perp))^{-1}, rho_j being the gyroradius at the
//   middle of the mu cell (Ishizawa et al., Phys. Plasmas 26, 082301 (2019)).

static void
gk_species_flr_hamil_mu_independent(gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  // The Hamiltonian uses the gyroaveraged potential.
  gks->hamil_phi = gkyl_array_acquire(gks->gyro_phi);
  gks->hamil_num_mu = 1;
}

/** No FLR effects. **/

static void
gk_species_flr_none_gyroaverage_field(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *field_in, struct gkyl_array *field_mu
)
{
}

static void
gk_species_flr_none_gyroaverage_mom(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gk_species_moment *mom, const struct gkyl_array *fin, struct gkyl_array *mom_gyroavg
)
{
}

static void
gk_species_flr_none_gyroaverage_phi(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *phi, struct gkyl_array *phi_mu, struct gkyl_array *phi_avg
)
{
}

static void
gk_species_flr_none_correct_density(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *target
)
{
  // Scale f so its density is the target.
  struct gkyl_dg_bin_op_mem *div_mem =
    app->use_gpu ? gkyl_dg_bin_op_mem_cu_dev_new(app->local.volume, app->basis.num_basis) :
                   gkyl_dg_bin_op_mem_new(app->local.volume, app->basis.num_basis);
  struct gkyl_array *den_mod = mkarr(app->use_gpu, app->basis.num_basis, app->local_ext.volume);

  gk_species_moment_calc(app, &gks->m0, gks->local, app->local, gks->f);
  gkyl_dg_div_op_range(div_mem, &app->basis, 0, den_mod, 0, target, 0, gks->m0.marr, &app->local);
  gkyl_dg_mul_conf_phase_op_range(
    &app->basis, &gks->basis, gks->f, den_mod, gks->f, &app->local_ext, &gks->local_ext
  );

  gkyl_array_release(den_mod);
  gkyl_dg_bin_op_mem_release(div_mem);
}

static void
gk_species_flr_none_use_background(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *f0
)
{
}

static void
gk_species_flr_none_release(const gkyl_gyrokinetic_app *app, const struct gk_species *gks)
{
}

static void
gk_species_flr_none_new(gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  // The gyroaveraged potential and density are the potential and the density.
  gks->gyro_phi = gkyl_array_acquire(app->field->phi_smooth);
  gks->m0_gyroavg = gkyl_array_acquire(gks->m0.marr);
  gk_species_flr_hamil_mu_independent(app, gks);

  gks->flr.gyroaverage_phi_func = gk_species_flr_none_gyroaverage_phi;
  gks->flr.gyroaverage_apar_func = gk_species_flr_none_gyroaverage_field;
  gks->flr.gyroaverage_apardot_func = gk_species_flr_none_gyroaverage_field;
  gks->flr.gyroaverage_mom_func = gk_species_flr_none_gyroaverage_mom;
  gks->flr.correct_density_func = gk_species_flr_none_correct_density;
  gks->flr.use_background_func = gk_species_flr_none_use_background;
  gks->flr.release_func = gk_species_flr_none_release;
}

/** Pade approximant of the gyroaverage with the gyroradius of each mu cell. **/

static void
gk_species_flr_pade_mu_solve(
  struct gkyl_fem_poisson_perp *op, struct gkyl_array *rhs, struct gkyl_array *out
)
{
  // Solve the gyroaverage equation of a mu cell.
  gkyl_fem_poisson_perp_set_rhs(op, rhs);
  gkyl_fem_poisson_perp_solve(op, out);
}

static void
gk_species_flr_pade_mu_nodes(const struct gk_species *gks, int num_mu, double *mu_node)
{
  // The gyroaveraging is computed at the middle of the cell in perpendicular
  // velocity, mu_j = ((sqrt(mu_lower) + sqrt(mu_upper))/2)^2. Better than using cell center.
  const struct gkyl_velocity_map *gvm = gks->vel_map;
  int vmap_num_basis = gvm->vmap_basis_ho.num_basis;
  for (int j = 0; j < num_mu; j++) {
    int vidx[] = {gks->local_vel.lower[0], gks->local_vel.lower[1] + j};
    const double *vmap_d = gkyl_array_cfetch(gvm->vmap_ho, gkyl_range_idx(&gvm->local_vel, vidx));
    const double *mu_map_d = &vmap_d[vmap_num_basis];
    double cell_lo = -1.0, cell_up = 1.0;
    double mu_lower = fmax(0.0, gvm->vmap_basis_ho.eval_expand(&cell_lo, mu_map_d));
    double mu_upper = gvm->vmap_basis_ho.eval_expand(&cell_up, mu_map_d);
    mu_node[j] = pow(0.5 * (sqrt(mu_lower) + sqrt(mu_upper)), 2.0);
  }
}

static void
gk_species_flr_pade_mu_smooth_none(gkyl_gyrokinetic_app *app, struct gkyl_array *arr)
{
}

static void
gk_species_flr_pade_mu_smooth_rho(gkyl_gyrokinetic_app *app, struct gkyl_array *arr)
{
  // Smooth along z like the charge density.
  app->field->fem_projection_par_rho_func(app, app->field, arr, arr);
}

static void
gk_species_flr_pade_mu_gyroaverage_field(
  gkyl_gyrokinetic_app *app, struct gk_species_flr *flr, gk_species_flr_smooth_func smooth_func,
  const struct gkyl_array *field_in, struct gkyl_array *field_mu
)
{
  // Gyroaverage a field in each mu cell, and smooth the results along z with smooth_func.
  struct timespec wst = gkyl_wall_clock();
  struct gk_species_flr_pade_mu *pm = &flr->pade_mu;
  int num_basis = app->basis.num_basis;
  gkyl_dg_mul_op_range(
    &app->basis, 0, pm->buff, 0, app->gk_geom->geo_int.jacobgeo, 0, field_in, &app->local
  );
  for (int j = 0; j < pm->num_mu; j++) {
    gk_species_flr_pade_mu_solve(pm->ops[j], pm->buff, pm->buff_gyroavg);
    smooth_func(app, pm->buff_gyroavg);
    gkyl_array_set_offset(field_mu, 1.0, pm->buff_gyroavg, j * num_basis);
  }
  app->stat.species_gyroavg_tm += gkyl_time_diff_now_sec(wst);
}

static void
gk_species_flr_pade_mu_gyroaverage_apar(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *apar, struct gkyl_array *apar_mu
)
{
  // A_parallel has to be continuous along z.
  gk_species_flr_pade_mu_gyroaverage_field(
    app, flr, gk_species_flr_pade_mu_smooth_rho, apar, apar_mu
  );
}

static void
gk_species_flr_pade_mu_gyroaverage_apardot(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *apardot, struct gkyl_array *apardot_mu
)
{
  // dApar/dt is not smoothed, like the particle flow it is paired with in the energy balance.
  gk_species_flr_pade_mu_gyroaverage_field(
    app, flr, gk_species_flr_pade_mu_smooth_none, apardot, apardot_mu
  );
}

static void
gk_species_flr_pade_mu_offset_none(
  gkyl_gyrokinetic_app *app, struct gk_species_flr_pade_mu_mom *pmom, const struct gkyl_array *mom,
  struct gkyl_array *mom_gyroavg
)
{
}

static void
gk_species_flr_pade_mu_offset_subtract(
  gkyl_gyrokinetic_app *app, struct gk_species_flr_pade_mu_mom *pmom, const struct gkyl_array *mom,
  struct gkyl_array *mom_gyroavg
)
{
  gkyl_array_accumulate_range(mom_gyroavg, -1.0, pmom->offset, &app->local);
}

static void
gk_species_flr_pade_mu_offset_store(
  gkyl_gyrokinetic_app *app, struct gk_species_flr_pade_mu_mom *pmom, const struct gkyl_array *mom,
  struct gkyl_array *mom_gyroavg
)
{
  // First gyroaverage, of the initial condition: store the difference between the gyroaveraged
  // and the gyrocenter moments, which is removed from then on.
  gkyl_array_set_range(pmom->offset, 1.0, mom_gyroavg, &app->local);
  gkyl_array_accumulate_range(pmom->offset, -1.0, mom, &app->local);
  gkyl_array_set_range(mom_gyroavg, 1.0, mom, &app->local);
  pmom->offset_func = gk_species_flr_pade_mu_offset_subtract;
}

static void
gk_species_flr_pade_mu_gyroaverage_mom(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gk_species_moment *mom, const struct gkyl_array *fin, struct gkyl_array *mom_gyroavg
)
{
  // Gyroaverage a moment (times J) of fin in each mu cell, smoothed along z like the field it
  // is paired with, and add them up.
  struct timespec wst = gkyl_wall_clock();
  struct gk_species_flr_pade_mu *pm = &flr->pade_mu;
  assert(mom->type == GKYL_F_MOMENT_M0 || (mom->type == GKYL_F_MOMENT_M1 && pm->use_em));
  struct gk_species_flr_pade_mu_mom *pmom = &pm->mom[mom->type == GKYL_F_MOMENT_M1];
  int num_basis = app->basis.num_basis;
  gkyl_array_clear_range(mom_gyroavg, 0.0, &app->local);
  for (int j = 0; j < pm->num_mu; j++) {
    gk_species_moment_calc(app, &pmom->calc, pm->mu_ranges[j], app->local, fin);
    gkyl_array_set_offset_range(pmom->mom_mu, 1.0, pmom->calc.marr, j * num_basis, &app->local);
    pmom->smooth_func(app, pmom->calc.marr);
    gk_species_flr_pade_mu_solve(pm->ops[j], pmom->calc.marr, pm->buff_gyroavg);
    gkyl_dg_mul_op_range(
      &app->basis, 0, pm->buff_gyroavg, 0, app->gk_geom->geo_int.jacobgeo, 0, pm->buff_gyroavg,
      &app->local
    );
    gkyl_array_accumulate_range(mom_gyroavg, 1.0, pm->buff_gyroavg, &app->local);
  }
  pmom->offset_func(app, pmom, mom->marr, mom_gyroavg);
  app->stat.species_gyroavg_tm += gkyl_time_diff_now_sec(wst);
}

// Largest absolute value of the DG coefficients of arr in the local range of all ranks.
static double
gk_species_flr_max_abs(gkyl_gyrokinetic_app *app, const struct gkyl_array *arr)
{
  int ncomp = arr->ncomp;
  double red_ho[ncomp];
  if (app->use_gpu) {
    double *red_dev = gkyl_cu_malloc(sizeof(double[ncomp]));
    gkyl_array_reduce_range(red_dev, arr, GKYL_ABS_MAX, &app->local);
    gkyl_cu_memcpy(red_ho, red_dev, sizeof(double[ncomp]), GKYL_CU_MEMCPY_D2H);
    gkyl_cu_free(red_dev);
  } else {
    gkyl_array_reduce_range(red_ho, arr, GKYL_ABS_MAX, &app->local);
  }
  double local_max = 0.0, global_max = 0.0;
  for (int k = 0; k < ncomp; k++) {
    local_max = fmax(local_max, red_ho[k]);
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MAX, 1, &local_max, &global_max);
  return global_max;
}

static void
gk_species_flr_pade_mu_seen(
  gkyl_gyrokinetic_app *app, struct gk_species_flr *flr, const struct gkyl_array *dens,
  struct gkyl_array *dens_seen
)
{
  // Part of a density seen by the gyroaverage and the field solve (continuous along z and
  // perpendicular to it), J*P_0^{-1}*S(dens), P_0 being the operator of the first mu cell.
  struct gk_species_flr_pade_mu *pm = &flr->pade_mu;
  gkyl_array_set(pm->buff, 1.0, dens);
  gk_species_flr_pade_mu_smooth_rho(app, pm->buff);
  gk_species_flr_pade_mu_solve(pm->ops[0], pm->buff, dens_seen);
  gkyl_dg_mul_op_range(
    &app->basis, 0, dens_seen, 0, app->gk_geom->geo_int.jacobgeo, 0, dens_seen, &app->local
  );
}

static void
gk_species_flr_pade_mu_correct_density(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *target
)
{
  // Scale f by a factor c(x) until the gyroaveraged density is the target, as far as the
  // gyroaverage and the field solve see them: c <- c + seen(target - nbar)/n0, n0 being the density
  // of the initial f.
  int num_basis = app->basis.num_basis;
  long size = app->local_ext.volume;
  struct gkyl_array *resid = mkarr(app->use_gpu, num_basis, size);
  struct gkyl_array *resid_seen = mkarr(app->use_gpu, num_basis, size);
  struct gkyl_array *inv_n0 = mkarr(app->use_gpu, num_basis, size);
  struct gkyl_array *fac = mkarr(app->use_gpu, num_basis, size);
  struct gkyl_dg_bin_op_mem *div_mem =
    app->use_gpu ? gkyl_dg_bin_op_mem_cu_dev_new(app->local.volume, num_basis) :
                   gkyl_dg_bin_op_mem_new(app->local.volume, num_basis);

  gk_species_flr_pade_mu_seen(app, flr, target, resid_seen);
  double target_max = gk_species_flr_max_abs(app, resid_seen);
  if (target_max == 0.0) {
    gkyl_exit("scale_with_polarization needs another species or a polarization potential.");
  }

  // Initial f, kept in f1 (free before the first time step) unless f1 is f (static species).
  bool f1_is_free = gks->f1 != gks->f;
  struct gkyl_array *f_init = f1_is_free ? gkyl_array_acquire(gks->f1) :
                                           mkarr(app->use_gpu, gks->f->ncomp, gks->f->size);
  gkyl_array_copy(f_init, gks->f);
  gk_species_moment_calc(app, &gks->m0, gks->local, app->local, f_init);
  // DG coefficient of the constant 1.
  gkyl_array_clear(fac, 0.0);
  gkyl_array_shiftc(fac, pow(sqrt(2.0), app->cdim), 0);
  gkyl_dg_div_op_range(div_mem, &app->basis, 0, inv_n0, 0, fac, 0, gks->m0.marr, &app->local);

  double tol = 1e-12, err = 1.0;
  int max_iter = 1000, iter = 0;
  while (true) {
    gkyl_dg_mul_conf_phase_op_range(
      &app->basis, &gks->basis, gks->f, fac, f_init, &app->local_ext, &gks->local_ext
    );
    gk_species_moment_calc(app, &gks->m0, gks->local, app->local, gks->f);
    gk_species_flr_pade_mu_gyroaverage_mom(app, gks, flr, &gks->m0, gks->f, gks->m0_gyroavg);
    gkyl_array_set(resid, 1.0, target);
    gkyl_array_accumulate(resid, -1.0, gks->m0_gyroavg);
    gk_species_flr_pade_mu_seen(app, flr, resid, resid_seen);
    err = gk_species_flr_max_abs(app, resid_seen) / target_max;
    if (err < tol || iter == max_iter) {
      break;
    }
    gkyl_dg_mul_op_range(&app->basis, 0, resid, 0, inv_n0, 0, resid_seen, &app->local);
    gkyl_array_accumulate_range(fac, 1.0, resid, &app->local);
    iter++;
  }
  gkyl_gyrokinetic_app_cout(
    app, stdout, "Quasineutral initial density of %s: %d corrections, relative residual %.3e\n",
    gks->info.name, iter, err
  );
  if (err >= tol) {
    gkyl_gyrokinetic_app_cout(
      app, stdout, "Warning: the quasineutral initial density of %s did not converge.\n",
      gks->info.name
    );
  }

  // Leave f1 zero, as the initialization of the fields expects.
  if (f1_is_free) {
    gkyl_array_clear(gks->f1, 0.0);
  }
  gkyl_array_release(f_init);
  gkyl_dg_bin_op_mem_release(div_mem);
  gkyl_array_release(fac);
  gkyl_array_release(inv_n0);
  gkyl_array_release(resid_seen);
  gkyl_array_release(resid);
}

static void
gk_species_flr_pade_mu_average_mu(
  gkyl_gyrokinetic_app *app, struct gk_species_flr *flr, const struct gkyl_array *field_mu,
  struct gkyl_array *field_avg
)
{
  // Average a field of each mu cell over mu, weighting each mu cell with its fraction of the
  // density (of the last gyroaveraged distribution, or of the background if delta-f).
  struct timespec wst = gkyl_wall_clock();
  struct gk_species_flr_pade_mu *pm = &flr->pade_mu;
  const struct gkyl_array *dens_mu = pm->mu_avg_dens;
  int num_basis = app->basis.num_basis;
  gkyl_array_clear_range(pm->buff, 0.0, &app->local);
  for (int j = 0; j < pm->num_mu; j++) {
    gkyl_array_accumulate_offset_range(pm->buff, 1.0, dens_mu, j * num_basis, &app->local);
  }
  gkyl_array_clear_range(field_avg, 0.0, &app->local);
  for (int j = 0; j < pm->num_mu; j++) {
    gkyl_dg_div_op_range(
      pm->div_mem, &app->basis, j, pm->mu_avg_weight, j, dens_mu, 0, pm->buff, &app->local
    );
    gkyl_dg_mul_op_range(
      &app->basis, 0, pm->buff_gyroavg, j, pm->mu_avg_weight, j, field_mu, &app->local
    );
    gkyl_array_accumulate_range(field_avg, 1.0, pm->buff_gyroavg, &app->local);
  }
  app->stat.species_gyroavg_tm += gkyl_time_diff_now_sec(wst);
}

static void
gk_species_flr_pade_mu_gyroaverage_phi(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *phi, struct gkyl_array *phi_mu, struct gkyl_array *phi_avg
)
{
  // Gyroaverage the potential in each mu cell, smoothed like the charge density, and average it
  // over mu.
  gk_species_flr_pade_mu_gyroaverage_field(app, flr, gk_species_flr_pade_mu_smooth_rho, phi, phi_mu);
  gk_species_flr_pade_mu_average_mu(app, flr, phi_mu, phi_avg);
}

static void
gk_species_flr_pade_mu_use_background(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *f0
)
{
  struct gk_species_flr_pade_mu *pm = &flr->pade_mu;
  // The charge of the background does not enter the field equation, so there is no
  // gyroaveraged minus gyrocenter density of the initial condition to remove.
  pm->mom[0].offset_func = gk_species_flr_pade_mu_offset_none;
  flr->dens_offset_from_ic = false;

  // The density of a perturbation cannot weight the average over mu: use the density of
  // each mu cell of the background.
  gk_species_flr_pade_mu_gyroaverage_mom(app, gks, flr, &gks->m0, f0, gks->m0_gyroavg);
  gkyl_array_release(pm->mu_avg_dens);
  pm->mu_avg_dens = mkarr(app->use_gpu, pm->mom[0].mom_mu->ncomp, pm->mom[0].mom_mu->size);
  gkyl_array_copy(pm->mu_avg_dens, pm->mom[0].mom_mu);
}

static void
gk_species_flr_pade_mu_ops_release(struct gkyl_fem_poisson_perp **ops, int num_mu)
{
  for (int j = 0; j < num_mu; j++) {
    gkyl_fem_poisson_perp_release(ops[j]);
  }
  gkyl_free(ops);
}

static void
gk_species_flr_pade_mu_release(const gkyl_gyrokinetic_app *app, const struct gk_species *gks)
{
  const struct gk_species_flr_pade_mu *pm = &gks->flr.pade_mu;
  gk_species_flr_pade_mu_ops_release(pm->ops, pm->num_mu);
  gkyl_free(pm->mu_node);
  gkyl_free(pm->mu_ranges);
  gkyl_array_release(pm->buff);
  gkyl_array_release(pm->buff_gyroavg);
  gkyl_array_release(pm->mu_avg_weight);
  gkyl_array_release(pm->mu_avg_dens);
  gkyl_dg_bin_op_mem_release(pm->div_mem);
  gk_species_moment_release(app, &pm->mom[0].calc);
  gkyl_array_release(pm->mom[0].mom_mu);
  gkyl_array_release(pm->mom[0].offset);
  if (pm->use_em) {
    gk_species_moment_release(app, &pm->mom[1].calc);
    gkyl_array_release(pm->mom[1].mom_mu);
  }
}

static struct gkyl_fem_poisson_perp **
gk_species_flr_pade_mu_ops_new(gkyl_gyrokinetic_app *app, const struct gk_species *gks)
{
  // Gyroaverage operator of each mu cell.
  const struct gk_species_flr_pade_mu *pm = &gks->flr.pade_mu;
  int num_basis = app->basis.num_basis;
  long size = app->local_ext.volume;

  // Zero-slope x boundaries, so the gyroaverage does not pin fields and densities to zero at the
  // walls. The operators are invertible without a Dirichlet boundary because kSq < 0.
  struct gkyl_poisson_bc bcs = {0};
  for (int d = 0; d < app->cdim - 1; d++) {
    if (app->field->poisson_bcs.lo_type[d] == GKYL_POISSON_PERIODIC) {
      bcs.lo_type[d] = bcs.up_type[d] = GKYL_POISSON_PERIODIC;
    } else if (d == 0) {
      bcs.lo_type[d] = bcs.up_type[d] = GKYL_POISSON_NEUMANN;
    } else {
      gkyl_exit("The Pade-mu FLR model requires a periodic y direction.");
    }
  }

  // Laplacian weight without the magnetic moment, J*g^ij/B = (J*g^ij) * (1/(J*B)) * J.
  int num_metric = 2 * (app->cdim - 1) - 1;
  const struct gkyl_array *metric[] = {
    app->gk_geom->geo_int.gxxj, app->gk_geom->geo_int.gxyj, app->gk_geom->geo_int.gyyj
  };
  struct gkyl_array *metric_over_bmag = mkarr(app->use_gpu, num_metric * num_basis, size);
  for (int i = 0; i < num_metric; i++) {
    gkyl_dg_mul_op_range(
      &app->basis, 0, pm->buff, 0, app->gk_geom->geo_int.jacobtot_inv, 0, metric[i], &app->local
    );
    gkyl_dg_mul_op_range(
      &app->basis, i, metric_over_bmag, 0, app->gk_geom->geo_int.jacobgeo, 0, pm->buff, &app->local
    );
  }
  // Factor multiplying the field in the operators, -J.
  struct gkyl_array *kSq = mkarr(app->use_gpu, num_basis, size);
  gkyl_array_set(kSq, -1.0, app->gk_geom->geo_int.jacobgeo);

  // One operator per mu cell, with rho_j^2/4 = mu_j*m/(2*q^2*B).
  double charge = gks->info.charge, mass = gks->info.mass;
  struct gkyl_fem_poisson_perp **ops =
    gkyl_malloc(sizeof(struct gkyl_fem_poisson_perp * [pm->num_mu]));
  for (int j = 0; j < pm->num_mu; j++) {
    struct gkyl_array *rhoSqD4 = mkarr(app->use_gpu, num_metric * num_basis, size);
    gkyl_array_set(rhoSqD4, pm->mu_node[j] * mass / (2.0 * charge * charge), metric_over_bmag);
    ops[j] = gkyl_fem_poisson_perp_new(
      &app->local, &app->grid, app->basis, &bcs, 0, rhoSqD4, kSq, app->use_gpu
    );
    gkyl_array_release(rhoSqD4);
  }
  gkyl_array_release(metric_over_bmag);
  gkyl_array_release(kSq);
  return ops;
}

static void
gk_species_flr_pade_mu_new(gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  // Only available in 2x and 3x with 2 velocity dimensions.
  assert(app->cdim > 1 && gks->local_vel.ndim == 2);

  struct gk_species_flr_pade_mu *pm = &gks->flr.pade_mu;
  // The objects for electromagnetic fields are created in gk_species_flr_em_new.
  pm->use_em = false;
  int num_basis = app->basis.num_basis;
  long size = app->local_ext.volume;

  int num_mu = gkyl_range_shape(&gks->local_vel, 1);
  pm->num_mu = num_mu;
  pm->mu_node = gkyl_malloc(sizeof(double[num_mu]));
  gk_species_flr_pade_mu_nodes(gks, num_mu, pm->mu_node);

  pm->buff = mkarr(app->use_gpu, num_basis, size);
  pm->buff_gyroavg = mkarr(app->use_gpu, num_basis, size);
  pm->ops = gk_species_flr_pade_mu_ops_new(app, gks);

  // Phase space range of each mu cell.
  int pdim = gks->local.ndim;
  pm->mu_ranges = gkyl_malloc(sizeof(struct gkyl_range[num_mu]));
  for (int j = 0; j < num_mu; j++) {
    int lower[GKYL_MAX_DIM], upper[GKYL_MAX_DIM];
    for (int d = 0; d < pdim; d++) {
      lower[d] = gks->local.lower[d];
      upper[d] = gks->local.upper[d];
    }
    lower[pdim - 1] = upper[pdim - 1] = gks->local.lower[pdim - 1] + j;
    gkyl_sub_range_init(&pm->mu_ranges[j], &gks->local, lower, upper);
  }

  // Weights of the average over mu, from the density of each mu cell (equal at first).
  pm->mu_avg_weight = mkarr(app->use_gpu, num_mu * num_basis, size);
  pm->div_mem = app->use_gpu ? gkyl_dg_bin_op_mem_cu_dev_new(app->local.volume, num_basis) :
                               gkyl_dg_bin_op_mem_new(app->local.volume, num_basis);

  // Density, whose gyroaverage has the offset of the initial condition removed unless a species
  // density is corrected to make the initial condition quasineutral.
  bool qn_init = false;
  for (int i = 0; i < app->num_species; i++) {
    qn_init = qn_init || app->species[i].info.scale_with_polarization;
  }
  struct gk_species_flr_pade_mu_mom *dens = &pm->mom[0];
  gk_species_moment_init(app, gks, &dens->calc, GKYL_F_MOMENT_M0, GKYL_F_MOMENT_WEIGHT_NONE, false);
  dens->mom_mu = mkarr(app->use_gpu, num_mu * num_basis, size);
  for (int j = 0; j < num_mu; j++) {
    // DG coefficient of the constant 1/num_mu.
    gkyl_array_shiftc(dens->mom_mu, pow(sqrt(2.0), app->cdim) / num_mu, j * num_basis);
  }
  pm->mu_avg_dens = gkyl_array_acquire(dens->mom_mu);
  // Smoothed like the potential it is paired with in the energy balance.
  dens->smooth_func = gk_species_flr_pade_mu_smooth_rho;
  dens->offset = mkarr(app->use_gpu, num_basis, size);
  dens->offset_func = qn_init ? gk_species_flr_pade_mu_offset_none :
                                gk_species_flr_pade_mu_offset_store;
  gks->flr.dens_offset_from_ic = !qn_init;

  // Gyroaveraged potential and density, and the potential of the Hamiltonian in each mu cell.
  gks->gyro_phi = mkarr(app->use_gpu, num_basis, size);
  gks->m0_gyroavg = mkarr(app->use_gpu, num_basis, size);
  gks->hamil_num_mu = num_mu;
  gks->hamil_phi = mkarr(app->use_gpu, num_mu * num_basis, size);

  gks->flr.gyroaverage_phi_func = gk_species_flr_pade_mu_gyroaverage_phi;
  // A_parallel is gyroaveraged only with electromagnetic fields (see gk_species_flr_em_new).
  gks->flr.gyroaverage_apar_func = gk_species_flr_none_gyroaverage_field;
  gks->flr.gyroaverage_apardot_func = gk_species_flr_none_gyroaverage_field;
  gks->flr.gyroaverage_mom_func = gk_species_flr_pade_mu_gyroaverage_mom;
  gks->flr.correct_density_func = gk_species_flr_pade_mu_correct_density;
  gks->flr.use_background_func = gk_species_flr_pade_mu_use_background;
  gks->flr.release_func = gk_species_flr_pade_mu_release;
}

/** Selection of the model. **/

void
gk_species_flr_new(gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  // Gyroaverage the species if the field enables FLR effects and the species asks for them.
  gks->use_flr = app->field->info.flr.type != GKYL_GK_FLR_NONE && gks->info.flr;
  gks->flr.dens_offset_from_ic = false;

  switch (gks->use_flr ? app->field->info.flr.type : GKYL_GK_FLR_NONE) {
    case GKYL_GK_FLR_PADE_MU:
      gk_species_flr_pade_mu_new(app, gks);
      break;
    default:
      gk_species_flr_none_new(app, gks);
      break;
  }
}

void
gk_species_flr_em_new(gkyl_gyrokinetic_app *app, struct gk_species *gks)
{
  int num_basis = app->basis.num_basis;
  long size = app->local_ext.volume;
  // Gyroaveraged particle flow.
  gks->m1_gyroavg = gks->use_flr ? mkarr(app->use_gpu, num_basis, size) :
                                   gkyl_array_acquire(gks->m1.marr);

  // A_parallel used by the collisionless terms (apar_curr only exists if EM).
  struct gkyl_array *apar = gks->info.collisionless.type == GKYL_GK_COLLISIONLESS_EM ?
                              app->field->apar_curr :
                              app->field->apar;
  gks->apar_in = gkyl_array_acquire(apar);

  bool pade_mu_em = gks->use_flr && app->field->info.flr.type == GKYL_GK_FLR_PADE_MU &&
                    app->field->info.gkfield_id == GKYL_GK_FIELD_EM;
  if (pade_mu_em) {
    // Gyroaverage A_parallel, its time derivative and the particle flow in each mu cell.
    struct gk_species_flr_pade_mu *pm = &gks->flr.pade_mu;
    pm->use_em = true;
    gks->flr.gyroaverage_apar_func = gk_species_flr_pade_mu_gyroaverage_apar;
    gks->flr.gyroaverage_apardot_func = gk_species_flr_pade_mu_gyroaverage_apardot;
    // The gyroaverage operators are periodic where the potential is.
    for (int d = 0; d < app->cdim - 1; d++) {
      bool phi_periodic = app->field->poisson_bcs.lo_type[d] == GKYL_POISSON_PERIODIC;
      bool apar_periodic = app->field->ampere_bcs.lo_type[d] == GKYL_POISSON_PERIODIC;
      if (phi_periodic != apar_periodic) {
        gkyl_exit(
          "The Pade-mu FLR model requires the same periodic directions of phi and A_parallel."
        );
      }
    }
    gks->gyro_apar = mkarr(app->use_gpu, pm->num_mu * num_basis, size);
    gks->gyro_apardot = mkarr(app->use_gpu, pm->num_mu * num_basis, size);
    gkyl_array_clear(gks->gyro_apar, 0.0);
    gkyl_array_clear(gks->gyro_apardot, 0.0);

    // Particle flow, which has no offset.
    struct gk_species_flr_pade_mu_mom *flow = &pm->mom[1];
    gk_species_moment_init(
      app, gks, &flow->calc, GKYL_F_MOMENT_M1, GKYL_F_MOMENT_WEIGHT_NONE, false
    );
    flow->mom_mu = mkarr(app->use_gpu, pm->num_mu * num_basis, size);
    // Not smoothed, like dApar/dt it is paired with in the energy balance.
    flow->smooth_func = gk_species_flr_pade_mu_smooth_none;
    flow->offset_func = gk_species_flr_pade_mu_offset_none;
    return;
  }
  // A_parallel and its time derivative are not gyroaveraged.
  gks->gyro_apar = gkyl_array_acquire(apar);
  gks->gyro_apardot = gkyl_array_acquire(app->field->apardot);
}

void
gk_species_flr_gyroaverage_phi(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *phi, struct gkyl_array *phi_mu, struct gkyl_array *phi_avg
)
{
  flr->gyroaverage_phi_func(app, gks, flr, phi, phi_mu, phi_avg);
}

void
gk_species_flr_gyroaverage_apar(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *apar, struct gkyl_array *apar_mu
)
{
  flr->gyroaverage_apar_func(app, gks, flr, apar, apar_mu);
}

void
gk_species_flr_gyroaverage_apardot(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *apardot, struct gkyl_array *apardot_mu
)
{
  flr->gyroaverage_apardot_func(app, gks, flr, apardot, apardot_mu);
}

void
gk_species_flr_gyroaverage_mom(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gk_species_moment *mom, const struct gkyl_array *fin, struct gkyl_array *mom_gyroavg
)
{
  flr->gyroaverage_mom_func(app, gks, flr, mom, fin, mom_gyroavg);
}

void
gk_species_flr_correct_density(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *target
)
{
  flr->correct_density_func(app, gks, flr, target);
}

void
gk_species_flr_use_background(
  gkyl_gyrokinetic_app *app, struct gk_species *gks, struct gk_species_flr *flr,
  const struct gkyl_array *f0
)
{
  flr->use_background_func(app, gks, flr, f0);
}

void
gk_species_flr_release(const gkyl_gyrokinetic_app *app, const struct gk_species *gks)
{
  gkyl_array_release(gks->gyro_phi);
  gkyl_array_release(gks->m0_gyroavg);
  gkyl_array_release(gks->hamil_phi);
  gks->flr.release_func(app, gks);
}
