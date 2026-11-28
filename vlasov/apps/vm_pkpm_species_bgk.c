#include <assert.h>
#include <gkyl_vlasov_priv.h>

struct gkyl_array *
vm_pkpm_species_coll_profile_new(
  gkyl_vlasov_app *app, void (*eval)(double t, const double *xn, double *fout, void *ctx),
  void *ctx, double scale, bool is_nodal
)
{
  struct gkyl_array *modal = mkarr(false, app->basis.num_basis, app->local_ext.volume);
  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &app->grid,
    .basis = &app->basis,
    .num_quad = app->poly_order + 1,
    .num_ret_vals = 1,
    .eval = eval,
    .ctx = ctx,
    .c2p_func = vm_pos_c2p,
    .c2p_func_ctx = app->pos_map,
  });
  gkyl_proj_on_basis_advance(proj, 0.0, &app->local_ext, modal);
  gkyl_proj_on_basis_release(proj);
  gkyl_array_scale(modal, scale);
  if (!is_nodal) {
    return modal;
  }

  struct gkyl_array *nodal = mkarr(false, app->basis.num_basis, app->local_ext.volume);
  gkyl_dg_conf_nodal_conf_to_nodal(app->conf_nodal, &app->local_ext, modal, nodal);
  gkyl_array_release(modal);
  return nodal;
}

// Node values of zero stand in for a self-collision frequency that is computed every stage.
struct gkyl_array *
vm_pkpm_species_coll_self_nu_new(
  gkyl_vlasov_app *app, const struct vlasov_species *s, double nu_frac
)
{
  const struct gkyl_vlasov_collisions *coll = &s->kinetic->info.collisions;
  if (coll->self_nu) {
    return vm_pkpm_species_coll_profile_new(app, coll->self_nu, coll->self_nu_ctx, nu_frac, true);
  }
  struct gkyl_array *nu = mkarr(false, app->basis.num_basis, app->local_ext.volume);
  gkyl_array_clear(nu, 0.0);
  return nu;
}

// The target of the relaxation in w, as the stored distributions hold it: the corrected unit
// Maxwellian times the velocity-space Jacobian of every velocity cell.
struct gkyl_array *
vm_pkpm_species_bgk_target_new(gkyl_vlasov_app *app, struct vlasov_species *s)
{
  struct gkyl_array *f_lte = mkarr(false, 3, s->kinetic->local_ext_vel.volume);
  gkyl_pkpm_lte *lte = gkyl_pkpm_lte_inew(&(struct gkyl_pkpm_lte_inp){
    .vel_map = s->kinetic->vel_map,
    .vel_range = &s->kinetic->local_vel,
    .num_quad = 4,
    .eps = 1.0e-14,
    .max_iter = 100,
  });
  double moms[3] = {1.0, 0.0, 1.0};
  struct gkyl_pkpm_lte_status status = gkyl_pkpm_lte_correct(lte, moms, f_lte);
  gkyl_pkpm_lte_release(lte);
  if (!status.converged) {
    gkyl_vlasov_app_cout(
      app, stderr, "WARNING: species %s: the BGK target moments reached a relative error of %g\n",
      s->name, status.error
    );
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &s->kinetic->local_vel);
  while (gkyl_range_iter_next(&iter)) {
    long vidx = gkyl_range_idx(&s->kinetic->local_vel, iter.idx);
    const double *jacob_d = gkyl_array_cfetch(s->kinetic->vel_map->jacob_vel_host, vidx);
    double *f_d = gkyl_array_fetch(f_lte, vidx);
    for (int k = 0; k < 3; ++k) {
      f_d[k] *= jacob_d[0];
    }
  }
  return f_lte;
}

// The unit Maxwellian in w and its isotropic partner G = F (the modal form of the target).
static void
eval_bgk_target(double t, const double *xn, double *restrict fout, void *ctx)
{
  const int *cdim = ctx;
  double w = xn[*cdim];
  double F = exp(-0.5 * w * w) / sqrt(2.0 * M_PI);
  fout[0] = F;
  fout[1] = F;
}

// nu (f_target - f) accumulated onto the right-hand side, with the collision frequency at the
// nodes: all blocks relax to the corrected unit Maxwellian.
static void
vm_pkpm_species_bgk_kinetic_rhs_explicit(
  gkyl_vlasov_app *app, struct vm_species *kin, struct vm_pkpm_bgk_collisions *bgk,
  const struct gkyl_array *fin, struct gkyl_array *rhs
)
{
  gkyl_pkpm_bgk_collisions_advance(
    bgk->up_bgk, &app->local, &kin->local_vel, &kin->local, bgk->rate,
    app->pos_map->jacob_pos_gauss, bgk->f_lte, fin, rhs, kin->cflrate
  );
}

// The implicit operator adds nothing to the right-hand side of the explicit update.
static void
vm_pkpm_species_bgk_kinetic_rhs_none(
  gkyl_vlasov_app *app, struct vm_species *kin, struct vm_pkpm_bgk_collisions *bgk,
  const struct gkyl_array *fin, struct gkyl_array *rhs
)
{
}

// nu (f_target - f) in the modal form, for GPU runs. The target is gyrotropic ([F, G] only), so
// the first harmonic [M0_perp, N_perp] relaxes to zero. This form adds nothing to the CFL rate.
static void
vm_pkpm_species_bgk_kinetic_rhs_modal(
  gkyl_vlasov_app *app, struct vm_species *kin, struct vm_pkpm_bgk_collisions *bgk,
  const struct gkyl_array *fin, struct gkyl_array *rhs
)
{
  vm_pkpm_species_accumulate_conf_phase(app, kin, rhs, 1.0, bgk->nu, bgk->f_target);
  vm_pkpm_species_accumulate_conf_phase(app, kin, rhs, -1.0, bgk->nu, fin);
}

// Backward Euler for self-collisions, S_q = 1/(1 + nu_q dt): n, u and the energy are unchanged.
static void
vm_pkpm_species_bgk_shape_self(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_bgk_collisions *bgk, double dt
)
{
  int num_nodes = app->basis.num_basis;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &app->local);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&app->local, iter.idx);
    const double *rate_d = gkyl_array_cfetch(bgk->rate_self, loc);
    double *shape_d = gkyl_array_fetch(bgk->shape, loc);
    for (int q = 0; q < num_nodes; ++q) {
      shape_d[q] = 1.0 / (1.0 + rate_d[q] * dt);
    }
  }
}

// Backward Euler with partners: S_q = min(1, (T_q / T_q') / (1 + (nu_q + sum_r nu_sr_q) dt)) with
// the temperatures before and after the exchange of the stage, so that every pressure component
// takes the backward-Euler step at the total frequency.
static void
vm_pkpm_species_bgk_shape_cross(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_bgk_collisions *bgk, double dt
)
{
  vm_pkpm_species_coll_cross_shape(app, s, dt, bgk->shape);
}

// The collision frequency at the nodes and the single velocity-space target of the operator:
// the unit Maxwellian in w, with its discrete moments corrected to [1, 0, 1].
static void
vm_pkpm_species_bgk_init_nodal(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_bgk_collisions *bgk, double nu_frac
)
{
  bgk->rate_self = vm_pkpm_species_coll_self_nu_new(app, s, nu_frac);
  // Without partners the self frequency is the rate of the operator. With partners the rate is
  // rebuilt from it every stage.
  if (s->kinetic->info.collisions.num_cross_collisions) {
    bgk->rate = mkarr(false, app->basis.num_basis, app->local_ext.volume);
    gkyl_array_copy(bgk->rate, bgk->rate_self);
  } else {
    bgk->rate = gkyl_array_acquire(bgk->rate_self);
  }
  bgk->f_lte = vm_pkpm_species_bgk_target_new(app, s);
  bgk->up_bgk = gkyl_pkpm_bgk_collisions_inew(&(struct gkyl_pkpm_bgk_collisions_inp){
    .conf_basis = &app->basis,
    .phase_basis = &s->kinetic->basis,
    .use_gpu = false,
  });
  bgk->is_implicit = s->kinetic->info.collisions.is_implicit;
  if (bgk->is_implicit) {
    bgk->shape = mkarr(false, app->basis.num_basis, app->local_ext.volume);
    bgk->kinetic_rhs = vm_pkpm_species_bgk_kinetic_rhs_none;
    bgk->calc_shape = s->kinetic->info.collisions.num_cross_collisions ?
                        vm_pkpm_species_bgk_shape_cross :
                        vm_pkpm_species_bgk_shape_self;
  } else {
    bgk->kinetic_rhs = vm_pkpm_species_bgk_kinetic_rhs_explicit;
  }
}

// The modal collision frequency and the projected target J [F_t, G_t], which does not change
// in time.
static void
vm_pkpm_species_bgk_init_modal(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_bgk_collisions *bgk, double nu_frac
)
{
  // The computed frequency is not available in this form.
  assert(s->kinetic->info.collisions.self_nu);
  struct gkyl_array *nu_host = vm_pkpm_species_coll_profile_new(
    app, s->kinetic->info.collisions.self_nu, s->kinetic->info.collisions.self_nu_ctx, nu_frac,
    false
  );
  bgk->nu = mkarr(app->use_gpu, nu_host->ncomp, nu_host->size);
  gkyl_array_copy(bgk->nu, nu_host);
  gkyl_array_release(nu_host);

  int num_blocks = 2, cdim = app->cdim;
  struct gkyl_array *f_target_host =
    mkarr(false, num_blocks * s->kinetic->basis.num_basis, s->kinetic->local_ext.volume);
  // The target at the physical w of the velocity map, then times the velocity-space Jacobian
  // of the stored distributions.
  struct vm_proj_c2p_ctx c2p_ctx = {
    .cdim = cdim,
    .pos_map = app->pos_map,
    .vel_map = s->kinetic->vel_map,
  };
  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &s->kinetic->grid,
    .basis = &s->kinetic->basis,
    .num_quad = 4,
    .num_ret_vals = num_blocks,
    .eval = eval_bgk_target,
    .ctx = &cdim,
    .c2p_func = vm_proj_c2p_phase,
    .c2p_func_ctx = &c2p_ctx,
  });
  gkyl_array_clear(f_target_host, 0.0);
  gkyl_proj_on_basis_advance(proj, 0.0, &s->kinetic->local, f_target_host);
  gkyl_proj_on_basis_release(proj);
  vm_pkpm_species_scale_jacobvel(
    s->kinetic, &s->kinetic->local, false, f_target_host, f_target_host
  );
  bgk->f_target = mkarr(app->use_gpu, f_target_host->ncomp, f_target_host->size);
  gkyl_array_copy(bgk->f_target, f_target_host);
  gkyl_array_release(f_target_host);
  gkyl_vlasov_position_map_rescale_jacobpos(
    app->pos_map, &s->kinetic->basis, &s->kinetic->local, bgk->f_target, bgk->f_target
  );
  bgk->kinetic_rhs = vm_pkpm_species_bgk_kinetic_rhs_modal;
}

void
vm_pkpm_species_bgk_init(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_bgk_collisions *bgk
)
{
  double nu_frac = s->kinetic->info.collisions.nu_frac > 0.0 ? s->kinetic->info.collisions.nu_frac :
                                                               1.0;

  // GPU runs take the explicit modal form, which has no implicit step.
  assert(!(app->use_gpu && s->kinetic->info.collisions.is_implicit));
  bgk->use_nodal = !app->use_gpu;
  bgk->is_implicit = false;
  if (bgk->use_nodal) {
    vm_pkpm_species_bgk_init_nodal(app, s, bgk, nu_frac);
  } else {
    vm_pkpm_species_bgk_init_modal(app, s, bgk, nu_frac);
  }
}

void
vm_pkpm_species_bgk_kinetic_rhs(
  gkyl_vlasov_app *app, struct vm_species *kin, struct vm_pkpm_bgk_collisions *bgk,
  const struct gkyl_array *fin, struct gkyl_array *rhs
)
{
  struct timespec tm = gkyl_wall_clock();
  bgk->kinetic_rhs(app, kin, bgk, fin, rhs);
  app->stat.species_coll_tm += gkyl_time_diff_now_sec(tm);
}

void
vm_pkpm_species_bgk_implicit_moms(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_bgk_collisions *bgk, double dt
)
{
  struct timespec tm = gkyl_wall_clock();
  bgk->calc_shape(app, s, bgk, dt);
  app->stat.species_coll_mom_tm += gkyl_time_diff_now_sec(tm);
}

// Backward Euler of the operator: the step is a convex combination of the state and the target,
// so it keeps the constraints of the state and takes F, G to the target and the first harmonic
// to zero as nu dt grows.
void
vm_pkpm_species_bgk_implicit_advance(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_bgk_collisions *bgk,
  struct gkyl_array *f
)
{
  struct timespec tm = gkyl_wall_clock();
  gkyl_pkpm_bgk_collisions_implicit_advance(
    bgk->up_bgk, &app->local, &s->kinetic->local_vel, &s->kinetic->local, bgk->shape,
    app->pos_map->jacob_pos_gauss, bgk->f_lte, f
  );
  app->stat.species_coll_tm += gkyl_time_diff_now_sec(tm);
}

void
vm_pkpm_species_bgk_release(const gkyl_vlasov_app *app, const struct vm_pkpm_bgk_collisions *bgk)
{
  if (bgk->use_nodal) {
    if (bgk->is_implicit) {
      gkyl_array_release(bgk->shape);
    }
    gkyl_array_release(bgk->rate_self);
    gkyl_array_release(bgk->rate);
    gkyl_array_release(bgk->f_lte);
    gkyl_pkpm_bgk_collisions_release(bgk->up_bgk);
    return;
  }
  gkyl_array_release(bgk->nu);
  gkyl_array_release(bgk->f_target);
}
