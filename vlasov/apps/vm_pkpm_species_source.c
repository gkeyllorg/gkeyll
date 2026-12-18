#include <assert.h>
#include <gkyl_gauss_quad_data.h>
#include <gkyl_vlasov_priv.h>

// Context of the projection of the source profile.
struct vm_pkpm_source_eval_ctx {
  double mass;
  const struct gkyl_vlasov_projection *info; // LTE profile functions of the source
};

// The source profile in the layout of the moments of an LTE, [n_s, u_s (3), T_s/m], and its
// fluid image [rho, M, E] = [m n_s, m n_s u_s, m n_s |u_s|^2/2 + 3 n_s T_s/2], from the user
// functions.
static void
eval_source_profile(double t, const double *xn, double *restrict fout, void *ctx)
{
  const struct vm_pkpm_source_eval_ctx *c = ctx;
  double n_s = 0.0, T_s = 0.0, us[3] = {0.0};
  c->info->density(t, xn, &n_s, c->info->ctx_density);
  c->info->temp(t, xn, &T_s, c->info->ctx_temp);
  if (c->info->V_drift) {
    c->info->V_drift(t, xn, us, c->info->ctx_V_drift);
  }
  double m = c->mass;
  fout[PKPM_PRIM_N] = n_s;
  for (int i = 0; i < 3; ++i) {
    fout[PKPM_PRIM_U + i] = us[i];
  }
  fout[PKPM_PRIM_VTSQ] = T_s / m;
  double *fluid = &fout[PKPM_PRIM_NUM_COMP];
  fluid[0] = m * n_s;
  for (int i = 0; i < 3; ++i) {
    fluid[1 + i] = m * n_s * us[i];
  }
  fluid[4] = 0.5 * m * n_s * (us[0] * us[0] + us[1] * us[1] + us[2] * us[2]) + 1.5 * n_s * T_s;
}

void
vm_pkpm_species_source_init(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_source *src
)
{
  int nc = app->basis.num_basis, np = s->kinetic->basis.num_basis;
  const struct gkyl_vlasov_source *info = &s->kinetic->info.source;
  src->source_id = info->source_id;
  src->calc_bflux = false;
  src->scale = 1.0;
  if (src->source_id == GKYL_NO_SOURCE) {
    return;
  }
  // One LTE profile, added as given or scaled by the wall losses; time-dependent and adaptive
  // sources are not available.
  assert(src->source_id == GKYL_PROJ_SOURCE || src->source_id == GKYL_BFLUX_SOURCE);
  assert(info->num_sources == 1 && info->projection[0].proj_id == GKYL_PROJ_VLASOV_LTE);
  assert(info->projection[0].density && info->projection[0].temp);
  assert(!info->evolve_source);
  if (src->source_id == GKYL_BFLUX_SOURCE) {
    assert(info->source_length > 0.0);
    src->calc_bflux = true;
    src->source_length = info->source_length;
    src->source_species = vlasov_find_species(app, info->source_species);
    assert(src->source_species);
    src->scale = 0.0;
  }
  struct vm_pkpm_source_eval_ctx eval_ctx = {.mass = s->mass, .info = &info->projection[0]};

  // Profile [n_s, u_s, T_s/m] and its fluid image, sampled at the physical coordinates.
  int nprof = PKPM_PRIM_NUM_COMP * nc;
  struct gkyl_array *prof = mkarr(false, nprof + 5 * nc, app->local_ext.volume);
  gkyl_proj_on_basis *proj = gkyl_proj_on_basis_inew(&(struct gkyl_proj_on_basis_inp){
    .grid = &app->grid,
    .basis = &app->basis,
    .num_quad = app->poly_order + 1,
    .num_ret_vals = PKPM_PRIM_NUM_COMP + 5,
    .eval = eval_source_profile,
    .ctx = &eval_ctx,
    .c2p_func = vm_pos_c2p,
    .c2p_func_ctx = app->pos_map,
  });
  gkyl_proj_on_basis_advance(proj, 0.0, &app->local_ext, prof);
  gkyl_proj_on_basis_release(proj);
  struct gkyl_array *moms_host = mkarr(false, nprof, app->local_ext.volume);
  struct gkyl_array *n_src_host = mkarr(false, nc, app->local_ext.volume);
  src->fluid_src_host = mkarr(false, 5 * nc, app->local_ext.volume);
  gkyl_array_set_offset(moms_host, 1.0, prof, 0);
  gkyl_array_set_offset(n_src_host, s->mass, prof, PKPM_PRIM_N * nc); // m n_s (physical)
  gkyl_array_set_offset(src->fluid_src_host, 1.0, prof, nprof);
  gkyl_array_release(prof);
  src->moms_lte = mkarr(app->use_gpu, nprof, app->local_ext.volume);
  src->n_src = mkarr(app->use_gpu, nc, app->local_ext.volume);
  gkyl_array_copy(src->moms_lte, moms_host);
  gkyl_array_copy(src->n_src, n_src_host);
  gkyl_array_release(moms_host);
  gkyl_array_release(n_src_host);
  // The evolved fluid carries the position-map Jacobian.
  src->fluid_src = mkarr(app->use_gpu, 5 * nc, app->local_ext.volume);
  gkyl_array_copy(src->fluid_src, src->fluid_src_host);
  gkyl_vlasov_position_map_rescale_jacobpos_conf(
    app->pos_map, &app->local_ext, src->fluid_src, src->fluid_src
  );
  // The fluid aspect adds the fluid image of the profile, scaled by the rate of the stage.
  s->fluid->pkpm.src_fluid = src->fluid_src;
  s->fluid->pkpm.src_scale = src->scale;

  // Kinetic source of the stage, projected from the nodal state of the species with the
  // quadrature of the BGK target.
  src->f_src = mkarr(app->use_gpu, 2 * np, s->kinetic->local_ext.volume);
  gkyl_array_clear(src->f_src, 0.0);
  src->n_ratio = mkarr(app->use_gpu, nc, app->local_ext.volume);
  src->div_mem = app->use_gpu ? gkyl_dg_bin_op_mem_cu_dev_new(app->local.volume, nc) :
                                gkyl_dg_bin_op_mem_new(app->local.volume, nc);
  src->proj_lte = gkyl_pkpm_lte_proj_on_basis_inew(&(struct gkyl_pkpm_lte_proj_on_basis_inp){
    .conf_basis = &app->basis,
    .phase_basis = &s->kinetic->basis,
    .vel_map = s->kinetic->vel_map,
    .vel_range = &s->kinetic->local_vel,
    .mass = s->mass,
    .num_quad = gkyl_gauss_max,
    .use_gpu = app->use_gpu,
  });
}

// Particle loss rate of the species through its absorbing walls from the stored
// absorbing-wall fluid fluxes of the stage (the mass flux F_rho, integrated over the
// faces; the lower wall's flux is in the skin cell's slot and negative when outgoing, the
// upper wall's in the ghost cell's slot and positive). Summed over ranks.
void
vm_pkpm_species_calc_bflux(gkyl_vlasov_app *app, struct vlasov_species *s)
{
  int cdim = app->cdim, nk = app->basis.num_basis / 2;
  double loss[2 * GKYL_MAX_CDIM] = {0.0};
  int is_np_bc[3] = {1, 1, 1};
  for (int d = 0; d < app->num_periodic_dir; ++d) {
    is_np_bc[app->periodic_dirs[d]] = 0;
  }
  const struct gkyl_array *flux = s->fluid->pkpm.fluid_flux_surf;
  if (app->use_gpu) {
    gkyl_array_copy(s->fluid->pkpm.fluid_flux_surf_host, s->fluid->pkpm.fluid_flux_surf);
    flux = s->fluid->pkpm.fluid_flux_surf_host;
  }
  for (int d = 0; d < cdim; ++d) {
    if (!is_np_bc[d]) {
      continue;
    }
    double face_fac = 1.0;
    for (int dd = 0; dd < cdim; ++dd) {
      if (dd != d) {
        face_fac *= app->grid.dx[dd] / sqrt(2.0);
      }
    }
    bool on_lower = app->local.lower[d] == app->global.lower[d];
    bool on_upper = app->local.upper[d] == app->global.upper[d];
    struct gkyl_range_iter iter;
    if (on_lower && s->kinetic->lower_bc[d].type == GKYL_SPECIES_ABSORB) {
      gkyl_range_iter_init(&iter, &app->lower_skin[d]);
      while (gkyl_range_iter_next(&iter)) {
        const double *fl = gkyl_array_cfetch(flux, gkyl_range_idx(&app->local_ext, iter.idx));
        loss[2 * d] -= fl[d * 5 * nk] * face_fac;
      }
    }
    if (on_upper && s->kinetic->upper_bc[d].type == GKYL_SPECIES_ABSORB) {
      gkyl_range_iter_init(&iter, &app->upper_ghost[d]);
      while (gkyl_range_iter_next(&iter)) {
        const double *fl = gkyl_array_cfetch(flux, gkyl_range_idx(&app->local_ext, iter.idx));
        loss[2 * d + 1] += fl[d * 5 * nk] * face_fac;
      }
    }
  }
  for (int i = 0; i < 2 * cdim; ++i) {
    loss[i] /= s->mass;
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 2 * cdim, loss, s->kinetic->pkpm.bflux);
}

void
vm_pkpm_species_source_calc_rate(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_source *src
)
{
  if (!src->calc_bflux) {
    return;
  }
  src->scale = vlasov_species_wall_loss_rate(app, src->source_species) / src->source_length;
  s->fluid->pkpm.src_scale = src->scale; // the fluid aspect scales the fluid image of the profile
}

// Source distributions of the stage [J S_F, J S_G] and the density ratio m n_s/rho, from the
// nodal state of the stage. With f_s the parallel Maxwellian of the source, n_s M(v_par; u_s.b,
// T_s/m), integrated over v_perp, the normalized F = int f dv_perp / n in w = (v_par - u.b)/xi
// receives S_F = (xi/n) f_s(u.b + xi w), the Maxwellian in w with density n_s/n, flow
// (u_s - u).b/xi and thermal speed squared T_s/(m xi^2), and S_G = (T_s/(m xi^2)) S_F (G is the
// perpendicular energy per xi^2: the source carries T_s per particle; a perpendicular drift of
// the source relative to the flow is neglected). The normalization change -(m n_s/rho) [F, G]
// is added separately as a product with f.
void
vm_pkpm_species_source_calc_dist(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_source *src
)
{
  if (src->source_id == GKYL_NO_SOURCE || src->scale == 0.0) {
    return;
  }
  struct timespec tm = gkyl_wall_clock();
  gkyl_pkpm_lte_proj_on_basis_advance(
    src->proj_lte, &app->local, &s->kinetic->local, src->moms_lte, s->fluid->pkpm.rho,
    s->fluid->pkpm.u, s->fluid->pkpm.xi, app->field->bvar, src->f_src
  );
  gkyl_vlasov_position_map_rescale_jacobpos(
    app->pos_map, &s->kinetic->basis, &s->kinetic->local, src->f_src, src->f_src
  );
  gkyl_dg_div_op_range(
    src->div_mem, &app->basis, 0, src->n_ratio, 0, src->n_src, 0, s->fluid->pkpm.rho, &app->local
  );
  app->stat.species_rhs_tm += gkyl_time_diff_now_sec(tm);
}

// Kinetic source of the stage into the configuration-pass right-hand side (before the
// closures, which keep the constraints exact): scale [J S_F, J S_G] - scale (m n_s/rho) f.
void
vm_pkpm_species_source_kinetic_rhs(
  gkyl_vlasov_app *app, struct vm_species *kin, struct vm_pkpm_source *src,
  const struct gkyl_array *fin, struct gkyl_array *rhs
)
{
  if (src->source_id == GKYL_NO_SOURCE || src->scale == 0.0) {
    return;
  }
  struct timespec tm = gkyl_wall_clock();
  // the source distribution is gyrotropic: it adds to the [F, G] blocks only
  gkyl_array_accumulate_offset_range(
    rhs, src->scale, src->f_src, PKPM_DIST_F * kin->basis.num_basis, &kin->local
  );
  // Normalization change: the density source removes (m n_s / rho) of every normalized
  // distribution [F, G, M0_perp, N_perp].
  vm_pkpm_species_accumulate_conf_phase(app, kin, rhs, -src->scale, src->n_ratio, fin);
  app->stat.species_rhs_tm += gkyl_time_diff_now_sec(tm);
}

void
vm_pkpm_species_source_write(
  gkyl_vlasov_app *app, struct vlasov_species *s, struct vm_pkpm_source *src, double tm, int frame
)
{
  if (src->source_id == GKYL_NO_SOURCE || !s->kinetic->info.source.write_source) {
    return;
  }
  struct gkyl_msgpack_data *mt = vlasov_array_meta_new((struct vlasov_output_meta){
    .frame = frame,
    .stime = tm,
    .poly_order = app->poly_order,
    .basis_type = app->basis.id,
  });
  const char *fmt = "%s-%s_source_fluid_%d.gkyl";
  int sz = gkyl_calc_strlen(fmt, app->name, s->name, frame);
  char fileNm[sz + 1];
  snprintf(fileNm, sizeof fileNm, fmt, app->name, s->name, frame);
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, src->fluid_src_host, fileNm);
  vlasov_array_meta_release(mt);
}

void
vm_pkpm_species_source_release(const gkyl_vlasov_app *app, const struct vm_pkpm_source *src)
{
  if (src->source_id == GKYL_NO_SOURCE) {
    return;
  }
  gkyl_pkpm_lte_proj_on_basis_release(src->proj_lte);
  gkyl_dg_bin_op_mem_release(src->div_mem);
  gkyl_array_release(src->moms_lte);
  gkyl_array_release(src->fluid_src_host);
  gkyl_array_release(src->fluid_src);
  gkyl_array_release(src->f_src);
  gkyl_array_release(src->n_ratio);
  gkyl_array_release(src->n_src);
}
