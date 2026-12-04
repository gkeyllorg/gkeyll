#include <assert.h>
#include <gkyl_gyrokinetic_priv.h>

// Convert the existing neutral integrated moments to particle number or energy.
static double
gk_neut_species_balance_moment(
  const struct gk_species *gkns, enum gkyl_gyrokinetic_balance_diag type, const double *vals
)
{
  if (type == GKYL_GK_BALANCE_PARTICLE) {
    return gkns->is_fluid ? vals[0] / gkns->info.mass : vals[0];
  }
  assert(type == GKYL_GK_BALANCE_ENERGY);
  // Fluid diagnostics contain flow and thermal energy; kinetic M2 is twice E/m.
  return gkns->is_fluid ? vals[4] + vals[5] : 0.5 * gkns->info.mass * vals[gkns->info.vdim + 1];
}

// Sum the selected neutral boundary moment, counting each MPI boundary plane once.
static double
gk_neut_species_balance_bflux_tot(
  gkyl_gyrokinetic_app *app, struct gk_boundary_fluxes *bflux, struct gk_species_balance *bal,
  int d, double tm
)
{
  int bm = -1;
  for (int m = 0; m < bflux->num_calc_integ_moms; m++) {
    enum gkyl_distribution_moments type = bflux->moms_op[bflux->calc_integ_mom_idx[m]].type;
    if (type == bal->integ_mom[GK_SPECIES_BALANCE_TERM_BFLUX][d]) {
      bm = m;
      break;
    }
  }
  assert(bm >= 0);

  double bflux_tot_local = 0.0, bflux_tot = 0.0;
  for (int b = 0; b < bflux->num_boundaries; b++) {
    int dir = bflux->boundaries_dir[b];
    bool owns = bflux->boundaries_edge[b] == GKYL_LOWER_EDGE ?
                  app->local.lower[dir] == app->global.lower[dir] :
                  app->local.upper[dir] == app->global.upper[dir];
    // Boundary diagnostics already sum over comm_plane; only one rank contributes.
    for (int k = 0; k < app->cdim; k++) {
      if (k != dir) {
        owns = owns && app->local.lower[k] == app->global.lower[k];
      }
    }
    if (owns) {
      gkyl_dynvec diag = bflux->intmom[b * bflux->num_calc_integ_moms + bm];
      double vals[gkyl_dynvec_ncomp(diag)];
      bool has_last = gkyl_dynvec_getlast(diag, vals);
      assert(has_last && gkyl_dynvec_getlast_tm(diag) == tm);
      bflux_tot_local += vals[bal->integ_comp[GK_SPECIES_BALANCE_TERM_BFLUX][d]];
    }
  }
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 1, &bflux_tot_local, &bflux_tot);
  return bflux_tot;
}

void
gk_neut_species_balance_pre_init(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, struct gk_species_balance *bal,
  enum gkyl_species_bflux_type *bflux_type, struct gkyl_phase_diagnostics_inp *add_moms
)
{
  *bal = (struct gk_species_balance){};
  bal->calc_func = gk_neut_species_balance_calc;
  bal->write_func = gk_neut_species_balance_write;
  if (gkns->info.is_static) {
    return;
  }

  // Include every balance requested by either the neutral species or the app.
  assert(gkns->info.num_balance_diags <= GKYL_GK_BALANCE_COUNT);
  for (int i = 0; i < gkns->info.num_balance_diags + app->gkbal.num_diags; i++) {
    enum gkyl_gyrokinetic_balance_diag type =
      i < gkns->info.num_balance_diags ? gkns->info.balance_diags[i] :
                                         app->gkbal.diag_types[i - gkns->info.num_balance_diags];
    assert(type >= 0 && type < GKYL_GK_BALANCE_COUNT);
    bool found = false;
    for (int d = 0; d < bal->num_diags; d++) {
      found = found || bal->diag_types[d] == type;
    }
    if (!found) {
      bal->diag_types[bal->num_diags++] = type;
    }
  }
  if (bal->num_diags == 0 || gkns->is_fluid) {
    return;
  }

  // Kinetic boundary diagnostics use M0M1M2, with number and energy in one moment.
  for (int dir = 0; dir < app->cdim; dir++) {
    if (gkns->bc_is_np[dir] && (gkns->lower_bc[dir].type != GKYL_BC_GK_SPECIES_ZERO_FLUX ||
                                gkns->upper_bc[dir].type != GKYL_BC_GK_SPECIES_ZERO_FLUX)) {
      bal->has_term[GK_SPECIES_BALANCE_TERM_BFLUX] = true;
    }
  }
  if (!bal->has_term[GK_SPECIES_BALANCE_TERM_BFLUX]) {
    return;
  }
  add_moms->integrated_diag_moments[add_moms->num_integrated_diag_moments++] = GKYL_F_MOMENT_M0M1M2;
  *bflux_type = GK_SPECIES_BFLUX_CALC_FLUX_STEP_MOMS_DIAGS;
  for (int d = 0; d < bal->num_diags; d++) {
    bal->integ_mom[GK_SPECIES_BALANCE_TERM_BFLUX][d] = GKYL_F_MOMENT_M0M1M2;
    bal->integ_comp[GK_SPECIES_BALANCE_TERM_BFLUX][d] =
      bal->diag_types[d] == GKYL_GK_BALANCE_PARTICLE ? 0 : gkns->info.vdim + 1;
  }
}

void
gk_neut_species_balance_calc(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, struct gk_species_balance *bal, double tm,
  double dt
)
{
  if (bal->num_diags == 0) {
    return;
  }
  double moments[gkns->integ_moms.ops[0].num_mom];
  bool has_last = gkyl_dynvec_getlast(gkns->integ_moms.diag[0], moments);
  assert(has_last && gkyl_dynvec_getlast_tm(gkns->integ_moms.diag[0]) == tm);
  for (int d = 0; d < bal->num_diags; d++) {
    enum gkyl_gyrokinetic_balance_diag type = bal->diag_types[d];
    double vals[GK_SPECIES_BALANCE_COMP_COUNT] = {0.0};
    bal->mom[d] = gk_neut_species_balance_moment(gkns, type, moments);
    if (dt > 0.0) {
      // Sources follow the charged-species convention: sample the current source moments.
      if (gkns->src.source_id) {
        gkyl_dynvec src = gkns->src.integ_moms.diag[0];
        double source[gkyl_dynvec_ncomp(src)];
        has_last = gkyl_dynvec_getlast(src, source);
        assert(has_last && gkyl_dynvec_getlast_tm(src) == tm);
        vals[GK_SPECIES_BALANCE_COMP_SRC] = gk_neut_species_balance_moment(gkns, type, source);
      }
      if (bal->has_term[GK_SPECIES_BALANCE_TERM_BFLUX]) {
        double factor = type == GKYL_GK_BALANCE_PARTICLE ? 1.0 : 0.5 * gkns->info.mass;
        vals[GK_SPECIES_BALANCE_COMP_BFLUX] =
          factor * gk_neut_species_balance_bflux_tot(app, &gkns->bflux, bal, d, tm);
      }
      gkyl_dynvec fdot = gkns->fdot_integ_moms.diag[0];
      double rate[gkyl_dynvec_ncomp(fdot)];
      has_last = gkyl_dynvec_getlast(fdot, rate);
      assert(has_last && gkyl_dynvec_getlast_tm(fdot) == tm);
      vals[GK_SPECIES_BALANCE_COMP_MOM_DOT] = gk_neut_species_balance_moment(gkns, type, rate);
      // Reaction terms remain in the residual, as for charged species.
      vals[GK_SPECIES_BALANCE_COMP_ERR] = vals[GK_SPECIES_BALANCE_COMP_SRC] -
                                          vals[GK_SPECIES_BALANCE_COMP_BFLUX] -
                                          vals[GK_SPECIES_BALANCE_COMP_MOM_DOT];
      vals[GK_SPECIES_BALANCE_COMP_ERR_NORM] = vals[GK_SPECIES_BALANCE_COMP_ERR] * dt / bal->mom[d];
    }
    gkyl_dynvec_append(bal->diag[d], tm, vals);
  }
}

void
gk_neut_species_balance_write(
  gkyl_gyrokinetic_app *app, struct gk_species *gkns, struct gk_species_balance *gksbal
)
{
  struct timespec wst = gkyl_wall_clock();
  gk_species_balance_write_diag(
    app, gkns->info.name, gkns->io_meta_basic_len, gkns->io_meta_basic, gksbal
  );
  app->stat.n_neut_diag_io += gksbal->num_diags;
  app->stat.neut_species_diag_io_tm += gkyl_time_diff_now_sec(wst);
}
