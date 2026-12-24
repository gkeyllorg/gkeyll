#include <assert.h>
#include <gkyl_vlasov_priv.h>

// Collisions of the species with a fluid aspect (PKPM species and DG Euler fluids with
// gas_gamma = 5/3) with static fluid species. A static species is a reservoir at its flow and
// temperature, so the collisions of a species s with the static species n are sources of s alone:
// with the exchange coefficients K_sn of the Greene closure (the rates of the pairs, as in the
// exchange, vm_coll_exchange.c), a friction and a relaxation of its internal energy,
//
//   dM_s/dt = -nu_s M_s + V_s,   de_s/dt = -lam_s e_s + C_s + P_s
//
// (gkyl_fluid_coll_static). They are sources of the fluid state, taken where the Lorentz force
// is:
// - In the source step of the staggered split (vlasov_update_op_split), in the solve of the
//   fluid-EM coupling: that of Euler fluids takes them with the collisions of the fluids with each
//   other (gkyl_fluid_em_coupling_coll_node.h), and that of PKPM species integrates them exactly
//   with the other forces at their time-centred values (gkyl_dg_calc_fluid_em_coupling). The
//   friction damps for any nu dt, and its balance with the Lorentz force is a steady state of the
//   step. A run without a field takes the source step for them alone. The coefficients are those
//   of the fluid states at the start of the source step, and in its further iterations those of
//   the time-centred state of the iteration before (vm_coll_exchange_source_centre).
// - With explicit sources (use_explicit_sources), in the right-hand side of the fluid state in
//   every stage, with their rate in the rate of the step bound of the species.
// The kinetic operator of a PKPM species takes the frequency of its static partners as that of
// any partner (vm_pkpm_species_coll_cross.c, vm_coll_exchange.c).
//
// Diagnostics: the gains of a species from each static species (and their opposites, the gains
// of the static species) are recorded with those of the exchange.

// Exchange coefficient of the species with each of its static partners and the coefficients of
// its friction and relaxation, from the node values of the species and of the partners.
static void
vm_coll_static_coefs(gkyl_vlasov_app *app, struct vlasov_species *s)
{
  struct vm_coll_cross *cross = s->coll_cross;
  for (int k = 0; k < cross->num_static; ++k) {
    int i = cross->static_idx[k];
    const struct vlasov_species *other = cross->collide_with[i];
    vm_coll_cross_pair_nu(app, s, i);
    gkyl_pkpm_coll_cross_coef(
      cross->up, &app->local, s->mass, other->mass, cross->nu_self, cross->nu_other,
      cross->prim_fluid, other->coll_cross->prim_fluid, cross->coef[i]
    );
  }
  gkyl_fluid_coll_static_coefs(cross->up_static, &app->local, cross->fric);
}

// The gains of a species from its static partners over dt at the averages avg, integrated over
// the cells of this rank, into the record rec, with their opposites for the static species.
static void
vm_coll_static_gains(
  gkyl_vlasov_app *app, struct vlasov_species *s, double dt, const struct gkyl_array *avg,
  double rec[GKYL_MAX_SPECIES][4 * GKYL_MAX_SPECIES]
)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  struct vm_coll_cross *cross = s->coll_cross;
  gkyl_fluid_coll_static_transfer(
    cross->up_static, &app->local, dt, app->jacob_nodes, avg, cross->static_transfer
  );
  int num_gains = 4 * cross->num_static;
  double gains[4 * GKYL_MAX_SPECIES];
  if (app->use_gpu) {
    gkyl_array_reduce_range(exch->diag_red, cross->static_transfer, GKYL_SUM, &app->local);
    gkyl_cu_memcpy(gains, exch->diag_red, sizeof(double[num_gains]), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(gains, cross->static_transfer, GKYL_SUM, &app->local);
  }
  int d = exch->diag_pos[s - app->species];
  for (int k = 0; k < cross->num_static; ++k) {
    int i = cross->static_idx[k];
    int d_other = exch->diag_pos[cross->collide_with[i] - app->species];
    int i_other = cross->other_idx[i];
    for (int c = 0; c < 4; ++c) {
      double gain = app->grid.cellVolume * gains[4 * k + c];
      rec[d][4 * i + c] = gain;
      rec[d_other][4 * i_other + c] = -gain;
    }
  }
}

void
vm_coll_static_init(gkyl_vlasov_app *app)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  int num_nodes = app->basis.num_basis;
  for (int f = 0; f < exch->num_fric; ++f) {
    struct vlasov_species *s = exch->fric_species[f];
    struct vm_coll_cross *cross = s->coll_cross;
    struct gkyl_fluid_coll_static_inp inp = {
      .conf_basis = &app->basis,
      .mass = s->mass,
      .num_partners = cross->num_static,
      .prim = cross->prim_fluid,
      .use_gpu = app->use_gpu,
    };
    for (int k = 0; k < cross->num_static; ++k) {
      int i = cross->static_idx[k];
      const struct vlasov_species *other = cross->collide_with[i];
      inp.partner_mass[k] = other->mass;
      inp.partner_prim[k] = other->coll_cross->prim_fluid;
      inp.coef[k] = cross->coef[i];
    }
    cross->up_static = gkyl_fluid_coll_static_inew(&inp);
    cross->fric =
      mkarr(app->use_gpu, GKYL_FLUID_COLL_STATIC_NUM_COEF * num_nodes, app->local_ext.volume);
    gkyl_array_clear(cross->fric, 0.0);
    cross->fric_avg =
      mkarr(app->use_gpu, GKYL_FLUID_COLL_STATIC_NUM_AVG * num_nodes, app->local_ext.volume);
    gkyl_array_clear(cross->fric_avg, 0.0);
    cross->static_transfer = mkarr(app->use_gpu, 4 * cross->num_static, app->local_ext.volume);
  }
}

void
vm_coll_static_source_coefs(gkyl_vlasov_app *app)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  // the node values of the static species (their only state) and of their partners
  for (int n = 0; n < exch->num_static; ++n) {
    struct vlasov_species *s = exch->statics[n];
    vm_coll_cross_prim_nodal(app, s, s->fluid->fluid);
  }
  for (int f = 0; f < exch->num_fric; ++f) {
    struct vlasov_species *s = exch->fric_species[f];
    vm_coll_cross_prim_nodal(app, s, s->fluid->fluid);
    vm_coll_static_coefs(app, s);
  }
}

void
vm_coll_static_source_coefs_nodal(gkyl_vlasov_app *app)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  for (int f = 0; f < exch->num_fric; ++f) {
    vm_coll_static_coefs(app, exch->fric_species[f]);
  }
}

void
vm_coll_static_source_record(gkyl_vlasov_app *app, double dt)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  for (int f = 0; f < (exch->has_diag ? exch->num_fric : 0); ++f) {
    struct vlasov_species *s = exch->fric_species[f];
    vm_coll_static_gains(app, s, dt, s->coll_cross->fric_avg, exch->diag_src);
  }
}

void
vm_coll_static_source_commit(gkyl_vlasov_app *app)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  for (int d = 0; d < (exch->has_diag ? exch->num_diag : 0); ++d) {
    for (int c = 0; c < 4 * exch->diag_num_partners[d]; ++c) {
      exch->diag_total[d][c] += exch->diag_src[d][c];
    }
  }
}

void
vm_coll_static_rhs(
  gkyl_vlasov_app *app, struct vlasov_species *s, const struct gkyl_array *fluid,
  const struct gkyl_array *jacob, struct gkyl_array *rhs
)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  struct vm_coll_cross *cross = s->coll_cross;
  if (!exch->fric_explicit || cross->num_static == 0) {
    return;
  }
  // the node values of the stage state (those of the static species are formed with the self
  // moments of the stage)
  vm_coll_cross_prim_nodal(app, s, fluid);
  vm_coll_static_coefs(app, s);
  gkyl_fluid_coll_static_rhs(
    cross->up_static, &app->local, jacob, cross->fric, cross->fric_avg, s->fluid->cflrate, rhs
  );
  if (exch->has_diag) {
    vm_coll_static_gains(app, s, 1.0, cross->fric_avg, exch->diag_rate);
  }
}

void
vm_coll_static_stage_record(gkyl_vlasov_app *app, int stage, double dt)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  // Weight of the forward-Euler step of each stage in the state the step ends at (1/6, 1/6 and
  // 2/3 of dt): that of the gains of a stage, over its step dt, dt/4 and 2 dt/3.
  static const double stage_weight[3] = {1.0 / 6.0, 2.0 / 3.0, 1.0};
  double weight = stage_weight[stage - 1] * dt;
  bool has_record = exch->has_diag && exch->fric_explicit;
  for (int f = 0; f < (has_record ? exch->num_fric : 0); ++f) {
    const struct vlasov_species *s = exch->fric_species[f];
    const struct vm_coll_cross *cross = s->coll_cross;
    for (int k = 0; k < cross->num_static; ++k) {
      int i = cross->static_idx[k];
      // the gains of the species from the static one, and of the static one from the species
      int entry[2][2] = {
        {exch->diag_pos[s - app->species], 4 * i},
        {exch->diag_pos[cross->collide_with[i] - app->species], 4 * cross->other_idx[i]}
      };
      for (int side = 0; side < 2; ++side) {
        double *step = &exch->diag_step[entry[side][0]][entry[side][1]];
        double *total = &exch->diag_total[entry[side][0]][entry[side][1]];
        const double *rate = &exch->diag_rate[entry[side][0]][entry[side][1]];
        for (int c = 0; c < 4; ++c) {
          step[c] = (stage == 1 ? 0.0 : step[c]) + weight * rate[c];
          total[c] += stage == 3 ? step[c] : 0.0;
        }
      }
    }
  }
}
