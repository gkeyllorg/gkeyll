#include <assert.h>
#include <math.h>
#include <gkyl_vlasov_priv.h>

// Cross-species collisions of the species with a fluid aspect, PKPM species and DG Euler fluids
// with gas_gamma = 5/3: the momentum and energy exchange between their fluid states at the
// configuration-space nodes. A frequency with a partner is the profile of the input function, or,
// without one, the Spitzer frequency
//   nu_sr = nu_frac alpha_E (m_s + m_r) / (2 m_s) n_r / (vtsq_s + vtsq_r)^(3/2),
// with the constant part alpha_E of Morse's energy-exchange coefficient at the reference
// parameters (no magnetic field in the Coulomb logarithm), so m_s n_s nu_sr = m_r n_r nu_rs.
//
// The exchange is one backward-Euler step over all species in each SSP-RK3 stage
// (vlasov_update_implicit.c), which conserves the momentum and energy of the species at every
// node, never lowers their entropy, and does not depend on the collision operators or on their
// time integration. A static fluid species is a partner whose state the step does not change: the
// others relax to its flow and temperature, and what they exchange with it leaves or enters the
// totals. A PKPM
// species adds the rate its partners give its kinetic operator (vm_pkpm_species_coll_cross.c); a
// fluid has no operator of its own.
//
// The step is that of gkyl_fluid_coll_cross. Newtonian species (Euler fluids, PKPM species)
// collide through the Greene closure with the exchange coefficient K above, and a run with such
// pairs only takes its linear step. Special relativistic Euler fluids collide with each other
// through Coulomb collisions (the Beliaev-Budker operator between drifting Maxwell-Juttner
// distributions), with the coefficient of the pair from the same reference parameters and nu_frac
// (vm_coll_exchange_sr_coef); a run with such a pair takes the Newton solve for all of its pairs.

// The collisions input of a species with a fluid aspect.
static const struct gkyl_vlasov_collisions *
vm_coll_cross_inp(const struct vlasov_species *s)
{
  return s->type == GKYL_SPECIES_PKPM ? &s->kinetic->info.collisions : &s->fluid->info.collisions;
}

void
vm_coll_cross_prim_none(
  gkyl_vlasov_app *app, struct vlasov_species *s, const struct gkyl_array *fluid
)
{
}

void
vm_coll_cross_moms_none(gkyl_vlasov_app *app, struct vlasov_species *s)
{
}

void
vm_coll_cross_prim_nodal(
  gkyl_vlasov_app *app, struct vlasov_species *s, const struct gkyl_array *fluid
)
{
  gkyl_pkpm_coll_cross_prim(
    s->coll_cross->up, &app->local, s->mass, app->pos_map->jacob_pos_gauss, fluid,
    s->coll_cross->prim_fluid
  );
}

void
vm_coll_cross_pair_nu(gkyl_vlasov_app *app, struct vlasov_species *s, int i)
{
  struct vm_coll_cross *cross = s->coll_cross;
  const struct vm_coll_cross *other = cross->collide_with[i]->coll_cross;
  int pos = cross->other_idx[i];
  gkyl_pkpm_coll_nu_advance(
    cross->up_cross_nu[i], &app->local, cross->nu_ref[i], cross->prim_fluid, other->prim_fluid,
    cross->nu_self
  );
  gkyl_pkpm_coll_nu_advance(
    other->up_cross_nu[pos], &app->local, other->nu_ref[pos], other->prim_fluid, cross->prim_fluid,
    cross->nu_other
  );
}

void
vm_coll_cross_ref_params(const struct gkyl_vlasov_collisions *coll, double ref[4])
{
  ref[0] = coll->den_ref ? coll->den_ref : 1.0;
  ref[1] = coll->temp_ref ? coll->temp_ref : 1.0;
  ref[2] = coll->hbar ? coll->hbar : 1.0;
  ref[3] = coll->eps0 ? coll->eps0 : 1.0;
}

// Position of the species named nm among the partners of the input coll: among all of them, or
// (in_exchange) among those with a fluid aspect, which are the ones in the exchange. -1 if absent.
static int
vm_coll_cross_partner_pos(
  const gkyl_vlasov_app *app, const struct gkyl_vlasov_collisions *coll, const char *nm,
  bool in_exchange
)
{
  int pos = 0;
  for (int j = 0; j < coll->num_cross_collisions; ++j) {
    if (0 == strcmp(coll->collide_with[j], nm)) {
      return pos;
    }
    bool is_kinetic = vlasov_find_species(app, coll->collide_with[j])->type == GKYL_SPECIES_VLASOV;
    pos += (in_exchange && is_kinetic) ? 0 : 1;
  }
  return -1;
}

// Whether a side of an entry of the collision rates stands for a species, and (is_named) whether
// by its name.
static bool
vm_coll_rate_side_has(
  const struct gkyl_vlasov_coll_side *side, const struct vlasov_species *s, bool *is_named
)
{
  *is_named = side->kind == GKYL_VLASOV_COLL_SIDE_NAMED;
  if (side->kind == GKYL_VLASOV_COLL_SIDE_CHARGED) {
    return s->charge != 0.0;
  }
  if (side->kind == GKYL_VLASOV_COLL_SIDE_NEUTRAL) {
    return s->charge == 0.0;
  }
  for (int k = 0; k < side->num_species; ++k) {
    if (0 == strcmp(side->species[k], s->name)) {
      return true;
    }
  }
  return false;
}

// The entry of the collision rates for the pair of the species s and r, NULL if there is none:
// the entry that names the most species of the pair (two entries that name as many are an
// error). is_swapped: s is of the second side of the entry and r of its first side.
static const struct gkyl_vlasov_coll_rate *
vm_coll_rate_find(
  const gkyl_vlasov_app *app, const struct vlasov_species *s, const struct vlasov_species *r,
  bool *is_swapped
)
{
  const struct vm_coll_exchange *exch = &app->coll_exchange;
  const struct gkyl_vlasov_coll_rate *found = 0;
  int found_rank = -1, num_found = 0;
  for (int e = 0; e < exch->num_rates_inp; ++e) {
    const struct gkyl_vlasov_coll_rate *rate = &exch->rates_inp[e];
    // the species taken in the order of the species list, so that both see the same pair
    const struct vlasov_species *first = s < r ? s : r, *second = s < r ? r : s;
    for (int swap = 0; swap < 2; ++swap) {
      bool named[2];
      if (vm_coll_rate_side_has(&rate->side[swap], first, &named[0]) &&
          vm_coll_rate_side_has(&rate->side[1 - swap], second, &named[1])) {
        int rank = named[0] + named[1];
        num_found = rank > found_rank ? 1 : num_found + (rank == found_rank);
        if (rank > found_rank) {
          found = rate;
          found_rank = rank;
          *is_swapped = (first == s) == (swap == 1);
        }
        break; // an entry that holds the pair both ways holds it once
      }
    }
  }
  if (num_found > 1) {
    gkyl_exit(
      "vm_coll_exchange: two entries of the collision rates hold the same pair of species with the same rank (both by name, one by name, or both by kind)."
    );
  }
  return found;
}

// The frequency updater of the species s with its partner r for an entry of the collision rates:
// nu_sr = nu_ref n_r G(vtsq_s + vtsq_r) with nu_ref = nu_frac / m_s and the table of
// G(w) = mu k(mu w), mu the reduced mass of the pair, on the temperatures of the entry
// (T_sr = mu w), so that m_s n_s nu_sr = nu_frac mu n_s n_r k.
static struct gkyl_pkpm_coll_nu *
vm_coll_rate_updater_new(
  const gkyl_vlasov_app *app, const struct gkyl_vlasov_coll_rate *rate, bool is_swapped,
  const struct vlasov_species *s, const struct vlasov_species *r
)
{
  const struct gkyl_vlasov_coll_rate_law *law = &rate->momentum;
  int num_temp = law->num_temp > 0 ? law->num_temp : 256;
  const struct vlasov_species *first = is_swapped ? r : s, *second = is_swapped ? s : r;
  struct gkyl_vlasov_coll_pair pair = {
    .mass = {first->mass, second->mass},
    .charge = {first->charge, second->charge},
  };
  double mu = s->mass * r->mass / (s->mass + r->mass);
  double ln_lower = log(law->temp_lower), ln_upper = log(law->temp_upper);
  double *table = gkyl_malloc(sizeof(double[num_temp]));
  for (int i = 0; i < num_temp; ++i) {
    double temp = exp(ln_lower + i * (ln_upper - ln_lower) / (num_temp - 1));
    double coef = law->func ? law->func(temp, &pair, law->ctx) : law->rate[i];
    if (!(coef > 0.0)) {
      gkyl_exit(
        "vm_coll_exchange: a rate coefficient of the collision rates is not positive at a temperature of its entry."
      );
    }
    table[i] = log(mu * coef);
  }
  struct gkyl_pkpm_coll_nu *up = gkyl_pkpm_coll_nu_inew(&(struct gkyl_pkpm_coll_nu_inp){
    .conf_basis = &app->basis,
    .num_table = num_temp,
    .table = table,
    .ln_w_lower = ln_lower - log(mu),
    .ln_w_upper = ln_upper - log(mu),
    .use_gpu = app->use_gpu,
  });
  gkyl_free(table);
  return up;
}

void
vm_coll_exchange_check_rates(const gkyl_vlasov_app *app)
{
  const struct vm_coll_exchange *exch = &app->coll_exchange;
  if (exch->num_rates_inp < 0 || exch->num_rates_inp > GKYL_VLASOV_MAX_COLL_RATES) {
    gkyl_exit("vm_coll_exchange: num_coll_rates is out of range.");
  }
  for (int e = 0; e < exch->num_rates_inp; ++e) {
    const struct gkyl_vlasov_coll_rate *rate = &exch->rates_inp[e];
    for (int d = 0; d < 2; ++d) {
      const struct gkyl_vlasov_coll_side *side = &rate->side[d];
      bool is_named = side->kind == GKYL_VLASOV_COLL_SIDE_NAMED;
      if (is_named && (side->num_species < 1 || side->num_species > GKYL_MAX_SPECIES)) {
        gkyl_exit("vm_coll_exchange: a side of an entry of the collision rates names no species.");
      }
      for (int k = 0; is_named && k < side->num_species; ++k) {
        if (!vlasov_find_species(app, side->species[k])) {
          gkyl_exit("vm_coll_exchange: an entry of the collision rates names an unknown species.");
        }
      }
    }
    const struct gkyl_vlasov_coll_rate_law *law = &rate->momentum;
    bool has_func = law->func != 0, has_table = law->rate != 0;
    if (has_func == has_table || (has_table && law->num_temp < 2) || law->num_temp == 1 ||
        law->num_temp < 0 || !(law->temp_lower > 0.0 && law->temp_upper > law->temp_lower)) {
      gkyl_exit(
        "vm_coll_exchange: an entry of the collision rates needs a function or a table (not both), with at least two temperatures 0 < temp_lower < temp_upper."
      );
    }
  }
}

// Every partner must list this species. The rate of a pair is that of the cross_nu functions of
// both species, of the entry of the collision rates of the app for the pair, or, for two charged
// species without either, the Spitzer one.
void
vm_coll_cross_partners_init(gkyl_vlasov_app *app, struct vlasov_species *s, int num_partners)
{
  struct vm_coll_cross *cross = s->coll_cross;
  const struct gkyl_vlasov_collisions *coll = vm_coll_cross_inp(s);

  int num_nodes = app->basis.num_basis;
  double nu_frac = coll->nu_frac > 0.0 ? coll->nu_frac : 1.0;
  double ref_self[4];
  vm_coll_cross_ref_params(coll, ref_self);
  double mass_self = s->mass;

  cross->num_cross_collisions = 0;
  cross->num_kin_partners = 0;
  for (int j = 0; j < num_partners; ++j) {
    struct vlasov_species *other = vlasov_find_species(app, coll->collide_with[j]);
    if (other->type == GKYL_SPECIES_VLASOV) {
      // A kinetic partner (frequencies given on both sides): the node values of its moments and
      // the two frequencies of the pair.
      const struct gkyl_vlasov_collisions *other_coll = &other->kinetic->info.collisions;
      int pos = vm_coll_cross_partner_pos(app, other_coll, s->name, false);
      assert(pos >= 0 && coll->cross_nu[j] && other_coll->cross_nu[pos]);
      double other_nu_frac = other_coll->nu_frac > 0.0 ? other_coll->nu_frac : 1.0;
      int k = cross->num_kin_partners++;
      cross->kin_partner[k] = other;
      cross->kin_nu_self[k] =
        vm_pkpm_species_coll_profile_new(app, coll->cross_nu[j], coll->cross_nu_ctx[j], nu_frac);
      cross->kin_nu_other[k] = vm_pkpm_species_coll_profile_new(
        app, other_coll->cross_nu[pos], other_coll->cross_nu_ctx[pos], other_nu_frac
      );
      cross->kin_prim[k] = other->kinetic->lbo.prim_nodal;
      s->fluid->pkpm.kin_exch[k] = other->kinetic->lbo.exch[pos];
      continue;
    }

    const struct gkyl_vlasov_collisions *other_coll = vm_coll_cross_inp(other);
    int i = cross->num_cross_collisions++;
    cross->collide_with[i] = other;
    cross->other_idx[i] = vm_coll_cross_partner_pos(app, other_coll, s->name, true);
    assert(cross->other_idx[i] >= 0);
    bool has_cross_nu = coll->cross_nu[j] != 0;
    if (has_cross_nu !=
        (other_coll->cross_nu[vm_coll_cross_partner_pos(app, other_coll, s->name, false)] != 0)) {
      gkyl_exit(
        "vm_coll_exchange: the cross-collision frequencies (cross_nu) of a pair of species are given by both or by neither."
      );
    }
    bool is_swapped = false;
    const struct gkyl_vlasov_coll_rate *rate =
      has_cross_nu ? 0 : vm_coll_rate_find(app, s, other, &is_swapped);
    bool is_spitzer = !has_cross_nu && !rate;
    if (is_spitzer && (s->charge == 0.0 || other->charge == 0.0)) {
      gkyl_exit(
        "vm_coll_exchange: a pair of species with a neutral one has no collision rate: give an entry of the collision rates of the app (coll_rates) or the cross-collision frequencies (cross_nu) of both."
      );
    }
    cross->up_cross_nu[i] = rate ? vm_coll_rate_updater_new(app, rate, is_swapped, s, other) :
                                   gkyl_pkpm_coll_nu_inew(&(struct gkyl_pkpm_coll_nu_inp){
                                     .conf_basis = &app->basis,
                                     .spitzer = is_spitzer,
                                     .vtsq_min = 0.0,
                                     .use_gpu = app->use_gpu,
                                   });
    if (rate) {
      cross->nu_ref[i] = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);
      gkyl_array_clear(cross->nu_ref[i], nu_frac / mass_self);
    } else if (is_spitzer) {
      double ref_other[4];
      vm_coll_cross_ref_params(other_coll, ref_other);
      double mass_other = other->mass;
      double alpha_E = gkyl_calc_Morse_alpha_E_const(
        ref_self[0], ref_other[0], mass_self, mass_other, s->charge, other->charge, ref_self[1],
        ref_other[1], 0.0, ref_self[3], ref_self[2]
      );
      cross->nu_ref[i] = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);
      gkyl_array_clear(
        cross->nu_ref[i], nu_frac * alpha_E * (mass_self + mass_other) / (2.0 * mass_self)
      );
    } else {
      cross->nu_ref[i] =
        vm_pkpm_species_coll_profile_new(app, coll->cross_nu[j], coll->cross_nu_ctx[j], nu_frac);
    }
    cross->coef[i] = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);
  }
  if (s->type == GKYL_SPECIES_PKPM) {
    s->fluid->pkpm.num_kin_exch = cross->num_kin_partners;
  }
  cross->prim_fluid = mkarr(app->use_gpu, 5 * num_nodes, app->local_ext.volume);
  cross->nu_self = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);
  cross->nu_other = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);
  cross->temp_ratio = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);
}

void
vm_coll_cross_partners_release(const struct vm_coll_cross *cross)
{
  for (int i = 0; i < cross->num_cross_collisions; ++i) {
    gkyl_array_release(cross->nu_ref[i]);
    gkyl_array_release(cross->coef[i]);
  }
  for (int k = 0; k < cross->num_kin_partners; ++k) {
    gkyl_array_release(cross->kin_nu_self[k]);
    gkyl_array_release(cross->kin_nu_other[k]);
  }
  for (int i = 0; i < cross->num_cross_collisions; ++i) {
    gkyl_pkpm_coll_nu_release(cross->up_cross_nu[i]);
  }
  gkyl_array_release(cross->prim_fluid);
  gkyl_array_release(cross->nu_self);
  gkyl_array_release(cross->nu_other);
  gkyl_array_release(cross->temp_ratio);
}

// Coefficient kappa = q_s^2 q_r^2 ln(Lambda)/(8 pi eps0^2) of a pair of special relativistic Euler
// fluids, in the form that gives the Spitzer frequencies of the Newtonian exchange for slow drifts
// of cold species: kappa = (3/4) sqrt(pi/2) m_s m_r alpha, alpha the harmonic mean of
// nu_frac alpha_E of the two species (each with its reference parameters), as in the exchange
// coefficient of the Newtonian pair. Symmetric in the two species to the last bit.
static double
vm_coll_exchange_sr_coef(const struct vlasov_species *s, const struct vlasov_species *r)
{
  const struct vlasov_species *pair[2] = {s < r ? s : r, s < r ? r : s};
  double alpha[2];
  for (int e = 0; e < 2; ++e) {
    const struct vlasov_species *self = pair[e], *other = pair[1 - e];
    const struct gkyl_vlasov_collisions *coll = vm_coll_cross_inp(self);
    double ref_self[4], ref_other[4];
    vm_coll_cross_ref_params(coll, ref_self);
    vm_coll_cross_ref_params(vm_coll_cross_inp(other), ref_other);
    double nu_frac = coll->nu_frac > 0.0 ? coll->nu_frac : 1.0;
    alpha[e] = nu_frac * gkyl_calc_Morse_alpha_E_const(
                           ref_self[0], ref_other[0], self->mass, other->mass, self->charge,
                           other->charge, ref_self[1], ref_other[1], 0.0, ref_self[3], ref_self[2]
                         );
  }
  return 0.75 * sqrt(0.5 * M_PI) * s->mass * r->mass * 2.0 * alpha[0] * alpha[1] /
         (alpha[0] + alpha[1]);
}

// A fluid species in the exchange: the node values of its state and its partners. A special
// relativistic Euler fluid has its partners (other such fluids), the coefficients of the pairs and
// the temperature ratio only.
void
vm_fluid_species_coll_cross_init(gkyl_vlasov_app *app, struct vlasov_species *s)
{
  struct vm_coll_cross *cross = s->coll_cross;
  int num_partners = s->fluid->info.collisions.num_cross_collisions;
  bool is_sr = s->fluid->eqn_type == GKYL_EQN_SR_EULER;
  cross->num_cross_collisions = 0;
  cross->num_kin_partners = 0;
  cross->num_sr_partners = 0;
  cross->is_active = num_partners > 0 && !is_sr;
  cross->calc_prim = vm_coll_cross_prim_none;
  cross->calc_step_prim = vm_coll_cross_prim_none;
  cross->calc_moms = vm_coll_cross_moms_none;
  if (is_sr && num_partners > 0) {
    int num_nodes = app->basis.num_basis;
    for (int j = 0; j < num_partners; ++j) {
      struct vlasov_species *other =
        vlasov_find_species(app, s->fluid->info.collisions.collide_with[j]);
      cross->sr_partner[j] = other;
      cross->sr_coef[j] = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);
      gkyl_array_clear(cross->sr_coef[j], vm_coll_exchange_sr_coef(s, other));
    }
    cross->num_sr_partners = num_partners;
    cross->temp_ratio = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);
  }
  if (!cross->is_active) {
    return;
  }

  vm_coll_cross_partners_init(app, s, num_partners);
  cross->up = gkyl_pkpm_coll_cross_inew(&(struct gkyl_pkpm_coll_cross_inp){
    .conf_basis = &app->basis,
    .heat_fac = 1.0,
    .use_gpu = app->use_gpu,
  });
  // A fluid has no collision operator: its rate holds the sum of the frequencies with the
  // partners, which the exchange forms for every species.
  int num_nodes = app->basis.num_basis;
  cross->nu_kin_self = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);
  gkyl_array_clear(cross->nu_kin_self, 0.0);
  cross->nu_kin = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);

  // The node values of the stage state for the kinetic operators of PKPM partners, and those of
  // the state after its forward-Euler step for the exchange.
  cross->calc_prim = vm_coll_cross_prim_nodal;
  cross->calc_step_prim = vm_coll_cross_prim_nodal;
}

void
vm_fluid_species_coll_cross_release(const gkyl_vlasov_app *app, const struct vm_coll_cross *cross)
{
  if (cross->num_sr_partners > 0) {
    for (int j = 0; j < cross->num_sr_partners; ++j) {
      gkyl_array_release(cross->sr_coef[j]);
    }
    gkyl_array_release(cross->temp_ratio);
  }
  if (!cross->is_active) {
    return;
  }
  vm_coll_cross_partners_release(cross);
  gkyl_pkpm_coll_cross_release(cross->up);
  gkyl_array_release(cross->nu_kin_self);
  gkyl_array_release(cross->nu_kin);
}

// Exchange coefficient of every pair of Newtonian species, and the total frequency of each (self plus
// partners; read by the implicit BGK step of a PKPM species, rebuilt in the next stage otherwise),
// from the node values of the species.
static void
vm_coll_exchange_pair_coefs(gkyl_vlasov_app *app)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  for (int e = 0; e < exch->num_newtonian; ++e) {
    struct vlasov_species *s = exch->newtonian[e];
    struct vm_coll_cross *cross = s->coll_cross;
    gkyl_array_copy_range(cross->nu_kin, cross->nu_kin_self, &app->local);
    for (int i = 0; i < cross->num_cross_collisions; ++i) {
      const struct vlasov_species *other = cross->collide_with[i];
      vm_coll_cross_pair_nu(app, s, i);
      gkyl_pkpm_coll_cross_coef(
        cross->up, &app->local, s->mass, other->mass, cross->nu_self, cross->nu_other,
        cross->prim_fluid, other->coll_cross->prim_fluid, cross->coef[i]
      );
      gkyl_array_accumulate_range(cross->nu_kin, 1.0, cross->nu_self, &app->local);
    }
  }
}

// No species has partners.
static void
vm_coll_exchange_none(gkyl_vlasov_app *app, double dt, struct gkyl_array *fluid[])
{
}

// No species writes its gains.
static void
vm_coll_exchange_record_none(gkyl_vlasov_app *app, double dt, struct gkyl_array *fluid_exch[])
{
}

// Weight of the gains of each SSP-RK3 stage in the state the step ends at: the combinations
// after stage 1 carry 1/4 and then 2/3 of it, that after stage 2 carries 2/3.
static const double vm_coll_exchange_stage_weight[3] = {1.0 / 6.0, 2.0 / 3.0, 1.0};

// The gains of every species from its partners in the step of the present stage, from the states
// it gave (before their limiter), integrated over the cells of this rank and added to those of
// the step with the weight of the stage; the last stage completes the step.
static void
vm_coll_exchange_record_gains(gkyl_vlasov_app *app, double dt, struct gkyl_array *fluid_exch[])
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  const struct gkyl_array *jacob = app->pos_map->jacob_pos_gauss;
  for (int e = 0; e < exch->num_species; ++e) {
    const struct vlasov_species *s = exch->species[e];
    gkyl_pkpm_coll_cross_prim(
      s->coll_cross->up, &app->local, s->mass, jacob, fluid_exch[e], exch->diag_prim[e]
    );
  }
  gkyl_fluid_coll_cross_transfer(
    exch->up, &app->local, dt, jacob, (const struct gkyl_array *const *)exch->diag_prim,
    exch->diag_transfer
  );
  double weight = vm_coll_exchange_stage_weight[exch->stage - 1] * app->grid.cellVolume;
  for (int e = 0; e < exch->num_species; ++e) {
    int num_gains = exch->diag_transfer[e]->ncomp;
    double gains[4 * GKYL_MAX_SPECIES];
    if (app->use_gpu) {
      gkyl_array_reduce_range(exch->diag_red, exch->diag_transfer[e], GKYL_SUM, &app->local);
      gkyl_cu_memcpy(gains, exch->diag_red, sizeof(double[num_gains]), GKYL_CU_MEMCPY_D2H);
    } else {
      gkyl_array_reduce_range(gains, exch->diag_transfer[e], GKYL_SUM, &app->local);
    }
    for (int c = 0; c < num_gains; ++c) {
      exch->diag_step[e][c] = (exch->stage == 1 ? 0.0 : exch->diag_step[e][c]) + weight * gains[c];
      exch->diag_total[e][c] += exch->stage == 3 ? exch->diag_step[e][c] : 0.0;
    }
  }
}

// The species that write their gains, and the arrays and records of the diagnostics.
static void
vm_coll_exchange_diag_init(gkyl_vlasov_app *app)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  exch->has_diag = false;
  exch->stage = 1;
  exch->is_first_diag_write_call = true;
  exch->record = vm_coll_exchange_record_none;
  bool has_sr = false;
  for (int e = 0; e < exch->num_species; ++e) {
    const struct vlasov_species *s = exch->species[e];
    exch->diag_write[e] = vm_coll_cross_inp(s)->write_coll_diagnostics;
    exch->has_diag = exch->has_diag || exch->diag_write[e];
    has_sr = has_sr || s->coll_cross->num_sr_partners > 0;
  }
  if (!exch->has_diag) {
    return;
  }
  if (has_sr) {
    // cost to lift: the gains -dt L_sr (beta_s' - beta_r') of the pairs from the solution of the
    // node solve, as an output of its cell kernels (host and device)
    gkyl_exit(
      "vm_coll_exchange: collision diagnostics (write_coll_diagnostics) are not available in a run with collisions between special relativistic Euler fluids (deferred: the Newton solve of their exchange does not return the gains of the pairs)."
    );
  }
  int num_nodes = app->basis.num_basis;
  for (int e = 0; e < exch->num_species; ++e) {
    int num_partners = exch->species[e]->coll_cross->num_cross_collisions;
    exch->diag_num_partners[e] = num_partners;
    exch->diag_prim[e] = mkarr(app->use_gpu, 5 * num_nodes, app->local_ext.volume);
    exch->diag_transfer[e] = mkarr(app->use_gpu, 4 * num_partners, app->local_ext.volume);
    for (int c = 0; c < 4 * GKYL_MAX_SPECIES; ++c) {
      exch->diag_step[e][c] = 0.0;
      exch->diag_total[e][c] = 0.0;
    }
    for (int i = 0; exch->diag_write[e] && i < num_partners; ++i) {
      exch->diag_gain[e][i] = gkyl_dynvec_new(GKYL_DOUBLE, 4);
    }
  }
  exch->diag_red = app->use_gpu ? gkyl_cu_malloc(sizeof(double[4 * GKYL_MAX_SPECIES])) :
                                  gkyl_malloc(sizeof(double[4 * GKYL_MAX_SPECIES]));
  exch->record = vm_coll_exchange_record_gains;
}

void
vm_coll_exchange_calc_integrated(gkyl_vlasov_app *app, double tm)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  for (int e = 0; e < (exch->has_diag ? exch->num_species : 0); ++e) {
    for (int i = 0; exch->diag_write[e] && i < exch->diag_num_partners[e]; ++i) {
      double gain[4];
      gkyl_comm_allreduce_host(
        app->comm, GKYL_DOUBLE, GKYL_SUM, 4, &exch->diag_total[e][4 * i], gain
      );
      gkyl_dynvec_append(exch->diag_gain[e][i], tm, gain);
    }
  }
}

void
vm_coll_exchange_write_integrated(gkyl_vlasov_app *app)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  for (int e = 0; e < (exch->has_diag ? exch->num_species : 0); ++e) {
    const struct vm_coll_cross *cross = exch->species[e]->coll_cross;
    for (int i = 0; exch->diag_write[e] && i < cross->num_cross_collisions; ++i) {
      if (rank == 0) {
        cstr fileNm = cstr_from_fmt(
          "%s-%s-coll_exch_%s.gkyl", app->name, exch->species[e]->name, cross->collide_with[i]->name
        );
        if (exch->is_first_diag_write_call) {
          gkyl_dynvec_write(exch->diag_gain[e][i], fileNm.str);
        } else {
          gkyl_dynvec_awrite(exch->diag_gain[e][i], fileNm.str);
        }
        cstr_drop(&fileNm);
      }
      gkyl_dynvec_clear(exch->diag_gain[e][i]);
    }
  }
  exch->is_first_diag_write_call = false;
}

void
vm_coll_exchange_restart(gkyl_vlasov_app *app)
{
  app->coll_exchange.is_first_diag_write_call = false;
}

// Backward-Euler step of the exchange over the species with partners, on the given fluid states.
static void
vm_coll_exchange_nodal(gkyl_vlasov_app *app, double dt, struct gkyl_array *fluid[])
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  vm_coll_exchange_pair_coefs(app);
  // the fluid states in the order of the species of the exchange
  struct gkyl_array *fluid_exch[GKYL_MAX_SPECIES];
  for (int e = 0; e < exch->num_species; ++e) {
    fluid_exch[e] = fluid[exch->species[e] - app->species];
  }
  gkyl_fluid_coll_cross_advance(
    exch->up, &app->local, dt, app->pos_map->jacob_pos_gauss, fluid_exch
  );
  exch->record(app, dt, fluid_exch);

  // The step keeps the states admissible at the nodes, not at the vertices, so the vertex
  // limiter and the fluid boundary conditions of each species follow it.
  for (int e = 0; e < exch->num_species; ++e) {
    struct vlasov_species *s = exch->species[e];
    vm_fluid_species_apply_positivity(app, s->fluid, fluid_exch[e]);
    vm_fluid_species_apply_bc(app, s->fluid, fluid_exch[e]);
  }
}

// The step with further iterations: every iteration after the first repeats the step from the
// states before it, with the collision rates of the states the previous iteration gave (the
// exchange coefficients of the Newtonian pairs and the frequencies of the kinetic operators from
// the node values of those states; the pair matrices of the Coulomb pairs at those states). The
// node values of the species are those of the states before the step again when it ends.
static void
vm_coll_exchange_nodal_iters(gkyl_vlasov_app *app, double dt, struct gkyl_array *fluid[])
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  const struct gkyl_array *jacob = app->pos_map->jacob_pos_gauss;
  vm_coll_exchange_pair_coefs(app);
  struct gkyl_array *fluid_exch[GKYL_MAX_SPECIES];
  for (int e = 0; e < exch->num_species; ++e) {
    fluid_exch[e] = fluid[exch->species[e] - app->species];
    gkyl_array_copy(exch->fluid_save[e], fluid_exch[e]);
  }
  gkyl_fluid_coll_cross_advance(exch->up, &app->local, dt, jacob, fluid_exch);

  for (int it = 1; it < exch->num_iters; ++it) {
    // rates of the predicted states
    for (int i = 0; i < exch->num_active; ++i) {
      struct vlasov_species *s = exch->active[i];
      s->coll_cross->calc_step_prim(app, s, fluid[s - app->species]);
    }
    vm_coll_exchange_pair_coefs(app);
    // the step again, from the states before it
    for (int e = 0; e < exch->num_species; ++e) {
      gkyl_array_copy(exch->fluid_rate[e], fluid_exch[e]);
      gkyl_array_copy(fluid_exch[e], exch->fluid_save[e]);
    }
    for (int i = 0; i < exch->num_active; ++i) {
      struct vlasov_species *s = exch->active[i];
      s->coll_cross->calc_step_prim(app, s, fluid[s - app->species]);
    }
    gkyl_fluid_coll_cross_advance_at(exch->up, &app->local, dt, jacob, exch->fluid_rate, fluid_exch);
  }
  exch->record(app, dt, fluid_exch);

  for (int e = 0; e < exch->num_species; ++e) {
    struct vlasov_species *s = exch->species[e];
    vm_fluid_species_apply_positivity(app, s->fluid, fluid_exch[e]);
    vm_fluid_species_apply_bc(app, s->fluid, fluid_exch[e]);
  }
}

// The species with collision data, those with partners, and the updater of the exchange of the
// latter, which holds their masses, equations of state, partners and arrays.
void
vm_coll_exchange_init(gkyl_vlasov_app *app)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  exch->num_active = 0;
  exch->num_species = 0;
  exch->num_newtonian = 0;
  int pos[GKYL_MAX_SPECIES]; // position of each species of the app in the exchange
  for (int i = 0; i < app->num_species; ++i) {
    struct vlasov_species *s = &app->species[i];
    pos[i] = -1;
    if (!s->coll_cross) {
      continue;
    }
    if (s->coll_cross->is_active) {
      exch->active[exch->num_active++] = s;
      if (s->coll_cross->num_cross_collisions > 0) {
        exch->newtonian[exch->num_newtonian++] = s;
      }
    }
    if (s->coll_cross->num_cross_collisions > 0 || s->coll_cross->num_sr_partners > 0) {
      pos[i] = exch->num_species;
      exch->species[exch->num_species++] = s;
    }
  }
  exch->exchange = vm_coll_exchange_none;
  vm_coll_exchange_diag_init(app);
  if (exch->num_species == 0) {
    return;
  }
  struct gkyl_fluid_coll_cross_species species[GKYL_MAX_SPECIES];
  for (int e = 0; e < exch->num_species; ++e) {
    const struct vlasov_species *s = exch->species[e];
    const struct vm_coll_cross *cross = s->coll_cross;
    // Newtonian species collide through the Greene closure, special relativistic Euler fluids
    // through Coulomb collisions.
    bool is_sr = cross->num_sr_partners > 0;
    species[e] = (struct gkyl_fluid_coll_cross_species){
      .mass = s->mass,
      .sr_eqn = is_sr ? s->fluid->info.equation : 0,
      .prim = is_sr ? 0 : cross->prim_fluid,
      .temp_ratio = cross->temp_ratio,
      .is_static = vlasov_species_is_static(s),
      .num_partners = is_sr ? cross->num_sr_partners : cross->num_cross_collisions,
    };
    for (int i = 0; i < species[e].num_partners; ++i) {
      const struct vlasov_species *other = is_sr ? cross->sr_partner[i] : cross->collide_with[i];
      species[e].partner[i] = pos[other - app->species];
      species[e].model[i] = is_sr ? GKYL_FLUID_COLL_CROSS_COULOMB : GKYL_FLUID_COLL_CROSS_GREENE;
      species[e].coef[i] = is_sr ? cross->sr_coef[i] : cross->coef[i];
    }
  }
  // A static species needs the linear step: with a pair of special relativistic Euler fluids
  // every pair of the run takes the Newton solve, which closes the totals of all species.
  // cost to lift: the equations of a static species replaced by its fixed state in the node
  // solve, and its closure of the totals taken over the evolving species with their exchange
  // with the static ones.
  bool has_static = false, has_sr = false;
  for (int e = 0; e < exch->num_species; ++e) {
    has_static = has_static || species[e].is_static;
    has_sr = has_sr || species[e].sr_eqn != 0;
  }
  if (has_static && has_sr) {
    gkyl_exit(
      "vm_coll_exchange: a static species cannot collide in a run with collisions between special relativistic Euler fluids (deferred: the Newton solve of their exchange holds no static species)."
    );
  }
  exch->up = gkyl_fluid_coll_cross_inew(&(struct gkyl_fluid_coll_cross_inp){
    .conf_basis = &app->basis,
    .num_species = exch->num_species,
    .species = species,
    .use_gpu = app->use_gpu,
  });
  exch->exchange = vm_coll_exchange_nodal;
  if (exch->num_iters > 1) {
    for (int e = 0; e < exch->num_species; ++e) {
      const struct gkyl_array *state = exch->species[e]->fluid->fluid;
      exch->fluid_save[e] = mkarr(app->use_gpu, state->ncomp, app->local_ext.volume);
      exch->fluid_rate[e] = mkarr(app->use_gpu, state->ncomp, app->local_ext.volume);
    }
    exch->exchange = vm_coll_exchange_nodal_iters;
  }
}

void
vm_coll_exchange_advance(gkyl_vlasov_app *app, int stage, double dt, struct gkyl_array *fluid[])
{
  struct timespec wst = gkyl_wall_clock();
  struct vm_coll_exchange *exch = &app->coll_exchange;
  exch->stage = stage;
  // Node values of the given fluid states (and the computed self frequencies of the implicit
  // operators) of every species, before any exchange.
  for (int i = 0; i < exch->num_active; ++i) {
    struct vlasov_species *s = exch->active[i];
    s->coll_cross->calc_step_prim(app, s, fluid[s - app->species]);
  }
  exch->exchange(app, dt, fluid);
  app->stat.species_coll_tm += gkyl_time_diff_now_sec(wst);
}

void
vm_coll_exchange_release(const gkyl_vlasov_app *app)
{
  const struct vm_coll_exchange *exch = &app->coll_exchange;
  if (exch->num_species > 0) {
    gkyl_fluid_coll_cross_release(exch->up);
    for (int e = 0; e < (exch->num_iters > 1 ? exch->num_species : 0); ++e) {
      gkyl_array_release(exch->fluid_save[e]);
      gkyl_array_release(exch->fluid_rate[e]);
    }
  }
  for (int e = 0; e < (exch->has_diag ? exch->num_species : 0); ++e) {
    // (the species are released before the exchange)
    gkyl_array_release(exch->diag_prim[e]);
    gkyl_array_release(exch->diag_transfer[e]);
    for (int i = 0; exch->diag_write[e] && i < exch->diag_num_partners[e]; ++i) {
      gkyl_dynvec_release(exch->diag_gain[e][i]);
    }
  }
  if (exch->has_diag) {
    if (app->use_gpu) {
      gkyl_cu_free(exch->diag_red);
    } else {
      gkyl_free(exch->diag_red);
    }
  }
}
