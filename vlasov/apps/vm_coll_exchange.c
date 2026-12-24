#include <assert.h>
#include <math.h>
#include <gkyl_vlasov_priv.h>
#include <gkyl_wv_euler.h>

// Cross-species collisions of the species with a fluid aspect, PKPM species and DG Euler fluids
// with gas_gamma = 5/3: the momentum and energy exchange between their fluid states at the
// configuration-space nodes. A frequency with a partner is the profile of the input function, or,
// without one, the Spitzer frequency
//   nu_sr = nu_frac alpha_E (m_s + m_r) / (2 m_s) n_r / (vtsq_s + vtsq_r)^(3/2),
// with the constant part alpha_E of Morse's energy-exchange coefficient at the reference
// parameters (no magnetic field in the Coulomb logarithm), so m_s n_s nu_sr = m_r n_r nu_rs.
//
// The exchange is taken in one of two places for the whole app (vm_coll_exchange_is_in_source):
// in the solve of the source step of the staggered split, with the Lorentz force
// (vlasov_update_op_split.c), or as one backward-Euler step over all species in each SSP-RK3
// stage (vlasov_update_implicit.c), without a force to balance or with explicit sources. Either
// conserves the momentum and energy of the species at every node, never lowers their entropy,
// and does not depend on the collision operators or on their time integration. A static fluid
// species is not in it: its state is a reservoir, and the collisions with it are sources of its
// partners (a friction and a relaxation of their internal energy), taken with the Lorentz force
// (vm_coll_static.c). A PKPM species adds the rate its partners, static ones included, give its
// kinetic operator (vm_pkpm_species_coll_cross.c, vm_coll_exchange_pair_coefs), which carries the
// heating of an exchange taken in the source step into its normalized distributions; a fluid has
// no operator of its own.
//
// The step is that of gkyl_fluid_coll_cross. Newtonian species (Euler fluids, PKPM species)
// collide through the Greene closure with the exchange coefficient
// K = 2 A_s A_r/(A_s + A_r), A_s = m_s n_s nu_sr (one coefficient for each pair), and a run with
// such pairs only takes the linear step of the updater. Special relativistic Euler fluids collide
// with each other through Coulomb collisions (the Beliaev-Budker operator between drifting
// Maxwell-Juttner distributions), with the coefficient of the pair from the same reference
// parameters and nu_frac (vm_coll_exchange_sr_coef); a run with such a pair takes the Newton
// solve for all of its pairs.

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
    s->coll_cross->up, &app->local, s->mass, app->jacob_nodes, fluid, s->coll_cross->prim_fluid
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
  double temp_lower = law->temp_lower, temp_upper = law->temp_upper;
  // A stored rate coefficient: of the charged species of the pair with the neutral one.
  const struct vlasov_species *chg = s->charge != 0.0 ? s : r, *neut = s->charge != 0.0 ? r : s;
  if (law->data) {
    if (chg->charge == 0.0 || neut->charge != 0.0) {
      gkyl_exit(
        "vm_coll_exchange: a stored rate coefficient of the collision rates is that of a charged species with a neutral one."
      );
    }
    if (!(temp_lower > 0.0)) {
      gkyl_coll_rate_data_temp_range(law->data, &temp_lower, &temp_upper);
    }
  }
  double ln_lower = log(temp_lower), ln_upper = log(temp_upper);
  double *table = gkyl_malloc(sizeof(double[num_temp]));
  for (int i = 0; i < num_temp; ++i) {
    double temp = exp(ln_lower + i * (ln_upper - ln_lower) / (num_temp - 1));
    double coef = law->rate ? law->rate[i] : 0.0;
    if (law->func) {
      coef = law->func(temp, &pair, law->ctx);
    }
    if (law->data) {
      coef = gkyl_coll_rate_data_eval(law->data, temp, chg->mass, chg->charge, neut->mass);
    }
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
    bool has_data = law->data != GKYL_COLL_RATE_DATA_NONE;
    // the temperatures of a stored rate coefficient may be left to it
    bool has_temps = law->temp_lower > 0.0 && law->temp_upper > law->temp_lower;
    bool has_no_temps = has_data && law->temp_lower == 0.0 && law->temp_upper == 0.0;
    if (has_func + has_table + has_data != 1 || (has_table && law->num_temp < 2) ||
        law->num_temp == 1 || law->num_temp < 0 || !(has_temps || has_no_temps)) {
      gkyl_exit(
        "vm_coll_exchange: an entry of the collision rates needs one of a function, a table and a stored rate coefficient, with at least two temperatures 0 < temp_lower < temp_upper."
      );
    }
  }
}

// The node values of a frequency profile func of a species with a fluid aspect, times scale (on
// the mapping mapc2p, a fluid species samples it at the mapped positions).
static struct gkyl_array *
vm_coll_cross_profile_new(
  gkyl_vlasov_app *app, const struct vlasov_species *s, evalf_t func, void *ctx, double scale
)
{
  return s->type == GKYL_SPECIES_FLUID ?
           vm_fluid_species_profile_new(app, s->fluid, func, ctx, scale) :
           vm_pkpm_species_coll_profile_new(app, func, ctx, scale);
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
  cross->fric_avg = 0;
  cross->has_state_rates = false;
  for (int j = 0; j < num_partners; ++j) {
    struct vlasov_species *other = vlasov_find_species(app, coll->collide_with[j]);
    // Deferred, not fundamental: on the mapping mapc2p the moments of kinetic and PKPM species are
    // not formed for the exchange (their states are not multiplied by the node Jacobian of the map).
    if (app->has_mapc2p && (s->type != GKYL_SPECIES_FLUID || other->type != GKYL_SPECIES_FLUID)) {
      gkyl_exit(
        "vm_coll_exchange: on the mapping mapc2p the species that collide are fluid species."
      );
    }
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
    cross->has_state_rates = cross->has_state_rates || !has_cross_nu;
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
        vm_coll_cross_profile_new(app, s, coll->cross_nu[j], coll->cross_nu_ctx[j], nu_frac);
    }
    cross->coef[i] = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);
    gkyl_array_clear(cross->coef[i], 0.0);
  }
  if (s->type == GKYL_SPECIES_PKPM) {
    s->fluid->pkpm.num_kin_exch = cross->num_kin_partners;
  }
  cross->prim_fluid = mkarr(app->use_gpu, 5 * num_nodes, app->local_ext.volume);
  cross->prim_start = mkarr(app->use_gpu, 5 * num_nodes, app->local_ext.volume);
  cross->nu_self = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);
  cross->nu_other = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);
  // one for a species outside the exchange (static partners only)
  cross->temp_ratio = mkarr(app->use_gpu, num_nodes, app->local_ext.volume);
  gkyl_array_clear(cross->temp_ratio, 1.0);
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
  gkyl_array_release(cross->prim_start);
  gkyl_array_release(cross->nu_self);
  gkyl_array_release(cross->nu_other);
  gkyl_array_release(cross->temp_ratio);
  // collisions with static partners (vm_coll_static_init)
  if (cross->num_static > 0) {
    gkyl_fluid_coll_static_release(cross->up_static);
    gkyl_array_release(cross->fric);
    gkyl_array_release(cross->static_transfer);
  }
  if (cross->fric_avg) {
    gkyl_array_release(cross->fric_avg);
  }
}

// Coefficient kappa = q_s^2 q_r^2 ln(Lambda)/(8 pi eps0^2) of a pair of special relativistic Euler
// fluids, in the form that gives the Spitzer frequencies of the Newtonian exchange for slow drifts
// of cold species: kappa = (3/4) sqrt(pi/2) m_s m_r alpha, alpha the harmonic mean of
// nu_frac alpha_E of the two species (each with its reference parameters), as in the exchange
// coefficient of the Newtonian pair. The pair is taken in the order of the species list, so the
// result is bitwise symmetric in the two species.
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
  cross->fric_avg = 0;
  cross->is_active = num_partners > 0 && !is_sr;
  cross->calc_prim = vm_coll_cross_prim_none;
  cross->calc_step_prim = vm_coll_cross_prim_none;
  cross->calc_step_nu = vm_coll_cross_moms_none;
  cross->calc_moms = vm_coll_cross_moms_none;
  cross->has_state_rates = false;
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
  // the state after its forward-Euler step for the exchange (a static fluid: those of the stage
  // state are those of its only state).
  cross->calc_prim = vm_coll_cross_prim_nodal;
  cross->calc_step_prim = s->fluid->info.is_static ? vm_coll_cross_prim_none :
                                                     vm_coll_cross_prim_nodal;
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

// Exchange coefficient of every pair of Newtonian species of the exchange, and the rate of the
// kinetic operator of each species (self plus partners; read by the implicit BGK step and the
// implicit temperature source of a PKPM species, rebuilt in the next stage otherwise), from the
// node values of the species. The two frequencies and the coefficient of a pair are formed once,
// by its first species. A partner whose exchange is in the stages adds its frequency nu_sr: the
// temperature ratio of the exchange carries its heating into the implicit step. A partner whose
// exchange is in the source step (a static partner, and every partner if is_in_source) adds
// nu_sr [1 + heat_fac (vtsq_sr - vtsq_s)/vtsq_s], the rate of the explicit operators
// (gkyl_pkpm_coll_cross_kinetic_rate): the source step changes the temperature at fixed
// normalized distributions, and the operator then relaxes every pressure component as the heating
// requires (the rate, floored at zero, is the relaxation at nu_sr plus d ln T_s/dt of the
// exchange). The source step and the operator split the dynamics of the exchange in the
// normalized variables, dT/dt = Q and dF/dt = -(nu + Q/T)(F - F_target), into its two parts.
static void
vm_coll_exchange_pair_coefs(gkyl_vlasov_app *app)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  for (int e = 0; e < exch->num_rate_species; ++e) {
    struct vm_coll_cross *cross = exch->rate_species[e]->coll_cross;
    gkyl_array_copy_range(cross->nu_kin, cross->nu_kin_self, &app->local);
  }
  for (int p = 0; p < exch->num_pairs; ++p) {
    struct vlasov_species *s = exch->pair_species[p];
    struct vm_coll_cross *cross = s->coll_cross;
    int i = exch->pair_idx[p];
    struct vlasov_species *other = cross->collide_with[i];
    struct vm_coll_cross *other_cross = other->coll_cross;
    vm_coll_cross_pair_nu(app, s, i);
    gkyl_pkpm_coll_cross_coef(
      cross->up, &app->local, s->mass, other->mass, cross->nu_self, cross->nu_other,
      cross->prim_fluid, other_cross->prim_fluid, cross->coef[i]
    );
    if (exch->is_in_source) {
      gkyl_pkpm_coll_cross_kinetic_rate(
        cross->up, &app->local, s->mass, other->mass, cross->nu_self, cross->nu_other,
        cross->prim_fluid, other_cross->prim_fluid, cross->nu_kin
      );
      gkyl_pkpm_coll_cross_kinetic_rate(
        other_cross->up, &app->local, other->mass, s->mass, cross->nu_other, cross->nu_self,
        other_cross->prim_fluid, cross->prim_fluid, other_cross->nu_kin
      );
    } else {
      gkyl_array_accumulate_range(cross->nu_kin, 1.0, cross->nu_self, &app->local);
      gkyl_array_accumulate_range(other_cross->nu_kin, 1.0, cross->nu_other, &app->local);
    }
  }
  for (int k = 0; k < exch->num_static_rates; ++k) {
    struct vlasov_species *s = exch->static_rate_species[k];
    struct vm_coll_cross *cross = s->coll_cross;
    int i = exch->static_rate_idx[k];
    const struct vlasov_species *other = cross->collide_with[i];
    vm_coll_cross_pair_nu(app, s, i);
    gkyl_pkpm_coll_cross_kinetic_rate(
      cross->up, &app->local, s->mass, other->mass, cross->nu_self, cross->nu_other,
      cross->prim_fluid, other->coll_cross->prim_fluid, cross->nu_kin
    );
  }
  // A heating term can make the rate negative; only those rates are floored.
  bool has_heat_rates = exch->is_in_source || exch->num_static_rates > 0;
  for (int e = 0; has_heat_rates && e < exch->num_rate_species; ++e) {
    struct vm_coll_cross *cross = exch->rate_species[e]->coll_cross;
    gkyl_pkpm_coll_cross_floor(cross->up, &app->local, cross->nu_kin);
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

// Integrate the gains of a species of the exchange (diag_transfer) over the cells of this rank.
static void
vm_coll_exchange_sum_gains(gkyl_vlasov_app *app, int e, double gains[4 * GKYL_MAX_SPECIES])
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  int num_gains = exch->diag_transfer[e]->ncomp;
  if (app->use_gpu) {
    gkyl_array_reduce_range(exch->diag_red, exch->diag_transfer[e], GKYL_SUM, &app->local);
    gkyl_cu_memcpy(gains, exch->diag_red, sizeof(double[num_gains]), GKYL_CU_MEMCPY_D2H);
  } else {
    gkyl_array_reduce_range(gains, exch->diag_transfer[e], GKYL_SUM, &app->local);
  }
}

// The gains of every species of the exchange from its partners in it in the step of the present
// stage, from the states it gave (before their limiter), integrated over the cells of this rank
// and added to those of the step with the weight of the stage; the last stage completes the step.
static void
vm_coll_exchange_record_gains(gkyl_vlasov_app *app, double dt, struct gkyl_array *fluid_exch[])
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  const struct gkyl_array *jacob = app->jacob_nodes;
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
    int num_partners = exch->diag_transfer[e]->ncomp / 4;
    double gains[4 * GKYL_MAX_SPECIES];
    vm_coll_exchange_sum_gains(app, e, gains);
    int d = exch->diag_pos[exch->species[e] - app->species];
    for (int j = 0; j < num_partners; ++j) {
      double *step = &exch->diag_step[d][4 * exch->diag_partner[e][j]];
      double *total = &exch->diag_total[d][4 * exch->diag_partner[e][j]];
      for (int c = 0; c < 4; ++c) {
        step[c] = (exch->stage == 1 ? 0.0 : step[c]) + weight * gains[4 * j + c];
        total[c] += exch->stage == 3 ? step[c] : 0.0;
      }
    }
  }
}

void
vm_coll_exchange_source_record(gkyl_vlasov_app *app, double dt)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  if (!exch->is_in_source || !exch->has_diag || exch->num_species == 0) {
    return;
  }
  const struct gkyl_array *prim[GKYL_MAX_SPECIES], *avg[GKYL_MAX_SPECIES];
  for (int e = 0; e < exch->num_species; ++e) {
    prim[e] = exch->species[e]->coll_cross->prim_fluid;
    avg[e] = exch->species[e]->coll_cross->fric_avg;
  }
  gkyl_fluid_coll_cross_transfer_avg(
    exch->up, &app->local, dt, app->jacob_nodes, prim, avg, exch->diag_transfer
  );
  for (int e = 0; e < exch->num_species; ++e) {
    double gains[4 * GKYL_MAX_SPECIES];
    vm_coll_exchange_sum_gains(app, e, gains);
    int d = exch->diag_pos[exch->species[e] - app->species];
    for (int j = 0; j < exch->diag_transfer[e]->ncomp / 4; ++j) {
      for (int c = 0; c < 4; ++c) {
        exch->diag_src[d][4 * exch->diag_partner[e][j] + c] =
          app->grid.cellVolume * gains[4 * j + c];
      }
    }
  }
}

// The species that may write their gains (the Newtonian species with partners), and the arrays
// and records of the diagnostics.
static void
vm_coll_exchange_diag_init(gkyl_vlasov_app *app)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  exch->has_diag = false;
  exch->stage = 1;
  exch->is_first_diag_write_call = true;
  exch->record = vm_coll_exchange_record_none;
  exch->num_diag = 0;
  bool has_sr = false;
  for (int i = 0; i < app->num_species; ++i) {
    const struct vlasov_species *s = &app->species[i];
    exch->diag_pos[i] = -1;
    if (!s->coll_cross) {
      continue;
    }
    bool is_sr = s->coll_cross->num_sr_partners > 0;
    bool is_written = vm_coll_cross_inp(s)->write_coll_diagnostics;
    has_sr = has_sr || is_sr;
    exch->has_diag = exch->has_diag ||
                     (is_written && (is_sr || s->coll_cross->num_cross_collisions > 0));
    if (s->coll_cross->num_cross_collisions > 0) {
      int d = exch->num_diag++;
      exch->diag_species[d] = (struct vlasov_species *)s;
      exch->diag_pos[i] = d;
      exch->diag_write[d] = is_written;
      exch->diag_num_partners[d] = s->coll_cross->num_cross_collisions;
    }
  }
  if (!exch->has_diag) {
    return;
  }
  if (has_sr) {
    gkyl_exit(
      "vm_coll_exchange: collision diagnostics (write_coll_diagnostics) are not available in a run with collisions between special relativistic Euler fluids (deferred: the Newton solve of their exchange does not return the gains of the pairs)."
    );
  }
  int num_nodes = app->basis.num_basis;
  for (int d = 0; d < exch->num_diag; ++d) {
    for (int c = 0; c < 4 * GKYL_MAX_SPECIES; ++c) {
      exch->diag_step[d][c] = 0.0;
      exch->diag_total[d][c] = 0.0;
      exch->diag_rate[d][c] = 0.0;
      exch->diag_src[d][c] = 0.0;
    }
    for (int i = 0; exch->diag_write[d] && i < exch->diag_num_partners[d]; ++i) {
      exch->diag_gain[d][i] = gkyl_dynvec_new(GKYL_DOUBLE, 4);
    }
  }
  for (int e = 0; e < exch->num_species; ++e) {
    // the partners of the species in the exchange (those that are not static)
    const struct vm_coll_cross *cross = exch->species[e]->coll_cross;
    int num_partners = cross->num_cross_collisions - cross->num_static;
    exch->diag_prim[e] = mkarr(app->use_gpu, 5 * num_nodes, app->local_ext.volume);
    exch->diag_transfer[e] = mkarr(app->use_gpu, 4 * num_partners, app->local_ext.volume);
    // the averages of a source step that takes the exchange (with static partners it has them)
    if (exch->is_in_source && !exch->species[e]->coll_cross->fric_avg) {
      exch->species[e]->coll_cross->fric_avg =
        mkarr(app->use_gpu, GKYL_FLUID_COLL_STATIC_NUM_AVG * num_nodes, app->local_ext.volume);
      gkyl_array_clear(exch->species[e]->coll_cross->fric_avg, 0.0);
    }
  }
  exch->diag_red = app->use_gpu ? gkyl_cu_malloc(sizeof(double[4 * GKYL_MAX_SPECIES])) :
                                  gkyl_malloc(sizeof(double[4 * GKYL_MAX_SPECIES]));
  if (exch->num_species > 0) {
    exch->record = vm_coll_exchange_record_gains;
  }
}

void
vm_coll_exchange_scale_source(gkyl_vlasov_app *app, double fac)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  for (int d = 0; d < (exch->has_diag ? exch->num_diag : 0); ++d) {
    for (int c = 0; c < 4 * exch->diag_num_partners[d]; ++c) {
      exch->diag_src[d][c] *= fac;
    }
  }
}

void
vm_coll_exchange_calc_integrated(gkyl_vlasov_app *app, double tm)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  // while the app holds the synchronized state, the gains of the source step that gave it
  double src_fac = app->op_split_synced ? 1.0 : 0.0;
  for (int d = 0; d < (exch->has_diag ? exch->num_diag : 0); ++d) {
    for (int i = 0; exch->diag_write[d] && i < exch->diag_num_partners[d]; ++i) {
      double gain_local[4], gain[4];
      for (int c = 0; c < 4; ++c) {
        gain_local[c] = exch->diag_total[d][4 * i + c] + src_fac * exch->diag_src[d][4 * i + c];
      }
      gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 4, gain_local, gain);
      gkyl_dynvec_append(exch->diag_gain[d][i], tm, gain);
    }
  }
}

void
vm_coll_exchange_write_integrated(gkyl_vlasov_app *app)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  for (int d = 0; d < (exch->has_diag ? exch->num_diag : 0); ++d) {
    const struct vm_coll_cross *cross = exch->diag_species[d]->coll_cross;
    for (int i = 0; exch->diag_write[d] && i < cross->num_cross_collisions; ++i) {
      if (rank == 0) {
        cstr fileNm = cstr_from_fmt(
          "%s-%s-coll_exch_%s.gkyl", app->name, exch->diag_species[d]->name,
          cross->collide_with[i]->name
        );
        if (exch->is_first_diag_write_call) {
          gkyl_dynvec_write(exch->diag_gain[d][i], fileNm.str);
        } else {
          gkyl_dynvec_awrite(exch->diag_gain[d][i], fileNm.str);
        }
        cstr_drop(&fileNm);
      }
      gkyl_dynvec_clear(exch->diag_gain[d][i]);
    }
  }
  exch->is_first_diag_write_call = false;
}

// Position of a species in the exchange (-1: not in it).
static int
vm_coll_exchange_pos(const struct vm_coll_exchange *exch, const struct vlasov_species *s)
{
  int pos = -1;
  for (int e = 0; e < exch->num_species; ++e) {
    pos = exch->species[e] == s ? e : pos;
  }
  return pos;
}

// The fields of the exchange (write_coll_exchange): a second updater of the closure of the
// exchange, with the species of the exchange (species: those of the updater of the step), whose
// Newtonian species read node values, and whose Newtonian pairs read coefficients, from arrays of
// its own, so that forming them at an output changes nothing the evolution reads.
static void
vm_coll_exchange_fields_init(
  gkyl_vlasov_app *app, const struct gkyl_fluid_coll_cross_species species[GKYL_MAX_SPECIES]
)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  exch->has_fields = false;
  for (int e = 0; e < exch->num_species; ++e) {
    exch->field_write[e] = vm_coll_cross_inp(exch->species[e])->write_coll_exchange;
    exch->has_fields = exch->has_fields || exch->field_write[e];
  }
  if (!exch->has_fields) {
    return;
  }
  if (app->use_gpu) {
    gkyl_exit(
      "vm_coll_exchange: the fields of the exchange (write_coll_exchange) are formed on the host "
      "only."
    );
  }
  int num_nodes = app->basis.num_basis;
  long volume = app->local_ext.volume;
  for (int p = 0; p < exch->num_pairs; ++p) {
    exch->field_coef[p] = mkarr(false, num_nodes, volume);
    gkyl_array_clear(exch->field_coef[p], 0.0);
  }
  for (int k = 0; k < 2; ++k) {
    exch->field_nu[k] = mkarr(false, num_nodes, volume);
  }
  struct gkyl_fluid_coll_cross_species fields[GKYL_MAX_SPECIES];
  for (int e = 0; e < exch->num_species; ++e) {
    const struct vlasov_species *s = exch->species[e];
    fields[e] = species[e];
    exch->field_prim[e] = species[e].prim ? mkarr(false, 5 * num_nodes, volume) : 0;
    fields[e].prim = exch->field_prim[e];
    exch->field[e] = mkarr(false, 5 * num_nodes, volume);
    // the coefficient of a Newtonian pair: that of the pair in the arrays of the fields
    for (int j = 0; j < fields[e].num_partners; ++j) {
      if (fields[e].model[j] != GKYL_FLUID_COLL_CROSS_GREENE) {
        continue;
      }
      const struct vlasov_species *other = exch->species[fields[e].partner[j]];
      for (int p = 0; p < exch->num_pairs; ++p) {
        const struct vlasov_species *first = exch->pair_species[p];
        const struct vlasov_species *second = first->coll_cross->collide_with[exch->pair_idx[p]];
        if ((first == s && second == other) || (first == other && second == s)) {
          fields[e].coef[j] = exch->field_coef[p];
        }
      }
    }
  }
  exch->up_fields = gkyl_fluid_coll_cross_inew(&(struct gkyl_fluid_coll_cross_inp){
    .conf_basis = &app->basis,
    .num_species = exch->num_species,
    .species = fields,
    .use_gpu = false,
  });
}

void
vm_coll_exchange_write_fields(
  gkyl_vlasov_app *app, const struct vlasov_species *s, double tm, int frame
)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  int es = exch->has_fields ? vm_coll_exchange_pos(exch, s) : -1;
  if (es < 0 || !exch->field_write[es]) {
    return;
  }
  // the node values of the Newtonian species at their states, and the frequencies and the
  // exchange coefficients of their pairs (as vm_coll_exchange_pair_coefs forms them)
  const struct gkyl_array *fluid[GKYL_MAX_SPECIES];
  for (int e = 0; e < exch->num_species; ++e) {
    const struct vlasov_species *t = exch->species[e];
    fluid[e] = t->fluid->fluid;
    if (exch->field_prim[e]) {
      gkyl_pkpm_coll_cross_prim(
        t->coll_cross->up, &app->local, t->mass, app->jacob_nodes, fluid[e], exch->field_prim[e]
      );
    }
  }
  for (int p = 0; p < exch->num_pairs; ++p) {
    const struct vlasov_species *first = exch->pair_species[p];
    const struct vm_coll_cross *cross = first->coll_cross;
    int i = exch->pair_idx[p];
    const struct vlasov_species *other = cross->collide_with[i];
    const struct vm_coll_cross *other_cross = other->coll_cross;
    const struct gkyl_array *prim_first = exch->field_prim[vm_coll_exchange_pos(exch, first)];
    const struct gkyl_array *prim_other = exch->field_prim[vm_coll_exchange_pos(exch, other)];
    gkyl_pkpm_coll_nu_advance(
      cross->up_cross_nu[i], &app->local, cross->nu_ref[i], prim_first, prim_other,
      exch->field_nu[0]
    );
    int back = cross->other_idx[i];
    gkyl_pkpm_coll_nu_advance(
      other_cross->up_cross_nu[back], &app->local, other_cross->nu_ref[back], prim_other,
      prim_first, exch->field_nu[1]
    );
    gkyl_pkpm_coll_cross_coef(
      cross->up, &app->local, first->mass, other->mass, exch->field_nu[0], exch->field_nu[1],
      prim_first, prim_other, exch->field_coef[p]
    );
  }
  struct gkyl_array *field[GKYL_MAX_SPECIES] = {0};
  field[es] = exch->field[es];
  gkyl_fluid_coll_cross_exchange(exch->up_fields, &app->local, app->jacob_nodes, fluid, field);

  struct gkyl_msgpack_data *mt = vlasov_array_meta_new((struct vlasov_output_meta){
    .frame = frame,
    .stime = tm,
    .poly_order = app->poly_order,
    .basis_type = app->basis.id,
    .is_staggered = app->op_split_sync_failed,
  });
  cstr fileNm = cstr_from_fmt("%s-%s_coll_exchange_%d.gkyl", app->name, s->name, frame);
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, exch->field[es], fileNm.str);
  cstr_drop(&fileNm);
  vlasov_array_meta_release(mt);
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
  gkyl_fluid_coll_cross_advance(exch->up, &app->local, dt, app->jacob_nodes, fluid_exch);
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
  const struct gkyl_array *jacob = app->jacob_nodes;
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

// Whether the source step takes the collisions among the species (vm_coll_exchange.is_in_source):
// each pair then exchanges in the solve of the source step, with the Lorentz force and the
// collisions with static species, and in no stage. The decision is one for the whole app. A
// species that does not collide changes it only when the solve that the pairs need cannot carry
// it: a special relativistic Euler fluid in an app with Newtonian pairs (the Newtonian solve has
// no relativistic species), or a Newtonian species beyond the size of the relativistic solve:
// - Newtonian pairs (Euler fluids, PKPM species) take the solve of
//   gkyl_fluid_em_coupling_coll_node.h. The other species of the solve are spectators of it: the
//   isothermal Euler and ten-moment fluids, which carry no energy, have no collisions. A PKPM
//   species takes the exchange in its fluid state; its normalized distributions take the heating
//   of the exchange through the rate of its kinetic operator in the stages
//   (vm_coll_exchange_pair_coefs).
// - The Coulomb pairs of special relativistic Euler fluids take
//   fluid_em_coupling_sr_coll_node_solve, whose solve has at most
//   GKYL_FLUID_COLL_CROSS_NEWTON_MAX_SPECIES species, no Newtonian pair and no static partner; its
//   spectators are Newtonian species with an energy (Euler fluids, PKPM species).
// - A kinetic species exchanges with its partners through its LBO operator in the stages, whatever
//   the decision.
// The source step takes the collisions only with a force for the friction to balance (a field or
// static species: without one the exchange in the stages meets the pressure gradient there), with
// implicit sources, and on the host (deferred: the device). A special relativistic Euler fluid in
// an app with Newtonian pairs sends them to the stages: neither solve takes both. Further
// iterations of the exchange repeat the solve of the source step with the rates of the
// time-centred state (vm_coll_exchange_source_centre, vm_fluid_em_coupling.c); by default the
// step takes two where a frequency depends on the temperatures, for a rate of second order.
static bool
vm_coll_exchange_is_in_source(const gkyl_vlasov_app *app)
{
  const struct vm_coll_exchange *exch = &app->coll_exchange;
  int num_sr = 0, num_fluid = 0; // relativistic fluids with partners, fluids of the solve
  for (int i = 0; i < app->num_species; ++i) {
    const struct vlasov_species *s = &app->species[i];
    num_sr += s->coll_cross && s->coll_cross->num_sr_partners > 0;
    num_fluid += vm_fluid_em_coupling_advanced(s);
  }
  if (app->use_explicit_sources || app->use_gpu || !(app->has_field || exch->num_fric > 0) ||
      (exch->num_pairs == 0 && exch->num_fric == 0 && num_sr == 0)) {
    return false;
  }
  if (num_sr > 0 && (exch->num_pairs > 0 || exch->num_fric > 0 ||
                     num_fluid > GKYL_FLUID_COLL_CROSS_NEWTON_MAX_SPECIES)) {
    return false;
  }
  for (int i = 0; i < app->num_species; ++i) {
    const struct vlasov_species *s = &app->species[i];
    if (!(vm_fluid_em_coupling_supported(s) || s->coll_cross) || s->type == GKYL_SPECIES_VLASOV) {
      continue;
    }
    bool is_fluid = s->type == GKYL_SPECIES_FLUID;
    bool is_sr = is_fluid && s->fluid->eqn_type == GKYL_EQN_SR_EULER;
    bool has_energy = s->type == GKYL_SPECIES_PKPM ||
                      (is_fluid && s->fluid->eqn_type == GKYL_EQN_EULER);
    if (num_sr > 0 ? !(is_sr || has_energy) : is_sr) {
      return false;
    }
  }
  return true;
}

void
vm_coll_exchange_source_coefs(gkyl_vlasov_app *app)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  if (!exch->is_in_source || exch->num_pairs == 0) {
    return;
  }
  for (int i = 0; i < exch->num_active; ++i) {
    struct vlasov_species *s = exch->active[i];
    s->coll_cross->calc_step_prim(app, s, s->fluid->fluid);
  }
  vm_coll_exchange_pair_coefs(app);
}

// The species whose node values the coefficients of the collisions of a source step read, each
// once: those of the exchange that form them (with pairs in the source step) and those with static
// partners. Returns their number.
static int
vm_coll_exchange_source_species(gkyl_vlasov_app *app, struct vlasov_species *list[GKYL_MAX_SPECIES])
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  bool is_listed[GKYL_MAX_SPECIES] = {false};
  int num = 0;
  for (int i = 0; exch->is_in_source && exch->num_pairs > 0 && i < exch->num_active; ++i) {
    struct vlasov_species *s = exch->active[i];
    if (s->coll_cross->calc_step_prim != vm_coll_cross_prim_none) {
      is_listed[s - app->species] = true;
      list[num++] = s;
    }
  }
  for (int f = 0; f < exch->num_fric; ++f) {
    struct vlasov_species *s = exch->fric_species[f];
    if (!is_listed[s - app->species]) {
      is_listed[s - app->species] = true;
      list[num++] = s;
    }
  }
  return num;
}

void
vm_coll_exchange_source_save(gkyl_vlasov_app *app)
{
  struct vlasov_species *list[GKYL_MAX_SPECIES];
  int num = vm_coll_exchange_source_species(app, list);
  for (int k = 0; k < num; ++k) {
    struct vm_coll_cross *cross = list[k]->coll_cross;
    gkyl_array_copy_range(cross->prim_start, cross->prim_fluid, &app->local);
  }
}

void
vm_coll_exchange_source_centre(gkyl_vlasov_app *app)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  struct vlasov_species *list[GKYL_MAX_SPECIES];
  int num = vm_coll_exchange_source_species(app, list);
  for (int k = 0; k < num; ++k) {
    struct vlasov_species *s = list[k];
    struct vm_coll_cross *cross = s->coll_cross;
    vm_coll_cross_prim_nodal(app, s, s->fluid->fluid);
    gkyl_array_scale_range(cross->prim_fluid, 0.5, &app->local);
    gkyl_array_accumulate_range(cross->prim_fluid, 0.5, cross->prim_start, &app->local);
    cross->calc_step_nu(app, s);
  }
  if (exch->is_in_source && exch->num_pairs > 0) {
    vm_coll_exchange_pair_coefs(app);
  }
  vm_coll_static_source_coefs_nodal(app);
}

// The species with collision data, the lists of the exchange and of the collisions with static
// species, and the updater of the exchange, which holds the masses, equations of state, partners
// and arrays of its species.
void
vm_coll_exchange_init(gkyl_vlasov_app *app)
{
  struct vm_coll_exchange *exch = &app->coll_exchange;
  exch->num_active = 0;
  exch->num_species = 0;
  exch->num_rate_species = 0;
  exch->num_pairs = 0;
  exch->num_static_rates = 0;
  exch->num_static = 0;
  exch->num_fric = 0;
  exch->fric_explicit = app->use_explicit_sources;
  int pos[GKYL_MAX_SPECIES]; // position of each species of the app in the exchange
  for (int i = 0; i < app->num_species; ++i) {
    struct vlasov_species *s = &app->species[i];
    pos[i] = -1;
    if (!s->coll_cross) {
      continue;
    }
    struct vm_coll_cross *cross = s->coll_cross;
    if (cross->is_active) {
      exch->active[exch->num_active++] = s;
    }
    bool is_static = vlasov_species_is_static(s);
    cross->num_static = 0;
    for (int j = 0; !is_static && j < cross->num_cross_collisions; ++j) {
      if (vlasov_species_is_static(cross->collide_with[j])) {
        cross->static_idx[cross->num_static++] = j;
      }
    }
    for (int j = 0; j < cross->num_sr_partners; ++j) {
      if (is_static || vlasov_species_is_static(cross->sr_partner[j])) {
        gkyl_exit(
          "vm_coll_exchange: a static species cannot collide with a special relativistic Euler fluid (deferred: the source solve of a relativistic species has no friction)."
        );
      }
    }
    if (cross->num_cross_collisions > 0 && is_static) {
      exch->statics[exch->num_static++] = s;
    }
    if (cross->num_cross_collisions > 0 && !is_static) {
      exch->rate_species[exch->num_rate_species++] = s;
      for (int j = 0; j < cross->num_cross_collisions; ++j) {
        bool is_static_partner = vlasov_species_is_static(cross->collide_with[j]);
        if (!is_static_partner && s < cross->collide_with[j]) {
          exch->pair_species[exch->num_pairs] = s;
          exch->pair_idx[exch->num_pairs++] = j;
        }
        if (is_static_partner && s->type == GKYL_SPECIES_PKPM) {
          exch->static_rate_species[exch->num_static_rates] = s;
          exch->static_rate_idx[exch->num_static_rates++] = j;
        }
      }
    }
    if (cross->num_static > 0) {
      exch->fric_species[exch->num_fric++] = s;
    }
    bool in_exchange = !is_static && cross->num_cross_collisions > cross->num_static;
    if (in_exchange || cross->num_sr_partners > 0) {
      pos[i] = exch->num_species;
      exch->species[exch->num_species++] = s;
    }
  }
  // The temperatures of the partners (gkyl_pkpm_coll_cross_prim: of the exchange coefficients, of
  // the static partners and of the moments the kinetic species read) and the exchange in the stages
  // take the internal energy of a Newtonian Euler fluid as (3/2) n T, so a partner that is one,
  // static ones too, must have gas_gamma = 5/3 (another would move the equilibrium of equal
  // temperatures). gkyl_vlasov_app_new checks it of every fluid with collisions; the solve of the
  // source step takes the heat capacities of the equations of state.
  for (int i = 0; i < app->num_species; ++i) {
    const struct vm_coll_cross *cross = app->species[i].coll_cross;
    for (int j = 0; cross && j < cross->num_cross_collisions; ++j) {
      const struct vlasov_species *t = cross->collide_with[j];
      if (t->type == GKYL_SPECIES_FLUID && t->fluid->eqn_type == GKYL_EQN_EULER &&
          fabs(gkyl_wv_euler_gas_gamma(t->fluid->info.equation) - 5.0 / 3.0) > 1.0e-12) {
        gkyl_exit("vm_coll_exchange: an Euler fluid partner of the cross collisions needs "
                  "gas_gamma = 5/3.");
      }
    }
  }
  vm_coll_static_init(app);
  exch->exchange = vm_coll_exchange_none;
  exch->is_in_source = vm_coll_exchange_is_in_source(app);
  // The rates of the implicit operators of PKPM species with partners (implicit BGK collisions,
  // an implicit temperature source), formed in the stages when no step of the exchange there does.
  bool has_implicit_rates = false;
  for (int e = 0; e < exch->num_rate_species; ++e) {
    const struct vlasov_species *s = exch->rate_species[e];
    has_implicit_rates =
      has_implicit_rates ||
      (s->type == GKYL_SPECIES_PKPM && ((s->kinetic->pkpm.collision_id == GKYL_BGK_COLLISIONS &&
                                         s->kinetic->pkpm.bgk.is_implicit) ||
                                        s->kinetic->pkpm.src_bgk.is_implicit));
  }
  exch->has_stage_rates = has_implicit_rates && (exch->is_in_source || exch->num_species == 0);
  // The iterations of the collisions in the source step: two by default where a frequency of the
  // exchange or of the collisions with static partners depends on the node values.
  bool has_state_rates = false;
  for (int e = 0; e < exch->num_rate_species; ++e) {
    has_state_rates = has_state_rates || exch->rate_species[e]->coll_cross->has_state_rates;
  }
  exch->source_iters = exch->iters_inp > 0 ? exch->iters_inp : (has_state_rates ? 2 : 1);
  vm_coll_exchange_diag_init(app);
  // the fields of the exchange are those of its species
  exch->has_fields = false;
  for (int i = 0; i < app->num_species; ++i) {
    const struct vlasov_species *s = &app->species[i];
    const struct gkyl_vlasov_collisions *coll =
      s->kinetic ? &s->kinetic->info.collisions : (s->fluid ? &s->fluid->info.collisions : 0);
    if (coll && coll->write_coll_exchange && pos[i] < 0) {
      gkyl_exit(
        "vm_coll_exchange: write_coll_exchange is for a PKPM species or a fluid in the exchange "
        "(with partners that are not static)."
      );
    }
  }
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
      .num_partners = 0,
    };
    int num_partners = is_sr ? cross->num_sr_partners : cross->num_cross_collisions;
    for (int i = 0; i < num_partners; ++i) {
      const struct vlasov_species *other = is_sr ? cross->sr_partner[i] : cross->collide_with[i];
      if (vlasov_species_is_static(other)) {
        continue;
      }
      int j = species[e].num_partners++;
      species[e].partner[j] = pos[other - app->species];
      species[e].model[j] = is_sr ? GKYL_FLUID_COLL_CROSS_COULOMB : GKYL_FLUID_COLL_CROSS_GREENE;
      // the coefficient of a Newtonian pair is the array of its first species
      const struct vm_coll_cross *first = s < other ? cross : other->coll_cross;
      species[e].coef[j] = is_sr ? cross->sr_coef[i] :
                                   first->coef[s < other ? i : cross->other_idx[i]];
      exch->diag_partner[e][j] = i;
    }
  }
  exch->up = gkyl_fluid_coll_cross_inew(&(struct gkyl_fluid_coll_cross_inp){
    .conf_basis = &app->basis,
    .num_species = exch->num_species,
    .species = species,
    .use_gpu = app->use_gpu,
  });
  vm_coll_exchange_fields_init(app, species);
  exch->exchange = exch->is_in_source ? vm_coll_exchange_none : vm_coll_exchange_nodal;
  if (exch->num_iters > 1 && !exch->is_in_source) {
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
  if (exch->has_stage_rates) {
    vm_coll_exchange_pair_coefs(app);
  }
  // explicit collisions with static species: their gains of the stage
  vm_coll_static_stage_record(app, stage, dt);
  app->stat.species_coll_tm += gkyl_time_diff_now_sec(wst);
}

void
vm_coll_exchange_release(const gkyl_vlasov_app *app)
{
  const struct vm_coll_exchange *exch = &app->coll_exchange;
  if (exch->num_species > 0 && exch->has_fields) {
    gkyl_fluid_coll_cross_release(exch->up_fields);
    for (int e = 0; e < exch->num_species; ++e) {
      gkyl_array_release(exch->field[e]);
      if (exch->field_prim[e]) {
        gkyl_array_release(exch->field_prim[e]);
      }
    }
    for (int p = 0; p < exch->num_pairs; ++p) {
      gkyl_array_release(exch->field_coef[p]);
    }
    for (int k = 0; k < 2; ++k) {
      gkyl_array_release(exch->field_nu[k]);
    }
  }
  if (exch->num_species > 0) {
    gkyl_fluid_coll_cross_release(exch->up);
    for (int e = 0; e < (exch->num_iters > 1 && !exch->is_in_source ? exch->num_species : 0); ++e) {
      gkyl_array_release(exch->fluid_save[e]);
      gkyl_array_release(exch->fluid_rate[e]);
    }
  }
  // (the species are released before the exchange)
  for (int e = 0; e < (exch->has_diag ? exch->num_species : 0); ++e) {
    gkyl_array_release(exch->diag_prim[e]);
    gkyl_array_release(exch->diag_transfer[e]);
  }
  for (int d = 0; d < (exch->has_diag ? exch->num_diag : 0); ++d) {
    for (int i = 0; exch->diag_write[d] && i < exch->diag_num_partners[d]; ++i) {
      gkyl_dynvec_release(exch->diag_gain[d][i]);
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
