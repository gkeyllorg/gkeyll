#include <assert.h>
#include <float.h>

#include <gkyl_alloc.h>
#include <gkyl_array_ops.h>
#include <gkyl_dg_eqn.h>
#include <gkyl_util.h>
#include <gkyl_vlasov_priv.h>

bool
vm_fluid_em_coupling_supported(const struct vlasov_species *sp)
{
  // The fluid aspects that carry a charge density and a momentum: that of a PKPM species, and the
  // Euler, isothermal Euler, special relativistic Euler and ten-moment equations of a fluid species
  // (not the special relativistic Euler equations of an ultra-relativistic gas, which has no
  // rest-mass density).
  if (sp->type == GKYL_SPECIES_PKPM) {
    return true;
  }
  return sp->type == GKYL_SPECIES_FLUID && (sp->fluid->info.equation->type == GKYL_EQN_EULER ||
                                            sp->fluid->info.equation->type == GKYL_EQN_ISO_EULER ||
                                            sp->fluid->info.equation->type == GKYL_EQN_SR_EULER ||
                                            sp->fluid->info.equation->type == GKYL_EQN_TEN_MOMENT);
}

bool
vm_fluid_em_coupling_advanced(const struct vlasov_species *sp)
{
  // A static fluid species carries a momentum the coupling does not change.
  return vm_fluid_em_coupling_supported(sp) &&
         !(sp->type == GKYL_SPECIES_FLUID && sp->fluid->info.is_static);
}

static double
fluid_em_coupling_dt_none(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em)
{
  return DBL_MAX;
}

// The step bound of the densities that couple explicitly to the field, cfl / omega with omega^2
// the largest sum over the rate list of the weight times the cell average of the physical
// density at the start of the update. Maxwell split: the current of a kinetic species at the
// start of a source step is a known current of the step, so the step resolves its plasma
// frequency. Poisson field: every species couples explicitly to the potentials (a fluid aspect
// through the kick, a kinetic species in the stages of the transport step), a leapfrog stable
// for omega dt < 2 at a fixed step (derived for the plasma oscillation of a cold plasma at every
// angle to B and every Omega dt; the Jeans rate of self-gravity is resolved for accuracy).
static double
fluid_em_coupling_dt_rate(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em)
{
  gkyl_array_clear(fl_em->omega_sq, 0.0);
  const struct vlasov_rate_list *rl = &fl_em->rates;
  for (int k = 0; k < rl->num; ++k) {
    struct vlasov_species *sp = &app->species[rl->idx[k]];
    const struct gkyl_array *fin = sp->kinetic ? sp->kinetic->f : 0;
    const struct gkyl_array *fluidin = sp->fluid ? sp->fluid->fluid : 0;
    vlasov_species_accumulate_omega_sq(
      app, sp, fin, fluidin, rl->weight[k], fl_em->dens_avg, fl_em->omega_sq
    );
  }
  gkyl_array_reduce_range(fl_em->omega_sq_max, fl_em->omega_sq, GKYL_MAX, &app->local);

  double omega_sq_ho[1];
  if (app->use_gpu) {
    gkyl_cu_memcpy(omega_sq_ho, fl_em->omega_sq_max, sizeof(double), GKYL_CU_MEMCPY_D2H);
  } else {
    omega_sq_ho[0] = fl_em->omega_sq_max[0];
  }
  double omega_sq_local = omega_sq_ho[0], omega_sq_global;
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_MAX, 1, &omega_sq_local, &omega_sq_global);
  return omega_sq_global > 0.0 ? app->cfl / sqrt(omega_sq_global) : DBL_MAX;
}

// The arrays of the step bound and its function, once the rate lists are set.
static void
fluid_em_coupling_rate_init(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em)
{
  fl_em->omega_sq = 0;
  fl_em->dens_avg = 0;
  fl_em->omega_sq_max = 0;
  fl_em->src_dt_func = fluid_em_coupling_dt_none;
  if (fl_em->rates.num > 0) {
    fl_em->omega_sq = mkarr(app->use_gpu, 1, app->local_ext.volume);
    fl_em->dens_avg = mkarr(app->use_gpu, 1, app->local_ext.volume);
    fl_em->omega_sq_max = app->use_gpu ? gkyl_cu_malloc(sizeof(double)) :
                                         gkyl_malloc(sizeof(double));
    fl_em->src_dt_func = fluid_em_coupling_dt_rate;
  }
}

// Sample a function of the solve at its nodes at a time (on the host, then to the device).
static void
fluid_em_coupling_sample(
  struct gkyl_vlasov_app *app, const struct gkyl_eval_on_quad_nodes *eval, double tm,
  struct gkyl_array *nodal_host, struct gkyl_array *nodal
)
{
  gkyl_eval_on_quad_nodes_advance(eval, tm, nodal_host);
  if (app->use_gpu) {
    // On the CPU nodal_host is nodal itself.
    gkyl_array_copy(nodal, nodal_host);
  }
}

// The external fields and, if the solve takes it, the applied current at the nodes of the solve,
// sampled here at t = 0 (a time-dependent one again in every source step); zero where there is
// none.
static void
fluid_em_coupling_nodal_init(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, bool has_app_current
)
{
  struct vm_field *field = app->field;
  int num_nodes = gkyl_eval_on_quad_nodes_num_nodes(&app->basis);
  long num_cells = app->local_ext.volume;

  fl_em->ext_em_nodal = mkarr(app->use_gpu, 6 * num_nodes, num_cells);
  gkyl_array_clear(fl_em->ext_em_nodal, 0.0);
  fl_em->ext_em_nodal_host = app->use_gpu ? mkarr(false, 6 * num_nodes, num_cells) :
                                            gkyl_array_acquire(fl_em->ext_em_nodal);
  gkyl_array_clear(fl_em->ext_em_nodal_host, 0.0);
  fl_em->ext_em_eval = 0;
  if (field->has_ext_em) {
    fl_em->ext_em_eval = gkyl_eval_on_quad_nodes_inew(&(struct gkyl_eval_on_quad_nodes_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .range = &app->local,
      .num_ret_vals = 6,
      .eval = field->info.ext_em,
      .ctx = field->info.ext_em_ctx,
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });
    fluid_em_coupling_sample(
      app, fl_em->ext_em_eval, 0.0, fl_em->ext_em_nodal_host, fl_em->ext_em_nodal
    );
  }

  fl_em->app_current_nodal = mkarr(app->use_gpu, 3 * num_nodes, num_cells);
  gkyl_array_clear(fl_em->app_current_nodal, 0.0);
  fl_em->app_current_nodal_host = app->use_gpu ? mkarr(false, 3 * num_nodes, num_cells) :
                                                 gkyl_array_acquire(fl_em->app_current_nodal);
  gkyl_array_clear(fl_em->app_current_nodal_host, 0.0);
  fl_em->app_current_eval = 0;
  if (has_app_current) {
    fl_em->app_current_eval = gkyl_eval_on_quad_nodes_inew(&(struct gkyl_eval_on_quad_nodes_inp){
      .grid = &app->grid,
      .basis = &app->basis,
      .range = &app->local,
      .num_ret_vals = 3,
      .eval = field->info.app_current,
      .ctx = field->info.app_current_ctx,
      .c2p_func = vm_pos_c2p,
      .c2p_func_ctx = app->pos_map,
    });
    fluid_em_coupling_sample(
      app, fl_em->app_current_eval, 0.0, fl_em->app_current_nodal_host, fl_em->app_current_nodal
    );
  }
}

// The solve of a source step. The fluids and the field carry the Jacobians of their solvers, which
// the solve divides out at its nodes, and each takes its own back. It advances the momenta of the
// fluids and the electric field (with the resistive layer, if any), and the energy of a fluid that
// has one by the work of the field, the change of the bulk kinetic energy. The density is
// unchanged, and so is the internal energy at the nodes unless the species collides with static
// species, whose friction and relaxation of the internal energy the solve then takes as well
// (vm_coll_static.c). A special relativistic Euler fluid keeps D and its entropy at the nodes: its
// tau gains the work of the field along the isentrope of the old state.
static void
fluid_em_coupling_solve(
  struct vm_fluid_em_coupling *fl_em, double dt, struct gkyl_array *fluids[GKYL_MAX_SPECIES],
  struct gkyl_array *em
)
{
  if (fl_em->is_start) {
    gkyl_dg_calc_fluid_em_coupling_start(fl_em->slvr, dt, fluids, em);
  } else {
    gkyl_dg_calc_fluid_em_coupling_advance(fl_em->slvr, dt, fluids, em);
  }
}

// The gains of the collisions in the source step over dt from the averages it returned, for the
// update that completes to add to the totals. The start of a run records those of its averages over
// -dt/2, the exchange it takes from the initial state, which the first update adds.
static void
fluid_em_coupling_record_gains(
  struct gkyl_vlasov_app *app, const struct vm_fluid_em_coupling *fl_em, double dt
)
{
  if (fl_em->is_start) {
    vm_coll_static_source_record(app, -0.5 * dt);
    vm_coll_exchange_source_record(app, -0.5 * dt);
    vm_coll_exchange_hold_start(app);
  } else {
    vm_coll_static_source_record(app, dt);
    vm_coll_exchange_source_record(app, dt);
  }
}

static void
fluid_em_coupling_advance(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double dt,
  struct gkyl_array *fluids[GKYL_MAX_SPECIES]
)
{
  fluid_em_coupling_solve(fl_em, dt, fluids, fl_em->em_solve);
}

// Domain mean of E_x of the field of the solve, which carries the Jacobian of the grid: its cell
// averages sum to the integral over the physical domain.
static double
fluid_em_coupling_ex_mean(struct gkyl_vlasov_app *app)
{
  return vm_field_ghost_current_mean(app, app->field, 1.0, app->field->em);
}

// The solve with the ghost current (1x periodic): a uniform current along x whose strength keeps
// the average of E_x at its value at the start of the step, so that the average current of the
// fluids over the step drives no uniform field (the kinetic species remove their own average
// when they deposit their current). The solve is linear in the current at a fixed initial state:
// two trial solves, without and with a unit ghost current, give the strength, and a third takes
// the step (the energy of an Euler fluid is not linear in the current).
static void
fluid_em_coupling_advance_ghost(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double dt,
  struct gkyl_array *fluids[GKYL_MAX_SPECIES]
)
{
  struct vm_field *field = app->field;
  int num_fluid = fl_em->num_fluid;

  for (int i = 0; i < num_fluid; ++i) {
    gkyl_array_copy(fl_em->fluid_ghost[i], fluids[i]);
  }
  gkyl_array_copy(fl_em->em_ghost, fl_em->em_solve);
  double ex_mean_start = vm_field_ghost_current_mean(app, field, 1.0, field->em);

  double ghost_current[3] = {0.0, 1.0, 0.0}; // the trial strengths; the last is the solution
  double ex_mean_trial[2];
  double ghost_current_prev = 0.0;
  for (int trial = 0; trial < 3; ++trial) {
    if (trial == 2) {
      ghost_current[2] = (ex_mean_start - ex_mean_trial[0]) / (ex_mean_trial[1] - ex_mean_trial[0]);
    }
    gkyl_array_accumulate_range(
      fl_em->curl_current, ghost_current[trial] - ghost_current_prev, fl_em->ghost_unit, &app->local
    );
    ghost_current_prev = ghost_current[trial];
    for (int i = 0; i < num_fluid; ++i) {
      gkyl_array_copy(fluids[i], fl_em->fluid_ghost[i]);
    }
    gkyl_array_copy(fl_em->em_solve, fl_em->em_ghost);
    fluid_em_coupling_advance(app, fl_em, dt, fluids);
    if (trial < 2) {
      ex_mean_trial[trial] = fluid_em_coupling_ex_mean(app);
    }
  }
}

// The field part of the staggered state: the Maxwell field (E advances in the source step), none
// for the Poisson field (its potentials follow the densities, which the source step leaves alone).
static void
fluid_em_coupling_save_field_maxwell(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em)
{
  gkyl_array_copy(fl_em->em_stag, app->field->em);
}

static void
fluid_em_coupling_restore_field_maxwell(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em
)
{
  gkyl_array_copy(app->field->em, fl_em->em_stag);
}

static void
fluid_em_coupling_field_none(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em)
{
}

// The fluid states of the solve, which carry the Jacobian of the grid (the solve divides it out
// at its nodes).
static void
fluid_em_coupling_fluids(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em,
  struct gkyl_array *fluids[GKYL_MAX_SPECIES]
)
{
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    fluids[i] = fl_em->species[i]->fluid->fluid;
  }
}

// Ten-moment species: their states at the start of the solve of a source step.
static void
fluid_em_coupling_ten_moment_save(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em)
{
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    if (fl_em->ten_moment_old[i]) {
      gkyl_array_copy(fl_em->ten_moment_old[i], fl_em->species[i]->fluid->fluid);
    }
  }
}

// Ten-moment species: after the solve, which advanced their momenta only, the sources of the
// pressure tensor at the nodes over the step (its rotation in the magnetic field of the solve, em
// over its Jacobian jacob_em with the external field, and its relaxation to isotropy), and the
// second moment of the new momentum. The start of a run (fl_em->is_start) inverts the average of
// the pressure tensors before and after the step instead, as the start of the momentum inverts
// that of the momenta, so that the first time-centred state the split writes is the initial one.
static void
fluid_em_coupling_ten_moment_sources(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double dt,
  const struct gkyl_array *em, const struct gkyl_array *jacob_em
)
{
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    if (fl_em->ten_moment_old[i]) {
      struct vm_fluid_species *fs = fl_em->species[i]->fluid;
      if (fl_em->is_start) {
        gkyl_dg_calc_ten_moment_vars_pressure_start(
          fs->calc_ten_moment_vars, &app->local, fl_em->qbym[i], fs->ten_moment_k0, dt, em,
          jacob_em, fl_em->ext_em_nodal, fl_em->ten_moment_old[i], fs->fluid
        );
      } else {
        gkyl_dg_calc_ten_moment_vars_pressure_source(
          fs->calc_ten_moment_vars, &app->local, fl_em->qbym[i], fs->ten_moment_k0, dt, em,
          jacob_em, fl_em->ext_em_nodal, fl_em->ten_moment_old[i], fs->fluid
        );
      }
    }
  }
}

// The boundary conditions of the fluids the solve has advanced.
static void
fluid_em_coupling_apply_bc_fluids(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em)
{
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    struct vm_fluid_species *fs = fl_em->species[i]->fluid;
    vm_fluid_species_apply_bc(app, fs, fs->fluid);
  }
}

// The source step of the Maxwell field.
static void
fluid_em_coupling_update_maxwell(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double tcurr, double dt
)
{
  struct gkyl_array *fluids[GKYL_MAX_SPECIES];

  fluid_em_coupling_fluids(app, fl_em, fluids);

  // Time-dependent external fields and applied current at the nodes of the solve.
  if (app->field->ext_em_evolve) {
    fluid_em_coupling_sample(
      app, fl_em->ext_em_eval, tcurr, fl_em->ext_em_nodal_host, fl_em->ext_em_nodal
    );
  }
  if (app->field->app_current_evolve && fl_em->app_current_eval) {
    fluid_em_coupling_sample(
      app, fl_em->app_current_eval, tcurr, fl_em->app_current_nodal_host, fl_em->app_current_nodal
    );
  }

  // The currents of the solve besides the fluids': the applied current (at the nodes), the
  // effective current of the curl and the current of the kinetic species. A static field takes
  // none of them (no applied current at its nodes and curl_current stays zero), so its E does not
  // change.
  struct vm_field *field = app->field;
  if (!field->info.is_static) {
    // Stormer-Verlet in the curl terms: E advances only here, with c^2 curl B of the field at
    // the start of the step (B is not changed by the sources) entering as the effective current
    // -eps0 c^2 curl B; the transport step then drifts B with this E.
    gkyl_array_clear(fl_em->curl_rhs, 0.0);
    vm_field_maxwell_rhs(app, field, field->em, fl_em->curl_rhs);
    // Leapfrog in the kinetic currents: each kinetic species deposits -q/eps0 M1 of its
    // distribution at the start of the step on the E rows, as it does on the stage right-hand
    // side of an explicit update; the transport step then moves it with the E of this step.
    // A static fluid species deposits the current of its fixed state the same way.
    for (int i = 0; i < fl_em->num_kinetic; ++i) {
      struct vlasov_species *sp = fl_em->kinetic[i];
      vlasov_species_accumulate_field_coupling(
        app, sp, sp->kinetic ? sp->kinetic->f : 0, sp->fluid ? sp->fluid->fluid : 0, fl_em->curl_rhs
      );
    }
    gkyl_array_set_offset(fl_em->curl_current, -field->info.epsilon0, fl_em->curl_rhs, 0);
  }

  // Collisions with static species: their coefficients from the fluid states at the start of the
  // step, and the gains of the species over the step. Collisions among the species: theirs.
  vm_coll_static_source_coefs(app);
  vm_coll_exchange_source_coefs(app);
  fluid_em_coupling_ten_moment_save(app, fl_em);
  fl_em->advance_func(app, fl_em, dt, fluids);
  fluid_em_coupling_ten_moment_sources(app, fl_em, dt, app->field->em, app->field->jacob_nodes);
  fluid_em_coupling_record_gains(app, fl_em, dt);

  // BCs of the updated fluids and field.
  fluid_em_coupling_apply_bc_fluids(app, fl_em);
  vlasov_field_apply_bc(app, app->field->em);
}

// The kick of the Poisson field: the fluids take the forces of the potentials of the present
// densities, which the kick does not change (so the potentials stand still over it), with the
// external field: the solve with a static field, whose E is -grad(phi + phi_ext), and the
// gravitational acceleration of every fluid. It advances the momenta, implicit in the external
// magnetic field, and the energies by the work of the forces; the electric field is unchanged.
static void
fluid_em_coupling_update_poisson(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double tcurr, double dt
)
{
  struct gkyl_array *fluids[GKYL_MAX_SPECIES];
  fluid_em_coupling_fluids(app, fl_em, fluids);

  // Time-dependent external fields (at the nodes of the solve) and potentials at the midpoint of
  // the source interval.
  if (app->field->ext_em_evolve) {
    fluid_em_coupling_sample(
      app, fl_em->ext_em_eval, tcurr, fl_em->ext_em_nodal_host, fl_em->ext_em_nodal
    );
  }
  if (app->field->ext_pot_evolve) {
    vlasov_field_calc_ext_pot(app, tcurr);
  }
  vp_field_calc_kick(app, app->field);

  vm_coll_static_source_coefs(app);
  vm_coll_exchange_source_coefs(app);
  fluid_em_coupling_ten_moment_save(app, fl_em);
  fluid_em_coupling_solve(fl_em, dt, fluids, app->field->em_pot);
  fluid_em_coupling_ten_moment_sources(app, fl_em, dt, app->field->em_pot, 0);
  fluid_em_coupling_record_gains(app, fl_em, dt);

  fluid_em_coupling_apply_bc_fluids(app, fl_em);
}

// The source step of a run without a field: the collisions with static species and the relaxation
// of the pressure tensor of ten-moment species (the solve with a static field that is zero).
static void
fluid_em_coupling_update_null(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double tcurr, double dt
)
{
  struct gkyl_array *fluids[GKYL_MAX_SPECIES];
  fluid_em_coupling_fluids(app, fl_em, fluids);

  vm_coll_static_source_coefs(app);
  vm_coll_exchange_source_coefs(app);
  fluid_em_coupling_ten_moment_save(app, fl_em);
  fluid_em_coupling_solve(fl_em, dt, fluids, fl_em->em_null);
  fluid_em_coupling_ten_moment_sources(app, fl_em, dt, fl_em->em_null, 0);
  fluid_em_coupling_record_gains(app, fl_em, dt);

  fluid_em_coupling_apply_bc_fluids(app, fl_em);
}

// The collisions of the gathered species with static species for the solver: the coefficients
// and the time averages of each species with static partners, and for the others an array of
// zeros and a buffer (both shared). Returns whether any species has static partners.
static bool
fluid_em_coupling_fric_arrays(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em,
  const struct gkyl_array *fric[GKYL_MAX_SPECIES], struct gkyl_array *fric_avg[GKYL_MAX_SPECIES]
)
{
  int num_nodes = app->basis.num_basis;
  long num_cells = app->local_ext.volume;
  bool has_fric = false;
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    has_fric = has_fric || fl_em->species[i]->coll_cross->num_static > 0;
  }
  fl_em->fric_zero = 0;
  fl_em->fric_avg_scratch = 0;
  if (has_fric) {
    fl_em->fric_zero = mkarr(app->use_gpu, GKYL_FLUID_COLL_STATIC_NUM_COEF * num_nodes, num_cells);
    gkyl_array_clear(fl_em->fric_zero, 0.0);
    fl_em->fric_avg_scratch =
      mkarr(app->use_gpu, GKYL_FLUID_COLL_STATIC_NUM_AVG * num_nodes, num_cells);
    gkyl_array_clear(fl_em->fric_avg_scratch, 0.0);
  }
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    const struct vm_coll_cross *cross = fl_em->species[i]->coll_cross;
    fric[i] = cross->num_static > 0 ? cross->fric : fl_em->fric_zero;
    // (the diagnostics of the collisions in the source step read the averages of every species)
    bool has_avg = cross->num_static > 0 || (app->coll_exchange.is_in_source && cross->fric_avg);
    fric_avg[i] = has_avg ? cross->fric_avg : fl_em->fric_avg_scratch;
  }
  return has_fric;
}

// The collisions among the gathered species for the solver.
struct fluid_em_coupling_coll_inp {
  double mass[GKYL_MAX_SPECIES]; // mass of each species (1 for one that gives none)
  int num_pairs;
  int pair[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES][2]; // positions among the gathered species
  const struct gkyl_array *coef[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES]; // exchange coefficients
};

// The pairs of the gathered species that collide with their exchange coefficients, and the arrays
// of the force of the transport step and of the share of it the solve takes, if the source step
// takes the collisions.
static void
fluid_em_coupling_coll_arrays(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em,
  struct fluid_em_coupling_coll_inp *coll
)
{
  const struct vm_coll_exchange *exch = &app->coll_exchange;
  fl_em->has_coll = exch->is_in_source;
  fl_em->has_coll_force = false;
  fl_em->coll_dt = 0.0;
  coll->num_pairs = 0;
  if (!fl_em->has_coll) {
    return;
  }
  int num_basis = app->basis.num_basis;
  int pos[GKYL_MAX_SPECIES]; // position of each species of the app among the gathered ones
  for (int i = 0; i < app->num_species; ++i) {
    pos[i] = -1;
  }
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    struct vlasov_species *sp = fl_em->species[i];
    const struct gkyl_array *fluid = sp->fluid->fluid;
    pos[sp - app->species] = i;
    coll->mass[i] = sp->mass > 0.0 ? sp->mass : 1.0;
    fl_em->coll_force[i] = mkarr(app->use_gpu, 3 * num_basis, fluid->size);
    gkyl_array_clear(fl_em->coll_force[i], 0.0);
    fl_em->coll_share[i] = mkarr(app->use_gpu, 4 * num_basis, fluid->size);
    gkyl_array_clear(fl_em->coll_share[i], 0.0);
    fl_em->coll_fluid_old[i] = mkarr(app->use_gpu, fluid->ncomp, fluid->size);
    fl_em->coll_share_rhs[i] = mkarr(app->use_gpu, fluid->ncomp, fluid->size);
    gkyl_array_clear(fl_em->coll_share_rhs[i], 0.0);
  }
  for (int p = 0; p < exch->num_pairs; ++p) {
    const struct vlasov_species *s = exch->pair_species[p];
    const struct vm_coll_cross *cross = s->coll_cross;
    int k = coll->num_pairs++;
    coll->pair[k][0] = pos[s - app->species];
    coll->pair[k][1] = pos[cross->collide_with[exch->pair_idx[p]] - app->species];
    coll->coef[k] = cross->coef[exch->pair_idx[p]];
    assert(coll->pair[k][0] >= 0 && coll->pair[k][1] >= 0);
  }
}

void
vm_fluid_em_coupling_coll_set_force(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double dt,
  struct gkyl_array *const fluid_old[], struct gkyl_array *const fluid_new[], bool has_share
)
{
  int num_basis = app->basis.num_basis;
  for (int i = 0; i < (fl_em->has_coll ? fl_em->num_fluid : 0); ++i) {
    // the momentum of the fluid state [rho, M (3), E]
    gkyl_array_set_offset(fl_em->coll_force[i], 1.0 / dt, fluid_new[i], num_basis);
    gkyl_array_accumulate_offset(fl_em->coll_force[i], -1.0 / dt, fluid_old[i], num_basis);
    if (has_share) {
      gkyl_array_accumulate_offset(fl_em->coll_force[i], 1.0, fl_em->coll_share[i], 0);
    }
  }
  fl_em->has_coll_force = fl_em->has_coll;
}

void
vm_fluid_em_coupling_coll_return_work(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em
)
{
  int num_basis = app->basis.num_basis;
  for (int i = 0; i < (fl_em->has_coll ? fl_em->num_fluid : 0); ++i) {
    struct gkyl_range_iter iter;
    gkyl_range_iter_init(&iter, &app->local);
    while (gkyl_range_iter_next(&iter)) {
      long loc = gkyl_range_idx(&app->local, iter.idx);
      const double *share = gkyl_array_cfetch(fl_em->coll_share[i], loc);
      double *fluid = gkyl_array_fetch(fl_em->species[i]->fluid->fluid, loc);
      for (int k = 0; k < num_basis; ++k) {
        fluid[4 * num_basis + k] -= share[3 * num_basis + k];
      }
    }
  }
}

void
vm_fluid_em_coupling_coll_transport(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double dt, bool is_on
)
{
  for (int i = 0; i < (fl_em->has_coll ? fl_em->num_fluid : 0); ++i) {
    struct vm_fluid_species *fs = fl_em->species[i]->fluid;
    fs->coll_share_rhs = is_on ? fl_em->coll_share_rhs[i] : 0;
    if (is_on) {
      int num_basis = app->basis.num_basis;
      gkyl_array_copy(fl_em->coll_fluid_old[i], fs->fluid);
      struct gkyl_range_iter iter;
      gkyl_range_iter_init(&iter, &app->local);
      while (gkyl_range_iter_next(&iter)) {
        long loc = gkyl_range_idx(&app->local, iter.idx);
        const double *share = gkyl_array_cfetch(fl_em->coll_share[i], loc);
        double *src = gkyl_array_fetch(fl_em->coll_share_rhs[i], loc);
        for (int k = 0; k < 4 * num_basis; ++k) {
          src[num_basis + k] = -share[k] * (k < 3 * num_basis ? 1.0 : 1.0 / dt);
        }
      }
    }
  }
}

// Gather the species whose fluid aspect carries a momentum the coupling advances (evolving fluid
// species and PKPM species; without a field, those of them that collide with static species and
// the ten-moment species with a relaxation of the pressure tensor, k0 > 0) and
// the species whose current is a known one (kinetic species and static fluid species that carry
// a momentum) in declaration order, whether each fluid state carries an energy, and the equation
// object of each special relativistic Euler fluid (NULL for the others).
static void
fluid_em_coupling_gather(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em,
  bool has_energy[GKYL_MAX_SPECIES], const struct gkyl_wv_eqn *sr_eqn[GKYL_MAX_SPECIES]
)
{
  fl_em->num_fluid = 0;
  fl_em->num_kinetic = 0;
  for (int i = 0; i < app->num_species; ++i) {
    struct vlasov_species *sp = &app->species[i];
    bool is_ten_moment = sp->type == GKYL_SPECIES_FLUID &&
                         sp->fluid->eqn_type == GKYL_EQN_TEN_MOMENT;
    bool is_solved = app->has_field || (sp->coll_cross && sp->coll_cross->num_static > 0) ||
                     (app->coll_exchange.is_in_source && sp->coll_cross &&
                      sp->coll_cross->num_cross_collisions > 0) ||
                     (is_ten_moment && sp->fluid->ten_moment_k0 > 0.0);
    if (vm_fluid_em_coupling_advanced(sp) && is_solved) {
      fl_em->species[fl_em->num_fluid] = sp;
      // A neutral species (a ten-moment fluid relaxing without a field) need not give a mass.
      fl_em->qbym[fl_em->num_fluid] = sp->charge != 0.0 ? sp->charge / sp->mass : 0.0;
      bool is_sr = sp->type == GKYL_SPECIES_FLUID && sp->fluid->eqn_type == GKYL_EQN_SR_EULER;
      has_energy[fl_em->num_fluid] = sp->type == GKYL_SPECIES_PKPM ||
                                     sp->fluid->eqn_type == GKYL_EQN_EULER || is_sr;
      sr_eqn[fl_em->num_fluid] = is_sr ? sp->fluid->equation : 0;
      fl_em->num_fluid += 1;
    }
    if (sp->type == GKYL_SPECIES_VLASOV ||
        (vm_fluid_em_coupling_supported(sp) && !vm_fluid_em_coupling_advanced(sp))) {
      fl_em->kinetic[fl_em->num_kinetic] = sp;
      fl_em->num_kinetic += 1;
    }
  }
}

// The coupling to the Poisson field: the kick of the staggered split (see vlasov_update_op_split).
static void
fluid_em_coupling_init_poisson(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em,
  const bool has_energy[GKYL_MAX_SPECIES]
)
{
  int num_basis = app->basis.num_basis;
  long num_cells = app->local_ext.volume;
  // No currents: the applied current of the solve is zero.
  fluid_em_coupling_nodal_init(app, fl_em, false);
  fl_em->curl_rhs = 0;
  fl_em->curl_current = mkarr(app->use_gpu, 3 * num_basis, num_cells);
  gkyl_array_clear(fl_em->curl_current, 0.0);
  fl_em->em_solve = 0;
  fl_em->sigma = 0;
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    const struct gkyl_array *fluid = fl_em->species[i]->fluid->fluid;
    fl_em->fluid_stag[i] = mkarr(app->use_gpu, fluid->ncomp, fluid->size);
  }
  fl_em->em_stag = 0;
  fl_em->accel_zero = mkarr(app->use_gpu, 3 * num_basis, num_cells);
  gkyl_array_clear(fl_em->accel_zero, 0.0);
  // The solve with a static field, which holds its arrays: the E rows keep E, so their scale is
  // immaterial (a run with self-gravity alone has no permittivity), the applied current is zero
  // and there is no resistive layer. Every fluid takes the gravitational acceleration of the
  // field (zero without self-gravity).
  const struct gkyl_array *accels[GKYL_MAX_SPECIES];
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    accels[i] = app->field->accel_grav;
  }
  double epsilon0 = app->field->info.epsilon0 > 0.0 ? app->field->info.epsilon0 : 1.0;
  const struct gkyl_array *fric[GKYL_MAX_SPECIES];
  struct gkyl_array *fric_avg[GKYL_MAX_SPECIES];
  bool has_fric = fluid_em_coupling_fric_arrays(app, fl_em, fric, fric_avg);
  struct fluid_em_coupling_coll_inp coll;
  fluid_em_coupling_coll_arrays(app, fl_em, &coll);
  fl_em->slvr = gkyl_dg_calc_fluid_em_coupling_inew(&(struct gkyl_dg_calc_fluid_em_coupling_inp){
    .conf_basis = &app->basis,
    .conf_range = &app->local,
    .num_species = fl_em->num_fluid,
    .qbym = fl_em->qbym,
    .has_energy = has_energy,
    .app_accel = accels,
    .ext_em = fl_em->ext_em_nodal,
    .app_current = fl_em->app_current_nodal,
    .curl_current = fl_em->curl_current,
    .sigma = 0,
    .jacob = app->jacob_nodes,
    .fric = has_fric ? fric : 0,
    .fric_avg = has_fric || fl_em->has_coll ? fric_avg : 0,
    .mass = fl_em->has_coll ? coll.mass : 0,
    .num_pairs = coll.num_pairs,
    .pair = coll.pair,
    .coef = coll.coef,
    .force = (const struct gkyl_array *const *)fl_em->coll_force,
    .share = fl_em->coll_share,
    .epsilon0 = epsilon0,
    .is_field_static = true,
    .use_gpu = app->use_gpu,
  });
  fl_em->advance_func = 0;
  fl_em->em_ghost = 0;

  // The species whose density sets a rate of the potentials, in declaration order.
  struct vlasov_rate_list *rl = &fl_em->rates;
  rl->num = 0;
  for (int i = 0; i < app->num_species; ++i) {
    struct vlasov_species *sp = &app->species[i];
    double rate_sq = 0.0;
    for (int p = 0; p < app->field->num_pots && sp->mass > 0.0; ++p) {
      const struct vp_potential *pot = &app->field->pots[p];
      rate_sq += fabs(pot->rate_sq_weight(pot, sp->charge, sp->mass));
    }
    if (!(rate_sq > 0.0)) {
      continue;
    }
    if (sp->type == GKYL_SPECIES_VLASOV) {
      rl->idx[rl->num] = i;
      rl->weight[rl->num] = rate_sq;
      rl->num += 1;
    } else if (vm_fluid_em_coupling_advanced(sp)) {
      rl->idx[rl->num] = i;
      rl->weight[rl->num] = rate_sq / sp->mass; // per unit mass density
      rl->num += 1;
    }
  }
  fluid_em_coupling_rate_init(app, fl_em);

  fl_em->update_func = fluid_em_coupling_update_poisson;
  fl_em->save_field_func = fluid_em_coupling_field_none;
  fl_em->restore_field_func = fluid_em_coupling_field_none;
}

// The source step of a run without a field: the collisions of the gathered species with static
// species (see vlasov_update_op_split). The solve is that of a static field that is zero, with
// no external field, current, layer or acceleration, so it has no step bound and the staggered
// state holds no field.
static void
fluid_em_coupling_init_null(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em,
  const bool has_energy[GKYL_MAX_SPECIES]
)
{
  int num_basis = app->basis.num_basis;
  int num_nodes = gkyl_eval_on_quad_nodes_num_nodes(&app->basis);
  long num_cells = app->local_ext.volume;
  fl_em->ext_em_nodal = mkarr(app->use_gpu, 6 * num_nodes, num_cells);
  gkyl_array_clear(fl_em->ext_em_nodal, 0.0);
  fl_em->ext_em_nodal_host = gkyl_array_acquire(fl_em->ext_em_nodal);
  fl_em->ext_em_eval = 0;
  fl_em->app_current_nodal = mkarr(app->use_gpu, 3 * num_nodes, num_cells);
  gkyl_array_clear(fl_em->app_current_nodal, 0.0);
  fl_em->app_current_nodal_host = gkyl_array_acquire(fl_em->app_current_nodal);
  fl_em->app_current_eval = 0;
  fl_em->curl_rhs = 0;
  fl_em->curl_current = mkarr(app->use_gpu, 3 * num_basis, num_cells);
  gkyl_array_clear(fl_em->curl_current, 0.0);
  fl_em->em_solve = 0;
  fl_em->sigma = 0;
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    const struct gkyl_array *fluid = fl_em->species[i]->fluid->fluid;
    fl_em->fluid_stag[i] = mkarr(app->use_gpu, fluid->ncomp, fluid->size);
  }
  fl_em->em_stag = 0;
  fl_em->accel_zero = mkarr(app->use_gpu, 3 * num_basis, num_cells);
  gkyl_array_clear(fl_em->accel_zero, 0.0);
  fl_em->em_null = mkarr(app->use_gpu, 8 * num_basis, num_cells);
  gkyl_array_clear(fl_em->em_null, 0.0);
  const struct gkyl_array *accels[GKYL_MAX_SPECIES];
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    accels[i] = fl_em->accel_zero;
  }
  const struct gkyl_array *fric[GKYL_MAX_SPECIES];
  struct gkyl_array *fric_avg[GKYL_MAX_SPECIES];
  // Without a field the solve may have no collisions with static species: the relaxation of the
  // pressure tensor of ten-moment species alone.
  bool has_fric = fluid_em_coupling_fric_arrays(app, fl_em, fric, fric_avg);
  struct fluid_em_coupling_coll_inp coll;
  fluid_em_coupling_coll_arrays(app, fl_em, &coll);
  fl_em->slvr = gkyl_dg_calc_fluid_em_coupling_inew(&(struct gkyl_dg_calc_fluid_em_coupling_inp){
    .conf_basis = &app->basis,
    .conf_range = &app->local,
    .num_species = fl_em->num_fluid,
    .qbym = fl_em->qbym,
    .has_energy = has_energy,
    .app_accel = accels,
    .ext_em = fl_em->ext_em_nodal,
    .app_current = fl_em->app_current_nodal,
    .curl_current = fl_em->curl_current,
    .sigma = 0,
    .jacob = app->jacob_nodes,
    .fric = has_fric ? fric : 0,
    .fric_avg = has_fric || fl_em->has_coll ? fric_avg : 0,
    .mass = fl_em->has_coll ? coll.mass : 0,
    .num_pairs = coll.num_pairs,
    .pair = coll.pair,
    .coef = coll.coef,
    .force = (const struct gkyl_array *const *)fl_em->coll_force,
    .share = fl_em->coll_share,
    .epsilon0 = 1.0,
    .is_field_static = true,
    .use_gpu = app->use_gpu,
  });
  fl_em->advance_func = 0;
  fl_em->em_ghost = 0;
  fl_em->rates.num = 0;
  fluid_em_coupling_rate_init(app, fl_em);

  fl_em->update_func = fluid_em_coupling_update_null;
  fl_em->save_field_func = fluid_em_coupling_field_none;
  fl_em->restore_field_func = fluid_em_coupling_field_none;
}

// initialize fluid-EM coupling object
struct vm_fluid_em_coupling *
vm_fluid_em_coupling_new(struct gkyl_vlasov_app *app)
{
  struct vm_fluid_em_coupling *fl_em = gkyl_malloc(sizeof(struct vm_fluid_em_coupling));
  fl_em->is_start = false;
  fl_em->share_dt = 0.0;

  bool has_energy[GKYL_MAX_SPECIES]; // the fluid state carries an energy (not isothermal Euler)
  // equation of each special relativistic Euler fluid (NULL for the other species)
  const struct gkyl_wv_eqn *sr_eqn[GKYL_MAX_SPECIES];
  fluid_em_coupling_gather(app, fl_em, has_energy, sr_eqn);
  // The energy books of the split, when every species of the solve has an energy.
  fl_em->has_energy = fl_em->num_fluid > 0;
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    fl_em->has_energy = fl_em->has_energy && fl_em->species[i]->fluid->energy_local_func;
  }
  for (int k = 0; k < 3; ++k) {
    fl_em->energy_books[k] = 0.0;
  }
  fl_em->energy_stag = 0.0;
  fl_em->energy_osc = 0.0;
  fl_em->energy_diag = fl_em->has_energy ? gkyl_dynvec_new(GKYL_DOUBLE, 5) : 0;
  fl_em->is_first_energy_write_call = true;
  fl_em->em_null = 0;
  // The states of the ten-moment species at the start of a solve (their momenta are those of the
  // solve, their second moments complete the step after it).
  for (int i = 0; i < GKYL_MAX_SPECIES; ++i) {
    fl_em->ten_moment_old[i] = 0;
  }
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    struct vlasov_species *sp = fl_em->species[i];
    if (sp->type == GKYL_SPECIES_FLUID && sp->fluid->eqn_type == GKYL_EQN_TEN_MOMENT) {
      const struct gkyl_array *fluid = sp->fluid->fluid;
      fl_em->ten_moment_old[i] = mkarr(app->use_gpu, fluid->ncomp, fluid->size);
    }
  }

  // The source update is solved at the Gauss-Legendre nodes of the p = 1 basis.
  if (app->poly_order != 1) {
    gkyl_exit("vm_fluid_em_coupling: fluid-EM coupling requires polynomial order 1.");
  }
  // Collisions with static species enter the solve of Newtonian species only.
  bool has_sr = false;
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    has_sr = has_sr || sr_eqn[i] != 0;
  }
  if (has_sr && app->coll_exchange.num_fric > 0) {
    gkyl_exit(
      "vm_fluid_em_coupling: collisions with static species are not supported in the implicit source step of a run with special relativistic Euler fluids (deferred: the node solve with relativistic species has no friction); use_explicit_sources takes them in the stages."
    );
  }
  if (!app->has_field) {
    fluid_em_coupling_init_null(app, fl_em, has_energy);
    return fl_em;
  }
  if (app->field->field_id == GKYL_FIELD_PHI) {
    fluid_em_coupling_init_poisson(app, fl_em, has_energy);
    return fl_em;
  }

  int num_basis = app->basis.num_basis;
  long num_cells = app->local_ext.volume;
  fl_em->curl_rhs = mkarr(app->use_gpu, 8 * num_basis, num_cells);
  fl_em->curl_current = mkarr(app->use_gpu, 3 * num_basis, num_cells);
  gkyl_array_clear(fl_em->curl_current, 0.0);
  // The solve advances the evolved field. On the mapping mapc2p its Jacobian at the nodes is the
  // projection of the Jacobian of the map with the quadrature of the field (vm_field.jacob_nodes),
  // which makes a uniform E of the solve a uniform field of the Maxwell solve, and the fluids carry
  // that of their own quadrature (gkyl_vlasov_app.jacob_nodes); otherwise both are the Jacobian of
  // the position map.
  fl_em->em_solve = app->field->em;
  // The external fields and the applied current at the nodes of the solve; a static field takes
  // no current.
  fluid_em_coupling_nodal_init(
    app, fl_em, app->field->has_app_current && !app->field->info.is_static
  );
  // The resistive layer damps E in the solve; a static field has none.
  fl_em->sigma = app->field->has_sigma && !app->field->info.is_static ? app->field->sigma : 0;
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    const struct gkyl_array *fluid = fl_em->species[i]->fluid->fluid;
    fl_em->fluid_stag[i] = mkarr(app->use_gpu, fluid->ncomp, fluid->size);
  }
  fl_em->em_stag = mkarr(app->use_gpu, app->field->em->ncomp, app->field->em->size);
  fl_em->accel_zero = mkarr(app->use_gpu, 3 * num_basis, num_cells);
  gkyl_array_clear(fl_em->accel_zero, 0.0);

  // The solver, which holds the arrays of the solve: the zero acceleration of every species, the
  // external fields and the applied current at the nodes, the other known currents and the layer.
  const struct gkyl_array *accels[GKYL_MAX_SPECIES];
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    accels[i] = fl_em->accel_zero;
  }
  const struct gkyl_array *fric[GKYL_MAX_SPECIES];
  struct gkyl_array *fric_avg[GKYL_MAX_SPECIES];
  bool has_fric = fluid_em_coupling_fric_arrays(app, fl_em, fric, fric_avg);
  struct fluid_em_coupling_coll_inp coll;
  fluid_em_coupling_coll_arrays(app, fl_em, &coll);
  fl_em->slvr = gkyl_dg_calc_fluid_em_coupling_inew(&(struct gkyl_dg_calc_fluid_em_coupling_inp){
    .conf_basis = &app->basis,
    .conf_range = &app->local,
    .num_species = fl_em->num_fluid,
    .qbym = fl_em->qbym,
    .has_energy = has_energy,
    .sr_eqn = sr_eqn,
    .app_accel = accels,
    .ext_em = fl_em->ext_em_nodal,
    .app_current = fl_em->app_current_nodal,
    .curl_current = fl_em->curl_current,
    .sigma = fl_em->sigma,
    .jacob = app->jacob_nodes,
    .jacob_em = app->field->jacob_nodes,
    .fric = has_fric ? fric : 0,
    .fric_avg = has_fric || fl_em->has_coll ? fric_avg : 0,
    .mass = fl_em->has_coll ? coll.mass : 0,
    .num_pairs = coll.num_pairs,
    .pair = coll.pair,
    .coef = coll.coef,
    .force = (const struct gkyl_array *const *)fl_em->coll_force,
    .share = fl_em->coll_share,
    .epsilon0 = app->field->info.epsilon0,
    .is_field_static = app->field->info.is_static,
    .use_gpu = app->use_gpu,
  });

  // Ghost current: the fluids' average current over a source step is removed as well (a static
  // field takes no current).
  fl_em->advance_func = fluid_em_coupling_advance;
  fl_em->em_ghost = 0;
  if (app->field->use_ghost_current && !app->field->info.is_static) {
    fl_em->advance_func = fluid_em_coupling_advance_ghost;
    for (int i = 0; i < fl_em->num_fluid; ++i) {
      const struct gkyl_array *fluid = fl_em->species[i]->fluid->fluid;
      fl_em->fluid_ghost[i] = mkarr(app->use_gpu, fluid->ncomp, fluid->size);
    }
    fl_em->em_ghost = mkarr(app->use_gpu, app->field->em->ncomp, app->field->em->size);
    fl_em->ghost_unit = mkarr(app->use_gpu, 1, num_cells);
    gkyl_array_clear(fl_em->ghost_unit, 1.0);
    gkyl_vlasov_position_map_rescale_jacobpos_conf(
      app->pos_map, &app->local, fl_em->ghost_unit, fl_em->ghost_unit
    );
  }

  // The plasma frequency of the charged kinetic species sets the step (the fluids are implicit in
  // the source step); a static field takes no current, so they set none.
  struct vlasov_rate_list *rl = &fl_em->rates;
  rl->num = 0;
  for (int i = 0; i < app->num_species && !app->field->info.is_static; ++i) {
    struct vlasov_species *sp = &app->species[i];
    if (sp->type == GKYL_SPECIES_VLASOV && sp->charge != 0.0) {
      rl->idx[rl->num] = i;
      rl->weight[rl->num] = sp->charge * sp->charge / (app->field->info.epsilon0 * sp->mass);
      rl->num += 1;
    }
  }
  fluid_em_coupling_rate_init(app, fl_em);

  fl_em->update_func = fluid_em_coupling_update_maxwell;
  fl_em->save_field_func = fluid_em_coupling_save_field_maxwell;
  fl_em->restore_field_func = fluid_em_coupling_restore_field_maxwell;

  return fl_em;
}

void
vm_fluid_em_coupling_update(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double tcurr, double dt
)
{
  fl_em->update_func(app, fl_em, tcurr, dt);
}

void
vm_fluid_em_coupling_start(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double tcurr, double dt
)
{
  fl_em->is_start = true;
  fl_em->update_func(app, fl_em, tcurr, dt);
  fl_em->is_start = false;
}

void
vm_fluid_em_coupling_blend(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double dt, double w
)
{
  struct gkyl_array *fluids[GKYL_MAX_SPECIES];
  fluid_em_coupling_fluids(app, fl_em, fluids);
  // Ten-moment species whose pressure tensor relaxes: the blend integrates the relaxation over w dt
  // (the step blended took dt) and interpolates the rest
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    struct vm_fluid_species *fs = fl_em->species[i]->fluid;
    if (fl_em->ten_moment_old[i] && fs->ten_moment_k0 > 0.0) {
      gkyl_dg_calc_ten_moment_vars_pressure_blend(
        fs->calc_ten_moment_vars, &app->local, fs->ten_moment_k0, dt, w, fl_em->fluid_stag[i],
        fluids[i]
      );
    }
  }
  gkyl_dg_calc_fluid_em_coupling_blend(
    fl_em->slvr, w, fl_em->fluid_stag, fluids, fl_em->em_stag, fl_em->em_stag ? app->field->em : 0
  );
  fluid_em_coupling_apply_bc_fluids(app, fl_em);
  if (fl_em->em_stag) {
    vlasov_field_apply_bc(app, app->field->em);
  }
}

void
vm_fluid_em_coupling_set_share_dt(
  struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em, double dt_share
)
{
  if (fl_em->slvr) {
    gkyl_dg_calc_fluid_em_coupling_set_share_dt(fl_em->slvr, dt_share);
  }
}

double
vm_fluid_em_coupling_energy_local(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em)
{
  double energy = 0.0;
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    struct vm_fluid_species *fs = fl_em->species[i]->fluid;
    energy += fs->energy_local_func(app, fs);
  }
  if (fl_em->em_stag) {
    // the evolved Maxwell field: (epsilon0/2) int E^2 + (1/(2 mu0)) int B^2
    double em[6] = {0.0};
    vm_field_energy_local(app, app->field, em);
    for (int d = 0; d < 3; ++d) {
      energy += 0.5 * app->field->info.epsilon0 * em[d] + 0.5 / app->field->info.mu0 * em[3 + d];
    }
  }
  return energy;
}

void
vm_fluid_em_coupling_save_field(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em)
{
  fl_em->save_field_func(app, fl_em);
}

void
vm_fluid_em_coupling_restore_field(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em)
{
  fl_em->restore_field_func(app, fl_em);
}

double
vm_fluid_em_coupling_dt(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em)
{
  return fl_em->src_dt_func(app, fl_em);
}

void
vm_fluid_em_coupling_limit(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em)
{
  // The positivity limiter keeps the internal energy positive at the vertices of the fluids, and
  // a limited field (limit_em) is limited: E enters the transport step as the stages of an
  // explicit update leave it.
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    struct vm_fluid_species *fs = fl_em->species[i]->fluid;
    vm_fluid_species_apply_positivity(app, fs, fs->fluid);
    vm_fluid_species_apply_bc(app, fs, fs->fluid);
  }
  vlasov_field_limiter(app, app->field->em);
}

void
vm_fluid_em_coupling_release(struct gkyl_vlasov_app *app, struct vm_fluid_em_coupling *fl_em)
{
  gkyl_dg_calc_fluid_em_coupling_release(fl_em->slvr);
  if (fl_em->curl_rhs) {
    gkyl_array_release(fl_em->curl_rhs);
  }
  gkyl_array_release(fl_em->curl_current);
  gkyl_array_release(fl_em->ext_em_nodal);
  gkyl_array_release(fl_em->ext_em_nodal_host);
  gkyl_array_release(fl_em->app_current_nodal);
  gkyl_array_release(fl_em->app_current_nodal_host);
  if (fl_em->ext_em_eval) {
    gkyl_eval_on_quad_nodes_release(fl_em->ext_em_eval);
  }
  if (fl_em->app_current_eval) {
    gkyl_eval_on_quad_nodes_release(fl_em->app_current_eval);
  }
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    gkyl_array_release(fl_em->fluid_stag[i]);
    if (fl_em->ten_moment_old[i]) {
      gkyl_array_release(fl_em->ten_moment_old[i]);
    }
  }
  if (fl_em->em_stag) {
    gkyl_array_release(fl_em->em_stag);
  }
  gkyl_array_release(fl_em->accel_zero);
  if (fl_em->em_null) {
    gkyl_array_release(fl_em->em_null);
  }
  if (fl_em->fric_zero) {
    gkyl_array_release(fl_em->fric_zero);
    gkyl_array_release(fl_em->fric_avg_scratch);
  }
  if (fl_em->em_ghost) {
    for (int i = 0; i < fl_em->num_fluid; ++i) {
      gkyl_array_release(fl_em->fluid_ghost[i]);
    }
    gkyl_array_release(fl_em->em_ghost);
    gkyl_array_release(fl_em->ghost_unit);
  }
  if (fl_em->omega_sq) {
    gkyl_array_release(fl_em->omega_sq);
    gkyl_array_release(fl_em->dens_avg);
    if (app->use_gpu) {
      gkyl_cu_free(fl_em->omega_sq_max);
    } else {
      gkyl_free(fl_em->omega_sq_max);
    }
  }
  for (int i = 0; i < (fl_em->has_coll ? fl_em->num_fluid : 0); ++i) {
    gkyl_array_release(fl_em->coll_force[i]);
    gkyl_array_release(fl_em->coll_share[i]);
    gkyl_array_release(fl_em->coll_share_rhs[i]);
    gkyl_array_release(fl_em->coll_fluid_old[i]);
  }
  if (fl_em->energy_diag) {
    gkyl_dynvec_release(fl_em->energy_diag);
  }
  gkyl_free(fl_em);
}
