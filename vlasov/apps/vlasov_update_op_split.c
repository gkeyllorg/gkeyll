#include <float.h>

#include <gkyl_vlasov_priv.h>

// Staggered operator split of the implicit fluid-Maxwell source step S and the SSP-RK3 transport
// step T. Each update is the Strang step S(h/2) T(h) S(h/2) of the step h it takes, with the two
// source half steps between consecutive transport steps taken as one step; between updates the
// fluids and E lag tcurr by half the last step. That step runs from the midpoint of the last
// transport step to the planned midpoint of the next, over tau = (h' + h)/2 for the steps h' and h
// (gkyl_dg_calc_fluid_em_coupling_step). T of step h adds h (F - P) to the momenta, F its force
// (transport_force, kept from the last T) and P the share of F that S takes (P = 0 without
// friction), so between the steps the momenta are offset by (h/2)(F - P) from those of the
// time-centred state. F is the acceleration form of the change over T, (M - u' rho)/h + P with u'
// the velocity before T (relativistic: S less the momentum of the isentrope of the new state at the
// four-velocity before), so that the momentum the advected mass carries is no force
// (gkyl_dg_calc_fluid_em_coupling_transport_force). S gives back the offset of the step before,
// M -= (h'/2)(F - P'), solves over tau with all of F in the solve, and gives the offset of the step
// after, M -= (h/2)(F - Pi F), Pi the projector of the share with the weights of max(h, tau), the
// longer of T and S, so that a motion S takes with theta > 1/2 has all of F in the share (no kicks)
// for any sequence of steps, also after a shorter step (fluid_em_coupling_coll_node_split_step). T
// takes the
// share of its own force back stage by stage, P = Pi f' with f' the acceleration force f of each
// stage less the force of the common acceleration of each group of colliding species at the
// inertias of the stage (Pi annihilates it at the inertias of S, so that a common acceleration has
// no share when the composition changes over the steps), with its work at the velocities of the
// stage (vm_fluid_em_coupling_stage_share): the impulse of the share is that of the interval and of
// the force that act in it, also for a force that changes over the steps (a relaxing stress, a
// moving pattern). S gives back P', the SSP-RK3 mean of the stages, and moves the share to the
// middle of its own interval: its solve takes, with F, the change of the share from the middle of
// T to that of S, D (h' + h)/(4 h'), from the change D = P_2 - P_1 over the stages of T (the share
// of the forward-Euler state at the end of T less that at its start). The friction then balances
// the force of T at the time of the field of the solve: a stiff drift against forces that change
// over the steps but cancel to a constant residual f_d (a field that the drift builds against an
// applied force) follows them to second order in h, where with the mean alone the drift has a
// relative error |dF/dt| h/(2 |f_d|). A residual that changes is followed to second order inside
// the solve (its current and heat), but the written state of a motion with nu tau > 1 lags it by
// (theta_m - 1/2) tau, theta_m the implicitness of the step of the motion (1/2 up to nu tau = 1,
// then towards 1: the slaved solution of the theta step), up to half a step, and after a change of
// the step the part of F that a motion with nu h < 1 does not share is offset in the written state
// by h/2 times its change over the step (the kick into T predicts it with the F of the step
// before): errors of order h that a near cancellation multiplies by |F|/|f_d|
// (merge-review/2026-12-22-implicit-review/RESPONSE.md). The move is a linear extrapolation, which
// grows a share that oscillates on the scale of the step (grid-scale relative modes at the CFL
// step, near the stability bound of SSP-RK3, grow with it for nu h of 0.5 to 0.6, where the mean
// alone is stable), so T scales D by 1/(1 + phi^2) for a phase phi of the share per step, which it
// measures from its stages: 1 for a share linear in time, and second order in h for any smooth
// one. The species that the share couples at a node take one factor, so that the momentum of a
// free group is kept. An equilibrium of S and T (E or the friction balancing the pressure gradient) whose
// discrete force of T is the same at every stage and step (it does not change with the offsets of
// the momenta, as at rest) has D = 0 and stays one for any sequence of steps, and its heat is the
// work of the forces at its flows. The work of the share is not matched exactly:
// the stages take P . u at their velocities and the solve does the work of the impulse at its own
// time-centred flows, which differ by the change of the flows over a step (the energy books of the
// share, below). In a closed pair with opposite pressure gradients the energy of the written state
// so changes, against the work of the share: by up to a fifth of it where the friction relaxes an
// initial relative flow within a step or two (nu h of 0.5 to 1; a part in 1e3 of the energy of
// that flow at h = 0.1, in proportion to h), by about 1% of it for nu h > 10, and to second order
// in h at a fixed collision frequency; at an equilibrium by less than 1% of it for nu h > 0.5,
// falling as (nu h)^-2 (merge-review/2026-12-22-implicit-review/RESPONSE.md). Folding the
// difference into the internal energy would conserve the total energy but put it in the heat of a
// balanced plasma, a small difference of large works (wrong by its whole size at nu h ~ 1), so the
// books report it instead. For h = h' and a motion that S takes time centred
// the kicks are the change of variables of the time-centred solve (without a share or
// relativistic species S is then the solve over h itself); a stiff motion shares all of F and its
// kicks vanish. A rotation (gyration, plasma
// oscillation) not resolved by the steps keeps its amplitude for constant steps; sustained
// alternations of the step pump undamped modes near the grid scale weakly (by 1e-5 per step at
// k c_s h = 0.1 for steps alternating by a factor 2), which the upwinding of T damps. The first
// update of a run starts the split from the initial state X0, which nothing lags (frame 0, its
// restart files and the diagnostics of t = 0 hold X0): a trial forward Euler step gives the step h
// and the force F of T on each fluid (its acceleration form, with no share), and S is the step with
// h' = 0: the solve over h/2 from X0 with all of F, after which the momenta give the offset of the
// first T. It is the solve of the run, so an equilibrium stays one, the heat of the start is that
// of a step of S from X0, and the run is second order from X0. If the CFL bound of a stage of T is
// more than 1% below the planned step, or a node of S finds no solution, the fluids, the field and
// the share of the last T are restored (the stages of a T that was attempted overwrite the share),
// and S is repeated for the smaller step. Applied fields and currents are evaluated at the middle
// of the interval of S. The applied accelerations of the species are not part of S: they act in
// the stages of T, with the pressure gradients they may balance, and reach S only through the
// force F of T (in S such a force is unbalanced and drives the plasma oscillation, at an amplitude
// growing as (omega_p h)^2).
//
// Special relativistic Euler fluids: S is the same time-centred step with the velocity of a
// species Sbar/(D G), G the secant inertia along the isentrope of its state at the start of S
// (h W in the limit of a small step): for given G the Newtonian solve, and Newton's method for the
// G of the relativistic species at every node (gkyl_dg_calc_fluid_em_coupling). S keeps D and
// exchanges energy with the field exactly, with no step bound; its kicks and its solve without
// collisions keep the entropy of such a fluid (the isentrope of its state), and a solve with
// collisions changes it by the heat of the exchange (gkyl_fluid_em_coupling_sr_coll_node.h).
//
// Kinetic species: the source step takes the current of each kinetic species at its start as a
// known current, and the transport step moves the species with the E of the source step. This
// leapfrog of the kinetic currents and E is stable for omega_p dt < 2, with omega_p the plasma
// frequency of the kinetic species, so the step is bounded by cfl_frac / omega_p
// (vm_fluid_em_coupling_dt).
//
// Poisson field: S is the kick of a kick-drift-kick scheme. The potentials are solved from the
// densities of all species at the start of S (S does not change them, so they are those at the
// end of the transport step before it, at tcurr), and the fluids take their forces in the solve of
// S with a static field: -q/m grad(phi + phi_ext) and -grad(phi_g), implicit in the external
// magnetic field. T moves the fluids with no force of the potentials (a kinetic species solves for
// them in each stage, from the stage densities of all species). The fluid momenta lag tcurr by half
// the last step, the densities and the potentials do not, and the staggered state holds no field.
// The coupling of the densities to the potentials is explicit: the step resolves omega_p (and the
// Jeans rate) of every species (vm_fluid_em_coupling_dt).
//
// Collisions with static species (vm_coll_static.c): a friction and a relaxation of the internal
// energy of their partners, sources of the fluid states that S takes with the Lorentz force (the
// friction damps for any step and its balance with the Lorentz force is a steady state of S). The
// share of F of a species with an energy is min(1, nu max(h, tau))^2 F, so that a stiff friction
// balances F with no offset. A run without a field whose species collide with static species takes the split
// for these sources alone; its staggered state holds no field.
//
// Collisions of Euler fluids and PKPM species with each other: S takes them too, and with them the
// share of F of each relative motion (gkyl_fluid_em_coupling_coll_node.h), so that the friction
// balances the pressure gradient as it does the Lorentz force (vm_coll_exchange_is_in_source: the
// whole app, with every pair in S and none in the stages). S changes the temperature of a PKPM
// species at fixed normalized distributions; its kinetic operator in the stages of T takes the
// heating of the exchange as part of its rate (vm_coll_exchange_pair_coefs).
//
// The force of the last transport step and the share it took back are written with the staggered
// state (<app>-<species>_force_restart_<frame>, <app>-<species>_share_restart_<frame>), whose
// metadata give the version of their layout (op_split_layout, VLASOV_OP_SPLIT_LAYOUT). A restart
// from a frame after the first update of an earlier layout fails with a message (the force of that
// layout was the change of the momenta and its share a prediction); frame 0 restarts in any.
//
// Energy books (vlasov_op_split_calc_energy, <app>-op_split_energy.gkyl): the energy E_s of the
// solve (the fluids of the solve and the evolved Maxwell field, as their integrated diagnostics
// compute it) is that of the staggered state. The written frames hold the time-centred state, whose
// E_s is less by the energy of the oscillation the source step does not resolve: for a
// time-centred S, |M^+ - M^-|^2/(8 rho) of the fluids and eps0 |E^+ - E^-|^2/8 of the field
// between the states before and after it, (h^2/8) |f|^2 (that of the free oscillations that the
// step does not resolve, grown by (omega h/2)^2 in the staggered state, and of the balance of the
// forces of an equilibrium of S and T). Each entry holds E_s of the staggered state, its excess
// over E_s of the written state, and what has been added to it since t = 0 by the source steps (0
// for the fluid-Maxwell solve; the work of kinetic currents and of the applied current, exchanges
// with static species, the work of F in the solve but not that of its share), by the kicks of the
// offsets (the work of the kicks less that of the offsets at the time-centred flows: the change of
// the energy of the offsets when the step changes, and for relativistic species, whose kicks
// follow the isentrope, also between steps of one length), by the limiters after the source
// steps, by the stages of the transport steps with the share (-h int W, W the SSP-RK3 mean of the
// work of the shares of the stages at their velocities) and by the share in the solves (the work
// of its impulse at the time-centred flows of the solve, wshare of
// gkyl_dg_calc_fluid_em_coupling_step). The last two cancel but for the work of the share that the
// split does not match, their sum (see above). The
// source steps advance E with the Maxwell right-hand side of the field (the curl of B and the
// upwind flux, as an effective current), an exchange of E with B that the transport step completes
// by drifting B with E: the books leave out its work, -dt int Ebar . curl_em over the source
// interval dt, Ebar the time mean of E over the solve that the updater returns (the mean over its
// parts of a solve taken in parts; vm_fluid_em_coupling_curl_work_local). E_s of the staggered
// state minus the books is what the transport steps conserve (with that exchange). The books are
// written with the staggered state of each frame, from which a restart continues them.
//
// Output (vlasov_op_split_sync): the time-centred state at tcurr is the mean of the states before
// and after the source step of the output, the step over the last step h on both sides of tcurr
// with the share the last T took back (which it keeps), with the mean of the internal energies.
// An equilibrium of S and T is its own output for any sequence of steps (the states before and
// after are the equilibrium offset by -/+ (h/2)(F - P)). A half step S(h/2) from the staggered
// state misses it by (omega_p h)^2/8/(1 + (omega_p h)^2/16) in a pressure equilibrium held by E.
// The kinetic energy of the oscillation of the momenta between the two states,
// |M^+ - M^-|^2/(8 rho), is not in the internal energy of the output: the written total energy of
// an oscillation the step does not resolve is less than the conserved energy of the staggered
// state. If the source step of the output finds no solution at a node (on any rank), the output is
// the staggered state: app->stat.nfl_em_sync_fail counts these nodes, the app reports the time of
// the output on stderr and the fluid and field frames flag it (op_split_staggered in their
// metadata).
// The positivity limiter of the fluids and the field limiter (limit_em) are applied after the
// source step of an update, and after that of the synchronization for output, so that the fluids
// and the field that are written are limited as those that are evolved. The species record the
// limiter of the updates that complete, not that of a repeated source step, of the start or of the
// synchronization. Each frame is written with the staggered fluids and field (the files
// _restart_<frame>), from which a restart continues the run.
//
// Collision diagnostics (vm_coll_exchange, write_coll_diagnostics): the gains of the species are
// the exchanges of the solves of the source steps of the updates (over tau), with half those of the
// step of the output. The gains of a pair are opposite, and in a uniform state the change of the
// momentum of a species from the initial state to a written frame is the sum of its gains. Its
// energy is not that of an exchange: it differs from the sum of the gains by the kinetic energy of
// the offsets of the momentum that the split writes, as the written total energy differs from the
// conserved one (the books).

// Step the CFL condition allows from the present state, at most dt0: a forward Euler step into the
// stage arrays of the SSP-RK3 step, which overwrites them.
static double
op_split_trial_dt(gkyl_vlasov_app *app, double dt0)
{
  int num_species = app->num_species;
  struct gkyl_array *fin[num_species];
  struct gkyl_array *fout[num_species];
  const struct gkyl_array *fluidin[num_species];
  struct gkyl_array *fluidout[num_species];
  struct gkyl_update_status st = {.success = true};

  vlasov_species_gather_rk_state(app, VM_RK_F, VM_RK_F1, fin, fout, fluidin, fluidout);
  vlasov_forward_euler(
    app, 1, app->tcurr, dt0, fin, fluidin, app->field->em, fout, fluidout, app->field->em1, &st
  );
  // the force of the transport step, for the source step of the start of a run
  struct vm_fluid_em_coupling *fl_em = app->fl_em;
  struct gkyl_array *fluid_old[GKYL_MAX_SPECIES], *fluid_new[GKYL_MAX_SPECIES];
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    fluid_old[i] = fl_em->species[i]->fluid->fluid;
    fluid_new[i] = fl_em->species[i]->fluid->fluid1;
  }
  vm_fluid_em_coupling_set_transport_force(app, fl_em, st.dt_actual, fluid_old, fluid_new, false);
  // the trial step is not part of the evolution
  for (int i = 0; i < num_species; ++i) {
    vlasov_species_discard_step(app, &app->species[i]);
  }
  return st.dt_actual;
}

struct gkyl_update_status
vlasov_update_op_split(gkyl_vlasov_app *app, double dt0)
{
  vlasov_op_split_unsync(app);

  // the leapfrog of the kinetic currents resolves their plasma frequency
  double dt_src = vm_fluid_em_coupling_dt(app, app->fl_em);
  dt0 = fmin(dt0, dt_src);
  double dt_prev = app->op_split_dt_prev;
  bool is_start = !(dt_prev > 0.0);
  if (is_start) {
    // first update of a run: the step the CFL condition allows from the initial state, and the
    // force of the transport step the start takes
    dt0 = op_split_trial_dt(app, dt0);
  }

  // the staggered state at the start of the update and the share the last transport step took
  // back, for a transport step that takes less than planned
  struct vm_fluid_em_coupling *fl_em = app->fl_em;
  assert(fl_em->has_force);
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    gkyl_array_copy(fl_em->fluid_stag[i], fl_em->species[i]->fluid->fluid);
  }
  vm_fluid_em_coupling_save_field(app, fl_em);
  vm_fluid_em_coupling_save_share(app, fl_em);

  struct gkyl_update_status st;
  // E_s over the local range before the source step, after it and after the limiters, the work of
  // the curl of B in the solve, that of the kicks and that of the share in the solve (with the
  // energy books)
  double e_src[3] = {0.0}, w_curl = 0.0, w_rep = 0.0, w_share = 0.0;
  const double dt_first = dt0;
  while (true) {
    // Sources from the midpoint of the previous transport step (none at the start of a run) to the
    // planned midpoint of this one, with applied fields at the middle of the interval.
    double dt_old = is_start ? 0.0 : dt_prev;
    double tau = 0.5 * (dt_old + dt0);
    struct timespec wst = gkyl_wall_clock();
    if (fl_em->has_energy) {
      e_src[0] = vm_fluid_em_coupling_energy_local(app, fl_em);
    }
    const long num_failed_before = fl_em->num_solve_failed;
    vm_fluid_em_coupling_update(app, fl_em, app->tcurr + 0.25 * (dt0 - dt_old), dt_old, dt0, false);
    // A node of the source step that found no solution (a relativistic collision solve) keeps its
    // state, which would drop the source step there: the update is retaken from the saved state
    // with half the transport step, which shortens the source interval tau down to dt_old/2, and
    // fails where that no longer helps (dt0 below 1e-3 of the step before, or of the first try).
    double num_failed[2] = {(double)(fl_em->num_solve_failed - num_failed_before), 0.0};
    gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 1, num_failed, &num_failed[1]);
    if (num_failed[1] > 0.0) {
      app->stat.fl_em_tm += gkyl_time_diff_now_sec(wst);
      for (int i = 0; i < fl_em->num_fluid; ++i) {
        gkyl_array_copy(fl_em->species[i]->fluid->fluid, fl_em->fluid_stag[i]);
      }
      vm_fluid_em_coupling_restore_field(app, fl_em);
      // the share of the last transport step, which a transport step of a try may have overwritten
      vm_fluid_em_coupling_restore_share(app, fl_em);
      for (int i = 0; i < app->num_species; ++i) {
        vlasov_species_discard_step(app, &app->species[i]);
      }
      app->stat.nfl_em_solve_fail += 1;
      if (0.5 * dt0 < 1.0e-3 * fmax(dt_old, dt_first)) {
        gkyl_vlasov_app_cout(
          app, stderr,
          "vlasov_update_op_split: the source step found no solution at %.0f nodes for any step "
          "down to dt = %g.\n",
          num_failed[1], dt0
        );
        return (struct gkyl_update_status){.success = false, .dt_actual = 0.0, .dt_suggested = dt0};
      }
      dt0 *= 0.5;
      continue;
    }
    if (fl_em->has_energy) {
      e_src[1] = vm_fluid_em_coupling_energy_local(app, fl_em);
      w_curl = vm_fluid_em_coupling_curl_work_local(app, fl_em, tau);
      w_rep = vm_fluid_em_coupling_rep_local(app, fl_em);
      w_share = vm_fluid_em_coupling_wshare_local(app, fl_em);
    }
    vm_fluid_em_coupling_limit(app, fl_em);
    if (fl_em->has_energy) {
      e_src[2] = vm_fluid_em_coupling_energy_local(app, fl_em);
    }
    app->stat.fl_em_tm += gkyl_time_diff_now_sec(wst);

    vm_fluid_em_coupling_transport(app, fl_em, true);
    st = vlasov_update_ssp_rk3_attempt(app, dt0);
    vm_fluid_em_coupling_transport(app, fl_em, false);
    if (!(st.dt_actual < dt0)) {
      break;
    }
    // the transport step allows less than planned: repeat the source step for the smaller one
    for (int i = 0; i < fl_em->num_fluid; ++i) {
      gkyl_array_copy(fl_em->species[i]->fluid->fluid, fl_em->fluid_stag[i]);
    }
    vm_fluid_em_coupling_restore_field(app, fl_em);
    vm_fluid_em_coupling_restore_share(app, fl_em);
    // what the species recorded in the source step and in the stages goes with them
    for (int i = 0; i < app->num_species; ++i) {
      vlasov_species_discard_step(app, &app->species[i]);
    }
    app->stat.nfl_em_retake += 1;
    dt0 = st.dt_actual;
  }

  // The force of the transport step just taken, for the source step of the next update.
  struct gkyl_array *fluid_new[GKYL_MAX_SPECIES];
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    fluid_new[i] = fl_em->species[i]->fluid->fluid;
  }
  vm_fluid_em_coupling_set_transport_force(
    app, fl_em, st.dt_actual, fl_em->fluid_old, fluid_new, fl_em->has_share
  );

  // Record what the species exchanged with static species in the source step of the update.
  vm_coll_static_source_commit(app);

  // What the update added to E_s: the solve (without the work of the share in it, and without the
  // exchange of E with B through the curl of B, which the transport step completes), the kicks,
  // the limiters, what the stages of the transport step took with the share and what the solve
  // gave with it.
  if (fl_em->has_energy) {
    double de[VLASOV_OP_SPLIT_NUM_BOOKS] = {
      e_src[1] - e_src[0] - w_curl - w_rep - w_share, w_rep, e_src[2] - e_src[1],
      vm_fluid_em_coupling_share_work_local(app, fl_em, st.dt_actual), w_share
    };
    double de_global[VLASOV_OP_SPLIT_NUM_BOOKS] = {0.0};
    gkyl_comm_allreduce_host(
      app->comm, GKYL_DOUBLE, GKYL_SUM, VLASOV_OP_SPLIT_NUM_BOOKS, de, de_global
    );
    for (int k = 0; k < VLASOV_OP_SPLIT_NUM_BOOKS; ++k) {
      fl_em->energy_books[k] += de_global[k];
    }
  }

  st.dt_suggested = fmin(st.dt_suggested, dt_src);
  app->op_split_dt_prev = st.dt_actual;

  return st;
}

void
vlasov_op_split_sync(gkyl_vlasov_app *app)
{
  if (!app->has_fluid_em_coupling || app->op_split_synced || !(app->op_split_dt_prev > 0.0)) {
    return;
  }
  struct vm_fluid_em_coupling *fl_em = app->fl_em;
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    gkyl_array_copy(fl_em->fluid_stag[i], fl_em->species[i]->fluid->fluid);
  }
  vm_fluid_em_coupling_save_field(app, fl_em);
  // tcurr is the end of the last transport step: the mean of the states before and after the
  // source step of the output (over the last step h on both sides of tcurr, with the share the
  // last transport step took back, applied fields at tcurr), whose states before and after have
  // the time-centred state as their mean
  double h = app->op_split_dt_prev;
  struct timespec wst = gkyl_wall_clock();
  // E_s of the staggered and of the synchronized state over the local range
  double e_sync[2] = {0.0};
  if (fl_em->has_energy) {
    e_sync[0] = vm_fluid_em_coupling_energy_local(app, fl_em);
  }
  const long num_failed_before = fl_em->num_solve_failed;
  vm_fluid_em_coupling_update(app, fl_em, app->tcurr, h, h, true);
  // A node that finds no solution (a relativistic collision solve) keeps the partial state of the
  // parts of its solve: with such a node on any rank the output is the staggered state, with no
  // gains of the source step (counted).
  double num_failed[2] = {(double)(fl_em->num_solve_failed - num_failed_before), 0.0};
  gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 1, num_failed, &num_failed[1]);
  app->stat.nfl_em_sync_fail += fl_em->num_solve_failed - num_failed_before;
  app->op_split_sync_failed = num_failed[1] > 0.0;
  if (app->op_split_sync_failed) {
    // the frames of this output flag it (op_split_staggered in their metadata)
    gkyl_vlasov_app_cout(
      app, stderr,
      "vlasov: the source step of the output at t = %.16g found no solution at %.0f nodes: the "
      "fluids and the field of the output are the staggered state\n",
      app->tcurr, num_failed[1]
    );
    for (int i = 0; i < fl_em->num_fluid; ++i) {
      gkyl_array_copy(fl_em->species[i]->fluid->fluid, fl_em->fluid_stag[i]);
    }
    vm_fluid_em_coupling_restore_field(app, fl_em);
    vm_coll_exchange_scale_source(app, 0.0);
  } else {
    vm_fluid_em_coupling_limit(app, fl_em);
    vm_fluid_em_coupling_blend(app, fl_em, h, 0.5);
    // the gains of the species in the collisions of the source step: those of the mean
    vm_coll_exchange_scale_source(app, 0.5);
  }
  if (fl_em->has_energy) {
    e_sync[1] = vm_fluid_em_coupling_energy_local(app, fl_em);
    double e_global[2] = {0.0};
    gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 2, e_sync, e_global);
    fl_em->energy_stag = e_global[0];
    fl_em->energy_osc = e_global[0] - e_global[1];
  }
  app->stat.fl_em_tm += gkyl_time_diff_now_sec(wst);
  // the limiter of the synchronization is not part of the evolution: the species keep it out of
  // their records
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    vlasov_species_discard_step(app, fl_em->species[i]);
  }
  app->op_split_synced = true;
}

void
vlasov_op_split_unsync(gkyl_vlasov_app *app)
{
  if (!app->op_split_synced) {
    return;
  }
  struct vm_fluid_em_coupling *fl_em = app->fl_em;
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    gkyl_array_copy(fl_em->species[i]->fluid->fluid, fl_em->fluid_stag[i]);
  }
  vm_fluid_em_coupling_restore_field(app, fl_em);
  app->op_split_synced = false;
  app->op_split_sync_failed = false;
}

// File of the staggered fluid state of a species for a frame (the fluid files of a PKPM species
// are named <species>_fluid, its distributions take the name of the species).
static cstr
op_split_fluid_file(const gkyl_vlasov_app *app, const struct vlasov_species *sp, int frame)
{
  const char *fmt = sp->type == GKYL_SPECIES_PKPM ? "%s-%s_fluid_restart_%d.gkyl" :
                                                    "%s-%s_restart_%d.gkyl";
  return cstr_from_fmt(fmt, app->name, sp->name, frame);
}

// Files of the force of the last transport step on a species for a frame, which the next source
// step takes, and of the share of it the last source step gave that transport step to take back
// (with a share in the source step).
static cstr
op_split_force_file(const gkyl_vlasov_app *app, const struct vlasov_species *sp, int frame)
{
  return cstr_from_fmt("%s-%s_force_restart_%d.gkyl", app->name, sp->name, frame);
}

static cstr
op_split_share_file(const gkyl_vlasov_app *app, const struct vlasov_species *sp, int frame)
{
  return cstr_from_fmt("%s-%s_share_restart_%d.gkyl", app->name, sp->name, frame);
}

// Write an array of the staggered state as the stepper holds it, with the steps of the split.
static void
op_split_write_array(
  gkyl_vlasov_app *app, const struct gkyl_array *arr, struct gkyl_array *arr_host, double tm,
  int frame, const char *fname
)
{
  struct gkyl_msgpack_data *mt = vlasov_array_meta_new((struct vlasov_output_meta){
    .frame = frame,
    .stime = tm,
    .poly_order = app->poly_order,
    .basis_type = app->basis.id,
    .dt_prev = app->op_split_dt_prev,
    .dt_suggested = app->dt_suggested,
    .has_split_energy = app->fl_em->has_energy,
    .split_energy =
      {app->fl_em->energy_books[0], app->fl_em->energy_books[1], app->fl_em->energy_books[2],
       app->fl_em->energy_books[3], app->fl_em->energy_books[4]},
    .split_layout = VLASOV_OP_SPLIT_LAYOUT,
  });
  if (app->use_gpu) {
    // Copy data from device to host before writing it out.
    gkyl_array_copy(arr_host, arr);
    arr = arr_host;
  }
  gkyl_comm_array_write(app->comm, &app->grid, &app->local, mt, arr, fname);
  vlasov_array_meta_release(mt);
}

void
vlasov_op_split_write_field(gkyl_vlasov_app *app, double tm, int frame)
{
  // The Poisson field has no staggered state (its potentials follow the densities), and a run
  // without a field has none.
  if (!app->has_fluid_em_coupling || !app->fl_em->em_stag) {
    return;
  }
  // Before the first update nothing lags, and the field is the staggered one.
  const struct gkyl_array *em = app->op_split_synced ? app->fl_em->em_stag : app->field->em;
  cstr fileNm = cstr_from_fmt("%s-field_restart_%d.gkyl", app->name, frame);
  op_split_write_array(app, em, app->field->em_host, tm, frame, fileNm.str);
  cstr_drop(&fileNm);
}

void
vlasov_op_split_write_species(
  gkyl_vlasov_app *app, const struct vlasov_species *sp, double tm, int frame
)
{
  if (!app->has_fluid_em_coupling) {
    return;
  }
  struct vm_fluid_em_coupling *fl_em = app->fl_em;
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    if (fl_em->species[i] == sp) {
      struct vm_fluid_species *fs = sp->fluid;
      const struct gkyl_array *fluid = app->op_split_synced ? fl_em->fluid_stag[i] : fs->fluid;
      cstr fileNm = op_split_fluid_file(app, sp, frame);
      op_split_write_array(app, fluid, fs->fluid_host, tm, frame, fileNm.str);
      cstr_drop(&fileNm);
      if (fl_em->has_force) {
        cstr fileNm_force = op_split_force_file(app, sp, frame);
        op_split_write_array(app, fl_em->transport_force[i], 0, tm, frame, fileNm_force.str);
        cstr_drop(&fileNm_force);
      }
      if (fl_em->has_force && fl_em->has_share) {
        cstr fileNm_share = op_split_share_file(app, sp, frame);
        op_split_write_array(app, fl_em->coll_share[i], 0, tm, frame, fileNm_share.str);
        cstr_drop(&fileNm_share);
      }
    }
  }
}

// Read an array of the staggered state of a frame; the status carries the steps of the split.
static struct gkyl_app_restart_status
op_split_read_array(
  gkyl_vlasov_app *app, struct gkyl_array *arr, struct gkyl_array *arr_host, const char *fname
)
{
  struct gkyl_app_restart_status rstat = vlasov_header_from_file(app, fname);
  if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
    rstat.io_status = gkyl_comm_array_read(app->comm, &app->grid, &app->local, arr_host, fname);
    if (app->use_gpu) {
      gkyl_array_copy(arr, arr_host);
    }
  }
  return rstat;
}

struct gkyl_app_restart_status
vlasov_op_split_restart(gkyl_vlasov_app *app, int frame)
{
  struct gkyl_app_restart_status rstat = {.io_status = GKYL_ARRAY_RIO_SUCCESS};
  if (!app->has_fluid_em_coupling) {
    return rstat;
  }
  // The frames hold the synchronized state; the staggered fluids and field replace it, with the
  // steps of the split, so that the next update continues the run. The Poisson field has no
  // staggered state: the steps of the split come with the first fluid file.
  struct vm_fluid_em_coupling *fl_em = app->fl_em;
  bool has_field_state = fl_em->em_stag != 0;
  cstr fileNm_meta = has_field_state ? cstr_from_fmt("%s-field_restart_%d.gkyl", app->name, frame) :
                                       op_split_fluid_file(app, fl_em->species[0], frame);
  struct vlasov_output_meta meta = vlasov_meta_from_file(fileNm_meta.str);
  cstr_drop(&fileNm_meta);
  // The force and the share of a frame after the first update mean what the layout of its files
  // says: those of an earlier layout cannot continue the run (a frame of the initial state has
  // neither, and any layout restarts it).
  if (meta.dt_prev > 0.0 && meta.split_layout != VLASOV_OP_SPLIT_LAYOUT) {
    gkyl_vlasov_app_cout(
      app, stderr,
      "vlasov: frame %d holds restart files of layout %d of the staggered split; this version reads "
      "layout %d only (the acceleration form of the transport force, and the share its stages took "
      "back with its change over the step). Restart from frame 0, or from a frame written by this "
      "version.\n",
      frame, meta.split_layout, VLASOV_OP_SPLIT_LAYOUT
    );
    rstat.io_status = GKYL_ARRAY_RIO_BAD_VERSION;
    return rstat;
  }

  if (has_field_state) {
    cstr fileNm = cstr_from_fmt("%s-field_restart_%d.gkyl", app->name, frame);
    rstat = op_split_read_array(app, app->field->em, app->field->em_host, fileNm.str);
    cstr_drop(&fileNm);
    if (rstat.io_status == GKYL_ARRAY_RIO_SUCCESS) {
      vlasov_field_apply_bc(app, app->field->em);
    }
  }

  for (int i = 0; i < fl_em->num_fluid && rstat.io_status == GKYL_ARRAY_RIO_SUCCESS; ++i) {
    struct vm_fluid_species *fs = fl_em->species[i]->fluid;
    cstr fileNm_fluid = op_split_fluid_file(app, fl_em->species[i], frame);
    struct gkyl_app_restart_status rstat_fluid =
      op_split_read_array(app, fs->fluid, fs->fluid_host, fileNm_fluid.str);
    cstr_drop(&fileNm_fluid);
    if (rstat_fluid.io_status != GKYL_ARRAY_RIO_SUCCESS) {
      rstat = rstat_fluid;
    } else {
      vm_fluid_species_apply_bc(app, fs, fs->fluid);
    }
  }
  // The force of the last transport step and the share of it that step took back, for the next
  // source step. A frame written before the first update has neither: the update starts the run.
  fl_em->has_force = meta.dt_prev > 0.0;
  for (int i = 0;
       i < (fl_em->has_force ? fl_em->num_fluid : 0) && rstat.io_status == GKYL_ARRAY_RIO_SUCCESS;
       ++i) {
    cstr fileNm_force = op_split_force_file(app, fl_em->species[i], frame);
    struct gkyl_app_restart_status rstat_arr = op_split_read_array(
      app, fl_em->transport_force[i], fl_em->transport_force[i], fileNm_force.str
    );
    cstr_drop(&fileNm_force);
    if (rstat_arr.io_status == GKYL_ARRAY_RIO_SUCCESS && fl_em->has_share) {
      cstr fileNm_share = op_split_share_file(app, fl_em->species[i], frame);
      rstat_arr =
        op_split_read_array(app, fl_em->coll_share[i], fl_em->coll_share[i], fileNm_share.str);
      cstr_drop(&fileNm_share);
    }
    if (rstat_arr.io_status != GKYL_ARRAY_RIO_SUCCESS) {
      rstat = rstat_arr;
    }
  }
  if (rstat.io_status != GKYL_ARRAY_RIO_SUCCESS) {
    return rstat;
  }
  if (app->has_field && app->field->field_id == GKYL_FIELD_PHI) {
    // The forces of the kick and, with PKPM species, the E of the total field of the restarted
    // state (the potentials follow the densities, read with the species).
    vp_field_calc_kick(app, app->field);
  }

  // A frame written before the first update holds the initial state, which nothing lags (dt_prev
  // = 0): the next update starts the run, as the uninterrupted run did.
  app->op_split_synced = false;
  app->op_split_dt_prev = meta.dt_prev;
  app->op_split_sync_failed = false;
  // the energy books, which the diagnostics append to the file of the run
  for (int k = 0; k < VLASOV_OP_SPLIT_NUM_BOOKS; ++k) {
    fl_em->energy_books[k] = meta.split_energy[k];
  }
  fl_em->is_first_energy_write_call = false;

  return rstat;
}

void
vlasov_op_split_calc_energy(gkyl_vlasov_app *app, double tm)
{
  if (!app->has_fluid_em_coupling || !app->fl_em->has_energy) {
    return;
  }
  struct vm_fluid_em_coupling *fl_em = app->fl_em;
  vlasov_op_split_sync(app);
  double vals[2 + VLASOV_OP_SPLIT_NUM_BOOKS] = {0.0};
  if (app->op_split_synced) {
    vals[0] = fl_em->energy_stag;
    vals[1] = fl_em->energy_osc;
  } else {
    // no staggered state yet: nothing lags
    double e_local = vm_fluid_em_coupling_energy_local(app, fl_em);
    gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 1, &e_local, &vals[0]);
  }
  for (int k = 0; k < VLASOV_OP_SPLIT_NUM_BOOKS; ++k) {
    vals[2 + k] = fl_em->energy_books[k];
  }
  gkyl_dynvec_append(fl_em->energy_diag, tm, vals);
}

void
vlasov_op_split_write_energy(gkyl_vlasov_app *app)
{
  if (!app->has_fluid_em_coupling || !app->fl_em->has_energy) {
    return;
  }
  struct vm_fluid_em_coupling *fl_em = app->fl_em;
  cstr fileNm = cstr_from_fmt("%s-op_split_energy.gkyl", app->name);
  int rank;
  gkyl_comm_get_rank(app->comm, &rank);
  if (rank == 0) {
    if (fl_em->is_first_energy_write_call) {
      gkyl_dynvec_write(fl_em->energy_diag, fileNm.str);
    } else {
      gkyl_dynvec_awrite(fl_em->energy_diag, fileNm.str);
    }
  }
  fl_em->is_first_energy_write_call = false;
  gkyl_dynvec_clear(fl_em->energy_diag);
  cstr_drop(&fileNm);
}
