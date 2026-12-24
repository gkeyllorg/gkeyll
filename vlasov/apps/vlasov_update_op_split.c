#include <float.h>

#include <gkyl_vlasov_priv.h>

// Staggered operator split of the implicit fluid-Maxwell source step S and the SSP-RK3 transport
// step T. Each update is the Strang step S(h/2) T(h) S(h/2) of the step h it takes, with the two
// source half steps between consecutive transport steps taken as one step; between updates the
// fluids and E lag tcurr by half the last step. That step runs from the midpoint of the last
// transport step to the planned midpoint of the next, tau = (h' + h)/2 for the steps h' and h: it
// is S over h' centred at tcurr, the time-centred step from the staggered state (implicit midpoint:
// backward Euler over h'/2 to the time-centred state at tcurr, forward Euler over h'/2 from it),
// with its increment scaled by tau/h' (vm_fluid_em_coupling_blend), which makes the second part a
// forward Euler step over h/2. For h = h' it is S over h. For h != h' the time-centred state
// follows the step taken, not the staggered state: an equilibrium of S and T stays one, and a
// rotation (gyration, plasma oscillation) keeps the amplitude of the time-centred state (S over tau
// from the staggered state misses an equilibrium by (tau/4)(h' - h) A F, A the linear part of S and
// F the force of T, and keeps the amplitude of the staggered state, which differs from that of the
// time-centred state by sqrt(1 + (omega h/2)^2)). The total energy is conserved exactly by steps of
// the same size; a change of the step changes it by w (w - 1) times the kinetic and field energy of
// the change of S, w = tau/h'. A run starts when its initial conditions are applied
// (vlasov_op_split_start): a trial forward Euler step gives the step h of the first update, and the
// staggered state is the one whose step over [-h/2, h/2] has the initial state as its time-centred
// state (vm_fluid_em_coupling_start: X - (h/2) f(X) in the time-centred part of the step, and for
// the pressure tensor of a ten-moment species the inverse of the average of the pressure tensors
// before and after the step), so the first source step is a whole one; a half step from the initial
// state would leave it out of any equilibrium that E holds by the offset of the output below, an
// oscillation that the time-centred step does not damp. The initial state is kept as the
// synchronized state of t = 0 (frame 0 and the diagnostics of t = 0 hold it, and the restart files
// of frame 0 the staggered state, as for every later frame); the output map of a time-centred S
// without limiting gives it back to round-off. An update that finds no staggered state (an app
// whose initial conditions were applied species by species) starts the run itself. If the CFL bound
// of a stage of T is more than 1% below the planned step, the fluids and the field are restored,
// the source step is repeated over the smaller interval and T is attempted again. Applied fields
// and currents are evaluated at tcurr, the time of the time-centred state of the source step. The
// applied accelerations of the species are not part of S: they act in the stages of T, with the
// pressure gradients they may balance (in S such a force is unbalanced and drives the plasma
// oscillation, at an amplitude growing as (omega_p h)^2).
//
// Special relativistic Euler fluids: S is the same time-centred step with the velocity of a
// species Sbar/(D G), G the secant inertia along the isentrope of its state at the start of S
// (h W in the limit of a small step): for given G the Newtonian solve, and Newton's method for the
// G of the relativistic species at every node (gkyl_dg_calc_fluid_em_coupling). S keeps D and the
// entropy of such a fluid and exchanges energy with the field exactly; it has no step bound.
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
// friction damps for any step and its balance with the Lorentz force is a steady state of S). A
// run without a field whose species collide with static species takes the split for these
// sources alone; its staggered state holds no field.
//
// Collisions of Euler fluids with each other: S takes them too, and with them a share of the force
// of T, which T takes back, so that the friction balances the pressure gradient as it does the
// Lorentz force (gkyl_fluid_em_coupling_coll_node.h). The force is that of the last transport step:
// it is written with the staggered state (<app>-<species>_coll_force_restart_<frame>).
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
// for the fluid-Maxwell solve; the work of kinetic currents, exchanges with static species), by
// the changes of the step (the blend) and by the limiters after the source steps. E_s of the
// staggered state minus these is what the transport steps conserve. The books are written with
// the staggered state of each frame, from which a restart continues them.
//
// Output (vlasov_op_split_sync): the time-centred state at tcurr is the mean of the states before
// and after the source step the next update would take (over the last step, centred at tcurr),
// with the mean of the internal energies. The friction and E balance the forces of T at that mean
// (in a motion whose friction is stiff all of the force of T is in S, and the states before and
// after S are the same in a steady state; in the others S is time centred). A half step S(h/2)
// from the staggered state misses it by (omega_p h)^2/8/(1 + (omega_p h)^2/16) in a pressure
// equilibrium held by E. The kinetic energy of the oscillation of the momenta between the two
// states, |M^+ - M^-|^2/(8 rho), is not in the internal energy of the output: the written total
// energy of an oscillation the step does not resolve is less than the conserved energy of the
// staggered state.
// The positivity limiter of the fluids and the field limiter (limit_em) are applied after the
// source step of an update, and after that of the synchronization for output, so that the fluids
// and the field that are written are limited as those that are evolved. The species record the
// limiter of the updates that complete, not that of a repeated source step, of the start or of the
// synchronization. Each frame is written
// with the staggered fluids and field (the files _restart_<frame>), from which a restart
// continues the run.
//
// Collision diagnostics (vm_coll_exchange, write_coll_diagnostics): the gains of the species are
// the exchanges of the source steps of the updates, scaled as the steps (the blend), with half
// those of the step of the output, and the exchange the start takes from the initial state (the
// friction, the heat and the equilibration at the flows and temperatures at which they give the
// start's change of the momenta and of the internal energies, fluid_em_coupling_coll_node_start),
// which the first update adds (a restart from the frame of a start takes it again). The gains of a
// pair are opposite, and in a uniform state the change of the momentum of a species from the
// initial state to a written frame is the sum of its gains. Its energy is not that of an exchange:
// it differs from the sum of the gains by the kinetic energy of the offsets of the momentum that
// the split writes (|dM|^2/(2 rho) at the start, |dM|^2/(8 rho) at the output, w (w - 1)
// |dM|^2/(2 rho) at a change of the step), as the written total energy differs from the conserved
// one (the books).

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
  // the force of the transport step, for the first solve with collisions among the species
  struct vm_fluid_em_coupling *fl_em = app->fl_em;
  struct gkyl_array *fluid_old[GKYL_MAX_SPECIES], *fluid_new[GKYL_MAX_SPECIES];
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    fluid_old[i] = fl_em->species[i]->fluid->fluid;
    fluid_new[i] = fl_em->species[i]->fluid->fluid1;
  }
  vm_fluid_em_coupling_coll_set_force(app, fl_em, st.dt_actual, fluid_old, fluid_new, false);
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
  app->op_split_start_state = false;

  // the leapfrog of the kinetic currents resolves their plasma frequency
  double dt_src = vm_fluid_em_coupling_dt(app, app->fl_em);
  dt0 = fmin(dt0, dt_src);
  double dt_prev = app->op_split_dt_prev;
  bool is_start = !(dt_prev > 0.0);
  if (is_start) {
    // first update of a run: no previous update suggested a step
    dt0 = op_split_trial_dt(app, dt0);
  } else if (app->fl_em->has_coll && !app->fl_em->has_coll_force) {
    // a restart from a frame without the force of the transport step
    op_split_trial_dt(app, dt0);
  }

  // the staggered state at the start of the update, for a transport step that takes less than
  // planned
  struct vm_fluid_em_coupling *fl_em = app->fl_em;
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    gkyl_array_copy(fl_em->fluid_stag[i], fl_em->species[i]->fluid->fluid);
  }
  vm_fluid_em_coupling_save_field(app, fl_em);

  struct gkyl_update_status st;
  // E_s over the local range before the source step, after the solve, after the blend of a step
  // change and after the limiters (with the energy books)
  double e_src[4] = {0.0};
  while (true) {
    if (is_start) {
      // the initial state is the time-centred state of a source step over [-dt0/2, dt0/2]
      struct timespec wst = gkyl_wall_clock();
      vm_fluid_em_coupling_start(app, fl_em, app->tcurr, dt0);
      vm_fluid_em_coupling_limit(app, fl_em);
      app->stat.fl_em_tm += gkyl_time_diff_now_sec(wst);
      dt_prev = dt0;
    }
    // sources from the midpoint of the previous transport step to the planned midpoint of this one:
    // the time-centred step over the previous step, scaled to that interval
    double tau = 0.5 * (dt_prev + dt0);
    struct timespec wst = gkyl_wall_clock();
    if (fl_em->has_energy) {
      e_src[0] = vm_fluid_em_coupling_energy_local(app, fl_em);
    }
    vm_fluid_em_coupling_update(app, fl_em, app->tcurr, dt_prev);
    if (fl_em->has_energy) {
      e_src[1] = vm_fluid_em_coupling_energy_local(app, fl_em);
      e_src[2] = e_src[1];
    }
    if (dt0 != dt_prev) {
      vm_fluid_em_coupling_blend(app, fl_em, dt_prev, tau / dt_prev);
      vm_coll_exchange_scale_source(app, tau / dt_prev);
      if (fl_em->has_energy) {
        e_src[2] = vm_fluid_em_coupling_energy_local(app, fl_em);
      }
    }
    fl_em->coll_dt = tau;
    fl_em->share_dt = dt_prev;
    vm_fluid_em_coupling_limit(app, fl_em);
    if (fl_em->has_energy) {
      e_src[3] = vm_fluid_em_coupling_energy_local(app, fl_em);
    }
    app->stat.fl_em_tm += gkyl_time_diff_now_sec(wst);

    vm_fluid_em_coupling_coll_transport(app, fl_em, dt0, true);
    st = vlasov_update_ssp_rk3_attempt(app, dt0);
    vm_fluid_em_coupling_coll_transport(app, fl_em, dt0, false);
    if (!(st.dt_actual < dt0)) {
      break;
    }
    // the transport step allows less than planned: repeat the source step for the smaller one
    for (int i = 0; i < fl_em->num_fluid; ++i) {
      gkyl_array_copy(fl_em->species[i]->fluid->fluid, fl_em->fluid_stag[i]);
    }
    vm_fluid_em_coupling_restore_field(app, fl_em);
    // what the species recorded in the source step and in the stages goes with them
    for (int i = 0; i < app->num_species; ++i) {
      vlasov_species_discard_step(app, &app->species[i]);
    }
    app->stat.nfl_em_retake += 1;
    dt0 = st.dt_actual;
  }

  // The force of the transport step just taken, for the solve of the next one.
  struct gkyl_array *fluid_new[GKYL_MAX_SPECIES];
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    fluid_new[i] = fl_em->species[i]->fluid->fluid;
  }
  vm_fluid_em_coupling_coll_set_force(
    app, fl_em, st.dt_actual, fl_em->coll_fluid_old, fluid_new, true
  );

  // Record what the species exchanged with static species in the source step of the update.
  vm_coll_static_source_commit(app);

  // What the source step of the update added to E_s: the solve, the blend, the limiters.
  if (fl_em->has_energy) {
    double de[3] = {e_src[1] - e_src[0], e_src[2] - e_src[1], e_src[3] - e_src[2]};
    double de_global[3] = {0.0};
    gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 3, de, de_global);
    for (int k = 0; k < 3; ++k) {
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
  // source step over the last step centred at tcurr (applied fields at tcurr), the time-centred
  // state from which the next update takes its source step (it takes the share of the force of the
  // last transport step)
  double h = app->op_split_dt_prev;
  struct timespec wst = gkyl_wall_clock();
  // E_s of the staggered and of the synchronized state over the local range
  double e_sync[2] = {0.0};
  if (fl_em->has_energy) {
    e_sync[0] = vm_fluid_em_coupling_energy_local(app, fl_em);
  }
  // the weights of the shared force are those the last transport step took back (those of the
  // last source step of the updates), which the first half of this step has to meet
  vm_fluid_em_coupling_set_share_dt(app, fl_em, fl_em->share_dt > 0.0 ? fl_em->share_dt : h);
  vm_fluid_em_coupling_update(app, fl_em, app->tcurr, h);
  vm_fluid_em_coupling_set_share_dt(app, fl_em, 0.0);
  vm_fluid_em_coupling_limit(app, fl_em);
  vm_fluid_em_coupling_blend(app, fl_em, h, 0.5);
  // the gains of the species in the collisions of the source step: those of the mean
  vm_coll_exchange_scale_source(app, 0.5);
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

// File of the force of the last transport step on a species for a frame, with collisions in the
// source step: the next solve takes a share of it.
static cstr
op_split_force_file(const gkyl_vlasov_app *app, const struct vlasov_species *sp, int frame)
{
  return cstr_from_fmt("%s-%s_coll_force_restart_%d.gkyl", app->name, sp->name, frame);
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
    .dt_source = app->fl_em->coll_dt,
    .share_dt = app->fl_em->share_dt,
    .has_split_energy = app->fl_em->has_energy,
    .split_energy =
      {app->fl_em->energy_books[0], app->fl_em->energy_books[1], app->fl_em->energy_books[2]},
    .split_start = app->op_split_start_state,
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
      if (fl_em->has_coll_force) {
        cstr fileNm_force = op_split_force_file(app, sp, frame);
        op_split_write_array(app, fl_em->coll_force[i], 0, tm, frame, fileNm_force.str);
        cstr_drop(&fileNm_force);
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

// The gains of the collisions of the start of the run over dt from the present (initial) state,
// held for the first update (vm_coll_exchange_hold_start), which leaves the state as it is.
static void
op_split_start_gains(gkyl_vlasov_app *app, double dt)
{
  struct vm_fluid_em_coupling *fl_em = app->fl_em;
  struct gkyl_array *init_fluid[GKYL_MAX_SPECIES];
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    init_fluid[i] = gkyl_array_clone(fl_em->species[i]->fluid->fluid);
  }
  struct gkyl_array *init_em = app->has_field ? gkyl_array_clone(app->field->em) : 0;
  vm_fluid_em_coupling_start(app, fl_em, app->tcurr, dt);
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    gkyl_array_copy(fl_em->species[i]->fluid->fluid, init_fluid[i]);
    gkyl_array_release(init_fluid[i]);
  }
  if (init_em) {
    gkyl_array_copy(app->field->em, init_em);
    gkyl_array_release(init_em);
  }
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

  // A frame written before the first update (by the start of the run): its frame files hold the
  // initial state, which the app keeps as the synchronized state of the staggered one, as the start
  // left them.
  struct gkyl_array *sync_fluid[GKYL_MAX_SPECIES] = {0};
  struct gkyl_array *sync_em = 0;
  if (meta.split_start) {
    for (int i = 0; i < fl_em->num_fluid; ++i) {
      sync_fluid[i] = gkyl_array_clone(fl_em->species[i]->fluid->fluid);
    }
    sync_em = has_field_state ? gkyl_array_clone(app->field->em) : 0;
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
  // The force of the last transport step, for the next solve. A frame without it (one of a run
  // without collisions in the source step, or of a run started by its first update) leaves the
  // update to take it from a trial step.
  fl_em->has_coll_force = fl_em->has_coll && meta.dt_source > 0.0;
  fl_em->coll_dt = meta.dt_source;
  for (int i = 0; i < (fl_em->has_coll_force ? fl_em->num_fluid : 0) &&
                  rstat.io_status == GKYL_ARRAY_RIO_SUCCESS;
       ++i) {
    cstr fileNm_force = op_split_force_file(app, fl_em->species[i], frame);
    struct gkyl_app_restart_status rstat_force =
      op_split_read_array(app, fl_em->coll_force[i], fl_em->coll_force[i], fileNm_force.str);
    cstr_drop(&fileNm_force);
    if (rstat_force.io_status != GKYL_ARRAY_RIO_SUCCESS) {
      rstat = rstat_force;
    }
  }
  if (rstat.io_status != GKYL_ARRAY_RIO_SUCCESS) {
    for (int i = 0; i < fl_em->num_fluid; ++i) {
      gkyl_array_release(sync_fluid[i]);
    }
    gkyl_array_release(sync_em);
    return rstat;
  }
  if (app->has_field && app->field->field_id == GKYL_FIELD_PHI) {
    // The forces of the kick and, with PKPM species, the E of the total field of the restarted
    // state (the potentials follow the densities, read with the species).
    vp_field_calc_kick(app, app->field);
  }

  app->op_split_synced = false;
  app->op_split_start_state = meta.split_start;
  app->op_split_dt_prev = meta.dt_prev;
  // the weights of the shared force of the last solve, for the synchronization before the next
  // update, and the energy books, which the diagnostics append to the file of the run
  fl_em->share_dt = meta.share_dt;
  for (int k = 0; k < 3; ++k) {
    fl_em->energy_books[k] = meta.split_energy[k];
  }
  fl_em->is_first_energy_write_call = false;

  if (meta.split_start) {
    // E_s of the staggered and of the initial state over the local range
    double e_loc[2] = {0.0};
    if (fl_em->has_energy) {
      e_loc[0] = vm_fluid_em_coupling_energy_local(app, fl_em);
    }
    for (int i = 0; i < fl_em->num_fluid; ++i) {
      struct gkyl_array *fluid = fl_em->species[i]->fluid->fluid;
      gkyl_array_copy(fl_em->fluid_stag[i], fluid);
      gkyl_array_copy(fluid, sync_fluid[i]);
      gkyl_array_release(sync_fluid[i]);
    }
    if (sync_em) {
      vm_fluid_em_coupling_save_field(app, fl_em);
      gkyl_array_copy(app->field->em, sync_em);
      gkyl_array_release(sync_em);
    }
    if (fl_em->has_energy) {
      e_loc[1] = vm_fluid_em_coupling_energy_local(app, fl_em);
      double e_global[2] = {0.0};
      gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 2, e_loc, e_global);
      fl_em->energy_stag = e_global[0];
      fl_em->energy_osc = e_global[0] - e_global[1];
    }
    app->op_split_synced = true;
    // the exchange the start took from the initial state, which the first update adds to the gains
    // of the collision diagnostics: the start of the initial state again, on copies
    if (app->coll_exchange.has_diag) {
      op_split_start_gains(app, meta.dt_prev);
    }
  }

  return rstat;
}

void
vlasov_op_split_start(gkyl_vlasov_app *app)
{
  if (!app->has_fluid_em_coupling) {
    return;
  }
  struct vm_fluid_em_coupling *fl_em = app->fl_em;
  double dt0 = op_split_trial_dt(app, vm_fluid_em_coupling_dt(app, fl_em));
  if (!(dt0 < 0.5 * DBL_MAX)) {
    // nothing bounds the step of the initial state: the first update starts the run, for the step
    // it is asked to take
    return;
  }
  struct timespec wst = gkyl_wall_clock();
  // E_s of the staggered state and of the initial state over the local range
  double e_loc[2] = {0.0};
  if (fl_em->has_energy) {
    e_loc[1] = vm_fluid_em_coupling_energy_local(app, fl_em);
  }
  // The initial state is the time-centred state of the first step: the app keeps it as the
  // synchronized state of the staggered state the start makes (the inverse of the output map
  // only for a time-centred S without limiting), until the first update restores the staggered
  // one (vlasov_op_split_unsync). Frame 0 holds the initial state.
  struct gkyl_array *init_fluid[GKYL_MAX_SPECIES];
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    init_fluid[i] = gkyl_array_clone(fl_em->species[i]->fluid->fluid);
  }
  struct gkyl_array *init_em = fl_em->em_stag ? gkyl_array_clone(app->field->em) : 0;
  vm_fluid_em_coupling_start(app, fl_em, app->tcurr, dt0);
  vm_fluid_em_coupling_limit(app, fl_em);
  // the limiter of the start is not recorded: a restart from frame 0 reads the state it made
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    vlasov_species_discard_step(app, fl_em->species[i]);
  }
  if (fl_em->has_energy) {
    e_loc[0] = vm_fluid_em_coupling_energy_local(app, fl_em);
  }
  for (int i = 0; i < fl_em->num_fluid; ++i) {
    struct gkyl_array *fluid = fl_em->species[i]->fluid->fluid;
    gkyl_array_copy(fl_em->fluid_stag[i], fluid);
    gkyl_array_copy(fluid, init_fluid[i]);
    gkyl_array_release(init_fluid[i]);
  }
  if (init_em) {
    vm_fluid_em_coupling_save_field(app, fl_em);
    gkyl_array_copy(app->field->em, init_em);
    gkyl_array_release(init_em);
  }
  app->op_split_synced = true;
  if (fl_em->has_energy) {
    double e_global[2] = {0.0};
    gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 2, e_loc, e_global);
    fl_em->energy_stag = e_global[0];
    fl_em->energy_osc = e_global[0] - e_global[1];
  }
  app->stat.fl_em_tm += gkyl_time_diff_now_sec(wst);
  app->op_split_dt_prev = dt0;
  app->op_split_start_state = true;
  // The first update takes no larger step than that of the start (gkyl_vlasov_update), and a frame
  // before it holds the force of the trial step (a restart reads it back).
  app->dt_suggested = dt0;
  if (fl_em->has_coll_force) {
    fl_em->coll_dt = dt0;
  }
}

void
vlasov_op_split_calc_energy(gkyl_vlasov_app *app, double tm)
{
  if (!app->has_fluid_em_coupling || !app->fl_em->has_energy) {
    return;
  }
  struct vm_fluid_em_coupling *fl_em = app->fl_em;
  vlasov_op_split_sync(app);
  double vals[5] = {0.0};
  if (app->op_split_synced) {
    vals[0] = fl_em->energy_stag;
    vals[1] = fl_em->energy_osc;
  } else {
    // no staggered state yet: nothing lags
    double e_local = vm_fluid_em_coupling_energy_local(app, fl_em);
    gkyl_comm_allreduce_host(app->comm, GKYL_DOUBLE, GKYL_SUM, 1, &e_local, &vals[0]);
  }
  for (int k = 0; k < 3; ++k) {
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
