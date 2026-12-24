// Tests of the failure path of the source step of the staggered operator split
// (vlasov_update_op_split.c) with collisions among special relativistic species, the one solve of
// the source step that can find no solution at a node. The kernel of the source step of the
// updater is wrapped so that chosen calls report a failed node after poisoning the states of the
// cell with NaN, as a node that keeps the partial state of its solve would:
//   * a failure on the first try of an update: the update is retaken from the saved state with half
//     the step, and the run is bitwise the run that asked for the half step at that update;
//   * a failure on every try: the update fails (success false, dt_actual 0) and leaves the state of
//     the start of the update, tcurr, the force of the last transport step and the share it took,
//     bitwise, and the next update is bitwise that of a run without the failed one;
//   * a failure in the source step of the synchronization of the output: the synchronized state is
//     the staggered one, the failure is counted and flagged for the frames written from it
//     (op_split_sync_failed) until the next update, and the evolution after it is unchanged.
// And the rates of the Newtonian collisions in the source step (vm_fluid_em_coupling.c,
// vm_coll_exchange_source_centre): their iterations, and the order in the step of a relaxation
// whose Spitzer frequencies change with the frictional heating, second with the default
// iterations (the rates of the time-centred state) and first with the rates of the start state,
// for a pair of Euler fluids, an Euler fluid on a static one and a pair of PKPM species.
#include <math.h>
#include <string.h>

#include <acutest.h>
#include <gkyl_dg_calc_fluid_em_coupling_priv.h>
#include <gkyl_spitzer_coll_freq.h>
#include <gkyl_vlasov_priv.h>
#include <gkyl_wv_euler.h>
#include <gkyl_wv_sr_euler.h>

// What the wrapped kernel fails: none, the first try of the marked update, every call of an
// update, or the calls of the synchronization.
enum op_split_test_fail {
  OP_SPLIT_TEST_NONE,
  OP_SPLIT_TEST_FIRST,
  OP_SPLIT_TEST_ALL,
  OP_SPLIT_TEST_SYNC
};

static fluid_em_coupling_sr_coll_step_t op_split_test_step;
static enum op_split_test_fail op_split_test_mode;
static double op_split_test_dt_new; // dt_new of the first try of the marked update (0: unseen)
static long op_split_test_num_failed; // calls that reported a failure

// The source step kernel of the updater, with the failures of op_split_test_mode.
static int
op_split_test_wrapped_step(
  int num_species, const double mass[GKYL_MAX_SPECIES], const double qbym[GKYL_MAX_SPECIES],
  const bool has_energy[GKYL_MAX_SPECIES], const bool is_sr[GKYL_MAX_SPECIES],
  const struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES], double epsilon0, bool is_field_static,
  double dt_old, double dt_new, bool is_sync, const double *app_accel[GKYL_MAX_SPECIES],
  const double *ext_em, const double *app_current, const double *curl_current, const double *sigma,
  const double *jacob, const double *jacob_em, int num_pairs, const int (*pair)[2],
  const double *const *coef, const double *const *force, const double *const *share_old,
  double *const *proj, double *rep, double *wshare, double *em_mean,
  double *GKYL_RESTRICT fluid[GKYL_MAX_SPECIES], double *GKYL_RESTRICT em
)
{
  int num_failed = op_split_test_step(
    num_species, mass, qbym, has_energy, is_sr, sr_eos, epsilon0, is_field_static, dt_old, dt_new,
    is_sync, app_accel, ext_em, app_current, curl_current, sigma, jacob, jacob_em, num_pairs, pair,
    coef, force, share_old, proj, rep, wshare, em_mean, fluid, em
  );
  if (op_split_test_mode == OP_SPLIT_TEST_FIRST && !is_sync && op_split_test_dt_new == 0.0) {
    op_split_test_dt_new = dt_new;
  }
  bool fail =
    (op_split_test_mode == OP_SPLIT_TEST_FIRST && !is_sync && dt_new == op_split_test_dt_new) ||
    (op_split_test_mode == OP_SPLIT_TEST_ALL && !is_sync) ||
    (op_split_test_mode == OP_SPLIT_TEST_SYNC && is_sync);
  if (fail) {
    fluid[0][0] = NAN;
    em[0] = NAN;
    op_split_test_num_failed++;
    return num_failed + 1;
  }
  return num_failed;
}

// Initial state of the pair: the conserved states of the two species and the field.
struct op_split_test_init {
  double q[2][5], em[8];
};

static void
op_split_test_fluid_init(double t, const double *xn, double *fout, void *ctx)
{
  const double *q = ctx;
  memcpy(fout, q, 5 * sizeof(double));
  fout[1] *= 1.0 + 0.1 * sin(2.0 * M_PI * xn[0]);
}

static void
op_split_test_field_init(double t, const double *xn, double *fout, void *ctx)
{
  memcpy(fout, ctx, 8 * sizeof(double));
}

// A periodic 1x app of a colliding pair of Synge gases with a Maxwell field (the source step of
// the split takes their collisions), with the source step kernel wrapped, at t = 0.
static gkyl_vlasov_app *
op_split_test_app_new(struct gkyl_wv_eqn *eqn, struct op_split_test_init *init)
{
  double alpha = gkyl_calc_Morse_alpha_E_const(1., 1., 1., 1., -1., 1., 1., 1., 0., 1., 1.);
  struct gkyl_vm inp = {
    .name = "ctest_vlasov_update_op_split",
    .cdim = 1,
    .cells = {8},
    .lower = {0.0},
    .upper = {1.0},
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .poly_order = 1,
    .cfl_frac = 0.9,
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},
    .num_species = 2,
    .species =
      {
        {.name = "neg", .type = GKYL_SPECIES_FLUID, .mass = 1.0, .charge = -1.0},
        {.name = "pos", .type = GKYL_SPECIES_FLUID, .mass = 1.0, .charge = 1.0},
      },
    .field =
      {
        .epsilon0 = 1.0,
        .mu0 = 1.0,
        .upwind_tau = 0.25,
        .init = op_split_test_field_init,
        .ctx = init->em,
      },
  };
  for (int i = 0; i < 2; ++i) {
    inp.species[i].fluid = (struct gkyl_vlasov_fluid_species){
      .equation = eqn,
      .init = op_split_test_fluid_init,
      .ctx = init->q[i],
      .collisions =
        {
          .num_cross_collisions = 1,
          .nu_frac = 0.3 / (0.75 * sqrt(0.5 * M_PI) * alpha),
          .den_ref = 1.0,
          .temp_ref = 1.0,
          .eps0 = 1.0,
          .hbar = 1.0,
        },
    };
    snprintf(
      inp.species[i].fluid.collisions.collide_with[0],
      sizeof inp.species[i].fluid.collisions.collide_with[0], "%s", i ? "neg" : "pos"
    );
  }
  gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
  TEST_CHECK(app->has_fluid_em_coupling && app->coll_exchange.is_in_source);
  op_split_test_step = app->fl_em->slvr->fluid_em_coupling_sr_coll_step;
  app->fl_em->slvr->fluid_em_coupling_sr_coll_step = op_split_test_wrapped_step;
  gkyl_vlasov_app_apply_ic(app, 0.0);
  return app;
}

// The arrays of the state of an app: the field and the two fluid states.
static void
op_split_test_state(gkyl_vlasov_app *app, const struct gkyl_array *state[3])
{
  state[0] = app->field->em;
  state[1] = app->species[0].fluid->fluid;
  state[2] = app->species[1].fluid->fluid;
}

// The force of the last transport step on the two species and the share it took back.
static void
op_split_test_books(gkyl_vlasov_app *app, const struct gkyl_array *books[4])
{
  for (int i = 0; i < 2; ++i) {
    books[i] = app->fl_em->transport_force[i];
    books[2 + i] = app->fl_em->coll_share[i];
  }
}

// Largest difference of two sets of the arrays of a state, and whether any value is not a number.
static double
op_split_test_diff_n(
  int num, const struct gkyl_array *const s0[], const struct gkyl_array *const s1[], bool *has_nan
)
{
  double diff = 0.0;
  *has_nan = false;
  for (int k = 0; k < num; ++k) {
    const double *x0 = s0[k]->data, *x1 = s1[k]->data;
    for (size_t i = 0; i < s0[k]->size * s0[k]->ncomp; ++i) {
      *has_nan = *has_nan || isnan(x0[i]) || isnan(x1[i]);
      diff = fmax(diff, fabs(x0[i] - x1[i]));
    }
  }
  return diff;
}

static double
op_split_test_diff(const struct gkyl_array *s0[3], const struct gkyl_array *s1[3], bool *has_nan)
{
  return op_split_test_diff_n(3, s0, s1, has_nan);
}

static struct gkyl_wv_eqn *
op_split_test_setup(struct op_split_test_init *init)
{
  struct sr_euler_eos eos = sr_euler_eos_init(WV_SR_EULER_EOS_SYNGE, 0.0, 3);
  *init = (struct op_split_test_init){.em = {0.05, 0.0, 0.0, 0.0, 0.0, 0.3}};
  for (int i = 0; i < 2; ++i) {
    double u[3] = {i ? -0.3 : 0.3, 0.1, 0.0};
    sr_euler_cons_vars(&eos, 1.0, i ? 0.05 : 0.02, u, init->q[i]);
  }
  op_split_test_mode = OP_SPLIT_TEST_NONE;
  op_split_test_num_failed = 0;
  return gkyl_wv_sr_euler_inew(&(struct gkyl_wv_sr_euler_inp){
    .eos = WV_SR_EULER_EOS_SYNGE,
    .vdim = 3,
    .rp_type = WV_SR_EULER_RP_HLLC,
  });
}

// The step asked of every update, larger than the CFL step: each update takes the CFL step.
static const double op_split_test_dt_req = 10.0;

static void
test_op_split_retry(void)
{
  struct op_split_test_init init;
  struct gkyl_wv_eqn *eqn = op_split_test_setup(&init);
  gkyl_vlasov_app *app = op_split_test_app_new(eqn, &init);
  gkyl_vlasov_app *app_ref = op_split_test_app_new(eqn, &init);
  const int num_steps = 8, step_fail = 4;
  bool is_ok = true, is_dt_equal = true;
  double dt_fail = 0.0, dt_before = 0.0;
  long num_failed = 0;
  for (int n = 0; n < num_steps; ++n) {
    op_split_test_mode = n == step_fail ? OP_SPLIT_TEST_FIRST : OP_SPLIT_TEST_NONE;
    op_split_test_dt_new = 0.0;
    long before = op_split_test_num_failed;
    struct gkyl_update_status st = gkyl_vlasov_update(app, op_split_test_dt_req);
    op_split_test_mode = OP_SPLIT_TEST_NONE;
    if (n == step_fail) {
      num_failed = op_split_test_num_failed - before;
      dt_fail = st.dt_actual;
    } else if (n == step_fail - 1) {
      dt_before = st.dt_actual;
    }
    // the reference asks for the step the retry took
    struct gkyl_update_status st_ref =
      gkyl_vlasov_update(app_ref, n == step_fail ? st.dt_actual : op_split_test_dt_req);
    is_ok = is_ok && st.success && st_ref.success;
    is_dt_equal = is_dt_equal && st.dt_actual == st_ref.dt_actual;
  }
  const struct gkyl_array *state[3], *state_ref[3];
  op_split_test_state(app, state);
  op_split_test_state(app_ref, state_ref);
  bool has_nan;
  double diff = op_split_test_diff(state, state_ref, &has_nan);
  TEST_CHECK(is_ok && is_dt_equal);
  TEST_MSG("updates succeeded %d, steps equal to the reference %d", is_ok, is_dt_equal);
  TEST_CHECK(num_failed == 8 && app->stat.nfl_em_solve_fail == 1);
  TEST_MSG(
    "nodes failed on the first try %ld (of 8), updates retaken %ld", num_failed,
    app->stat.nfl_em_solve_fail
  );
  TEST_CHECK(fabs(dt_fail - 0.5 * dt_before) < 1.0e-12 * dt_before);
  TEST_MSG("step of the retaken update %.10g, step before %.10g", dt_fail, dt_before);
  TEST_CHECK(diff == 0.0 && !has_nan);
  TEST_MSG("retaken run against the run of the half step %.3e (NaN %d)", diff, has_nan);
  gkyl_vlasov_app_release(app);
  gkyl_vlasov_app_release(app_ref);
  gkyl_wv_eqn_release(eqn);
}

static void
test_op_split_failure(void)
{
  struct op_split_test_init init;
  struct gkyl_wv_eqn *eqn = op_split_test_setup(&init);
  gkyl_vlasov_app *app = op_split_test_app_new(eqn, &init);
  gkyl_vlasov_app *app_ref = op_split_test_app_new(eqn, &init);
  for (int n = 0; n < 3; ++n) {
    gkyl_vlasov_update(app, op_split_test_dt_req);
    gkyl_vlasov_update(app_ref, op_split_test_dt_req);
  }
  // the state, the force and the share before the failed update
  const struct gkyl_array *state[7], *saved[7];
  struct gkyl_array *copy[7];
  op_split_test_state(app, state);
  op_split_test_books(app, &state[3]);
  for (int k = 0; k < 7; ++k) {
    copy[k] = gkyl_array_new(GKYL_DOUBLE, state[k]->ncomp, state[k]->size);
    gkyl_array_copy(copy[k], state[k]);
    saved[k] = copy[k];
  }
  double tcurr = app->tcurr;
  op_split_test_mode = OP_SPLIT_TEST_ALL;
  struct gkyl_update_status st = gkyl_vlasov_update(app, op_split_test_dt_req);
  op_split_test_mode = OP_SPLIT_TEST_NONE;
  bool has_nan, has_nan_books;
  double diff = op_split_test_diff(state, saved, &has_nan);
  double diff_books = op_split_test_diff_n(4, &state[3], &saved[3], &has_nan_books);
  TEST_CHECK(!st.success && st.dt_actual == 0.0);
  TEST_MSG("failure on every try: success %d, dt_actual %g", st.success, st.dt_actual);
  // the step halves from the CFL step until it is below 1e-3 of it: 10 tries
  TEST_CHECK(app->stat.nfl_em_solve_fail == 10);
  TEST_MSG("tries counted %ld", app->stat.nfl_em_solve_fail);
  TEST_CHECK(diff == 0.0 && !has_nan && app->tcurr == tcurr);
  TEST_MSG("state changed by %.3e (NaN %d), tcurr kept %d", diff, has_nan, app->tcurr == tcurr);
  TEST_CHECK(diff_books == 0.0 && !has_nan_books);
  TEST_MSG("force and share changed by %.3e (NaN %d)", diff_books, has_nan_books);
  // the next update is that of the run without the failed one
  struct gkyl_update_status st_next = gkyl_vlasov_update(app, op_split_test_dt_req);
  struct gkyl_update_status st_ref = gkyl_vlasov_update(app_ref, op_split_test_dt_req);
  const struct gkyl_array *state_ref[7];
  op_split_test_state(app_ref, state_ref);
  op_split_test_books(app_ref, &state_ref[3]);
  double diff_next = op_split_test_diff_n(7, state, state_ref, &has_nan);
  TEST_CHECK(st_next.success && st_next.dt_actual == st_ref.dt_actual);
  TEST_MSG(
    "next update: success %d, step %.10g against %.10g", st_next.success, st_next.dt_actual,
    st_ref.dt_actual
  );
  TEST_CHECK(diff_next == 0.0 && !has_nan);
  TEST_MSG("next update against the run without the failed one %.3e (NaN %d)", diff_next, has_nan);
  for (int k = 0; k < 7; ++k) {
    gkyl_array_release(copy[k]);
  }
  gkyl_vlasov_app_release(app);
  gkyl_vlasov_app_release(app_ref);
  gkyl_wv_eqn_release(eqn);
}

static void
test_op_split_sync_failure(void)
{
  struct op_split_test_init init;
  struct gkyl_wv_eqn *eqn = op_split_test_setup(&init);
  gkyl_vlasov_app *app = op_split_test_app_new(eqn, &init);
  gkyl_vlasov_app *app_ref = op_split_test_app_new(eqn, &init);
  for (int n = 0; n < 3; ++n) {
    gkyl_vlasov_update(app, op_split_test_dt_req);
    gkyl_vlasov_update(app_ref, op_split_test_dt_req);
  }
  // the synchronized state of a synchronization with a failed node is the staggered state
  const struct gkyl_array *state[3],
    *stag[3] = {app->fl_em->em_stag, app->fl_em->fluid_stag[0], app->fl_em->fluid_stag[1]};
  op_split_test_state(app, state);
  op_split_test_mode = OP_SPLIT_TEST_SYNC;
  vlasov_op_split_sync(app);
  op_split_test_mode = OP_SPLIT_TEST_NONE;
  bool has_nan;
  double diff_sync = op_split_test_diff(state, stag, &has_nan);
  TEST_CHECK(app->op_split_synced && diff_sync == 0.0 && !has_nan);
  TEST_MSG("synchronized state against the staggered one %.3e (NaN %d)", diff_sync, has_nan);
  TEST_CHECK(app->stat.nfl_em_sync_fail == 8);
  TEST_MSG("nodes of the synchronization that failed %ld (of 8)", app->stat.nfl_em_sync_fail);
  // the frames written from it say that they hold the staggered state (op_split_staggered)
  TEST_CHECK(app->op_split_sync_failed);
  // and without a failure it is not (the source step of the output changes the state)
  vlasov_op_split_sync(app_ref);
  const struct gkyl_array *state_ref[3],
    *stag_ref[3] = {
      app_ref->fl_em->em_stag, app_ref->fl_em->fluid_stag[0], app_ref->fl_em->fluid_stag[1]
    };
  op_split_test_state(app_ref, state_ref);
  double diff_ref = op_split_test_diff(state_ref, stag_ref, &has_nan);
  TEST_CHECK(diff_ref > 0.0 && !has_nan);
  TEST_MSG("synchronization without a failure changed the state by %.3e", diff_ref);
  TEST_CHECK(!app_ref->op_split_sync_failed);
  // the evolution after the synchronization does not depend on it
  for (int n = 0; n < 3; ++n) {
    gkyl_vlasov_update(app, op_split_test_dt_req);
    gkyl_vlasov_update(app_ref, op_split_test_dt_req);
  }
  op_split_test_state(app, state);
  op_split_test_state(app_ref, state_ref);
  double diff = op_split_test_diff(state, state_ref, &has_nan);
  TEST_CHECK(diff == 0.0 && !has_nan);
  TEST_MSG("evolution after the synchronization against the reference %.3e", diff);
  // the next update leaves the synchronized state, and with it the flag
  TEST_CHECK(!app->op_split_sync_failed);
  gkyl_vlasov_app_release(app);
  gkyl_vlasov_app_release(app_ref);
  gkyl_wv_eqn_release(eqn);
}

// The apps of the tests of the rates of the collisions in the source step, each homogeneous in a
// periodic 1x domain of 2 cells: a pair of Euler fluids, an Euler fluid on a static Euler fluid, and
// a pair of PKPM species (implicit BGK operators), with a static field B_x along the drifts.
enum op_split_rates_kind { OP_SPLIT_RATES_PAIR, OP_SPLIT_RATES_STATIC, OP_SPLIT_RATES_PKPM };

// A species of the tests: mass, temperature and drift (unit densities).
struct op_split_rates_species {
  double mass, temp, drift;
};

// Temperature, drift and rate factor of the pair of Euler fluids: the frequency of each with the
// other is nu = rate (T0/T)^(3/2) at their common temperature T.
static const double op_split_rates_temp = 0.2, op_split_rates_drift = 0.6,
                    op_split_rates_rate = 0.5;

static void
op_split_rates_fluid_init(double t, const double *xn, double *fout, void *ctx)
{
  const struct op_split_rates_species *sp = ctx;
  fout[0] = sp->mass;
  fout[1] = sp->mass * sp->drift;
  fout[2] = 0.0;
  fout[3] = 0.0;
  fout[4] = 0.5 * sp->mass * sp->drift * sp->drift + 1.5 * sp->temp;
}

static void
op_split_rates_dist_init(double t, const double *xn, double *fout, void *ctx)
{
  double w = xn[1];
  for (int c = 0; c < 8; ++c) {
    fout[c] = 0.0;
  }
  fout[0] = exp(-0.5 * w * w) / sqrt(2.0 * M_PI);
  fout[1] = fout[0];
}

static void
op_split_rates_field_init(double t, const double *xn, double *fout, void *ctx)
{
  for (int c = 0; c < 8; ++c) {
    fout[c] = 0.0;
  }
  fout[3] = 1.0;
}

static void
op_split_rates_profile(double t, const double *xn, double *fout, void *ctx)
{
  fout[0] = op_split_rates_rate;
}

// The app of a test, at t = 0: iters is coll_exchange_iters, and has_profile replaces the Spitzer
// frequencies of the pair of Euler fluids by the constant profile of op_split_rates_rate.
static gkyl_vlasov_app *
op_split_rates_app_new(
  enum op_split_rates_kind kind, int iters, bool has_profile, struct op_split_rates_species sp[2]
)
{
  struct gkyl_wv_eqn *eqn = gkyl_wv_euler_inew(&(struct gkyl_wv_euler_inp){
    .gas_gamma = 5.0 / 3.0,
    .rp_type = WV_EULER_RP_HLLC,
  });
  struct gkyl_vm inp = {
    .name = "ctest_vlasov_update_op_split_rates",
    .cdim = 1,
    .vdim = kind == OP_SPLIT_RATES_PKPM ? 1 : 0,
    .cells = {2},
    .lower = {0.0},
    .upper = {2.5},
    .basis_type = GKYL_BASIS_MODAL_SERENDIPITY,
    .poly_order = 1,
    .cfl_frac = 1.0,
    .geometry = {.topology = {{.lower = GKYL_TOPOLOGY_PERIODIC, .upper = GKYL_TOPOLOGY_PERIODIC}}},
    .num_species = 2,
    .coll_exchange_iters = iters,
    .field = {.epsilon0 = 1.0, .mu0 = 1.0, .init = op_split_rates_field_init, .is_static = true},
  };
  double alpha = gkyl_calc_Morse_alpha_E_const(1., 1., 1., 1., -1., 1., 1., 1., 0., 1., 1.);
  for (int i = 0; i < 2; ++i) {
    struct gkyl_vlasov_species *s = &inp.species[i];
    snprintf(s->name, sizeof s->name, "sp%d", i);
    s->mass = sp[i].mass;
    s->charge = i ? 1.0 : -1.0;
    s->fluid = (struct gkyl_vlasov_fluid_species){.init = op_split_rates_fluid_init, .ctx = &sp[i]};
    struct gkyl_vlasov_collisions coll = {
      .num_cross_collisions = 1,
      .den_ref = 1.0,
      .temp_ref = 1.0,
      .eps0 = 1.0,
      .hbar = 1.0,
      .nu_frac = op_split_rates_rate * pow(2.0 * op_split_rates_temp, 1.5) / alpha,
    };
    snprintf(coll.collide_with[0], sizeof coll.collide_with[0], "sp%d", 1 - i);
    if (has_profile) {
      coll.cross_nu[0] = op_split_rates_profile;
    }
    if (kind == OP_SPLIT_RATES_PKPM) {
      s->type = GKYL_SPECIES_PKPM;
      coll.collision_id = GKYL_BGK_COLLISIONS;
      coll.is_implicit = true;
      s->kinetic = (struct gkyl_vlasov_kinetic_species){
        .lower = {-8.0},
        .upper = {8.0},
        .cells = {16},
        .num_init = 1,
        .projection[0] = {.proj_id = GKYL_PROJ_FUNC, .func = op_split_rates_dist_init},
        .collisions = coll,
      };
    } else {
      s->type = GKYL_SPECIES_FLUID;
      s->fluid.equation = eqn;
      s->fluid.is_static = kind == OP_SPLIT_RATES_STATIC && i == 1;
      s->fluid.collisions = coll;
    }
  }
  gkyl_vlasov_app *app = gkyl_vlasov_app_new(&inp);
  gkyl_wv_eqn_release(eqn);
  gkyl_vlasov_app_apply_ic(app, 0.0);
  return app;
}

// Drift and temperature of the first species at t = 1 after num_steps equal steps, synchronized.
static void
op_split_rates_run(
  enum op_split_rates_kind kind, int iters, int num_steps, struct op_split_rates_species sp[2],
  double *drift, double *temp
)
{
  gkyl_vlasov_app *app = op_split_rates_app_new(kind, iters, false, sp);
  bool is_ok = true;
  for (int n = 0; n < num_steps; ++n) {
    struct gkyl_update_status st = gkyl_vlasov_update(app, 1.0 / num_steps);
    is_ok = is_ok && st.success && fabs(st.dt_actual * num_steps - 1.0) < 1e-12;
  }
  TEST_CHECK(is_ok);
  TEST_MSG("kind %d with %d steps: a step failed or was cut", kind, num_steps);
  vlasov_op_split_sync(app);
  int idx[1] = {1};
  const double *q =
    gkyl_array_cfetch(app->species[0].fluid->fluid, gkyl_range_idx(&app->local, idx));
  *drift = q[2] / q[0];
  *temp = (q[8] / q[0] - 0.5 * (*drift) * (*drift)) * sp[0].mass / 1.5;
  gkyl_vlasov_app_release(app);
}

// The relative drift of the pair of Euler fluids at t = 1 (RK4 with 2^14 steps): du/dt = -2 nu u
// with nu = rate (T0/T)^(3/2) and T = T0 + (u0^2 - u^2)/3.
static double
op_split_rates_pair_reference(void)
{
  double vel = op_split_rates_drift, dt = 1.0 / 16384.0;
  double vel_k[4];
  for (int n = 0; n < 16384; ++n) {
    for (int k = 0; k < 4; ++k) {
      double vel_stage = k == 0 ? vel : vel + (k == 3 ? 1.0 : 0.5) * dt * vel_k[k - 1];
      double temp = op_split_rates_temp +
                    (op_split_rates_drift * op_split_rates_drift - vel_stage * vel_stage) / 3.0;
      vel_k[k] = -2.0 * op_split_rates_rate * pow(op_split_rates_temp / temp, 1.5) * vel_stage;
    }
    vel += dt / 6.0 * (vel_k[0] + 2.0 * vel_k[1] + 2.0 * vel_k[2] + vel_k[3]);
  }
  return vel;
}

// The number of iterations of the collisions in the source step: 2 by default where a frequency
// depends on the temperatures (Spitzer, in the exchange, with a static species and for PKPM
// species), 1 where every frequency is a profile, and that of the input if it gives one.
static void
test_op_split_rates_iters(void)
{
  struct op_split_rates_species sp[2] = {
    {1.0, op_split_rates_temp, op_split_rates_drift},
    {1.0, op_split_rates_temp, -op_split_rates_drift}
  };
  const struct {
    enum op_split_rates_kind kind;
    int iters;
    bool has_profile;
    int num_iters;
  } cases[] = {{OP_SPLIT_RATES_PAIR, 0, false, 2},   {OP_SPLIT_RATES_PAIR, 0, true, 1},
               {OP_SPLIT_RATES_PAIR, 3, true, 3},    {OP_SPLIT_RATES_PAIR, 1, false, 1},
               {OP_SPLIT_RATES_STATIC, 0, false, 2}, {OP_SPLIT_RATES_STATIC, 0, true, 1},
               {OP_SPLIT_RATES_PKPM, 0, false, 2},   {OP_SPLIT_RATES_PKPM, 0, true, 1}};
  for (size_t c = 0; c < sizeof cases / sizeof cases[0]; ++c) {
    gkyl_vlasov_app *app =
      op_split_rates_app_new(cases[c].kind, cases[c].iters, cases[c].has_profile, sp);
    TEST_CHECK(app->coll_exchange.is_in_source || cases[c].kind == OP_SPLIT_RATES_STATIC);
    TEST_CHECK(app->fl_em->num_iters == cases[c].num_iters);
    TEST_MSG(
      "kind %d, iters %d, profile %d: %d iterations, expected %d", cases[c].kind, cases[c].iters,
      cases[c].has_profile, app->fl_em->num_iters, cases[c].num_iters
    );
    gkyl_vlasov_app_release(app);
  }
}

// The order in the step of the relaxation with Spitzer frequencies, which change with the
// frictional heating: the pair of Euler fluids against the reference (second order with the
// default, first with the rates of the start state, iters = 1), and the Euler fluid on a static
// one and the pair of PKPM species by the differences of the runs with 20, 40, 80 and 160 steps.
static void
test_op_split_rates_order(void)
{
  struct op_split_rates_species sp_pair[2] = {
    {1.0, op_split_rates_temp, op_split_rates_drift},
    {1.0, op_split_rates_temp, -op_split_rates_drift}
  };
  double ref = op_split_rates_pair_reference();
  for (int iters = 0; iters < 2; ++iters) {
    double err[3];
    for (int r = 0; r < 3; ++r) {
      double drift, temp;
      op_split_rates_run(OP_SPLIT_RATES_PAIR, iters, 20 << r, sp_pair, &drift, &temp);
      err[r] = drift - ref;
      double temp_ref =
        op_split_rates_temp + (op_split_rates_drift * op_split_rates_drift - ref * ref) / 3.0;
      TEST_MSG(
        "pair iters %d, %d steps: drift error %.3e, temperature error %.3e", iters, 20 << r, err[r],
        temp - temp_ref
      );
    }
    double order = log2(fabs(err[1] / err[2]));
    TEST_CHECK(iters == 0 ? fabs(order - 2.0) < 0.1 : fabs(order - 1.0) < 0.1);
    TEST_MSG(
      "pair iters %d: order %.4f (errors %.3e %.3e %.3e)", iters, order, err[0], err[1], err[2]
    );
  }

  struct op_split_rates_species sp_static[2] = {
    {1.0, op_split_rates_temp, op_split_rates_drift}, {4.0, op_split_rates_temp, 0.0}
  };
  struct op_split_rates_species sp_pkpm[2] = {
    {1.0, op_split_rates_temp, op_split_rates_drift},
    {4.0, op_split_rates_temp, -0.25 * op_split_rates_drift}
  };
  const enum op_split_rates_kind kinds[2] = {OP_SPLIT_RATES_STATIC, OP_SPLIT_RATES_PKPM};
  struct op_split_rates_species *sps[2] = {sp_static, sp_pkpm};
  for (int k = 0; k < 2; ++k) {
    double drift[4], temp[4];
    for (int r = 0; r < 4; ++r) {
      op_split_rates_run(kinds[k], 0, 20 << r, sps[k], &drift[r], &temp[r]);
    }
    double order_drift = log2(fabs((drift[1] - drift[2]) / (drift[2] - drift[3])));
    double order_temp = log2(fabs((temp[1] - temp[2]) / (temp[2] - temp[3])));
    TEST_CHECK(fabs(order_drift - 2.0) < 0.1 && fabs(order_temp - 2.0) < 0.1);
    TEST_MSG(
      "kind %d: orders %.4f (drift) and %.4f (temperature), drift %.12f relaxed from %.2f",
      kinds[k], order_drift, order_temp, drift[3], sps[k][0].drift
    );
  }
}

TEST_LIST = {
  {"op_split_retry", test_op_split_retry},
  {"op_split_failure", test_op_split_failure},
  {"op_split_sync_failure", test_op_split_sync_failure},
  {"op_split_rates_iters", test_op_split_rates_iters},
  {"op_split_rates_order", test_op_split_rates_order},
  {NULL, NULL}
};
