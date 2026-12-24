#include <assert.h>

#include <gkyl_alloc.h>
#include <gkyl_alloc_flags_priv.h>
#include <gkyl_array_ops.h>
#include <gkyl_array_ops_priv.h>
#include <gkyl_dg_calc_fluid_em_coupling.h>
#include <gkyl_dg_calc_fluid_em_coupling_priv.h>
#include <gkyl_fluid_coll_cross.h>
#include <gkyl_util.h>

_Static_assert(
  GKYL_DG_CALC_FLUID_EM_COUPLING_NUM_SHARE == FLUID_EM_COUPLING_COLL_NUM_SPLIT,
  "the share of the transport step holds the values of the node solve"
);

void
dg_calc_fluid_em_coupling_setup(
  struct gkyl_dg_calc_fluid_em_coupling *up, const struct gkyl_dg_calc_fluid_em_coupling_inp *inp
)
{
  up->conf_range = *inp->conf_range;

  // Boolean for whether or not self-consistent EM fields are static
  up->is_field_static = inp->is_field_static;

  // Needed constants for the source solve
  assert(inp->num_species > 0 && inp->num_species <= GKYL_MAX_SPECIES);
  up->num_species = inp->num_species;
  up->epsilon0 = inp->epsilon0;
  for (int n = 0; n < inp->num_species; ++n) {
    up->qbym[n] = inp->qbym[n];
    up->has_energy[n] = inp->has_energy ? inp->has_energy[n] : true;
    up->app_accel[n] = gkyl_array_acquire(inp->app_accel[n]);
  }
  // Special relativistic species: their equation of state, which gives the isentrope of the solve.
  // The device updater takes instead the copy whose tables are in device memory
  // (gkyl_dg_calc_fluid_em_coupling_cu_dev_inew).
  up->num_sr = 0;
  for (int n = 0; n < inp->num_species; ++n) {
    up->is_sr[n] = inp->sr_eqn && inp->sr_eqn[n];
    up->sr_eos[n] = (struct sr_euler_eos){0};
    if (up->is_sr[n]) {
      assert(inp->sr_eqn[n]->type == GKYL_EQN_SR_EULER && up->has_energy[n]);
      up->sr_eos[n] = container_of(inp->sr_eqn[n], struct wv_sr_euler, eqn)->eos;
      up->num_sr += 1;
    }
  }
  up->ext_em = gkyl_array_acquire(inp->ext_em);
  up->app_current = gkyl_array_acquire(inp->app_current);
  up->curl_current = gkyl_array_acquire(inp->curl_current);
  up->sigma = inp->sigma ? gkyl_array_acquire(inp->sigma) : 0;
  up->jacob = inp->jacob ? gkyl_array_acquire(inp->jacob) : 0;
  up->jacob_em = inp->jacob_em ? gkyl_array_acquire(inp->jacob_em) : 0;
  // Collisions with static species: Newtonian species only (the solve of a relativistic species
  // has no friction with them).
  up->has_fric = inp->fric != 0;
  assert(!(up->has_fric && up->num_sr > 0));
  for (int n = 0; n < inp->num_species; ++n) {
    up->fric[n] = up->has_fric && inp->fric[n] ? gkyl_array_acquire(inp->fric[n]) : 0;
    up->fric_avg[n] = inp->fric_avg && inp->fric_avg[n] ? gkyl_array_acquire(inp->fric_avg[n]) : 0;
  }
  // Collisions among the species: Newtonian species with an energy, or, with relativistic species,
  // at most GKYL_FLUID_COLL_CROSS_NEWTON_MAX_SPECIES species whose pairs are relativistic
  // (Coulomb collisions) and none with static partners.
  up->has_coll = inp->mass != 0;
  assert(
    !(up->has_coll && up->num_sr > 0 && inp->num_species > GKYL_FLUID_COLL_CROSS_NEWTON_MAX_SPECIES)
  );
  up->num_pairs = up->has_coll ? inp->num_pairs : 0;
  for (int p = 0; p < up->num_pairs; ++p) {
    up->pair[p][0] = inp->pair[p][0];
    up->pair[p][1] = inp->pair[p][1];
    up->coef[p] = gkyl_array_acquire(inp->coef[p]);
    assert(up->num_sr == 0 || (up->is_sr[up->pair[p][0]] && up->is_sr[up->pair[p][1]]));
  }
  for (int n = 0; n < (up->has_coll ? inp->num_species : 0); ++n) {
    // a Newtonian species without an energy (isothermal Euler, ten-moment) is a spectator of the
    // solve: no pair and no static partner
    bool collides = up->fric[n] != 0;
    for (int p = 0; p < up->num_pairs; ++p) {
      collides = collides || up->pair[p][0] == n || up->pair[p][1] == n;
    }
    assert(up->num_sr > 0 || up->has_energy[n] || !collides);
    (void)collides;
    assert(up->num_sr == 0 || !up->fric[n]);
    up->mass[n] = inp->mass[n];
  }
  for (int n = 0; n < inp->num_species; ++n) {
    up->cv[n] = inp->cv ? inp->cv[n] : 1.5;
    assert(up->cv[n] > 0.0);
  }
  // the share of the force of the transport step: of the collisions among the species (which need
  // it) or with static ones
  up->has_share = (up->has_coll || up->has_fric) && (inp->share || inp->proj);
  assert(!up->has_coll || up->has_share);
  for (int n = 0; n < inp->num_species; ++n) {
    up->share[n] = up->has_share && inp->share ? gkyl_array_acquire(inp->share[n]) : 0;
    up->proj[n] = up->has_share && inp->proj ? gkyl_array_acquire(inp->proj[n]) : 0;
    assert(
      !up->proj[n] || up->proj[n]->ncomp == (size_t)(inp->num_species * inp->conf_basis->num_basis)
    );
  }
  // the force of the transport step: of the collisions among the species and of the source step of
  // a split
  assert(!up->has_coll || inp->force);
  for (int n = 0; n < inp->num_species; ++n) {
    up->force[n] = inp->force ? gkyl_array_acquire(inp->force[n]) : 0;
  }
}

struct gkyl_dg_calc_fluid_em_coupling *
gkyl_dg_calc_fluid_em_coupling_inew(const struct gkyl_dg_calc_fluid_em_coupling_inp *inp)
{
#ifdef GKYL_HAVE_CUDA
  if (inp->use_gpu) {
    return gkyl_dg_calc_fluid_em_coupling_cu_dev_inew(inp);
  }
#endif
  gkyl_dg_calc_fluid_em_coupling *up = gkyl_malloc(sizeof(gkyl_dg_calc_fluid_em_coupling));
  dg_calc_fluid_em_coupling_setup(up, inp);
  up->fluid_em_coupling = choose_fluid_em_coupling_kern(
    inp->conf_basis->b_type, inp->conf_basis->ndim, inp->conf_basis->poly_order
  );
  up->fluid_em_coupling_sr = choose_fluid_em_coupling_sr_kern(
    inp->conf_basis->b_type, inp->conf_basis->ndim, inp->conf_basis->poly_order
  );
  up->fluid_em_coupling_fric = choose_fluid_em_coupling_fric_kern(
    inp->conf_basis->b_type, inp->conf_basis->ndim, inp->conf_basis->poly_order
  );

  up->fluid_em_coupling_coll = ser_fluid_em_coupling_coll_kernels[inp->conf_basis->ndim - 1];
  up->fluid_em_coupling_sr_coll = ser_fluid_em_coupling_sr_coll_kernels[inp->conf_basis->ndim - 1];
  up->fluid_em_coupling_sr_coll_step =
    ser_fluid_em_coupling_sr_coll_step_kernels[inp->conf_basis->ndim - 1];
  up->fluid_em_coupling_step = ser_fluid_em_coupling_step_kernels[inp->conf_basis->ndim - 1];
  up->fluid_em_coupling_blend = ser_fluid_em_coupling_blend_kernels[inp->conf_basis->ndim - 1];

  up->flags = 0;
  GKYL_CLEAR_CU_ALLOC(up->flags);
  up->on_dev = up; // self-reference on host

  return up;
}

void
gkyl_dg_calc_fluid_em_coupling_advance(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt, struct gkyl_array *const fluid[],
  struct gkyl_array *em
)
{
#ifdef GKYL_HAVE_CUDA
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    return gkyl_dg_calc_fluid_em_coupling_advance_cu(up, dt, fluid, em);
  }
#endif
  // the solve with collisions among the species writes their share
  assert(!up->has_coll || up->share[0]);
  // Solve the nodes of every cell.
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->conf_range, iter.idx);
    dg_calc_fluid_em_coupling_cell(up, dt, fluid, em, loc);
  }
}

int
gkyl_dg_calc_fluid_em_coupling_step(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt_old, double dt_new, bool is_sync,
  const struct gkyl_array *const share_old[], struct gkyl_array *const fluid[],
  struct gkyl_array *em, struct gkyl_array *rep, struct gkyl_array *wshare,
  struct gkyl_array *em_mean
)
{
  assert(!GKYL_IS_CU_ALLOC(up->flags)); // host only
  const int num_e = 3 * (1 << up->conf_range.ndim); // [Ex, Ey, Ez], p = 1: 2^cdim basis functions
  assert(!em_mean || em_mean->ncomp == (size_t)num_e);
  if (!up->has_fric && !up->has_coll && up->num_sr == 0 && dt_old == dt_new) {
    // the solve over dt_new: without collisions the momenta take the force as the implicit midpoint
    // rule, whose kicks are the change of variables of the time-centred solve (not so the exact
    // integration of a friction)
    if (rep) {
      gkyl_array_clear_range(rep, 0.0, &up->conf_range);
    }
    if (wshare) {
      gkyl_array_clear_range(wshare, 0.0, &up->conf_range);
    }
    if (em_mean) {
      gkyl_array_set_offset_ncoeff_range(em_mean, 0.5, em, num_e, 0, 0, &up->conf_range);
    }
    gkyl_dg_calc_fluid_em_coupling_advance(up, dt_new, fluid, em);
    if (em_mean) {
      gkyl_array_accumulate_offset_range(em_mean, 0.5, em, 0, &up->conf_range);
    }
    return 0;
  }
  // the step takes the force of the transport step on every species, and with collisions gives the
  // transport step after the projector of the share of it the friction balances
  assert(!(up->has_coll || up->has_fric) || up->proj[0]);
  for (int n = 0; n < up->num_species; ++n) {
    assert(up->force[n]);
  }
  int num_failed = 0;
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->conf_range, iter.idx);
    const double *app_accels[GKYL_MAX_SPECIES], *frics[GKYL_MAX_SPECIES];
    const double *forces[GKYL_MAX_SPECIES], *shares_old[GKYL_MAX_SPECIES];
    const double *coefs[GKYL_MAX_SPECIES * GKYL_MAX_SPECIES];
    double *fluids[GKYL_MAX_SPECIES], *avgs[GKYL_MAX_SPECIES], *shares[GKYL_MAX_SPECIES];
    for (int n = 0; n < up->num_species; ++n) {
      app_accels[n] = (const double *)gkyl_array_cfetch(up->app_accel[n], loc);
      fluids[n] = (double *)gkyl_array_fetch(fluid[n], loc);
      frics[n] = up->fric[n] ? (const double *)gkyl_array_cfetch(up->fric[n], loc) : 0;
      forces[n] = (const double *)gkyl_array_cfetch(up->force[n], loc);
      shares_old[n] =
        share_old && share_old[n] ? (const double *)gkyl_array_cfetch(share_old[n], loc) : 0;
      avgs[n] = up->fric_avg[n] ? (double *)gkyl_array_fetch(up->fric_avg[n], loc) : 0;
      // the projector of the share of the transport step after (the output writes none)
      shares[n] = up->proj[n] && !is_sync ? (double *)gkyl_array_fetch(up->proj[n], loc) : 0;
    }
    for (int p = 0; p < up->num_pairs; ++p) {
      coefs[p] = (const double *)gkyl_array_cfetch(up->coef[p], loc);
    }
    const double *ext_em = (const double *)gkyl_array_cfetch(up->ext_em, loc);
    const double *app_current = (const double *)gkyl_array_cfetch(up->app_current, loc);
    const double *curl_current = (const double *)gkyl_array_cfetch(up->curl_current, loc);
    const double *sigma = up->sigma ? (const double *)gkyl_array_cfetch(up->sigma, loc) : 0;
    const double *jacob = up->jacob ? (const double *)gkyl_array_cfetch(up->jacob, loc) : 0;
    const double *jacob_em = up->jacob_em ? (const double *)gkyl_array_cfetch(up->jacob_em, loc) :
                                            0;
    double *rep_d = rep ? (double *)gkyl_array_fetch(rep, loc) : 0;
    double *wshare_d = wshare ? (double *)gkyl_array_fetch(wshare, loc) : 0;
    double *em_d = (double *)gkyl_array_fetch(em, loc);
    double *em_mean_d = em_mean ? (double *)gkyl_array_fetch(em_mean, loc) : 0;
    if (up->has_coll && up->num_sr > 0) {
      // the solve may take the step in parts: the kernel gives the mean over them
      num_failed += up->fluid_em_coupling_sr_coll_step(
        up->num_species, up->mass, up->qbym, up->has_energy, up->is_sr, up->sr_eos, up->epsilon0,
        up->is_field_static, dt_old, dt_new, is_sync, app_accels, ext_em, app_current, curl_current,
        sigma, jacob, jacob_em, up->num_pairs, up->pair, coefs, forces, share_old ? shares_old : 0,
        shares, rep_d, wshare_d, em_mean_d, fluids, em_d
      );
      continue;
    }
    for (int k = 0; em_mean_d && k < num_e; ++k) {
      em_mean_d[k] = 0.5 * em_d[k];
    }
    bool has_avg = up->has_fric || up->has_coll;
    up->fluid_em_coupling_step(
      up->num_species, up->has_coll ? up->mass : 0, up->cv, up->qbym, up->has_energy, up->is_sr,
      up->sr_eos, up->epsilon0, up->is_field_static, dt_old, dt_new, is_sync, app_accels, ext_em,
      app_current, curl_current, sigma, jacob, jacob_em, up->num_pairs, up->pair, coefs,
      has_avg ? frics : 0, forces, share_old ? shares_old : 0, has_avg ? avgs : 0, shares, rep_d,
      wshare_d, fluids, em_d
    );
    // the time-centred solve: the mean of the fields before and after it
    for (int k = 0; em_mean_d && k < num_e; ++k) {
      em_mean_d[k] += 0.5 * em_d[k];
    }
  }
  return num_failed;
}

void
gkyl_dg_calc_fluid_em_coupling_blend(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double w, struct gkyl_array *const fluid_old[],
  struct gkyl_array *const fluid[], const struct gkyl_array *em_old, struct gkyl_array *em
)
{
  assert(!GKYL_IS_CU_ALLOC(up->flags)); // host only
  assert(w >= 0.0 && w <= 1.0); // an interpolation (beyond it a pressure can turn negative)
  int ncomp[GKYL_MAX_SPECIES];
  for (int n = 0; n < up->num_species; ++n) {
    ncomp[n] = fluid[n]->ncomp / (1 << up->conf_range.ndim); // p = 1: 2^cdim basis functions
  }
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->conf_range, iter.idx);
    const double *fluids_old[GKYL_MAX_SPECIES];
    double *fluids[GKYL_MAX_SPECIES];
    for (int n = 0; n < up->num_species; ++n) {
      fluids_old[n] = (const double *)gkyl_array_cfetch(fluid_old[n], loc);
      fluids[n] = (double *)gkyl_array_fetch(fluid[n], loc);
    }
    up->fluid_em_coupling_blend(
      up->num_species, ncomp, up->has_energy, up->is_sr, up->sr_eos,
      up->jacob ? (const double *)gkyl_array_cfetch(up->jacob, loc) : 0, w, fluids_old, fluids,
      em_old ? (const double *)gkyl_array_cfetch(em_old, loc) : 0,
      em_old ? (double *)gkyl_array_fetch(em, loc) : 0
    );
  }
}

// Transforms of the p=1 expansions of the solve to and from their values at the nodes.
typedef void (*fec_transform_t)(const double *in, double *out);
static const fec_transform_t fec_nodal[] = {
  fluid_em_coupling_1x_ser_p1_nodal, fluid_em_coupling_2x_ser_p1_nodal,
  fluid_em_coupling_3x_ser_p1_nodal
};
static const fec_transform_t fec_modal[] = {
  fluid_em_coupling_1x_ser_p1_modal, fluid_em_coupling_2x_ser_p1_modal,
  fluid_em_coupling_3x_ser_p1_modal
};

// Largest number of nodes of a cell (p = 1, 3x).
#define FEC_MAX_NODES 8

// The acceleration force of a change of a state over dt at a node, from q0 (the state before, or at
// the start of a stage) to q1 (after it), both without the Jacobian jac, times jac: rho_1 (u_1 -
// u_0)/dt of a Newtonian species, (S_1 - S_iso(q_1, u_0) - S_0 + S_iso(q_0, u_0))/dt of a
// relativistic one (fluid_em_coupling_sr_isen_momentum). It is the change of the momentum less what
// the change of the density (and of the entropy) carries at the velocity before; vel: that velocity,
// u_0 (v_0 = u_0/W_0 of a relativistic species). inertia (NULL: not written): the inertia of the
// state before, rho, or D h W of a relativistic species (S = D h W v), with which a common
// acceleration a has the force inertia a (times jac); is_warm (NULL: not written): whether the state
// before can collide (Theta > 0 of a relativistic species, which the Coulomb collisions need).
static void
fec_accel_force(
  const struct gkyl_dg_calc_fluid_em_coupling *up, int s, double dt, double jac, const double *q0,
  const double *q1, double *fhat, double *vel, double *inertia, bool *is_warm
)
{
  if (up->is_sr[s]) {
    struct sr_euler_prim prim;
    sr_euler_prim_vars(&up->sr_eos[s], q0, &prim);
    if (inertia) {
      *inertia = q0[0] * prim.h * prim.w;
    }
    if (is_warm) {
      *is_warm = prim.theta > 0.0;
    }
    double u0[3], S_iso[3], S_iso0[3];
    for (int c = 0; c < 3; ++c) {
      u0[c] = prim.u[c];
      vel[c] = prim.u[c] / prim.w;
    }
    fluid_em_coupling_sr_isen_momentum(&up->sr_eos[s], q1, u0, S_iso);
    // less S_0 - S_iso(q_0, u_0), zero but for the round-off of the inversion (of relative size
    // eps W^2/Theta), so that a step that does not change the state has no force
    fluid_em_coupling_sr_isen_momentum_theta(&up->sr_eos[s], q0, prim.theta, u0, S_iso0);
    for (int c = 0; c < 3; ++c) {
      fhat[c] = jac * ((q1[1 + c] - S_iso[c]) - (q0[1 + c] - S_iso0[c])) / dt;
    }
  } else {
    if (inertia) {
      *inertia = q0[0];
    }
    if (is_warm) {
      *is_warm = true;
    }
    for (int c = 0; c < 3; ++c) {
      vel[c] = q0[1 + c] / q0[0];
      fhat[c] = jac * (q1[1 + c] - vel[c] * q1[0]) / dt;
    }
  }
}

// The groups of species that collide with each other at node n of a cell (the pairs with a positive
// coefficient there, of states that can collide), group[s] the label of the group of species s, and
// whether each group has no static partner (is_free[label]; a static friction balances a common
// acceleration of its group too).
static void
fec_node_groups(
  const struct gkyl_dg_calc_fluid_em_coupling *up, long loc, int n, const bool *is_warm,
  int group[GKYL_MAX_SPECIES], bool is_free[GKYL_MAX_SPECIES]
)
{
  const int ns = up->num_species;
  for (int s = 0; s < ns; ++s) {
    group[s] = s;
    is_free[s] = true;
  }
  for (int p = 0; p < up->num_pairs; ++p) {
    const int a = up->pair[p][0], b = up->pair[p][1];
    const double *coef = (const double *)gkyl_array_cfetch(up->coef[p], loc);
    if (coef[n] > 0.0 && is_warm[a] && is_warm[b] && group[a] != group[b]) {
      const int old = group[b];
      for (int s = 0; s < ns; ++s) {
        group[s] = group[s] == old ? group[a] : group[s];
      }
    }
  }
  for (int s = 0; s < ns; ++s) {
    if (up->fric[s]) {
      const double *fric = (const double *)gkyl_array_cfetch(up->fric[s], loc);
      if (fric[FLUID_EM_COUPLING_COLL_NUM_STATIC * n] > 0.0) {
        is_free[group[s]] = false;
      }
    }
  }
}

// The sets of species that the share couples at node n: the components of the graph of the nonzero
// weights proj[s][ns n + r] of the projector of the source step, set[s] the label of the set of
// species s. The share of a set sums to zero where no static friction acts on it (the columns of
// the projector of a free group sum to zero), and so does any part of it scaled by one factor.
static void
fec_share_sets(int ns, const double *const proj[], int n, int set[GKYL_MAX_SPECIES])
{
  for (int s = 0; s < ns; ++s) {
    set[s] = s;
  }
  for (int s = 0; s < ns; ++s) {
    for (int r = 0; r < ns; ++r) {
      if (r != s && proj[s][ns * n + r] != 0.0 && set[r] != set[s]) {
        const int old = set[r];
        for (int q = 0; q < ns; ++q) {
          set[q] = set[q] == old ? set[s] : set[q];
        }
      }
    }
  }
}

// The limit of D = P_2 - P_1 in the third stage, with the shares P_3 of the stage (sq) at the
// nodes of the cell loc. D moves the share to the middle of the next solve by a linear
// extrapolation, which amplifies a share that oscillates on the scale of the step (the mean and D/2
// give |1 - theta^2/6 + i theta| P for a phase theta per step, 1.8 at the stability bound of
// SSP-RK3, where the grid-scale modes of a relative motion with nu h ~ 1 then grow, against
// |1 - theta^2/6 + i theta/2| <= 1 of the mean alone). The stages measure the phase:
// Q = P_1 + P_2 - 2 P_3 is zero for a share linear in time and (theta^2/2) P for an oscillation, of
// which D = i theta P, so that D is scaled by phi = |D|^2/(|D|^2 + 4 |Q|^2), 1/(1 + theta^2) for an
// oscillation, with the sums of |D|^2 and |Q|^2 over each set of species the share couples at the
// node (fec_share_sets): one factor for the set keeps the sum of its D zero, so that the limit adds
// no momentum to a free group (the factors of the species alone differ for three species or more;
// for a pair they are the same). The share at the middle of the solve stays second order in h
// (where phi departs from 1, D is itself of order h^2 d^2P/dt^2). The mean holds (P_1 + P_2)/6 at
// the start of the third stage.
static void
fec_stage_limit(
  int ns, int num_nodes, fec_transform_t to_nodal, fec_transform_t to_modal,
  const double *const proj[], double sq[][4][FEC_MAX_NODES], long loc,
  struct gkyl_array *const share[]
)
{
  double dq[GKYL_MAX_SPECIES][3][FEC_MAX_NODES], dd[GKYL_MAX_SPECIES][FEC_MAX_NODES];
  double qq[GKYL_MAX_SPECIES][FEC_MAX_NODES];
  for (int s = 0; s < ns; ++s) {
    const double *sh = (const double *)gkyl_array_cfetch(share[s], loc);
    double mean_q[3][FEC_MAX_NODES];
    for (int c = 0; c < 3; ++c) {
      to_nodal(&sh[c * num_nodes], mean_q[c]);
      to_nodal(&sh[(4 + c) * num_nodes], dq[s][c]);
    }
    for (int n = 0; n < num_nodes; ++n) {
      dd[s][n] = 0.0;
      qq[s][n] = 0.0;
      for (int c = 0; c < 3; ++c) {
        const double q = 6.0 * mean_q[c][n] - 2.0 * sq[s][c][n];
        dd[s][n] += dq[s][c][n] * dq[s][c][n];
        qq[s][n] += q * q;
      }
    }
  }
  for (int n = 0; n < num_nodes; ++n) {
    int set[GKYL_MAX_SPECIES];
    fec_share_sets(ns, proj, n, set);
    for (int s = 0; s < ns; ++s) {
      double dd_set = 0.0, qq_set = 0.0;
      for (int r = 0; r < ns; ++r) {
        if (set[r] == set[s]) {
          dd_set += dd[r][n];
          qq_set += qq[r][n];
        }
      }
      const double phi = dd_set + 4.0 * qq_set > 0.0 ? dd_set / (dd_set + 4.0 * qq_set) : 1.0;
      for (int c = 0; c < 3; ++c) {
        dq[s][c][n] *= phi;
      }
    }
  }
  for (int s = 0; s < ns; ++s) {
    double *sh = (double *)gkyl_array_fetch(share[s], loc);
    for (int c = 0; c < 3; ++c) {
      to_modal(dq[s][c], &sh[(4 + c) * num_nodes]);
    }
  }
}

void
gkyl_dg_calc_fluid_em_coupling_stage_share(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt, int stage,
  const struct gkyl_array *const fluid[], struct gkyl_array *const rhs[],
  struct gkyl_array *const share[]
)
{
  assert(!GKYL_IS_CU_ALLOC(up->flags)); // host only
  assert(up->has_share);
  assert(stage >= 1 && stage <= 3);
  // the weights of the stages of SSP-RK3 in the step, and in D = P_2 - P_1
  static const double weight[3] = {1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0};
  static const double dweight[3] = {-1.0, 1.0, 0.0};
  const int ndim = up->conf_range.ndim, num_nodes = 1 << ndim, ns = up->num_species;
  const fec_transform_t to_nodal = fec_nodal[ndim - 1], to_modal = fec_modal[ndim - 1];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->conf_range, iter.idx);
    const double *jacob = up->jacob ? (const double *)gkyl_array_cfetch(up->jacob, loc) : 0;
    // the acceleration force of the forward-Euler step of the stage at the nodes, the velocity at
    // which its share does work, and the inertia of the start of the stage
    double fhat[GKYL_MAX_SPECIES][3][FEC_MAX_NODES], vel[GKYL_MAX_SPECIES][3][FEC_MAX_NODES];
    double inertia[GKYL_MAX_SPECIES][FEC_MAX_NODES];
    bool is_warm[FEC_MAX_NODES][GKYL_MAX_SPECIES];
    const double *proj_d[GKYL_MAX_SPECIES];
    for (int s = 0; s < ns; ++s) {
      proj_d[s] = (const double *)gkyl_array_cfetch(up->proj[s], loc);
      const double *fl = (const double *)gkyl_array_cfetch(fluid[s], loc);
      const double *rh = (const double *)gkyl_array_cfetch(rhs[s], loc);
      const int nc = up->is_sr[s] ? 5 : 4;
      double flq[5][FEC_MAX_NODES], rhq[5][FEC_MAX_NODES];
      for (int c = 0; c < nc; ++c) {
        to_nodal(&fl[c * num_nodes], flq[c]);
        to_nodal(&rh[c * num_nodes], rhq[c]);
      }
      for (int n = 0; n < num_nodes; ++n) {
        const double jac = jacob ? jacob[n] : 1.0;
        if (!up->is_sr[s]) {
          // R_M - u R_rho, the change over the stage of rho (u - u_0)/dt
          inertia[s][n] = flq[0][n] / jac;
          is_warm[n][s] = true;
          for (int c = 0; c < 3; ++c) {
            vel[s][c][n] = flq[1 + c][n] / flq[0][n];
            fhat[s][c][n] = rhq[1 + c][n] - vel[s][c][n] * rhq[0][n];
          }
          continue;
        }
        double q0[5], q1[5], f[3], v[3];
        for (int c = 0; c < nc; ++c) {
          q0[c] = flq[c][n] / jac;
          q1[c] = (flq[c][n] + dt * rhq[c][n]) / jac;
        }
        fec_accel_force(up, s, dt, jac, q0, q1, f, v, &inertia[s][n], &is_warm[n][s]);
        for (int c = 0; c < 3; ++c) {
          fhat[s][c][n] = f[c];
          vel[s][c][n] = v[c];
        }
      }
    }
    // the force of the common acceleration of each group of colliding species at the inertias of
    // the stage out of fhat: the projector of the source step takes the common acceleration at its
    // inertias out, and a change of the composition over the step would leave the difference in
    // the share
    for (int n = 0; n < num_nodes; ++n) {
      int group[GKYL_MAX_SPECIES];
      bool is_free[GKYL_MAX_SPECIES];
      fec_node_groups(up, loc, n, is_warm[n], group, is_free);
      for (int g = 0; g < ns; ++g) {
        int num_members = 0;
        double sum_inertia = 0.0, sum_force[3] = {0.0};
        for (int s = 0; s < ns; ++s) {
          if (group[s] == g) {
            num_members += 1;
            sum_inertia += inertia[s][n];
            for (int c = 0; c < 3; ++c) {
              sum_force[c] += fhat[s][c][n];
            }
          }
        }
        if (num_members < 2 || !is_free[g]) {
          continue;
        }
        for (int s = 0; s < ns; ++s) {
          for (int c = 0; group[s] == g && c < 3; ++c) {
            fhat[s][c][n] -= inertia[s][n] * sum_force[c] / sum_inertia;
          }
        }
      }
    }
    // the share P_s = sum_r proj_sr fhat_r, taken from the momentum, and its work P_s . vel_s from
    // the energy (the internal energy of the stage is unchanged)
    double sq[GKYL_MAX_SPECIES][4][FEC_MAX_NODES];
    for (int s = 0; s < ns; ++s) {
      for (int n = 0; n < num_nodes; ++n) {
        sq[s][3][n] = 0.0;
        for (int c = 0; c < 3; ++c) {
          double P = 0.0;
          for (int r = 0; r < ns; ++r) {
            P += proj_d[s][ns * n + r] * fhat[r][c][n];
          }
          sq[s][c][n] = P;
          sq[s][3][n] += P * vel[s][c][n];
        }
      }
    }
    if (stage == 3) {
      fec_stage_limit(ns, num_nodes, to_nodal, to_modal, proj_d, sq, loc, share);
    }
    for (int s = 0; s < ns; ++s) {
      double *rh = (double *)gkyl_array_fetch(rhs[s], loc);
      double *sh = (double *)gkyl_array_fetch(share[s], loc);
      for (int c = 0; c < 4; ++c) {
        double sm[FEC_MAX_NODES];
        to_modal(sq[s][c], sm);
        for (int k = 0; k < num_nodes; ++k) {
          double *shk = &sh[c * num_nodes + k];
          *shk = (stage == 1 ? 0.0 : *shk) + weight[stage - 1] * sm[k];
          if (c < 3) {
            double *dk = &sh[(4 + c) * num_nodes + k];
            *dk = (stage == 1 ? 0.0 : *dk) + dweight[stage - 1] * sm[k];
            rh[(1 + c) * num_nodes + k] -= sm[k];
          } else if (up->has_energy[s]) {
            rh[4 * num_nodes + k] -= sm[k];
          }
        }
      }
    }
  }
}

void
gkyl_dg_calc_fluid_em_coupling_transport_force(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt,
  const struct gkyl_array *const fluid_old[], const struct gkyl_array *const fluid_new[],
  const struct gkyl_array *const share[], struct gkyl_array *const force[]
)
{
  assert(!GKYL_IS_CU_ALLOC(up->flags)); // host only
  const int ndim = up->conf_range.ndim, num_nodes = 1 << ndim;
  const fec_transform_t to_nodal = fec_nodal[ndim - 1], to_modal = fec_modal[ndim - 1];
  struct gkyl_range_iter iter;
  gkyl_range_iter_init(&iter, &up->conf_range);
  while (gkyl_range_iter_next(&iter)) {
    long loc = gkyl_range_idx(&up->conf_range, iter.idx);
    const double *jacob = up->jacob ? (const double *)gkyl_array_cfetch(up->jacob, loc) : 0;
    for (int s = 0; s < up->num_species; ++s) {
      const double *fo = (const double *)gkyl_array_cfetch(fluid_old[s], loc);
      const double *fn = (const double *)gkyl_array_cfetch(fluid_new[s], loc);
      const int nc = up->is_sr[s] ? 5 : 4;
      double oq[5][FEC_MAX_NODES], nq[5][FEC_MAX_NODES], Fq[3][FEC_MAX_NODES];
      for (int c = 0; c < nc; ++c) {
        to_nodal(&fo[c * num_nodes], oq[c]);
        to_nodal(&fn[c * num_nodes], nq[c]);
      }
      for (int n = 0; n < num_nodes; ++n) {
        const double jac = jacob ? jacob[n] : 1.0;
        double q0[5], q1[5], f[3], v[3];
        for (int c = 0; c < nc; ++c) {
          q0[c] = oq[c][n] / jac;
          q1[c] = nq[c][n] / jac;
        }
        fec_accel_force(up, s, dt, jac, q0, q1, f, v, 0, 0);
        for (int c = 0; c < 3; ++c) {
          Fq[c][n] = f[c];
        }
      }
      double *F = (double *)gkyl_array_fetch(force[s], loc);
      const double *sh = share && share[s] ? (const double *)gkyl_array_cfetch(share[s], loc) : 0;
      for (int c = 0; c < 3; ++c) {
        to_modal(Fq[c], &F[c * num_nodes]);
        for (int k = 0; sh && k < num_nodes; ++k) {
          F[c * num_nodes + k] += sh[c * num_nodes + k];
        }
      }
    }
  }
}

void
gkyl_dg_calc_fluid_em_coupling_release(gkyl_dg_calc_fluid_em_coupling *up)
{
  for (int n = 0; n < up->num_species; ++n) {
    gkyl_array_release(up->app_accel[n]);
  }
  gkyl_array_release(up->ext_em);
  gkyl_array_release(up->app_current);
  gkyl_array_release(up->curl_current);
  if (up->sigma) {
    gkyl_array_release(up->sigma);
  }
  if (up->jacob) {
    gkyl_array_release(up->jacob);
  }
  if (up->jacob_em) {
    gkyl_array_release(up->jacob_em);
  }
  for (int n = 0; n < up->num_species; ++n) {
    if (up->fric[n]) {
      gkyl_array_release(up->fric[n]);
    }
    if (up->fric_avg[n]) {
      gkyl_array_release(up->fric_avg[n]);
    }
  }
  for (int p = 0; p < up->num_pairs; ++p) {
    gkyl_array_release(up->coef[p]);
  }
  for (int n = 0; n < up->num_species; ++n) {
    if (up->force[n]) {
      gkyl_array_release(up->force[n]);
    }
    if (up->share[n]) {
      gkyl_array_release(up->share[n]);
    }
    if (up->proj[n]) {
      gkyl_array_release(up->proj[n]);
    }
  }
  if (GKYL_IS_CU_ALLOC(up->flags)) {
    gkyl_cu_free(up->on_dev);
  }

  gkyl_free(up);
}

#ifndef GKYL_HAVE_CUDA

struct gkyl_dg_calc_fluid_em_coupling *
gkyl_dg_calc_fluid_em_coupling_cu_dev_inew(const struct gkyl_dg_calc_fluid_em_coupling_inp *inp)
{
  assert(false);
  return 0;
}

void
gkyl_dg_calc_fluid_em_coupling_advance_cu(
  const struct gkyl_dg_calc_fluid_em_coupling *up, double dt, struct gkyl_array *const fluid[],
  struct gkyl_array *em
)
{
  assert(false);
}

#endif
