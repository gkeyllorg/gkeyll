#include <float.h>
#include <math.h>
#include <stdlib.h>

#include <gkyl_fluid_em_coupling_coll_node.h>
#include <gkyl_fluid_em_coupling_node.h>
#include <gkyl_fluid_em_coupling_sr_node.h>
#include <gkyl_moment_em_coupling_priv.h>
#include <gkyl_sources_explicit_priv.h>
#include <gkyl_sources_implicit_priv.h>
#include <gkyl_ten_moment_frame.h>

// Pressure tensor of a ten-moment fluid over a step in which its momentum changes from m_old to
// f[1..3]: the rotation in the field B and the relaxation of the closure between two halves of the
// divergence of the heat flux, p_rhs. f[4..9], the second moment, is that of the old momentum on
// input.
static void
ten_moment_pressure_update(
  double qbym, double k0, double dt, const double B[3], const double m_old[3],
  const double p_rhs[6], double *f
)
{
  const int ij[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  double rho = f[0];
  double p[6];
  for (int n = 0; n < 6; ++n) {
    p[n] = f[4 + n] - m_old[ij[n][0]] * m_old[ij[n][1]] / rho + 0.5 * dt * p_rhs[n];
  }
  gkyl_ten_moment_frame_pressure_turn_relax(qbym, B, k0, dt, rho, p);
  for (int n = 0; n < 6; ++n) {
    f[4 + n] = p[n] + 0.5 * dt * p_rhs[n] + f[1 + ij[n][0]] * f[1 + ij[n][1]] / rho;
  }
}

void
fluid_bulk_velocity(
  const gkyl_moment_em_coupling *mom_em, double *const fluid_s[GKYL_MAX_SPECIES], double vel[3]
)
{
  double inertia = 0.0, mom[3] = {0.0, 0.0, 0.0};
  for (int i = 0; i < mom_em->nfluids; ++i) {
    if (mom_em->qbym[i] != 0.0) {
      const double *f = fluid_s[i];
      inertia += mom_em->is_sr[i] ? f[0] + f[4] : f[0];
      for (int d = 0; d < 3; ++d) {
        mom[d] += f[1 + d];
      }
    }
  }
  for (int d = 0; d < 3; ++d) {
    vel[d] = inertia > 0.0 ? mom[d] / inertia : 0.0;
  }
}

// The field of a cell at the start of a step of the solve of the fluids with it, and the known
// fields and currents of that step.
struct source_field {
  bool has_field; // is there one? (an app without a field gives an array and no permittivity)
  bool is_static; // do the currents leave the electric field as it is?
  double epsilon0; // permittivity of free space (1 for fluids without a field)
  double E[3], ext_E[3], B[3]; // electric field, external electric field and total magnetic field
  double current[3]; // applied current
};

// The field em of a cell (0 for fluids without one), with the ramps of the applied fields at the
// middle of the step.
static struct source_field
source_field_new(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt, const double *em,
  const double *app_current, const double *ext_em
)
{
  struct source_field fl = {.has_field = em && mom_em->epsilon0 > 0.0};
  fl.is_static = !fl.has_field || mom_em->static_field;
  fl.epsilon0 = fl.has_field ? mom_em->epsilon0 : 1.0;
  if (fl.has_field) {
    double t_mid = t_curr + 0.5 * dt;
    double ramp_E = mom_em->ramp_app_E ? fmin(1.0, t_mid / mom_em->t_ramp_E) : 1.0;
    double ramp_curr = mom_em->ramp_app_curr ? fmin(1.0, t_mid / mom_em->t_ramp_curr) : 1.0;
    for (int d = 0; d < 3; ++d) {
      fl.E[d] = em[d];
      fl.B[d] = em[3 + d] + ext_em[3 + d];
      fl.ext_E[d] = ramp_E * ext_em[d];
      fl.current[d] = fl.is_static ? 0.0 : ramp_curr * app_current[d];
    }
  }
  return fl;
}

void
implicit_fluid_em_source_update(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  double *fluid_s[GKYL_MAX_SPECIES], const double *app_accel_s[GKYL_MAX_SPECIES],
  const double *p_rhs_s[GKYL_MAX_SPECIES], double *em, const double *app_current,
  const double *ext_em, const double *background
)
{
  int nfluids = mom_em->nfluids;

  struct source_field fl = source_field_new(mom_em, t_curr, dt, em, app_current, ext_em);
  bool is_field_static = fl.is_static;
  double epsilon0 = fl.epsilon0;
  double *E = fl.E, *ext_E = fl.ext_E, *B = fl.B, *current = fl.current;
  if (background && !is_field_static) {
    double rho_q = background[0], vel[3];
    for (int i = 0; i < nfluids; ++i) {
      rho_q += mom_em->qbym[i] * fluid_s[i][0];
    }
    fluid_bulk_velocity(mom_em, fluid_s, vel);
    for (int d = 0; d < 3; ++d) {
      current[d] -= rho_q * vel[d];
    }
  }

  // The species that are solved together with the electric field: those with a charge, and the
  // relativistic ones, whose inertia depends on the momentum. The momentum source of the transport
  // terms acts as an acceleration.
  int num_solve = 0;
  int idx[GKYL_MAX_SPECIES];
  double qbym[GKYL_MAX_SPECIES], rho[GKYL_MAX_SPECIES], energy[GKYL_MAX_SPECIES];
  double accel[3 * GKYL_MAX_SPECIES], mom[3 * GKYL_MAX_SPECIES], denergy[GKYL_MAX_SPECIES];
  bool is_sr[GKYL_MAX_SPECIES], has_sr = false;
  struct sr_euler_eos sr_eos[GKYL_MAX_SPECIES];
  double mom_old[GKYL_MAX_SPECIES][3];

  for (int i = 0; i < nfluids; ++i) {
    double *f = fluid_s[i];
    for (int d = 0; d < 3; ++d) {
      mom_old[i][d] = f[1 + d];
    }
    bool is_sr_fluid = mom_em->is_sr[i];
    if ((fl.has_field && mom_em->qbym[i] != 0.0) || is_sr_fluid) {
      int k = num_solve;
      idx[k] = i;
      qbym[k] = fl.has_field ? mom_em->qbym[i] : 0.0;
      rho[k] = f[0];
      is_sr[k] = is_sr_fluid;
      if (is_sr_fluid) {
        sr_eos[k] = mom_em->sr_eos[i];
        energy[k] = f[4];
        has_sr = true;
      }
      for (int d = 0; d < 3; ++d) {
        mom[3 * k + d] = f[1 + d];
        accel[3 * k + d] = app_accel_s[i][d] + (is_sr_fluid ? 0.0 : p_rhs_s[i][1 + d] / f[0]);
      }
      num_solve += 1;
    } else {
      for (int d = 0; d < 3; ++d) {
        f[1 + d] += dt * (f[0] * app_accel_s[i][d] + p_rhs_s[i][1 + d]);
      }
    }
  }

  if (num_solve == 0) {
    for (int d = 0; d < 3 && !is_field_static; ++d) {
      em[d] -= dt * current[d] / epsilon0;
    }
  } else {
    // (1, 1, 1/2): the coefficients of a point outside of any resistive layer
    if (has_sr) {
      fluid_em_coupling_sr_node_solve(
        num_solve, qbym, is_sr, sr_eos, epsilon0, is_field_static, dt, 1.0, 1.0, 0.5, rho, energy,
        accel, ext_E, B, current, mom, E, denergy
      );
    } else {
      fluid_em_coupling_node_solve(
        num_solve, qbym, epsilon0, is_field_static, dt, 1.0, 1.0, 0.5, rho, accel, ext_E, B,
        current, mom, E
      );
    }
    for (int d = 0; d < 3 && !is_field_static; ++d) {
      em[d] = E[d];
    }
    for (int k = 0; k < num_solve; ++k) {
      double *f = fluid_s[idx[k]];
      for (int d = 0; d < 3; ++d) {
        f[1 + d] = mom[3 * k + d];
      }
      if (is_sr[k]) {
        f[4] += denergy[k];
      }
    }
  }

  for (int i = 0; i < nfluids; ++i) {
    double *f = fluid_s[i];
    const double *p_rhs = p_rhs_s[i];
    if (mom_em->param[i].type == GKYL_EQN_EULER) {
      // The energy takes the work of the forces, the change of the kinetic energy without the part
      // of the transport terms, and the source of the transport terms, which contains their work.
      double work = 0.0;
      for (int d = 0; d < 3; ++d) {
        work += 0.5 * (f[1 + d] + mom_old[i][d]) * (f[1 + d] - mom_old[i][d] - dt * p_rhs[1 + d]);
      }
      f[4] += work / f[0] + dt * p_rhs[4];
    } else if (mom_em->param[i].type == GKYL_EQN_TEN_MOMENT) {
      ten_moment_pressure_update(
        mom_em->qbym[i], mom_em->param[i].k0, dt, B, mom_old[i], &p_rhs[4], f
      );
    }
  }
}

// Fluids of a cell in the solve with collisions.
struct coll_source_state {
  double rho[GKYL_MAX_SPECIES], qbym[GKYL_MAX_SPECIES], mass[GKYL_MAX_SPECIES];
  double accel[3 * GKYL_MAX_SPECIES]; // applied acceleration and that of the transport terms
  const double *fric[GKYL_MAX_SPECIES]; // collisions with static species (none)
  double K[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES]; // exchange coefficients
};

// The state of the collisions of the fluids of a cell.
static void
coll_source_state_new(
  const gkyl_moment_em_coupling *mom_em, bool has_field, double *const fluid_s[GKYL_MAX_SPECIES],
  struct coll_source_state *st
)
{
  int nfluids = mom_em->nfluids;
  for (int i = 0; i < nfluids; ++i) {
    st->rho[i] = fluid_s[i][0];
    st->qbym[i] = has_field ? mom_em->qbym[i] : 0.0;
    st->mass[i] = mom_em->param[i].mass;
    st->fric[i] = 0;
    for (int j = 0; j < nfluids; ++j) {
      // a species does not exchange momentum with itself
      st->K[i][j] = i == j ? 0.0 : mom_em->nu_base[i][j] * fluid_s[i][0] * fluid_s[j][0];
    }
  }
}

// Velocity of the center of mass of the species of a cell that collide with others (vel = 0 for
// none): the frame in which the share moves no energy between the species.
static void
coll_source_mass_velocity(
  int nfluids, const struct coll_source_state *st, double *const fluid_s[GKYL_MAX_SPECIES],
  double vel[3]
)
{
  double rho = 0.0, mom[3] = {0.0};
  for (int i = 0; i < nfluids; ++i) {
    bool collides = false;
    for (int j = 0; j < nfluids; ++j) {
      collides = collides || st->K[i][j] > 0.0;
    }
    if (collides) {
      rho += fluid_s[i][0];
      for (int d = 0; d < 3; ++d) {
        mom[d] += fluid_s[i][1 + d];
      }
    }
  }
  for (int d = 0; d < 3; ++d) {
    vel[d] = rho > 0.0 ? mom[d] / rho : 0.0;
  }
}

void
implicit_fluid_em_coll_take_share(
  const gkyl_moment_em_coupling *mom_em, double dt_share, double dt_sweep, bool is_trial,
  double *fluid_s[GKYL_MAX_SPECIES], const double *fluid_old_s[GKYL_MAX_SPECIES],
  double *share_s[GKYL_MAX_SPECIES]
)
{
  int nfluids = mom_em->nfluids;
  // the acceleration form of the force of the sweep: the momentum the mass it moves carries at the
  // velocity before it is no force
  double force[3 * GKYL_MAX_SPECIES], shared[3 * GKYL_MAX_SPECIES], vel[3];
  for (int i = 0; i < nfluids; ++i) {
    const double *f = fluid_s[i], *f_old = fluid_old_s[i];
    for (int d = 0; d < 3; ++d) {
      force[3 * i + d] = (f[1 + d] - f[0] * f_old[1 + d] / f_old[0]) / dt_sweep;
    }
  }
  if (is_trial) {
    // the force of the share for the first solve of a run, which no sweep has taken
    for (int i = 0; i < nfluids; ++i) {
      for (int d = 0; d < 3; ++d) {
        share_s[i][3 + d] = force[3 * i + d];
      }
    }
    return;
  }
  struct coll_source_state st;
  coll_source_state_new(mom_em, false, fluid_s, &st);
  const double(*K)[GKYL_MAX_SPECIES] = (const double(*)[GKYL_MAX_SPECIES])st.K;
  struct fluid_em_coupling_coll_motions mot;
  fluid_em_coupling_coll_motions_new(nfluids, st.rho, st.fric, K, &mot);
  fluid_em_coupling_coll_share(nfluids, dt_share, st.rho, &mot, force, shared);
  coll_source_mass_velocity(nfluids, &st, fluid_s, vel);

  // The impulse taken leaves the energy of a species at the velocity of the center of mass, as its
  // relative motion leaves in the friction (the share sums to zero, so the energy of the cell is
  // kept), and the internal energies take the rest of the change of the kinetic ones. No share is
  // taken in a cell where that would leave an internal energy below half of its value (at a
  // strong shock).
  double mom[3 * GKYL_MAX_SPECIES], energy[GKYL_MAX_SPECIES];
  bool is_taken = true;
  for (int i = 0; i < nfluids; ++i) {
    const double *f = fluid_s[i];
    double ke_old = 0.0, ke_new = 0.0, work = 0.0;
    for (int d = 0; d < 3; ++d) {
      double imp = dt_sweep * shared[3 * i + d];
      mom[3 * i + d] = f[1 + d] - imp;
      ke_old += 0.5 * f[1 + d] * f[1 + d] / f[0];
      ke_new += 0.5 * mom[3 * i + d] * mom[3 * i + d] / f[0];
      work += imp * vel[d];
    }
    energy[i] = f[4] - work;
    is_taken = is_taken && energy[i] - ke_new > 0.5 * (f[4] - ke_old);
  }
  // the balance takes the impulse, and the force of the share is that of the sweep (none where it
  // took none)
  for (int i = 0; i < nfluids; ++i) {
    for (int d = 0; d < 3; ++d) {
      if (is_taken) {
        fluid_s[i][1 + d] = mom[3 * i + d];
        share_s[i][d] += dt_sweep * shared[3 * i + d];
      }
      share_s[i][3 + d] = is_taken ? force[3 * i + d] : 0.0;
    }
    fluid_s[i][4] = is_taken ? energy[i] : fluid_s[i][4];
  }
}

// The solve of the fluids with the field and the collisions, with the part give_s of the share the
// sweeps took (the impulse of each species; 0: none) given back in it: as a force over dt, with the
// energy of the impulse at the velocity vel of the center of mass in place of the work of that force
// at the flows of the solve. Returns whether the internal energies left are positive; only then, or
// without a share, are fluid_s and E updated.
static bool
coll_source_solve(
  const gkyl_moment_em_coupling *mom_em, double dt, const struct coll_source_state *st_in,
  const struct source_field *fl, const double give_s[][3], const double vel[3],
  const double *p_rhs_s[GKYL_MAX_SPECIES], double *fluid_s[GKYL_MAX_SPECIES], double E[3]
)
{
  int nfluids = mom_em->nfluids;
  struct coll_source_state st = *st_in;
  const double(*K)[GKYL_MAX_SPECIES] = (const double(*)[GKYL_MAX_SPECIES])st.K;
  // the share given back acts as an acceleration of the solve
  double force[3 * GKYL_MAX_SPECIES];
  for (int i = 0; i < nfluids; ++i) {
    for (int d = 0; d < 3; ++d) {
      force[3 * i + d] = give_s ? give_s[i][d] / dt : 0.0;
      st.accel[3 * i + d] += force[3 * i + d] / st.rho[i];
    }
  }

  double mom[3 * GKYL_MAX_SPECIES], mom_in[3 * GKYL_MAX_SPECIES], eint[GKYL_MAX_SPECIES];
  double eint_old[GKYL_MAX_SPECIES];
  for (int i = 0; i < nfluids; ++i) {
    const double *f = fluid_s[i];
    for (int d = 0; d < 3; ++d) {
      mom_in[3 * i + d] = f[1 + d];
      mom[3 * i + d] = mom_in[3 * i + d];
    }
    eint_old[i] = f[4] - 0.5 * (f[1] * f[1] + f[2] * f[2] + f[3] * f[3]) / f[0];
    eint[i] = eint_old[i];
  }

  double avg[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_AVG];
  double share[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SHARE];
  const double no_force[3 * GKYL_MAX_SPECIES] = {0.0};
  for (int d = 0; d < 3; ++d) {
    E[d] = fl->E[d];
  }
  // (1, 1, 1/2): the coefficients of a point outside of any resistive layer
  fluid_em_coupling_coll_node_solve(
    nfluids, st.mass, mom_em->coll_cv, st.qbym, fl->epsilon0, fl->is_static, dt, 0.0, 1.0, 1.0, 0.5,
    st.rho, st.accel, st.fric, K, no_force, fl->ext_E, fl->B, fl->current, mom, eint, E, avg, share
  );

  double energy[GKYL_MAX_SPECIES];
  bool is_positive = true;
  for (int i = 0; i < nfluids; ++i) {
    // The energy takes the work of the forces of the solve and the heat of the collisions, the
    // energy of the share at the velocity of the center of mass in place of its work at the flows
    // u_th of the solve (so that the share moves no energy between the species), and the source of
    // the transport terms in place of the work of their force, which it contains.
    double work = 0.0, heat = p_rhs_s[i][4];
    for (int d = 0; d < 3; ++d) {
      double m_in = mom_in[3 * i + d], m_out = mom[3 * i + d];
      work += 0.5 * (m_out + m_in) * (m_out - m_in) / st.rho[i] +
              dt * force[3 * i + d] * (vel[d] - avg[i][d]);
      heat -= p_rhs_s[i][1 + d] * avg[i][d];
    }
    energy[i] = fluid_s[i][4] + work + (eint[i] - eint_old[i]) + dt * heat;
    double ke = 0.5 *
                (mom[3 * i] * mom[3 * i] + mom[3 * i + 1] * mom[3 * i + 1] +
                 mom[3 * i + 2] * mom[3 * i + 2]) /
                st.rho[i];
    // the share must leave a good part of what the solve without it would
    is_positive = is_positive && energy[i] - ke > 0.25 * fmin(eint_old[i], eint[i]);
  }
  if (is_positive || !give_s) {
    for (int i = 0; i < nfluids; ++i) {
      for (int d = 0; d < 3; ++d) {
        fluid_s[i][1 + d] = mom[3 * i + d];
      }
      fluid_s[i][4] = energy[i];
    }
  }
  return is_positive;
}

void
implicit_fluid_em_coll_source_update(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  double *fluid_s[GKYL_MAX_SPECIES], const double *app_accel_s[GKYL_MAX_SPECIES],
  const double *p_rhs_s[GKYL_MAX_SPECIES], double *em, const double *app_current,
  const double *ext_em, double *const *coll_share_s, enum gkyl_moment_step_part part
)
{
  int nfluids = mom_em->nfluids;
  struct source_field fl = source_field_new(mom_em, t_curr, dt, em, app_current, ext_em);

  struct coll_source_state st;
  coll_source_state_new(mom_em, fl.has_field, fluid_s, &st);
  for (int i = 0; i < nfluids; ++i) {
    for (int d = 0; d < 3; ++d) {
      st.accel[3 * i + d] = app_accel_s[i][d] + p_rhs_s[i][1 + d] / st.rho[i];
    }
  }

  // The share this solve gives back: the share of the force of the last sweep with the projector of
  // this solve at the step of the split, dt_split, over half of that step (half the time of the
  // solve in the middle of the sweeps, the time of either half outside them), so that a force of
  // the sweeps is given back at the rate at which the sweeps of the same step take it for any
  // sequence of steps, and, but for the second half outside (the solve right after the sweeps),
  // the balance, what the sweeps took and the solves have not given back. In the middle the balance
  // holds the impulse of the sweep before the solve, and the rate gives in advance the share of the
  // sweep after it, which takes it back; outside, the balance holds the change of the share over
  // the step before.
  double give[GKYL_MAX_SPECIES][3], vel[3];
  if (coll_share_s) {
    const double dt_split = part == GKYL_MOMENT_STEP_WHOLE ? dt : 2.0 * dt;
    const bool has_balance = part != GKYL_MOMENT_STEP_SECOND_HALF;
    const double(*K)[GKYL_MAX_SPECIES] = (const double(*)[GKYL_MAX_SPECIES])st.K;
    struct fluid_em_coupling_coll_motions mot;
    fluid_em_coupling_coll_motions_new(nfluids, st.rho, st.fric, K, &mot);
    double force[3 * GKYL_MAX_SPECIES], shared[3 * GKYL_MAX_SPECIES];
    for (int i = 0; i < nfluids; ++i) {
      for (int d = 0; d < 3; ++d) {
        force[3 * i + d] = coll_share_s[i][3 + d];
      }
    }
    fluid_em_coupling_coll_share(nfluids, dt_split, st.rho, &mot, force, shared);
    for (int i = 0; i < nfluids; ++i) {
      for (int d = 0; d < 3; ++d) {
        give[i][d] = (has_balance ? coll_share_s[i][d] : 0.0) + 0.5 * dt_split * shared[3 * i + d];
        coll_share_s[i][d] -= give[i][d];
      }
    }
  }
  coll_source_mass_velocity(nfluids, &st, fluid_s, vel);
  double E[3];
  bool is_done = coll_share_s &&
                 coll_source_solve(mom_em, dt, &st, &fl, give, vel, p_rhs_s, fluid_s, E);
  if (!is_done) {
    // In a cell where the share given back in the solve would take most of the internal energy of
    // a species (at a strong shock), it goes back to the fluids as a kick before a solve without
    // one: with its energy at the velocity of the center of mass where that leaves each internal
    // energy above half of its value, and with that of the kick otherwise.
    for (int i = 0; i < (coll_share_s ? nfluids : 0); ++i) {
      double *f = fluid_s[i];
      double ke_old = 0.0, ke_new = 0.0, work = 0.0;
      for (int d = 0; d < 3; ++d) {
        ke_old += 0.5 * f[1 + d] * f[1 + d] / f[0];
        f[1 + d] += give[i][d];
        ke_new += 0.5 * f[1 + d] * f[1 + d] / f[0];
        work += give[i][d] * vel[d];
      }
      double eint = f[4] - ke_old;
      f[4] += eint + ke_old + work - ke_new > 0.5 * eint ? work : ke_new - ke_old;
    }
    coll_source_solve(mom_em, dt, &st, &fl, 0, vel, p_rhs_s, fluid_s, E);
  }
  for (int d = 0; d < 3 && !fl.is_static; ++d) {
    em[d] = E[d];
  }
}

// The parts of the sources, which are split from each other.
enum source_part {
  SOURCE_PART_FLUID_EM = 0, // with the collisions
  SOURCE_PART_NT,
  SOURCE_PART_VOLUME,
  SOURCE_PART_REACTIVE,
  SOURCE_PART_MEDIUM,
  SOURCE_PART_GR_TWOFLUID,
  SOURCE_PART_VACUUM_EINSTEIN,
  SOURCE_PART_VACUUM_EINSTEIN_CONFORMAL,
  SOURCE_NUM_PARTS
};

void
implicit_source_coupling_update(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  double *fluid_s[GKYL_MAX_SPECIES], const double *app_accel_s[GKYL_MAX_SPECIES],
  const double *p_rhs_s[GKYL_MAX_SPECIES], double *em, const double *app_current,
  const double *ext_em, const double *nT_sources_s[GKYL_MAX_SPECIES], const double *background,
  double *const *coll_share_s, enum gkyl_moment_step_part part
)
{
  // The first half of a step takes the sources from first to last, the second half from last to
  // first, and a whole step from last to first and back, with the first one, the solve of the fluids
  // with the field, only once: two such solves of half a step in a row would each turn a plasma
  // oscillation that is not resolved by nearly half a turn, and so together leave a displacement of
  // the field as it is, to which the next steps add theirs.
  int k_lower = part == GKYL_MOMENT_STEP_FIRST_HALF ? 0 : 1 - SOURCE_NUM_PARTS;
  int k_upper = part == GKYL_MOMENT_STEP_SECOND_HALF ? 0 : SOURCE_NUM_PARTS - 1;
  bool is_whole = part == GKYL_MOMENT_STEP_WHOLE;
  double t_whole = t_curr, dt_whole = dt;
  for (int k = k_lower; k <= k_upper; ++k) {
    if (is_whole) {
      t_curr = t_whole + (k > 0 ? 0.5 * dt_whole : 0.0);
      dt = k == 0 ? dt_whole : 0.5 * dt_whole;
    }
    switch ((enum source_part)abs(k)) {
      case SOURCE_PART_FLUID_EM:
        if (mom_em->has_collision) {
          implicit_fluid_em_coll_source_update(
            mom_em, t_curr, dt, fluid_s, app_accel_s, p_rhs_s, em, app_current, ext_em,
            coll_share_s, part
          );
        } else {
          implicit_fluid_em_source_update(
            mom_em, t_curr, dt, fluid_s, app_accel_s, p_rhs_s, em, app_current, ext_em, background
          );
        }
        break;

      case SOURCE_PART_NT:
        if (mom_em->has_nT_sources) {
          explicit_nT_source_update(mom_em, dt, fluid_s, nT_sources_s);
        }
        break;

      case SOURCE_PART_VOLUME:
        if (mom_em->has_volume_sources) {
          explicit_volume_source_update(mom_em, t_curr, dt, fluid_s, em, ext_em);
        }
        break;

      case SOURCE_PART_REACTIVE:
        if (mom_em->has_reactive_sources) {
          explicit_reactive_source_update(mom_em, t_curr, dt, fluid_s);
        }
        break;

      case SOURCE_PART_MEDIUM:
        if (mom_em->has_einstein_medium_sources) {
          explicit_medium_source_update(mom_em, t_curr, dt, fluid_s);
        }
        break;

      case SOURCE_PART_GR_TWOFLUID:
        if (mom_em->has_gr_twofluid_sources) {
          explicit_gr_twofluid_source_update(mom_em, t_curr, dt, fluid_s);
        }
        break;

      case SOURCE_PART_VACUUM_EINSTEIN:
        if (mom_em->has_vacuum_einstein_sources) {
          explicit_vacuum_einstein_source_update(mom_em, t_curr, dt, fluid_s);
        }
        break;

      case SOURCE_PART_VACUUM_EINSTEIN_CONFORMAL:
        if (mom_em->has_vacuum_einstein_conformal_sources) {
          explicit_vacuum_einstein_conformal_source_update(mom_em, t_curr, dt, fluid_s);
        }
        break;

      case SOURCE_NUM_PARTS:
        break;
    }
  }
}
