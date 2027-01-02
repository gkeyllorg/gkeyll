#pragma once

// Private header with the source solve of the fluids and the electric field of one cell. The host
// update (sources_implicit.c) and the device update (moment_em_coupling_cu.cu) share it. Do not
// include in user-facing header files.

#include <math.h>
#include <stdbool.h>

#include <gkyl_fluid_em_coupling_coll_node.h>
#include <gkyl_fluid_em_coupling_node.h>
#include <gkyl_moment_em_coupling.h>
#include <gkyl_moment_em_coupling_priv.h>
#include <gkyl_ten_moment_frame.h>
#include <gkyl_util.h>

/**
 * Update the second moment of a ten-moment fluid over a step that changes its momentum. The
 * pressure tensor rotates in the magnetic field and relaxes to its isotropic part between two
 * halves of the transport source p_rhs.
 *
 * @param qbym Charge to mass ratio.
 * @param nu0 Relaxation rate per thermal speed.
 * @param dt Time step.
 * @param B Total magnetic field.
 * @param m_old Momentum at the start of the step.
 * @param p_rhs Rate of change of the pressure tensor by the transport terms.
 * @param f Fluid state. f[1..3] holds the momentum at the end of the step. f[4..9] holds the
 *   second moment at the start of the step on input and at the end of the step on output.
 */
GKYL_CU_DH static inline void
ten_moment_pressure_update(
  double qbym, double nu0, double dt, const double B[3], const double m_old[3],
  const double p_rhs[6], double *f
)
{
  const int ij[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
  double rho = f[0];
  double p[6];
  for (int n = 0; n < 6; ++n) {
    p[n] = f[4 + n] - m_old[ij[n][0]] * m_old[ij[n][1]] / rho + 0.5 * dt * p_rhs[n];
  }
  gkyl_ten_moment_frame_pressure_turn_relax(qbym, B, nu0, dt, rho, p);
  for (int n = 0; n < 6; ++n) {
    f[4 + n] = p[n] + 0.5 * dt * p_rhs[n] + f[1 + ij[n][0]] * f[1 + ij[n][1]] / rho;
  }
}

// Field of a cell at the start of a solve of the fluids with it, with the applied fields and
// currents of that solve.
struct source_field {
  bool has_field; // Does the app evolve a field?
  bool is_static; // Do the currents leave the electric field unchanged?
  double epsilon0; // Permittivity of free space (1 for fluids without a field).
  double E[3], ext_E[3], B[3]; // Electric field, external electric field, total magnetic field.
  double current[3]; // Applied current.
  double g2, phi, phi2; // Coefficients of the resistive layer (1, 1, 1/2 outside a layer).
};

/**
 * Collect the field of a cell for a solve. The ramps of the applied fields take their value at
 * the middle of the solve.
 *
 * @param mom_em Moment-EM coupling object.
 * @param t_curr Time at the start of the solve.
 * @param dt Time step of the solve.
 * @param em Electromagnetic field of the cell (NULL for fluids without a field).
 * @param app_current Applied current.
 * @param ext_em External electromagnetic field.
 * @param sigma Conductivity of the resistive layer in the cell (NULL for none).
 * @return Field of the cell.
 */
GKYL_CU_DH static inline struct source_field
source_field_new(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt, const double *em,
  const double *app_current, const double *ext_em, const double *sigma
)
{
  struct source_field fl;
  fl.has_field = em && mom_em->epsilon0 > 0.0;
  fl.g2 = 1.0;
  fl.phi = 1.0;
  fl.phi2 = 0.5;
  for (int d = 0; d < 3; ++d) {
    fl.E[d] = 0.0;
    fl.ext_E[d] = 0.0;
    fl.B[d] = 0.0;
    fl.current[d] = 0.0;
  }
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
    if (mom_em->has_resistive_layer_sources && sigma) {
      fluid_em_coupling_layer_coeffs(sigma[0] * dt / fl.epsilon0, &fl.g2, &fl.phi, &fl.phi2);
    }
  }
  return fl;
}

/**
 * Apply the forces on the fluids of a cell and update the electric field over a time step. The
 * forces are the Lorentz force, the applied accelerations and the sources of the transport terms.
 * Ampere's law takes the currents of the fluids and the applied current. We solve the fluids and
 * the electric field together, centered in time (fluid_em_coupling_node_solve). The step keeps
 * the energy of the fluids and the field and is stable for any plasma and cyclotron frequency.
 * The pressure tensor of a ten-moment fluid rotates in the magnetic field and relaxes at the rate
 * of its nu0.
 *
 * @param mom_em Moment-EM coupling object.
 * @param nfluids Number of fluid species.
 * @param t_curr Time at the start of the step.
 * @param dt Time step.
 * @param fluid_s Fluid variables of each species, updated in place.
 * @param app_accel_s Applied acceleration of each species, at the middle of the step.
 * @param p_rhs_s Rate of change of the fluid variables of each species by the transport terms
 *   (Braginskii transport, the heat flux of a ten-moment closure). The solve does not read the
 *   rate of the density.
 * @param em Electromagnetic field. The solve updates the electric field in place. NULL for fluids
 *   without a field.
 * @param app_current Applied current, at the middle of the step. Not read without a field.
 * @param ext_em External electromagnetic field, at the middle of the step. Not read without a
 *   field.
 * @param sigma Conductivity of the resistive layer in the cell (NULL for none).
 */
GKYL_CU_DH static inline void
implicit_fluid_em_source_update(
  const gkyl_moment_em_coupling *mom_em, int nfluids, double t_curr, double dt,
  double *fluid_s[GKYL_MAX_SPECIES], const double *app_accel_s[GKYL_MAX_SPECIES],
  const double *p_rhs_s[GKYL_MAX_SPECIES], double *em, const double *app_current,
  const double *ext_em, const double *sigma
)
{
  struct source_field fl = source_field_new(mom_em, t_curr, dt, em, app_current, ext_em, sigma);
  bool is_field_static = fl.is_static;
  double epsilon0 = fl.epsilon0;
  double *E = fl.E, *ext_E = fl.ext_E, *B = fl.B, *current = fl.current;

  // We solve the charged species together with the electric field. The momentum source of the
  // transport terms acts as an acceleration. A neutral species takes its forces directly.
  int num_solve = 0;
  int idx[GKYL_MAX_SPECIES];
  double qbym[GKYL_MAX_SPECIES], rho[GKYL_MAX_SPECIES];
  double accel[3 * GKYL_MAX_SPECIES], mom[3 * GKYL_MAX_SPECIES];
  double mom_old[GKYL_MAX_SPECIES][3];

  for (int i = 0; i < nfluids; ++i) {
    double *f = fluid_s[i];
    for (int d = 0; d < 3; ++d) {
      mom_old[i][d] = f[1 + d];
    }
    if (fl.has_field && mom_em->qbym[i] != 0.0) {
      int k = num_solve;
      idx[k] = i;
      qbym[k] = mom_em->qbym[i];
      rho[k] = f[0];
      for (int d = 0; d < 3; ++d) {
        mom[3 * k + d] = f[1 + d];
        accel[3 * k + d] = app_accel_s[i][d] + p_rhs_s[i][1 + d] / f[0];
      }
      num_solve += 1;
    } else {
      for (int d = 0; d < 3; ++d) {
        f[1 + d] += dt * (f[0] * app_accel_s[i][d] + p_rhs_s[i][1 + d]);
      }
    }
  }

  if (num_solve == 0) {
    // Without charged species the solve reduces to the decay of E in the layer and the applied
    // current.
    for (int d = 0; d < 3 && !is_field_static; ++d) {
      em[d] = fl.g2 * E[d] - dt * fl.phi * current[d] / epsilon0;
    }
  } else {
    fluid_em_coupling_node_solve(
      num_solve, qbym, epsilon0, is_field_static, dt, fl.g2, fl.phi, fl.phi2, rho, accel, ext_E, B,
      current, mom, E
    );
    for (int d = 0; d < 3 && !is_field_static; ++d) {
      em[d] = E[d];
    }
    for (int k = 0; k < num_solve; ++k) {
      double *f = fluid_s[idx[k]];
      for (int d = 0; d < 3; ++d) {
        f[1 + d] = mom[3 * k + d];
      }
    }
  }

  for (int i = 0; i < nfluids; ++i) {
    double *f = fluid_s[i];
    const double *p_rhs = p_rhs_s[i];
    if (mom_em->param[i].type == GKYL_EQN_EULER) {
      // The energy source of the transport terms contains the work of their force. The energy
      // takes that source and the change of the kinetic energy by the other forces.
      double work = 0.0;
      for (int d = 0; d < 3; ++d) {
        work += 0.5 * (f[1 + d] + mom_old[i][d]) * (f[1 + d] - mom_old[i][d] - dt * p_rhs[1 + d]);
      }
      f[4] += work / f[0] + dt * p_rhs[4];
    } else if (mom_em->param[i].type == GKYL_EQN_TEN_MOMENT) {
      ten_moment_pressure_update(
        mom_em->qbym[i], mom_em->param[i].nu0, dt, B, mom_old[i], &p_rhs[4], f
      );
    }
  }
}

// Fluids of a cell in the solve with collisions.
struct coll_source_state {
  double rho[GKYL_MAX_SPECIES], qbym[GKYL_MAX_SPECIES], mass[GKYL_MAX_SPECIES];
  double accel[3 * GKYL_MAX_SPECIES]; // Applied acceleration and that of the transport terms.
  const double *fric[GKYL_MAX_SPECIES]; // Collisions with static species (none).
  double K[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES]; // Exchange coefficient of each pair.
};

/**
 * Compute the exchange coefficients of the fluids of a cell. The coefficient of a pair is
 * K_sr = nu_base_sr rho_s rho_r. A Spitzer pair divides it by (vtsq_s + vtsq_r)^(3/2).
 *
 * @param mom_em Moment-EM coupling object.
 * @param nfluids Number of fluid species.
 * @param rho Mass density of each species.
 * @param vtsq Temperature over mass of each species.
 * @param K Exchange coefficient of each pair (output).
 */
GKYL_CU_DH static inline void
coll_source_exchange_coeff(
  const gkyl_moment_em_coupling *mom_em, int nfluids, const double *rho, const double *vtsq,
  double K[][GKYL_MAX_SPECIES]
)
{
  for (int i = 0; i < nfluids; ++i) {
    for (int j = 0; j < nfluids; ++j) {
      // A species does not exchange momentum with itself.
      double coeff = i == j ? 0.0 : mom_em->nu_base[i][j] * rho[i] * rho[j];
      if (coeff > 0.0 && mom_em->nu_is_spitzer[i][j]) {
        double vtsq_sum = vtsq[i] + vtsq[j];
        coeff = vtsq_sum > 0.0 ? coeff / (vtsq_sum * sqrt(vtsq_sum)) : 0.0;
      }
      K[i][j] = coeff;
    }
  }
}

/**
 * Collect the densities and the exchange coefficients of the fluids of a cell. A Spitzer pair
 * takes the temperatures of the state (coll_source_exchange_coeff).
 *
 * @param mom_em Moment-EM coupling object.
 * @param nfluids Number of fluid species.
 * @param has_field Does the app evolve a field?
 * @param fluid_s Fluid variables of each species.
 * @param st State of the collisions (output). The accelerations are not set.
 */
GKYL_CU_DH static inline void
coll_source_state_new(
  const gkyl_moment_em_coupling *mom_em, int nfluids, bool has_field,
  double *const fluid_s[GKYL_MAX_SPECIES], struct coll_source_state *st
)
{
  double vtsq[GKYL_MAX_SPECIES];
  for (int i = 0; i < nfluids; ++i) {
    const double *f = fluid_s[i];
    st->rho[i] = f[0];
    st->qbym[i] = has_field ? mom_em->qbym[i] : 0.0;
    st->mass[i] = mom_em->param[i].mass;
    st->fric[i] = 0;
    double eint = f[4] - 0.5 * (f[1] * f[1] + f[2] * f[2] + f[3] * f[3]) / f[0];
    vtsq[i] = eint / (mom_em->coll_cv[i] * f[0]);
  }
  coll_source_exchange_coeff(mom_em, nfluids, st->rho, vtsq, st->K);
}

/**
 * Compute the velocity of the center of mass of the species of a cell that collide with others.
 * The share moves no energy between the species in the frame of this velocity.
 *
 * @param nfluids Number of fluid species.
 * @param st State of the collisions.
 * @param fluid_s Fluid variables of each species.
 * @param vel Velocity of the center of mass (output). Zero if no species collide.
 */
GKYL_CU_DH static inline void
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

/**
 * Take the share of the force of a sweep off the fluids of a cell after the sweep (see
 * gkyl_moment_em_coupling_take_share).
 *
 * @param mom_em Moment-EM coupling object, with collisions.
 * @param nfluids Number of fluid species.
 * @param dt_share Step of the weights of the share.
 * @param dt_sweep Time of the sweep.
 * @param is_trial True for a trial sweep, which stores the force of the sweep and takes no share.
 * @param fluid_s Fluid variables of each species after the sweep, updated in place.
 * @param fluid_old_s Density and momentum of each species before the sweep.
 * @param share_s Share of each species, [balance (3), force (3)]. The balance gains the impulse
 *   taken, and the force becomes that of the sweep.
 */
GKYL_CU_DH static inline void
implicit_fluid_em_coll_take_share(
  const gkyl_moment_em_coupling *mom_em, int nfluids, double dt_share, double dt_sweep,
  bool is_trial, double *fluid_s[GKYL_MAX_SPECIES], const double *fluid_old_s[GKYL_MAX_SPECIES],
  double *share_s[GKYL_MAX_SPECIES]
)
{
  // The force of the sweep is the acceleration form of the change of the momentum. The momentum
  // that the mass moved by the sweep carries at the old velocity is no force.
  double force[3 * GKYL_MAX_SPECIES], shared[3 * GKYL_MAX_SPECIES], vel[3];
  for (int i = 0; i < nfluids; ++i) {
    const double *f = fluid_s[i], *f_old = fluid_old_s[i];
    for (int d = 0; d < 3; ++d) {
      force[3 * i + d] = (f[1 + d] - f[0] * f_old[1 + d] / f_old[0]) / dt_sweep;
    }
  }
  if (is_trial) {
    for (int i = 0; i < nfluids; ++i) {
      for (int d = 0; d < 3; ++d) {
        share_s[i][3 + d] = force[3 * i + d];
      }
    }
    return;
  }
  struct coll_source_state st;
  coll_source_state_new(mom_em, nfluids, false, fluid_s, &st);
  const double(*K)[GKYL_MAX_SPECIES] = (const double(*)[GKYL_MAX_SPECIES])st.K;
  struct fluid_em_coupling_coll_motions mot;
  fluid_em_coupling_coll_motions_new(nfluids, st.rho, st.fric, K, &mot);
  fluid_em_coupling_coll_share(nfluids, dt_share, st.rho, &mot, force, shared);
  coll_source_mass_velocity(nfluids, &st, fluid_s, vel);

  // The fluids give up the impulse with its energy at the velocity of the center of mass. The
  // share sums to zero over the colliding species, so the energy of the cell stays the same. The
  // internal energy of a species takes the rest of the change of its kinetic energy. A cell gives
  // up no share if that leaves an internal energy below half of its value.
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
  // The balance takes the impulse. The stored force is that of the sweep, or zero in a cell
  // that gave up no share.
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

/**
 * Solve the fluids of a cell with the field and the collisions. The solve gives back the impulse
 * give_s of the share as a force over dt. The energy of that impulse enters at the velocity vel
 * of the center of mass, in place of the work of the force at the flows of the solve.
 *
 * @param mom_em Moment-EM coupling object.
 * @param nfluids Number of fluid species.
 * @param dt Time step.
 * @param st_in State of the collisions, with the accelerations of the species.
 * @param fl Field of the cell.
 * @param give_s Impulse of the share that the solve gives back to each species (NULL for none).
 * @param vel Velocity of the center of mass of the colliding species.
 * @param p_rhs_s Rate of change of the fluid variables of each species by the transport terms.
 * @param fluid_s Fluid variables of each species. The solve updates them if it returns true or
 *   if give_s is NULL.
 * @param E Electric field at the end of the step (output).
 * @return True if the solve leaves enough internal energy in each species.
 */
GKYL_CU_DH static inline bool
coll_source_solve(
  const gkyl_moment_em_coupling *mom_em, int nfluids, double dt,
  const struct coll_source_state *st_in, const struct source_field *fl, const double give_s[][3],
  const double vel[3], const double *p_rhs_s[GKYL_MAX_SPECIES], double *fluid_s[GKYL_MAX_SPECIES],
  double E[3]
)
{
  struct coll_source_state st = *st_in;
  const double(*K)[GKYL_MAX_SPECIES] = (const double(*)[GKYL_MAX_SPECIES])st.K;
  // The share given back acts as an acceleration of the solve.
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
  // The rate of a Spitzer pair changes with the temperatures during the step. A second solve
  // with the rates of the time-centered temperatures of the first keeps the step second order.
  bool has_spitzer = false;
  for (int i = 0; i < nfluids; ++i) {
    for (int j = 0; j < nfluids; ++j) {
      has_spitzer = has_spitzer || (st.K[i][j] > 0.0 && mom_em->nu_is_spitzer[i][j]);
    }
  }
  for (int pass = 0; pass < (has_spitzer ? 2 : 1); ++pass) {
    if (pass > 0) {
      double vtsq[GKYL_MAX_SPECIES];
      for (int i = 0; i < nfluids; ++i) {
        // avg holds (3/2) n T of the time-centered state.
        vtsq[i] = avg[i][4] / (1.5 * st.rho[i]);
        for (int d = 0; d < 3; ++d) {
          mom[3 * i + d] = mom_in[3 * i + d];
        }
        eint[i] = eint_old[i];
      }
      coll_source_exchange_coeff(mom_em, nfluids, st.rho, vtsq, st.K);
    }
    for (int d = 0; d < 3; ++d) {
      E[d] = fl->E[d];
    }
    fluid_em_coupling_coll_node_solve(
      nfluids, st.mass, mom_em->coll_cv, st.qbym, fl->epsilon0, fl->is_static, dt, 0.0, fl->g2,
      fl->phi, fl->phi2, st.rho, st.accel, st.fric, K, no_force, fl->ext_E, fl->B, fl->current, mom,
      eint, E, avg, share
    );
  }

  double energy[GKYL_MAX_SPECIES];
  bool is_positive = true;
  for (int i = 0; i < nfluids; ++i) {
    // The energy takes the work of the forces of the solve and the heat of the collisions. The
    // share enters with its energy at the velocity of the center of mass, in place of its work at
    // the flows of the solve, so it moves no energy between the species. The source of the
    // transport terms replaces the work of their force, which it contains.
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
    // The share must leave a quarter of the internal energy of the solve without it.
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

/**
 * Apply the forces of implicit_fluid_em_source_update together with the collisions between the
 * species, which must be Euler fluids. One solve with the Lorentz force and Ampere's law covers
 * the exchange of momentum, the frictional heating and the exchange of heat
 * (fluid_em_coupling_coll_node_solve). The friction balances the electric field inside the solve.
 * It balances the force of the sweeps through the share of that force, which the sweeps took
 * (implicit_fluid_em_coll_take_share) and the solve gives back. The step keeps the total momentum
 * and energy of the fluids and the field, and damps the relative flows at any collision
 * frequency.
 *
 * @param mom_em Moment-EM coupling object.
 * @param nfluids Number of fluid species.
 * @param t_curr Time at the start of the step.
 * @param dt Time step.
 * @param fluid_s Fluid variables of each species, updated in place.
 * @param app_accel_s Applied acceleration of each species, at the middle of the step.
 * @param p_rhs_s Rate of change of the fluid variables of each species by the transport terms.
 * @param em Electromagnetic field. The solve updates the electric field in place. NULL for fluids
 *   without a field.
 * @param app_current Applied current, at the middle of the step. Not read without a field.
 * @param ext_em External electromagnetic field, at the middle of the step. Not read without a
 *   field.
 * @param sigma Conductivity of the resistive layer in the cell (NULL for none).
 * @param coll_share_s Share of the sweeps of each species, [balance (3), force (3)] per unit
 *   volume. The solve subtracts the impulse it gives back from the balance. NULL applies no
 *   share.
 * @param part Part of the step. The sweeps follow the first half of a step, precede the second
 *   half and surround a whole step.
 */
GKYL_CU_DH static inline void
implicit_fluid_em_coll_source_update(
  const gkyl_moment_em_coupling *mom_em, int nfluids, double t_curr, double dt,
  double *fluid_s[GKYL_MAX_SPECIES], const double *app_accel_s[GKYL_MAX_SPECIES],
  const double *p_rhs_s[GKYL_MAX_SPECIES], double *em, const double *app_current,
  const double *ext_em, const double *sigma, double *const *coll_share_s,
  enum gkyl_moment_step_part part
)
{
  struct source_field fl = source_field_new(mom_em, t_curr, dt, em, app_current, ext_em, sigma);

  struct coll_source_state st;
  coll_source_state_new(mom_em, nfluids, fl.has_field, fluid_s, &st);
  for (int i = 0; i < nfluids; ++i) {
    for (int d = 0; d < 3; ++d) {
      st.accel[3 * i + d] = app_accel_s[i][d] + p_rhs_s[i][1 + d] / st.rho[i];
    }
  }

  // The solve gives back two parts of the share. The first is the share of the force of the last
  // sweep, formed with the projector of this solve at the step dt_split of the split and applied
  // over half of that step. A force of the sweeps then returns at the rate at which the sweeps
  // of the same step take it, for any sequence of steps. The second is the balance, which the
  // sweeps took and the solves have not given back. The second half of a step with the sources
  // outside gives back no balance, because the solve follows the sweeps of its own step.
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
                 coll_source_solve(mom_em, nfluids, dt, &st, &fl, give, vel, p_rhs_s, fluid_s, E);
  if (!is_done) {
    // At a strong shock the share given back in the solve can take most of the internal energy
    // of a species. We then return the share as a kick before a solve without it. The kick
    // carries its energy at the velocity of the center of mass if that leaves each internal
    // energy above half of its value, and the energy of the kick otherwise.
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
    coll_source_solve(mom_em, nfluids, dt, &st, &fl, 0, vel, p_rhs_s, fluid_s, E);
  }
  for (int d = 0; d < 3 && !fl.is_static; ++d) {
    em[d] = E[d];
  }
}
