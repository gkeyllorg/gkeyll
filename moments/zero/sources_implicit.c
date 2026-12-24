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

// The solve of the fluids with the field and the collisions, with a share of the force force_s of
// the sweeps in it, which it takes back over the times dt_before and dt_after next to it; dt_share is
// the step of the weights of the share. Returns whether the internal energies left are positive; only
// then, or without a share, are fluid_s and E updated.
static bool
coll_source_solve(
  const gkyl_moment_em_coupling *mom_em, double dt, double dt_share, double dt_before,
  double dt_after, const struct coll_source_state *st, const struct source_field *fl,
  const double *force, const double *p_rhs_s[GKYL_MAX_SPECIES], double *fluid_s[GKYL_MAX_SPECIES],
  double E[3]
)
{
  int nfluids = mom_em->nfluids;
  const double(*K)[GKYL_MAX_SPECIES] = (const double(*)[GKYL_MAX_SPECIES])st->K;
  struct fluid_em_coupling_coll_motions mot;
  double shared[3 * GKYL_MAX_SPECIES];
  fluid_em_coupling_coll_motions_new(nfluids, st->rho, st->fric, K, &mot);
  fluid_em_coupling_coll_share(nfluids, dt_share, st->rho, &mot, force, shared);

  double mom[3 * GKYL_MAX_SPECIES], mom_in[3 * GKYL_MAX_SPECIES], eint[GKYL_MAX_SPECIES];
  double eint_old[GKYL_MAX_SPECIES];
  for (int i = 0; i < nfluids; ++i) {
    const double *f = fluid_s[i];
    for (int d = 0; d < 3; ++d) {
      mom_in[3 * i + d] = f[1 + d] - dt_before * shared[3 * i + d];
      mom[3 * i + d] = mom_in[3 * i + d];
    }
    eint_old[i] = f[4] - 0.5 * (f[1] * f[1] + f[2] * f[2] + f[3] * f[3]) / f[0];
    eint[i] = eint_old[i];
  }

  double avg[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_AVG];
  double share[GKYL_MAX_SPECIES][FLUID_EM_COUPLING_COLL_NUM_SHARE];
  for (int d = 0; d < 3; ++d) {
    E[d] = fl->E[d];
  }
  // (1, 1, 1/2): the coefficients of a point outside of any resistive layer
  fluid_em_coupling_coll_node_solve(
    nfluids, st->mass, st->qbym, fl->epsilon0, fl->is_static, dt, dt_share, 1.0, 1.0, 0.5, st->rho,
    st->accel, st->fric, K, force, fl->ext_E, fl->B, fl->current, mom, eint, E, avg, share
  );

  double energy[GKYL_MAX_SPECIES];
  bool is_positive = true;
  for (int i = 0; i < nfluids; ++i) {
    // The energy takes the work of the forces of the solve and the heat of the collisions, without
    // the work of the shared force, and the source of the transport terms in place of the work of
    // their force, which it contains.
    double work = -share[i][3], heat = p_rhs_s[i][4], ke = 0.0;
    for (int d = 0; d < 3; ++d) {
      double m_in = mom_in[3 * i + d], m_out = mom[3 * i + d];
      work += 0.5 * (m_out + m_in) * (m_out - m_in) / st->rho[i];
      heat -= p_rhs_s[i][1 + d] * avg[i][d];
      mom[3 * i + d] -= dt_after * shared[3 * i + d];
      ke += 0.5 * mom[3 * i + d] * mom[3 * i + d] / st->rho[i];
    }
    energy[i] = fluid_s[i][4] + work + (eint[i] - eint_old[i]) + dt * heat;
    // the share must leave a good part of what the solve without it would
    is_positive = is_positive && energy[i] - ke > 0.25 * fmin(eint_old[i], eint[i]);
  }
  if (is_positive || dt_before + dt_after == 0.0) {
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
  const double *ext_em, const double *const *coll_force_s, enum gkyl_moment_step_part part
)
{
  int nfluids = mom_em->nfluids;
  struct source_field fl = source_field_new(mom_em, t_curr, dt, em, app_current, ext_em);

  struct coll_source_state st;
  double force[3 * GKYL_MAX_SPECIES];
  for (int i = 0; i < nfluids; ++i) {
    st.rho[i] = fluid_s[i][0];
    st.qbym[i] = fl.has_field ? mom_em->qbym[i] : 0.0;
    st.mass[i] = mom_em->param[i].mass;
    st.fric[i] = 0;
    for (int d = 0; d < 3; ++d) {
      st.accel[3 * i + d] = app_accel_s[i][d] + p_rhs_s[i][1 + d] / st.rho[i];
      force[3 * i + d] = coll_force_s ? coll_force_s[i][d] : 0.0;
    }
    for (int j = 0; j < nfluids; ++j) {
      // a species does not exchange momentum with itself
      st.K[i][j] = i == j ? 0.0 : mom_em->nu_base[i][j] * fluid_s[i][0] * fluid_s[j][0];
    }
  }

  // The sweeps on each side of the solve take the share of their force back over half a step: the
  // flow is then that of the solve in the middle of the sweeps between two solves.
  // The two solves of half a step that follow each other stand for one of a whole step, and share as
  // it does.
  double dt_side = part == GKYL_MOMENT_STEP_WHOLE ? 0.5 * dt : dt;
  double dt_before = part == GKYL_MOMENT_STEP_FIRST_HALF ? 0.0 : dt_side;
  double dt_after = part == GKYL_MOMENT_STEP_SECOND_HALF ? 0.0 : dt_side;
  double E[3];
  bool is_done = coll_force_s && coll_source_solve(
                                   mom_em, dt, 2.0 * dt_side, dt_before, dt_after, &st, &fl, force,
                                   p_rhs_s, fluid_s, E
                                 );
  if (!is_done) {
    // No share in a cell where the momentum it leaves to the sweeps would take most of the internal
    // energy of a species (at a strong shock).
    for (int k = 0; k < 3 * nfluids; ++k) {
      force[k] = 0.0;
    }
    coll_source_solve(mom_em, dt, 0.0, 0.0, 0.0, &st, &fl, force, p_rhs_s, fluid_s, E);
  }
  for (int d = 0; d < 3 && !fl.is_static; ++d) {
    em[d] = E[d];
  }
}

void
implicit_frictional_source_update(
  const gkyl_moment_em_coupling *mom_em, const double dt, double *fluid_s[GKYL_MAX_SPECIES]
)
{
  if (mom_em->nfluids != 2) {
    return;
  }
  double *f_elc = fluid_s[0], *f_ion = fluid_s[1];
  double rho_elc = f_elc[0], rho_ion = f_ion[0];

  // The difference of the velocities decays at the rate nu (1 + rho_elc/rho_ion). The ions gain the
  // work of the friction on them, and the electrons the rest, with all of the heat.
  double nu = frictional_source_rate(mom_em, rho_elc);
  double fac =
    -expm1(-nu * (1.0 + rho_elc / rho_ion) * dt) * rho_elc * rho_ion / (rho_elc + rho_ion);
  double work_ion = 0.0;
  for (int d = 0; d < 3; ++d) {
    double dmom = fac * (f_elc[1 + d] / rho_elc - f_ion[1 + d] / rho_ion);
    work_ion += dmom * (f_ion[1 + d] + 0.5 * dmom) / rho_ion;
    f_elc[1 + d] -= dmom;
    f_ion[1 + d] += dmom;
  }
  if (mom_em->param[0].type == GKYL_EQN_EULER) {
    f_elc[4] -= work_ion;
  }
  if (mom_em->param[1].type == GKYL_EQN_EULER) {
    f_ion[4] += work_ion;
  }
}

// The parts of the sources, which are split from each other.
enum source_part {
  SOURCE_PART_FLUID_EM = 0, // with the collisions
  SOURCE_PART_NT,
  SOURCE_PART_FRICTION,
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
  const double *const *coll_force_s, enum gkyl_moment_step_part part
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
            coll_force_s, part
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

      case SOURCE_PART_FRICTION:
        if (mom_em->has_frictional_sources) {
          if (mom_em->use_explicit_friction) {
            explicit_frictional_source_update(mom_em, t_curr, dt, fluid_s);
          } else {
            implicit_frictional_source_update(mom_em, dt, fluid_s);
          }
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
