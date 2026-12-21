#include <float.h>
#include <math.h>
#include <stdlib.h>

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

void
implicit_fluid_em_source_update(
  const gkyl_moment_em_coupling *mom_em, double t_curr, double dt,
  double *fluid_s[GKYL_MAX_SPECIES], const double *app_accel_s[GKYL_MAX_SPECIES],
  const double *p_rhs_s[GKYL_MAX_SPECIES], double *em, const double *app_current,
  const double *ext_em, const double *background
)
{
  int nfluids = mom_em->nfluids;

  // The field at the start of the step (none for fluids without one), with the ramps of the applied
  // fields at the middle of the step.
  bool is_field_static = !em || mom_em->static_field;
  double epsilon0 = em ? mom_em->epsilon0 : 1.0;
  double E[3] = {0.0, 0.0, 0.0}, ext_E[3] = {0.0, 0.0, 0.0}, B[3] = {0.0, 0.0, 0.0};
  double current[3] = {0.0, 0.0, 0.0};
  if (em) {
    double t_mid = t_curr + 0.5 * dt;
    double ramp_E = mom_em->ramp_app_E ? fmin(1.0, t_mid / mom_em->t_ramp_E) : 1.0;
    double ramp_curr = mom_em->ramp_app_curr ? fmin(1.0, t_mid / mom_em->t_ramp_curr) : 1.0;
    for (int d = 0; d < 3; ++d) {
      E[d] = em[d];
      B[d] = em[3 + d] + ext_em[3 + d];
      ext_E[d] = ramp_E * ext_em[d];
      current[d] = is_field_static ? 0.0 : ramp_curr * app_current[d];
    }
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
    if ((em && mom_em->qbym[i] != 0.0) || is_sr_fluid) {
      int k = num_solve;
      idx[k] = i;
      qbym[k] = em ? mom_em->qbym[i] : 0.0;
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

// Solve the n x n system A x = b for num_rhs right-hand sides by Gaussian elimination, for a
// diagonally dominant matrix, which needs no pivoting. b holds the solution on output.
static void
diag_dominant_solve(
  int n, int num_rhs, double A[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES], double b[GKYL_MAX_SPECIES][3]
)
{
  for (int k = 0; k < n; ++k) {
    for (int i = k + 1; i < n; ++i) {
      double fac = A[i][k] / A[k][k];
      for (int j = k + 1; j < n; ++j) {
        A[i][j] -= fac * A[k][j];
      }
      for (int r = 0; r < num_rhs; ++r) {
        b[i][r] -= fac * b[k][r];
      }
    }
  }
  for (int i = n - 1; i >= 0; --i) {
    for (int r = 0; r < num_rhs; ++r) {
      for (int j = i + 1; j < n; ++j) {
        b[i][r] -= A[i][j] * b[j][r];
      }
      b[i][r] /= A[i][i];
    }
  }
}

void
implicit_collision_source_update(
  const gkyl_moment_em_coupling *mom_em, double dt, double *fluid_s[GKYL_MAX_SPECIES]
)
{
  int nfluids = mom_em->nfluids;

  // Velocities at the middle of the step. A species does not exchange momentum with itself.
  double lhs[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES], nu[GKYL_MAX_SPECIES][GKYL_MAX_SPECIES];
  double vel[GKYL_MAX_SPECIES][3];
  for (int i = 0; i < nfluids; ++i) {
    const double *f = fluid_s[i];
    lhs[i][i] = 1.0;
    for (int j = 0; j < nfluids; ++j) {
      nu[i][j] = mom_em->nu_base[i][j] * fluid_s[j][0];
      if (i != j) {
        lhs[i][i] += 0.5 * dt * nu[i][j];
        lhs[i][j] = -0.5 * dt * nu[i][j];
      }
    }
    for (int d = 0; d < 3; ++d) {
      vel[i][d] = f[1 + d] / f[0];
    }
  }
  diag_dominant_solve(nfluids, 3, lhs, vel);

  // Temperatures (times 1/(gas_gamma - 1)) at the middle of the step, with the frictional heating
  // at the velocities found above.
  double temp_old[GKYL_MAX_SPECIES], temp[GKYL_MAX_SPECIES][3];
  for (int i = 0; i < nfluids; ++i) {
    const double *f = fluid_s[i];
    double mass_i = mom_em->param[i].mass;
    temp_old[i] = (f[4] - 0.5 * (f[1] * f[1] + f[2] * f[2] + f[3] * f[3]) / f[0]) * mass_i / f[0];
    temp[i][0] = temp_old[i];
    lhs[i][i] = 1.0;
    for (int j = 0; j < nfluids; ++j) {
      if (i != j) {
        double mass_j = mom_em->param[j].mass;
        double du_sq = 0.0;
        for (int d = 0; d < 3; ++d) {
          du_sq += (vel[i][d] - vel[j][d]) * (vel[i][d] - vel[j][d]);
        }
        double coeff = dt * nu[i][j] * mass_i / (mass_i + mass_j);
        temp[i][0] += 0.5 * coeff * mass_j * du_sq;
        lhs[i][i] += coeff;
        lhs[i][j] = -coeff;
      }
    }
  }
  diag_dominant_solve(nfluids, 1, lhs, temp);

  for (int i = 0; i < nfluids; ++i) {
    double *f = fluid_s[i];
    for (int d = 0; d < 3; ++d) {
      f[1 + d] = 2.0 * f[0] * vel[i][d] - f[1 + d];
    }
    f[4] = (2.0 * temp[i][0] - temp_old[i]) * f[0] / mom_em->param[i].mass +
           0.5 * (f[1] * f[1] + f[2] * f[2] + f[3] * f[3]) / f[0];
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
  SOURCE_PART_FLUID_EM = 0,
  SOURCE_PART_COLLISION,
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
  enum gkyl_moment_step_part part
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
        implicit_fluid_em_source_update(
          mom_em, t_curr, dt, fluid_s, app_accel_s, p_rhs_s, em, app_current, ext_em, background
        );
        break;

      case SOURCE_PART_COLLISION:
        if (mom_em->has_collision) {
          implicit_collision_source_update(mom_em, dt, fluid_s);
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
