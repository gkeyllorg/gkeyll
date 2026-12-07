#pragma once

// Geometric source of the general relativistic Euler equations on a stationary spacetime, for
// the state sqrt(gamma) [D, S_i, tau] of gkyl_wv_gr_euler and the state sqrt(gamma) [E, S_i] of
// gkyl_wv_gr_ultra_rel_euler. In both states the momentum is in components 1 to 3.

#include <math.h>

#include <gkyl_gr_metric_point.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler_priv.h>
#include <gkyl_wv_sr_ultra_rel_euler_priv.h>

/**
 * Momentum with its index up, S^i = gamma^ij S_j, and its square gamma^ij S_i S_j.
 *
 * @param inv Inverse spatial metric.
 * @param q State (either one).
 * @param con_mom On output, S^i.
 * @return gamma^ij S_i S_j.
 */
GKYL_CU_DH static inline double
gr_euler_source_con_mom(const double inv[3][3], const double *q, double *con_mom)
{
  double mom_sq = 0.0;
  for (int i = 0; i < 3; ++i) {
    con_mom[i] = 0.0;
    for (int j = 0; j < 3; ++j) {
      con_mom[i] += inv[i][j] * q[1 + j];
    }
    mom_sq += con_mom[i] * q[1 + i];
  }
  return mom_sq;
}

/**
 * Rate of change of the momentum sqrt(gamma) S_j and of the energy of a state by the geometric
 * source of a metric that does not depend on time, from its stress:
 *   momentum: alpha S^ik d_j gamma_ik / 2 + S_i d_j beta^i - E d_j alpha,
 *   energy:   S^j_k d_j beta^k + S^ij beta^k d_k gamma_ij / 2 - S^j d_j alpha,
 * with S^ij = S^i S^j inv_hw2 + p gamma^ij and S^j_k = S^j S_k inv_hw2 + p delta^j_k. Every
 * density carries the factor sqrt(gamma) of the state.
 *
 * @param mp Metric and its gradient at the point.
 * @param inv Inverse spatial metric at the point.
 * @param cov_mom Momentum S_i (index down).
 * @param con_mom Momentum S^i (index up).
 * @param energy Energy E seen by the Eulerian observer.
 * @param pr Pressure.
 * @param inv_hw2 1/(E + p).
 * @param rate_mom On output, the rate of change of the momentum (3 components).
 * @return Rate of change of the energy.
 */
GKYL_CU_DH static inline double
gr_euler_source_stress_rate(
  const struct gkyl_gr_metric_point *mp, const double inv[3][3], const double *cov_mom,
  const double *con_mom, double energy, double pr, double inv_hw2, double *rate_mom
)
{
  // Stress S^ij.
  double stress[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      stress[i][j] = con_mom[i] * con_mom[j] * inv_hw2 + pr * inv[i][j];
    }
  }

  for (int j = 0; j < 3; ++j) {
    double acc = -energy * mp->dlapse[j];
    for (int i = 0; i < 3; ++i) {
      acc += cov_mom[i] * mp->dshift[j][i];
      for (int k = 0; k < 3; ++k) {
        acc += 0.5 * mp->lapse * stress[i][k] * mp->dmetric[j][i][k];
      }
    }
    rate_mom[j] = acc;
  }

  double acc = 0.0;
  for (int j = 0; j < 3; ++j) {
    acc -= con_mom[j] * mp->dlapse[j];
    // S^j_k d_j beta^k with S^j_k = S^j S_k / (E + p) + p delta^j_k.
    acc += pr * mp->dshift[j][j];
    for (int k = 0; k < 3; ++k) {
      acc += con_mom[j] * cov_mom[k] * inv_hw2 * mp->dshift[j][k];
      for (int i = 0; i < 3; ++i) {
        acc += 0.5 * stress[i][j] * mp->shift[k] * mp->dmetric[k][i][j];
      }
    }
  }
  return acc;
}

/**
 * Rate of change of the momentum and of the energy of a state by the geometric source at a point
 * (see gr_euler_source_stress_rate), from the primitive variables that a solver working at nodes
 * holds there and an orthonormal frame at the point, whose legs give the inverse metric,
 * gamma^ij = sum_a e_a^i e_a^j. Serves both states: the energy is tau + D or E.
 *
 * @param mp Metric and its gradient at the point.
 * @param norm First leg of the frame (contravariant components).
 * @param tau1 Second leg of the frame.
 * @param tau2 Third leg of the frame.
 * @param cov_mom Momentum sqrt(gamma) S_i (index down).
 * @param energy Energy sqrt(gamma) E seen by the Eulerian observer.
 * @param prim [v^x, v^y, v^z, sqrt(gamma) p]: velocity seen by the Eulerian observer (index up)
 *   and pressure.
 * @param rate_mom On output, the rate of change of the momentum (3 components).
 * @return Rate of change of the energy.
 */
GKYL_CU_DH static inline double
gr_euler_source_node_rate(
  const struct gkyl_gr_metric_point *mp, const double *norm, const double *tau1, const double *tau2,
  const double *cov_mom, double energy, const double *prim, double *rate_mom
)
{
  double inv[3][3], con_mom[3];
  double hw2 = energy + prim[3];
  for (int i = 0; i < 3; ++i) {
    // S^i = (E + p) v^i.
    con_mom[i] = hw2 * prim[i];
    for (int j = 0; j < 3; ++j) {
      inv[i][j] = norm[i] * norm[j] + tau1[i] * tau1[j] + tau2[i] * tau2[j];
    }
  }
  return gr_euler_source_stress_rate(
    mp, inv, cov_mom, con_mom, energy, prim[3], 1.0 / hw2, rate_mom
  );
}

/**
 * Rate of change of the state sqrt(gamma) [D, S_i, tau] by the geometric source,
 *   d_t (sqrt(gamma) S_j) = sqrt(gamma) [alpha S^ik d_j gamma_ik / 2 + S_i d_j beta^i - E d_j alpha],
 *   d_t (sqrt(gamma) tau) = sqrt(gamma) [alpha S^ij K_ij - S^j d_j alpha],
 * with E = tau + D, S^ij = S^i S^j / (E + p) + p gamma^ij and, for a metric that does not depend
 * on time, alpha S^ij K_ij = S^j_k d_j beta^k + S^ij beta^k d_k gamma_ij / 2. D has no source.
 *
 * @param eos Equation of state.
 * @param mp Metric and its gradient at the point.
 * @param q State sqrt(gamma) [D, S_i, tau], in the invariant domain.
 * @param rate On output, the rate of change of q.
 */
GKYL_CU_DH static inline void
gr_euler_source_rate(
  const struct sr_euler_eos *eos, const struct gkyl_gr_metric_point *mp, const double *q,
  double *rate
)
{
  double inv[3][3], con_mom[3];
  gkyl_gr_metric_point_inv(mp, inv);
  double mom_sq = gr_euler_source_con_mom(inv, q, con_mom);

  // The pressure depends on the momentum through its length only.
  double qflat[5] = {q[0], sqrt(mom_sq), 0.0, 0.0, q[4]};
  struct sr_euler_prim prim;
  sr_euler_prim_vars(eos, qflat, &prim);
  double pr = prim.rho * prim.theta;
  double energy = q[4] + q[0];
  double inv_rhw2 = 1.0 / (energy + pr);

  // Stress S^ij.
  double stress[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      stress[i][j] = con_mom[i] * con_mom[j] * inv_rhw2 + pr * inv[i][j];
    }
  }

  rate[0] = 0.0;
  for (int j = 0; j < 3; ++j) {
    double acc = -energy * mp->dlapse[j];
    for (int i = 0; i < 3; ++i) {
      acc += q[1 + i] * mp->dshift[j][i];
      for (int k = 0; k < 3; ++k) {
        acc += 0.5 * mp->lapse * stress[i][k] * mp->dmetric[j][i][k];
      }
    }
    rate[1 + j] = acc;
  }

  double acc = 0.0;
  for (int j = 0; j < 3; ++j) {
    acc -= con_mom[j] * mp->dlapse[j];
    // S^j_k d_j beta^k with S^j_k = S^j S_k / (E + p) + p delta^j_k.
    acc += pr * mp->dshift[j][j];
    for (int k = 0; k < 3; ++k) {
      acc += con_mom[j] * q[1 + k] * inv_rhw2 * mp->dshift[j][k];
      for (int i = 0; i < 3; ++i) {
        acc += 0.5 * stress[i][j] * mp->shift[k] * mp->dmetric[k][i][j];
      }
    }
  }
  rate[4] = acc;
}

/**
 * One forward Euler step of the source for the state sqrt(gamma) [D, S_i, tau], scaled so that
 * the state stays in its invariant domain
 * (D and the distance from the zero-pressure boundary stay above 1e-10 of their values).
 *
 * @param eos Equation of state.
 * @param mp Metric and its gradient at the point.
 * @param dt Time-step.
 * @param q State, in the invariant domain.
 * @param qout On output, the state after the step.
 */
GKYL_CU_DH static inline void
gr_euler_source_forward_euler(
  const struct sr_euler_eos *eos, const struct gkyl_gr_metric_point *mp, double dt, const double *q,
  double *qout
)
{
  double rate[5], inv[3][3], con_mom[3];
  gr_euler_source_rate(eos, mp, q, rate);
  for (int i = 0; i < 5; ++i) {
    qout[i] = q[i] + dt * rate[i];
  }
  // The domain depends on the momentum through its length only.
  gkyl_gr_metric_point_inv(mp, inv);
  double flat_old[5] = {q[0], sqrt(gr_euler_source_con_mom(inv, q, con_mom)), 0.0, 0.0, q[4]};
  double flat_new[5] = {
    qout[0], sqrt(gr_euler_source_con_mom(inv, qout, con_mom)), 0.0, 0.0, qout[4]
  };
  double theta = sr_euler_theta_to_admissible(flat_old, flat_new);
  for (int i = 0; i < 5; ++i) {
    qout[i] = q[i] + theta * dt * rate[i];
  }
}

/**
 * One step of the source for the state sqrt(gamma) [D, S_i, tau] with the three-stage
 * strong-stability-preserving Runge-Kutta scheme.
 *
 * @param eos Equation of state.
 * @param mp Metric and its gradient at the point.
 * @param dt Time-step.
 * @param q State, in the invariant domain; updated in place.
 */
GKYL_CU_DH static inline void
gr_euler_source_step(
  const struct sr_euler_eos *eos, const struct gkyl_gr_metric_point *mp, double dt, double *q
)
{
  double q1[5], q2[5], qe[5];
  gr_euler_source_forward_euler(eos, mp, dt, q, q1);
  gr_euler_source_forward_euler(eos, mp, dt, q1, qe);
  for (int i = 0; i < 5; ++i) {
    q2[i] = 0.75 * q[i] + 0.25 * qe[i];
  }
  gr_euler_source_forward_euler(eos, mp, dt, q2, qe);
  for (int i = 0; i < 5; ++i) {
    q[i] = (1.0 / 3.0) * q[i] + (2.0 / 3.0) * qe[i];
  }
}

/**
 * Rate of change of the state sqrt(gamma) [E, S_i] of an ultra-relativistic gas by the geometric
 * source,
 *   d_t (sqrt(gamma) S_j) = sqrt(gamma) [alpha S^ik d_j gamma_ik / 2 + S_i d_j beta^i - E d_j alpha],
 *   d_t (sqrt(gamma) E) = sqrt(gamma) [alpha S^ij K_ij - S^j d_j alpha],
 * with S^ij = S^i S^j / (E + p) + p gamma^ij and, for a metric that does not depend on time,
 * alpha S^ij K_ij = S^j_k d_j beta^k + S^ij beta^k d_k gamma_ij / 2.
 *
 * @param gas_gamma Adiabatic index.
 * @param mp Metric and its gradient at the point.
 * @param q State sqrt(gamma) [E, S_i], in the invariant domain.
 * @param rate On output, the rate of change of q.
 */
GKYL_CU_DH static inline void
gr_euler_source_ultra_rel_rate(
  double gas_gamma, const struct gkyl_gr_metric_point *mp, const double *q, double *rate
)
{
  double inv[3][3], con_mom[3];
  gkyl_gr_metric_point_inv(mp, inv);
  double mom_sq = gr_euler_source_con_mom(inv, q, con_mom);

  // The pressure depends on the momentum through its length only.
  double qflat[4] = {q[0], sqrt(mom_sq), 0.0, 0.0};
  struct sr_ultra_rel_euler_prim prim;
  sr_ultra_rel_euler_prim_vars(gas_gamma, qflat, &prim);
  double pr = prim.p;
  double energy = q[0];
  double inv_hw2 = 1.0 / (energy + pr);

  // Stress S^ij.
  double stress[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      stress[i][j] = con_mom[i] * con_mom[j] * inv_hw2 + pr * inv[i][j];
    }
  }

  for (int j = 0; j < 3; ++j) {
    double acc = -energy * mp->dlapse[j];
    for (int i = 0; i < 3; ++i) {
      acc += q[1 + i] * mp->dshift[j][i];
      for (int k = 0; k < 3; ++k) {
        acc += 0.5 * mp->lapse * stress[i][k] * mp->dmetric[j][i][k];
      }
    }
    rate[1 + j] = acc;
  }

  double acc = 0.0;
  for (int j = 0; j < 3; ++j) {
    acc -= con_mom[j] * mp->dlapse[j];
    // S^j_k d_j beta^k with S^j_k = S^j S_k / (E + p) + p delta^j_k.
    acc += pr * mp->dshift[j][j];
    for (int k = 0; k < 3; ++k) {
      acc += con_mom[j] * q[1 + k] * inv_hw2 * mp->dshift[j][k];
      for (int i = 0; i < 3; ++i) {
        acc += 0.5 * stress[i][j] * mp->shift[k] * mp->dmetric[k][i][j];
      }
    }
  }
  rate[0] = acc;
}

/**
 * One forward Euler step of the source for the state sqrt(gamma) [E, S_i], scaled so that the
 * state stays in its invariant domain (E less the length of the momentum stays above 1e-10 of
 * its value).
 *
 * @param gas_gamma Adiabatic index.
 * @param mp Metric and its gradient at the point.
 * @param dt Time-step.
 * @param q State, in the invariant domain.
 * @param qout On output, the state after the step.
 */
GKYL_CU_DH static inline void
gr_euler_source_ultra_rel_forward_euler(
  double gas_gamma, const struct gkyl_gr_metric_point *mp, double dt, const double *q, double *qout
)
{
  double rate[4], inv[3][3], con_mom[3];
  gr_euler_source_ultra_rel_rate(gas_gamma, mp, q, rate);
  for (int i = 0; i < 4; ++i) {
    qout[i] = q[i] + dt * rate[i];
  }
  // The domain depends on the momentum through its length only.
  gkyl_gr_metric_point_inv(mp, inv);
  double flat_old[4] = {q[0], sqrt(gr_euler_source_con_mom(inv, q, con_mom)), 0.0, 0.0};
  double flat_new[4] = {qout[0], sqrt(gr_euler_source_con_mom(inv, qout, con_mom)), 0.0, 0.0};
  double theta = sr_ultra_rel_euler_theta_to_admissible(flat_old, flat_new);
  for (int i = 0; i < 4; ++i) {
    qout[i] = q[i] + theta * dt * rate[i];
  }
}

/**
 * One step of the source for the state sqrt(gamma) [E, S_i] with the three-stage
 * strong-stability-preserving Runge-Kutta scheme.
 *
 * @param gas_gamma Adiabatic index.
 * @param mp Metric and its gradient at the point.
 * @param dt Time-step.
 * @param q State, in the invariant domain; updated in place.
 */
GKYL_CU_DH static inline void
gr_euler_source_ultra_rel_step(
  double gas_gamma, const struct gkyl_gr_metric_point *mp, double dt, double *q
)
{
  double q1[4], q2[4], qe[4];
  gr_euler_source_ultra_rel_forward_euler(gas_gamma, mp, dt, q, q1);
  gr_euler_source_ultra_rel_forward_euler(gas_gamma, mp, dt, q1, qe);
  for (int i = 0; i < 4; ++i) {
    q2[i] = 0.75 * q[i] + 0.25 * qe[i];
  }
  gr_euler_source_ultra_rel_forward_euler(gas_gamma, mp, dt, q2, qe);
  for (int i = 0; i < 4; ++i) {
    q[i] = (1.0 / 3.0) * q[i] + (2.0 / 3.0) * qe[i];
  }
}
