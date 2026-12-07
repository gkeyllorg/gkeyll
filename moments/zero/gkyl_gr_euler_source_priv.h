#pragma once

// Geometric source of the general relativistic Euler equations on a stationary spacetime, for
// the state sqrt(gamma) [D, S_i, tau] of gkyl_wv_gr_euler.

#include <math.h>

#include <gkyl_gr_metric_point.h>
#include <gkyl_util.h>
#include <gkyl_wv_sr_euler_priv.h>

/**
 * Momentum with its index up, S^i = gamma^ij S_j, and its square gamma^ij S_i S_j.
 *
 * @param inv Inverse spatial metric.
 * @param q State.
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
 * Rate of change of the state by the geometric source,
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
 * One forward Euler step of the source, scaled so that the state stays in its invariant domain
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
 * One step of the source with the three-stage strong-stability-preserving Runge-Kutta scheme.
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
